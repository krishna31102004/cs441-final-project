import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error

SEED = 42
VAL_SEASON = "2025-26"
FEATURES = ["total_points_last3", "total_points_last5", "minutes_last3", "minutes_last5",
            "expected_goals_last3", "expected_goals_last5", "expected_assists_last3", "expected_assists_last5",
            "bonus_last3", "bonus_last5", "threat_last3", "threat_last5",
            "defensive_contribution_last3", "defensive_contribution_last5",
            "opp_goals_conceded_last5", "opp_xg_conceded_last5", "difficulty", "value", "was_home",
            "pos_GK", "pos_DEF", "pos_MID", "pos_FWD"]
KEEP_COLUMNS = ["season", "gw", "fixture", "element", "name", "position", "minutes", "played60", "total_points"]
PRED_COLUMNS = ["pred_last5", "pred_fpl_xp", "pred_ridge", "pred_single_gb", "pred_two_stage"]
POSITIONS = ["GK", "DEF", "MID", "FWD"]
ALPHAS = [0.1, 1, 10, 100]
DEPTHS = [3, 5, 8]
RATES = [0.05, 0.1]
ITERS = [200, 500]


def fit_two_stage(rows, max_depth, learning_rate, max_iter):
    classifier = HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, early_stopping=False, random_state=SEED)
    classifier.fit(rows[FEATURES], rows["played60"])
    regressors = {}
    for position in POSITIONS:
        position_rows = rows[(rows["position"] == position) & (rows["played60"] == 1)]
        regressor = HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, early_stopping=False, random_state=SEED)
        regressor.fit(position_rows[FEATURES], position_rows["total_points"])
        regressors[position] = regressor
    low_rows = rows[rows["played60"] == 0]
    low = low_rows["total_points"].mean()
    return classifier, regressors, low


def predict_two_stage(models, rows):
    classifier = models[0]
    regressors = models[1]
    low = models[2]
    p = classifier.predict_proba(rows[FEATURES])[:, 1]
    points_if_60 = np.zeros(len(rows))
    for position in POSITIONS:
        mask = (rows["position"] == position).values
        if mask.sum() > 0:
            points_if_60[mask] = regressors[position].predict(rows.loc[mask, FEATURES])
    prediction = p * points_if_60 + (1 - p) * low
    return p, prediction


df = pd.read_csv("data/clean/features.csv")
dummies = pd.get_dummies(df["position"], prefix="pos")
dummies = dummies.astype(int)
df = pd.concat([df, dummies], axis=1)
df["was_home"] = df["was_home"].astype(int)

all_gws = pd.read_csv("data/clean/all_gws.csv", usecols=["season", "gw", "element", "starts", "xP"], low_memory=False)

xp_range = all_gws.groupby(["season", "gw"])["xP"].agg(["min", "max"])
xp_range = xp_range.reset_index()
zero_gws = xp_range[(xp_range["min"] == 0) & (xp_range["max"] == 0)]
zero_gws = zero_gws[["season", "gw"]].copy()
zero_gws["xp_zero"] = 1
df = df.merge(zero_gws, on=["season", "gw"], how="left")
df.loc[df["xp_zero"] == 1, "xP"] = np.nan

val_gws = all_gws[all_gws["season"] == VAL_SEASON]
number_of_gws = val_gws["gw"].nunique()
val_starts = val_gws.groupby("element")["starts"].sum()
regular_ids = val_starts[val_starts >= number_of_gws / 2].index

train = df[df["split"] == "train"].reset_index(drop=True)
val = df[df["split"] == "val"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
val["regular"] = val["element"].isin(regular_ids).astype(int)
regular_mask = val["regular"].values == 1
val_y = val["total_points"].values
print("rows train val test", len(train), len(val), len(test))
print("regular starters", len(regular_ids), "val rows", regular_mask.sum())

tuning_rows = []
best_mae_regular = {}
best_mae_all = {}
best_setting = {}
best_val_preds = {}
best_val_p = None

for alpha in ALPHAS:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[FEATURES].fillna(0), train["total_points"])
    preds = model.predict(val[FEATURES].fillna(0))
    mae_all = mean_absolute_error(val_y, preds)
    mae_regular = mean_absolute_error(val_y[regular_mask], preds[regular_mask])
    tuning_rows.append({"model": "ridge", "alpha": alpha, "max_depth": np.nan, "learning_rate": np.nan, "max_iter": np.nan, "val_mae_all": mae_all, "val_mae_regular": mae_regular})
    print("ridge", alpha, mae_all, mae_regular)
    if "ridge" not in best_mae_regular or mae_regular < best_mae_regular["ridge"]:
        best_mae_regular["ridge"] = mae_regular
        best_mae_all["ridge"] = mae_all
        best_setting["ridge"] = {"alpha": alpha}
        best_val_preds["ridge"] = preds

for max_depth in DEPTHS:
    for learning_rate in RATES:
        for max_iter in ITERS:
            model = HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, early_stopping=False, random_state=SEED)
            model.fit(train[FEATURES], train["total_points"])
            preds = model.predict(val[FEATURES])
            mae_all = mean_absolute_error(val_y, preds)
            mae_regular = mean_absolute_error(val_y[regular_mask], preds[regular_mask])
            tuning_rows.append({"model": "single_gb", "alpha": np.nan, "max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter, "val_mae_all": mae_all, "val_mae_regular": mae_regular})
            print("single_gb", max_depth, learning_rate, max_iter, mae_all, mae_regular)
            if "single_gb" not in best_mae_regular or mae_regular < best_mae_regular["single_gb"]:
                best_mae_regular["single_gb"] = mae_regular
                best_mae_all["single_gb"] = mae_all
                best_setting["single_gb"] = {"max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter}
                best_val_preds["single_gb"] = preds

            models = fit_two_stage(train, max_depth, learning_rate, max_iter)
            p, preds = predict_two_stage(models, val)
            mae_all = mean_absolute_error(val_y, preds)
            mae_regular = mean_absolute_error(val_y[regular_mask], preds[regular_mask])
            tuning_rows.append({"model": "two_stage", "alpha": np.nan, "max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter, "val_mae_all": mae_all, "val_mae_regular": mae_regular})
            print("two_stage", max_depth, learning_rate, max_iter, mae_all, mae_regular)
            if "two_stage" not in best_mae_regular or mae_regular < best_mae_regular["two_stage"]:
                best_mae_regular["two_stage"] = mae_regular
                best_mae_all["two_stage"] = mae_all
                best_setting["two_stage"] = {"max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter}
                best_val_preds["two_stage"] = preds
                best_val_p = p

tuning = pd.DataFrame(tuning_rows)
tuning = tuning[["model", "alpha", "max_depth", "learning_rate", "max_iter", "val_mae_all", "val_mae_regular"]]
tuning.to_csv("results/tuning.csv", index=False)

val_out = val[KEEP_COLUMNS].copy()
val_out["regular"] = val["regular"]
val_out["pred_last5"] = val["total_points_last5"]
val_out["pred_fpl_xp"] = val["xP"]
val_out["pred_ridge"] = best_val_preds["ridge"]
val_out["pred_single_gb"] = best_val_preds["single_gb"]
val_out["pred_two_stage"] = best_val_preds["two_stage"]
val_out["p"] = best_val_p
val_out.to_csv("results/val_preds.csv", index=False)

train_val = pd.concat([train, val], ignore_index=True)

alpha = best_setting["ridge"]["alpha"]
ridge_final = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
ridge_final.fit(train_val[FEATURES].fillna(0), train_val["total_points"])

setting = best_setting["single_gb"]
single_final = HistGradientBoostingRegressor(max_depth=setting["max_depth"], learning_rate=setting["learning_rate"], max_iter=setting["max_iter"], early_stopping=False, random_state=SEED)
single_final.fit(train_val[FEATURES], train_val["total_points"])

setting = best_setting["two_stage"]
two_stage_final = fit_two_stage(train_val, setting["max_depth"], setting["learning_rate"], setting["max_iter"])
p, two_stage_preds = predict_two_stage(two_stage_final, test)

test_out = test[KEEP_COLUMNS].copy()
test_out["sampled"] = test["sampled"].astype(int)
test_out["value"] = test["value"]
test_out["pred_last5"] = test["total_points_last5"]
test_out["pred_fpl_xp"] = test["xP"]
test_out["pred_ridge"] = ridge_final.predict(test[FEATURES].fillna(0))
test_out["pred_single_gb"] = single_final.predict(test[FEATURES])
test_out["pred_two_stage"] = two_stage_preds
test_out["p"] = p
test_out.to_csv("results/test_preds.csv", index=False)

print("best settings and val mae")
for name in ["ridge", "single_gb", "two_stage"]:
    print(name, best_setting[name], "val_mae_regular", best_mae_regular[name], "val_mae_all", best_mae_all[name])

last5_all = mean_absolute_error(val_y, val["total_points_last5"].values)
last5_regular = mean_absolute_error(val_y[regular_mask], val["total_points_last5"].values[regular_mask])
print("last5 val_mae_regular", last5_regular, "val_mae_all", last5_all)

has_xp = val["xP"].notna().values
xp_regular = has_xp & regular_mask
xp_values = val["xP"].values
xp_all_mae = mean_absolute_error(val_y[has_xp], xp_values[has_xp])
xp_regular_mae = mean_absolute_error(val_y[xp_regular], xp_values[xp_regular])
print("fpl_xp val_mae_regular", xp_regular_mae, "on rows", xp_regular.sum(), "val_mae_all", xp_all_mae, "on rows", has_xp.sum(), "of", len(val))

print("test rows with empty pred_fpl_xp", test_out["pred_fpl_xp"].isna().sum(), "of", len(test_out))
print("means on test rows")
print("total_points", test_out["total_points"].mean())
for column in PRED_COLUMNS:
    print(column, test_out[column].mean())

print("rows in results/tuning.csv", len(tuning))
print("rows in results/val_preds.csv", len(val_out))
print("rows in results/test_preds.csv", len(test_out))
