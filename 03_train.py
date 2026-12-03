import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error

SEED = 42
FEATURES = ["total_points_last3", "total_points_last5", "minutes_last3", "minutes_last5",
            "expected_goals_last3", "expected_goals_last5", "expected_assists_last3", "expected_assists_last5",
            "bonus_last3", "bonus_last5", "threat_last3", "threat_last5",
            "defensive_contribution_last3", "defensive_contribution_last5",
            "opp_goals_conceded_last5", "opp_xg_conceded_last5", "difficulty", "value", "was_home",
            "pos_GK", "pos_DEF", "pos_MID", "pos_FWD"]
KEEP_COLUMNS = ["season", "gw", "fixture", "element", "name", "position", "minutes", "played60", "total_points"]
POSITIONS = ["GK", "DEF", "MID", "FWD"]
ALPHAS = [0.1, 1, 10, 100]
DEPTHS = [3, 5, 8]
RATES = [0.05, 0.1]
ITERS = [200, 500]


def fit_two_stage(rows, max_depth, learning_rate, max_iter):
    classifier = HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=SEED)
    classifier.fit(rows[FEATURES], rows["played60"])
    regressors = {}
    for position in POSITIONS:
        position_rows = rows[(rows["position"] == position) & (rows["played60"] == 1)]
        regressor = HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=SEED)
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
            points_if_60[mask] = regressors[position].predict(rows[FEATURES][mask])
    prediction = p * points_if_60 + (1 - p) * low
    return p, prediction


df = pd.read_csv("data/clean/features.csv")
dummies = pd.get_dummies(df["position"], prefix="pos")
dummies = dummies.astype(int)
df = pd.concat([df, dummies], axis=1)
df["was_home"] = df["was_home"].astype(int)

train = df[df["split"] == "train"].reset_index(drop=True)
val = df[df["split"] == "val"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
print("rows train val test", len(train), len(val), len(test))

tuning_rows = []
best_mae = {}
best_setting = {}
best_val_preds = {}

for alpha in ALPHAS:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[FEATURES].fillna(0), train["total_points"])
    preds = model.predict(val[FEATURES].fillna(0))
    mae = mean_absolute_error(val["total_points"], preds)
    tuning_rows.append({"model": "ridge", "alpha": alpha, "max_depth": np.nan, "learning_rate": np.nan, "max_iter": np.nan, "val_mae": mae})
    print("ridge", alpha, mae)
    if "ridge" not in best_mae or mae < best_mae["ridge"]:
        best_mae["ridge"] = mae
        best_setting["ridge"] = {"alpha": alpha}
        best_val_preds["ridge"] = preds

for max_depth in DEPTHS:
    for learning_rate in RATES:
        for max_iter in ITERS:
            model = HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=SEED)
            model.fit(train[FEATURES], train["total_points"])
            preds = model.predict(val[FEATURES])
            mae = mean_absolute_error(val["total_points"], preds)
            tuning_rows.append({"model": "single_gb", "alpha": np.nan, "max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter, "val_mae": mae})
            print("single_gb", max_depth, learning_rate, max_iter, mae)
            if "single_gb" not in best_mae or mae < best_mae["single_gb"]:
                best_mae["single_gb"] = mae
                best_setting["single_gb"] = {"max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter}
                best_val_preds["single_gb"] = preds

            models = fit_two_stage(train, max_depth, learning_rate, max_iter)
            p, preds = predict_two_stage(models, val)
            mae = mean_absolute_error(val["total_points"], preds)
            tuning_rows.append({"model": "two_stage", "alpha": np.nan, "max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter, "val_mae": mae})
            print("two_stage", max_depth, learning_rate, max_iter, mae)
            if "two_stage" not in best_mae or mae < best_mae["two_stage"]:
                best_mae["two_stage"] = mae
                best_setting["two_stage"] = {"max_depth": max_depth, "learning_rate": learning_rate, "max_iter": max_iter}
                best_val_preds["two_stage"] = preds

tuning = pd.DataFrame(tuning_rows)
tuning = tuning[["model", "alpha", "max_depth", "learning_rate", "max_iter", "val_mae"]]
tuning.to_csv("results/tuning.csv", index=False)

val_out = val[KEEP_COLUMNS].copy()
val_out["pred_last5"] = val["total_points_last5"]
val_out["pred_fpl_xp"] = val["xP"]
val_out["pred_ridge"] = best_val_preds["ridge"]
val_out["pred_single_gb"] = best_val_preds["single_gb"]
val_out["pred_two_stage"] = best_val_preds["two_stage"]
val_out.to_csv("results/val_preds.csv", index=False)

train_val = pd.concat([train, val], ignore_index=True)

alpha = best_setting["ridge"]["alpha"]
ridge_final = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
ridge_final.fit(train_val[FEATURES].fillna(0), train_val["total_points"])

setting = best_setting["single_gb"]
single_final = HistGradientBoostingRegressor(max_depth=setting["max_depth"], learning_rate=setting["learning_rate"], max_iter=setting["max_iter"], random_state=SEED)
single_final.fit(train_val[FEATURES], train_val["total_points"])

setting = best_setting["two_stage"]
two_stage_final = fit_two_stage(train_val, setting["max_depth"], setting["learning_rate"], setting["max_iter"])
p, two_stage_preds = predict_two_stage(two_stage_final, test)

test_out = test[KEEP_COLUMNS].copy()
test_out["pred_last5"] = test["total_points_last5"]
test_out["pred_fpl_xp"] = test["xP"]
test_out["pred_ridge"] = ridge_final.predict(test[FEATURES].fillna(0))
test_out["pred_single_gb"] = single_final.predict(test[FEATURES])
test_out["pred_two_stage"] = two_stage_preds
test_out["p"] = p
test_out.to_csv("results/test_preds.csv", index=False)

print("best settings and val mae")
for name in ["ridge", "single_gb", "two_stage"]:
    print(name, best_setting[name], best_mae[name])

last5_mae = mean_absolute_error(val["total_points"], val["total_points_last5"])
print("last5 val mae", last5_mae)
has_xp = val["xP"].notna()
xp_rows = val[has_xp]
xp_mae = mean_absolute_error(xp_rows["total_points"], xp_rows["xP"])
print("fpl_xp val mae", xp_mae, "on rows", len(xp_rows), "of", len(val))

print("rows in results/tuning.csv", len(tuning))
print("rows in results/val_preds.csv", len(val_out))
print("rows in results/test_preds.csv", len(test_out))
