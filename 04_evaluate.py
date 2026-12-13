import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

SEED = 42
TEST_SEASON = "2026-27"
N_BOOT = 2000
MODELS = ["last5", "ridge", "single_gb", "two_stage"]
OTHER_MODELS = ["last5", "ridge", "single_gb"]
POSITIONS = ["GK", "DEF", "MID", "FWD"]
PREMIUM_VALUE = 9.0

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

rows = pd.read_csv("results/test_preds.csv")
val = pd.read_csv("results/val_preds.csv")
tuning = pd.read_csv("results/tuning.csv")

aggregation = {"position": "first", "minutes": "sum", "played60": "max", "total_points": "sum",
               "pred_last5": "sum", "pred_ridge": "sum", "pred_single_gb": "sum",
               "pred_two_stage": "sum", "sampled": "max", "value": "first"}
all_test = rows.groupby(["element", "gw"]).agg(aggregation)
all_test = all_test.reset_index()
test = all_test[all_test["sampled"] == 1]
test = test.reset_index(drop=True)
print("all eligible fixture rows", len(rows), "player gameweek rows", len(all_test))
print("sampled player gameweek rows", len(test))

val_regular = val[val["regular"] == 1]
val_aggregation = {"total_points": "sum", "pred_last5": "sum", "pred_ridge": "sum",
                   "pred_single_gb": "sum", "pred_two_stage": "sum"}
val_test = val_regular.groupby(["element", "gw"]).agg(val_aggregation)
val_test = val_test.reset_index()
print("val regular fixture rows", len(val_regular), "player gameweek rows", len(val_test))

metric_rows = []
for model in MODELS:
    errors = test["pred_" + model] - test["total_points"]
    abs_errors = errors.abs()
    mae = abs_errors.mean()
    squared_errors = errors ** 2
    rmse = np.sqrt(squared_errors.mean())
    metric_rows.append({"model": model, "mae": mae, "rmse": rmse})
test_metrics = pd.DataFrame(metric_rows)
test_metrics.to_csv("results/test_metrics.csv", index=False)
print("test_metrics")
print(test_metrics)

position_rows = []
for position in POSITIONS:
    position_row = {"position": position}
    data = test[test["position"] == position]
    for model in MODELS:
        errors = data["pred_" + model] - data["total_points"]
        abs_errors = errors.abs()
        position_row[model] = abs_errors.mean()
    position_rows.append(position_row)
position_mae = pd.DataFrame(position_rows)
position_mae.to_csv("results/position_mae.csv", index=False)
print("position_mae")
print(position_mae)

top_rows = []
for gw in sorted(test["gw"].unique()):
    for position in POSITIONS:
        group = test[(test["gw"] == gw) & (test["position"] == position)]
        if len(group) < 5:
            continue
        actual_points = group["total_points"].sort_values(ascending=False)
        actual_sorted = actual_points.values
        threshold = actual_sorted[4]
        for model in MODELS:
            column = "pred_" + model
            ranked = group.sort_values([column, "element"], ascending=[False, True])
            picks = ranked.head(5)
            hits = (picks["total_points"] >= threshold).sum()
            top_rows.append({"model": model, "position": position, "gw": gw, "precision": hits / 5})
        qualifiers = (group["total_points"] >= threshold).sum()
        top_rows.append({"model": "random", "position": position, "gw": gw, "precision": qualifiers / len(group)})
top = pd.DataFrame(top_rows)

top5_rows = []
for model in MODELS + ["random"]:
    model_top = top[top["model"] == model]
    for position in POSITIONS:
        position_top = model_top[model_top["position"] == position]
        top5_rows.append({"model": model, "position": position, "precision": position_top["precision"].mean()})
    top5_rows.append({"model": model, "position": "overall", "precision": model_top["precision"].mean()})
top5 = pd.DataFrame(top5_rows)
top5.to_csv("results/top5.csv", index=False)
print("top5")
print(top5)

sets = [["test", test, "results/significance.csv"],
        ["val regular", val_test, "results/significance_val.csv"],
        ["all eligible test", all_test, "results/robust_significance.csv"]]
for item in sets:
    name = item[0]
    data = item[1]
    path = item[2]
    diff_two_stage = data["pred_two_stage"] - data["total_points"]
    error_two_stage = diff_two_stage.abs()
    sig_rows = []
    p_values = []
    for model in OTHER_MODELS:
        diff_model = data["pred_" + model] - data["total_points"]
        error_model = diff_model.abs()
        statistic, p_value = wilcoxon(error_model, error_two_stage)
        mae_model = error_model.mean()
        mae_two_stage = error_two_stage.mean()
        sig_rows.append({"model": model, "n": len(data), "mae_model": mae_model, "mae_two_stage": mae_two_stage,
                         "difference": mae_model - mae_two_stage, "p_value": p_value})
        p_values.append(p_value)

    order = np.argsort(p_values)
    running = 0.0
    for rank in range(len(order)):
        index = order[rank]
        adjusted = (len(order) - rank) * p_values[index]
        if adjusted > running:
            running = adjusted
        if running > 1.0:
            sig_rows[index]["p_holm"] = 1.0
        else:
            sig_rows[index]["p_holm"] = running

    boot_data = data[["element", "total_points"]].copy()
    boot_data["abs_two_stage"] = error_two_stage
    for model in OTHER_MODELS:
        diff_model = data["pred_" + model] - data["total_points"]
        boot_data["abs_" + model] = diff_model.abs()
    player_sums = boot_data.groupby("element")[["abs_two_stage", "abs_last5", "abs_ridge", "abs_single_gb"]].sum()
    player_counts = boot_data.groupby("element")["total_points"].count()
    number_of_players = len(player_counts)
    rng = np.random.default_rng(SEED)
    boot_index = rng.integers(0, number_of_players, size=(N_BOOT, number_of_players))
    boot_counts = player_counts.values[boot_index].sum(axis=1)
    boot_two_stage = player_sums["abs_two_stage"].values[boot_index].sum(axis=1)
    for sig_row in sig_rows:
        boot_model = player_sums["abs_" + sig_row["model"]].values[boot_index].sum(axis=1)
        boot_diff = boot_model / boot_counts - boot_two_stage / boot_counts
        sig_row["ci_low"] = np.percentile(boot_diff, 2.5)
        sig_row["ci_high"] = np.percentile(boot_diff, 97.5)

    significance = pd.DataFrame(sig_rows)
    significance = significance[["model", "n", "mae_model", "mae_two_stage", "difference", "p_value", "p_holm", "ci_low", "ci_high"]]
    significance.to_csv(path, index=False)
    print("significance", name, "players", number_of_players)
    print(significance)

metric_rows = []
for model in MODELS:
    errors = all_test["pred_" + model] - all_test["total_points"]
    abs_errors = errors.abs()
    mae = abs_errors.mean()
    squared_errors = errors ** 2
    rmse = np.sqrt(squared_errors.mean())
    metric_rows.append({"model": model, "mae": mae, "rmse": rmse, "rows": len(all_test), "players": all_test["element"].nunique()})
robust_metrics = pd.DataFrame(metric_rows)
robust_metrics.to_csv("results/robust_metrics.csv", index=False)
print("robust_metrics")
print(robust_metrics)

premium = all_test[all_test["value"] >= PREMIUM_VALUE]
metric_rows = []
for model in MODELS:
    errors = premium["pred_" + model] - premium["total_points"]
    abs_errors = errors.abs()
    metric_rows.append({"model": model, "mae": abs_errors.mean(), "rows": len(premium), "players": premium["element"].nunique()})
premium_metrics = pd.DataFrame(metric_rows)
premium_metrics.to_csv("results/premium_metrics.csv", index=False)
print("premium_metrics")
print(premium_metrics)

error_rows = []
for model in MODELS:
    column = "pred_" + model
    for played in [1, 0]:
        group = test[test["played60"] == played]
        errors = group[column] - group["total_points"]
        abs_errors = errors.abs()
        error_rows.append({"model": model, "played60": played, "n": len(group), "mae": abs_errors.mean()})
error_by_played60 = pd.DataFrame(error_rows)
error_by_played60.to_csv("results/error_by_played60.csv", index=False)
print("error_by_played60")
print(error_by_played60)

tuning_best = tuning.sort_values("val_mae_regular")
tuning_best = tuning_best.drop_duplicates(subset="model", keep="first")
tuning_best = tuning_best[["model", "alpha", "max_depth", "learning_rate", "max_iter", "val_mae_regular", "val_mae_all"]]
tuning_best = tuning_best.reset_index(drop=True)
tuning_best.to_csv("results/tuning_best.csv", index=False)
print("tuning_best")
print(tuning_best)

all_gws = pd.read_csv("data/clean/all_gws.csv", usecols=["season", "gw", "element", "total_points", "minutes", "xP"], low_memory=False)
xp_rows = all_gws[all_gws["season"] == TEST_SEASON]
xp_aggregation = {"total_points": "sum", "minutes": "sum", "xP": "first"}
weekly = xp_rows.groupby(["element", "gw"]).agg(xp_aggregation)
weekly = weekly.reset_index()
weekly = weekly.sort_values(["element", "gw"])
weekly = weekly.reset_index(drop=True)

grouped = weekly.groupby("element")
weekly["previous"] = grouped["total_points"].shift(1)
previous_grouped = weekly.groupby("element")["previous"]
roller = previous_grouped.rolling(4, min_periods=1)
means = roller.mean()
means = means.reset_index(level=0, drop=True)
weekly["prior4"] = means

current_grouped = weekly.groupby("element")["total_points"]
roller = current_grouped.rolling(4, min_periods=1)
means = roller.mean()
means = means.reset_index(level=0, drop=True)
weekly["incl4"] = means

xp_range = weekly.groupby("gw")["xP"].agg(["min", "max"])
check_data = weekly[(weekly["minutes"] > 0) & (weekly["prior4"].notna())]
leak_rows = []
for gw in sorted(check_data["gw"].unique()):
    if xp_range.loc[gw, "min"] == 0 and xp_range.loc[gw, "max"] == 0:
        continue
    group = check_data[check_data["gw"] == gw]
    corr_prior4 = group["xP"].corr(group["prior4"])
    corr_incl4 = group["xP"].corr(group["incl4"])
    leak_rows.append({"gw": gw, "n": len(group), "corr_prior4": corr_prior4, "corr_incl4": corr_incl4})
xp_leak_check = pd.DataFrame(leak_rows)
xp_leak_check.to_csv("results/xp_leak_check.csv", index=False)
print("xp_leak_check")
print(xp_leak_check)

plt.figure()
plt.bar(test_metrics["model"], test_metrics["mae"])
plt.xlabel("model")
plt.ylabel("MAE")
plt.title("Test MAE by model")
plt.savefig("results/mae_by_model.png")
plt.close()

plt.figure()
positions_x = np.arange(len(POSITIONS))
width = 0.2
for i in range(len(MODELS)):
    model = MODELS[i]
    plt.bar(positions_x + i * width, position_mae[model], width, label=model)
plt.xticks(positions_x + 1.5 * width, POSITIONS)
plt.xlabel("position")
plt.ylabel("MAE")
plt.title("Test MAE by position")
plt.legend()
plt.savefig("results/mae_by_position.png")
plt.close()

plt.figure()
plt.scatter(test["pred_two_stage"], test["total_points"], s=10)
low = min(test["pred_two_stage"].min(), test["total_points"].min())
high = max(test["pred_two_stage"].max(), test["total_points"].max())
plt.plot([low, high], [low, high], color="red")
plt.xlabel("predicted points (two_stage)")
plt.ylabel("actual points")
plt.title("two_stage predicted vs actual")
plt.savefig("results/pred_vs_actual.png")
plt.close()
