import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

MODELS = ["last5", "fpl_xp", "ridge", "single_gb", "two_stage"]
MAIN_MODELS = ["last5", "ridge", "single_gb", "two_stage"]
OTHER_MODELS = ["last5", "fpl_xp", "ridge", "single_gb"]
POSITIONS = ["GK", "DEF", "MID", "FWD"]
PREMIUM_VALUE = 9.0

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

rows = pd.read_csv("results/test_preds.csv")
val = pd.read_csv("results/val_preds.csv")
tuning = pd.read_csv("results/tuning.csv")

aggregation = {"position": "first", "minutes": "sum", "played60": "max", "total_points": "sum",
               "pred_last5": "sum", "pred_fpl_xp": "first", "pred_ridge": "sum",
               "pred_single_gb": "sum", "pred_two_stage": "sum", "sampled": "max", "value": "first"}
all_test = rows.groupby(["element", "gw"]).agg(aggregation)
all_test = all_test.reset_index()
test = all_test[all_test["sampled"] == 1]
test = test.reset_index(drop=True)
print("all eligible fixture rows", len(rows), "player gameweek rows", len(all_test))
print("sampled player gameweek rows", len(test))
print("rows with pred_fpl_xp", test["pred_fpl_xp"].notna().sum())

metric_rows = []
for model in MAIN_MODELS:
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

xp_test = test[test["pred_fpl_xp"].notna()]
metric_rows = []
for model in MODELS:
    errors = xp_test["pred_" + model] - xp_test["total_points"]
    abs_errors = errors.abs()
    mae = abs_errors.mean()
    squared_errors = errors ** 2
    rmse = np.sqrt(squared_errors.mean())
    metric_rows.append({"model": model, "mae": mae, "rmse": rmse})
test_metrics_xp = pd.DataFrame(metric_rows)
test_metrics_xp.to_csv("results/test_metrics_xp.csv", index=False)
print("test_metrics_xp on rows", len(xp_test))
print(test_metrics_xp)

position_rows = []
for position in POSITIONS:
    position_row = {"position": position}
    for model in MODELS:
        column = "pred_" + model
        data = test[(test["position"] == position) & (test[column].notna())]
        errors = data[column] - data["total_points"]
        abs_errors = errors.abs()
        position_row[model] = abs_errors.mean()
    position_rows.append(position_row)
position_mae = pd.DataFrame(position_rows)
position_mae.to_csv("results/position_mae.csv", index=False)
print("position_mae")
print(position_mae)

top_rows = []
for model in MODELS:
    column = "pred_" + model
    data = test[test[column].notna()]
    for gw in sorted(data["gw"].unique()):
        for position in POSITIONS:
            everyone = test[(test["gw"] == gw) & (test["position"] == position)]
            if len(everyone) < 5:
                continue
            actual_points = everyone["total_points"].sort_values(ascending=False)
            actual_sorted = actual_points.values
            threshold = actual_sorted[4]
            group = data[(data["gw"] == gw) & (data["position"] == position)]
            ranked = group.sort_values([column, "element"], ascending=[False, True])
            picks = ranked.head(5)
            hits = (picks["total_points"] >= threshold).sum()
            top_rows.append({"model": model, "position": position, "gw": gw, "precision": hits / 5})
top = pd.DataFrame(top_rows)

top5_rows = []
for model in MODELS:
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
        ["val regular", val[val["regular"] == 1], "results/significance_val.csv"],
        ["all eligible test", all_test, "results/robust_significance.csv"]]
for item in sets:
    name = item[0]
    data_all = item[1]
    path = item[2]
    sig_rows = []
    for model in OTHER_MODELS:
        column = "pred_" + model
        data = data_all[data_all[column].notna()]
        diff_model = data[column] - data["total_points"]
        error_model = diff_model.abs()
        diff_two_stage = data["pred_two_stage"] - data["total_points"]
        error_two_stage = diff_two_stage.abs()
        statistic, p_value = wilcoxon(error_model, error_two_stage)
        mae_model = error_model.mean()
        mae_two_stage = error_two_stage.mean()
        sig_rows.append({"model": model, "n": len(data), "mae_model": mae_model, "mae_two_stage": mae_two_stage,
                         "difference": mae_model - mae_two_stage, "p_value": p_value})
    significance = pd.DataFrame(sig_rows)
    significance.to_csv(path, index=False)
    print("significance", name)
    print(significance)

metric_rows = []
for model in MAIN_MODELS:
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
    column = "pred_" + model
    data = premium[premium[column].notna()]
    errors = data[column] - data["total_points"]
    abs_errors = errors.abs()
    metric_rows.append({"model": model, "mae": abs_errors.mean(), "rows": len(data), "players": data["element"].nunique()})
premium_metrics = pd.DataFrame(metric_rows)
premium_metrics.to_csv("results/premium_metrics.csv", index=False)
print("premium_metrics")
print(premium_metrics)

error_rows = []
for model in MODELS:
    column = "pred_" + model
    data = test[test[column].notna()]
    for played in [1, 0]:
        group = data[data["played60"] == played]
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
for i in range(len(MAIN_MODELS)):
    model = MAIN_MODELS[i]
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
