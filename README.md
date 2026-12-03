# FPL Points Predictor

This project predicts how many Fantasy Premier League points each player will score in the next gameweek (one number per player), and ranks players within each position. We compare five models: a last-5-gameweeks average, FPL's own expected points (xP), ridge regression, a single gradient boosting model, and a two-stage model that first predicts the chance a player plays 60+ minutes and then predicts his points.

## Team

Krishna Balaji, Ameya Jangam, Yashwin Agrawal, Chirag Seth

## How to run

```
pip install -r requirements.txt
python 01_data.py
python 02_features.py
python 03_train.py
python 04_evaluate.py
```

## Data

- Source: [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) on GitHub, seasons 2016-17 to 2026-27. One row per player per fixture.
- Splits: train 2016-17 to 2024-25, validation 2025-26 (tuning is done on regular starters), test 2026-27 gameweeks 2 to 10 (the latest available in the source when we ran it).
- Test set: our own stratified random sample of 116 regular starters (15 GK, 40 DEF, 40 MID, 21 FWD, seed 42). Regular starters are players whose total starts are at least half of the finished gameweeks. Only 21 forwards met this rule, so we took all of them. The sample is saved in `data/test_set.csv` and `data/test_players.csv`.
- Features (only from earlier gameweeks): last 3 and last 5 gameweek averages of total points, minutes, expected goals, expected assists, bonus, threat and defensive contribution; price, position, home or away, fixture difficulty; and the opponent's goals conceded and xG conceded over their last 5 gameweeks.
- Note: FPL xP is missing (stored as 0) in some gameweeks, so it is compared only on gameweeks where it exists.

## Results

Test set, MAE and RMSE in points per player per gameweek:

| model | MAE | RMSE |
|---|---|---|
| last5 | 2.728 | 3.626 |
| ridge | 2.385 | 3.260 |
| single_gb | 2.356 | 3.221 |
| two_stage | 2.343 | 3.239 |

Paired Wilcoxon signed-rank test on absolute errors, two_stage against each other model (difference = MAE of the model minus MAE of two_stage; fpl_xp is compared only on the 463 rows where xP exists):

| model | n | MAE model | MAE two_stage | difference | p value |
|---|---|---|---|---|---|
| last5 | 1041 | 2.728 | 2.343 | 0.385 | 7.5e-12 |
| fpl_xp | 463 | 1.994 | 2.438 | -0.444 | 2.7e-09 |
| ridge | 1041 | 2.385 | 2.343 | 0.042 | 0.018 |
| single_gb | 1041 | 2.356 | 2.343 | 0.013 | 0.247 |

## Files

- `01_data.py`: downloads the raw files and builds `data/clean/all_gws.csv`.
- `02_features.py`: builds the features, draws the test sample, writes `data/clean/features.csv`, `data/test_set.csv` and `data/test_players.csv`.
- `03_train.py`: tunes ridge, single_gb and two_stage on the validation season, retrains on train plus validation, and saves predictions.
- `04_evaluate.py`: makes every table and plot below from the saved predictions.
- `requirements.txt`: Python packages needed.
- `results/tuning.csv`: validation MAE for every setting tried.
- `results/tuning_best.csv`: best setting per model.
- `results/val_preds.csv`: validation predictions of all models.
- `results/test_preds.csv`: test predictions of all models.
- `results/test_metrics.csv`: test MAE and RMSE for last5, ridge, single_gb, two_stage.
- `results/test_metrics_xp.csv`: MAE and RMSE of all five models on the rows where xP exists.
- `results/position_mae.csv`: MAE per model per position.
- `results/top5.csv`: top 5 precision per model and position.
- `results/significance.csv`: Wilcoxon tests on the test set.
- `results/significance_val.csv`: Wilcoxon tests on validation rows of regular starters.
- `results/error_by_played60.csv`: MAE for players who played 60+ minutes and those who did not.
- `results/mae_by_model.png`: bar chart of test MAE by model.
- `results/mae_by_position.png`: bar chart of test MAE by position and model.
- `results/pred_vs_actual.png`: two_stage predicted against actual points.
