# FPL Points Predictor

CS 441 final project. We predict how many FPL points a player will score in the next gameweek and compare a few models: last 5 gameweek average, FPL's own xP, ridge regression, gradient boosting, and a two-stage model (chance of playing 60+ minutes, then points if he does).

Team: Krishna Balaji, Ameya Jangam, Yashwin Agrawal, Chirag Seth

## Running it

pip install -r requirements.txt
python 01_data.py
python 02_features.py
python 03_train.py
python 04_evaluate.py

01 downloads the data, 02 builds features and the test set, 03 trains and tunes the models, 04 makes the tables and plots in results/.

## Data

Data comes from https://github.com/vaastav/Fantasy-Premier-League (2016-17 to 2026-27).

- train: 2016-17 to 2024-25
- validation: 2025-26
- test: 2026-27 gameweeks 2 to 10

Our test set is a random sample of 116 regular starters from 2026-27 (data/test_set.csv). We also check on all 230 regular starters (data/test_set_all.csv).

## Results

Test MAE (116 sampled players):

| model | MAE | RMSE |
|---|---|---|
| last5 | 2.73 | 3.63 |
| ridge | 2.39 | 3.26 |
| single_gb | 2.36 | 3.22 |
| two_stage | 2.34 | 3.24 |

Test MAE (all 230 regular starters):

| model | MAE | RMSE |
|---|---|---|
| last5 | 2.61 | 3.53 |
| ridge | 2.28 | 3.12 |
| single_gb | 2.25 | 3.09 |
| two_stage | 2.23 | 3.09 |

Significance tests and the other results are in results/.
