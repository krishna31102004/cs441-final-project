import pandas as pd
import numpy as np

SEED = 42
TEST_SEASON = "2026-27"
VAL_SEASON = "2025-26"
SAMPLE_SIZES = {"GK": 15, "DEF": 40, "MID": 40, "FWD": 25}
ROLL_COLUMNS = ["total_points", "minutes", "expected_goals", "expected_assists", "bonus", "threat", "defensive_contribution"]
BASE_COLUMNS = ["season", "gw", "fixture", "element", "name", "position", "team", "opponent_team", "was_home",
                "difficulty", "value", "xP", "minutes", "played60", "total_points", "split", "sampled"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

df = pd.read_csv("data/clean/all_gws.csv", low_memory=False)

df["position"] = df["position"].replace({"GKP": "GK"})
df = df[df["position"].isin(["GK", "DEF", "MID", "FWD"])]
df = df.reset_index(drop=True)

df["played60"] = np.where(df["minutes"] >= 60, 1, 0)
df["difficulty"] = np.where(df["was_home"] == True, df["team_h_difficulty"], df["team_a_difficulty"])

player_keys = ["season", "element", "gw"]
weekly = df.groupby(player_keys)[ROLL_COLUMNS].sum(min_count=1)
weekly = weekly.reset_index()
weekly = weekly.sort_values(player_keys)
weekly = weekly.reset_index(drop=True)

player_feature_names = []
for column in ROLL_COLUMNS:
    grouped = weekly.groupby(["season", "element"])
    weekly["previous"] = grouped[column].shift(1)
    previous_grouped = weekly.groupby(["season", "element"])["previous"]
    for window in [3, 5]:
        roller = previous_grouped.rolling(window, min_periods=1)
        means = roller.mean()
        means = means.reset_index(level=[0, 1], drop=True)
        name = column + "_last" + str(window)
        weekly[name] = means
        player_feature_names.append(name)

weekly = weekly[player_keys + player_feature_names]
df = df.merge(weekly, on=player_keys, how="left")

df["goals_conceded_team"] = np.where(df["was_home"] == True, df["team_a_score"], df["team_h_score"])
team_keys = ["season", "fixture", "team"]
team_fixtures = df.groupby(team_keys)[["gw", "opponent_team", "goals_conceded_team"]].first()
team_fixtures = team_fixtures.reset_index()
team_xg = df.groupby(team_keys)["expected_goals"].sum(min_count=1)
team_xg = team_xg.reset_index()
team_xg = team_xg.rename(columns={"expected_goals": "xg_for"})
team_fixtures = team_fixtures.merge(team_xg, on=team_keys, how="left")

other_xg = team_fixtures[["season", "fixture", "team", "xg_for"]]
other_xg = other_xg.rename(columns={"team": "opponent_team", "xg_for": "xg_conceded_team"})
team_fixtures = team_fixtures.merge(other_xg, on=["season", "fixture", "opponent_team"], how="left")

team_weekly = team_fixtures.groupby(["season", "team", "gw"])[["goals_conceded_team", "xg_conceded_team"]].sum(min_count=1)
team_weekly = team_weekly.reset_index()
team_weekly = team_weekly.sort_values(["season", "team", "gw"])
team_weekly = team_weekly.reset_index(drop=True)

opp_feature_names = ["opp_goals_conceded_last5", "opp_xg_conceded_last5"]
source_names = ["goals_conceded_team", "xg_conceded_team"]
for i in range(2):
    source = source_names[i]
    grouped = team_weekly.groupby(["season", "team"])
    team_weekly["previous"] = grouped[source].shift(1)
    previous_grouped = team_weekly.groupby(["season", "team"])["previous"]
    roller = previous_grouped.rolling(5, min_periods=1)
    means = roller.mean()
    means = means.reset_index(level=[0, 1], drop=True)
    team_weekly[opp_feature_names[i]] = means

team_weekly = team_weekly[["season", "team", "gw"] + opp_feature_names]
team_weekly = team_weekly.rename(columns={"team": "opponent_team"})
df = df.merge(team_weekly, on=["season", "gw", "opponent_team"], how="left")

feature_names = player_feature_names + opp_feature_names

df["split"] = "train"
df.loc[df["season"] == VAL_SEASON, "split"] = "val"
df.loc[df["season"] == TEST_SEASON, "split"] = "test"

test_fixtures = pd.read_csv("data/raw/" + TEST_SEASON + "/fixtures.csv")
finished_by_gw = test_fixtures.groupby("event")["finished"].all()
finished_gws = finished_by_gw[finished_by_gw == True].index
is_test = df["split"] == "test"
keep_test = df["gw"].isin(finished_gws)
df = df[(~is_test) | keep_test]
df = df.reset_index(drop=True)
number_of_gws = len(finished_gws)

test_rows = df[df["split"] == "test"]
starts = test_rows.groupby("element")["starts"].sum()
starts = starts.reset_index()
players = test_rows[["element", "name", "position"]]
players = players.drop_duplicates(subset="element")
players = players.merge(starts, on="element", how="left")
eligible = players[players["starts"] >= number_of_gws / 2]
eligible = eligible.sort_values("element")

rng = np.random.default_rng(SEED)
sampled_ids = []
print("eligible and sampled players per position")
for position in ["GK", "DEF", "MID", "FWD"]:
    position_ids = eligible[eligible["position"] == position]["element"].values
    size = SAMPLE_SIZES[position]
    if len(position_ids) < size:
        print("not enough eligible", position, "wanted", size, "have", len(position_ids))
        size = len(position_ids)
    chosen = rng.choice(position_ids, size=size, replace=False)
    for element in chosen:
        sampled_ids.append(element)
    print(position, len(position_ids), len(chosen))

test_players = players[players["element"].isin(sampled_ids)]
test_players = test_players[["element", "name", "position"]]
test_players = test_players.sort_values("element")
test_players.to_csv("data/clean/test_players.csv", index=False)

df = df[df["total_points_last5"].notna()]
is_test = df["split"] == "test"
is_eligible = df["element"].isin(eligible["element"])
df = df[(~is_test) | is_eligible]
df = df.reset_index(drop=True)

is_test = df["split"] == "test"
is_sampled = df["element"].isin(sampled_ids)
df["sampled"] = np.nan
df.loc[is_test, "sampled"] = 0
df.loc[is_test & is_sampled, "sampled"] = 1
df["sampled"] = df["sampled"].astype("Int64")

features = df[BASE_COLUMNS + feature_names]
features.to_csv("data/clean/features.csv", index=False)

print("rows per split")
print(features["split"].value_counts())
test_features = features[features["split"] == "test"]
print("test gameweeks", number_of_gws)
print("test rows", len(test_features))

for split in ["train", "val", "test"]:
    split_rows = features[features["split"] == split]
    missing = split_rows[feature_names].isna().sum()
    print("missing values per feature", split)
    print(missing)

example_id = sampled_ids[0]
example = test_features[test_features["element"] == example_id]
example = example.sort_values(["gw", "fixture"])
show = ["gw", "name", "total_points", "total_points_last3", "total_points_last5", "minutes_last3",
        "expected_goals_last3", "opp_goals_conceded_last5", "opp_xg_conceded_last5"]
print("example player, features next to actual points")
print(example[show].head(5))

test_set_all = features[features["split"] == "test"]
test_set_all.to_csv("data/test_set_all.csv", index=False)
test_set = test_set_all[test_set_all["sampled"] == 1]
test_set = test_set.drop(columns="sampled")
test_set.to_csv("data/test_set.csv", index=False)
test_players.to_csv("data/test_players.csv", index=False)
print("eligible players per position")
print(eligible["position"].value_counts())
print("test rows sampled", len(test_set), "players", test_set["element"].nunique())
print("test rows all eligible", len(test_set_all), "players", test_set_all["element"].nunique())
print("data/test_players.csv rows", len(test_players))
