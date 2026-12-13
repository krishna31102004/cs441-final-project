import os
import requests
import pandas as pd
import numpy as np

BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/7ca01d3821a68ced454cd1f2195be40ed697629b/data/"
SEASONS = ["2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
FILES = ["gws/merged_gw.csv", "fixtures.csv", "teams.csv", "players_raw.csv"]
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
COLUMNS = ["season", "gw", "element", "name", "position", "team", "opponent_team", "fixture", "kickoff_time", "was_home",
           "minutes", "starts", "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded", "bonus",
           "threat", "expected_goals", "expected_assists", "expected_goals_conceded", "defensive_contribution",
           "value", "xP", "team_h_difficulty", "team_a_difficulty", "team_h_score", "team_a_score"]

os.makedirs("data/clean", exist_ok=True)

for season in SEASONS:
    os.makedirs("data/raw/" + season + "/gws", exist_ok=True)
    for file_name in FILES:
        path = "data/raw/" + season + "/" + file_name
        if os.path.exists(path):
            continue
        url = BASE_URL + season + "/" + file_name
        try:
            response = requests.get(url, timeout=60)
        except requests.exceptions.RequestException:
            print("download failed", season, file_name)
            continue
        if response.status_code != 200:
            print("not available", season, file_name, response.status_code)
            continue
        out = open(path, "wb")
        out.write(response.content)
        out.close()
        print("downloaded", season, file_name)

all_seasons = []

for season in SEASONS:
    folder = "data/raw/" + season + "/"
    df = pd.read_csv(folder + "gws/merged_gw.csv", encoding="utf-8", encoding_errors="replace", low_memory=False)
    players = pd.read_csv(folder + "players_raw.csv", encoding="utf-8", encoding_errors="replace", low_memory=False)

    raw = df.copy()
    df["season"] = season
    df["gw"] = df["round"]
    if season == "2019-20":
        restart = df["gw"] >= 39
        df.loc[restart, "gw"] = df.loc[restart, "gw"] - 9

    df = df.sort_values(["element", "gw"])
    df = df.drop_duplicates(subset=["element", "fixture"], keep="last")

    if "position" not in df.columns:
        position_map = players[["id", "element_type"]]
        position_map = position_map.rename(columns={"id": "element"})
        position_map["position"] = position_map["element_type"].map(POSITIONS)
        position_map = position_map[["element", "position"]]
        df = df.merge(position_map, on="element", how="left")
    df["position"] = df["position"].replace({"GKP": "GK"})
    df = df[df["position"].isin(["GK", "DEF", "MID", "FWD"])]

    df = df.drop(columns=["team", "opponent_team", "team_h_score", "team_a_score"], errors="ignore")

    if os.path.exists(folder + "fixtures.csv"):
        fixtures = pd.read_csv(folder + "fixtures.csv", encoding="utf-8", encoding_errors="replace")
        fixtures = fixtures[["id", "team_h", "team_a", "team_h_score", "team_a_score", "team_h_difficulty", "team_a_difficulty"]]
        fixtures = fixtures.rename(columns={"id": "fixture"})
    else:
        away_rows = raw[raw["was_home"] == False]
        home_rows = raw[raw["was_home"] == True]
        home_teams = away_rows.groupby("fixture")["opponent_team"].first()
        home_teams = home_teams.reset_index()
        home_teams = home_teams.rename(columns={"opponent_team": "team_h"})
        away_teams = home_rows.groupby("fixture")["opponent_team"].first()
        away_teams = away_teams.reset_index()
        away_teams = away_teams.rename(columns={"opponent_team": "team_a"})
        scores = raw.groupby("fixture")[["team_h_score", "team_a_score"]].first()
        scores = scores.reset_index()
        fixtures = home_teams.merge(away_teams, on="fixture", how="outer")
        fixtures = fixtures.merge(scores, on="fixture", how="left")

    df = df.merge(fixtures, on="fixture", how="left")
    df["team"] = np.where(df["was_home"] == True, df["team_h"], df["team_a"])
    df["opponent_team"] = np.where(df["was_home"] == True, df["team_a"], df["team_h"])

    for column in COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    df["value"] = df["value"] / 10
    df = df[COLUMNS]
    all_seasons.append(df)

all_gws = pd.concat(all_seasons, ignore_index=True)
all_gws.to_csv("data/clean/all_gws.csv", index=False)

print("rows per season")
season_counts = all_gws["season"].value_counts()
season_counts = season_counts.sort_index()
print(season_counts)

for season in SEASONS:
    season_rows = all_gws[all_gws["season"] == season]
    missing_team = season_rows["team"].isna().sum()
    missing_opponent = season_rows["opponent_team"].isna().sum()
    print("missing team", season, missing_team)
    print("missing opponent_team", season, missing_opponent)
    print("missing values", season)
    missing = season_rows.isna().sum()
    print(missing)
