import os
import requests
import pandas as pd
import numpy as np

BASE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
SEASONS = ["2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
FILES = ["gws/merged_gw.csv", "fixtures.csv", "teams.csv", "players_raw.csv"]
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
COLUMNS = ["season", "gw", "element", "name", "position", "team", "opponent_team", "fixture", "kickoff_time", "was_home",
           "minutes", "starts", "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded", "bonus",
           "threat", "expected_goals", "expected_assists", "expected_goals_conceded", "defensive_contribution",
           "value", "xP", "team_h_difficulty", "team_a_difficulty"]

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

    if os.path.exists(folder + "teams.csv"):
        teams = pd.read_csv(folder + "teams.csv", encoding="utf-8", encoding_errors="replace")
        team_names = {}
        for i in range(len(teams)):
            team_names[teams["id"].iloc[i]] = teams["name"].iloc[i]
        df["opponent_team"] = df["opponent_team"].map(team_names)
    else:
        team_names = {}

    if "team" not in df.columns:
        team_map = players[["id", "team"]]
        team_map = team_map.rename(columns={"id": "element"})
        df = df.merge(team_map, on="element", how="left")
        if len(team_names) > 0:
            df["team"] = df["team"].map(team_names)

    if os.path.exists(folder + "fixtures.csv"):
        fixtures = pd.read_csv(folder + "fixtures.csv", encoding="utf-8", encoding_errors="replace")
        fixtures = fixtures[["id", "team_h_difficulty", "team_a_difficulty"]]
        fixtures = fixtures.rename(columns={"id": "fixture"})
        df = df.merge(fixtures, on="fixture", how="left")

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
    print("missing values", season)
    missing = season_rows.isna().sum()
    print(missing)
