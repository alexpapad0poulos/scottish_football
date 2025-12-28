import pandas as pd
import os
from csv import QUOTE_NONE # Import constant for quoting


def apply_split(table_df, top_n=6):
    """
    Split table into top and bottom groups after Phase 1.
    Returns two lists of teams.
    """
    top = table_df.iloc[:top_n].index.tolist()
    bottom = table_df.iloc[top_n:].index.tolist()
    return top, bottom

def get_pre_split_matches(matches_df, matches_per_team=33):

    home_teams = matches_df['home'].dropna().astype(str)
    away_teams = matches_df['away'].dropna().astype(str)
    n_teams = len(set(home_teams) | set(away_teams))
    total_pre_split_matches = (n_teams * matches_per_team) // 2
    return matches_df.iloc[:total_pre_split_matches].copy()


def encode_teams(matches_df):
    home_teams = matches_df['home'].dropna().astype(str)
    away_teams = matches_df['away'].dropna().astype(str)
    teams = sorted(set(home_teams) | set(away_teams))
    team_to_idx = {team: i for i, team in enumerate(teams)}
    idx_to_team = {i: team for team, i in team_to_idx.items()}

    matches_df['home_idx'] = matches_df['home'].map(team_to_idx)
    matches_df['away_idx'] = matches_df['away'].map(team_to_idx)

    return teams, matches_df, team_to_idx, idx_to_team

def encode_with_existing_mapping(df, team_to_idx):
    df = df.copy()
    df['home_idx'] = df['home'].map(team_to_idx)
    df['away_idx'] = df['away'].map(team_to_idx)
    return df

def encode_teams_multi_season(csv_dir):
    all_matches = []
    for fname in os.listdir(csv_dir):
        if fname.endswith(".csv"):
        #if fname == "scotland_200607.csv":
            df = pd.read_csv(os.path.join(csv_dir, fname),engine ='python', encoding='utf-8', 
                     encoding_errors='replace', on_bad_lines='skip',
                     quoting=QUOTE_NONE)
            print('Loaded:', fname)
            all_matches.append(df)
    combined = pd.concat(all_matches, ignore_index=True)
    
    # global team index
    teams = sorted(pd.concat([combined['HomeTeam'].astype(str), combined['AwayTeam'].astype(str)]).unique())
    team_to_idx = {team: i for i, team in enumerate(teams)}
    idx_to_team = {i: team for team, i in team_to_idx.items()}

    # encode each season individually
    season_matches_encoded = []
    for df in all_matches:
        df['home_idx'] = df['HomeTeam'].map(team_to_idx)
        df['away_idx'] = df['AwayTeam'].map(team_to_idx)
        season_matches_encoded.append(df)
    
    return season_matches_encoded, team_to_idx, idx_to_team