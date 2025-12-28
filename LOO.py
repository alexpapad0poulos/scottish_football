import pandas as pd
from csv import QUOTE_NONE # Import constant for quoting
from src.league_format_sim import run_presplit_validation
from src.league_formats import encode_teams_multi_season
import os
import bilby


def get_presplit_data(csv_file, team_to_idx):
    cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
    df = pd.read_csv(csv_file, usecols=cols)
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df.sort_values(by='Date', kind='stable').reset_index(drop=True)
    
    # 198 matches = 33 games per team
    df_33 = df.iloc[:198].copy()
    
    # 1. Create the fixture list (tuples of indices)
    fixtures_33 = [(team_to_idx[r['HomeTeam']], team_to_idx[r['AwayTeam']]) for _, r in df_33.iterrows()]
    
    # 2. Calculate Actual Points at Match 33 for the red dots in the plot
    actual_pts_33 = {team: 0 for team in team_to_idx.keys()}
    for _, row in df_33.iterrows():
        h, a, hg, ag = row['HomeTeam'], row['AwayTeam'], row['FTHG'], row['FTAG']
        if hg > ag: actual_pts_33[h] += 3
        elif hg < ag: actual_pts_33[a] += 3
        else:
            actual_pts_33[h] += 1
            actual_pts_33[a] += 1
            
    return fixtures_33, actual_pts_33


if __name__ == "__main__":
    # Load posterior result

    csv_dir = "/home/alexander.papadopoulos/scottish_football/LOO_data"
    season_matches_encoded, team_to_idx, idx_to_team = encode_teams_multi_season(csv_dir)
    teams_list = [team for team, idx in sorted(team_to_idx.items(), key=lambda x: x[1])]
    fixtures_33, actual_0304_at_33 = get_presplit_data('./data/scotland_200304.csv', team_to_idx)
    print(team_to_idx)
    print(teams_list)
    result = bilby.result.read_in_result("out_2003-04/football_multiseason_result.json")
    
    run_presplit_validation(result, fixtures_33, teams_list, actual_0304_at_33, n_sims = 5000)