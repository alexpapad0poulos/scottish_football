"""Load and validate season CSVs in the football-data.co.uk format.

Each file holds one season of the Scottish top flight. Only the five columns the
model needs are read, so the varying number of betting columns between seasons
(and stray quoted commas in the referee column) cannot corrupt or drop rows.
"""
from __future__ import annotations

import os
from collections import Counter

import pandas as pd

RAW_COLUMNS = {
    'Date': 'date',
    'HomeTeam': 'home',
    'AwayTeam': 'away',
    'FTHG': 'home_goals',
    'FTAG': 'away_goals',
}
MATCH_COLUMNS = ['season', 'date', 'home', 'away', 'home_goals', 'away_goals']

TEAMS_PER_SEASON = 12
GAMES_PER_TEAM = 38

# Older files use 2-digit years, newer ones 4-digit; both are day-first.
_DATE_FORMATS = ('%d/%m/%y', '%d/%m/%Y')


def season_label(path: str) -> str:
    """'data/scotland_200304.csv' -> '200304'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.rsplit('_', 1)[-1]


def _parse_dates(dates: pd.Series, path: str) -> pd.Series:
    for fmt in _DATE_FORMATS:
        try:
            return pd.to_datetime(dates, format=fmt)
        except ValueError:
            continue
    raise ValueError(f"{path}: dates match none of the formats {_DATE_FORMATS}")


def validate_season(df: pd.DataFrame, path: str,
                    n_teams: int = TEAMS_PER_SEASON,
                    games_per_team: int = GAMES_PER_TEAM) -> None:
    """Raise ValueError if a season is incomplete or malformed."""
    problems = []
    if df[MATCH_COLUMNS].isna().any().any():
        problems.append("missing values")
    for col in ('home_goals', 'away_goals'):
        if not pd.api.types.is_integer_dtype(df[col]):
            problems.append(f"{col} is not integer ({df[col].dtype})")
        elif (df[col] < 0).any():
            problems.append(f"negative {col}")
    teams = set(df['home']) | set(df['away'])
    if any('�' in str(t) for t in teams):
        problems.append("undecodable characters in team names")
    if len(teams) != n_teams:
        problems.append(f"{len(teams)} teams, expected {n_teams}")
    expected_rows = n_teams * games_per_team // 2
    if len(df) != expected_rows:
        problems.append(f"{len(df)} matches, expected {expected_rows}")
    games = Counter(df['home']) + Counter(df['away'])
    wrong = {t: g for t, g in games.items() if g != games_per_team}
    if wrong:
        problems.append(f"teams without {games_per_team} games: {wrong}")
    if (df['home'] == df['away']).any():
        problems.append("team playing itself")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


def load_season(path: str, validate: bool = True) -> pd.DataFrame:
    """Load one season as a date-sorted DataFrame with MATCH_COLUMNS."""
    df = pd.read_csv(path, usecols=list(RAW_COLUMNS), encoding='utf-8-sig',
                     encoding_errors='replace')
    df = df.rename(columns=RAW_COLUMNS)
    df['date'] = _parse_dates(df['date'], path)
    df['home'] = df['home'].str.strip()
    df['away'] = df['away'].str.strip()
    df['season'] = season_label(path)
    df = df.sort_values('date', kind='stable').reset_index(drop=True)
    df = df[MATCH_COLUMNS]
    if validate:
        validate_season(df, path)
    return df


def load_all_seasons(data_dir: str, exclude=(), validate: bool = True) -> list[pd.DataFrame]:
    """Load every ``*.csv`` in ``data_dir`` in season order, minus ``exclude`` labels."""
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.csv'))
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir}")
    labels = {season_label(f) for f in files}
    unknown = set(exclude) - labels
    if unknown:
        raise ValueError(f"Cannot exclude unknown season(s) {sorted(unknown)}; "
                         f"available: {sorted(labels)}")
    return [load_season(os.path.join(data_dir, f), validate=validate)
            for f in files if season_label(f) not in set(exclude)]


def find_season_file(data_dir: str, season: str) -> str:
    """Path of the CSV for a season label such as '200304'."""
    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.csv') and season_label(f) == season:
            return os.path.join(data_dir, f)
    raise FileNotFoundError(f"No CSV for season {season} in {data_dir}")
