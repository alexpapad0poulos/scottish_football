"""Load and validate season CSVs in the football-data.co.uk format.

Each file holds one season of the Scottish top flight. Only the five columns the
model needs are read, so the varying number of betting columns between seasons
(and stray quoted commas in the referee column) cannot corrupt or drop rows.

Every season is checked against the structure it should have (``season_format``):

    1994-95 .. 1999-2000   10 clubs, 36 games, no split
    2000-01 onwards        12 clubs, 38 games (33 + 5 after the split)
    2019-20                curtailed by COVID after 29-30 games

Season sets for analysis (``select_seasons``):

    'core'  complete 12-club split seasons containing both Old Firm clubs
            (the seasons the format simulations are based on)
    'all'   every season
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass

import pandas as pd

RAW_COLUMNS = {
    'Date': 'date',
    'HomeTeam': 'home',
    'AwayTeam': 'away',
    'FTHG': 'home_goals',
    'FTAG': 'away_goals',
}
MATCH_COLUMNS = ['season', 'date', 'home', 'away', 'home_goals', 'away_goals']
OLD_FIRM = ('Celtic', 'Rangers')
SEASON_SETS = ('core', 'all')

# Older files use 2-digit years, newer ones 4-digit; both are day-first.
_DATE_FORMATS = ('%d/%m/%y', '%d/%m/%Y')

# Seasons stopped early; they are validated for consistency, not completeness.
CURTAILED = {'201920'}
FIRST_SEASON = 1994     # first top-flight season on football-data.co.uk
FIRST_SPLIT = 2000      # 12-club league with a split from 2000-01


@dataclass(frozen=True)
class SeasonFormat:
    n_teams: int
    games_per_team: int
    split: bool
    complete: bool = True

    @property
    def n_matches(self) -> int:
        return self.n_teams * self.games_per_team // 2


def season_label(path: str) -> str:
    """'data/scotland_200304.csv' -> '200304'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.rsplit('_', 1)[-1]


def season_format(label: str) -> SeasonFormat:
    """Expected structure of a season, from its label.

    Real seasons are labelled by start year + 2-digit end year ('199900', '202526').
    Anything else (e.g. synthetic 'mock_001' files) is treated as a complete season
    in the current 12-club split format.
    """
    if not (len(label) == 6 and label.isdigit()):
        return SeasonFormat(12, 38, split=True)
    start = int(label[:4])
    if start < FIRST_SEASON:
        raise ValueError(f"No known format for season {label} (data starts {FIRST_SEASON})")
    if start < FIRST_SPLIT:
        return SeasonFormat(10, 36, split=False)
    return SeasonFormat(12, 38, split=True, complete=label not in CURTAILED)


def _parse_dates(dates: pd.Series, path: str) -> pd.Series:
    for fmt in _DATE_FORMATS:
        try:
            return pd.to_datetime(dates, format=fmt)
        except ValueError:
            continue
    raise ValueError(f"{path}: dates match none of the formats {_DATE_FORMATS}")


def validate_season(df: pd.DataFrame, path: str, fmt: SeasonFormat) -> None:
    """Raise ValueError if a season does not match its expected structure."""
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
    if len(teams) != fmt.n_teams:
        problems.append(f"{len(teams)} teams, expected {fmt.n_teams}")
    if (df['home'] == df['away']).any():
        problems.append("team playing itself")
    if df.duplicated(subset=['date', 'home', 'away']).any():
        problems.append("duplicate matches")
    games = Counter(df['home']) + Counter(df['away'])
    if fmt.complete:
        if len(df) != fmt.n_matches:
            problems.append(f"{len(df)} matches, expected {fmt.n_matches}")
        wrong = {t: g for t, g in games.items() if g != fmt.games_per_team}
        if wrong:
            problems.append(f"teams without {fmt.games_per_team} games: {wrong}")
    else:
        too_many = {t: g for t, g in games.items() if g > fmt.games_per_team}
        if too_many:
            problems.append(f"teams with more than {fmt.games_per_team} games: {too_many}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))


def _whole_numbers(col: pd.Series) -> pd.Series:
    """Goals arrive as floats when files carry blank padding rows; cast safely."""
    if pd.api.types.is_integer_dtype(col):
        return col
    if col.isna().any() or (col % 1 != 0).any():
        return col          # left for validate_season to report
    return col.astype(int)


def load_season(path: str, validate: bool = True) -> pd.DataFrame:
    """Load one season as a date-sorted DataFrame with MATCH_COLUMNS."""
    df = pd.read_csv(path, usecols=list(RAW_COLUMNS), encoding='utf-8-sig',
                     encoding_errors='replace')
    # Some 1990s files are padded with hundreds of empty rows after the matches.
    df = df.dropna(how='all').rename(columns=RAW_COLUMNS)
    for col in ('home_goals', 'away_goals'):
        df[col] = _whole_numbers(df[col])
    df['date'] = _parse_dates(df['date'], path)
    df['home'] = df['home'].str.strip()
    df['away'] = df['away'].str.strip()
    label = season_label(path)
    df['season'] = label
    df = df.sort_values('date', kind='stable').reset_index(drop=True)
    df = df[MATCH_COLUMNS]
    if validate:
        validate_season(df, path, season_format(label))
    return df


def label_of(season_df: pd.DataFrame) -> str:
    return season_df['season'].iloc[0]


def is_core(season_df: pd.DataFrame) -> bool:
    """Complete 12-club split season with both Old Firm clubs."""
    fmt = season_format(label_of(season_df))
    teams = set(season_df['home']) | set(season_df['away'])
    return fmt.split and fmt.complete and fmt.n_teams == 12 and set(OLD_FIRM) <= teams


def select_seasons(seasons, which: str = 'core'):
    if which not in SEASON_SETS:
        raise ValueError(f"season set must be one of {SEASON_SETS}, got {which!r}")
    return list(seasons) if which == 'all' else [s for s in seasons if is_core(s)]


def load_all_seasons(data_dir: str, exclude=(), which: str = 'all',
                     validate: bool = True) -> list[pd.DataFrame]:
    """Load ``*.csv`` seasons from ``data_dir`` in order.

    ``which`` picks the season set ('core' or 'all'); ``exclude`` drops labels.
    """
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.csv'))
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir}")
    labels = {season_label(f) for f in files}
    unknown = set(exclude) - labels
    if unknown:
        raise ValueError(f"Cannot exclude unknown season(s) {sorted(unknown)}; "
                         f"available: {sorted(labels)}")
    seasons = [load_season(os.path.join(data_dir, f), validate=validate)
               for f in files if season_label(f) not in set(exclude)]
    return select_seasons(seasons, which)


def find_season_file(data_dir: str, season: str) -> str:
    """Path of the CSV for a season label such as '200304'."""
    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.csv') and season_label(f) == season:
            return os.path.join(data_dir, f)
    raise FileNotFoundError(f"No CSV for season {season} in {data_dir}")
