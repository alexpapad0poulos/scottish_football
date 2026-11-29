"""Team indexing and pre-split selection for the fitted seasons."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from src.load_data import season_format

PRE_SPLIT_GAMES = 33


def pre_split_matches(season_df: pd.DataFrame, n_games: int = PRE_SPLIT_GAMES) -> pd.DataFrame:
    """Matches played before the split, in date order.

    Seasons without a split (1994-2000) keep every match. Otherwise a match is
    kept only if both teams are still within their first ``n_games`` games.
    Without round numbers this is the best available proxy: when a pre-split
    fixture was postponed until after the split, both it and the post-split
    games it displaced are dropped, so a few teams end up with 32. A season
    curtailed before the split (2019-20) keeps every match automatically.
    """
    df = season_df.sort_values('date', kind='stable')
    if 'season' in df and not season_format(df['season'].iloc[0]).split:
        return df.reset_index(drop=True)
    played = Counter()
    keep = []
    for home, away in zip(df['home'], df['away']):
        keep.append(played[home] < n_games and played[away] < n_games)
        played[home] += 1
        played[away] += 1
    return df[keep].reset_index(drop=True)


def build_team_index(seasons):
    """Alphabetical global team index across all seasons.

    Returns ``(teams, team_to_idx, idx_to_team)``.
    """
    teams = sorted(set().union(*(set(s['home']) | set(s['away']) for s in seasons)))
    team_to_idx = {team: i for i, team in enumerate(teams)}
    idx_to_team = {i: team for team, i in team_to_idx.items()}
    return teams, team_to_idx, idx_to_team


def encode(df: pd.DataFrame, team_to_idx: dict) -> pd.DataFrame:
    """Copy of ``df`` with integer ``home_idx`` / ``away_idx`` columns."""
    unknown = (set(df['home']) | set(df['away'])) - set(team_to_idx)
    if unknown:
        raise KeyError(f"Teams missing from index: {sorted(unknown)}")
    out = df.copy()
    out['home_idx'] = out['home'].map(team_to_idx).astype(int)
    out['away_idx'] = out['away'].map(team_to_idx).astype(int)
    return out


def to_likelihood_arrays(seasons, team_to_idx: dict) -> list[dict]:
    """Per-season dicts of numpy arrays, as expected by the likelihood."""
    data = []
    for s in seasons:
        enc = encode(s, team_to_idx)
        data.append(dict(
            home_idx=enc['home_idx'].to_numpy(),
            away_idx=enc['away_idx'].to_numpy(),
            home_goals=enc['home_goals'].to_numpy(),
            away_goals=enc['away_goals'].to_numpy(),
        ))
    return data


def season_lineups(seasons, team_to_idx: dict) -> dict[str, list[int]]:
    """{season label: sorted team indices of the clubs in that season}."""
    return {
        s['season'].iloc[0]: sorted(team_to_idx[t] for t in set(s['home']) | set(s['away']))
        for s in seasons
    }
