from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.league_formats import (build_team_index, encode, pre_split_matches, season_lineups,
                                to_likelihood_arrays)
from src.load_data import season_format


def test_pre_split_never_exceeds_33(seasons):
    for s in seasons:
        label = s['season'].iloc[0]
        fmt = season_format(label)
        pre = pre_split_matches(s)
        games = Counter(pre['home']) + Counter(pre['away'])
        if not fmt.split:                     # 1994-2000: nothing to exclude
            assert len(pre) == len(s), label
        elif not fmt.complete:                # 2019-20 stopped before the split
            assert len(pre) == len(s), label
        else:
            assert max(games.values()) <= 33, label
            assert len(pre) >= 196, label


def test_pre_split_is_exact_without_postponements(seasons):
    """In a cleanly ordered season the selection is exactly the first 198 matches."""
    s = next(x for x in seasons if x['season'].iloc[0] == '202425')
    pre = pre_split_matches(s)
    assert len(pre) == 198
    assert set((Counter(pre['home']) + Counter(pre['away'])).values()) == {33}
    pd.testing.assert_frame_equal(pre, s.iloc[:198].reset_index(drop=True))


def test_pre_split_handles_postponement():
    """A match played after a team's 33rd game is excluded, as is everything later for it."""
    teams = ['A', 'B', 'C', 'D']
    rows, day = [], 0
    # 3 games each of a round-robin = "pre-split" with n_games=3
    for h, a in [('A', 'B'), ('C', 'D'), ('A', 'C'), ('B', 'D'), ('A', 'D'), ('B', 'C')]:
        rows.append((day, h, a)); day += 1
    rows.append((day, 'A', 'B'))  # 4th game for A and B: post-split
    df = pd.DataFrame(rows, columns=['date', 'home', 'away'])
    df['date'] = pd.Timestamp('2020-01-01') + pd.to_timedelta(df['date'], unit='D')
    pre = pre_split_matches(df, n_games=3)
    assert len(pre) == 6
    games = Counter(pre['home']) + Counter(pre['away'])
    assert all(games[t] == 3 for t in teams)


def test_team_index_alphabetical(team_index):
    teams, team_to_idx, idx_to_team = team_index
    assert teams == sorted(teams)
    assert all(idx_to_team[team_to_idx[t]] == t for t in teams)
    assert team_to_idx['Celtic'] == 1 and team_to_idx['Rangers'] == 15


def test_team_index_all_seasons(seasons):
    teams, team_to_idx, _ = build_team_index(seasons)
    assert len(teams) == 20 and 'Raith Rvs' in teams
    assert team_to_idx['Rangers'] == 16            # indices depend on the season set


def test_encode_does_not_mutate_and_rejects_unknown(core_seasons, team_index):
    _, team_to_idx, _ = team_index
    s = core_seasons[0]
    before = s.copy()
    enc = encode(s, team_to_idx)
    pd.testing.assert_frame_equal(s, before)
    assert (enc['home_idx'].map(dict(enumerate(team_index[0]))) == enc['home']).all()
    with pytest.raises(KeyError, match='Nowhere'):
        encode(s.assign(home='Nowhere'), team_to_idx)


def test_likelihood_arrays(core_seasons, team_index):
    _, team_to_idx, _ = team_index
    arrays = to_likelihood_arrays(core_seasons, team_to_idx)
    assert len(arrays) == len(core_seasons)
    assert sum(len(a['home_goals']) for a in arrays) == 21 * 228
    for a in arrays:
        assert all(np.issubdtype(a[k].dtype, np.integer) for k in a)


def test_lineups(core_seasons, team_index):
    _, team_to_idx, _ = team_index
    lineups = season_lineups(core_seasons, team_to_idx)
    assert len(lineups) == 21
    assert all(len(v) == 12 and v == sorted(v) for v in lineups.values())
    # Old Firm in every included season
    assert all({1, 15} <= set(v) for v in lineups.values())
