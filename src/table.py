"""League table bookkeeping and ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd


def initialise_table(teams):
    return {t: {'P': 0, 'W': 0, 'D': 0, 'L': 0, 'GF': 0, 'GA': 0, 'GD': 0, 'Pts': 0}
            for t in teams}


def update_table(table, home, away, hg, ag):
    hg, ag = int(hg), int(ag)
    h, a = table[home], table[away]
    h['P'] += 1
    a['P'] += 1
    h['GF'] += hg
    h['GA'] += ag
    a['GF'] += ag
    a['GA'] += hg
    if hg > ag:
        h['W'] += 1
        a['L'] += 1
        h['Pts'] += 3
    elif hg < ag:
        a['W'] += 1
        h['L'] += 1
        a['Pts'] += 3
    else:
        h['D'] += 1
        a['D'] += 1
        h['Pts'] += 1
        a['Pts'] += 1
    h['GD'] = h['GF'] - h['GA']
    a['GD'] = a['GF'] - a['GA']


def rank_table(table, groups=None):
    """Team keys in finishing order: points, then goal difference, then goals for.

    ``groups`` (e.g. the top and bottom six after a split) are ranked separately
    and concatenated, so no team in a later group can finish above an earlier one.
    """
    def key(t):
        s = table[t]
        return (s['Pts'], s['GD'], s['GF'])

    if groups is None:
        groups = [list(table)]
    order = []
    for group in groups:
        order.extend(sorted(group, key=key, reverse=True))
    return order


def compute_table(matches_df):
    """Final table (DataFrame indexed by team) from a matches DataFrame."""
    teams = sorted(set(matches_df['home']) | set(matches_df['away']))
    table = initialise_table(teams)
    for home, away, hg, ag in zip(matches_df['home'], matches_df['away'],
                                  matches_df['home_goals'], matches_df['away_goals']):
        update_table(table, home, away, hg, ag)
    table_df = pd.DataFrame.from_dict(table, orient='index').loc[rank_table(table)]
    table_df['Rank'] = np.arange(1, len(table_df) + 1)
    return table_df
