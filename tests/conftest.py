import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.league_formats import build_team_index  # noqa: E402
from src.load_data import load_all_seasons  # noqa: E402

DATA_DIR = os.path.join(ROOT, 'data')
OLD_FIRM = ('Celtic', 'Rangers')


@pytest.fixture(scope='session')
def seasons():
    """Every season in data/ (32: 1994-95 to 2025-26, minus none)."""
    return load_all_seasons(DATA_DIR)


@pytest.fixture(scope='session')
def core_seasons():
    """Complete 12-club split seasons with both Old Firm clubs (21)."""
    return load_all_seasons(DATA_DIR, which='core')


@pytest.fixture(scope='session')
def team_index(core_seasons):
    """Team index over the core seasons (19 clubs; Celtic = 1, Rangers = 15)."""
    teams, team_to_idx, idx_to_team = build_team_index(core_seasons)
    return teams, team_to_idx, idx_to_team


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def make_sample(n_teams, rng, mu=0.15, home_adv=0.2, r=30.0, spread=0.3):
    """One plausible parameter set in posterior-row form."""
    sample = {'mu': mu, 'home_adv': home_adv, 'r': r, 'sigma_attack': 1.0, 'sigma_defence': 1.0}
    for i in range(n_teams):
        sample[f'attack_raw_{i}'] = rng.normal(0, spread)
        sample[f'defence_raw_{i}'] = rng.normal(0, spread)
    return sample


def make_posterior(n_teams, rng, n_draws=50, strong=()):
    """Small fake posterior DataFrame; ``strong`` indices get boosted strengths."""
    base = make_sample(n_teams, rng)
    for i in strong:
        base[f'attack_raw_{i}'] += 0.8
        base[f'defence_raw_{i}'] += 0.5
    rows = []
    for _ in range(n_draws):
        row = dict(base)
        for k in row:
            if k.startswith(('attack_raw_', 'defence_raw_', 'mu', 'home_adv')):
                row[k] = base[k] + rng.normal(0, 0.03)
        rows.append(row)
    return pd.DataFrame(rows)
