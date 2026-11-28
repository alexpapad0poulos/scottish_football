"""Simulate seasons under different league formats from posterior samples.

Formats (12 teams):
    nosplit44  4 round-robins, no split                  44 games
    split32    2 round-robins, then 2 within each half   22 + 10 = 32 games
    split38    3 round-robins, then 1 within each half   33 + 5 = 38 games (current SPFL)

Home games are balanced: every single round-robin gives each team home games
within one of each other, and after the split the teams with fewest home games
so far get the extra home fixture (mirroring the SPFL's aim of 19 home games).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.likelihood import check_model_type, effective_strengths, expected_goals
from src.table import initialise_table, rank_table, update_table

SPLIT_SIZE = 6


@dataclass(frozen=True)
class Format:
    name: str
    phase1_legs: int   # full round-robins before the split
    split_legs: int    # round-robins within each half after the split (0 = no split)

    def games_per_team(self, n_teams: int) -> int:
        return self.phase1_legs * (n_teams - 1) + self.split_legs * (SPLIT_SIZE - 1)


FORMATS = {f.name: f for f in (
    Format('nosplit44', phase1_legs=4, split_legs=0),
    Format('split32', phase1_legs=2, split_legs=2),
    Format('split38', phase1_legs=3, split_legs=1),
)}


# -------------------------
# MATCH MODEL
# -------------------------
@dataclass
class MatchModel:
    mu: float
    home_adv: float
    attack: np.ndarray
    defence: np.ndarray
    model_type: str
    r: float | None = None

    @classmethod
    def from_sample(cls, sample, n_teams: int, model_type: str) -> "MatchModel":
        """Build from one posterior row (Series or dict) via the likelihood's transform."""
        check_model_type(model_type)
        attack, defence = effective_strengths(sample, n_teams)
        r = None
        if model_type == 'negbinom':
            if 'r' not in sample:
                raise ValueError("Negative Binomial simulation needs 'r' in the posterior; "
                                 "was this result fitted with --model poisson?")
            r = float(sample['r'])
        return cls(float(sample['mu']), float(sample['home_adv']), attack, defence, model_type, r)

    def draw(self, home_idx, away_idx, rng: np.random.Generator):
        """Simulated home and away goals for arrays of fixtures."""
        lam_home, lam_away = expected_goals(self.mu, self.home_adv, self.attack, self.defence,
                                            np.asarray(home_idx), np.asarray(away_idx))
        if self.model_type == 'poisson':
            return rng.poisson(lam_home), rng.poisson(lam_away)
        r = self.r
        return (rng.negative_binomial(r, r / (r + lam_home)),
                rng.negative_binomial(r, r / (r + lam_away)))


# -------------------------
# FIXTURES
# -------------------------
def single_leg(order):
    """One round-robin over ``order`` with home games balanced to within one.

    Team at position i hosts team at position j when (j - i) mod n < n/2.
    With an even number of teams the opposite pairs (distance n/2) are hosted
    by the first half of ``order``, so those teams get the extra home game.
    """
    n = len(order)
    fixtures = []
    for i in range(n):
        for j in range(i + 1, n):
            d = j - i
            if d < n / 2 or d == n / 2:
                fixtures.append((order[i], order[j]))
            else:
                fixtures.append((order[j], order[i]))
    return fixtures


def _legs(teams, legs, rng, home_counts=None):
    """``legs`` round-robins; odd legs mirror the previous leg (home and away).

    A new leg's order is random, or, when ``home_counts`` is given, puts the
    teams with fewest home games first so they receive the extra home game.
    """
    fixtures, leg = [], []
    counts = Counter(home_counts or {})
    for k in range(legs):
        if k % 2 == 0:
            tiebreak = rng.permutation(len(teams))
            if home_counts is None:
                order = [teams[i] for i in tiebreak]
            else:
                order = [t for _, _, t in sorted(zip((counts[t] for t in teams), tiebreak, teams))]
            leg = single_leg(order)
        else:
            leg = [(away, home) for home, away in leg]
        fixtures.extend(leg)
        counts.update(home for home, _ in leg)
    return fixtures


def phase1_fixtures(teams, legs, rng):
    return _legs(list(teams), legs, rng)


def split_fixtures(group, legs, home_counts, rng):
    return _legs(list(group), legs, rng, home_counts=home_counts)


# -------------------------
# SEASON SIMULATION
# -------------------------
def simulate_format(fmt, lineup, model: MatchModel, rng, record=False):
    """Simulate one season. Returns ``(table, ranking, matches)``.

    ``matches`` is a list of (home, away, home_goals, away_goals) when ``record``.
    """
    fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
    lineup = list(lineup)
    if fmt.split_legs and len(lineup) != 2 * SPLIT_SIZE:
        raise ValueError(f"{fmt.name} needs {2 * SPLIT_SIZE} teams, got {len(lineup)}")

    table = initialise_table(lineup)
    home_counts = Counter()
    matches = []

    def play(fixtures):
        home = np.array([h for h, _ in fixtures])
        away = np.array([a for _, a in fixtures])
        hg, ag = model.draw(home, away, rng)
        for h, a, x, y in zip(home, away, hg, ag):
            update_table(table, h, a, x, y)
            home_counts[h] += 1
            if record:
                matches.append((int(h), int(a), int(x), int(y)))

    play(phase1_fixtures(lineup, fmt.phase1_legs, rng))
    if fmt.split_legs:
        ranking = rank_table(table)
        groups = [ranking[:SPLIT_SIZE], ranking[SPLIT_SIZE:]]
        for group in groups:
            play(split_fixtures(group, fmt.split_legs, home_counts, rng))
        ranking = rank_table(table, groups)
    else:
        ranking = rank_table(table)
    return table, ranking, matches


def simulate_fixture_points(posterior, home_idx, away_idx, n_teams, model_type,
                            n_sims, rng, progress=True):
    """Points per team for a fixed fixture list, one row per posterior draw."""
    home_idx, away_idx = np.asarray(home_idx), np.asarray(away_idx)
    samples = _sample_posterior(posterior, n_sims, rng)
    points = np.zeros((n_sims, n_teams), dtype=int)
    for k, (_, row) in enumerate(tqdm(samples.iterrows(), total=n_sims, disable=not progress)):
        hg, ag = MatchModel.from_sample(row, n_teams, model_type).draw(home_idx, away_idx, rng)
        np.add.at(points[k], home_idx, 3 * (hg > ag) + (hg == ag))
        np.add.at(points[k], away_idx, 3 * (ag > hg) + (hg == ag))
    return points


# -------------------------
# GAP METRICS
# -------------------------
GAP_METRICS = ('gap_mean', 'gap_median', 'gap_of3', 'p_top2')


def gap_metrics(table, ranking, old_firm):
    """Old Firm vs rest, in points per game actually played."""
    missing = [t for t in old_firm if t not in table]
    if missing:
        raise ValueError(f"Old Firm team(s) {missing} not in this league")
    ppg = {t: s['Pts'] / s['P'] for t, s in table.items()}
    of_ppg = np.array([ppg[t] for t in old_firm])
    rest = np.array([ppg[t] for t in table if t not in old_firm])
    return {
        'gap_mean': of_ppg.mean() - rest.mean(),
        'gap_median': np.median(of_ppg) - np.median(rest),
        'gap_of3': of_ppg.min() - rest.max(),
        'p_top2': float(set(ranking[:len(old_firm)]) == set(old_firm)),
    }


# -------------------------
# RUN COMPARISON
# -------------------------
def _sample_posterior(posterior, n_sims, rng):
    return posterior.sample(n=n_sims, replace=n_sims > len(posterior), random_state=rng)


def run_comparison(posterior, lineups, old_firm, n_teams, model_type, n_sims, rng,
                   formats=tuple(FORMATS), progress=True):
    """Simulate every format for ``n_sims`` posterior draws.

    Draw k uses the line-up of season ``k mod n_seasons``, so every real season's
    12 clubs are represented equally. Returns one row per (draw, format).
    """
    check_model_type(model_type)
    seasons = sorted(lineups)
    for s in seasons:
        missing = set(old_firm) - set(lineups[s])
        if missing:
            raise ValueError(f"Season {s} line-up lacks Old Firm team(s) {missing}")

    rows = []
    samples = _sample_posterior(posterior, n_sims, rng)
    for k, (_, row) in enumerate(tqdm(samples.iterrows(), total=n_sims, disable=not progress)):
        model = MatchModel.from_sample(row, n_teams, model_type)
        season = seasons[k % len(seasons)]
        for fmt in formats:
            table, ranking, _ = simulate_format(fmt, lineups[season], model, rng)
            rows.append({'draw': k, 'season': season, 'format': fmt,
                         **gap_metrics(table, ranking, old_firm)})
    return pd.DataFrame(rows)


def summarise_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per format and metric: mean, median, 68%/90% intervals and Monte Carlo SE."""
    out = []
    for (fmt, metric), vals in metrics.melt(
            id_vars=['format'], value_vars=list(GAP_METRICS),
            var_name='metric').groupby(['format', 'metric'], sort=False)['value']:
        v = vals.to_numpy()
        q05, q16, q50, q84, q95 = np.percentile(v, [5, 16, 50, 84, 95])
        out.append(dict(format=fmt, metric=metric, n=len(v), mean=v.mean(),
                        mc_se=v.std(ddof=1) / np.sqrt(len(v)), median=q50,
                        q05=q05, q16=q16, q84=q84, q95=q95))
    return pd.DataFrame(out)
