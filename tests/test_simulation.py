from collections import Counter

import numpy as np
import pytest

from src.league_format_sim import (FORMATS, SPLIT_SIZE, MatchModel, gap_metrics, run_comparison,
                                   simulate_fixture_points, simulate_format, single_leg,
                                   summarise_metrics)
from src.likelihood import effective_strengths, expected_goals
from src.table import initialise_table
from tests.conftest import make_posterior, make_sample

N_ALL = 19
LINEUP = [0, 1, 2, 3, 4, 8, 9, 11, 13, 15, 17, 18]


@pytest.fixture
def model(rng):
    return MatchModel.from_sample(make_sample(N_ALL, rng), N_ALL, 'negbinom')


# ---------- fixtures ----------
@pytest.mark.parametrize('n', [4, 6, 11, 12])
def test_single_leg_round_robin_balanced(n):
    fixtures = single_leg(list(range(n)))
    assert len(fixtures) == n * (n - 1) // 2
    assert len({frozenset(f) for f in fixtures}) == len(fixtures)
    homes = Counter(h for h, _ in fixtures)
    assert {homes[t] for t in range(n)} <= {(n - 1) // 2, n // 2}


@pytest.mark.parametrize('name,expected', [('nosplit44', 44), ('split32', 32), ('split38', 38)])
def test_games_per_team(name, expected, model, rng):
    """Regression: split32 used to play 54 games and divide by 32."""
    assert FORMATS[name].games_per_team(12) == expected
    for _ in range(20):
        table, _, _ = simulate_format(name, LINEUP, model, rng)
        assert {s['P'] for s in table.values()} == {expected}


@pytest.mark.parametrize('name,allowed', [('nosplit44', {22}), ('split32', {16}), ('split38', {18, 19, 20})])
def test_home_games_balanced(name, allowed, model, rng):
    """Regression: home games used to depend on alphabetical index and rank."""
    seen = Counter()
    for _ in range(200):
        _, _, matches = simulate_format(name, LINEUP, model, rng, record=True)
        seen.update(Counter(h for h, _, _, _ in matches).values())
    assert set(seen) <= allowed
    if name == 'split38':
        assert seen[19] / sum(seen.values()) > 0.8


def test_home_games_not_tied_to_index(model, rng):
    """Over many seasons every club averages 19 home games in the 38-game format."""
    totals = Counter()
    n = 300
    for _ in range(n):
        _, _, matches = simulate_format('split38', LINEUP, model, rng, record=True)
        totals.update(h for h, _, _, _ in matches)
    means = np.array([totals[t] / n for t in LINEUP])
    assert np.all(np.abs(means - 19) < 0.15)


@pytest.mark.parametrize('name', ['split32', 'split38'])
def test_split_fixtures_stay_in_group(name, model, rng):
    fmt = FORMATS[name]
    n_split = 2 * SPLIT_SIZE * (SPLIT_SIZE - 1) // 2 * fmt.split_legs
    for _ in range(20):
        table, ranking, matches = simulate_format(name, LINEUP, model, rng, record=True)
        top = set(ranking[:SPLIT_SIZE])
        assert all((h in top) == (a in top) for h, a, _, _ in matches[-n_split:])
        # every team plays every other in its half split_legs times
        pairs = Counter(frozenset((h, a)) for h, a, _, _ in matches[-n_split:])
        assert set(pairs.values()) == {fmt.split_legs}


def test_split_requires_12_teams(model, rng):
    with pytest.raises(ValueError, match='needs 12 teams'):
        simulate_format('split38', LINEUP[:10], model, rng)
    table, _, _ = simulate_format('nosplit44', LINEUP[:10], model, rng)
    assert len(table) == 10


def test_only_lineup_teams_play(model, rng):
    _, _, matches = simulate_format('split38', LINEUP, model, rng, record=True)
    assert {t for h, a, _, _ in matches for t in (h, a)} == set(LINEUP)


# ---------- consistency with the likelihood ----------
@pytest.mark.parametrize('model_type', ['poisson', 'negbinom'])
def test_simulated_goals_match_model_rates(model_type, rng):
    sample = make_sample(N_ALL, rng)
    m = MatchModel.from_sample(sample, N_ALL, model_type)
    att, dfn = effective_strengths(sample, N_ALL)
    home, away = np.full(100_000, 1), np.full(100_000, 15)
    lh, la = expected_goals(sample['mu'], sample['home_adv'], att, dfn, home[:1], away[:1])
    hg, ag = m.draw(home, away, rng)
    assert abs(hg.mean() - lh[0]) < 4 * np.sqrt(lh[0] / len(hg) * 2)
    assert abs(ag.mean() - la[0]) < 4 * np.sqrt(la[0] / len(ag) * 2)


def test_simulator_uses_centred_strengths(rng):
    """Regression: a common shift in raw parameters must not change simulated rates."""
    sample = make_sample(N_ALL, rng)
    shifted = dict(sample, **{f'attack_raw_{i}': sample[f'attack_raw_{i}'] + 1.0 for i in range(N_ALL)})
    a = MatchModel.from_sample(sample, N_ALL, 'poisson')
    b = MatchModel.from_sample(shifted, N_ALL, 'poisson')
    assert np.allclose(a.attack, b.attack)


def test_simulator_scales_by_learnt_sigma(rng):
    sample = make_sample(N_ALL, rng)
    full = MatchModel.from_sample(sample, N_ALL, 'negbinom')
    half = MatchModel.from_sample(dict(sample, sigma_attack=0.5, sigma_defence=0.25), N_ALL, 'negbinom')
    assert np.allclose(half.attack, 0.5 * full.attack)
    assert np.allclose(half.defence, 0.25 * full.defence)


def test_negbinom_needs_r(rng):
    sample = make_sample(N_ALL, rng)
    del sample['r']
    with pytest.raises(ValueError, match="needs 'r'"):
        MatchModel.from_sample(sample, N_ALL, 'negbinom')
    MatchModel.from_sample(sample, N_ALL, 'poisson')


def test_seeded_runs_reproducible(rng):
    sample = make_sample(N_ALL, rng)
    m = MatchModel.from_sample(sample, N_ALL, 'negbinom')
    t1, _, _ = simulate_format('split38', LINEUP, m, np.random.default_rng(7))
    t2, _, _ = simulate_format('split38', LINEUP, m, np.random.default_rng(7))
    assert t1 == t2


# ---------- metrics ----------
def _table(points, played=38):
    t = initialise_table(list(points))
    for k, p in points.items():
        t[k].update(Pts=p, P=played)
    return t


def test_gap_metrics_hand_computed():
    points = {0: 38, 1: 76, 2: 19, 3: 57}           # PPG 1.0, 2.0, 0.5, 1.5
    t = _table(points)
    m = gap_metrics(t, ranking=[1, 3, 0, 2], old_firm=[1, 3])
    assert np.isclose(m['gap_mean'], 1.75 - 0.75)
    assert np.isclose(m['gap_median'], 1.75 - 0.75)
    assert np.isclose(m['gap_of3'], 1.5 - 1.0)
    assert m['p_top2'] == 1.0
    assert gap_metrics(t, ranking=[1, 0, 3, 2], old_firm=[1, 3])['p_top2'] == 0.0


def test_gap_metrics_uses_games_played():
    m = gap_metrics(_table({0: 64, 1: 32, 2: 16}, played=32), [0, 1, 2], old_firm=[0, 1])
    assert np.isclose(m['gap_of3'], 1.0 - 0.5)


def test_gap_metrics_rejects_missing_old_firm():
    with pytest.raises(ValueError, match='not in this league'):
        gap_metrics(_table({0: 1, 2: 1}), [0, 2], old_firm=[0, 1])


# ---------- drivers ----------
def test_run_comparison_and_summary(rng):
    post = make_posterior(N_ALL, rng, n_draws=30, strong=(1, 15))
    lineups = {'a': LINEUP, 'b': sorted(set(LINEUP) - {17} | {5})}
    df = run_comparison(post, lineups, [1, 15], N_ALL, 'negbinom', n_sims=40, rng=rng, progress=False)
    assert len(df) == 40 * len(FORMATS)
    assert set(df['format']) == set(FORMATS)
    assert (df.groupby('season')['draw'].nunique() == 20).all()     # seasons used equally
    assert df['p_top2'].isin([0.0, 1.0]).all()
    assert (df['gap_mean'] > 0).mean() > 0.9                         # boosted clubs lead
    summary = summarise_metrics(df)
    assert len(summary) == len(FORMATS) * 4
    assert (summary['q05'] <= summary['median']).all() and (summary['median'] <= summary['q95']).all()


def test_run_comparison_rejects_lineup_without_old_firm(rng):
    post = make_posterior(N_ALL, rng, n_draws=5)
    with pytest.raises(ValueError, match='lacks Old Firm'):
        run_comparison(post, {'x': [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]}, [1, 15], N_ALL,
                       'negbinom', n_sims=2, rng=rng, progress=False)


def test_fixture_points(rng):
    post = make_posterior(4, rng, n_draws=10)
    home, away = np.array([0, 1, 2, 3]), np.array([1, 0, 3, 2])
    pts = simulate_fixture_points(post, home, away, 4, 'poisson', n_sims=25, rng=rng, progress=False)
    assert pts.shape == (25, 4)
    # each match hands out 3 points (decisive) or 2 (draw)
    assert np.all((pts.sum(axis=1) >= 8) & (pts.sum(axis=1) <= 12))
