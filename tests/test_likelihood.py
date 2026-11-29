import bilby
import numpy as np
import pytest
from scipy.stats import poisson

from src.league_formats import pre_split_matches, to_likelihood_arrays
from src.likelihood import (MultiSeasonFootballLikelihood, effective_strengths, expected_goals,
                            get_priors)
from tests.conftest import make_sample


def _tiny_data():
    return [dict(home_idx=np.array([0, 1, 2]), away_idx=np.array([1, 2, 0]),
                 home_goals=np.array([2, 0, 1]), away_goals=np.array([1, 0, 3]))]


def _loglik(L, sample):
    L.parameters.update(sample)
    return L.log_likelihood()


def test_poisson_matches_hand_calculation(rng):
    sample = make_sample(3, rng)
    L = MultiSeasonFootballLikelihood(_tiny_data(), 3, model_type='poisson')
    att, dfn = effective_strengths(sample, 3)
    d = _tiny_data()[0]
    expected = 0.0
    for h, a, hg, ag in zip(d['home_idx'], d['away_idx'], d['home_goals'], d['away_goals']):
        lh = np.exp(sample['mu'] + sample['home_adv'] + att[h] - dfn[a])
        la = np.exp(sample['mu'] + att[a] - dfn[h])
        expected += poisson.logpmf(hg, lh) + poisson.logpmf(ag, la)
    assert np.isclose(_loglik(L, sample), expected)


@pytest.mark.parametrize('model_type', ['poisson', 'negbinom'])
def test_invariant_to_common_shift(rng, model_type):
    """Why centring matters: the likelihood cannot see a common offset."""
    sample = make_sample(3, rng)
    L = MultiSeasonFootballLikelihood(_tiny_data(), 3, model_type=model_type)
    base = _loglik(L, sample)
    shifted = dict(sample)
    for i in range(3):
        shifted[f'attack_raw_{i}'] += 0.7
        shifted[f'defence_raw_{i}'] -= 0.4
    assert np.isclose(_loglik(L, shifted), base)


def test_negbinom_tends_to_poisson(rng):
    sample = make_sample(3, rng)
    pois = _loglik(MultiSeasonFootballLikelihood(_tiny_data(), 3, 'poisson'), sample)
    nb = _loglik(MultiSeasonFootballLikelihood(_tiny_data(), 3, 'negbinom'), dict(sample, r=1e7))
    assert np.isclose(nb, pois, atol=1e-4)


def test_effective_strengths_centred_and_scaled(rng):
    sample = make_sample(5, rng)
    att, dfn = effective_strengths(sample, 5)
    assert np.isclose(att.sum(), 0) and np.isclose(dfn.sum(), 0)
    att2, _ = effective_strengths(dict(sample, sigma_attack=2.0), 5)
    assert np.allclose(att2, 2 * att)


def test_expected_goals_home_advantage():
    att, dfn = np.zeros(2), np.zeros(2)
    lh, la = expected_goals(0.1, 0.3, att, dfn, np.array([0]), np.array([1]))
    assert np.isclose(lh[0] / la[0], np.exp(0.3))


def test_bad_inputs():
    with pytest.raises(ValueError, match='model_type'):
        MultiSeasonFootballLikelihood(_tiny_data(), 3, model_type='poison')
    with pytest.raises(ValueError, match='out of range'):
        MultiSeasonFootballLikelihood(_tiny_data(), 2)


def test_priors_match_model(team_index):
    teams, _, idx_to_team = team_index
    n = len(teams)
    pois = get_priors(n, idx_to_team, 'poisson')
    nb = get_priors(n, idx_to_team, 'negbinom')
    assert 'r' not in pois and 'r' in nb
    assert len(pois) == 4 + 2 * n


def test_sigma_prior_modes(team_index):
    teams, _, idx_to_team = team_index
    learnt = get_priors(len(teams), idx_to_team, 'negbinom')            # default: learn
    fixed = get_priors(len(teams), idx_to_team, 'negbinom', sigma='fixed')
    for key in ('sigma_attack', 'sigma_defence'):
        prior = learnt[key]
        assert isinstance(prior, bilby.core.prior.HalfNormal)
        assert prior.minimum == 0 and np.isclose(prior.sigma, 0.5)
        assert fixed[key] == 1.0
    with pytest.raises(ValueError, match='sigma must be'):
        get_priors(len(teams), idx_to_team, 'negbinom', sigma='free')


def test_learnt_sigma_feeds_likelihood(rng):
    """Smaller sigma shrinks every strength, so the fit to the data changes."""
    sample = make_sample(3, rng)
    L = MultiSeasonFootballLikelihood(_tiny_data(), 3, 'poisson')
    full = _loglik(L, sample)
    zero = _loglik(L, dict(sample, sigma_attack=0.0, sigma_defence=0.0))
    assert not np.isclose(full, zero)
    # with sigma = 0 every team is average, so only mu and home advantage matter
    lh, la = np.exp(sample['mu'] + sample['home_adv']), np.exp(sample['mu'])
    d = _tiny_data()[0]
    expected = poisson.logpmf(d['home_goals'], lh).sum() + poisson.logpmf(d['away_goals'], la).sum()
    assert np.isclose(zero, expected)


def test_real_data_finite(core_seasons, team_index, rng):
    teams, team_to_idx, _ = team_index
    data = to_likelihood_arrays([pre_split_matches(s) for s in core_seasons], team_to_idx)
    for model_type in ('poisson', 'negbinom'):
        L = MultiSeasonFootballLikelihood(data, len(teams), model_type)
        assert np.isfinite(_loglik(L, make_sample(len(teams), rng)))
