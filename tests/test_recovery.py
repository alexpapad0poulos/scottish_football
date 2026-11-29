"""Tests for the injection values, the mock generator and the recovery check."""
import json
import os

import bilby
import numpy as np
import pandas as pd
import pytest

import generate_mock_season_data
import recovery_check
from src.injection import mle_sample, mle_strengths
from src.likelihood import effective_strengths, get_priors
from src.load_data import load_all_seasons
from tests.conftest import DATA_DIR


@pytest.fixture(scope='module')
def mle(core_seasons, team_index):
    return mle_sample(core_seasons, team_index[1], 'negbinom', r=30.0)


def test_mle_sample_reproduces_fitted_strengths(core_seasons, team_index, mle):
    teams, team_to_idx, _ = team_index
    mu, home_adv, attack, defence = mle_strengths(core_seasons, team_to_idx)
    att, dfn = effective_strengths(mle, len(teams))
    assert np.allclose(att, attack) and np.allclose(dfn, defence)
    assert np.isclose(mle['mu'], mu) and np.isclose(mle['home_adv'], home_adv)
    raw = np.array([mle[f'attack_raw_{i}'] for i in range(len(teams))])
    assert np.isclose(raw.std(), 1.0)                       # raw values have unit spread
    assert mle['r'] == 30.0


def test_mle_values_are_football_sensible(team_index, mle):
    teams = team_index[0]
    att, dfn = effective_strengths(mle, len(teams))
    best = {teams[i] for i in np.argsort(-(att + dfn))[:2]}
    assert best == {'Celtic', 'Rangers'}
    assert 0.1 < mle['home_adv'] < 0.4                       # home advantage ~ 10-50% more goals
    assert 1.0 < np.exp(mle['mu']) < 1.5                     # away goals per match for an average side
    assert 0.1 < mle['sigma_attack'] < 0.5 and 0.1 < mle['sigma_defence'] < 0.5


def test_poisson_injection_has_no_r(core_seasons, team_index):
    assert 'r' not in mle_sample(core_seasons, team_index[1], 'poisson')


# ---------- recovery_table ----------
def _posterior_around(sample, n_draws, rng, noise=0.05, shift=0.0):
    rows = []
    for _ in range(n_draws):
        row = {k: v + rng.normal(0, noise) for k, v in sample.items()}
        row['sigma_attack'] = sample['sigma_attack'] * (1 + rng.normal(0, 0.02))
        row['sigma_defence'] = sample['sigma_defence'] * (1 + rng.normal(0, 0.02))
        row['attack_raw_1'] += shift                       # optional bias on one team
        rows.append(row)
    return pd.DataFrame(rows)


def _injected(sample, teams):
    att, dfn = effective_strengths(sample, len(teams))
    return {'model_type': 'negbinom', 'teams': teams, 'sample': sample,
            'effective': {'attack': dict(zip(teams, att)), 'defence': dict(zip(teams, dfn))}}


def test_recovery_table_unbiased_posterior(team_index, mle, rng):
    teams = team_index[0]
    table = recovery_check.recovery_table(_posterior_around(mle, 2000, rng), teams, _injected(mle, teams))
    assert len(table) == 2 * len(teams) + 5                 # strengths + mu, home_adv, 2 sigmas, r
    assert table['in90'].mean() > 0.75
    assert abs(table['z'].mean()) < 0.5


def test_recovery_table_flags_bias(team_index, mle, rng):
    teams = team_index[0]
    table = recovery_check.recovery_table(_posterior_around(mle, 2000, rng, shift=2.0),
                                          teams, _injected(mle, teams))
    celtic = table[(table['parameter'] == 'Celtic') & (table['group'] == 'attack')].iloc[0]
    assert not celtic['in90'] and celtic['z'] > 3


def test_fixed_sigma_not_compared(team_index, mle, rng):
    teams = team_index[0]
    post = _posterior_around(mle, 200, rng).assign(sigma_attack=1.0, sigma_defence=1.0)
    table = recovery_check.recovery_table(post, teams, _injected(mle, teams))
    assert not table['parameter'].isin(['sigma_attack', 'sigma_defence']).any()


# ---------- end to end: generate -> (fake fit) -> recovery_check ----------
def test_mle_mock_generation_and_recovery(tmp_path, team_index, rng):
    teams, _, idx_to_team = team_index
    out = tmp_path / 'mock'
    generate_mock_season_data.main(['--injection', 'mle', '--n-seasons', '3', '--data-dir', DATA_DIR,
                                    '--outdir', str(out)])
    assert len(load_all_seasons(str(out))) == 3
    injected = json.loads((out / 'injected_parameters.json').read_text())
    assert injected['model_type'] == 'negbinom' and injected['sample']['r'] == 30.0
    assert 'maximum-likelihood' in injected['source']

    post = _posterior_around(injected['sample'], 300, rng)
    result = bilby.core.result.Result(
        label='mockfit', outdir=str(tmp_path), posterior=post,
        meta_data=dict(model_type='negbinom', teams=teams),
        priors=bilby.core.prior.PriorDict(get_priors(len(teams), idx_to_team, 'negbinom')),
        search_parameter_keys=list(post.columns))
    result.save_to_file(extension='json', overwrite=True)

    recovery_check.main(['--result', os.path.join(tmp_path, 'mockfit_result.json'),
                         '--injected', str(out / 'injected_parameters.json'), '--outdir', str(tmp_path)])
    table = pd.read_csv(tmp_path / 'recovery_table.csv')
    assert len(table) == 2 * len(teams) + 5
    assert (tmp_path / 'recovery.png').exists()


def test_generator_needs_exactly_one_source():
    with pytest.raises(SystemExit):
        generate_mock_season_data.parse_args([])
    with pytest.raises(SystemExit):
        generate_mock_season_data.parse_args(['--injection', 'mle', '--result', 'x.json'])
