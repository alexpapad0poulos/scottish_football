"""End-to-end smoke tests of the post-fit scripts against a fake bilby result."""
import json
import os

import bilby
import numpy as np
import pandas as pd
import pytest

import LOO
import generate_mock_season_data
import ppc_run
import run_league
from src.likelihood import get_priors
from src.load_data import load_all_seasons
from tests.conftest import DATA_DIR, make_posterior


def _fake_result(tmp_path, team_index, meta, label):
    teams, _, idx_to_team = team_index
    rng = np.random.default_rng(0)
    post = make_posterior(len(teams), rng, n_draws=60, strong=(1, 15))
    result = bilby.core.result.Result(
        label=label, outdir=str(tmp_path), posterior=post, meta_data=meta,
        priors=bilby.core.prior.PriorDict(get_priors(len(teams), idx_to_team, 'negbinom')),
        search_parameter_keys=list(post.columns))
    result.save_to_file(extension='json', overwrite=True)
    return os.path.join(tmp_path, f'{label}_result.json')


@pytest.fixture
def fake_result(tmp_path, team_index):
    meta = dict(model_type='negbinom', teams=team_index[0], seasons=[], excluded_seasons=['200304'])
    return _fake_result(tmp_path, team_index, meta, 'fake')


def test_ppc_run(fake_result, tmp_path):
    out = tmp_path / 'ppc'
    ppc_run.main(['--result', fake_result, '--data-dir', DATA_DIR, '--n-sims', '40', '--outdir', str(out)])
    summary = pd.read_csv(out / 'format_metrics_summary.csv')
    assert set(summary['format']) == {'nosplit44', 'split32', 'split38'}
    draws = pd.read_csv(out / 'format_metrics_draws.csv')
    assert len(draws) == 120 and draws['season'].nunique() == 20
    assert (out / 'format_comparison.png').exists()


def test_ppc_run_model_checks(fake_result, tmp_path, team_index):
    with pytest.raises(ValueError, match="fitted with model_type='negbinom'"):
        ppc_run.main(['--result', fake_result, '--model', 'poisson', '--data-dir', DATA_DIR,
                      '--n-sims', '2', '--outdir', str(tmp_path)])
    old = _fake_result(tmp_path, team_index, {}, 'old')
    with pytest.raises(ValueError, match='no model_type metadata'):
        ppc_run.main(['--result', old, '--data-dir', DATA_DIR, '--n-sims', '2', '--outdir', str(tmp_path)])
    ppc_run.main(['--result', old, '--model', 'negbinom', '--data-dir', DATA_DIR,
                  '--n-sims', '2', '--outdir', str(tmp_path / 'old')])


def test_loo(fake_result, tmp_path):
    LOO.main(['--result', fake_result, '--season', '200304', '--data-dir', DATA_DIR,
              '--n-sims', '50', '--outdir', str(tmp_path)])
    assert (tmp_path / 'holdout_200304.png').exists()


def test_mock_data_roundtrip(fake_result, tmp_path, team_index):
    out = tmp_path / 'mock'
    generate_mock_season_data.main(['--result', fake_result, '--data-dir', DATA_DIR,
                                    '--n-seasons', '3', '--outdir', str(out)])
    seasons = load_all_seasons(str(out))          # passes the same validation as real data
    assert len(seasons) == 3
    injected = json.loads((out / 'injected_parameters.json').read_text())
    assert injected['model_type'] == 'negbinom'
    assert set(injected['effective']['attack']) == set(team_index[0])
    assert np.isclose(sum(injected['effective']['attack'].values()), 0)


def test_run_league_args():
    args = run_league.parse_args(['--model', 'poisson', '--exclude-season', '200304', '200405'])
    assert args.model == 'poisson' and args.exclude_season == ['200304', '200405']
    defaults = run_league.parse_args([])
    assert defaults.model == 'negbinom' and defaults.sigma == 'learn'
    assert run_league.parse_args(['--sigma', 'fixed']).sigma == 'fixed'
