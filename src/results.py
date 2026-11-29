"""Read a fitted bilby result together with its model type and team index."""
from __future__ import annotations

import bilby

from src.league_formats import build_team_index
from src.likelihood import check_model_type
from src.load_data import load_all_seasons


def load_result(path, model_type=None, data_dir='data'):
    """Return ``(result, model_type, teams)``.

    Results from ``run_league.py`` carry ``model_type`` and ``teams`` in their
    metadata. For older results without it, pass ``model_type`` explicitly; the
    team index is rebuilt from ``data_dir`` and checked against the posterior.
    """
    result = bilby.result.read_in_result(path)
    meta = result.meta_data or {}

    stored = meta.get('model_type')
    if model_type and stored and model_type != stored:
        raise ValueError(f"{path} was fitted with model_type={stored!r}, not {model_type!r}")
    model_type = model_type or stored
    if model_type is None:
        raise ValueError(f"{path} has no model_type metadata; pass --model poisson|negbinom")
    check_model_type(model_type)

    teams = meta.get('teams')
    if teams is None:
        teams = build_team_index(load_all_seasons(data_dir, which='core'))[0]
        print(f"Warning: {path} has no team index; rebuilt it from {data_dir}. "
              "This is only correct if the fit used the same seasons.")
    n_in_posterior = sum(c.startswith('attack_raw_') for c in result.posterior.columns)
    if n_in_posterior != len(teams):
        raise ValueError(f"Posterior has {n_in_posterior} teams but the index has {len(teams)}")
    if model_type == 'negbinom' and 'r' not in result.posterior.columns:
        raise ValueError(f"{path} has no 'r' samples, so it is not a Negative Binomial fit")
    return result, model_type, list(teams)
