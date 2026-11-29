"""Goals model: priors, likelihood, and the shared parameter transform.

log(lambda_home) = mu + home_adv + attack[home] - defence[away]
log(lambda_away) = mu            + attack[away] - defence[home]

Goals are Poisson or Negative Binomial (mean lambda, dispersion r).
``effective_strengths`` and ``expected_goals`` are the single definition of the
model used by both the likelihood and the simulator, so the two cannot drift.
"""
from __future__ import annotations

import bilby
import numpy as np
from scipy.stats import nbinom, poisson

MODEL_TYPES = ('poisson', 'negbinom')
SIGMA_MODES = ('learn', 'fixed')
SIGMA_PRIOR_SCALE = 0.5  # HalfNormal scale for sigma_attack / sigma_defence


def check_model_type(model_type: str) -> str:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {model_type!r}")
    return model_type


def effective_strengths(params, n_teams: int):
    """Attack and defence arrays from raw parameters.

    Scales by sigma and centres to sum to zero. The likelihood is invariant to
    adding a constant to every raw value, so centring is required for the
    strengths (and hence simulated goal rates) to be identified.
    """
    attack = np.array([params[f'attack_raw_{i}'] for i in range(n_teams)], dtype=float)
    defence = np.array([params[f'defence_raw_{i}'] for i in range(n_teams)], dtype=float)
    attack *= params['sigma_attack']
    defence *= params['sigma_defence']
    return attack - attack.mean(), defence - defence.mean()


def expected_goals(mu, home_adv, attack, defence, home_idx, away_idx):
    """Expected home and away goals for arrays of fixtures."""
    lam_home = np.exp(mu + home_adv + attack[home_idx] - defence[away_idx])
    lam_away = np.exp(mu + attack[away_idx] - defence[home_idx])
    return lam_home, lam_away


def get_priors(n_teams: int, idx_to_team: dict, model_type: str = "poisson",
               sigma: str = "learn"):
    """Priors for the goals model.

    ``sigma='learn'`` gives the strength scales a HalfNormal(0.5) prior, so the
    spread of team strengths is estimated and low-data clubs are partially pooled
    towards the league average. ``sigma='fixed'`` reproduces the original model
    (scales fixed at 1, i.e. an independent N(0, 1) prior on each strength).
    """
    check_model_type(model_type)
    if sigma not in SIGMA_MODES:
        raise ValueError(f"sigma must be one of {SIGMA_MODES}, got {sigma!r}")
    priors = dict()

    # Global intercept (log goals)
    priors['mu'] = bilby.core.prior.TruncatedNormal(
        mu=0, sigma=1.5, minimum=-10, maximum=10, latex_label=r"$\mu$")
    # Home advantage
    priors['home_adv'] = bilby.core.prior.TruncatedNormal(
        mu=0, sigma=0.3, minimum=-5, maximum=5, latex_label=r"$h$")
    # Spread of team strengths (non-centred: strength = raw * sigma, then centred)
    if sigma == 'learn':
        priors['sigma_attack'] = bilby.core.prior.HalfNormal(
            sigma=SIGMA_PRIOR_SCALE, latex_label=r"$\sigma_\alpha$")
        priors['sigma_defence'] = bilby.core.prior.HalfNormal(
            sigma=SIGMA_PRIOR_SCALE, latex_label=r"$\sigma_\delta$")
    else:
        priors['sigma_attack'] = 1.
        priors['sigma_defence'] = 1.

    # Team-level raw parameters (non-centred)
    for i in range(n_teams):
        team_name = idx_to_team[i]
        priors[f'attack_raw_{i}'] = bilby.core.prior.TruncatedNormal(
            mu=0, sigma=1, minimum=-20, maximum=20,
            latex_label=fr"$\alpha_{{{team_name}}}$")
        priors[f'defence_raw_{i}'] = bilby.core.prior.TruncatedNormal(
            mu=0, sigma=1, minimum=-20, maximum=20,
            latex_label=fr"$\delta_{{{team_name}}}$")

    # Negative Binomial overdispersion
    if model_type == "negbinom":
        priors['r'] = bilby.core.prior.TruncatedNormal(
            mu=30, sigma=20, minimum=0.1, maximum=200, latex_label=r"$r$")

    return priors


class MultiSeasonFootballLikelihood(bilby.Likelihood):
    def __init__(self, season_data, n_teams: int, model_type: str = "poisson"):
        self.model_type = check_model_type(model_type)
        self.n_teams = n_teams

        # Concatenate once; the likelihood treats all matches as exchangeable.
        self.home_idx = np.concatenate([s['home_idx'] for s in season_data]).astype(int)
        self.away_idx = np.concatenate([s['away_idx'] for s in season_data]).astype(int)
        self.home_goals = np.concatenate([s['home_goals'] for s in season_data]).astype(int)
        self.away_goals = np.concatenate([s['away_goals'] for s in season_data]).astype(int)
        for name in ('home_idx', 'away_idx'):
            idx = getattr(self, name)
            if idx.min() < 0 or idx.max() >= n_teams:
                raise ValueError(f"{name} out of range for n_teams={n_teams}")

        parameters = dict(mu=0.0, home_adv=0.0, sigma_attack=1.0, sigma_defence=1.0)
        if self.model_type == "negbinom":
            parameters['r'] = 10.0
        for i in range(n_teams):
            parameters[f'attack_raw_{i}'] = 0.0
            parameters[f'defence_raw_{i}'] = 0.0
        super().__init__(parameters=parameters)

    def log_likelihood(self):
        p = self.parameters
        attack, defence = effective_strengths(p, self.n_teams)
        lam_home, lam_away = expected_goals(p['mu'], p['home_adv'], attack, defence,
                                            self.home_idx, self.away_idx)
        if self.model_type == "poisson":
            return (np.sum(poisson.logpmf(self.home_goals, lam_home))
                    + np.sum(poisson.logpmf(self.away_goals, lam_away)))
        r = p['r']
        return (np.sum(nbinom.logpmf(self.home_goals, r, r / (r + lam_home)))
                + np.sum(nbinom.logpmf(self.away_goals, r, r / (r + lam_away))))
