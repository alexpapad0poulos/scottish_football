"""Choose "true" parameters for injection-recovery tests.

``mle_sample`` fits the Poisson model to real data by maximum likelihood (a few
seconds) and returns the estimates in posterior-row form, so they can be passed
straight to ``MatchModel.from_sample``. Poisson is used for the strengths
because the real data shows essentially no overdispersion once team strengths
are included (the NB maximum-likelihood r is ~750); the NB dispersion ``r`` to
inject is chosen separately and should lie inside its prior.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.league_formats import pre_split_matches, to_likelihood_arrays
from src.likelihood import MultiSeasonFootballLikelihood


def mle_strengths(seasons, team_to_idx, matches='pre_split'):
    """Poisson MLE: (mu, home_adv, centred attack, centred defence)."""
    n = len(team_to_idx)
    fit = [pre_split_matches(s) for s in seasons] if matches == 'pre_split' else seasons
    lik = MultiSeasonFootballLikelihood(to_likelihood_arrays(fit, team_to_idx), n, 'poisson')

    def unpack(x):
        p = dict(mu=x[0], home_adv=x[1], sigma_attack=1.0, sigma_defence=1.0)
        p.update({f'attack_raw_{i}': x[2 + i] for i in range(n)})
        p.update({f'defence_raw_{i}': x[2 + n + i] for i in range(n)})
        return p

    def nll(x):
        lik.parameters.update(unpack(x))
        # The likelihood ignores a common shift in strengths; pin it at zero.
        return -lik.log_likelihood() + 1e-3 * (x[2:2 + n].sum() ** 2 + x[2 + n:].sum() ** 2)

    res = minimize(nll, np.r_[0.2, 0.2, np.zeros(2 * n)], method='L-BFGS-B',
                   bounds=[(-3, 3), (-2, 2)] + [(-5, 5)] * (2 * n))
    if not res.success:
        raise RuntimeError(f"MLE did not converge: {res.message}")
    attack, defence = res.x[2:2 + n], res.x[2 + n:]
    return res.x[0], res.x[1], attack - attack.mean(), defence - defence.mean()


def mle_sample(seasons, team_to_idx, model_type='negbinom', r=30.0, matches='pre_split'):
    """MLE parameters as a posterior-style row.

    The strength scales are set to the spread (SD) of the fitted strengths and
    the raw parameters to strength / scale, so ``effective_strengths`` returns
    the fitted strengths exactly. Note that this scale is the spread of these 19
    clubs, which is what the hierarchical ``sigma`` estimates only approximately.
    """
    mu, home_adv, attack, defence = mle_strengths(seasons, team_to_idx, matches)
    sigma_a, sigma_d = attack.std(), defence.std()
    sample = {'mu': float(mu), 'home_adv': float(home_adv),
              'sigma_attack': float(sigma_a), 'sigma_defence': float(sigma_d)}
    if model_type == 'negbinom':
        sample['r'] = float(r)
    for i in range(len(attack)):
        sample[f'attack_raw_{i}'] = float(attack[i] / sigma_a)
        sample[f'defence_raw_{i}'] = float(defence[i] / sigma_d)
    return sample
