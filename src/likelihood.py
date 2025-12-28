import bilby
import numpy as np
from scipy.stats import poisson, nbinom


import bilby

import bilby

def get_priors(n_teams, idx_to_team, model_type="poisson"):
    priors = dict()

    # Global intercept (log goals)
    priors['mu'] = bilby.core.prior.TruncatedNormal(
        mu=0, sigma=1.5, minimum=-10, maximum=10, latex_label=r"$\mu$"
    )

    # Home advantage
    priors['home_adv'] = bilby.core.prior.TruncatedNormal(
        mu=0, sigma=0.3, minimum=-5, maximum=5, latex_label=r"$h$"
    )
    
    priors['sigma_attack'] = 1.
    priors['sigma_defence'] = 1.

    # Team-level raw parameters (non-centred)
    for i in range(n_teams):
        team_name = idx_to_team[i]
        
        priors[f'attack_raw_{i}'] = bilby.core.prior.TruncatedNormal(
            mu=0, sigma=1, 
            minimum=-20, 
            maximum=20, 
            latex_label=fr"$\alpha_{{{team_name}}}$"
        )

        priors[f'defence_raw_{i}'] = bilby.core.prior.TruncatedNormal(
            mu=0, sigma=1, 
            minimum=-20, 
            maximum=20,
            latex_label=fr"$\delta_{{{team_name}}}$"
        )

    # Negative Binomial overdispersion
    if model_type == "negbinom":
        priors['r'] = bilby.core.prior.TruncatedNormal(
            mu=30, sigma=20, minimum=0.1, maximum=200, latex_label=r"$r$"
        )

    return priors


class MultiSeasonFootballLikelihood(bilby.Likelihood):
    def __init__(self, season_data, n_teams, model_type = "poisson",):
        self.season_data = season_data
        self.n_teams = n_teams
        self.model_type = model_type

        parameters = dict(
            mu=0.0,
            home_adv=0.0,
            sigma_attack=0.2,
            sigma_defence=0.2,
            r = 10
        )

        for i in range(n_teams):
            parameters[f'attack_raw_{i}'] = 0.0
            parameters[f'defence_raw_{i}'] = 0.0

        super().__init__(parameters=parameters)

    def log_likelihood(self):
        mu = self.parameters['mu']
        sigma_a = self.parameters['sigma_attack']
        sigma_d = self.parameters['sigma_defence']
        home_adv = self.parameters['home_adv']

        attack = np.array([
            self.parameters[f'attack_raw_{i}'] for i in range(self.n_teams)
        ]) * sigma_a
        defence = np.array([
            self.parameters[f'defence_raw_{i}'] for i in range(self.n_teams)
        ]) * sigma_d
        

        attack -= attack.mean()
        defence -= defence.mean()

        # Concatenate all seasons
        home_idx = np.concatenate([s['home_idx'] for s in self.season_data])
        away_idx = np.concatenate([s['away_idx'] for s in self.season_data])
        home_goals = np.concatenate([s['home_goals'] for s in self.season_data])
        away_goals = np.concatenate([s['away_goals'] for s in self.season_data])

        # Compute Poisson rates
        lam_home = np.exp(mu + home_adv + attack[home_idx] - defence[away_idx])
        lam_away = np.exp(mu + attack[away_idx] - defence[home_idx])

        # Vectorized log-likelihood
        if self.model_type == "poisson":
            ll = np.sum(poisson.logpmf(home_goals, lam_home)) + np.sum(poisson.logpmf(away_goals, lam_away))
        elif self.model_type == "negbinom":
            r = self.parameters['r']

            p_home = r / (r + lam_home)
            p_away = r / (r + lam_away)

            ll = (
                np.sum(nbinom.logpmf(home_goals, r, p_home)) +
                np.sum(nbinom.logpmf(away_goals, r, p_away))
            )
        return ll
