"""Generate synthetic seasons from known ("injected") parameters for recovery tests.

Injected values are the posterior medians of a fitted result. Each synthetic
season uses a real season's 12-club line-up and the current 33 + 5 split format,
and is written in the same CSV layout as the real data, so it can be fitted with
``run_league.py --data-dir <outdir>`` unchanged.

Example:
    python generate_mock_season_data.py --result out_negbinom/football_multiseason_result.json \
        --n-seasons 20 --outdir sim_data
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.league_format_sim import MatchModel, simulate_format
from src.league_formats import season_lineups
from src.likelihood import MODEL_TYPES
from src.load_data import load_all_seasons
from src.results import load_result

FIRST_DATE = pd.Timestamp('2001-07-28')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', required=True, help="bilby *_result.json to take medians from")
    p.add_argument('--model', choices=MODEL_TYPES, default=None,
                   help="only needed for results without model_type metadata")
    p.add_argument('--data-dir', default='data', help="real data, for the line-ups")
    p.add_argument('--n-seasons', type=int, default=20)
    p.add_argument('--format', default='split38')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', default='sim_data')
    return p.parse_args(argv)


def injected_sample(posterior):
    """Posterior medians of every sampled and fixed parameter."""
    return posterior.median(numeric_only=True).to_dict()


def season_frame(matches, teams, first_date):
    """Matches (home_idx, away_idx, hg, ag) as a football-data.co.uk-style table.

    One match per day in simulation order, so pre-split games precede the split.
    """
    return pd.DataFrame({
        'Div': 'SC0',
        'Date': [(first_date + pd.Timedelta(days=k)).strftime('%d/%m/%Y') for k in range(len(matches))],
        'HomeTeam': [teams[h] for h, _, _, _ in matches],
        'AwayTeam': [teams[a] for _, a, _, _ in matches],
        'FTHG': [hg for _, _, hg, _ in matches],
        'FTAG': [ag for _, _, _, ag in matches],
    })


def save_injected(sample, model, teams, path):
    payload = {
        'model_type': model.model_type,
        'sample': sample,
        'effective': {
            'mu': model.mu, 'home_adv': model.home_adv, 'r': model.r,
            'attack': dict(zip(teams, model.attack.tolist())),
            'defence': dict(zip(teams, model.defence.tolist())),
        },
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    result, model_type, teams = load_result(args.result, args.model, args.data_dir)
    team_to_idx = {t: i for i, t in enumerate(teams)}
    lineups = season_lineups(load_all_seasons(args.data_dir), team_to_idx)
    real_seasons = sorted(lineups)

    sample = injected_sample(result.posterior)
    model = MatchModel.from_sample(sample, len(teams), model_type)
    save_injected(sample, model, teams, os.path.join(args.outdir, 'injected_parameters.json'))

    for s in range(args.n_seasons):
        lineup = lineups[real_seasons[s % len(real_seasons)]]
        _, _, matches = simulate_format(args.format, lineup, model, rng, record=True)
        first_date = FIRST_DATE + pd.DateOffset(years=s)
        path = os.path.join(args.outdir, f'mock_{s + 1:03d}.csv')
        season_frame(matches, teams, first_date).to_csv(path, index=False)
    print(f"Wrote {args.n_seasons} seasons and injected_parameters.json to {args.outdir}")


if __name__ == "__main__":
    main()
