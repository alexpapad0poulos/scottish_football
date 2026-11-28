"""Hold-out check: predict a season's pre-split points from a fit that excluded it.

Fit first with ``run_league.py --exclude-season <LABEL>``, then:
    python LOO.py --result out_holdout_200304/football_multiseason_result.json --season 200304
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.league_format_sim import simulate_fixture_points
from src.league_formats import encode, pre_split_matches
from src.likelihood import MODEL_TYPES
from src.load_data import find_season_file, load_season
from src.plotting import plot_holdout
from src.results import load_result
from src.table import compute_table


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', required=True, help="bilby *_result.json")
    p.add_argument('--season', default='200304', help="held-out season label")
    p.add_argument('--model', choices=MODEL_TYPES, default=None,
                   help="only needed for results without model_type metadata")
    p.add_argument('--data-dir', default='data')
    p.add_argument('--n-sims', type=int, default=5000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', default=None, help="default: the result's directory")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.result))
    os.makedirs(outdir, exist_ok=True)

    result, model_type, teams = load_result(args.result, args.model, args.data_dir)
    fitted = (result.meta_data or {}).get('seasons')
    if fitted is not None and args.season in fitted:
        print(f"Warning: season {args.season} was part of the fit, so this is not a hold-out test.")

    team_to_idx = {t: i for i, t in enumerate(teams)}
    pre = encode(pre_split_matches(load_season(find_season_file(args.data_dir, args.season))),
                 team_to_idx)
    actual = compute_table(pre)['Pts'].to_dict()

    points = simulate_fixture_points(result.posterior, pre['home_idx'], pre['away_idx'],
                                     len(teams), model_type, args.n_sims,
                                     np.random.default_rng(args.seed))
    sim = pd.DataFrame(points, columns=teams)[list(actual)]

    plot_holdout(sim, actual, os.path.join(outdir, f'holdout_{args.season}.png'),
                 f"{args.season[:4]}/{args.season[4:]} pre-split: predicted vs actual points "
                 f"({model_type})")
    print(f"Outputs written to {outdir}")


if __name__ == "__main__":
    main()
