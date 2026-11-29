"""Posterior predictive comparison of league formats.

For each posterior draw, simulates a 12-club season (cycling through the real
seasons' line-ups) under each format and records the Old Firm gap metrics.

Example:
    python ppc_run.py --result out_negbinom/football_multiseason_result.json
"""
import argparse
import os

import numpy as np

from src.league_format_sim import run_comparison, summarise_metrics
from src.league_formats import season_lineups
from src.likelihood import MODEL_TYPES
from src.load_data import load_all_seasons
from src.plotting import plot_format_comparison
from src.results import load_result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', required=True, help="bilby *_result.json")
    p.add_argument('--model', choices=MODEL_TYPES, default=None,
                   help="only needed for results without model_type metadata")
    p.add_argument('--data-dir', default='data')
    p.add_argument('--n-sims', type=int, default=2500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--old-firm', nargs=2, default=['Celtic', 'Rangers'])
    p.add_argument('--outdir', default=None, help="default: the result's directory")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.result))
    os.makedirs(outdir, exist_ok=True)

    result, model_type, teams = load_result(args.result, args.model, args.data_dir)
    team_to_idx = {t: i for i, t in enumerate(teams)}
    lineups = season_lineups(load_all_seasons(args.data_dir, which='core'), team_to_idx)
    old_firm = [team_to_idx[t] for t in args.old_firm]
    print(f"Model: {model_type}; {len(teams)} teams; {len(lineups)} season line-ups")

    metrics = run_comparison(result.posterior, lineups, old_firm, len(teams), model_type,
                             args.n_sims, np.random.default_rng(args.seed))
    summary = summarise_metrics(metrics)

    metrics.to_csv(os.path.join(outdir, 'format_metrics_draws.csv'), index=False)
    summary.to_csv(os.path.join(outdir, 'format_metrics_summary.csv'), index=False)
    plot_format_comparison(metrics, os.path.join(outdir, 'format_comparison.png'),
                           title=f"Format comparison ({model_type}, {args.n_sims} draws)")
    print(summary.to_string(index=False, float_format='%.3f'))
    print(f"Outputs written to {outdir}")


if __name__ == "__main__":
    main()
