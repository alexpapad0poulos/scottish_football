"""Fit the multi-season goals model with bilby + nessai.

Example:
    python run_league.py --model negbinom --outdir out_negbinom
    python run_league.py --model negbinom --exclude-season 200304 --outdir out_holdout_200304
"""
import argparse

import bilby

from src.league_formats import build_team_index, pre_split_matches, to_likelihood_arrays
from src.likelihood import MODEL_TYPES, SIGMA_MODES, MultiSeasonFootballLikelihood, get_priors
from src.load_data import SEASON_SETS, load_all_seasons


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=MODEL_TYPES, default='negbinom')
    p.add_argument('--sigma', choices=SIGMA_MODES, default='learn',
                   help="learn the team-strength spread (HalfNormal(0.5) prior, default) "
                        "or fix it at 1 (original model)")
    p.add_argument('--data-dir', default='data')
    p.add_argument('--seasons', choices=SEASON_SETS, default='core',
                   help="'core': complete 12-club split seasons with both Old Firm clubs (default); "
                        "'all': every season in --data-dir")
    p.add_argument('--matches', choices=['pre_split', 'all'], default='pre_split',
                   help="fit only pre-split matches (default) or every match")
    p.add_argument('--exclude-season', nargs='*', default=[], metavar='LABEL',
                   help="season labels to leave out, e.g. 200304")
    p.add_argument('--outdir', default=None, help="default: out_<model>")
    p.add_argument('--label', default='football_multiseason')
    p.add_argument('--nlive', type=int, default=1000)
    p.add_argument('--npool', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-corner', action='store_true', help="skip the corner plot")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    outdir = args.outdir or f'out_{args.model}'

    seasons = load_all_seasons(args.data_dir, exclude=args.exclude_season, which=args.seasons)
    fit_matches = [pre_split_matches(s) for s in seasons] if args.matches == 'pre_split' else seasons
    teams, team_to_idx, idx_to_team = build_team_index(seasons)
    season_labels = [s['season'].iloc[0] for s in seasons]
    print(f"Seasons ({len(seasons)}): {season_labels}")
    print(f"Matches fitted: {sum(len(m) for m in fit_matches)} ({args.matches})")
    print(f"Teams ({len(teams)}): {teams}")

    likelihood = MultiSeasonFootballLikelihood(
        to_likelihood_arrays(fit_matches, team_to_idx), n_teams=len(teams), model_type=args.model)
    priors = get_priors(len(teams), idx_to_team, model_type=args.model, sigma=args.sigma)

    meta_data = dict(
        model_type=args.model,
        sigma=args.sigma,
        season_set=args.seasons,
        teams=teams,
        seasons=season_labels,
        excluded_seasons=list(args.exclude_season),
        matches=args.matches,
    )
    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler='nessai',
        nlive=args.nlive,
        outdir=outdir,
        label=args.label,
        npool=args.npool,
        seed=args.seed,
        meta_data=meta_data,
    )
    if not args.no_corner:
        result.plot_corner()


if __name__ == '__main__':
    main()
