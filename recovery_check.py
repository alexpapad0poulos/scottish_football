"""Injection-recovery check: compare a fit on mock data with the injected truth.

Team strengths are compared after the same scaling and centring the model uses
(``effective_strengths``), since only centred strengths are identified.

Example:
    python recovery_check.py --result out_mock_negbinom/football_multiseason_result.json \
        --injected sim_data_100/injected_parameters.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.plotting import plot_recovery
from src.results import load_result

GLOBALS = ('mu', 'home_adv', 'sigma_attack', 'sigma_defence', 'r')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', required=True, help="bilby *_result.json of the fit to mock data")
    p.add_argument('--injected', required=True, help="injected_parameters.json from the generator")
    p.add_argument('--data-dir', default='data',
                   help="only used to rebuild the team index for results without metadata")
    p.add_argument('--outdir', default=None, help="default: the result's directory")
    return p.parse_args(argv)


def posterior_strengths(posterior, n_teams):
    """(draws x teams) arrays of centred effective attack and defence."""
    out = []
    for kind, scale in (('attack', 'sigma_attack'), ('defence', 'sigma_defence')):
        raw = posterior[[f'{kind}_raw_{i}' for i in range(n_teams)]].to_numpy()
        eff = raw * posterior[scale].to_numpy()[:, None]
        out.append(eff - eff.mean(axis=1, keepdims=True))
    return out


def _row(name, group, samples, truth):
    q05, q16, q50, q84, q95 = np.percentile(samples, [5, 16, 50, 84, 95])
    sd = samples.std(ddof=1)
    return dict(parameter=name, group=group, truth=truth, median=q50, sd=sd,
                q05=q05, q16=q16, q84=q84, q95=q95,
                z=(q50 - truth) / sd if sd > 0 else np.nan,
                truth_percentile=float((samples < truth).mean()),
                in68=bool(q16 <= truth <= q84), in90=bool(q05 <= truth <= q95))


def recovery_table(posterior, teams, injected):
    attack, defence = posterior_strengths(posterior, len(teams))
    eff = injected['effective']
    rows = []
    for i, team in enumerate(teams):
        rows.append(_row(team, 'attack', attack[:, i], eff['attack'][team]))
        rows.append(_row(team, 'defence', defence[:, i], eff['defence'][team]))
    for key in GLOBALS:
        if key in posterior and key in injected['sample'] and posterior[key].nunique() > 1:
            rows.append(_row(key, 'global', posterior[key].to_numpy(), injected['sample'][key]))
    return pd.DataFrame(rows)


def summarise(table):
    lines = [f"Parameters compared: {len(table)}",
             f"Truth inside 68% interval: {table['in68'].mean():.0%} (expect ~68%)",
             f"Truth inside 90% interval: {table['in90'].mean():.0%} (expect ~90%)",
             f"Mean z (bias): {table['z'].mean():+.2f}   RMS z: {np.sqrt((table['z'] ** 2).mean()):.2f} "
             "(expect ~0 and ~1)"]
    worst = table.reindex(table['z'].abs().sort_values(ascending=False).index).head(5)
    lines.append("Largest deviations:")
    for _, r in worst.iterrows():
        lines.append(f"  {r['group']:8s} {r['parameter']:14s} truth {r['truth']:+.3f}  "
                     f"median {r['median']:+.3f}  z {r['z']:+.2f}")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.result))
    os.makedirs(outdir, exist_ok=True)

    with open(args.injected) as f:
        injected = json.load(f)
    result, model_type, teams = load_result(args.result, injected['model_type'], args.data_dir)
    if 'teams' in injected and set(injected['teams']) != set(teams):
        raise ValueError("Teams in the fit and the injection differ")

    table = recovery_table(result.posterior, teams, injected)
    table.to_csv(os.path.join(outdir, 'recovery_table.csv'), index=False)
    plot_recovery(table, os.path.join(outdir, 'recovery.png'),
                  title=f"Injection-recovery ({model_type}; {injected.get('source', '')})")
    print(summarise(table))
    print(f"Outputs written to {outdir}")


if __name__ == "__main__":
    main()
