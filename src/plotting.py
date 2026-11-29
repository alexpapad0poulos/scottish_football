"""Figures for the format comparison and hold-out validation."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # batch jobs have no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

FORMAT_LABELS = {'nosplit44': 'No split (44)', 'split32': 'Split 32', 'split38': 'Split 38'}


def plot_format_comparison(metrics, outfile, metric_names=None, title=None):
    """KDE of each gap metric per format (median and 68% band), plus P(Old Firm top 2)."""
    formats = list(dict.fromkeys(metrics['format']))
    metric_names = metric_names or ['gap_mean', 'gap_median', 'gap_of3', 'p_top2']
    fig, axes = plt.subplots(1, len(metric_names), figsize=(5 * len(metric_names), 4))
    axes = np.atleast_1d(axes)

    for ax, metric in zip(axes, metric_names):
        by_fmt = {f: metrics.loc[metrics['format'] == f, metric].to_numpy() for f in formats}
        labels = [FORMAT_LABELS.get(f, f) for f in formats]
        if metric == 'p_top2':
            means = [v.mean() for v in by_fmt.values()]
            se = [v.std(ddof=1) / np.sqrt(len(v)) for v in by_fmt.values()]
            ax.bar(labels, means, yerr=se, alpha=0.7, color=[f'C{i}' for i in range(len(formats))])
            ax.set_ylim(0, 1)
            ax.set_ylabel("Probability (error bar: Monte Carlo SE)")
            ax.set_title("P(Old Firm finish top 2)")
            continue
        for i, (vals, label) in enumerate(zip(by_fmt.values(), labels)):
            sns.kdeplot(vals, fill=True, ax=ax, label=label, color=f'C{i}')
        top = ax.get_ylim()[1]
        for i, vals in enumerate(by_fmt.values()):
            lo, med, hi = np.percentile(vals, [16, 50, 84])
            ax.axvline(med, color=f'C{i}', linestyle='--')
            ax.fill_betweenx([0, top], lo, hi, color=f'C{i}', alpha=0.15)
        ax.set_ylim(0, top)
        ax.set_title(metric)
        ax.set_xlabel("PPG gap")
        ax.set_ylabel("Density")
        ax.legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_recovery(table, outfile, title=None):
    """Injected vs recovered strengths (68% / 90% intervals) and z-score per parameter."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, group in zip(axes[:2], ('attack', 'defence')):
        t = table[table['group'] == group]
        ax.vlines(t['truth'], t['q05'], t['q95'], color='C0', lw=1, alpha=0.5, label='90% interval')
        ax.vlines(t['truth'], t['q16'], t['q84'], color='C0', lw=4, alpha=0.8, label='68% interval')
        ax.plot(t['truth'], t['median'], 'o', color='C0', ms=4, label='Posterior median')
        lo = min(t['q05'].min(), t['truth'].min())
        hi = max(t['q95'].max(), t['truth'].max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1, label='Recovered = injected')
        for _, r in t.iterrows():
            ax.annotate(r['parameter'], (r['truth'], r['median']), fontsize=6,
                        xytext=(3, -8), textcoords='offset points', alpha=0.7)
        ax.set_xlabel(f'Injected {group} (centred)')
        ax.set_ylabel(f'Recovered {group}')
        ax.set_title(group.capitalize())
        ax.legend(loc='upper left', fontsize=8)

    ax = axes[2]
    labels = [f"{r['parameter']} ({r['group'][:3]})" if r['group'] != 'global' else r['parameter']
              for _, r in table.iterrows()]
    colors = ['C3' if g == 'global' else 'C0' for g in table['group']]
    y = np.arange(len(table))
    ax.axvspan(-1, 1, color='grey', alpha=0.15, label='|z| < 1')
    ax.axvspan(-1.645, 1.645, color='grey', alpha=0.08, label='|z| < 1.645')
    ax.scatter(table['z'], y, c=colors, s=14)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(y, labels, fontsize=5)
    ax.invert_yaxis()
    ax.set_xlabel('z = (median - injected) / posterior SD')
    ax.set_title('Standardised error (red = global parameters)')
    ax.legend(loc='lower right', fontsize=8)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def plot_holdout(sim_points, actual_points, outfile, title):
    """Simulated points intervals (68%, 90%, median) vs actual points per team.

    ``sim_points``: DataFrame (draws x team names); ``actual_points``: {team: points}.
    """
    teams = sorted(actual_points, key=actual_points.get, reverse=True)
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, team in enumerate(teams):
        p05, p16, p50, p84, p95 = np.percentile(sim_points[team], [5, 16, 50, 84, 95])
        ax.hlines(i, p05, p95, color='skyblue', lw=2, alpha=0.5, label='90% interval' if i == 0 else "")
        ax.hlines(i, p16, p84, color='steelblue', lw=6, alpha=0.8, label='68% interval' if i == 0 else "")
        ax.plot(p50, i, 'wo', markersize=4, zorder=4)
    ax.scatter([actual_points[t] for t in teams], range(len(teams)),
               color='red', marker='D', s=70, label='Actual', zorder=5)
    ax.set_yticks(range(len(teams)), teams)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Total points')
    ax.invert_yaxis()
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)
