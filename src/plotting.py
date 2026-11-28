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
