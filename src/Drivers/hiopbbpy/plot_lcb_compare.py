#!/usr/bin/env python3
"""Plot coupled LCB experiments using summarize_lcb_compare.py's CSV parser."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')  # headless execution on Dane
import matplotlib.pyplot as plt
import numpy as np

from summarize_lcb_compare import (
    CONFIG, META, discover, read_csv, compare_row, integer, num, finite, same_meta,
)

ORDER = ('se', 'matern12', 'matern32', 'matern52')
LABEL = dict(zip(ORDER, ('SE', 'Matern 1/2', 'Matern 3/2', 'Matern 5/2')))


def plots(data, out, title, atol, rtol, fmt):
    out.mkdir(parents=True, exist_ok=True)
    kernels = sorted(data, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))
    labels = [LABEL.get(k, k) for k in kernels]
    colors = {k: f'C{i % 10}' for i, k in enumerate(kernels)}
    linthresh = max(1e-12, atol + rtol)

    def save(fig, ax, name):
        ax.set_title(title)
        ax.grid(True, alpha=.2)
        fig.tight_layout()
        fig.savefig(out / f'{name}.{fmt}', dpi=180, bbox_inches='tight')
        plt.close(fig)

    # Same valid-pair denominator and tolerance as the numerical summarizer.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(kernels))
    totals = np.array([sum(x[1]['paired'] for x in data[k]['rows']) for k in kernels])
    for field, name in [('bnb_wins', 'BnB wins'), ('ties', 'Ties'), ('bnb_worse', 'BnB worse')]:
        counts = np.array([sum(x[1][field] for x in data[k]['rows']) for k in kernels])
        pct = np.divide(100. * counts, totals, out=np.zeros(len(kernels)), where=totals > 0)
        ax.bar(labels, pct, bottom=bottom, label=name)
        bottom += pct
    for j, k in enumerate(kernels):
        ax.text(j, 102, f'{totals[j]}/{data[k]["expected"]}', ha='center', fontsize=9)
    ax.set(ylim=(0, 116), ylabel='Valid comparisons (%)', xlabel='GP kernel (valid / expected above bars)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, -0.32), ncol=3)
    save(fig, ax, 'win_tie_loss')

    # ECDFs on identical subsets: only paired rows with a finite, noncontradicted bound.
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k in kernels:
        matched = [(max(0., d), max(0., u)) for _, c, _, d, u in data[k]['rows']
                   if c['paired'] and finite(d, u) and not c['bound_violations']]
        if not matched:
            continue
        for j, style in enumerate(('-', '--')):
            x = np.sort([p[j] for p in matched]); y = np.arange(1, len(x)+1) / len(x)
            ax.step(np.r_[0., x], np.r_[0., y], where='post', color=colors[k], ls=style,
                    label=f'{LABEL.get(k,k)} ({"observed" if j==0 else "upper bound"}, n={len(x)})')
    ax.set(xscale='symlog', xlabel='Multistart LCB suboptimality bound', ylabel='Empirical CDF', ylim=(0, 1.04))
    ax.set_xscale('symlog', linthresh=linthresh)
    if ax.lines: ax.legend(fontsize=8)
    save(fig, ax, 'suboptimality_ecdf')

    # Signed differences expose worse BnB outcomes, even near zero.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, k in enumerate(kernels):
        vals = [d for _, c, _, d, _ in data[k]['rows'] if c['paired']]
        if vals:
            ax.boxplot(vals, positions=[j], widths=.5, manage_ticks=False, showfliers=True)
    ax.axhline(0, color='.45', lw=1)
    ax.set_xticks(range(len(kernels)), labels)
    ax.set_yscale('symlog', linthresh=linthresh)
    ax.set(ylabel='LCB(MS) - LCB(BnB)')
    save(fig, ax, 'signed_gap')

    # Median and interquartile range across valid seeds, without imputing missing rows.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in kernels:
        by_iter = defaultdict(list)
        for row, c, _, d, _ in data[k]['rows']:
            if c['paired']:
                by_iter[integer(row, 'iteration')].append(d)
        if not by_iter:
            continue
        it = sorted(by_iter)
        q = np.array([np.quantile(by_iter[i], [.25, .5, .75]) for i in it])
        ax.plot(it, q[:, 1], 'o-', ms=3, color=colors[k], label=LABEL.get(k,k))
        ax.fill_between(it, q[:, 0], q[:, 2], color=colors[k], alpha=.15)
    ax.axhline(0, color='.45', lw=1)
    ax.set_yscale('symlog', linthresh=linthresh)
    ax.set(xlabel='BO iteration', ylabel='Signed LCB gap (median and IQR)')
    if ax.get_legend_handles_labels()[0]: ax.legend()
    save(fig, ax, 'gap_vs_iteration')

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    all_times = []
    for k in kernels:
        times = [(num(r, 'ms_time'), num(r, 'bnb_walltime')) for r, c, _, _, _ in data[k]['rows'] if c['paired']]
        times = [(x, y) for x, y in times if finite(x, y) and min(x, y) > 0]
        if times:
            x, y = np.array(times).T
            all_times.extend(x); all_times.extend(y)
            ax.scatter(x, y, s=12, alpha=.45, color=colors[k], label=LABEL.get(k,k))
    if all_times:
        lo, hi = min(all_times), max(all_times)
        ax.plot([lo, hi], [lo, hi], '--', color='.45', label='Equal time')
        ax.set(xscale='log', yscale='log')
        ax.legend()
    else:
        ax.text(.5, .5, 'No valid positive paired times', transform=ax.transAxes, ha='center')
    ax.set(xlabel='Multistart wall time (s)', ylabel='BnB wall time (s)')
    save(fig, ax, 'timing')
    print(f'Plots: {out.resolve()}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='campaign, parent of campaigns, manifest, or comparison CSV')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--atol', type=float, default=1e-8)
    p.add_argument('--rtol', type=float, default=1e-6)
    p.add_argument('--format', choices=['png', 'svg'], default='png')
    a = p.parse_args()
    if not a.root.exists() or not finite(a.atol, a.rtol) or min(a.atol, a.rtol) < 0:
        p.error('existing root and finite nonnegative tolerances required')
    groups = defaultdict(lambda: defaultdict(lambda: {'rows': [], 'expected': 0}))
    keys = tuple(k for k in CONFIG if k != 'kernel')
    for path, (meta, campaign, _) in discover(a.root):
        group = (campaign, *(meta.get(k, '') for k in keys))
        bucket = groups[group][meta.get('kernel', '')]
        expected = integer(meta, 'maxboiter')
        bucket['expected'] += expected or 0
        rows, issue = read_csv(path)
        if issue:
            print(f'WARNING: {path}: {issue}', file=sys.stderr)
        seen = set()
        for row in rows:
            i = integer(row, 'iteration')
            if i is None or i < 1 or (expected is not None and i > expected) or i in seen or not all(same_meta(row, meta, k) for k in META):
                print(f'WARNING: skipped invalid row in {path}', file=sys.stderr)
                continue
            seen.add(i)
            c, v, flags, d, u, _ = compare_row(row, a.atol, a.rtol)
            bucket['rows'].append((row, c, flags, d, u))
    if not groups:
        p.error('no comparison runs found')
    base = a.output_dir or ((a.root if a.root.is_dir() else a.root.parent) / 'plots')
    for j, (group, data) in enumerate(sorted(groups.items()), 1):
        if not any(x['rows'] for x in data.values()):
            print(f'WARNING: no readable rows for {group[0]}', file=sys.stderr)
            continue
        meta = dict(zip(keys, group[1:]))
        title = f'{meta["problem"]}, d={meta["nx"]}, n0={meta["nsamples"]}, BO={meta["maxboiter"]}'
        out = base if len(groups) == 1 else base / f'{j:03d}_{Path(group[0]).name}'
        plots(data, out, title, a.atol, a.rtol, a.format)
        for k, b in data.items():
            n = sum(x[1]['paired'] for x in b['rows'])
            if n < b['expected']:
                print(f'WARNING: {k}: {n}/{b["expected"]} valid pairs; inspect run_summary.csv', file=sys.stderr)


if __name__ == '__main__':
    main()
