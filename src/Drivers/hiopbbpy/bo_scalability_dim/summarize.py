#!/usr/bin/env python3
"""Dimensional scaling plots, using nx=8 CSVs from bo_scalability_comp."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'se': 'SE', 'matern12': 'Matern 1/2',
          'matern32': 'Matern 3/2', 'matern52': 'Matern 5/2'}
# Fixed settings: do not include nx, kernel, or seed in the signature.
TEXT = ('problem', 'algorithm', 'batch_type')
INT = ('nsamples', 'bo_maxiter', 'nretraingp', 'optmode', 'bnbmaxiter',
       'n_obj_workers', 'batch_size', 'bnb_batch_max_add', 'bnb_warmstart_nodes', 'n_start')
FLOAT = ('bnbtol', 'relbnbtol', 'bnbmaxtime')
BOOL = ('bnb_warmstart', 'bnb_compare')
TIMES = ('iter_wall_s', 'acq_wall_s', 'gp_wall_s', 'gp_virtual_wall_s',
         'batch_select_wall_s', 'obj_wall_s', 'bnb_time')
COUNTS = ('bnb_num_branches', 'bnb_num_initial_boxes', 'bnb_ntrain', 'n_obj_evals')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def boolean(v):
    v = str(v).lower().strip()
    if v in ('1', 'true'): return True
    if v in ('0', 'false'): return False
    raise ValueError(f'invalid boolean {v!r}')


def signature(r):
    return (tuple(r[k] for k in TEXT) + tuple(int(r[k]) for k in INT)
            + tuple(float(r[k]) for k in FLOAT) + tuple(boolean(r[k]) for k in BOOL))


def key(r):
    return r['kernel'], int(r['nx']), int(r['seed'])


def load_run(rows, niter, p):
    r = rows[0]
    sig = signature(r)
    if any(signature(x) != sig or key(x) != key(r) for x in rows):
        raise ValueError('inconsistent metadata within run')
    if r['algorithm'] != 'bnb' or boolean(r['bnb_compare']) or int(r['batch_size']) != p:
        raise ValueError('expected BnB, no comparison mode, batch_size == workers')
    rows = sorted(rows, key=lambda x: int(x['iteration']))
    if int(r['bo_maxiter']) != niter or [int(x['iteration']) for x in rows] != list(range(1, niter+1)):
        raise ValueError(f'incomplete run: {len(rows)}/{niter} iterations (or invalid indices)')
    if any(x['bnb_stop_reason'].lower() in ('worker_failure', 'exception', 'none', '') for x in rows):
        raise ValueError('failed or missing BnB status')
    v = {k: np.array([float(x[k]) for x in rows]) for k in TIMES+COUNTS}
    if any(not np.all(np.isfinite(a)) or np.any(a < 0) for a in v.values()):
        raise ValueError('negative or nonfinite timings/counts')
    if np.any(v['iter_wall_s'] <= 0) or np.any(v['acq_wall_s'] <= 0):
        raise ValueError('nonpositive iteration or acquisition time')
    if np.any(v['bnb_time'] > v['acq_wall_s'] + 1e-3):
        raise ValueError('BnB search exceeds acquisition time')
    if (np.any(v['bnb_num_initial_boxes'] < 1) or np.any(v['bnb_ntrain'] < 1)
            or np.any(v['n_obj_evals'] < 1) or np.any(v['n_obj_evals'] > p)):
        raise ValueError('invalid box, training, or evaluation count')
    v['gp'] = v['gp_wall_s'] + v['gp_virtual_wall_s']
    # Components are nonoverlapping; residual includes diagnostics and bookkeeping.
    v['other'] = v['iter_wall_s'] - v['acq_wall_s'] - v['gp'] - v['batch_select_wall_s'] - v['obj_wall_s']
    if np.any(v['other'] < -1e-6):
        raise ValueError('timing components exceed iteration time')
    v['other'] = np.maximum(v['other'], 0)
    v['gap'] = np.array([float(x['bnb_gap']) for x in rows])
    v['certified'] = np.array([boolean(x['bnb_certified']) for x in rows])
    v['budget'] = np.array([x['bnb_stop_reason'] == 'max_iter' for x in rows])
    v['time_limit'] = np.array([x['bnb_stop_reason'] == 'max_time' for x in rows])
    return sig, v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign', type=Path, help='dimensional campaign root')
    ap.add_argument('comp_campaign', type=Path, help='comparison campaign root (nx=8)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--allow-partial', action='store_true', help='use only seeds complete at every dimension for each kernel')
    ap.add_argument('--allow-unmarked', action='store_true', help='accept full CSVs without .done marker')
    args = ap.parse_args()
    root, comp = args.campaign.resolve(), args.comp_campaign.resolve()
    out = args.out or root/'summary'
    out.mkdir(parents=True, exist_ok=True)
    if not (root/'expected_runs.csv').is_file() or not (comp/'scaling').is_dir():
        ap.error('supply campaign roots (not the scaling or summary subdirectories)')
    manifest = read_csv(root/'expected_runs.csv')
    if not manifest: ap.error('empty manifest')
    ps = {int(r['p']) for r in manifest}
    ns = {int(r['bo_maxiter']) for r in manifest}
    if len(ps) != 1 or len(ns) != 1: ap.error('expected fixed worker count and BO iteration count')
    p, niter = ps.pop(), ns.pop()
    kernels = list(dict.fromkeys(r['kernel'] for r in manifest))
    seeds = sorted({int(r['seed']) for r in manifest})
    new_dims = sorted({int(r['nx']) for r in manifest})
    dims = sorted(set(new_dims) | {8})
    new_expected = {key(r) for r in manifest}
    if len(new_expected) != len(manifest) or new_expected != {(k,d,s) for k in kernels for d in new_dims for s in seeds}:
        ap.error('manifest must be a rectangular grid without duplicate runs')
    expected = {(k,d,s) for k in kernels for d in dims for s in seeds}
    # Reuse comparison files only for nx=8, and only if 8 is not explicitly rerun.
    sources = [(root, set(new_dims))] + ([(comp, {8})] if 8 not in new_dims else [])
    if 8 not in new_dims:
        commits = [r/'git_commit.txt' for r in (root, comp)]
        if all(f.is_file() for f in commits):
            a,b = [f.read_text().strip() for f in commits]
            if a and b and a != b:
                print('WARNING: different recorded Git commits; verify driver/solver code and local edits before comparing.', file=sys.stderr)
    runs, rejected = {}, []
    for folder, allowed_dims in sources:
        for path in sorted((folder/'scaling').glob('*.csv')):
            try:
                rows = read_csv(path)
                if not rows: raise ValueError('empty CSV')
                r = rows[0]
                k = key(r)
                if int(r['n_obj_workers']) != p or k[1] not in allowed_dims or k not in expected:
                    continue
                if not args.allow_unmarked and not Path(str(path)+'.done').is_file():
                    raise ValueError('missing successful-exit .done marker')
                sig, v = load_run(rows, niter, p)
            except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
                rejected.append(dict(file=str(path), reason=str(exc)))
                continue
            if k in runs: ap.error(f'duplicate completed run for {k}: {runs[k][2]} and {path}')
            runs[k] = sig, v, path
    write_csv(out/'rejected.csv', rejected, ['file','reason'])
    coverage = [dict(kernel=k,nx=d,p=p,seed=s,status='complete' if (k,d,s) in runs else 'missing_or_invalid')
                for k,d,s in sorted(expected)]
    write_csv(out/'coverage.csv', coverage)
    print(f'Valid runs: {len(runs)}/{len(expected)}; rejected files: {len(rejected)}')
    if not runs: ap.error('no valid runs; see rejected.csv')
    if len({r[0] for r in runs.values()}) != 1:
        ap.error('fixed metadata differs across selected runs; check p, batch size, warmstart, tolerances, etc.')
    if expected-set(runs) and not args.allow_partial:
        ap.error('missing runs; see coverage.csv and rejected.csv, or use --allow-partial')

    summary, iteration_rows, selected = [], [], []
    groups = {}
    for k in kernels:
        common = [s for s in seeds if all((k,d,s) in runs for d in dims)]
        print(f'{k}: matched seeds {common}')
        if not common: continue
        for d in dims:
            samples = [runs[k,d,s][1] for s in common]
            for s in common:
                selected.append(dict(kernel=k,nx=d,p=p,seed=s,file=str(runs[k,d,s][2])))
            v = {field: np.stack([a[field] for a in samples]) for field in samples[0]}
            groups[k,d] = v
            gaps = v['gap'][np.isfinite(v['gap'])]
            summary.append(dict(kernel=k,nx=d,p=p,n_seeds=len(common),n_iterations=len(common)*niter,
                iter_mean_s=v['iter_wall_s'].mean(), acq_mean_s=v['acq_wall_s'].mean(),
                gp_mean_s=v['gp'].mean(), batch_select_mean_s=v['batch_select_wall_s'].mean(),
                obj_mean_s=v['obj_wall_s'].mean(), other_mean_s=v['other'].mean(),
                bnb_search_mean_s=v['bnb_time'].mean(), mean_new_boxes=v['bnb_num_branches'].mean(),
                mean_initial_boxes=v['bnb_num_initial_boxes'].mean(), mean_bnb_ntrain=v['bnb_ntrain'].mean(),
                mean_batch=v['n_obj_evals'].mean(), certified_pct=100*v['certified'].mean(),
                budget_pct=100*v['budget'].mean(), time_limit_pct=100*v['time_limit'].mean(),
                median_finite_gap=np.median(gaps) if gaps.size else np.nan,
                nonfinite_gap_count=v['gap'].size-gaps.size))
            for i in range(niter):
                a = v['acq_wall_s'][:,i]
                iteration_rows.append(dict(kernel=k,nx=d,p=p,iteration=i+1,n_seeds=len(common),
                    acq_mean_s=a.mean(),acq_sd_s=a.std(ddof=1) if len(common)>1 else np.nan,
                    iter_mean_s=v['iter_wall_s'][:,i].mean(),mean_bnb_ntrain=v['bnb_ntrain'][:,i].mean()))
    if not groups: ap.error('no kernel has a complete seed across all dimensions')
    write_csv(out/'summary.csv', summary)
    write_csv(out/'by_iteration.csv', iteration_rows)
    write_csv(out/'runs.csv', selected)

    # Each figure has one panel per kernel; use the same axis scales across panels.
    ncols = min(2,len(kernels))
    nrows = (len(kernels)+ncols-1)//ncols
    fig, axes = plt.subplots(nrows,ncols,figsize=(5.1*ncols,3.5*nrows),squeeze=False,sharey=False)
    parts = [('acq_wall_s','Acquisition (BnB)'), ('gp','GP training'),
             ('batch_select_wall_s','Batch selection'), ('obj_wall_s','Objective evaluations'), ('other','Other')]
    for ax,k in zip(axes.flat,kernels):
        ax.set_title(LABELS.get(k,k))
        if (k,dims[0]) not in groups:
            ax.text(.5,.5,'No matched runs',ha='center',transform=ax.transAxes)
            continue
        bottom = np.zeros(len(dims))
        for field,label in parts:
            y = np.array([groups[k,d][field].mean() for d in dims])
            ax.bar(dims,y,bottom=bottom,width=.8,label=label)
            bottom += y
        ax.set_xticks(dims)
        ax.set_xlabel('Dimension')
        ax.set_ylabel('Mean BO iteration time (s)')
        ax.grid(axis='y',alpha=.2)
    for ax in list(axes.flat)[len(kernels):]: ax.set_visible(False)
    handles, labels = next(ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0])
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.10,1,.94))
    fig.suptitle(f'BO iteration cost vs dimension (p={p})')
    for ext in ('png','pdf'): fig.savefig(out/f'bo_iteration_cost_vs_dimension.{ext}',dpi=250)
    plt.close(fig)
    
    fig, axes = plt.subplots(nrows,ncols,figsize=(5.1*ncols,3.5*nrows),squeeze=False,sharex=True,sharey=False)
    for ax,k in zip(axes.flat,kernels):
        ax.set_title(LABELS.get(k,k))
        if (k,dims[0]) not in groups:
            ax.text(.5,.5,'No matched runs',ha='center',transform=ax.transAxes)
            continue
        for d in dims:
            ax.plot(np.arange(1,niter+1),groups[k,d]['acq_wall_s'].mean(axis=0),label=f'nx={d}',lw=1.5)
        ax.set_xlabel('BO iteration')
        ax.set_ylabel('Mean acquisition time (s)')
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,ncol=2)
    for ax in list(axes.flat)[len(kernels):]: ax.set_visible(False)
    fig.suptitle(f'Acquisition optimization time vs BO iteration (p={p})')
    fig.tight_layout(rect=(0,0,1,.94))
    for ext in ('png','pdf'): fig.savefig(out/f'acquisition_time_vs_bo_iteration.{ext}',dpi=250)
    plt.close(fig)
    print(f'Results written to {out}')

if __name__ == '__main__':
    main()
