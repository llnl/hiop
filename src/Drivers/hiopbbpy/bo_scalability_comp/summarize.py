#!/usr/bin/env python3
"""Summarize one HiOp BO scalability campaign; requires numpy and matplotlib."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LABELS = {'se': 'SE', 'matern12': 'Matern 1/2', 'matern32': 'Matern 3/2', 'matern52': 'Matern 5/2'}
METADATA = ('problem', 'nx', 'nsamples', 'bo_maxiter', 'algorithm', 'batch_type',
            'nretraingp', 'optmode', 'bnbtol', 'relbnbtol', 'bnbmaxiter', 'bnbmaxtime',
            'bnb_batch_max_add', 'bnb_warmstart', 'bnb_compare')
REQUIRED = set(METADATA) | set('kernel seed batch_size n_obj_workers iteration f_best f_initial '
    'cum_wall_s cum_wall_at_eval_s driver_init_wall_s bo_init_wall_s cum_bo_evals n_obj_evals '
    'ntrain acq_wall_s bnb_num_branches bnb_num_initial_boxes bnb_time bnb_gap '
    'bnb_stop_reason bnb_certified bnb_ntrain'.split())


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)


def as_bool(value):
    v = str(value).strip().lower()
    if v in ('true', '1'): return True
    if v in ('false', '0'): return False
    raise ValueError(f'invalid boolean: {value!r}')


def vec(rows, key):
    a = np.array([float(r[key]) for r in rows])
    if not np.all(np.isfinite(a)):
        raise ValueError(f'nonfinite {key}')
    return a


def load_run(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError('empty CSV')
    missing = REQUIRED - set(rows[0])
    if missing:
        raise ValueError('missing columns: ' + ', '.join(sorted(missing)))
    r = rows[0]
    p, seed = int(r['n_obj_workers']), int(r['seed'])
    kernel = r['kernel']
    const_fields = METADATA + ('kernel', 'seed', 'batch_size', 'n_obj_workers',
                               'f_initial', 'driver_init_wall_s', 'bo_init_wall_s')
    for name in const_fields:
        if any(x[name] != r[name] for x in rows):
            raise ValueError(f'inconsistent metadata {name}')
    if r['algorithm'] != 'bnb' or as_bool(r['bnb_compare']) or int(r['batch_size']) != p:
        raise ValueError('expected BnB BO with batch size == workers and no comparison mode')
    if p < 1:
        raise ValueError('worker count must be positive')
    niter = int(r['bo_maxiter'])
    rows.sort(key=lambda x: int(x['iteration']))
    if [int(x['iteration']) for x in rows] != list(range(1, niter + 1)):
        raise ValueError(f'incomplete run: {len(rows)}/{niter} BO iterations (or invalid iteration numbering)')
    if any(x['bnb_stop_reason'] in ('worker_failure', 'exception', 'None', '') for x in rows):
        raise ValueError('failed or missing BnB status')
    branches = vec(rows, 'bnb_num_branches')
    initial = vec(rows, 'bnb_num_initial_boxes')
    acq = vec(rows, 'acq_wall_s')
    search = vec(rows, 'bnb_time')
    cum = vec(rows, 'cum_wall_s')
    eval_time = vec(rows, 'cum_wall_at_eval_s')
    n_eval = vec(rows, 'n_obj_evals')
    cum_evals = vec(rows, 'cum_bo_evals')
    ntrain = vec(rows, 'ntrain')
    bnb_ntrain = vec(rows, 'bnb_ntrain')
    best = vec(rows, 'f_best')
    if (np.any(branches < 0) or np.any(initial < 1) or np.any(acq <= 0)
            or np.any(search < 0) or np.any(search > acq + 1e-3)
            or np.any(np.diff(cum) < 0) or np.any(eval_time > cum + 1e-6)
            or np.any(n_eval < 1) or np.any(n_eval > p)
            or not np.allclose(cum_evals, np.cumsum(n_eval))):
        raise ValueError('invalid counts or timing values')
    if np.any(np.diff(best) > 1e-9 * np.maximum(1, np.abs(best[:-1]))):
        raise ValueError('f_best is not a nonincreasing incumbent')
    init_time = float(r['driver_init_wall_s']) + float(r['bo_init_wall_s'])
    if not math.isfinite(init_time) or init_time < 0:
        raise ValueError('invalid initialization time')
    f_initial = float(r['f_initial'])
    if not math.isfinite(f_initial):
        raise ValueError('nonfinite initial objective')
    if best[-1] > f_initial + 1e-9 * max(1, abs(f_initial)):
        raise ValueError('final incumbent worse than initial objective')
    gaps = np.array([float(x['bnb_gap']) for x in rows])
    finite_gaps = gaps[np.isfinite(gaps)]
    certified = [as_bool(x['bnb_certified']) for x in rows]
    key = (kernel, p, seed)
    rec = dict(kernel=kernel, p=p, seed=seed, iterations=niter,
               f_best=float(best[-1]), total_s=init_time + float(cum[-1]),
               loop_s=float(cum[-1]), acq_s=float(acq.sum()), search_s=float(search.sum()),
               boxes=int(branches.sum()), initial_boxes=int(initial.sum()),
               bo_evals=int(cum_evals[-1]), mean_batch=float(n_eval.mean()),
               mean_bnb_ntrain=float(bnb_ntrain.mean()), final_ntrain=int(ntrain[-1]),
               certified_count=sum(certified), budget_count=sum(x['bnb_stop_reason'] == 'max_iter' for x in rows),
               time_limit_count=sum(x['bnb_stop_reason'] == 'max_time' for x in rows),
               overshoot_count=int(np.count_nonzero(branches > int(r['bnbmaxiter']))),
               median_finite_gap=float(np.median(finite_gaps)) if finite_gaps.size else math.nan,
               nonfinite_gap_count=len(gaps)-len(finite_gaps), f_initial=f_initial, file=str(path))
    return key, rec, tuple(r[k] for k in METADATA)


def ratio(x, y):
    return x / y if y > 0 else math.nan


def aggregate(runs):
    n = sum(r['iterations'] for r in runs)
    b = sum(r['boxes'] for r in runs)
    b0 = sum(r['initial_boxes'] for r in runs)
    ta = sum(r['acq_s'] for r in runs)
    ts = sum(r['search_s'] for r in runs)
    return dict(n_runs=len(runs), n_iterations=n,
                f_mean=float(np.mean([r['f_best'] for r in runs])),
                f_sd=float(np.std([r['f_best'] for r in runs], ddof=1)) if len(runs)>1 else math.nan,
                total_mean_s=float(np.mean([r['total_s'] for r in runs])),
                total_sd_s=float(np.std([r['total_s'] for r in runs], ddof=1)) if len(runs)>1 else math.nan,
                acq_mean_s=ta/n, search_mean_s=ts/n,
                new_boxes_per_iteration=b/n, initial_boxes_per_iteration=b0/n,
                boxes_per_acq_s=ratio(b, ta), boxes_per_search_s=ratio(b, ts),
                all_boxes_per_acq_s=ratio(b+b0, ta),
                mean_batch=float(np.mean([r['mean_batch'] for r in runs])),
                mean_bo_evals=float(np.mean([r['bo_evals'] for r in runs])),
                mean_bnb_ntrain=float(np.mean([r['mean_bnb_ntrain'] for r in runs])),
                certified_pct=100*sum(r['certified_count'] for r in runs)/n,
                budget_pct=100*sum(r['budget_count'] for r in runs)/n,
                time_limit_pct=100*sum(r['time_limit_count'] for r in runs)/n,
                overshoot_pct=100*sum(r['overshoot_count'] for r in runs)/n)


def fmt(value, digits=3):
    if not math.isfinite(value): return '--'
    return f'{value:.{digits}f}'


def table_outputs(out, groups, kernels, workers, number):
    # Two columns per p; table 2 uses acquisition-inclusive new-box throughput efficiency.
    if number == 1:
        fields = ('f_mean', 'total_mean_s')
        names = ('f_best', 'T_s')
        headers = (r'$f_{\mathrm{best}}$', r'$T$ (s)')
        caption = 'Mean final incumbent and total measured BO time (including initialization).'
    else:
        fields = ('acq_mean_s', 'efficiency_pct')
        names = ('T_acq_s', 'efficiency_pct')
        headers = (r'$T_{\mathrm{acq}}$ (s)', r'$E_p$ (\%)')
        caption = 'Mean acquisition time per BO iteration and new-box-throughput efficiency (initialization included in time).'
    wide = []
    lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{l' + 'rr'*len(workers) + '}', r'\toprule',
             ' & ' + ' & '.join(r'\multicolumn{2}{c}{$p=' + str(p) + '$}' for p in workers) + r' \\',
             ' '.join(r'\cmidrule(lr){' + str(2*i+2) + '-' + str(2*i+3) + '}' for i in range(len(workers))),
             'Kernel & ' + ' & '.join(headers*len(workers)) + r' \\', r'\midrule']
    for k in kernels:
        rec = {'kernel': k}
        cells = [LABELS.get(k, k)]
        for p in workers:
            g = groups.get((k,p), {})
            for j, field in enumerate(fields):
                val = g.get(field, math.nan)
                rec[f'p{p}_{names[j]}'] = val if math.isfinite(val) else ''
                cells.append(fmt(val, 2 if (number == 2 and j == 1) or (number == 1 and j == 1) else 3))
        wide.append(rec)
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\end{table}']
    write_csv(out/f'table{number}.csv', wide)
    (out/f'table{number}.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n' + caption)
    cols = ['kernel'] + [f'p{p}_{n}' for p in workers for n in names]
    print(' '.join(f'{c:>15}' for c in cols))
    for r in wide:
        print(' '.join(f'{(r[c] if isinstance(r[c], str) else fmt(r[c])):>15}' for c in cols))


def make_plots(out, groups, kernels, workers):
    for metric, name, ylabel, ideal in [
        ('speedup', 'speedup', 'New-box throughput speedup', workers),
        ('efficiency_pct', 'efficiency', 'New-box throughput efficiency (%)', [100]*len(workers))]:
        fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
        ax.plot(workers, ideal, '--', color='0.45', linewidth=1, label='Ideal')
        for k, marker in zip(kernels, ['o', 's', '^', 'D'] * ((len(kernels)+3)//4)):
            y = [groups.get((k,p), {}).get(metric, math.nan) for p in workers]
            if np.isfinite(y).any():
                ax.plot(workers, y, marker=marker, linewidth=1.6, label=LABELS.get(k,k))
        ax.set_xscale('log', base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(p) for p in workers])
        ax.set_xlabel('Number of workers')
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False)
        for ext in ('pdf','png'):
            fig.savefig(out/f'{name}.{ext}', dpi=250)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign', type=Path, help='campaign root, or directory containing timing CSVs')
    ap.add_argument('--out', type=Path, help='output directory; default CAMPAIGN/summary')
    ap.add_argument('--allow-partial', action='store_true', help='use only seeds complete at every p for a given kernel')
    ap.add_argument('--allow-unmarked', action='store_true', help='accept CSVs without successful-exit .done marker (campaign mode)')
    args = ap.parse_args()
    root = args.campaign.resolve()
    if not root.is_dir(): ap.error(f'not a directory: {root}')
    data = root/'scaling' if (root/'scaling').is_dir() else root
    manifest = root/'expected_runs.csv'
    if not manifest.exists() and data.name == 'scaling':
        manifest = data.parent/'expected_runs.csv'
    expected = {}
    if manifest.exists():
        for r in read_csv(manifest):
            key = (r['kernel'], int(r['p']), int(r['seed']))
            if key in expected: ap.error(f'duplicate manifest key: {key}')
            expected[key] = int(r['bo_maxiter'])
    out = args.out or (root/'summary')
    out.mkdir(parents=True, exist_ok=True)
    runs, sigs, rejected = {}, {}, []
    for path in sorted(data.glob('*.csv')):
        if path.name == 'expected_runs.csv': continue
        try:
            if expected and not args.allow_unmarked and not Path(str(path)+'.done').is_file():
                raise ValueError('missing successful-exit .done marker')
            key, rec, sig = load_run(path)
            if expected and (key not in expected or rec['iterations'] != expected[key]):
                raise ValueError('run not in expected manifest or BO iteration count differs')
        except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
            rejected.append(dict(file=str(path), reason=str(exc)))
            continue
        if key in runs:
            ap.error(f'duplicate completed run for {key}: {runs[key]["file"]} and {path}; remove one explicitly')
        runs[key], sigs[key] = rec, sig
    write_csv(out/'rejected.csv', rejected, ['file','reason'])
    if not runs:
        ap.error(f'no valid runs; inspect {out}/rejected.csv')
    if len(set(sigs.values())) != 1:
        ap.error('mixed fixed experiment metadata; analyze separate campaigns')
    if not expected:
        # Standalone CSV mode: use the full observed grid. Prefer a campaign manifest.
        ks = sorted({k for k,_,_ in runs})
        ps = sorted({p for _,p,_ in runs})
        ss = sorted({s for _,_,s in runs})
        expected = {(k,p,s): next(iter(runs.values()))['iterations'] for k in ks for p in ps for s in ss}
        print('No manifest: expected grid inferred from observed CSVs; completely absent configurations cannot be detected.')
    kernels = sorted({k for k,_,_ in expected}, key=lambda k: (list(LABELS).index(k) if k in LABELS else len(LABELS), k))
    workers = sorted({p for _,p,_ in expected})
    if 1 not in workers: ap.error('p=1 baseline required')
    coverage = [dict(kernel=k,p=p,seed=s,status='complete' if (k,p,s) in runs else 'missing_or_invalid')
                for k,p,s in sorted(expected)]
    write_csv(out/'coverage.csv', coverage)
    missing = set(expected)-set(runs)
    print(f'Valid runs: {len(runs)}/{len(expected)}; rejected files: {len(rejected)}')
    if missing and not args.allow_partial:
        ap.error(f'{len(missing)} expected runs missing or invalid; see coverage.csv and rejected.csv; use --allow-partial if desired')
    groups, selected = {}, []
    for k in kernels:
        seeds = sorted({s for kk,_,s in expected if kk == k})
        common = [s for s in seeds if all((k,p,s) in runs for p in workers)]
        print(f'{k}: matched seeds {common} ({len(common)}/{len(seeds)})')
        if not common: continue
        # Same seed should yield the same initial incumbent across worker counts.
        for s in common:
            initial = [runs[k,p,s]['f_initial'] for p in workers]
            if not np.allclose(initial, initial[0], rtol=1e-9, atol=1e-10):
                ap.error(f'initial objective mismatch for {k}, seed {s}: {initial}')
        for p in workers:
            rr = [runs[k,p,s] for s in common]
            selected.extend(rr)
            groups[k,p] = dict(kernel=k,p=p,seeds=' '.join(map(str, common)), **aggregate(rr))
        base = groups[k,1]
        if base['boxes_per_acq_s'] <= 0:
            print(f'WARNING: {k} baseline generated no new boxes; speedup/efficiency undefined.', file=sys.stderr)
        for p in workers:
            g = groups[k,p]
            g['speedup'] = ratio(g['boxes_per_acq_s'], base['boxes_per_acq_s'])
            g['efficiency_pct'] = 100*g['speedup']/p
            g['search_speedup'] = ratio(g['boxes_per_search_s'], base['boxes_per_search_s'])
            g['search_efficiency_pct'] = 100*g['search_speedup']/p
            g['all_box_speedup'] = ratio(g['all_boxes_per_acq_s'], base['all_boxes_per_acq_s'])
            g['all_box_efficiency_pct'] = 100*g['all_box_speedup']/p
            g['acq_time_speedup'] = ratio(base['acq_mean_s'], g['acq_mean_s'])
            g['bo_time_speedup'] = ratio(base['total_mean_s'], g['total_mean_s'])
    if not groups: ap.error('no kernel has a common completed seed at all worker counts')
    write_csv(out/'runs.csv', selected)
    write_csv(out/'summary.csv', list(groups.values()))
    for number in (1,2): table_outputs(out, groups, kernels, workers, number)
    make_plots(out, groups, kernels, workers)
    print(f'\nResults written to {out}')


if __name__ == '__main__':
    main()
