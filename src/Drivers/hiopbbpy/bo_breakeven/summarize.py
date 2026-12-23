#!/usr/bin/env python3
"""Summarize paired HiOp BO timing runs, using MS incumbents as targets.

Python standard library only. See README.md for metric definitions.
"""
import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

INF = math.inf


@dataclass(frozen=True)
class Hit:
    iteration: int
    f_best: float
    evals: int
    waves: int
    time: float


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def finite_average(values):
    return average(v for v in values if v is not None and math.isfinite(v))


def tolerance(target, args):
    return args.atol + args.rtol * abs(target)


def read_run(path, expected, args):
    rows = read_csv(path)
    if not rows:
        raise ValueError('no timing rows')
    p = int(expected['p'])
    budget = int(expected['bo_maxiter'])
    metadata = {k: expected[k] for k in
                ('kernel', 'seed', 'algorithm', 'bo_maxiter', 'problem', 'nx', 'nsamples')}
    metadata['n_obj_workers'] = str(p)
    for k, v in metadata.items():
        if any(r[k] != v for r in rows):
            raise ValueError(f'metadata mismatch: {k} (expected {v})')
    if any(r.get('bnb_compare', '').lower() in ('true', '1') for r in rows):
        raise ValueError('bnb_compare enabled')
    rows.sort(key=lambda r: int(r['iteration']))
    if len(rows) > budget or (len(rows) < budget and not args.allow_short):
        raise ValueError(f'{len(rows)}/{budget} iterations; use --allow-short for successful early stops')
    initial = float(rows[0]['f_initial'])
    if not math.isfinite(initial):
        raise ValueError('nonfinite initial incumbent')
    hits = [Hit(0, initial, 0, 0, 0.0)]
    baseline = 'cum_wall_at_eval_s' if args.mode == 'additive' else 'cum_overhead_at_eval_s'
    evals = waves = 0
    for k, r in enumerate(rows, 1):
        q = int(r['n_obj_evals'])
        if q < 1 or int(r['iteration']) != k:
            raise ValueError('invalid batch size or nonconsecutive iterations')
        evals += q
        waves += (q + p - 1) // p
        f, t = float(r['f_best']), float(r[baseline])
        if int(r['cum_bo_evals']) != evals:
            raise ValueError('inconsistent cumulative evaluation count')
        if not math.isfinite(f) or not math.isfinite(t) or t < hits[-1].time or f > hits[-1].f_best:
            raise ValueError('nonfinite/nonmonotone incumbent or cumulative time')
        hits.append(Hit(k, f, evals, waves, t))
    total = float(rows[-1]['cum_wall_s'])
    acq = sum(float(r['acq_wall_s']) for r in rows)
    if not all(math.isfinite(x) and x >= 0 for x in (total, acq)) or total < hits[-1].time:
        raise ValueError('invalid full-iteration timing')
    return dict(path=path, hits=hits, total=total, acq=acq, rows=len(rows))


def first_hit(hits, target, args):
    return next((h for h in hits if h.f_best <= target + tolerance(target, args)), None)


def compare(b, m):
    """Return status, minimum and maximum cost satisfying T_B <= T_MS."""
    if b is None:
        return 'not_reached', INF, None
    dc, dw = b.time - m.time, m.waves - b.waves
    if dw > 0:
        return ('above_threshold' if dc > 0 else 'always'), max(0., dc / dw), INF
    if dw == 0:
        return ('always', 0., INF) if dc <= 0 else ('never', INF, None)
    if dc <= 0:
        return 'below_threshold', 0., dc / dw
    return 'never', INF, None


def pair_scores(bnb, ms, key, args):
    bh, mh = bnb['hits'], ms['hits']
    if not math.isclose(bh[0].f_best, mh[0].f_best, rel_tol=args.rtol, abs_tol=args.atol):
        raise ValueError('initial incumbents differ; verify paired initial designs')
    target_rows = []
    for h in mh[1:]:
        target = h.f_best
        b, m = first_hit(bh, target, args), first_hit(mh, target, args)
        status, lo, hi = compare(b, m)
        trivial = b is not None and b.iteration == m.iteration == 0
        # MS iteration k indexes the target; hit iteration may be earlier (plateau).
        row = dict(**key, ms_target_iteration=h.iteration, target=target,
                   initial_only=trivial, status=status, min_tau_s=lo, max_tau_s=hi)
        for prefix, hit in (('bnb', b), ('ms', m)):
            for name in ('iteration', 'f_best', 'evals', 'waves', 'time'):
                row[f'{prefix}_{name}'] = getattr(hit, name) if hit is not None else None
        row['saved_waves'] = m.waves - b.waves if b is not None else None
        target_rows.append(row)
    all_scores = [r['min_tau_s'] for r in target_rows]
    useful = [r for r in target_rows if not r['initial_only']]
    scores = [r['min_tau_s'] for r in useful]
    last = target_rows[-1]
    summary = dict(**key, model=args.mode, bnb_iterations=bnb['rows'], ms_iterations=ms['rows'],
                   bnb_total_s=bnb['total'], ms_total_s=ms['total'],
                   bnb_iteration_s=bnb['total']/bnb['rows'], ms_iteration_s=ms['total']/ms['rows'],
                   bnb_acq_s=bnb['acq']/bnb['rows'], ms_acq_s=ms['acq']/ms['rows'],
                   bnb_final_f=bh[-1].f_best, ms_final_f=mh[-1].f_best,
                   bnb_total_evals=bh[-1].evals, ms_total_evals=mh[-1].evals,
                   min_tau_s=min(all_scores), avg_tau_s=average(all_scores), last_tau_s=last['min_tau_s'],
                   min_nontrivial_tau_s=min(scores) if scores else None,
                   avg_finite_tau_s=finite_average(scores),
                   informative_targets=len(useful), initial_only_targets=len(target_rows)-len(useful),
                   finite_targets=sum(math.isfinite(x) for x in scores),
                   finite_fraction=(sum(math.isfinite(x) for x in scores)/len(scores) if scores else None),
                   unreached_targets=sum(r['status']=='not_reached' for r in useful),
                   never_targets=sum(r['status']=='never' for r in useful),
                   upper_only_targets=sum(r['status']=='below_threshold' for r in useful),
                   last_status=last['status'], last_initial_only=last['initial_only'],
                   last_bnb_hit=last['bnb_iteration'], last_ms_hit=last['ms_iteration'],
                   last_bnb_time_s=last['bnb_time'], last_ms_time_s=last['ms_time'],
                   last_bnb_waves=last['bnb_waves'], last_ms_waves=last['ms_waves'])
    return summary, target_rows


def load_campaign(root, args):
    expected = read_csv(root/'expected_runs.csv')
    runs, diagnostics = {}, []
    groups = defaultdict(set)
    for e in expected:
        kernel, p, seed, algo = e['kernel'], int(e['p']), int(e['seed']), e['algorithm']
        key = kernel, p, seed, algo
        groups[(kernel, p)].add(seed)
        if key in runs:
            raise ValueError(f'duplicate expected run: {key}')
        candidates = sorted((root/'timings').glob(f'{kernel}_p{p}_s{seed}_{algo}_*.csv'),
                            key=lambda x: (x.stat().st_mtime, x.name))
        accepted = []
        for path in candidates:
            try:
                if not Path(str(path)+'.done').is_file():
                    raise ValueError('missing successful exit marker')
                accepted.append(read_run(path, e, args))
            except (ValueError, KeyError, OSError) as exc:
                diagnostics.append(dict(kernel=kernel,p=p,seed=seed,algorithm=algo,
                                        file=str(path),status='rejected',detail=str(exc)))
        runs[key] = accepted[0] if accepted else None
        if accepted:
            # Prefer a full-budget result, then the earliest completed valid run;
            # never select based on the resulting objective or timing score.
            accepted.sort(key=lambda r: (-r['rows'], r['path'].stat().st_mtime, r['path'].name))
            runs[key] = accepted[0]
            for r in accepted:
                selected = r is accepted[0]
                diagnostics.append(dict(kernel=kernel,p=p,seed=seed,algorithm=algo,
                    file=str(r['path']),status=('selected' if selected else 'duplicate'),
                    detail=f"{r['rows']}/{e['bo_maxiter']} iterations"))
        else:
            diagnostics.append(dict(kernel=kernel,p=p,seed=seed,algorithm=algo,
                                    file='',status='missing',detail='no eligible run'))
    seed_rows, targets = [], []
    for (kernel,p), seeds in sorted(groups.items()):
        for seed in sorted(seeds):
            b = runs.get((kernel,p,seed,'bnb'))
            m = runs.get((kernel,p,seed,'multistart'))
            if b is None or m is None:
                continue
            key = dict(kernel=kernel,p=p,seed=seed)
            try:
                s, t = pair_scores(b, m, key, args)
                seed_rows.append(s)
                targets.extend(t)
            except ValueError as exc:
                diagnostics.append(dict(**key,algorithm='pair',file='',status='rejected',detail=str(exc)))
    return groups, runs, seed_rows, targets, diagnostics


def aggregate(groups, runs, seeds, args):
    output = []
    for (kernel,p), expected in sorted(groups.items()):
        rows = [r for r in seeds if r['kernel']==kernel and r['p']==p]
        row = dict(kernel=kernel,p=p,model=args.mode,expected_seeds=len(expected),paired_seeds=len(rows),
                   bnb_runs=sum(runs.get((kernel,p,s,'bnb')) is not None for s in expected),
                   ms_runs=sum(runs.get((kernel,p,s,'multistart')) is not None for s in expected))
        for name in ('bnb_total_s','ms_total_s','bnb_iteration_s','ms_iteration_s','bnb_acq_s','ms_acq_s',
                     'bnb_final_f','ms_final_f','bnb_total_evals','ms_total_evals',
                     'min_tau_s','avg_tau_s','last_tau_s','min_nontrivial_tau_s','avg_finite_tau_s',
                     'finite_fraction','last_bnb_hit','last_ms_hit','last_bnb_time_s','last_ms_time_s'):
            row['mean_'+name] = average(r[name] for r in rows)
        for name in ('min_tau_s','avg_tau_s','last_tau_s','min_nontrivial_tau_s'):
            vals = [r[name] for r in rows]
            row['finite_seed_mean_'+name] = finite_average(vals)
            row['finite_seeds_'+name] = sum(x is not None and math.isfinite(x) for x in vals)
        row['last_reached_seeds'] = sum(r['last_status']!='not_reached' for r in rows)
        row['last_nontrivial_seeds'] = sum(not r['last_initial_only'] for r in rows)
        row['upper_only_targets'] = sum(r['upper_only_targets'] for r in rows)
        output.append(row)
    return output


def fmt(x):
    return '-' if x is None else f'{x:.5g}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--mode','--model', choices=('additive','replacement'), default='additive')
    parser.add_argument('--atol',type=float,default=1e-8)
    parser.add_argument('--rtol',type=float,default=1e-8)
    parser.add_argument('--allow-short',action='store_true',help='include successful runs with fewer than requested BO iterations')
    args = parser.parse_args()
    if not all(math.isfinite(x) and x>=0 for x in (args.atol,args.rtol)):
        parser.error('tolerances must be finite and nonnegative')
    groups,runs,seeds,targets,diag = load_campaign(args.campaign,args)
    summary = aggregate(groups,runs,seeds,args)
    dest = args.campaign/f'summary_{args.mode}'
    dest.mkdir(exist_ok=True)
    write_csv(dest/'run_status.csv',diag, ['kernel','p','seed','algorithm','file','status','detail'])
    for name, rows in [('worker_summary.csv',summary),('seed_summary.csv',seeds),('iteration_scores.csv',targets)]:
        path = dest/name
        if rows:
            write_csv(path,rows)
        elif path.exists():
            path.unlink()  # avoid retaining stale summaries after a rerun
    print(f'Model: {args.mode}; seconds; paired seeds only; inf = no finite break-even.')
    print('Times exclude initialization; total = through end of last recorded iteration.')
    print(f"{'kernel':10} {'p':>3} {'pairs':>7} {'B total':>10} {'MS total':>10} {'B acq/it':>10} {'MS acq/it':>10}")
    for r in summary:
        pair = f"{r['paired_seeds']}/{r['expected_seeds']}"
        print(f"{r['kernel']:10} {r['p']:3} {pair:>7} " + ' '.join(f'{fmt(r[k]):>10}' for k in
              ('mean_bnb_total_s','mean_ms_total_s','mean_bnb_acq_s','mean_ms_acq_s')))
    print('\nBreak-even: mean across seeds of per-seed statistics (seconds per evaluation)')
    print(f"{'kernel':10} {'p':>3} {'min':>10} {'mean':>10} {'last':>10} {'min*':>10} {'mean finite*':>13} {'finite* %':>10} {'last finite mean':>16} {'last n':>8}")
    for r in summary:
        values = [r['mean_'+k] for k in ('min_tau_s','avg_tau_s','last_tau_s','min_nontrivial_tau_s','avg_finite_tau_s')]
        fraction = r['mean_finite_fraction']
        count = f"{r['finite_seeds_last_tau_s']}/{r['paired_seeds']}"
        print(f"{r['kernel']:10} {r['p']:3} " + ' '.join(f'{fmt(v):>10}' for v in values[:4]) +
              f" {fmt(values[4]):>13} {fmt(100*fraction if fraction is not None else None):>10}"
              f" {fmt(r['finite_seed_mean_last_tau_s']):>16} {count:>8}")
    print('* excludes targets already reached by both initial designs; finite mean omits inf.')
    print('Strict min/mean/last include initial-only zeros and inf; see CSV for finite seed means and statuses.')
    print(f'Output: {dest}')
    if any(r['paired_seeds']<r['expected_seeds'] for r in summary):
        print('WARNING: missing/rejected pairs; inspect run_status.csv before interpreting averages.')


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'manuscript':
        from summarize_manuscript import main as manuscript_main
        manuscript_main(sys.argv[2:])
    else:
        main()

