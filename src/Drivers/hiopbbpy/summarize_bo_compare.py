#!/usr/bin/env python3
"""Paired convergence comparison of independent HiOp BO trajectories."""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

META = ('problem', 'nx', 'nsamples', 'maxboiter', 'kernel', 'seed', 'method')
CONFIG = META[:5]
HISTORY = set(META) | {'iteration', 'n_eval', 'x', 'f', 'feasible', 'f_best', 'elapsed_s'}
BNB = {'iteration', 'lcb_ub', 'lcb_lb', 'bnb_gap', 'certified', 'has_incumbent', 'stop_reason', 'branches', 'bnb_s'}


def read_rows(path, required):
    rows = []
    if not path.exists():
        return rows, 'missing file'
    try:
        with path.open(newline='', encoding='utf-8') as f:
            r = csv.DictReader(f, strict=True)
            if not required.issubset(r.fieldnames or ()):
                return rows, 'invalid header'
            for row in r:
                if None in row or any(v is None for v in row.values()):
                    return rows, 'truncated row'
                rows.append(row)
    except (OSError, UnicodeError, csv.Error) as exc:
        return rows, str(exc)
    return rows, ''


def read_text(p):
    try:
        return p.read_text(encoding='utf-8').strip()
    except OSError:
        return ''


def number(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return math.nan


def finite(v):
    return math.isfinite(v)


def mean(v):
    return st.fmean(v) if v else None


def median(v):
    return st.median(v) if v else None


def quantile(v, q):
    if not v:
        return None
    s = sorted(v); j = q*(len(s)-1); lo = math.floor(j); hi = math.ceil(j)
    return s[lo] + (j-lo)*(s[hi]-s[lo])


def close(a, b, atol=1e-12, rtol=1e-12):
    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)


def write_csv(path, rows, empty_fields):
    keys = list(dict.fromkeys(k for row in rows for k in row)) or list(empty_fields)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def classify(delta, ms, bnb, args):
    tol = args.atol + args.rtol*max(1., abs(ms), abs(bnb))
    return 'bnb' if delta > tol else 'multistart' if delta < -tol else 'tie'


def summarize_run(campaign, entry):
    root = campaign/entry['relative_run_dir']
    meta = {k: entry[k] for k in META}
    n0, budget, nx = map(int, (meta['nsamples'], meta['maxboiter'], meta['nx']))
    rows, read_issue = read_rows(root/'history.csv', HISTORY)
    problems = [read_issue] if read_issue else []
    status = read_text(root/'job_status.txt') or 'unknown'
    try:
        info = json.loads(read_text(root/'run_info.json'))
        if not isinstance(info, dict):
            raise ValueError('not a JSON object')
    except (ValueError, TypeError):
        info = {}
    design, curve, times = [], {}, {}
    best = math.inf; last_elapsed = -math.inf; bad_eval = 0; seen = 0
    for i, row in enumerate(rows, 1):
        try:
            if any(row[k] != meta[k] for k in META):
                raise ValueError('metadata mismatch')
            k = int(row['iteration']); neval = int(row['n_eval'])
            if neval != i or k != max(0, i-n0) or k > budget:
                raise ValueError('unexpected evaluation index/iteration')
            point = [float(z) for z in json.loads(row['x'])]
            if len(point) != nx:
                raise ValueError('wrong point dimension')
            f = float(row['f']); feas = int(row['feasible']); elapsed = float(row['elapsed_s'])
            if feas not in (0, 1) or not finite(elapsed) or elapsed < 0 or elapsed < last_elapsed:
                raise ValueError('invalid feasibility/time field')
            last_elapsed = elapsed
            good = bool(feas and finite(f) and all(map(finite, point)))
            if good:
                best = min(best, f)
            else:
                bad_eval += 1
            saved_best = float(row['f_best'])
            if not ((best == math.inf and saved_best == math.inf) or (finite(best) and close(best, saved_best))):
                raise ValueError('inconsistent best-so-far value')
            if k == 0:
                design.append((point, f, feas))
            if i >= n0:
                curve[k] = best
                times[k] = elapsed
            seen = i
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            problems.append(f'row {i}: {exc}')
            break
    completed = max(0, seen-n0)
    bnb_solves = []; bnb_issue = ''; bad_bnb = 0; uncert = 0; no_inc = 0; worker_fail = 0
    if meta['method'] == 'bnb':
        bnb_solves, bnb_issue = read_rows(root/'bnb_solves.csv', BNB)
        for i, row in enumerate(bnb_solves, 1):
            u, l, g = (number(row[x]) for x in ('lcb_ub', 'lcb_lb', 'bnb_gap'))
            certified, inc = row['certified'], row['has_incumbent']
            uncert += certified != '1'
            no_inc += inc != '1'
            worker_fail += row['stop_reason'] == 'worker_failure'
            tol = 1e-8 + 1e-6*max([1., *[abs(v) for v in (u, l, g) if finite(v)]])
            bad = (row['iteration'] != str(i) or certified not in ('0','1') or inc not in ('0','1')
                   or not all(map(finite, (u,l,g))) or l > u+tol or abs(g-(u-l)) > tol
                   or (certified == '1' and inc != '1'))
            bad_bnb += bool(bad)
        if bnb_issue and seen >= n0:
            problems.append('BnB diagnostics: '+bnb_issue)
    if info and any(str(info.get(k)) != meta[k] for k in META):
        problems.append('run_info metadata mismatch')
    info_status = info.get('status', '')
    normal_exit = status == 'exit:0'
    full = (completed == budget and info_status == 'returned')
    early = (meta['method'] == 'bnb' and 0 <= completed < budget and info_status == 'early_stop'
             and info.get('stop_iteration') == completed+1)
    if not rows and not (root/'history.csv').exists():
        state = 'job_failed' if status.startswith('exit:') and not normal_exit else 'missing'
    elif status.startswith('exit:') and not normal_exit:
        state = 'job_failed'
    elif not normal_exit:
        state = 'unconfirmed'
    elif problems or bad_eval or len(design) != n0 or not finite(curve.get(0, math.nan)):
        state = 'invalid_data'
    elif full or early:
        if meta['method'] == 'bnb' and len(bnb_solves) != completed+int(early):
            state = 'invalid_data'; problems.append('BnB solve count mismatch')
        elif info.get('n_eval') != seen:
            state = 'invalid_data'; problems.append('run_info evaluation count mismatch')
        else:
            state = 'complete' if full else 'early_stop'
    else:
        state = 'incomplete'
    if bad_eval:
        problems.append(f'{bad_eval} infeasible/nonfinite objective evaluations')
    if bad_bnb:
        problems.append(f'{bad_bnb} BnB diagnostic inconsistencies')
    if no_inc:
        problems.append(f'{no_inc} BnB solves without incumbent')
    if worker_fail:
        problems.append(f'{worker_fail} BnB worker failures')
    t = number(info.get('elapsed_s'))
    bnb_times = [number(r['bnb_s']) for r in bnb_solves]
    result = {**meta, 'campaign': str(campaign), 'run_dir': str(root), 'status': state,
              'job_status': status, 'info_status': info_status, 'initial_count': len(design),
              'bo_evals': completed, 'total_evals': seen, 'initial_best': curve.get(0),
              'final_best': best if finite(best) else None,
              'wall_s': t if finite(t) and t >= 0 else None,
              'last_eval_s': times.get(completed), 'stop_iteration': info.get('stop_iteration'),
              'invalid_evals': bad_eval, 'bnb_solves': len(bnb_solves), 'bnb_uncertified': uncert,
              'bnb_no_incumbent': no_inc, 'bnb_bad_diagnostics': bad_bnb, 'bnb_worker_failure': worker_fail,
              'bnb_s': sum(v for v in bnb_times if finite(v) and v >= 0) if bnb_solves else None,
              'issues': '; '.join(problems), 'error': info.get('error', '')}
    return result, design, curve, times


def match_design(a, b, n0):
    if len(a) != n0 or len(b) != n0:
        return 'unavailable'
    for (xa, fa, oka), (xb, fb, okb) in zip(a, b):
        if (len(xa) != len(xb) or oka != okb or not finite(fa) or not finite(fb)
                or not close(fa, fb) or not all(finite(x) and finite(y) and close(x,y) for x,y in zip(xa,xb))):
            return 'mismatch'
    return 'match'


def value_at(run, k, carry):
    r, _, c, _ = run
    if k in c and finite(c[k]):
        return c[k], False
    if carry and r['status'] == 'early_stop' and k > r['bo_evals']:
        return c[r['bo_evals']], True
    return None, False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='campaign directory, manifest.csv, or parent of campaigns')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--atol', type=float, default=1e-8)
    p.add_argument('--rtol', type=float, default=1e-6)
    p.add_argument('--no-carry', action='store_true', help='exclude normal early-stop runs from fixed-budget cohort')
    p.add_argument('--target', type=float, help='optional objective target (minimization)')
    p.add_argument('--plots', action='store_true', help='generate PNG convergence plots (requires matplotlib)')
    args = p.parse_args()
    if not all(map(finite,(args.atol,args.rtol))) or min(args.atol,args.rtol)<0 or (args.target is not None and not finite(args.target)):
        p.error('Invalid tolerance or target')
    root = args.root.resolve()
    manifests = [root] if root.is_file() and root.name == 'manifest.csv' else sorted(root.rglob('manifest.csv'))
    def is_manifest(m):
        header = read_text(m).splitlines()
        return bool(header and 'relative_run_dir' in header[0].split(','))
    manifests = [m for m in manifests if is_manifest(m)]
    if not manifests:
        p.error('No BO trajectory manifest.csv found')
    out = (args.output_dir or ((root if root.is_dir() else root.parent)/'summary')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    runs = []; groups = defaultdict(dict)
    for manifest in manifests:
        campaign = manifest.parent
        entries, issue = read_rows(manifest, set(META)|{'relative_run_dir','task_id'})
        if issue:
            p.error(f'{manifest}: {issue}')
        for e in entries:
            key = (str(campaign), *(e[k] for k in CONFIG), e['seed'])
            if e['method'] not in ('bnb','multistart') or e['method'] in groups[key]:
                p.error(f'{manifest}: invalid or duplicate method for {key}')
            run = summarize_run(campaign, e)
            runs.append(run[0]); groups[key][e['method']] = run
    pair_rows = []; iter_rows = []; configs = defaultdict(list); points = defaultdict(list)
    for key, methods in sorted(groups.items()):
        base = dict(campaign=key[0], **dict(zip(CONFIG,key[1:-1])), seed=key[-1])
        cfg = key[:-1]; n0 = int(base['nsamples']); budget = int(base['maxboiter'])
        if set(methods) != {'bnb','multistart'}:
            pair = dict(base, initial_design='unavailable', eligible=0, issue='missing manifest method')
            pair_rows.append(pair); configs[cfg].append(pair); continue
        ms,bnb = methods['multistart'],methods['bnb']; m,b = ms[0],bnb[0]
        design = match_design(ms[1],bnb[1],n0)
        allowed = {'complete'} if args.no_carry else {'complete','early_stop'}
        eligible = design=='match' and m['status'] in allowed and b['status'] in allowed
        pair = dict(base, initial_design=design, eligible=int(eligible), ms_status=m['status'], bnb_status=b['status'],
                    ms_bo_evals=m['bo_evals'], bnb_bo_evals=b['bo_evals'], ms_wall_s=m['wall_s'], bnb_wall_s=b['wall_s'],
                    bnb_uncertified=b['bnb_uncertified'], bnb_no_incumbent=b['bnb_no_incumbent'], bnb_bad_diagnostics=b['bnb_bad_diagnostics'], bnb_worker_failure=b['bnb_worker_failure'],
                    issue='' if eligible else 'initial mismatch/unavailable or incomplete/failed run')
        if design == 'match':
            common = min(m['bo_evals'],b['bo_evals'])
            u,_ = value_at(ms,common,False); v,_ = value_at(bnb,common,False)
            pair.update(common_bo_evals=common, ms_best_common=u, bnb_best_common=v,
                        delta_common=u-v if u is not None and v is not None else None)
            deltas=[]; mhit=bhit=None
            for k in range(budget+1):
                a,mc = value_at(ms,k,eligible and not args.no_carry)
                z,bc = value_at(bnb,k,eligible and not args.no_carry)
                if a is None or z is None:
                    continue
                delta = a-z
                row=dict(base, iteration=k, n_eval=n0+k, eligible=int(eligible), ms_best=a,bnb_best=z,
                         delta=delta,winner=classify(delta,a,z,args), ms_carried=int(mc),bnb_carried=int(bc))
                iter_rows.append(row)
                if eligible:
                    points[(cfg,k)].append(row)
                    if k>0: deltas.append(delta)
                    if args.target is not None:
                        if mhit is None and a<=args.target: mhit=k
                        if bhit is None and z<=args.target: bhit=k
                    if k==budget:
                        pair.update(ms_final=a,bnb_final=z,final_delta=delta,final_winner=row['winner'])
            if eligible:
                pair['mean_iteration_delta']=mean(deltas)
                if args.target is not None:
                    pair.update(ms_target_hit=int(mhit is not None),bnb_target_hit=int(bhit is not None),
                                ms_target_iteration=mhit,bnb_target_iteration=bhit)
        pair_rows.append(pair); configs[cfg].append(pair)
    config_rows=[]; curve_rows=[]
    for cfg, pairs in sorted(configs.items()):
        base=dict(campaign=cfg[0], **dict(zip(CONFIG,cfg[1:])))
        ok=[r for r in pairs if r['eligible'] and 'final_delta' in r]
        delta=[r['final_delta'] for r in ok]
        wins=sum(r['final_winner']=='bnb' for r in ok); losses=sum(r['final_winner']=='multistart' for r in ok)
        row=dict(base, expected_pairs=len(pairs), eligible_pairs=len(ok), initial_mismatches=sum(r['initial_design']=='mismatch' for r in pairs),
                 bnb_wins=wins, ms_wins=losses, ties=len(ok)-wins-losses,
                 bnb_win_pct=100*wins/len(ok) if ok else None,
                 ms_final_mean=mean([r['ms_final'] for r in ok]), bnb_final_mean=mean([r['bnb_final'] for r in ok]),
                 ms_final_median=median([r['ms_final'] for r in ok]), bnb_final_median=median([r['bnb_final'] for r in ok]),
                 final_delta_mean=mean(delta), final_delta_median=median(delta),
                 mean_iteration_delta=mean([r['mean_iteration_delta'] for r in ok]),
                 ms_mean_wall_s=mean([r['ms_wall_s'] for r in ok if r['ms_wall_s'] is not None]),
                 bnb_mean_wall_s=mean([r['bnb_wall_s'] for r in ok if r['bnb_wall_s'] is not None]),
                 bnb_early_stops=sum(r.get('bnb_status')=='early_stop' for r in pairs),
                 bnb_uncertified=sum(r.get('bnb_uncertified',0) for r in pairs),
                 bnb_no_incumbent=sum(r.get('bnb_no_incumbent',0) for r in pairs),
                 bnb_bad_diagnostics=sum(r.get('bnb_bad_diagnostics',0) for r in pairs),
                 bnb_worker_failure=sum(r.get('bnb_worker_failure',0) for r in pairs))
        if args.target is not None:
            row.update(target=args.target,ms_target_hits=sum(r['ms_target_hit'] for r in ok),bnb_target_hits=sum(r['bnb_target_hit'] for r in ok))
        config_rows.append(row)
        for k in range(int(base['maxboiter'])+1):
            pp=points.get((cfg,k),[])
            if not pp: continue
            a=[r['ms_best'] for r in pp]; z=[r['bnb_best'] for r in pp]; d=[r['delta'] for r in pp]
            curve_rows.append(dict(base,iteration=k,n_eval=int(base['nsamples'])+k,pairs=len(pp),
                 ms_mean=mean(a),ms_median=median(a),ms_q25=quantile(a,.25),ms_q75=quantile(a,.75),
                 bnb_mean=mean(z),bnb_median=median(z),bnb_q25=quantile(z,.25),bnb_q75=quantile(z,.75),
                 delta_mean=mean(d),delta_median=median(d),delta_q25=quantile(d,.25),delta_q75=quantile(d,.75),
                 bnb_wins=sum(r['winner']=='bnb' for r in pp),ms_wins=sum(r['winner']=='multistart' for r in pp),
                 ms_carried=sum(r['ms_carried'] for r in pp),bnb_carried=sum(r['bnb_carried'] for r in pp)))
    config_rows.sort(key=lambda r:(r['final_delta_mean'] is None,-(r['final_delta_mean'] or 0)))
    write_csv(out/'run_summary.csv',runs,META)
    write_csv(out/'pair_summary.csv',pair_rows,(*CONFIG,'seed','eligible'))
    write_csv(out/'configuration_summary.csv',config_rows,CONFIG)
    write_csv(out/'paired_iterations.csv',iter_rows,(*CONFIG,'seed','iteration','delta'))
    write_csv(out/'convergence_summary.csv',curve_rows,(*CONFIG,'iteration','delta_mean'))
    print(f'{len(runs)} planned runs; {len(pair_rows)} seed/kernel pairs; {len(config_rows)} configurations')
    print('Ranked by mean final true-objective gain (MS - BnB); compare within the same problem/scale.')
    def fmt(v): return '-' if v is None else f'{v:.5g}'
    print(f'{"problem/kernel":32s} {"d":>3s} {"n0":>4s} {"BO":>4s} {"pairs":>7s} {"B/T/M":>8s} {"MS mean f":>12s} {"BnB mean f":>12s} {"gain":>12s} {"MS s":>9s} {"BnB s":>9s}')
    for r in config_rows:
        label=r['problem']+'/'+r['kernel']; counts=f"{r['eligible_pairs']}/{r['expected_pairs']}"; w=f"{r['bnb_wins']}/{r['ties']}/{r['ms_wins']}"
        print(f"{label:32s} {r['nx']:>3s} {r['nsamples']:>4s} {r['maxboiter']:>4s} {counts:>7s} {w:>8s} {fmt(r['ms_final_mean']):>12s} {fmt(r['bnb_final_mean']):>12s} {fmt(r['final_delta_mean']):>12s} {fmt(r['ms_mean_wall_s']):>9s} {fmt(r['bnb_mean_wall_s']):>9s}")
    print('B/T/M = BnB wins / ties / multistart wins; positive gain favors BnB.')
    for r in config_rows:
        if r['eligible_pairs'] != r['expected_pairs'] or r['bnb_no_incumbent'] or r['bnb_bad_diagnostics'] or r['bnb_worker_failure']:
            print(f"WARNING {r['problem']}/{r['kernel']}: pairs={r['eligible_pairs']}/{r['expected_pairs']}, no incumbent={r['bnb_no_incumbent']}, bad BnB diagnostics={r['bnb_bad_diagnostics']}, worker failure={r['bnb_worker_failure']}")
    print(f'CSV summaries: {out}')
    if args.plots:
        plot(curve_rows,out)


def plot(rows,out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('WARNING: matplotlib unavailable; CSV summaries were written.'); return
    g=defaultdict(list)
    for r in rows: g[(r['campaign'],*(r[k] for k in CONFIG))].append(r)
    for key, v in g.items():
        v.sort(key=lambda r:r['iteration']); x=[r['iteration'] for r in v]
        campaign,problem,nx,n0,bo,kernel=key
        prefix=f'{Path(campaign).name}_{kernel}'
        fig,ax=plt.subplots()
        for m,label in [('ms','Multistart'),('bnb','BnB')]:
            line,=ax.plot(x,[r[m+'_median'] for r in v],label=label)
            ax.fill_between(x,[r[m+'_q25'] for r in v],[r[m+'_q75'] for r in v],alpha=.18,color=line.get_color())
        ax.set(xlabel='BO iterations (0 = initial design)',ylabel='Best true objective',title=f'{problem}, d={nx}, {kernel}; {v[0]["pairs"]} paired seeds')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/(prefix+'_convergence.png'),dpi=170); plt.close(fig)
        fig,ax=plt.subplots()
        line,=ax.plot(x,[r['delta_median'] for r in v],label='Median paired gain')
        ax.fill_between(x,[r['delta_q25'] for r in v],[r['delta_q75'] for r in v],alpha=.18,color=line.get_color(),label='25–75% quantiles')
        ax.axhline(0,color='gray',linewidth=.8); ax.set(xlabel='BO iterations',ylabel='Best MS objective − best BnB objective',title=f'{problem}, {kernel} (positive favors BnB)')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/(prefix+'_paired_gain.png'),dpi=170); plt.close(fig)


if __name__=='__main__': main()
