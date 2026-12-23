#!/usr/bin/env python3
"""Manuscript tables and robust break-even profiles from HiOp BO campaigns.

Place beside summarize.py. Paths in the campaign-list file are relative to
that file's directory. No new BO runs are required.
"""
import argparse
import csv
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from summarize import load_campaign, read_csv, first_hit, compare

KERNELS = ('se', 'matern12', 'matern32', 'matern52')
LABELS = ('SE', 'Matern 1/2', 'Matern 3/2', 'Matern 5/2')
TEX_LABELS = ('SE', r"Mat\'ern $1/2$", r"Mat\'ern $3/2$", r"Mat\'ern $5/2$")
DEFAULT_ALPHAS = (0.2, 0.4, 0.6, 0.8, 1.0)
INF = math.inf


def save_csv(path, rows, fields):
    # Write headers even if no records; do not leave stale data.
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_list(path):
    paths = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        root = Path(line).expanduser()
        if not root.is_absolute():
            root = path.parent / root
        root = root.resolve()
        if root in paths:
            raise ValueError(f'duplicate campaign: {root}')
        if not (root / 'expected_runs.csv').is_file():
            raise ValueError(f'expected_runs.csv not found: {root}')
        paths.append(root)
    if not paths:
        raise ValueError('empty campaign list')
    return paths


def relative_targets_previous(bnb, ms, alphas, args):
    """One robust break-even score for each prescribed improvement level."""
    bh, mh = bnb['hits'], ms['hits']
    f0, fend = mh[0].f_best, mh[-1].f_best
    if not math.isclose(bh[0].f_best, f0, rel_tol=args.rtol, abs_tol=args.atol):
        raise ValueError('initial incumbents differ')
    for alpha in alphas:
        z = fend if alpha == 1 else (1-alpha)*f0 + alpha*fend
        b, m = first_hit(bh, z, args), first_hit(mh, z, args)
        if m is None:
            raise ValueError('MS reference target unexpectedly unattained')
        # Exclude levels indistinguishable from either initial incumbent.
        trivial = m.iteration == 0 or (b is not None and b.iteration == 0)
        if trivial:
            status, tau = 'initial_only', None
        else:
            status, lo, hi = compare(b, m)
            # Require BnB <= MS for EVERY evaluation cost >= tau.
            # A bounded interval (below_threshold) is therefore insufficient.
            tau = lo if hi == INF else INF
        yield dict(alpha=alpha, target=z, f_initial=f0, f_ms_final=fend,
                   status=status, tau_s=tau,
                   bnb_iteration=b.iteration if b else None,
                   ms_iteration=m.iteration,
                   bnb_time_s=b.time if b else None, ms_time_s=m.time,
                   bnb_waves=b.waves if b else None, ms_waves=m.waves,
                   bnb_evals=b.evals if b else None, ms_evals=m.evals)

def relative_targets(bnb, ms, alphas, args):
    """Robust break-even scores for relative improvement targets."""

    bh, mh = bnb['hits'], ms['hits']

    f0 = mh[0].f_best
    fb = bh[-1].f_best
    fm = mh[-1].f_best

    if not math.isclose(bh[0].f_best, f0, rel_tol=args.rtol, abs_tol=args.atol):
        raise ValueError('initial incumbents differ')

    # Symmetric or original MS-based reference
    fref = min(fb, fm) if args.target_reference == 'best' else fm

    for alpha in alphas:

        z = fref if alpha == 1 else (1-alpha)*f0 + alpha*fref

        b = first_hit(bh, z, args)
        m = first_hit(mh, z, args)

        if ((b is not None and b.iteration == 0) or (m is not None and m.iteration == 0)):
            # Trivial target within initialization tolerance
            attainment = 'initial_only'
            status = 'initial_only'
            tau = None

        elif b is None and m is None:
            raise ValueError('reference target unexpectedly unattained by both')

        elif m is None:
            # BnB reaches an objective quality not attained by MS
            attainment = 'bnb_only'
            status = 'bnb_only'
            tau = 0.0

        elif b is None:
            # MS reaches an objective quality not attained by BnB
            attainment = 'ms_only'
            status = 'not_reached'
            tau = INF

        else:
            # Both algorithms reach the target
            attainment = 'both'
            status, lo, hi = compare(b, m)

            # Robust threshold: BnB remains competitive
            # for all evaluation costs above tau.
            tau = lo if hi == INF else INF

        yield dict(alpha=alpha, target=z, f_initial=f0, f_ms_final=fm, f_bnb_final=fb, f_reference=fref,
            target_reference=args.target_reference, attainment=attainment, status=status, tau_s=tau,
            bnb_iteration=b.iteration if b is not None else None,
            ms_iteration=m.iteration if m is not None else None,
            bnb_time_s=b.time if b is not None else None,
            ms_time_s=m.time if m is not None else None,
            bnb_waves=b.waves if b is not None else None,
            ms_waves=m.waves if m is not None else None,
            bnb_evals=b.evals if b is not None else None,
            ms_evals=m.evals if m is not None else None)

def weighted_records(rows):
    by_seed = defaultdict(list)

    for r in rows:
        if r['tau_s'] is not None:
            by_seed[r['seed']].append(r)
    return [(r, Fraction(1, len(by_seed)*len(records))) for records in by_seed.values() for r in records]

def weighted_scores(rows):
    return [(r['tau_s'], w) for r, w in weighted_records(rows)]

def attainment_fraction(weighted, kind):
    if not weighted:
        return None
    return float(sum(w for r, w in weighted if r['attainment'] == kind))

def quantile(scores, q):
    """Inverse empirical CDF, including +inf, without interpolation."""
    if not scores:
        return None
    cumulative = Fraction(0)
    for tau, weight in sorted(scores):
        cumulative += weight
        if cumulative >= q:
            return tau
    raise ValueError('weights do not sum to one')


def coverage(scores, tau=None):
    if not scores:
        return None
    return float(sum(w for x, w in scores
                     if math.isfinite(x) and (tau is None or x <= tau)))


def collect(args, dest):
    configs = [(k, p) for k in KERNELS for p in args.p]
    cases, all_rows, summaries, diagnostics, settings = [], [], [], [], []
    scores = {}
    errors = []
    for root in read_list(args.campaign_list.resolve()):
        manifest = read_csv(root/'expected_runs.csv')
        meta = {(r['problem'], int(r['nx']), int(r['nsamples']),
                 int(r['bo_maxiter'])) for r in manifest}
        if len(meta) != 1:
            raise ValueError(f'expected one problem/dimension/design/budget: {root}')
        problem, nx, nsamples, budget = meta.pop()
        case = (problem, nx)
        if case in cases:
            raise ValueError(f'duplicate problem/dimension {case}; list one campaign per case')
        cases.append(case)
        groups, runs, seeds, _, diag = load_campaign(root, args)
        base = dict(problem=problem, nx=nx, campaign=str(root))
        diagnostics.extend(dict(**base, **d) for d in diag)
        # load_campaign has already checked successful .done files, timing
        # consistency, metadata, duplicate policy and matched incumbents.
        valid = defaultdict(set)
        for s in seeds:
            valid[(s['kernel'], s['p'])].add(s['seed'])
        expected_sets = [set(groups.get(c, set())) for c in configs]
        common = set.intersection(*(valid[c] for c in configs))
        complete = bool(expected_sets[0]) and all(
            ex == expected_sets[0] and valid[c] == ex
            for c, ex in zip(configs, expected_sets))
        if not complete:
            msg = f'{problem}-d{nx}: incomplete or unequal seed sets; common seeds={sorted(common)}'
            print('WARNING:', msg)
            if not args.allow_incomplete:
                errors.append(msg)
        if not common:
            print(f'WARNING: {problem}-d{nx} has no common completed seed across requested configurations.')
        for kernel, p in configs:
            c = (kernel, p)
            rows = []
            for seed in sorted(common):
                b = runs[kernel, p, seed, 'bnb']
                m = runs[kernel, p, seed, 'multistart']
                for algo, run in [('bnb', b), ('multistart', m)]:
                    with run['path'].open(newline='', encoding='utf-8-sig') as f:
                        raw = next(csv.DictReader(f))
                    settings.append(dict(**base, kernel=kernel, p=p, seed=seed,
                                         algorithm=algo, file=str(run['path']),
                                         **{name:raw.get(name, '') for name in SETTING_FIELDS}))
                for r in relative_targets(b, m, args.alpha, args):
                    rows.append(dict(**base, kernel=kernel, p=p, seed=seed, **r))
            all_rows.extend(rows)

            weighted = weighted_records(rows)
            dist = [(r['tau_s'], w) for r, w in weighted]
            scores[case, kernel, p] = dist
            rho_bnb_only = attainment_fraction(weighted, 'bnb_only')
            rho_ms_only = attainment_fraction(weighted, 'ms_only')
            rho_both = attainment_fraction(weighted, 'both')
            
            informative = {r['seed'] for r in rows if r['tau_s'] is not None}
            summaries.append(dict(**base, kernel=kernel, p=p,
                                  nsamples=nsamples, bo_maxiter=budget,
                                  expected_seeds=len(groups.get(c, set())), valid_pairs=len(valid[c]),
                                  common_pairs=len(common), informative_seeds=len(informative),
                                  no_improvement_seeds=len(common)-len(informative),
                                  informative_targets=sum(r['tau_s'] is not None for r in rows),
                                  initial_only_targets=sum(r['status']=='initial_only' for r in rows),
                                  not_reached=sum(r['status']=='not_reached' for r in rows),
                                  no_eventual_advantage=sum(r['status'] in ('never','below_threshold') for r in rows),
                                  tau50_s=quantile(dist, Fraction(1,2)),
                                  tau75_s=quantile(dist, Fraction(3,4)),
                                  finite_fraction=coverage(dist),
                                  reference_tau_s=args.reference_tau,
                                  coverage_at_reference=coverage(dist,args.reference_tau),
                                  target_reference=args.target_reference,
                                  bnb_only_fraction=rho_bnb_only,
                                  ms_only_fraction=rho_ms_only,
                                  both_fraction=rho_both,
                                  bnb_only_targets=sum(r['attainment'] == 'bnb_only' for r in rows),
                                  ms_only_targets=sum(r['attainment'] == 'ms_only' for r in rows),
                                  both_targets=sum(r['attainment'] == 'both' for r in rows)))
    save_csv(dest/'run_status.csv', diagnostics, DIAG_FIELDS)
    save_csv(dest/'relative_targets.csv', all_rows, TARGET_FIELDS)
    save_csv(dest/'configuration_summary.csv', summaries, SUMMARY_FIELDS)
    save_csv(dest/'selected_run_settings.csv', settings,
             BASE_FIELDS+['kernel','p','seed','algorithm','file']+SETTING_FIELDS)
    if errors:
        raise ValueError('incomplete campaign(s); see run_status.csv and configuration_summary.csv. '
                         'Use --allow-incomplete to analyze common completed seeds only.')
    # Match problem composition across ALL curves; no data is not +inf.
    plot_cases = [case for case in cases if all(scores[case,k,p] for k,p in configs)]
    excluded = [f'{name}-d{d}' for name,d in cases if (name,d) not in plot_cases]
    if excluded:
        print('WARNING: no informative data in >=1 configuration; excluded from ALL profiles:', ', '.join(excluded))
    if not plot_cases:
        raise ValueError('no problem has informative data for every requested curve')
    print('Profile problems:', ', '.join(f'{name}-d{d}' for name,d in plot_cases))
    # Do not silently claim that campaigns used the same solver parameters.
    for field in ('bnbmaxtime','bnbtol','relbnbtol','n_start','batch_size','bnb_batch_max_add','bnb_warmstart_nodes'):
        by_config = defaultdict(set)
        for r in settings:
            if r[field] != '':
                by_config[r['kernel'],r['p'],r['algorithm']].add(r[field])
        differing = [f'{k}/p{p}/{a}: {sorted(v)}' for (k,p,a),v in by_config.items() if len(v)>1]
        if differing:
            print(f'NOTE: recorded {field} varies within kernel/p/algorithm:', '; '.join(differing))
    return cases, plot_cases, summaries, scores


BASE_FIELDS = ['problem','nx','campaign']
DIAG_FIELDS = BASE_FIELDS+['kernel','p','seed','algorithm','file','status','detail']
TARGET_FIELDS = BASE_FIELDS+['kernel','p','seed','alpha','target','f_initial','f_ms_final','status','tau_s',
    'bnb_iteration','ms_iteration','bnb_time_s','ms_time_s','bnb_waves','ms_waves','bnb_evals','ms_evals']
SUMMARY_FIELDS = BASE_FIELDS+['kernel','p','nsamples','bo_maxiter','expected_seeds','valid_pairs','common_pairs',
    'informative_seeds','no_improvement_seeds','informative_targets','initial_only_targets','not_reached',
    'no_eventual_advantage','tau50_s','tau75_s','finite_fraction','reference_tau_s','coverage_at_reference']
SETTING_FIELDS = ['nsamples','bo_maxiter','n_obj_workers','n_start','batch_size','batch_type','bnbmaxtime',
    'bnbmaxiter','bnbtol','relbnbtol','optmode','nretraingp','bnb_warmstart','bnb_warmstart_nodes','bnb_batch_max_add']

TARGET_FIELDS += ['f_bnb_final', 'f_reference', 'target_reference', 'attainment']

SUMMARY_FIELDS += ['target_reference', 'bnb_only_fraction', 'ms_only_fraction', 'both_fraction', 'bnb_only_targets',
                   'ms_only_targets', 'both_targets']


def number(x, tex=False):
    if math.isinf(x):
        return r'\infty' if tex else 'inf'
    s = f'{x:.3g}'
    if tex and 'e' in s:
        a, e = s.split('e')
        return rf'{a}\times 10^{{{int(e)}}}'
    return s


def percent(x):
    return f'{100*x:.1f}'.rstrip('0').rstrip('.')


def escape_tex(s):
    mapping = {'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
               '{':r'\{','}':r'\}','\\':r'\textbackslash{}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in s)

def table_cell(r, supplement=False, tex=False, coverage_at=None, attainment=False):    
    if attainment:
        seeds = (f"{r['informative_seeds']}/" f"{r['common_pairs']}")

        if r['bnb_only_fraction'] is None:
            dash = r'\textemdash{}' if tex else '-'
            return f'{dash} [{seeds}]'
        b = percent(r['bnb_only_fraction'])
        m = percent(r['ms_only_fraction'])
        return f'{b} / {m} [{seeds}]'

    if r['tau50_s'] is None:
        return r'\textemdash{}' if tex else '-'
    s = number(r['tau50_s'], tex)
    if supplement:
        s += ' / ' + number(r['tau75_s'], tex)
    frac = r['finite_fraction'] if coverage_at is None else r['coverage_at_reference']
    s += ' ['+percent(frac)+(r'\%' if tex else '%')+']'
    return '$'+s+'$' if tex else s


def make_table(path, cases, ps, summary, args, supplement=False, attainment=False):
    if attainment:
        measure = ('BnB-only % / MS-only % ' '[informative/paired seeds]')
    lookup = {(r['problem'],r['nx'],r['kernel'],r['p']):r for r in summary}
    coverage_at = None if supplement or not args.main_at_reference else args.reference_tau
    measure = ('median / upper-quartile [finite thresholds]' if supplement else
               'median [finite thresholds]' if coverage_at is None else
               f'median [coverage at {coverage_at:g} s]')
    headers = ['Problem','p',*LABELS]
    console, latex = [], []
    for name, nx in cases:
        for p in ps:
            rows = [lookup[name,nx,k,p] for k in KERNELS]
            label = f'{name}-{nx}'
            #console.append([label,str(p)]+[table_cell(r,supplement,False,coverage_at) for r in rows])
            #latex.append([escape_tex(label),str(p)]+[table_cell(r,supplement,True,coverage_at) for r in rows])
            console.append([label, str(p)] + [table_cell(r, supplement, False, coverage_at, attainment) for r in rows])
            latex.append([escape_tex(label), str(p)] + [table_cell(r, supplement, True, coverage_at, attainment) for r in rows])
            
    widths = [max(len(r[j]) for r in [headers]+console) for j in range(len(headers))]
    print(f'\n{path.stem}: {measure}; seconds per black-box evaluation')
    for row in [headers]+console:
        print('  '.join(v.ljust(w) if j==0 else v.rjust(w) for j,(v,w) in enumerate(zip(row,widths))))
    caption = ('Median and upper-quartile robust break-even costs in seconds, '
               'with the percentage of finite thresholds in brackets.' if supplement else
               'Median robust break-even costs in seconds, with the percentage of finite thresholds in brackets.'
               if coverage_at is None else
               f'Median robust break-even costs in seconds, with coverage at {coverage_at:g} seconds in brackets.')
    #caption += ' Infinite thresholds are retained. A dash denotes no informative targets.'
    if attainment:
        caption = ('Percentages of targets attained exclusively by '
                   'BnB-CV and multistart, respectively. '
                   'Bracketed values give the number of informative '
                   'paired seeds relative to all included paired seeds.')
    else:
        caption += (' Infinite thresholds are retained. '
                    'A dash denotes no informative targets. '
                    'Zero thresholds include targets attained '
                    'exclusively by BnB-CV.')

    if args.target_reference == 'best':
        caption += (' Targets are defined relative to the best '
                    'final incumbent attained by either algorithm.')
    else:
        caption += ' Targets are defined relative to the final multistart incumbent.'
    table_label = 'breakeven-attainment' if attainment else 'breakeven-supp' if supplement else 'breakeven-main'
    
    lines = [r'\begin{table}[t]',r'\centering',r'\small', r'\caption{'+caption+'}',
             r'\label{tab:' + table_label + '}', #r'\label{tab:'+('breakeven-supp' if supplement else 'breakeven-main')+'}',
             r'\begin{tabular}{lrrrrr}',r'\toprule',
             ' & '.join(['Problem','$p$',*TEX_LABELS])+r' \\',r'\midrule']
    for i,row in enumerate(latex):
        if i and i%len(ps)==0:
            lines.append(r'\addlinespace')
        lines.append(' & '.join(row)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def profile_distribution(cases, scores, kernel, p):
    # Equal weight per problem. Infinite thresholds remain in total mass.
    return [(tau,w/len(cases)) for case in cases for tau,w in scores[case,kernel,p]]


def profile_points(dist, xmin, xmax):
    # Evaluate exact empirical CDF at all finite breakpoints in plotted range.
    mass = defaultdict(Fraction)
    for tau,w in dist:
        if math.isfinite(tau):
            mass[tau] += w
    xs = sorted({xmin,xmax}|{t for t in mass if xmin < t < xmax})
    ordered = sorted(mass.items())
    cumulative, j = Fraction(0), 0
    ys = []
    for x in xs:
        while j < len(ordered) and ordered[j][0] <= x:
            cumulative += ordered[j][1]
            j += 1
        ys.append(float(cumulative))
    return xs,ys


def make_figure(dest, cases, scores, args, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup = {(r['problem'], r['nx'], r['kernel'], r['p']): r for r in summary}
    
    fig, axes = plt.subplots(2,2,figsize=(7.2,4.8),sharex=True,sharey=True)
    data = []
    for ax,kernel,label in zip(axes.flat,KERNELS,LABELS):
        for j, p in enumerate(args.p):

            dist = profile_distribution(cases, scores, kernel, p)

            # Equal problem weights, consistent with the profile
            rho_b = sum(lookup[name, nx, kernel, p]['bnb_only_fraction'] for name, nx in cases) / len(cases)
            rho_m = sum(lookup[name, nx, kernel, p]['ms_only_fraction'] for name, nx in cases) / len(cases)

            xs, ys = profile_points(dist, args.tau_min, args.tau_max)

            line, = ax.step(xs, [100*y for y in ys], where='post', label=f'$p={p}$', linewidth=1.7,
                            linestyle=('-', '--', '-.', ':')[j % 4])

            # Optional horizontal attainment baseline
            if args.show_attainment:
                ax.axhline(100*rho_b, color=line.get_color(), linestyle=':', linewidth=1.0, alpha=0.8)

            # Export the complete empirical CDF and its decomposition
            fullmax = max([0.] + [t for t, _ in dist if math.isfinite(t)])

            tx, ty = profile_points(dist, 0., fullmax)

            data.extend(dict(kernel=kernel, p=p, tau_s=x, coverage=y, both_coverage=max(0., y-rho_b),
                             bnb_only_fraction=rho_b, ms_only_fraction=rho_m, problems=len(cases),
                             finite_fraction=coverage(dist), target_reference=args.target_reference)
                        for x, y in zip(tx, ty))
        ax.set_title(label,fontsize=10)
        ax.set_xscale('log')
        ax.set_xlim(args.tau_min,args.tau_max)
        ax.set_ylim(0,100)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis='y',alpha=.25)


    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc='upper center', ncol=len(args.p), frameon=False,
               title=('Dotted horizontal lines: BnB-only attainment' if args.show_attainment else None))
    fig.supxlabel(r'Black-box evaluation cost $\tau$ (s)', fontsize=11)
    fig.supylabel('Targets with robust break-even (%)', fontsize=11)
    fig.tight_layout(rect=(.035, .035, 1, .88 if args.show_attainment else .92))

    fig.savefig(dest/'breakeven_profiles.pdf',bbox_inches='tight')
    fig.savefig(dest/'breakeven_profiles.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

    save_csv(dest/'profile_points.csv', data,
             ['kernel', 'p', 'tau_s', 'coverage', 'both_coverage', 'bnb_only_fraction',
              'ms_only_fraction', 'problems', 'finite_fraction', 'target_reference'])
    #save_csv(dest/'profile_points.csv',data,['kernel','p','tau_s','coverage','problems','finite_fraction'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign_list',type=Path)
    parser.add_argument('--p',nargs='+',type=int,default=[16,32,64],help='worker counts for profiles and supplementary table')
    parser.add_argument('--table-p',nargs='+',type=int,help='main table worker counts (default: all --p)')
    parser.add_argument('--alpha',nargs='+',type=float,default=list(DEFAULT_ALPHAS))
    parser.add_argument('--mode','--model',choices=('additive','replacement'),default='additive')
    parser.add_argument('--atol',type=float,default=1e-8)
    parser.add_argument('--rtol',type=float,default=1e-8)
    parser.add_argument('--allow-short',action='store_true',help='accept successful early stops, as in summarize.py')
    parser.add_argument('--allow-incomplete',action='store_true',help='use intersection of valid paired seeds across all requested kernels and worker counts for each problem')
    parser.add_argument('--reference-tau',type=float,default=60.,help='reference evaluation cost in seconds')
    parser.add_argument('--main-at-reference',action='store_true',help='main table brackets show coverage at reference cost, not finite fraction')
    parser.add_argument('--tau-min',type=float,default=.01)
    parser.add_argument('--tau-max',type=float,default=3600.)
    parser.add_argument('--outdir',type=Path,default=Path('manuscript_breakeven'))
    parser.add_argument('--target-reference', choices=('best', 'ms'), default='best',
                        help='Define targets using the best final incumbent of either algorithm, or only the MS incumbent')
    parser.add_argument('--show-attainment', action='store_true', help='Show BnB-only attainment fractions in profile plots')
    
    args = parser.parse_args(argv)
    args.p = sorted(set(args.p))
    args.table_p = sorted(set(args.table_p or args.p))
    args.alpha = sorted(set(args.alpha))
    if any(p<=0 for p in args.p) or not set(args.table_p)<=set(args.p):
        parser.error('positive worker counts; --table-p must be a subset of --p')
    if any(not math.isfinite(a) or not 0<a<=1 for a in args.alpha):
        parser.error('alpha levels must be in (0,1]')
    if not all(math.isfinite(v) and v>=0 for v in (args.atol,args.rtol,args.reference_tau)):
        parser.error('invalid tolerance or reference cost')
    if not (math.isfinite(args.tau_max) and 0<args.tau_min<args.tau_max):
        parser.error('require 0 < tau-min < tau-max < infinity')
    dest = args.outdir
    dest.mkdir(parents=True,exist_ok=True)
    # Remove old figure/tables if this invocation fails before replacing them.
    for filename in ('main_table.tex','supplementary_table.tex','breakeven_profiles.pdf',
                     'breakeven_profiles.png','profile_points.csv','supplementary_attainment.tex'):
        (dest/filename).unlink(missing_ok=True)
    try:
        cases, plot_cases, summary, scores = collect(args,dest)
        print(f'Model: {args.mode}; improvement levels: {args.alpha}; first hit at batch completion; initialization excluded.')
        #make_table(dest/'main_table.tex',cases,args.table_p,summary,args)
        #make_table(dest/'supplementary_table.tex',cases,args.p,summary,args,supplement=True)
        #make_figure(dest,plot_cases,scores,args)

        print(f'Target reference: {args.target_reference}')
        # Main manuscript table
        make_table(dest/'main_table.tex', cases, args.table_p, summary, args)
        # Supplementary break-even table
        make_table(dest/'supplementary_table.tex', cases, args.p, summary, args, supplement=True)
        # Supplementary attainment table
        make_table(dest/'supplementary_attainment.tex', cases, args.p, summary, args, attainment=True)
        # Aggregate break-even profiles
        make_figure(dest, plot_cases, scores, args, summary)
    except (ValueError,OSError,KeyError) as exc:
        parser.exit(1,f'ERROR: {exc}\n')
    # Make seed coverage explicit in the terminal, not just in the audit CSV.
    for r in summary:
        if r['informative_seeds'] != r['expected_seeds'] or r['initial_only_targets']:
            print(f"NOTE: {r['problem']}-{r['nx']} {r['kernel']} p={r['p']}: "
                  f"{r['informative_seeds']}/{r['expected_seeds']} informative seeds; "
                  f"{r['common_pairs']} common pairs; {r['initial_only_targets']} initial-only levels excluded")
    print('Output:',dest.resolve())


if __name__ == '__main__':
    main()
