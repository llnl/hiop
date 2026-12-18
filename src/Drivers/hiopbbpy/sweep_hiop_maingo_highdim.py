#!/usr/bin/env python3
"""Paired MAiNGO / HiOpBBpy LCB acquisition benchmark in 6D and 8D.

Put this file alongside BOTH:
    benchmark_maingo_hiop_bnb_convergence.py  (the corrected FFVar version)
    BnBBoDriverEX_clean.py                   (existing problem definitions)

Run the complete study (3 problems * 3 sample sizes * 20 seeds * 2 solvers):
    python -u sweep_hiop_maingo_highdim.py \
        --output-dir highdim_sweep --pin-one-core > highdim_sweep.log 2>&1

Re-run the identical command to resume. Completed solver runs are not repeated.
Experiment: Periodic(6), Hartmann(6), Michalewicz(8), n=20/30/50,
seeds 0..19, SE GP, ordinary kriging, beta=3, tol=(1e-6, 1e-4).

Each (problem, seed) uses one nested 50-point sample design. Every n trains
its own GP using the first n points. Both solvers use that exact frozen GP.
Times include model/solver construction but EXCLUDE GP training and validation.
Runs are serial, with one Python worker and one BLAS thread. The per-solver
wall-clock time limit is an INTERNAL solver option (not an external watchdog).

Results are atomically saved after each solver to cases/<problem>/nNNN/seedSS.json.
The aggregate files results.csv, paired.csv and summary.csv are regenerated
on completion and during the run, so resuming is safe after interruption.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

# Match the original benchmark: limit BLAS before importing NumPy/SMT.
for _var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[_var] = "1"

PROBLEMS = (("Periodic", 6), ("Hartmann", 6), ("Michalewicz", 8))
SIZES = (20, 30, 50)
SOLVERS = ("hiopbbpy", "maingo")
VERSION = 1


class GPIdentityMismatchError(RuntimeError):
    """Refuse to combine two solver runs from different fitted GP models."""


RESULT_COLUMNS = (
    "problem", "dimension", "ntrain", "seed", "solver", "case_file",
    "training_seconds", "cond_R", "cond_C", "min_eigenvalue_R",
    "max_abs_Rinv", "theta", "validation_mean_error", "validation_variance_error",
    "validation_lcb_error", "status", "meets_common_tolerance",
    "time_seconds", "setup_seconds", "solve_seconds", "iteration_cap",
    "iterations", "accepted_parent_tasks", "generated_children",
    "lbp_count", "ubp_count", "lower_bound", "incumbent_value",
    "incumbent_recomputed", "optimality_gap", "normalized_gap",
    "hiop_mode_fallback", "hiop_clarabel_failures", "error",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=Path("highdim_sweep"))
    p.add_argument("--num-seeds", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--samples", default="20,30,50",
                   help="Nested training sizes; largest size is sampled once per problem and seed")
    p.add_argument("--problem", choices=("all", "Periodic", "Hartmann", "Michalewicz"),
                   default="all", help="Filter cases to one benchmark problem")
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--abs-tol", type=float, default=1e-6)
    p.add_argument("--rel-tol", type=float, default=1e-4)
    p.add_argument("--max-seconds", type=int, default=15,
                   help="Internal wall-time limit PER solver (a full worst-case sweep may exceed an hour)")
    p.add_argument("--hiop-budget", type=int, default=1000000,
                   help="HiOp maximum GENERATED CHILD nodes")
    p.add_argument("--maingo-budget", type=int, default=1000000,
                   help="MAiNGO maximum VISITED node iterations")
    p.add_argument("--pin-one-core", action="store_true")
    p.add_argument("--validation-points", type=int, default=12,
                   help="Random pointwise cross-checks per frozen GP (plus box center)")
    p.add_argument("--retry-failed", action="store_true",
                   help="Re-run rows that errored or failed the common gap goal")
    p.add_argument("--limit-cases", type=int, default=0,
                   help="Optional short execution limit for smoke tests; 0 runs the full sweep")
    p.add_argument("--dry-run", action="store_true", help="Show planned cases; import no solver libraries")
    p.add_argument("--summary-only", action="store_true", help="Regenerate aggregate CSVs without solving")
    args = p.parse_args(argv)
    try:
        sizes = sorted(set(map(int, args.samples.split(","))))
    except ValueError:
        p.error("--samples must be comma-separated positive integers")
    if not sizes or any(n < 3 for n in sizes):
        p.error("--samples must contain integers >= 3")
    if args.num_seeds < 1 or args.seed_start < 0 or args.max_seconds < 1:
        p.error("--num-seeds and --max-seconds must be positive; --seed-start nonnegative")
    if args.beta <= 0 or args.abs_tol <= 0 or args.rel_tol <= 0:
        p.error("--beta and tolerances must be positive")
    if args.validation_points < 3 or args.hiop_budget < 1 or args.maingo_budget < 1:
        p.error("--validation-points >=3 and node budgets >=1 required")
    if args.limit_cases < 0:
        p.error("--limit-cases cannot be negative")
    args.sizes = tuple(sizes)
    return args


def config(args):
    # Solver-affecting settings; keep immutable across resumptions.
    return {
        "version": VERSION, "problems": [list(p) for p in PROBLEMS],
        "sizes": list(args.sizes), "seeds": list(range(args.seed_start,
                                                       args.seed_start + args.num_seeds)),
        "kernel": "se", "posterior": "ordinary", "beta": args.beta,
        "abs_tol": args.abs_tol, "rel_tol": args.rel_tol,
        "max_seconds_per_solver": args.max_seconds,
        "hiop_mode": 5, "hiop_cached": False, "hiop_budget": args.hiop_budget,
        "maingo_variance_form": "cholesky", "maingo_kernel_form": "native",
        "maingo_preprocessing": "standard", "maingo_budget": args.maingo_budget,
        "validation_points": args.validation_points,
        "nested_training_design": True,
    }


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonify(obj):
    """Convert records to portable JSON; reject non-finite floating values."""
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]
    if hasattr(obj, "tolist"):
        return jsonify(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item"):
        return jsonify(obj.item())
    raise TypeError(f"Cannot serialize {type(obj)}: {obj!r}")


def write_json_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonify(obj), indent=2, sort_keys=True,
                              allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv_atomic(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    os.replace(tmp, path)


def read_existing(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def case_path(outdir, name, dimension, ntrain, seed):
    return outdir / "cases" / f"{name}_d{dimension}" / f"n{ntrain:03d}" / f"seed{seed:03d}.json"


def iter_cases(args):
    for name, dimension in PROBLEMS:
        if args.problem != "all" and name != args.problem:
            continue
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            for n in args.sizes:
                yield name, dimension, n, seed


def data_hash(x, y):
    """Fingerprint exact fitted training inputs/outputs, in deterministic order."""
    import numpy as np
    hasher = hashlib.sha256()
    for arr in (x, y):
        arr = np.ascontiguousarray(arr, dtype="<f8")
        hasher.update(str(arr.shape).encode("ascii"))
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def gp_digest(frozen):
    """Rounded fingerprint to detect changed GP fits across a resumed case."""
    import numpy as np
    vals = np.concatenate((np.atleast_1d(frozen.theta),
                           np.atleast_1d(frozen.gamma),
                           np.array([frozen.beta0, frozen.sigma2,
                                     frozen.ymean, frozen.ystd])))
    return hashlib.sha256(np.round(vals, decimals=10).astype("<f8").tobytes()).hexdigest()


def validate_shared_gp(gp, frozen, beta, box, npoints, seed):
    """Check SMT mean/variance plus the exact MAiNGO *Cholesky* expression.

    Do not test the dense inverse expression here: on ill-conditioned models
    it may be less accurate even though Cholesky (the tested model) is correct.
    """
    import numpy as np
    rng = np.random.default_rng(seed + 87329)
    lower, upper = box["lower"], box["upper"]
    x = rng.uniform(lower, upper, size=(npoints, len(lower)))
    x = np.vstack([x, (lower + upper) / 2])
    ref_mu = np.asarray(gp.mean(x), float).reshape(-1)
    ref_var = np.asarray(gp.variance(x), float).reshape(-1)
    got_mu, got_var = frozen.numeric_mean_variance(x)
    mean_error = float(np.max(np.abs(got_mu-ref_mu)))
    variance_error = float(np.max(np.abs(got_var-ref_var)))
    mean_scale = max(1., float(np.max(np.abs(ref_mu))))
    var_scale = max(1., float(np.max(np.abs(ref_var))))

    class ScalarOps:
        sqr = staticmethod(lambda v: v*v)
        sqrt = staticmethod(math.sqrt)
        covar_sqrexp = staticmethod(lambda t: math.exp(-0.5*t))
        af_lcb = staticmethod(lambda m, s, k: m-k*s)
        @staticmethod
        def lb_func(v, lo):
            if v < lo - 1e-9*max(1., abs(v)):
                raise ArithmeticError(f"Negative symbolic variance: {v}")
            return max(v, lo)

    numeric_lcb = frozen.numeric_lcb(x, beta)
    symbolic_lcb = [frozen.maingo_lcb(pt, ScalarOps, beta,
                                      posterior="ordinary", kernel_form="native",
                                      variance_form="cholesky") for pt in x]
    lcb_error = float(np.max(np.abs(numeric_lcb - np.asarray(symbolic_lcb))))
    lcb_scale = max(1., float(np.max(np.abs(numeric_lcb))))
    if (mean_error > 2e-6*mean_scale or
            variance_error > 2e-6*var_scale or
            lcb_error > 2e-6*lcb_scale):
        raise ValueError(f"Frozen GP / MAiNGO formula mismatch: mean={mean_error:g}, "
                         f"variance={variance_error:g}, LCB={lcb_error:g}")
    return dict(mean_error=mean_error, variance_error=variance_error,
                lcb_error=lcb_error)


def make_problem(name, dimension):
    # The exact same problem classes as the existing HiOpBBpy BO driver.
    from BnBBoDriverEX_clean import PeriodicObjective, HartmannProblem, MichalewiczObjective
    if name == "Periodic":
        return PeriodicObjective(ndim=dimension)
    if name == "Hartmann":
        p = HartmannProblem()
        if p.ndim != 6 or dimension != 6:
            raise ValueError("HartmannProblem must be six-dimensional")
        return p
    if name == "Michalewicz":
        return MichalewiczObjective(ndim=dimension, m=10)
    raise ValueError(f"Unknown benchmark problem: {name}")


def sample_nested_design(problem, seed, max_n):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    problem.set_constraints([])
    problem.set_seed(seed)
    x = np.asarray(problem.sample(max_n), dtype=float)
    y = np.asarray(problem.evaluate(x), dtype=float).reshape(-1, 1)
    if x.shape != (max_n, problem.ndim) or y.shape != (max_n, 1):
        raise ValueError(f"Bad sample shapes: {x.shape} and {y.shape}")
    return x, y


def fit_frozen_gp(problem, x, y, seed, reference):
    import numpy as np
    from hiopbbpy.surrogate_modeling import smtKRG
    # Reset RNG so a restarted, partially completed case refits identically.
    random.seed(seed)
    np.random.seed(seed)
    gp = smtKRG(1.0, problem.xlimits, problem.ndim,
                corr="pow_exp", pow_exp_power=2.0,
                eval_noise=False, fix_theta=False,
                theta_bounds=[0.05, 5.0], hyper_opt="Cobyla", nugget=1e-12)
    start = time.perf_counter()
    gp.train(x, y)
    elapsed = time.perf_counter() - start
    frozen = reference.FrozenSMTGP(gp)
    R = frozen.C @ frozen.C.T
    lam = np.linalg.eigvalsh(R)
    eigmin = float(lam[0])
    eigmax = float(lam[-1])
    cond_R = eigmax / eigmin if eigmin > 0 else math.inf
    cond_C = float(np.linalg.cond(frozen.C))
    gp_info = dict(
        training_seconds=elapsed, cond_R=cond_R, cond_C=cond_C,
        min_eigenvalue_R=eigmin, max_abs_Rinv=float(np.max(np.abs(frozen.Rinv))),
        theta=list(map(float, frozen.theta)), sigma2=float(frozen.sigma2),
        GP_digest=gp_digest(frozen),
    )
    return gp, frozen, gp_info


def should_run(existing, retry_failed):
    if existing is None:
        return True
    if not retry_failed:
        return False
    return not (existing.get("meets_common_tolerance") is True and
                existing.get("error") in (None, ""))


def failed_row(solver, exc):
    return dict(solver=solver, status="exception", meets_common_tolerance=False,
                time_seconds=None, error=f"{type(exc).__name__}: {exc}\n"
                                         f"{traceback.format_exc(limit=12)}")


def get_solver_args(args, seed, case_dir):
    return SimpleNamespace(
        max_seconds=args.max_seconds, abs_tol=args.abs_tol, rel_tol=args.rel_tol,
        seed=seed, hiop_opt_mode=5, hiop_executor="inline", quiet_hiop=True,
        output_dir=case_dir, maingo_preprocessing="standard",
        maingo_variance_form="cholesky", maingo_kernel_form="native",
    )


def run_solver(solver, reference, mai, acq, frozen, box, args, solver_args):
    if solver == "hiopbbpy":
        row = reference.run_hiop_checkpoint(acq, frozen, box, args.beta,
                                            args.hiop_budget, solver_args)
        logfile = solver_args.output_dir / f"hiop_budget_{args.hiop_budget:08d}.log"
        if logfile.exists():
            contents = logfile.read_text(encoding="utf-8", errors="replace")
            row["hiop_mode_fallback"] = ("finished in mode 4" in contents or
                                         "... switching" in contents)
            row["hiop_clarabel_failures"] = contents.count("Solver 'CLARABEL' failed")
            row["hiop_log"] = str(logfile)
    else:
        row = reference.run_maingo_checkpoint(mai, frozen, box, args.beta,
                                              args.maingo_budget, solver_args)
    return row


def export_aggregates(args):
    results, pairs = [], []
    for name, dimension, ntrain, seed in iter_cases(args):
        path = case_path(args.output_dir, name, dimension, ntrain, seed)
        rec = read_existing(path)
        if not rec:
            continue
        info = rec.get("gp", {})
        solvers = rec.get("solvers", {})
        for solver in SOLVERS:
            if solver not in solvers:
                continue
            result = solvers[solver]
            r = dict(problem=name, dimension=dimension, ntrain=ntrain, seed=seed,
                     solver=solver, case_file=str(path),
                     training_seconds=info.get("training_seconds"),
                     cond_R=info.get("cond_R"), cond_C=info.get("cond_C"),
                     min_eigenvalue_R=info.get("min_eigenvalue_R"),
                     max_abs_Rinv=info.get("max_abs_Rinv"), theta=info.get("theta"),
                     validation_mean_error=info.get("validation", {}).get("mean_error"),
                     validation_variance_error=info.get("validation", {}).get("variance_error"),
                     validation_lcb_error=info.get("validation", {}).get("lcb_error"))
            r.update(result)
            results.append(r)
        if all(s in solvers for s in SOLVERS):
            h, m = solvers["hiopbbpy"], solvers["maingo"]
            ht, mt = h.get("time_seconds"), m.get("time_seconds")
            both = bool(h.get("meets_common_tolerance") and m.get("meets_common_tolerance"))
            pairs.append(dict(problem=name, dimension=dimension, ntrain=ntrain, seed=seed,
                              cond_R=info.get("cond_R"), both_converged=both,
                              hiop_time=ht, maingo_time=mt,
                              hiop_gap=h.get("optimality_gap"),
                              maingo_gap=m.get("optimality_gap"),
                              hiop_status=h.get("status"), maingo_status=m.get("status"),
                              hiop_over_maingo_time=(ht/mt if both and ht and mt and mt > 0
                                                     else None)))
    write_csv_atomic(args.output_dir / "results.csv", RESULT_COLUMNS, results)
    paircols = ("problem", "dimension", "ntrain", "seed", "cond_R", "both_converged",
                "hiop_time", "maingo_time", "hiop_gap", "maingo_gap", "hiop_status",
                "maingo_status", "hiop_over_maingo_time")
    write_csv_atomic(args.output_dir / "paired.csv", paircols, pairs)

    grouped = defaultdict(list)
    for r in results:
        grouped[(r["problem"], r["dimension"], r["ntrain"], r["solver"])].append(r)
    summaries = []
    for (problem, dim, ntrain, solver), group in sorted(grouped.items()):
        successes = [r for r in group if r.get("meets_common_tolerance") is True]
        wall_all = [float(r["time_seconds"]) for r in group
                    if r.get("time_seconds") is not None]
        wall_success = [float(r["time_seconds"]) for r in successes
                        if r.get("time_seconds") is not None]
        gaps = [float(r["optimality_gap"]) for r in group
                if r.get("optimality_gap") is not None]
        conds = [float(r["cond_R"]) for r in group if r.get("cond_R") is not None]
        def med(xs):
            return statistics.median(xs) if xs else None
        def pct(xs, frac):
            if not xs:
                return None
            import numpy as np
            return float(np.quantile(xs, frac))
        summaries.append(dict(
            problem=problem, dimension=dim, ntrain=ntrain, solver=solver,
            attempted=len(group), reached_common_tolerance=len(successes),
            convergence_fraction=len(successes)/len(group),
            median_wall_all=med(wall_all), median_wall_converged=med(wall_success),
            q25_wall_converged=pct(wall_success, 0.25),
            q75_wall_converged=pct(wall_success, 0.75),
            median_final_abs_gap=med(gaps), median_cond_R=med(conds),
            hiop_fallback_runs=sum(bool(r.get("hiop_mode_fallback")) for r in group),
            exception_runs=sum(r.get("status") in ("exception", "training_exception")
                               for r in group),
        ))
    fields = ("problem", "dimension", "ntrain", "solver", "attempted",
              "reached_common_tolerance", "convergence_fraction", "median_wall_all",
              "median_wall_converged", "q25_wall_converged", "q75_wall_converged",
              "median_final_abs_gap", "median_cond_R", "hiop_fallback_runs", "exception_runs")
    write_csv_atomic(args.output_dir / "summary.csv", fields, summaries)
    return len(results), len(pairs)


def main(argv=None):
    args = parse_args(argv)
    requested_cases = list(iter_cases(args))
    if args.dry_run:
        print("Cases:", len(requested_cases), "| solver runs:", 2*len(requested_cases))
        print("Problems:", [(name, dim) for name, dim in PROBLEMS
                             if args.problem in ("all", name)])
        print("Samples:", args.sizes, "| seeds:", args.seed_start,
              "..", args.seed_start + args.num_seeds - 1)
        print("Internal max time per solver:", args.max_seconds, "seconds")
        print("Worst-case nominal solver time (not including training):",
              2*len(requested_cases)*args.max_seconds/60, "minutes")
        return 0
    if args.summary_only:
        results, pairs = export_aggregates(args)
        print("Aggregate CSVs written:", results, "solver rows,", pairs, "paired cases")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lockpath = args.output_dir / "experiment.json"
    desired = config(args)
    previous = read_existing(lockpath)
    if previous is not None and previous["config"] != desired:
        raise RuntimeError("Existing output-dir uses different scientific settings. "
                           "Choose a new --output-dir instead of mixing experiments.")
    if previous is None:
        write_json_atomic(lockpath, {"config": desired, "created_utc": now(),
                                     "driver_path": str(Path(__file__).resolve())})

    import numpy as np
    import maingopy as mai
    from hiopbbpy.opt import LCBacquisition
    import benchmark_maingo_hiop_bnb_convergence as reference

    # Fail rather than silently comparing a float32-truncated MAiNGO objective.
    source = inspect.getsource(reference.FrozenSMTGP.maingo_lcb)
    if "FFVar" not in source or "const(" not in source:
        raise RuntimeError("Your benchmark lacks the explicit MAiNGO FFVar(double) "
                           "constant fix. Update benchmark_maingo_hiop_bnb_convergence.py first.")
    if args.pin_one_core:
        affinity = reference.maybe_pin_cpu(True)
        print("Pinned CPU affinity:", affinity, flush=True)
    else:
        affinity = reference.maybe_pin_cpu(False)
        if affinity and len(affinity) > 1:
            print("NOTE: multiple CPUs in affinity; pass --pin-one-core for strict "
                  "single-core wall-time comparison.", flush=True)

    total = len(requested_cases)
    visited = 0
    print(f"Starting {total} frozen GP cases / {2*total} paired solver runs", flush=True)
    for problem_name, dimension in PROBLEMS:
        if args.problem not in ("all", problem_name):
            continue
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            # Generate this seed's complete design ONCE. Nested prefixes are
            # used for ntrain=20,30,50 independently of how cases resume.
            problem = make_problem(problem_name, dimension)
            try:
                xall, yall = sample_nested_design(problem, seed, max(args.sizes))
            except Exception as exc:
                print(f"FAILED sample generation {problem_name} seed={seed}: {exc}",
                      file=sys.stderr, flush=True)
                raise
            box = dict(name="root", lower=np.asarray(problem.xlimits)[:, 0].astype(float),
                       upper=np.asarray(problem.xlimits)[:, 1].astype(float))
            for ntrain in args.sizes:
                path = case_path(args.output_dir, problem_name, dimension, ntrain, seed)
                record = read_existing(path)
                if record is None:
                    record = dict(problem=problem_name, dimension=dimension, ntrain=ntrain,
                                  seed=seed, data_sha256=data_hash(xall[:ntrain], yall[:ntrain]),
                                  gp={}, solvers={}, created_utc=now())
                if record["data_sha256"] != data_hash(xall[:ntrain], yall[:ntrain]):
                    raise RuntimeError(f"Nested design mismatch on resume: {path}")
                pending = [s for s in SOLVERS
                           if should_run(record.get("solvers", {}).get(s), args.retry_failed)]
                if not pending:
                    print(f"SKIP {problem_name} d{dimension} n{ntrain} seed{seed}",
                          flush=True)
                    visited += 1
                    continue
                if args.limit_cases and visited >= args.limit_cases:
                    export_aggregates(args)
                    print("Stopped at --limit-cases", args.limit_cases)
                    return 0
                label = f"{problem_name} d{dimension} n={ntrain} seed={seed}"
                print(f"[{visited+1}/{total}] {label}  pending={','.join(pending)}", flush=True)
                record["gp"] = record.get("gp") or {}
                case_dir = path.parent / path.stem
                case_dir.mkdir(parents=True, exist_ok=True)
                try:
                    gp, frozen, fitted = fit_frozen_gp(
                        problem, xall[:ntrain], yall[:ntrain], seed, reference)
                    previous_digest = record["gp"].get("GP_digest")
                    if previous_digest and previous_digest != fitted["GP_digest"]:
                        raise GPIdentityMismatchError("GP fit changed across resume: do not combine "
                                                      "solver runs using different fitted GPs")
                    fitted["validation"] = validate_shared_gp(
                        gp, frozen, args.beta, box, args.validation_points, seed)
                    record["gp"] = fitted
                    record["gp"]["status"] = "validated"
                    write_json_atomic(path, record)
                    acq = LCBacquisition(gp, beta=args.beta)
                except GPIdentityMismatchError:
                    raise
                except Exception as exc:
                    print(f"  GP training/validation error: {exc}", file=sys.stderr,
                          flush=True)
                    record["gp"].update(status="exception", error=str(exc))
                    # Keep a complete pair of failure rows for transparent aggregation.
                    for s in pending:
                        record["solvers"][s] = dict(
                            solver=s, status="training_exception", error=str(exc),
                            meets_common_tolerance=False)
                    write_json_atomic(path, record)
                    export_aggregates(args)
                    visited += 1
                    continue
                solver_args = get_solver_args(args, seed, case_dir)
                # Alternate solver order with seed to reduce systematic order bias.
                order = pending if seed % 2 == 0 else list(reversed(pending))
                for s in order:
                    start = time.perf_counter()
                    try:
                        row = run_solver(s, reference, mai, acq, frozen, box, args,
                                         solver_args)
                    except Exception as exc:
                        row = failed_row(s, exc)
                        row["time_seconds"] = time.perf_counter()-start
                    record["solvers"][s] = jsonify(row)
                    record["updated_utc"] = now()
                    write_json_atomic(path, record)
                    ok = row.get("meets_common_tolerance") is True
                    print(f"  {s:8s}: {row.get('time_seconds')}s  "
                          f"gap={row.get('optimality_gap')}  {row.get('status')}  "
                          f"pass={ok}", flush=True)
                export_aggregates(args)
                visited += 1
    nrows, npairs = export_aggregates(args)
    print(f"DONE: {nrows} solver rows / {npairs} paired cases", flush=True)
    print("Outputs:", args.output_dir / "results.csv", ",",
          args.output_dir / "paired.csv", ",",
          args.output_dir / "summary.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
