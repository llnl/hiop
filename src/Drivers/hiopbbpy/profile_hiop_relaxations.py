#!/usr/bin/env python3
"""Profile HiOpBBpy relaxation costs without editing the existing benchmark.

Run this from the directory containing benchmark_maingo_hiop_bnb_convergence.py.
Pass ordinary benchmark arguments after this script's name, using --solvers hiop.
The benchmark still writes its normal checkpoint results.
"""

import collections
import statistics
import sys
import time
from pathlib import Path

# Allow a profiler stored elsewhere to import the benchmark in the current directory.
sys.path.insert(0, str(Path.cwd()))

import cvxpy as cp
import hiopbbpy.opt.bnbalgorithm as ba
import hiopbbpy.opt.opt_utils as opt_utils
import benchmark_maingo_hiop_bnb_convergence as benchmark

samples = collections.defaultdict(list)
cvxpy_records = []
scipy_records = []
active = False


def timed_method(original, category):
    def wrapped(self, *args, **kwargs):
        if not active:
            return original(self, *args, **kwargs)
        start = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            samples[category].append(time.perf_counter() - start)
    return wrapped


# Bounds wraps relaxation; subtracting accumulated durations gives a
# useful (approximate) breakdown, without changing solver behavior.
ba.GPBoundComputationCommon.compute_acqf_bounds = timed_method(
    ba.GPBoundComputationCommon.compute_acqf_bounds, "bounds_total")
ba.GPBoundComputationCommon.convex_relaxation = timed_method(
    ba.GPBoundComputationCommon.convex_relaxation, "relaxation_total")

original_cvxpy_solve = cp.Problem.solve


def timed_cvxpy_solve(self, *args, **kwargs):
    if not active:
        return original_cvxpy_solve(self, *args, **kwargs)
    start = time.perf_counter()
    failed = False
    try:
        return original_cvxpy_solve(self, *args, **kwargs)
    except Exception:
        failed = True
        raise
    finally:
        elapsed = time.perf_counter() - start
        native = None
        setup = None
        try:
            stats = self.solver_stats
            if stats is not None:
                native = stats.solve_time
                setup = stats.setup_time
        except Exception:
            pass
        cvxpy_records.append(dict(
            solver=str(kwargs.get("solver", "default")),
            elapsed=elapsed,
            native=float(native) if native is not None else None,
            setup=float(setup) if setup is not None else None,
            status=str(self.status),
            failed=failed,
        ))


cp.Problem.solve = timed_cvxpy_solve

original_scipy_minimize = opt_utils.minimize


def timed_scipy_minimize(*args, **kwargs):
    if not active:
        return original_scipy_minimize(*args, **kwargs)
    start = time.perf_counter()
    try:
        result = original_scipy_minimize(*args, **kwargs)
    except Exception:
        scipy_records.append(dict(elapsed=time.perf_counter() - start,
                                  failed=True, success=False))
        raise
    else:
        scipy_records.append(dict(elapsed=time.perf_counter() - start,
                                  failed=False, success=bool(result.success)))
        return result


opt_utils.minimize = timed_scipy_minimize

original_checkpoint = benchmark.run_hiop_checkpoint


def timed_checkpoint(*args, **kwargs):
    global active
    active = True
    try:
        return original_checkpoint(*args, **kwargs)
    finally:
        active = False


benchmark.run_hiop_checkpoint = timed_checkpoint


def report():
    def total(seq):
        return sum(seq)

    def line(name, seq):
        if seq:
            print(f"  {name:35s} {len(seq):5d}  {total(seq):9.5f} s"
                  f"   {1e3 * statistics.mean(seq):8.3f} ms/call")
        else:
            print(f"  {name:35s}     0      n/a")

    bounds = samples["bounds_total"]
    relaxation = samples["relaxation_total"]
    cvxpy = [r["elapsed"] for r in cvxpy_records]
    native = [r["native"] for r in cvxpy_records if r["native"] is not None]
    setup = [r["setup"] for r in cvxpy_records if r["setup"] is not None]
    scipy = [r["elapsed"] for r in scipy_records]

    print("\n========== HiOpBBpy relaxation-cost profile ==========")
    print("  Stage                               Calls       Total          Average")
    line("All acquisition box bounds", bounds)
    line("Convex relaxation (build + solve)", relaxation)
    line("CVXPY Problem.solve (incl. canon)", cvxpy)
    line("Native solver solve_time reported", native)
    line("Native solver setup_time reported", setup)
    line("SciPy minimize (SLSQP UB)", scipy)
    print(f"\n  Relaxation outside Problem.solve:  {max(0., total(relaxation) - total(cvxpy)):.5f} s")
    print(f"  CVXPY overhead beyond solve_time: {max(0., total(cvxpy) - total(native)):.5f} s")
    print(f"  Box-bound work outside relaxation:{max(0., total(bounds) - total(relaxation)):.5f} s")
    print("  (These are inclusive timing differences, not perfectly disjoint phases.)")

    counts = collections.Counter((r["solver"], r["status"], r["failed"])
                                 for r in cvxpy_records)
    print("\n  CVXPY calls by solver/status/failure:")
    for (solver, status, failed), count in sorted(counts.items()):
        print(f"    {solver:12s} status={status:22s} exceptions={failed}: {count}")
    print(f"  SciPy minimize failures/non-success: "
          f"{sum(r['failed'] or not r['success'] for r in scipy_records)} / {len(scipy_records)}")
    print("=======================================================\n")


if __name__ == "__main__":
    if "--solvers" not in sys.argv[1:]:
        raise SystemExit("Specify --solvers hiop (and your usual benchmark flags).")
    try:
        exit_code = benchmark.main(sys.argv[1:])
    finally:
        report()
    sys.exit(exit_code)
