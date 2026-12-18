#!/usr/bin/env python3
"""Profile HiOpBBpy with a selectable CVXPY canonicalization backend.

Run from the directory containing benchmark_maingo_hiop_bnb_convergence.py:

    python -u profile_hiop_backends.py --backend cpp \\
        --kernel se --ntrain 10 --seed 0 --beta 3 \\
        --solvers hiop --hiop-opt-mode 5 --hiop-budgets 200 \\
        --no-plots --output-dir ./hiop_cpp

    python -u profile_hiop_backends.py --backend scipy \\
        --kernel se --ntrain 10 --seed 0 --beta 3 \\
        --solvers hiop --hiop-opt-mode 5 --hiop-budgets 200 \\
        --no-plots --output-dir ./hiop_scipy

The --backend option selects *CVXPY canonicalization*, not the numerical
conic solver (Clarabel). Other command-line arguments are forwarded unchanged
to the original benchmark. No installed HiOpBBpy or benchmark files are edited.

HiOpBBpy currently passes canon_backend=cp.CPP_CANON_BACKEND explicitly;
this script overrides that keyword at the CVXPY Problem.solve boundary.
It also reports measured compilation time in addition to existing profiler
stages. This patch operates in the current Python process only; use the
benchmark's --hiop-executor inline option for consistent instrumentation.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path


def parse_launcher_args(argv):
    parser = argparse.ArgumentParser(
        description="Run the existing HiOp/MAiNGO benchmark with a chosen CVXPY canonicalization backend",
        add_help=False,
    )
    parser.add_argument(
        "--backend", "--canon-backend", dest="backend", default="cpp",
        choices=("cpp", "scipy", "coo"), type=str.lower,
        help="CVXPY canonicalization backend (default: cpp)",
    )
    parser.add_argument("--backend-help", action="store_true", help="Show launcher-specific help")
    options, benchmark_args = parser.parse_known_args(argv)
    if options.backend_help:
        parser.print_help()
        raise SystemExit(0)
    return options.backend, benchmark_args


def run():
    backend_name, benchmark_args = parse_launcher_args(sys.argv[1:])

    # This launcher must run next to the unmodified benchmark script.
    sys.path.insert(0, str(Path.cwd()))
    import cvxpy as cp
    import hiopbbpy.opt.bnbalgorithm as ba
    import hiopbbpy.opt.opt_utils as opt_utils
    import benchmark_maingo_hiop_bnb_convergence as benchmark

    backend_constant = {
        "cpp": getattr(cp, "CPP_CANON_BACKEND", None),
        "scipy": getattr(cp, "SCIPY_CANON_BACKEND", None),
        "coo": getattr(cp, "COO_CANON_BACKEND", None),
    }[backend_name]
    if backend_constant is None:
        raise SystemExit(
            f"CVXPY {cp.__version__} does not expose the '{backend_name}' backend. "
            "Try --backend cpp or --backend scipy."
        )

    # Keep the benchmark's own argument parsing and validity checks.
    benchmark_options = benchmark.parse_args(benchmark_args)
    if benchmark_options.solvers != "hiop":
        raise SystemExit("Specify --solvers hiop for a clean, fully instrumented comparison.")
    if benchmark_options.hiop_executor != "inline":
        raise SystemExit("Specify --hiop-executor inline (profiling is in-process).")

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

    ba.GPBoundComputationCommon.compute_acqf_bounds = timed_method(
        ba.GPBoundComputationCommon.compute_acqf_bounds, "bounds_total")
    ba.GPBoundComputationCommon.convex_relaxation = timed_method(
        ba.GPBoundComputationCommon.convex_relaxation, "relaxation_total")

    original_solve = cp.Problem.solve

    def backend_cvxpy_solve(self, *args, **kwargs):
        # OVERRIDE HiOpBBpy's explicit CPP choice on every instrumented call.
        # Do not change solver selection, tolerances, recovery, or objectives.
        if not active:
            return original_solve(self, *args, **kwargs)
        kwargs["canon_backend"] = backend_constant
        start = time.perf_counter()
        failed = False
        try:
            return original_solve(self, *args, **kwargs)
        except Exception:
            failed = True
            raise
        finally:
            elapsed = time.perf_counter() - start
            comp = getattr(self, "compilation_time", None)
            native = setup = None
            try:
                stats = self.solver_stats
                if stats is not None:
                    native = stats.solve_time
                    setup = stats.setup_time
            except Exception:
                pass
            cvxpy_records.append({
                "backend": backend_name,
                "solver": str(kwargs.get("solver", "default")),
                "elapsed": elapsed,
                "compilation": float(comp) if comp is not None else None,
                "native": float(native) if native is not None else None,
                "setup": float(setup) if setup is not None else None,
                "status": str(getattr(self, "status", None)),
                "failed": failed,
            })

    cp.Problem.solve = backend_cvxpy_solve

    original_minimize = opt_utils.minimize

    def timed_scipy_minimize(*args, **kwargs):
        if not active:
            return original_minimize(*args, **kwargs)
        start = time.perf_counter()
        try:
            result = original_minimize(*args, **kwargs)
        except Exception:
            scipy_records.append({"elapsed": time.perf_counter() - start,
                                  "failed": True, "success": False})
            raise
        else:
            scipy_records.append({"elapsed": time.perf_counter() - start,
                                  "failed": False, "success": bool(result.success)})
            return result

    opt_utils.minimize = timed_scipy_minimize

    original_checkpoint = benchmark.run_hiop_checkpoint

    def timed_checkpoint(*args, **kwargs):
        nonlocal active
        active = True
        try:
            return original_checkpoint(*args, **kwargs)
        finally:
            active = False

    benchmark.run_hiop_checkpoint = timed_checkpoint

    print(f"Selected CVXPY canonicalization backend: {backend_constant} "
          f"(CVXPY {cp.__version__}; Clarabel remains the conic solver)", flush=True)

    def report():
        def total(seq):
            return sum(seq)

        def line(name, seq):
            if seq:
                print(f"  {name:36s} {len(seq):5d}  {total(seq):9.5f} s"
                      f"   {1e3 * statistics.mean(seq):8.3f} ms/call")
            else:
                print(f"  {name:36s}     0      n/a")

        bounds = samples["bounds_total"]
        relax = samples["relaxation_total"]
        cvxpy_wall = [r["elapsed"] for r in cvxpy_records]
        compiled = [r["compilation"] for r in cvxpy_records
                    if r["compilation"] is not None]
        native = [r["native"] for r in cvxpy_records if r["native"] is not None]
        slsqp = [r["elapsed"] for r in scipy_records]

        print(f"\n========== HiOpBBpy profile: {backend_name.upper()} ==========", flush=True)
        print("  Stage                                Calls       Total          Average")
        line("All acquisition box bounds", bounds)
        line("Convex relaxation (build + solve)", relax)
        line("CVXPY Problem.solve wall time", cvxpy_wall)
        line("CVXPY compilation_time reported", compiled)
        line("Native solver solve_time reported", native)
        line("SciPy minimize (SLSQP UB)", slsqp)

        if len(compiled) == len(cvxpy_records) and len(native) == len(cvxpy_records):
            residual = total(cvxpy_wall) - total(compiled) - total(native)
            print(f"\n  CVXPY wall minus compilation and native solve: {residual:.5f} s")
        else:
            print("\n  Some CVXPY calls lack compilation/solver statistics; "
                  "residual decomposition unavailable.")
        print(f"  Relaxation outside Problem.solve: {total(relax)-total(cvxpy_wall):.5f} s")
        print(f"  Box bounds outside relaxation:     {total(bounds)-total(relax):.5f} s")
        print("  (Nested/inclusive timing differences; compilation_time uses CVXPY's clock.)")

        counts = collections.Counter((r["solver"], r["status"], r["failed"])
                                     for r in cvxpy_records)
        print("\n  CVXPY calls by solver/status/failure:")
        for (solver, status, failed), count in sorted(counts.items()):
            print(f"    {solver:12s} status={status:22s} exceptions={failed}: {count}")
        print(f"  SciPy minimize failures/non-success: "
              f"{sum(r['failed'] or not r['success'] for r in scipy_records)} / {len(scipy_records)}")
        print("========================================================\n", flush=True)

        output_dir = benchmark_options.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        profile_path = output_dir / f"cvxpy_backend_profile_{backend_name}.json"
        profile_path.write_text(json.dumps({
            "backend": backend_name,
            "cvxpy_version": cp.__version__,
            "sum_seconds": {
                "bounds_total": total(bounds),
                "relaxation_total": total(relax),
                "cvxpy_wall": total(cvxpy_wall),
                "compilation": total(compiled),
                "native_solver": total(native),
                "slsqp": total(slsqp),
            },
            "counts": {
                "bounds": len(bounds),
                "relaxation": len(relax),
                "cvxpy": len(cvxpy_records),
                "compilation": len(compiled),
                "native": len(native),
                "slsqp": len(scipy_records),
            },
            "cvxpy_calls": cvxpy_records,
            "slsqp_calls": scipy_records,
        }, indent=2))
        print("Detailed profile:", profile_path, flush=True)

    try:
        return benchmark.main(benchmark_args)
    finally:
        report()


if __name__ == "__main__":
    sys.exit(run())
