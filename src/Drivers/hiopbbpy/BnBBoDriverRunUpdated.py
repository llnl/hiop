#!/usr/bin/env python
# coding: utf-8

import argparse
import hashlib
import math
from contextlib import contextmanager
import csv
import copy
import json
import os
import random
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm, qmc

from hiopbbpy.opt import BOAlgorithm, LCBacquisition

try:
    from hiopbbpy.opt import BnBAlgorithm
except ImportError:
    BnBAlgorithm = None
from hiopbbpy.problems import BraninProblem
from hiopbbpy.surrogate_modeling import smtKRG
from hiopbbpy.utils import MPIEvaluator

from BnBBoDriverEX_clean import (
    HartmannLikeProblem,
    HartmannProblem,
    MichalewiczObjective,
    PeriodicObjective,
    QuadraticShift,
    ShekelProblem,
    SparseActiveProblem,
)


GP_TEST_POINTS_DEFAULT = 512
GP_TEST_BATCH_SIZE_DEFAULT = 512


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run one BO/BnB experiment and save structured artifacts."
    )
    parser.add_argument("--nx", type=int, default=2, help="dimension of problem")
    parser.add_argument("--boiter", type=int, default=2, help="BO iterations")
    parser.add_argument("--bnbtol", type=float, default=0.01, help="abs tolerance for bnb optimizer")
    parser.add_argument("--relbnbtol", type=float, default=0.01, help="rel tolerance for bnb optimizer")
    parser.add_argument("--bnbmaxiter", type=int, default=1000, help="maximum number of bnb iterations")
    parser.add_argument("--bnbmaxtime", type=float, default=180.0, help="maximum time for bnb opt")
    parser.add_argument(
        "--bnb",
        action=argparse.BooleanOptionalAction,
        type=bool,
        default=True,
        help="BnB or multistart",
    )
    parser.add_argument("--nsamples", type=int, default=6, help="number of initial samples")
    parser.add_argument(
        "--gp_kernel",
        type=str,
        default="se",
        choices=["se", "matern12", "matern32", "matern52"],
        help="GP kernel",
    )
    parser.add_argument(
        "--nretraingp",
        type=int,
        default=1,
        help="number of BO iterations after which the GP is fully retrained",
    )
    parser.add_argument(
        "--bo_batch_size",
        type=int,
        default=1,
        choices=[1],
        help="number of batches used by the BO algorithm; currently fixed to 1",
    )
    parser.add_argument(
        "--bo_bnb_batch_max_add",
        type=int,
        default=1,
        choices=[1],
        help="number of batches added to the GP by the BO algorithm; currently fixed to 1",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--problem",
        type=str,
        default="Periodic",
        choices=[
            "QuadraticShift",
            "Periodic",
            "Michalewicz",
            "Branin",
            "Hartmann",
            "HartmannLike",
            "Shekel",
            "SparseActive",
        ],
        help="black-box objective",
    )
    parser.add_argument(
        "--optmode",
        type=int,
        default=5,
        help="LCB convex relaxation strategy",
    )
    parser.add_argument(
        "--mpimode",
        action=argparse.BooleanOptionalAction,
        type=bool,
        default=False,
        help="enable MPI parallelism and use MPI_COMM_WORLD.Get_size()-1 workers",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="worker count for non-MPI mode; zero leaves executor unset",
    )
    parser.add_argument(
        "--bnb_warmstart",
        action=argparse.BooleanOptionalAction,
        type=bool,
        default=False,
        help="use a partition of BnB node from previous iteration to initialize BnB search",
    )
    parser.add_argument(
        "--bnb_warmstart_nodes",
        type=int,
        default=1,
        help="max number of BnB nodes the warmstart partition should have",
    )
    parser.add_argument(
        "--diagnostics",
        action=argparse.BooleanOptionalAction,
        type=bool,
        default=False,
        help="build and print diagnostics inside the BnB solver",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=3.0,
        help="variance multiplier for the LCB acquisition function",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs"),
        help="root directory for per-run output directories",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="optional explicit name for the run directory",
    )
    parser.add_argument(
        "--aggregate-csv",
        type=Path,
        default=None,
        help="optional sweep-level CSV to append one summary row per run",
    )
    return parser


def normalize_array(value):
    array = np.asarray(value)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def json_dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(data), handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_csv_row(path, row):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "status", "run_name", "run_dir", "problem", "nx", "gp_kernel",
        "beta", "mode", "seed", "boiter", "nsamples", "bo_batch_size",
        "bo_bnb_batch_max_add", "bnbmaxiter", "bnbtol", "relbnbtol",
        "bnbmaxtime", "elapsed_seconds", "total_history_points",
        "initial_best_objective", "final_best_objective",
        "gp_initial_rmse", "gp_final_rmse",
        "gp_initial_calibration_error", "gp_final_calibration_error",
        # New summary fields. Rich per-iteration data remain in run.json.
        "gp_initial_optimal_theta", "gp_initial_sigma2",
        "selected_gp_mean", "selected_gp_std", "selected_lcb_value",
        "bo_optimize_elapsed_seconds", "acquisition_solver_elapsed_seconds",
        "bnb_total_branches", "bnb_final_lower_bound", "bnb_final_upper_bound",
        "bnb_final_abs_gap", "bnb_termination_status",
        "error_type", "error_message",
    ]
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            old_header = reader.fieldnames or []
            if old_header != fieldnames:
                # Retain existing experimental results when extending an old CSV schema.
                old_rows = list(reader)
                fieldnames.extend(key for key in old_header if key not in fieldnames)
                temp_path = path.with_name(path.name + ".tmp")
                with temp_path.open("w", encoding="utf-8", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(old_rows)
                temp_path.replace(path)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        csv_row = {}
        for key in fieldnames:
            value = row.get(key, "")
            value = to_jsonable(value)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, sort_keys=True)
            csv_row[key] = value
        writer.writerow(csv_row)


def format_beta(beta):
    """Filename-safe float; hash in derive_run_name prevents precision collisions."""
    return f"{beta:.10g}".replace("-", "m").replace("+", "").replace(".", "p")


def derive_run_name(args):
    """Human-readable run name plus deterministic fingerprint of all run settings.

    The hash prevents collisions when options not displayed in the short name
    (e.g. optimization mode, warm starting, parallelism) differ.
    """
    mode = "bnb" if args.bnb else "multistart"
    config = {
        key: value for key, value in vars(args).items()
        if key not in {"output_root", "aggregate_csv", "run_name"}
    }
    payload = json.dumps(to_jsonable(config), sort_keys=True, allow_nan=False)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    fixed_dim_problems = {"Branin", "Hartmann", "HartmannLike", "Shekel", "SparseActive"}
    dim_tag = "" if args.problem in fixed_dim_problems else f"d{args.nx}_"
    return (
        f"{args.problem}_{dim_tag}n{args.nsamples}_it{args.boiter}_"
        f"{args.gp_kernel}_b{format_beta(args.beta)}_{mode}_s{args.seed}_"
        f"ret{args.nretraingp}_bx{args.bnbmaxiter}_{fingerprint}"
    )


def create_run_dir(output_root, run_name):
    """Never overwrite existing results; give exact-configuration reruns a suffix."""
    for repeat in range(10000):
        suffix = "" if repeat == 0 else f"_repeat-{repeat:03d}"
        run_dir = output_root / f"{run_name}{suffix}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue
    raise FileExistsError(f"Too many runs named {run_name!r} under {output_root}")


def build_problem(problem_name, nx):
    if problem_name == "QuadraticShift":
        return QuadraticShift(ndim=nx, c=0.5 * np.ones(nx))
    if problem_name == "Periodic":
        return PeriodicObjective(ndim=nx)
    if problem_name == "Michalewicz":
        return MichalewiczObjective(ndim=nx)
    if problem_name == "Branin":
        return BraninProblem()
    if problem_name == "HartmannLike":
        return HartmannLikeProblem()
    if problem_name == "Shekel":
        return ShekelProblem()
    if problem_name == "SparseActive":
        return SparseActiveProblem()
    return HartmannProblem()


def gp_kernel_config(gp_kernel):
    corr = "pow_exp"
    pow_exp_power = 2.0
    if gp_kernel == "matern12":
        pow_exp_power = 1.0
    elif gp_kernel in {"matern32", "matern52"}:
        corr = gp_kernel
    return corr, pow_exp_power


def build_gp_model(problem, nx, gp_kernel):
    theta = 1.0
    fix_theta = False
    theta_bounds = [0.05, 5.0]
    corr, pow_exp_power = gp_kernel_config(gp_kernel)
    return smtKRG(
        theta,
        problem.xlimits,
        nx,
        corr=corr,
        pow_exp_power=pow_exp_power,
        eval_noise=False,
        fix_theta=fix_theta,
        theta_bounds=theta_bounds,
        hyper_opt="Cobyla",
        nugget=1e-12,
    )


def extract_gp_hyperparameters(gp_model):
    """Record *fitted* SMT Kriging parameters, not merely initial theta0.

    The existing HiOp driver accesses gp_model.surrogatesmt.optimal_theta.
    SMT also commonly stores the fitted variance in optimal_par['sigma2'].
    Save missing fields as None rather than assuming another wrapper API.
    """
    surrogate = getattr(gp_model, "surrogatesmt", None)
    params = {
        "source": "gp_model.surrogatesmt" if surrogate is not None else None,
        "optimal_theta": None,
        "sigma2": None,
        "trend_beta": None,
        "available": surrogate is not None,
    }
    if surrogate is None:
        return params

    theta = getattr(surrogate, "optimal_theta", None)
    if theta is not None:
        params["optimal_theta"] = to_jsonable(theta)

    optimal_par = getattr(surrogate, "optimal_par", None)
    if isinstance(optimal_par, dict):
        for name, target in (("sigma2", "sigma2"), ("beta", "trend_beta")):
            if name in optimal_par:
                params[target] = to_jsonable(optimal_par[name])

    # Keep the definition of theta and the variance model traceable.
    options = getattr(surrogate, "options", None)
    if options is not None:
        subset = {}
        for name in ("corr", "pow_exp_power", "theta0", "theta_bounds",
                     "hyper_opt", "nugget", "eval_noise", "noise0"):
            try:
                value = options[name]
            except (KeyError, TypeError, AttributeError):
                continue
            subset[name] = to_jsonable(value)
        params["smt_options"] = subset
    return params


def optional_scalar_properties(obj):
    """Capture named, scalar solver diagnostics without guessing semantics."""
    if obj is None:
        return {}
    names = (
        "best_lower_bound", "best_upper_bound", "global_lower_bound",
        "global_upper_bound", "lower_bound", "upper_bound", "best_lb",
        "best_ub", "global_lb", "global_ub", "lb", "ub", "LB", "UB",
        "abs_gap", "rel_gap", "absolute_gap", "relative_gap", "gap",
        "status", "termination_status", "termination_reason", "success",
        "num_branches", "num_nodes", "nodes_processed", "nodes_explored",
        "num_iter", "niter", "iterations", "elapsed_seconds",
        "elapsed_time", "solve_time", "acquisition_solver_elapsed_seconds",
    )
    values = {}
    for name in names:
        try:
            value = getattr(obj, name)
        except Exception:
            # Solver properties may be unavailable or require initialization.
            continue
        if callable(value) or value is None:
            continue
        if isinstance(value, (str, bool, int, float, np.generic)):
            values[name] = to_jsonable(value)
    return values


@contextmanager
def capture_bnb_solver_calls(enabled):
    """Time BnBAlgorithm.optimize if this entry point is used by BOAlgorithm.

    This does not modify BnB logic or require undocumented return formats.
    Per-call bound/status fields are copied only when the instance exposes them.
    """
    calls = []
    original = getattr(BnBAlgorithm, "optimize", None) if enabled and BnBAlgorithm else None
    if not callable(original):
        yield calls
        return

    def instrumented_optimize(self, *method_args, **method_kwargs):
        start = time.perf_counter()
        result = None
        failure = None
        try:
            result = original(self, *method_args, **method_kwargs)
            return result
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.perf_counter() - start
            call = {
                "elapsed_seconds": float(elapsed),
                "instance_fields": optional_scalar_properties(self),
                "return_fields": optional_scalar_properties(result),
                "error": failure,
            }
            if isinstance(result, dict):
                call["return_fields"].update(optional_scalar_properties_from_mapping(result))
            calls.append(call)

    try:
        BnBAlgorithm.optimize = instrumented_optimize
    except (AttributeError, TypeError):
        yield calls
        return
    try:
        yield calls
    finally:
        BnBAlgorithm.optimize = original


def optional_scalar_properties_from_mapping(mapping):
    """Keep scalar values from a returned results mapping, preserving names."""
    if not isinstance(mapping, dict):
        return {}
    accepted = {
        "lower_bound", "upper_bound", "best_lower_bound", "best_upper_bound",
        "lb", "ub", "gap", "abs_gap", "rel_gap", "relative_gap",
        "termination_status", "status", "success", "num_branches",
        "num_nodes", "nodes_processed", "elapsed_seconds", "elapsed_time",
    }
    return {
        key: to_jsonable(value)
        for key, value in mapping.items()
        if key in accepted and isinstance(value, (str, bool, int, float, np.generic))
    }


def first_available(mapping, *names):
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def collect_acquisition_solver_diagnostics(bo, args, bnb_calls, bo_elapsed_seconds):
    """Expose actual available HiOpBBpy statistics and their provenance."""
    bo_fields = optional_scalar_properties(bo)
    branch_hist = getattr(bo, "bnb_num_branch_hist", None) if args.bnb else None
    branch_hist = to_jsonable(branch_hist) if branch_hist is not None else None
    if isinstance(branch_hist, list) and not branch_hist:
        branch_hist = None

    last_call = bnb_calls[-1] if bnb_calls else {}
    solver_fields = {**last_call.get("instance_fields", {}),
                     **last_call.get("return_fields", {})}
    for key, value in bo_fields.items():
        solver_fields.setdefault(key, value)
    lower = first_available(
        solver_fields, "best_lower_bound", "global_lower_bound",
        "lower_bound", "best_lb", "global_lb", "lb", "LB",
    )
    upper = first_available(
        solver_fields, "best_upper_bound", "global_upper_bound",
        "upper_bound", "best_ub", "global_ub", "ub", "UB",
    )
    gap = first_available(solver_fields, "abs_gap", "absolute_gap", "gap")
    if gap is None and isinstance(lower, (float, int)) and isinstance(upper, (float, int)):
        gap = float(upper - lower) if upper >= lower else None
    status = first_available(solver_fields, "termination_status", "termination_reason", "status")
    branches = first_available(solver_fields, "num_branches", "nodes_processed", "num_nodes")
    branches_source = "solver_exposed_field" if branches is not None else None
    if branches is None and isinstance(branch_hist, list) and branch_hist:
        if all(isinstance(v, (float, int)) for v in branch_hist):
            # The BO history stores a branch count for each acquisition solve.
            branches = sum(branch_hist)
            branches_source = "sum_of_bo_bnb_num_branch_hist"

    solver_time = sum(call["elapsed_seconds"] for call in bnb_calls) if bnb_calls else None
    timing_source = "BnBAlgorithm.optimize instrumentation" if bnb_calls else None
    if solver_time is None:
        solver_time = first_available(
            bo_fields, "acquisition_solver_elapsed_seconds", "solve_time"
        )
        if solver_time is not None:
            timing_source = "BOAlgorithm exposed field"

    return {
        "mode": "bnb" if args.bnb else "multistart",
        "bo_optimize_elapsed_seconds": float(bo_elapsed_seconds),
        "acquisition_solver_elapsed_seconds": solver_time,
        "acquisition_timing_source": timing_source,
        "bnb_solver_calls": bnb_calls if args.bnb else [],
        "bnb_num_branch_hist": branch_hist,
        "bnb_final_lower_bound": lower if args.bnb else None,
        "bnb_final_upper_bound": upper if args.bnb else None,
        "bnb_final_abs_gap": gap if args.bnb else None,
        "bnb_termination_status": status if args.bnb else None,
        "bnb_total_branches": branches if args.bnb else None,
        "bnb_total_branches_source": branches_source if args.bnb else None,
        "bo_exposed_fields": bo_fields,
        "availability_note": (
            "Acquisition-only time and BnB bounds/status are null when the installed "
            "HiOpBBpy implementation does not expose these quantities. "
            "bo_optimize_elapsed_seconds includes acquisition and objective evaluation."
        ),
    }


def build_executor(args):
    executor = None
    worker_count = None
    if args.mpimode:
        if args.num_workers > 0:
            raise ValueError("option --num_workers should not be used or should be zero with --mpimode")
        from mpi4py import MPI
        from mpi4py.futures import MPIPoolExecutor

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if rank != 0:
            MPIPoolExecutor()
            sys.exit(0)
        executor = MPIPoolExecutor()
        worker_count = max(comm.Get_size() - 1, 0)
    else:
        from concurrent.futures import ProcessPoolExecutor

        if args.num_workers > 0:
            executor = ProcessPoolExecutor(max_workers=args.num_workers)
            worker_count = args.num_workers

        try:
            from mpi4py import MPI

            if MPI.COMM_WORLD.Get_size() > 1:
                raise ValueError(
                    "Multiple MPI ranks detected without option --mpimode being specified."
                )
        except ValueError:
            raise
        except Exception:
            pass
    return executor, worker_count


def compute_gp_metrics(problem, gp_model, n_test, seed, batch_size):
    if n_test < 1 or batch_size < 1:
        raise ValueError("n_test and batch_size must be positive")

    ndim = problem.ndim
    sampler = qmc.LatinHypercube(d=ndim, seed=seed)
    x_unit = sampler.random(n=n_test)
    lower = np.asarray(problem.xlimits[:, 0], dtype=float)
    upper = np.asarray(problem.xlimits[:, 1], dtype=float)
    x_test = lower + (upper - lower) * x_unit

    y_true = np.empty(n_test)
    mu = np.empty(n_test)
    var = np.empty(n_test)

    for start in range(0, n_test, batch_size):
        stop = min(start + batch_size, n_test)
        x_batch = x_test[start:stop]
        y_true[start:stop] = problem.evaluate(x_batch).reshape(-1)
        mu[start:stop] = gp_model.mean(x_batch).reshape(-1)
        var[start:stop] = gp_model.variance(x_batch).reshape(-1)

    if not np.all(np.isfinite(y_true)):
        raise RuntimeError("Nonfinite objective values")
    if not np.all(np.isfinite(mu)):
        raise RuntimeError("Nonfinite GP mean predictions")
    if not np.all(np.isfinite(var)):
        raise RuntimeError("Nonfinite GP predictive variances")

    var_tol = 1e-12 * max(1.0, np.max(np.abs(var)))
    if np.any(var < -var_tol):
        raise RuntimeError("Significantly negative GP predictive variance")

    sigma = np.sqrt(np.maximum(var, 0.0))
    error = y_true - mu
    abs_error = np.abs(error)

    rmse = np.sqrt(np.mean(error**2))
    mae = np.mean(abs_error)
    max_error = np.max(abs_error)

    ss_res = np.sum(error**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan

    sigma_floor = 1e-12 * max(1.0, float(np.std(y_true)))
    sigma_safe = np.maximum(sigma, sigma_floor)
    z = error / sigma_safe
    abs_z = np.abs(z)

    coverage_68 = np.mean(abs_error <= sigma)
    coverage_95 = np.mean(abs_error <= 1.96 * sigma)
    coverage_99 = np.mean(abs_error <= 2.576 * sigma)

    nominal_coverage = np.linspace(0.05, 0.99, 50)
    empirical_coverage = np.array(
        [np.mean(abs_error <= norm.ppf((1.0 + c) / 2.0) * sigma) for c in nominal_coverage]
    )
    calibration_error = np.mean(np.abs(empirical_coverage - nominal_coverage))

    threshold = np.quantile(y_true, 0.10)
    promising = y_true <= threshold

    return {
        "n_test": int(n_test),
        "rmse": float(rmse),
        "mae": float(mae),
        "max_abs_error": float(max_error),
        "r2": float(r2),
        "mean_sigma": float(np.mean(sigma)),
        "median_sigma": float(np.median(sigma)),
        "min_sigma": float(np.min(sigma)),
        "max_sigma": float(np.max(sigma)),
        "coverage_68": float(coverage_68),
        "coverage_95": float(coverage_95),
        "coverage_99": float(coverage_99),
        "calibration_error": float(calibration_error),
        "mean_z": float(np.mean(z)),
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "max_abs_z": float(np.max(abs_z)),
        "frac_abs_z_gt_2": float(np.mean(abs_z > 2.0)),
        "frac_abs_z_gt_3": float(np.mean(abs_z > 3.0)),
        "promising_threshold": float(threshold),
        "promising_count": int(np.sum(promising)),
        "promising_rmse": float(np.sqrt(np.mean(error[promising] ** 2))),
        "promising_coverage_95": float(np.mean(abs_error[promising] <= 1.96 * sigma[promising])),
        "promising_mean_sigma": float(np.mean(sigma[promising])),
    }


def build_bnb_solver_options(args, executor, problem, run_dir):
    min_diameter = 0.001
    if problem.name == "Michalewicz":
        min_diameter *= np.pi
    return {
        "epsilon_prune": 1.0e-12,
        "abs_tol": args.bnbtol,
        "rel_tol": args.relbnbtol,
        "epsilon_diam": args.bnbtol / 100.0,
        "max_iter": args.bnbmaxiter,
        "max_bnbtime": args.bnbmaxtime,
        "pure_BBS": True,
        "synchronous": False,
        "save_data": False,
        "save_data_dir": str(run_dir),
        "acqf_ub_solver": "IPOPT",
        "min_diameter": min_diameter,
        "opt_mode": args.optmode,
        "random_seed": args.seed,
        "bnb_warmstart": args.bnb_warmstart,
        "bnb_warmstart_nodes": args.bnb_warmstart_nodes,
        "diagnostics": args.diagnostics,
        "node_evaluator": MPIEvaluator(
            function_mode=False,
            executor=executor,
            task_name="BO_BNB_NODE",
            profiling=False,
        ),
    }


def build_bo_options(args, executor, problem, run_dir):
    options = {
        "acquisition_type": "LCB",
        "LCB_beta": args.beta,
        "bo_maxiter": args.boiter,
        "bnb_batch_max_add": args.bo_bnb_batch_max_add,
        "batch_size": args.bo_batch_size,
        "opt_solver": "SLSQP",
        "bnb_warmstart": args.bnb_warmstart,
        "nretraingp": args.nretraingp,
        "bnb_affordable_lcb_transfer": False,
        "executor": executor,
        "obj_evaluator": MPIEvaluator(
            function_mode=True,
            executor=executor,
            task_name="BO_OBJ",
            profiling=False,
        ),
    }
    if args.bnb:
        options["opt_solver"] = "BnB"
        options["solver_options"] = build_bnb_solver_options(args, executor, problem, run_dir)
        options["bnb_batch_method"] = "conditional_variance"
        options["bnb_batch_options"] = {
            "delta": 0.25,
            "noise_variance": 0.0,
            "duplicate_tol": 1.0e-2,
            "variance_rtol": 1.0e-2,
            "exclude_training": False,
            "require_full": False,
        }
        options["opt_evaluator"] = MPIEvaluator(
            function_mode=True,
            executor=executor,
            task_name="BO_OPT",
            profiling=False,
        )
    else:
        options["opt_evaluator"] = MPIEvaluator(
            function_mode=False,
            executor=executor,
            task_name="BO_OPT",
            profiling=False,
        )
    return options


def collect_bo_history(bo):
    history = {
        "x_history": [],
        "y_history": [],
        "best_y_nobj_eval_pairs": [],
        "pre_update_selected_acqf_values": [],
    }

    if hasattr(bo, "getOptimizationHistory"):
        raw_history = bo.getOptimizationHistory()
        if raw_history:
            x_history = np.asarray(raw_history[0])
            if x_history.size > 0:
                history["x_history"] = normalize_array(x_history)
        if len(raw_history) > 1:
            y_history = np.asarray(raw_history[1])
            if y_history.size > 0:
                history["y_history"] = normalize_array(y_history)

    best_pairs = getattr(bo, "best_y_nobj_eval_pairs", None)
    if best_pairs is not None:
        best_pairs = np.asarray(best_pairs)
        if best_pairs.size > 0:
            history["best_y_nobj_eval_pairs"] = normalize_array(best_pairs)

    return history


def reconstruct_selected_point_diagnostics(args, problem, x_train, y_train, history,
                                           initial_gp_snapshot=None):
    """Reconstruct pre-update GP quantities at every selected BO point.

    If an initial GP snapshot is available, the first BO point is evaluated
    against the exact fitted initial GP, before BO updated it. Later BO points
    use reconstructed models: their hyperparameters can differ from the BO
    training schedule when nretraingp > 1.
    """
    x_history = np.asarray(history.get("x_history", []), dtype=float)
    if x_history.size == 0:
        return []
    x_history = np.atleast_2d(x_history)

    y_history = np.asarray(history.get("y_history", []), dtype=float)
    if y_history.size > 0:
        y_history = y_history.reshape(-1, 1)
    else:
        y_history = np.asarray(problem.evaluate(x_history), dtype=float).reshape(-1, 1)

    x_train = np.atleast_2d(np.asarray(x_train, dtype=float))
    y_train = np.asarray(y_train, dtype=float).reshape(-1, 1)
    details = []
    for bo_iteration in range(1, min(args.boiter, x_history.shape[0]) + 1):
        prefix = bo_iteration - 1
        if prefix:
            x_step = np.concatenate((x_train, x_history[:prefix]), axis=0)
            y_step = np.concatenate((y_train, y_history[:prefix]), axis=0)
        else:
            x_step, y_step = x_train, y_train

        if prefix == 0 and initial_gp_snapshot is not None:
            # The exact GP fitted before bo.optimize(), not a new hyperparameter fit.
            gp_step = initial_gp_snapshot
            gp_source = "initial_gp_snapshot_before_bo"
        else:
            gp_step = build_gp_model(problem, problem.ndim, args.gp_kernel)
            gp_step.train(x_step, y_step)
            gp_source = "reconstructed_pre_update_GP_from_history"
        selected_x = np.atleast_2d(x_history[prefix])
        mean = float(np.asarray(gp_step.mean(selected_x)).reshape(-1)[0])
        variance = float(np.asarray(gp_step.variance(selected_x)).reshape(-1)[0])
        if variance < -1e-10 * max(1.0, abs(variance)):
            raise ValueError("Negative GP variance at selected point")
        variance = max(0.0, variance)
        std = math.sqrt(variance)
        acqf = LCBacquisition(gp_step, beta=args.beta)
        selected_lcb = float(np.asarray(acqf.evaluate(selected_x)).reshape(-1)[0])
        lcb_from_moments = mean - args.beta * std
        details.append({
            "bo_iteration": bo_iteration,
            "x": selected_x.reshape(-1).tolist(),
            "y": float(y_history[prefix, 0]),
            "gp_mean": mean,
            "gp_variance": variance,
            "gp_std": std,
            "lcb_value": selected_lcb,
            "lcb_from_mean_std": lcb_from_moments,
            "lcb_formula_difference": selected_lcb - lcb_from_moments,
            "gp_hyperparameters": extract_gp_hyperparameters(gp_step),
            "source": gp_source,
            "note": (
                "This was captured from the initial fitted GP before BO."
                if gp_source == "initial_gp_snapshot_before_bo" else
                "GP hyperparameters refitted for this diagnostic. For multi-step "
                "runs with deferred GP retraining, this may not equal the BO model."
            ),
        })
    return details


def reconstruct_gp_snapshots(args, problem, x_train, y_train, history):
    checkpoints = []

    gp_model = build_gp_model(problem, problem.ndim, args.gp_kernel)
    gp_model.train(x_train, y_train)
    checkpoints.append({
        "stage": "initial",
        "bo_iteration": 0,
        "train_size": int(x_train.shape[0]),
        "hyperparameters": extract_gp_hyperparameters(gp_model),
        "hyperparameters_source": "refitted_for_diagnostics",
        "metrics": compute_gp_metrics(
            problem, gp_model,
            n_test=GP_TEST_POINTS_DEFAULT,
            seed=args.seed + 100000,
            batch_size=GP_TEST_BATCH_SIZE_DEFAULT,
        ),
    })

    x_history = np.asarray(history.get("x_history", []))
    if x_history.size == 0:
        return checkpoints
    x_history = normalize_array(x_history)

    y_history = np.asarray(history.get("y_history", []))
    if y_history.size > 0:
        y_history = normalize_array(y_history)
    else:
        y_history = normalize_array(problem.evaluate(x_history))

    points_per_iteration = max(int(args.bo_bnb_batch_max_add), 1)
    previous_prefix = 0
    for bo_iteration in range(1, args.boiter + 1):
        prefix = min(x_history.shape[0], bo_iteration * points_per_iteration)
        if prefix <= previous_prefix:
            break
        x_train_step = np.concatenate((x_train, x_history[:prefix]), axis=0)
        y_train_step = np.concatenate((y_train, y_history[:prefix]), axis=0)
        gp_model_step = build_gp_model(problem, problem.ndim, args.gp_kernel)
        gp_model_step.train(x_train_step, y_train_step)
        checkpoints.append({
            "stage": "post_bo_iteration",
            "bo_iteration": bo_iteration,
            "train_size": int(x_train_step.shape[0]),
            "hyperparameters": extract_gp_hyperparameters(gp_model_step),
            "hyperparameters_source": "refitted_for_diagnostics",
            "metrics": compute_gp_metrics(
                problem, gp_model_step,
                n_test=GP_TEST_POINTS_DEFAULT,
                seed=args.seed + 100000 + bo_iteration,
                batch_size=GP_TEST_BATCH_SIZE_DEFAULT,
            ),
        })
        previous_prefix = prefix
    return checkpoints


def summary_from_history(args, problem, x_train, y_train, history, checkpoints, elapsed_seconds,
                         initial_hyperparameters, solver_diagnostics):
    best_pairs = np.asarray(history.get("best_y_nobj_eval_pairs", []))
    if best_pairs.size > 0:
        best_pairs = normalize_array(best_pairs)
        final_best_objective = float(best_pairs[-1, -1])
    else:
        final_best_objective = float(np.min(y_train))

    initial_best_objective = float(np.min(y_train))
    final_checkpoint = checkpoints[-1]["metrics"] if checkpoints else {}
    initial_checkpoint = checkpoints[0]["metrics"] if checkpoints else {}
    x_history = np.asarray(history.get("x_history", []))
    total_history_points = int(x_history.shape[0]) if x_history.size > 0 else 0

    return {
        "status": "success",
        "problem": problem.name,
        "nx": int(problem.ndim),
        "mode": "bnb" if args.bnb else "multistart",
        "seed": int(args.seed),
        "beta": float(args.beta),
        "elapsed_seconds": float(elapsed_seconds),
        "initial_best_objective": initial_best_objective,
        "final_best_objective": final_best_objective,
        "total_history_points": total_history_points,
        "gp_initial_rmse": initial_checkpoint.get("rmse"),
        "gp_final_rmse": final_checkpoint.get("rmse"),
        "gp_initial_calibration_error": initial_checkpoint.get("calibration_error"),
        "gp_final_calibration_error": final_checkpoint.get("calibration_error"),
        "gp_initial_optimal_theta": initial_hyperparameters.get("optimal_theta"),
        "gp_initial_sigma2": initial_hyperparameters.get("sigma2"),
        "selected_gp_mean": (history["selected_point_diagnostics"][0]["gp_mean"]
                             if history.get("selected_point_diagnostics") else None),
        "selected_gp_std": (history["selected_point_diagnostics"][0]["gp_std"]
                            if history.get("selected_point_diagnostics") else None),
        "selected_lcb_value": (history["selected_point_diagnostics"][0]["lcb_value"]
                               if history.get("selected_point_diagnostics") else None),
        "bo_optimize_elapsed_seconds": solver_diagnostics["bo_optimize_elapsed_seconds"],
        "acquisition_solver_elapsed_seconds": solver_diagnostics["acquisition_solver_elapsed_seconds"],
        "bnb_total_branches": solver_diagnostics["bnb_total_branches"],
        "bnb_final_lower_bound": solver_diagnostics["bnb_final_lower_bound"],
        "bnb_final_upper_bound": solver_diagnostics["bnb_final_upper_bound"],
        "bnb_final_abs_gap": solver_diagnostics["bnb_final_abs_gap"],
        "bnb_termination_status": solver_diagnostics["bnb_termination_status"],
    }


def build_run_record(args, run_name, run_dir, worker_count):
    return {
        "status": "running",
        "run_name": run_name,
        "run_dir": str(run_dir),
        "started_at": datetime.now().isoformat(),
        "config": vars(args).copy(),
        "environment": {
            "cwd": os.getcwd(),
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "python_executable": sys.executable,
            "argv": sys.argv,
            "mpimode": bool(args.mpimode),
            "requested_num_workers": int(args.num_workers),
            "effective_worker_count": worker_count,
        },
        "artifacts": {},
        "bo_history": {},
        "gp_checkpoints": [],
        "gp_initial_hyperparameters": {},
        "acquisition_solver_diagnostics": {},
        "summary": {},
        "warnings": [],
    }


def print_startup_summary(args, run_dir):
    mode = "BnB" if args.bnb else "multistart"
    print("========================================")
    print("Structured BO run")
    print("========================================")
    print(f"Problem:              {args.problem}")
    print(f"Kernel:               {args.gp_kernel}")
    print(f"Beta:                 {args.beta}")
    print(f"Mode:                 {mode}")
    print(f"Seed:                 {args.seed}")
    print(f"BO iterations:        {args.boiter}")
    print(f"Initial samples:      {args.nsamples}")
    print(f"Run directory:        {run_dir}")
    print("========================================")


def write_legacy_best_pairs(run_dir, history):
    best_pairs = np.asarray(history.get("best_y_nobj_eval_pairs", []))
    if best_pairs.size == 0:
        return None
    output_path = run_dir / "besty_vs_nobj_evals.dat"
    np.savetxt(output_path, normalize_array(best_pairs))
    return output_path


def main():
    args = build_parser().parse_args()
    if args.bo_batch_size != 1 or args.bo_bnb_batch_max_add != 1:
        raise ValueError("This driver currently supports only bo_batch_size=1 and bo_bnb_batch_max_add=1")

    random.seed(args.seed)
    np.random.seed(args.seed)

    run_name = args.run_name or derive_run_name(args)
    run_dir = create_run_dir(args.output_root, run_name)
    run_name = run_dir.name
    executor = None
    run_record = None
    aggregate_row = {
        "status": "failed",
        "run_name": run_name,
        "run_dir": str(run_dir),
        "problem": args.problem,
        "nx": "",
        "gp_kernel": args.gp_kernel,
        "beta": args.beta,
        "mode": "bnb" if args.bnb else "multistart",
        "seed": args.seed,
        "boiter": args.boiter,
        "nsamples": args.nsamples,
        "bo_batch_size": args.bo_batch_size,
        "bo_bnb_batch_max_add": args.bo_bnb_batch_max_add,
        "bnbmaxiter": args.bnbmaxiter,
        "bnbtol": args.bnbtol,
        "relbnbtol": args.relbnbtol,
        "bnbmaxtime": args.bnbmaxtime,
        "elapsed_seconds": "",
        "total_history_points": "",
        "initial_best_objective": "",
        "final_best_objective": "",
        "gp_initial_rmse": "",
        "gp_final_rmse": "",
        "gp_initial_calibration_error": "",
        "gp_final_calibration_error": "",
        "error_type": "",
        "error_message": "",
    }

    start_time = time.perf_counter()
    try:
        executor, worker_count = build_executor(args)
        run_record = build_run_record(args, run_name, run_dir, worker_count)
        print_startup_summary(args, run_dir)

        problem = build_problem(args.problem, args.nx)
        args.nx = int(problem.ndim)
        run_record["config"]["nx"] = int(problem.ndim)
        if problem.name in {"Branin", "Hartmann", "HartmannLike", "Shekel", "SparseActive"}:
            run_record["warnings"].append(
                f"Problem {problem.name} overrides --nx with fixed dimension {problem.ndim}."
            )
        problem.set_constraints([])
        problem.set_seed(args.seed)

        x_train = problem.sample(args.nsamples)
        y_train = normalize_array(problem.evaluate(x_train))
        run_record["initial_data"] = {
            "x_train": np.asarray(x_train, dtype=float),
            "y_train": np.asarray(y_train, dtype=float).reshape(-1, 1),
        }

        gp_model = build_gp_model(problem, problem.ndim, args.gp_kernel)
        gp_model.train(x_train, y_train)
        initial_hyperparameters = extract_gp_hyperparameters(gp_model)
        run_record["gp_initial_hyperparameters"] = initial_hyperparameters
        initial_gp_snapshot = None
        try:
            initial_gp_snapshot = copy.deepcopy(gp_model)
        except Exception as exc:
            run_record["warnings"].append(
                f"Could not snapshot the fitted initial GP ({type(exc).__name__}); "
                "selected-point diagnostics will reconstruct it by refitting."
            )

        options = build_bo_options(args, executor, problem, run_dir)
        bo = BOAlgorithm(problem, gp_model, x_train, y_train, options=options)
        with capture_bnb_solver_calls(args.bnb) as bnb_calls:
            bo_start = time.perf_counter()
            bo.optimize()
            bo_elapsed_seconds = time.perf_counter() - bo_start
        elapsed_seconds = time.perf_counter() - start_time
        solver_diagnostics = collect_acquisition_solver_diagnostics(
            bo, args, bnb_calls, bo_elapsed_seconds
        )
        run_record["acquisition_solver_diagnostics"] = solver_diagnostics

        history = collect_bo_history(bo)
        details = reconstruct_selected_point_diagnostics(
            args, problem, x_train, y_train, history,
            initial_gp_snapshot=initial_gp_snapshot,
        )
        history["selected_point_diagnostics"] = details
        # Preserve the existing list format for downstream postprocessors.
        history["pre_update_selected_acqf_values"] = [
            {"bo_iteration": item["bo_iteration"],
             "pre_update_selected_acqf_value": item["lcb_value"]}
            for item in details
        ]
        run_record["bo_history"] = history
        run_record["gp_checkpoints"] = reconstruct_gp_snapshots(args, problem, x_train, y_train, history)
        run_record["summary"] = summary_from_history(
            args,
            problem,
            x_train,
            y_train,
            history,
            run_record["gp_checkpoints"],
            elapsed_seconds,
            initial_hyperparameters,
            solver_diagnostics,
        )
        run_record["problem"] = {
            "name": problem.name,
            "nx": int(problem.ndim),
            "xlimits": np.asarray(problem.xlimits),
        }
        run_record["status"] = "success"

        legacy_path = write_legacy_best_pairs(run_dir, history)
        if legacy_path is not None:
            run_record["artifacts"]["besty_vs_nobj_evals"] = str(legacy_path.relative_to(run_dir))

        aggregate_row.update(run_record["summary"])
        aggregate_row["status"] = "success"
        aggregate_row["problem"] = problem.name
        aggregate_row["nx"] = int(problem.ndim)

        print(f"Elapsed time:         {elapsed_seconds:.6f} seconds")
        print(f"Final best objective: {run_record['summary']['final_best_objective']:.6e}")
        print(f"GP final RMSE:        {run_record['summary']['gp_final_rmse']:.6e}")
    except Exception as exc:
        elapsed_seconds = time.perf_counter() - start_time
        if run_record is not None and "bo" in locals() and "bo_start" in locals():
            failed_bo_seconds = time.perf_counter() - bo_start
            if not run_record.get("acquisition_solver_diagnostics"):
                run_record["acquisition_solver_diagnostics"] = collect_acquisition_solver_diagnostics(
                    bo, args, locals().get("bnb_calls", []), failed_bo_seconds
                )
        if run_record is None:
            run_record = build_run_record(args, run_name, run_dir, None)
        run_record["status"] = "failed"
        run_record["summary"] = {
            "status": "failed",
            "elapsed_seconds": float(elapsed_seconds),
        }
        run_record["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        aggregate_row["elapsed_seconds"] = elapsed_seconds
        aggregate_row["error_type"] = type(exc).__name__
        aggregate_row["error_message"] = str(exc)
        print(f"Run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        if run_record is not None:
            run_record["finished_at"] = datetime.now().isoformat()
            run_record["artifacts"]["run_json"] = "run.json"
            json_dump(run_dir / "run.json", run_record)
        append_csv_row(args.aggregate_csv, aggregate_row)
        if executor is not None:
            executor.shutdown(wait=True)

    return 0 if run_record and run_record.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())