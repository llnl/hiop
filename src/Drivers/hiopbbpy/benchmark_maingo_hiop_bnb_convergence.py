#!/usr/bin/env python3
"""Serial anytime comparison of MAiNGO and HiOpBBpy on ONE FROZEN SMT LCB GP.

This is an independent-checkpoint benchmark: every budget starts a NEW BnB
search. Wall-clock includes each run's solver construction and solve, but
excludes fitting the common GP once at the start. It does NOT stitch all runs
into a single continuous BnB history.

The MAiNGO objective exactly reproduces the frozen SMT ordinary-kriging LCB
(including GLS mean-estimation correction) with native covariance and LCB
intrinsics. It does NOT reproduce MeLOn's original GP training pipeline.

HiOpBBpy is run with exactly one *in-process* executor worker (no MPI or pool);
MAiNGO is invoked serially. For strict single-core experiments, also restrict
CPU affinity (--pin-one-core) and BLAS threads (environment set below).

The central comparison is not root-box LBD alone: it is convergence of the
certified global gap U-L and the actual feasible acquisition value U versus
wall time. Node and pruning counts provide supporting context, but MAiNGO
iterations and HiOp generated child nodes are different units.
"""

# Apply thread limits before NumPy/SciPy and solver imports. Also set these
# variables in the shell to avoid inherited environment surprises.
from __future__ import annotations
import os
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_thread_env] = "1"


import argparse
import csv
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


def _installed_version(pkg):
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "unknown"


def gp_kernel_config(kernel: str) -> tuple[str, float]:
    if kernel == "se":
        return "pow_exp", 2.0
    if kernel == "matern12":
        return "pow_exp", 1.0
    if kernel in ("matern32", "matern52"):
        return kernel, 2.0
    raise ValueError(f"Unsupported kernel: {kernel}")


def make_frozen_problem(ntrain: int, seed: int, kernel: str):
    """Replicate the Branin + smtKRG construction in BnBBoDriverEX_clean.py."""
    from hiopbbpy.problems import BraninProblem
    from hiopbbpy.surrogate_modeling import smtKRG
    from hiopbbpy.opt import LCBacquisition

    random.seed(seed)
    np.random.seed(seed)
    problem = BraninProblem()
    problem.set_constraints([])
    problem.set_seed(seed)
    xtrain = np.asarray(problem.sample(ntrain), dtype=float)
    ytrain = np.asarray(problem.evaluate(xtrain), dtype=float).reshape(-1, 1)
    corr, power = gp_kernel_config(kernel)
    gp = smtKRG(
        1.0, problem.xlimits, problem.ndim,
        corr=corr, pow_exp_power=power, eval_noise=False, fix_theta=False,
        theta_bounds=[0.05, 5.0], hyper_opt="Cobyla", nugget=1e-12,
    )
    gp.train(xtrain, ytrain)
    return problem, gp, xtrain, ytrain, LCBacquisition


class FrozenSMTGP:
    """Immutable coefficients for exactly the SMT ordinary-kriging GP.

    Notation: r(x) is the vector of correlations to training points;
    z(x) = C^{-1} r(x); w = (G.T)^{-1} 1.

      mu(x) = y_mean + y_std * (beta0 + gamma.T r(x))
      var(x) = sigma2 * [1 - z.T z + (w - Q.T z)^2]

    The sigma2 stored by current SMT is in the *physical output units*.
    No second factor of y_std**2 belongs in the variance formula.
    """

    def __init__(self, gp):
        sm = gp.surrogatesmt
        par = sm.optimal_par
        if sm.options["poly"] != "constant":
            raise NotImplementedError("Only constant-regression SMT GP is supported")
        if bool(sm.options["eval_noise"]):
            raise NotImplementedError("This pilot requires eval_noise=False")

        self.xtrain = np.asarray(gp.training_x, float).copy()
        self.xoffset = np.asarray(sm.X_offset, float).reshape(-1).copy()
        self.xscale = np.asarray(sm.X_scale, float).reshape(-1).copy()
        self.theta = np.asarray(sm.optimal_theta, float).reshape(-1).copy()
        self.beta0 = float(np.asarray(par["beta"], float).reshape(-1)[0])
        self.gamma = np.asarray(par["gamma"], float).reshape(-1).copy()
        self.ymean = float(np.asarray(sm.y_mean, float).reshape(-1)[0])
        self.ystd = float(np.asarray(sm.y_std, float).reshape(-1)[0])
        self.sigma2 = float(np.asarray(par["sigma2"], float).reshape(-1)[0])
        self.C = np.asarray(par["C"], float).copy()
        self.Q = np.asarray(par["Q"], float).reshape(-1).copy()
        self.G = float(np.asarray(par["G"], float).reshape(1, 1)[0, 0])
        self.w = 1.0 / self.G
        self.Q_norm = float(np.linalg.norm(self.Q))
        if not np.isclose(self.Q_norm, 1., rtol=1e-8, atol=1e-8):
            raise RuntimeError(
                "Expected an orthonormal constant-regression QR column from SMT; "
                f"found ||Q||={self.Q_norm}. Cannot apply variance cap."
            )
        self.Cinv = solve_triangular(
            self.C, np.eye(self.xtrain.shape[0]), lower=True, check_finite=True,
        )
        # Explicit covariance-inverse representation from paper Eq. (2).
        # R includes the same numerical nugget used by the frozen SMT fit.
        self.Rinv = self.Cinv.T @ self.Cinv
        self.Rinv = 0.5 * (self.Rinv + self.Rinv.T)
        self.ones_Rinv = self.Rinv @ np.ones(self.xtrain.shape[0])
        self.ones_denominator = float(np.sum(self.ones_Rinv))
        if self.ones_denominator <= 0.0:
            raise RuntimeError("Nonpositive GLS mean-estimation denominator")
        self.kernel = str(sm.options["corr"])
        self.power = float(sm.options["pow_exp_power"])
        self.ndim = int(self.xtrain.shape[1])
        self.ntrain = int(self.xtrain.shape[0])
        assert self.theta.size == self.ndim
        assert self.gamma.size == self.Q.size == self.ntrain
        assert self.C.shape == (self.ntrain, self.ntrain)
        if np.any(self.xscale <= 0) or self.sigma2 <= 0:
            raise ValueError("Invalid SMT input scale or process variance")
        if self.kernel == "pow_exp" and self.power not in (1., 2.):
            raise NotImplementedError("Only power-exponential exponents 1 and 2")
        if self.kernel not in ("pow_exp", "squar_exp", "abs_exp", "matern32", "matern52"):
            raise NotImplementedError(f"Kernel {self.kernel} unsupported")

    def numeric_correlation(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        distance = np.abs((points[:, None, :] - self.xtrain[None, :, :]) /
                          self.xscale[None, None, :])
        if self.kernel in ("pow_exp", "squar_exp", "abs_exp"):
            p = (self.power if self.kernel == "pow_exp"
                 else (2.0 if self.kernel == "squar_exp" else 1.0))
            return np.exp(-np.sum(self.theta[None, None, :] * distance**p, axis=2))
        root = math.sqrt(3.0 if self.kernel == "matern32" else 5.0)
        t = root * self.theta[None, None, :] * distance
        pol = 1. + t
        if self.kernel == "matern52":
            pol = pol + t*t/3.
        return np.prod(pol * np.exp(-t), axis=2)

    def numeric_mean_variance(self, points):
        r = self.numeric_correlation(points)
        z = r @ self.Cinv.T
        u = self.w - z @ self.Q
        mean = self.ymean + self.ystd * (self.beta0 + r @ self.gamma)
        var = self.sigma2 * (1. - np.einsum("ij,ij->i", z, z) + u*u)
        return mean, var

    def numeric_mean_variance_model(self, points, posterior="ordinary"):
        """Pointwise posterior with consistent GP formulation."""
        mu, ordinary_var = self.numeric_mean_variance(points)
        if posterior == "ordinary":
            return mu, ordinary_var
        if posterior != "paper":
            raise ValueError(f"Unknown posterior model: {posterior}")
        r = self.numeric_correlation(points)
        quad = np.einsum("ni,ij,nj->n", r, self.Rinv, r, optimize=True)
        var = self.sigma2 * (1.0 - quad)
        return mu, var

    def numeric_lcb(self, points, beta, posterior="ordinary"):
        mean, var = self.numeric_mean_variance_model(points, posterior)
        if np.min(var) < -1e-8 * max(1., self.sigma2):
            raise ArithmeticError(f"Significantly negative GP variance: {np.min(var)}")
        return mean - beta * np.sqrt(np.maximum(0., var))

    def maingo_lcb(self, optvars, mai, beta, *, posterior="ordinary",
                   component="lcb", kernel_form="native",
                   variance_form="paper_expression"):
        """Build a reduced-space model using MAiNGO's GP intrinsic functions.

        For the squared exponential kernel the composition is exactly the
        paper's radial covariance k(d(x,x_i)). For SMT Matern it is a product
        of 1D radial covariances, not the paper's multivariate radial kernel.

        No additional upper bounds are added to GP intermediate expressions.
        Intrinsic sqr() represents nonnegative squared distance and avoids
        spurious negative ranges from interval products dx * dx. This is a
        correction of the expression graph, not a custom GP bound.
        The nonnegative domain on variance is needed for sqrt(variance).
        """
        FFVar = getattr(mai, "FFVar", None)
        def const(value):
            value = float(value)
            return FFVar(value) if FFVar is not None else value
        
        if len(optvars) != self.ndim:
            raise ValueError("MAiNGO dimension mismatch")
        if posterior not in ("ordinary", "paper"):
            raise ValueError(f"Unknown posterior model {posterior}")
        if kernel_form not in ("native", "generic"):
            raise ValueError(f"Unknown covariance expression: {kernel_form}")
        if variance_form not in ("paper_expression", "cholesky"):
            raise ValueError(f"Unknown variance expression: {variance_form}")
        if kernel_form == "generic" and self.kernel not in ("pow_exp", "squar_exp", "abs_exp"):
            raise ValueError("Diagnostic generic kernel currently supports pow-exp only")
        r = []
        for i in range(self.ntrain):
            # Correlations in SMT's normalized x coordinate convention.
            if self.kernel in ("pow_exp", "squar_exp", "abs_exp"):
                power = (self.power if self.kernel == "pow_exp" else
                         (2.0 if self.kernel == "squar_exp" else 1.0))
                if power == 2.0:
                    d = 0.
                    for j in range(self.ndim):
                        dx = (optvars[j] - const(self.xtrain[i,j])) / const(self.xscale[j])
                        # Use the intrinsic square: interval(dx * dx) can
                        # contain negative values when dx spans zero, even
                        # though dx**2 is always nonnegative. Covariance
                        # intrinsics require an argument with range >= 0.
                        d = d + const(2. * self.theta[j]) * mai.sqr(dx)
                    r.append(mai.covar_sqrexp(d) if kernel_form == "native"
                             else mai.exp(-0.5 * d))
                else:
                    # Separable exponential (SMT pow_exp p=1).
                    corr = 1.
                    for j in range(self.ndim):
                        dx = (optvars[j] - const(self.xtrain[i,j])) / const(self.xscale[j])
                        t = const(self.theta[j]) * dx
                        corr = corr * mai.covar_matern_1(mai.sqr(t))
                    r.append(corr)
            else:
                # Unlike the paper's radial Matern, SMT Matern is separable.
                corr = 1.
                for j in range(self.ndim):
                    dx = (optvars[j] - const(self.xtrain[i,j])) / const(self.xscale[j])
                    t = const(self.theta[j]) * dx
                    if self.kernel == "matern32":
                        corr = corr * mai.covar_matern_3(mai.sqr(t))
                    else:
                        corr = corr * mai.covar_matern_5(mai.sqr(t))
                r.append(corr)
        # The fitted constant trend is a frozen parameter. Subtracting it
        # from training outputs gives the paper's zero-mean GP mean equation.
        mu = const(self.ymean) + const(self.ystd) * (
            const(self.beta0) + sum(const(self.gamma[i]) * r[i] for i in range(self.ntrain)))
        if component == "mean":
            return mu

        # Two algebraically equivalent GP variance representations. This is
        # a diagnostic of MAiNGO expression sensitivity, not added tightening.
        if variance_form == "paper_expression":
            # Dense matrix form as written in Schweidtmann et al. Eq. (2).
            inv_r = [sum(const(self.Rinv[i,j]) * r[j] for j in range(self.ntrain))
                     for i in range(self.ntrain)]
            quadratic = sum(r[i] * inv_r[i] for i in range(self.ntrain))
            if posterior == "paper":
                variance = const(self.sigma2) * (1. - quadratic)
            else:
                trend = 1. - sum(const(self.ones_Rinv[i]) * r[i]
                                 for i in range(self.ntrain))
                variance = const(self.sigma2) * (
                    1. - quadratic + mai.sqr(trend) / const(self.ones_denominator))
        else:
            # Correlation matrix R=C C^T with z=C^{-1}r.
            # The polynomial is pointwise identical to the dense form.
            z = [sum(const(self.Cinv[i,j]) * r[j] for j in range(i+1))
                 for i in range(self.ntrain)]
            z2 = sum(mai.sqr(v) for v in z)
            if posterior == "paper":
                variance = const(self.sigma2) * (1. - z2)
            else:
                u = const(self.w) - sum(const(self.Q[i]) * z[i]
                                 for i in range(self.ntrain))
                variance = const(self.sigma2) * (1. - z2 + mai.sqr(u))
        variance = mai.lb_func(variance, 0.)
        std = mai.sqrt(variance)
        if component == "neg_std":
            return -const(beta) * std
        if component != "lcb":
            raise ValueError(f"Invalid component: {component}")
        # Use the native LCB intrinsic documented in MAiNGO, as in paper Sec 4.4.
        return mai.af_lcb(mu, std, float(beta))


def verify_exact_smt(gp, frozen, beta, lower, upper, npoints, seed, posterior):
    """Fail closed on all identity tests; distinguish paper vs ordinary GP."""
    rng = np.random.default_rng(seed + 12345)
    pts = rng.uniform(lower, upper, (npoints, frozen.ndim))
    pts = np.vstack([pts, frozen.xtrain, lower, upper, 0.5 * (lower + upper)])
    ref_mu = np.asarray(gp.mean(pts), float).reshape(-1)
    ref_var = np.asarray(gp.variance(pts), float).reshape(-1)
    ordinary_mu, ordinary_var = frozen.numeric_mean_variance(pts)
    mu_err = float(np.max(np.abs(ref_mu - ordinary_mu)))
    var_err = float(np.max(np.abs(ref_var - ordinary_var)))
    max_mu = max(1., float(np.max(np.abs(ref_mu))))
    max_var = max(1., float(np.max(np.abs(ref_var))))
    tol = 2e-6
    if mu_err > tol*max_mu or var_err > tol*max_var:
        raise RuntimeError(f"SMT reconstruction fails: mean error={mu_err}, variance error={var_err}")
    posterior_mu, posterior_var = frozen.numeric_mean_variance_model(pts, posterior)
    if np.min(posterior_var) < -tol*max(1., frozen.sigma2):
        raise RuntimeError("Severely negative posterior variance")

    class ScalarOps:
        sqrt = staticmethod(math.sqrt)
        sqr = staticmethod(lambda x: x*x)
        covar_sqrexp = staticmethod(lambda t: math.exp(-t/2.))
        covar_matern_1 = staticmethod(lambda t: math.exp(-math.sqrt(max(t, 0.))))
        covar_matern_3 = staticmethod(lambda t: (1.+math.sqrt(3.*max(t,0.))) *
                         math.exp(-math.sqrt(3.*max(t,0.))))
        covar_matern_5 = staticmethod(lambda t: (1.+math.sqrt(5.*max(t,0.)) +
                         5.*max(t,0.)/3.) * math.exp(-math.sqrt(5.*max(t,0.))))
        af_lcb = staticmethod(lambda mu, std, kappa: mu-kappa*std)
        @staticmethod
        def exp(value):
            return math.exp(value)
        @staticmethod
        def lb_func(value, lower):
            if value < lower - 1e-9*max(1., abs(value)):
                raise ArithmeticError(f"Negative symbolic posterior variance: {value}")
            return max(value, lower)  # compensate only for roundoff in scalar test

    eval_points = rng.uniform(lower, upper, (min(64, npoints), frozen.ndim))
    # Validate exact expression used in MAiNGO, with numerical scalar operations.
    lcb_exact = frozen.numeric_lcb(eval_points, beta, posterior)
    expression_errors = {}
    for kernel_form in ("native", "generic") if frozen.kernel in ("pow_exp", "squar_exp", "abs_exp") else ("native",):
        for variance_form in ("paper_expression", "cholesky"):
            lcb_expr = np.asarray([frozen.maingo_lcb(
                pt, ScalarOps, beta, posterior=posterior,
                kernel_form=kernel_form, variance_form=variance_form)
                for pt in eval_points], float)
            expression_errors[f"{kernel_form}:{variance_form}"] = float(
                np.max(np.abs(lcb_expr - lcb_exact)))
    expr_err = max(expression_errors.values())
    if expr_err > tol*max(1., float(np.max(np.abs(lcb_exact)))):
        raise RuntimeError(f"MAiNGO symbolic equation inconsistent with frozen GP: {expr_err}")
    # Independently verify paper variance and ordinary-kriging correction.
    r = frozen.numeric_correlation(pts)
    quadratic = np.einsum('ni,ij,nj->n', r, frozen.Rinv, r, optimize=True)
    known_var = frozen.sigma2 * (1. - quadratic)
    correction = frozen.sigma2 * (1. - r@frozen.ones_Rinv)**2 / frozen.ones_denominator
    ordinary_check = known_var + correction
    matrix_err = float(np.max(np.abs(ordinary_var - ordinary_check)))
    if matrix_err > tol*max_var:
        raise RuntimeError(f"SMT variance matrix identity fails: {matrix_err}")
    return {
        "posterior": posterior,
        "validation_points": int(len(pts)),
        "smt_mean_error": mu_err,
        "smt_ordinary_variance_error": var_err,
        "ordinary_variance_matrix_identity_error": matrix_err,
        "maingo_scalar_expression_LCB_error": expr_err,
        "maingo_scalar_expression_errors_by_representation": expression_errors,
        "ordinary_vs_paper_max_variance_difference": float(np.max(correction)),
        "note": ("This posterior is identical to SMT's ordinary kriging" if
                 posterior == "ordinary" else
                 "This predictive variance differs from SMT's ordinary-kriging variance"),
    }

from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from typing import Optional


class InlineSerialExecutor(Executor):
    """One CPU execution stream, no background pool or MPI rank.

    HiOpBBpy's EvaluationManager needs an executor with submit() returning a
    Future. We evaluate immediately and return an already-completed Future.
    This differs from the production asynchronous process-pool deployment but
    ensures one process/worker for the serial comparison.
    """
    _max_workers = 1

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


def parse_budgets(raw, *, min_budget):
    try:
        values = [int(part.strip()) for part in raw.split(",")]
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid comma-separated iteration budgets: {raw!r}") from exc
    if not values or any(v < min_budget for v in values):
        raise ValueError(f"Iteration budgets must be >= {min_budget}: {raw!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"Repeated iteration budget in {raw!r}")
    return sorted(values)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Compare serial BnB convergence of MAiNGO and HiOpBBpy on one frozen SMT LCB",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--kernel", choices=["se", "matern12", "matern32", "matern52"], default="se")
    p.add_argument("--ack-separable-matern", action="store_true",
                   help="Acknowledge SMT Matérn is dimensionwise separable rather than radial as in the paper")
    p.add_argument("--ntrain", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float, default=3.0,
                   help="Coefficient on GP standard deviation in LCB: mu - beta*sigma")
    p.add_argument("--solvers", choices=["both", "hiop", "maingo"], default="both")
    p.add_argument("--hiop-budgets", type=str, default="0,2,10,50,200,1000",
                   help="Generated CHILD nodes allowed in HiOp; 0 gives just root")
    p.add_argument("--maingo-budgets", type=str, default="1,2,5,20,100,500,2000",
                   help="Visited BnB nodes allowed in MAiNGO")
    p.add_argument("--max-seconds", type=int, default=120,
                   help="Maximum wall seconds PER independently restarted run")
    p.add_argument("--abs-tol", type=float, default=1e-6)
    p.add_argument("--rel-tol", type=float, default=1e-4)
    p.add_argument("--hiop-opt-mode", type=int, default=3)
    p.add_argument("--hiop-executor", choices=["inline", "process1"], default="inline",
                   help="inline is one process; process1 uses one child worker plus coordinator")
    p.add_argument("--maingo-preprocessing", choices=["standard", "off"], default="standard",
                   help="standard retains published solver defaults; off repeats earlier diagnostic baseline")
    p.add_argument("--maingo-variance-form", choices=["paper_expression", "cholesky"],
                   default="paper_expression", help="Paper-style dense GP variance or equivalent Cholesky diagnostic")
    p.add_argument("--maingo-kernel-form", choices=["native", "generic"], default="native",
                   help="Native covariance intrinsic or generic exponential (SE only)")
    p.add_argument("--pin-one-core", action="store_true",
                   help="On Linux restrict this process and any children to one CPU via sched_setaffinity")
    p.add_argument("--validation-points", type=int, default=512)
    p.add_argument("--sample-points", type=int, default=200,
                   help="Fixed shared sample set for checks only; not provided to either optimizer")
    p.add_argument("--output-dir", type=Path, default=Path("maingo_hiop_convergence"))
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quiet-hiop", action="store_true", default=False,
                   help="Redirect HiOp Python output to a run-specific text file")
    args = p.parse_args(argv)
    try:
        args.hiop_budget_list = parse_budgets(args.hiop_budgets, min_budget=0)
        args.maingo_budget_list = parse_budgets(args.maingo_budgets, min_budget=1)
    except ValueError as exc:
        p.error(str(exc))
    if args.ntrain < 3 or args.beta <= 0 or args.max_seconds < 1:
        p.error("ntrain>=3, beta>0, max-seconds>=1 required")
    if args.abs_tol <= 0 or args.rel_tol <= 0 or args.validation_points < 32 or args.sample_points < 16:
        p.error("positive tolerances and adequate validation/sample point counts required")
    if args.maingo_kernel_form == "generic" and args.kernel != "se":
        p.error("The generic kernel diagnostic supports only --kernel se")
    if args.kernel.startswith("matern") and not args.ack_separable_matern:
        p.error("SMT Matérn kernels are separable, unlike the paper's radial Matérn. "
                "Supply --ack-separable-matern for a matched SMT problem.")
    return args


def maybe_pin_cpu(pin):
    if not hasattr(os, "sched_getaffinity"):
        if pin:
            raise RuntimeError("--pin-one-core requires Linux sched_setaffinity")
        return None
    available = sorted(os.sched_getaffinity(0))
    if pin:
        os.sched_setaffinity(0, {available[0]})
        available = sorted(os.sched_getaffinity(0))
    return available


def empty_row(solver, budget):
    return dict(
        solver=solver, iteration_cap=int(budget),
        time_seconds=None, solve_seconds=None, setup_seconds=None,
        lower_bound=None, incumbent_value=None, incumbent_recomputed=None,
        optimality_gap=None, normalized_gap=None, meets_common_tolerance=None,
        incumbent_x=None, iterations=None, lbp_count=None, ubp_count=None,
        generated_children=None, accepted_parent_tasks=None,
        pruned_leaves=None, total_leaves=None, active_leaves=None,
        max_nodes_in_memory=None, status="not_started", error=None,
        maingo_reported_abs_gap=None, maingo_reported_rel_gap=None,
        difference_from_best_seen=None,  # only the difference from best observed acquisition value
    )


def get_float_if_finite(value):
    try:
        value = float(np.asarray(value).reshape(-1)[0])
        return value if np.isfinite(value) else None
    except (ValueError, TypeError, OverflowError, IndexError):
        return None


def get_int_or_none(value):
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def recheck_acquisition_value(row, frozen, beta, low, high):
    """Re-evaluate reported incumbent against exactly the shared frozen GP."""
    if row["incumbent_x"] is None:
        if row["incumbent_value"] is not None:
            raise RuntimeError("Solver reports an incumbent value but no solution point")
        return
    x = np.asarray(row["incumbent_x"], dtype=float).reshape(-1)
    if x.size != low.size or not np.all(np.isfinite(x)):
        raise RuntimeError(f"Invalid incumbent coordinates: {x}")
    tol_box = 1e-9 * max(1., float(np.max(high-low)))
    if np.any(x < low - tol_box) or np.any(x > high + tol_box):
        raise RuntimeError(f"Incumbent point is outside the design box: {x}")
    actual = float(frozen.numeric_lcb(x.reshape(1, -1), beta)[0])
    row["incumbent_recomputed"] = actual
    if row["incumbent_value"] is None:
        raise RuntimeError("Solution point present but no finite incumbent value")
    diff = abs(actual - row["incumbent_value"])
    tol_val = 2e-5 * max(1., abs(actual), abs(row["incumbent_value"]))
    if diff > tol_val:
        raise RuntimeError(f"Mismatch between solver acquisition {row['incumbent_value']:.15g} "
                           f"and shared GP {actual:.15g}: discrepancy {diff:.3g}")
    if row["lower_bound"] is not None:
        lb = row["lower_bound"]
        if lb > actual + 2e-5 * max(1., abs(lb), abs(actual)):
            raise RuntimeError(f"Reported lower bound {lb} exceeds feasible LCB {actual}")


def attach_gap(row, args):
    lo, up = row["lower_bound"], row["incumbent_value"]
    if lo is None or up is None:
        return
    if up < lo and up >= lo - 1e-8 * max(1, abs(up), abs(lo)):
        gap = 0.
    else:
        gap = up-lo
    if gap < 0:
        raise RuntimeError(f"Negative global gap: L={lo}, U={up}")
    denom = max(1., abs(up), abs(lo))
    row["optimality_gap"] = gap
    row["normalized_gap"] = gap/denom
    row["meets_common_tolerance"] = bool(gap <= max(args.abs_tol, args.rel_tol*denom))


def run_hiop_checkpoint(acq, frozen, box, beta, budget, args):
    from hiopbbpy.opt.bnbalgorithm import BnBAlgorithm
    row = empty_row("hiopbbpy", budget)
    executor = InlineSerialExecutor() if args.hiop_executor == "inline" else ProcessPoolExecutor(max_workers=1)
    t0 = time.perf_counter()
    try:
        options = dict(
            executor=executor, max_iter=int(budget),
            max_bnbtime=float(args.max_seconds),
            abs_tol=float(args.abs_tol), rel_tol=float(args.rel_tol),
            opt_mode=int(args.hiop_opt_mode),
            acqf_ub_solver="SLSQP",
            random_seed=int(args.seed),
            nodes_per_batch=1, synchronous=True,
            bnb_warmstart=False, save_data=False, diagnostics=False,
            poll_interval=0.0,
            reuse_cvxpy_relaxations=True,
        )
        start_setup = time.perf_counter()
        solver = BnBAlgorithm(acq, options=options)
        row["setup_seconds"] = time.perf_counter() - start_setup
        start_solve = time.perf_counter()
        logfile = args.output_dir / f"hiop_budget_{budget:08d}.log"
        if args.quiet_hiop:
            with logfile.open("w") as handle, redirect_stdout(handle), redirect_stderr(handle):
                solver.optimize()
        else:
            solver.optimize()
        row["solve_seconds"] = time.perf_counter()-start_solve
        row["lower_bound"] = get_float_if_finite(getattr(solver, "LLB", None))
        row["incumbent_value"] = get_float_if_finite(getattr(solver, "LUB", None))
        row["generated_children"] = get_int_or_none(getattr(solver, "num_branches", None))
        row["accepted_parent_tasks"] = get_int_or_none(getattr(solver, "num_parent_tasks", None))
        row["status"] = str(getattr(solver, "stop_reason", "unknown"))
        partition = getattr(solver, "leaf_partition", None)
        if partition is not None:
            x = getattr(partition, "incumbent_x", None)
            row["incumbent_x"] = np.asarray(x, float).reshape(-1).tolist() if x is not None else None
            counts = partition.counts()
            row["pruned_leaves"] = get_int_or_none(counts.get("pruned"))
            row["total_leaves"] = get_int_or_none(counts.get("total"))
            row["active_leaves"] = get_int_or_none(counts.get("ready"))
        # These are *generated child nodes*, not MAiNGO visited-node iterations.
        row["iterations"] = row["accepted_parent_tasks"]
        if row["status"] == "worker_failure":
            row["error"] = f"HiOp worker failure: {getattr(solver, 'last_worker_error', 'no diagnostics')}"
        recheck_acquisition_value(row, frozen, beta, box["lower"], box["upper"])
        attach_gap(row, args)
    except Exception as exc:
        row["status"] = "exception"
        row["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"
    finally:
        executor.shutdown(wait=True)
        row["time_seconds"] = time.perf_counter()-t0
    return row


def make_maingo_lcb_model(mai, frozen, beta, box, args):
    class MAiNGOLCB(mai.MAiNGOmodel):
        def __init__(self):
            super().__init__()

        def get_variables(self):
            return [
                mai.OptimizationVariable(
                    mai.Bounds(float(box["lower"][j]), float(box["upper"][j])),
                    f"x{j}",
                )
                for j in range(frozen.ndim)
            ]

        def get_initial_point(self):
            return (0.5*(box["lower"]+box["upper"])).tolist()

        def evaluate(self, x):
            result = mai.EvaluationContainer()
            result.objective = frozen.maingo_lcb(
                x, mai, beta, posterior="ordinary", component="lcb",
                kernel_form=args.maingo_kernel_form,
                variance_form=args.maingo_variance_form,
            )
            return result

    return MAiNGOLCB()


def set_checked(solver, option, value):
    ok = solver.set_option(option, value)
    if ok is False:
        raise RuntimeError(f"MAiNGO rejected option {option}={value!r}")


def run_maingo_checkpoint(mai, frozen, box, beta, budget, args):
    row = empty_row("maingo", budget)
    t0 = time.perf_counter()
    try:
        model = make_maingo_lcb_model(mai, frozen, beta, box, args)
        solver = mai.MAiNGO(model)
        # Same numerical tolerances. MAiNGO uses its own stop criterion;
        # we calculate a common normalized gap ourselves in attach_gap().
        for name, value in (
            ("BAB_maxIterations", int(budget)),
            ("maxwTime", int(args.max_seconds)),
            ("epsilonA", float(args.abs_tol)),
            ("epsilonR", float(args.rel_tol)),
            ("confirmTermination", False),
            ("writeResultFile", False),
            ("writeCsv", True),
            ("BAB_printFreq", 1000),
            ("BAB_logFreq", 100),
        ):
            set_checked(solver, name, value)
        if args.maingo_preprocessing == "off":
            # Ablation mode: reproduce the earlier root-box diagnostic settings.
            for name, value in (
                ("PRE_maxLocalSearches", 0),
                ("PRE_obbtMaxRounds", 0),
                ("BAB_alwaysSolveObbt", False),
                ("BAB_constraintPropagation", False),
                ("BAB_dbbt", False),
                ("BAB_probing", False),
            ):
                set_checked(solver, name, value)
        prefix = args.output_dir / f"maingo_budget_{budget:08d}"
        for method_name, filename in (
            ("set_log_file_name", str(prefix)+".log"),
            ("set_iterations_csv_file_name", str(prefix)+"_iterations.csv"),
            ("set_solution_and_statistics_csv_file_name", str(prefix)+"_statistics.csv"),
        ):
            fn = getattr(solver, method_name, None)
            if fn is not None:
                fn(filename)
        row["setup_seconds"] = time.perf_counter()-t0
        start_solve = time.perf_counter()
        retcode = solver.solve()
        row["solve_seconds"] = time.perf_counter()-start_solve
        row["status"] = str(retcode)
        row["lower_bound"] = get_float_if_finite(solver.get_final_LBD())
        row["incumbent_value"] = get_float_if_finite(solver.get_objective_value())
        row["iterations"] = get_int_or_none(solver.get_iterations())
        row["lbp_count"] = get_int_or_none(solver.get_LBP_count())
        row["ubp_count"] = get_int_or_none(solver.get_UBP_count())
        row["max_nodes_in_memory"] = get_int_or_none(solver.get_max_nodes_in_memory())
        row["maingo_reported_abs_gap"] = get_float_if_finite(solver.get_final_abs_gap())
        row["maingo_reported_rel_gap"] = get_float_if_finite(solver.get_final_rel_gap())
        if row["incumbent_value"] is not None:
            x = solver.get_solution_point()
            row["incumbent_x"] = list(map(float, x)) if x is not None else None
        recheck_acquisition_value(row, frozen, beta, box["lower"], box["upper"])
        attach_gap(row, args)
    except Exception as exc:
        row["status"] = "exception"
        row["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"
    finally:
        row["time_seconds"] = time.perf_counter()-t0
    return row


CSV_COLUMNS = [
    "solver", "iteration_cap", "time_seconds", "solve_seconds", "setup_seconds",
    "lower_bound", "incumbent_value", "incumbent_recomputed",
    "optimality_gap", "normalized_gap", "meets_common_tolerance",
    "difference_from_best_seen", "incumbent_x", "iterations", "lbp_count", "ubp_count",
    "generated_children", "accepted_parent_tasks", "pruned_leaves",
    "total_leaves", "active_leaves", "max_nodes_in_memory",
    "status", "error", "maingo_reported_abs_gap", "maingo_reported_rel_gap",
]


def save_records(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    good = [row["incumbent_recomputed"] for row in rows
            if row["incumbent_recomputed"] is not None]
    best = min(good) if good else None
    for row in rows:
        row["difference_from_best_seen"] = (
            max(0.0, row["incumbent_recomputed"] - best)
            if best is not None and row["incumbent_recomputed"] is not None else None
        )
    with (output_dir / "checkpoints.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            clean = dict(row)
            if clean.get("incumbent_x") is not None:
                clean["incumbent_x"] = json.dumps(clean["incumbent_x"])
            writer.writerow({key: clean.get(key) for key in CSV_COLUMNS})
    (output_dir / "checkpoints.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    return best


def save_time_to_targets(rows, output_dir):
    """Earliest measured independent-run time attaining each certified gap.

    No interpolation; a target may be reached between the tested budgets.
    """
    targets = [("absolute", v) for v in (1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100., 1000.)]
    targets += [("normalized", v) for v in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)]
    with (output_dir / "time_to_gap.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["solver", "gap_type", "threshold", "wall_seconds", "iteration_cap", "status"])
        writer.writeheader()
        for solver in ("hiopbbpy", "maingo"):
            for kind, target in targets:
                key = "optimality_gap" if kind == "absolute" else "normalized_gap"
                eligible = sorted(
                    (r for r in rows if r["solver"] == solver and r["error"] is None
                     and r["time_seconds"] is not None and r.get(key) is not None
                     and r[key] <= target),
                    key=lambda r: r["time_seconds"])
                best = eligible[0] if eligible else None
                writer.writerow(dict(
                    solver=solver, gap_type=kind, threshold=target,
                    wall_seconds=(best["time_seconds"] if best else None),
                    iteration_cap=(best["iteration_cap"] if best else None),
                    status=(best["status"] if best else "not_observed"),
                ))


def plot_records(rows, output_dir):
    """One independent figure per metric, all abscissas are measured wall seconds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("hiopbbpy", "HiOpBBpy"), ("maingo", "MAiNGO")]
    specifications = [
        ("optimality_gap", "Certified optimality gap U - L", "gap_vs_time.png", True),
        ("incumbent_recomputed", "Best feasible LCB a(x) (re-evaluated)",
         "acquisition_value_vs_time.png", False),
        ("lower_bound", "Global BnB lower bound L", "lower_bound_vs_time.png", False),
        ("difference_from_best_seen", "Incumbent minus best feasible value found across all runs",
         "incumbent_error_vs_time.png", True),
    ]
    for key, ylabel, filename, log_y in specifications:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        any_data = False
        for code, label in groups:
            sub = [(row["time_seconds"], row.get(key)) for row in rows
                   if row["solver"] == code and row["time_seconds"] is not None
                   and row["time_seconds"] > 0 and row.get(key) is not None]
            sub.sort(key=lambda tup: tup[0])
            if not sub:
                continue
            ts, ys = zip(*sub)
            ax.plot(ts, ys, marker="o", label=label)
            any_data = True
        if not any_data:
            plt.close(fig)
            continue
        ax.set_xlabel("Wall time per independent run (s), excluding GP training")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        if log_y:
            # symlog shows exact convergence (gap=0) as well as very large gaps.
            ax.set_yscale("symlog", linthresh=1e-6)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def save_metadata(args, frozen, cpu_affinity, validation, baseline_sample):
    run_meta = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        setup="Branin / frozen SMT ordinary-kriging GP / LCB minimization",
        model_identity="same frozen GP and GLS-corrected variance for both solvers",
        kernel=args.kernel, ntrain=args.ntrain, training_seed=args.seed, beta=args.beta,
        theta=frozen.theta.tolist(), sigma2=frozen.sigma2,
        x_offset=frozen.xoffset.tolist(), x_scale=frozen.xscale.tolist(),
        cpu_affinity=cpu_affinity, one_worker=True,
        hiop_executor=args.hiop_executor,
        threading_env={name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        solver_tolerances={"abs": args.abs_tol, "rel": args.rel_tol},
        max_seconds_per_run=args.max_seconds,
        maingo_preprocessing=args.maingo_preprocessing,
        maingo_covariance_expression=args.maingo_kernel_form,
        maingo_variance_expression=args.maingo_variance_form,
        hiop_opt_mode=args.hiop_opt_mode,
        hiop_budgets=args.hiop_budget_list, maingo_budgets=args.maingo_budget_list,
        versions={pkg: _installed_version(pkg) for pkg in ("maingopy", "hiopbbpy", "smt", "numpy", "scipy", "cvxpy")},
        validation=validation,
        shared_sample_minimum=baseline_sample,
        methodological_caveats=[
            "Each checkpoint starts a fresh BnB search; do not sum times or treat points as one run's continuous history.",
            "HiOp max_iter counts GENERATED CHILD NODES; MAiNGO BAB_maxIterations counts VISITED NODES.",
            "HiOp uses inline one-worker execution by default; MAiNGO is serial. Both use one BLAS thread.",
            "Wall time includes model/solver construction but excludes GP training and plotting; also report solve_seconds.",
            "Independent-run acquisition values need not decrease monotonically with iteration cap if heuristics differ.",
            "Best observed acquisition across these runs is not a certified global minimum.",
            "MAiNGO symbolic GP formulation is not necessarily identical to MeLOn's native trained GP graph.",
            "MAiNGO standard preprocessing is left enabled by default; off is an ablation.",
            "Tighter bound does not by itself prove faster overall optimization; compare time to target gap and node counts.",
        ],
    )
    (args.output_dir / "metadata.json").write_text(json.dumps(run_meta, indent=2))


def main(argv=None):
    args = parse_args(argv)
    affinity = maybe_pin_cpu(args.pin_one_core)
    if affinity is not None and len(affinity) > 1:
        print("WARNING: Multiple CPUs in affinity; use --pin-one-core or srun -n 1 -c 1 for strict 1-core comparison", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Only one GP fit, followed by serial, independent checkpoint solves.
    problem, gp, xtrain, ytrain, LCBacquisition = make_frozen_problem(
        args.ntrain, args.seed, args.kernel)
    frozen = FrozenSMTGP(gp)
    box = dict(name="root", lower=np.asarray(problem.xlimits)[:, 0].astype(float),
               upper=np.asarray(problem.xlimits)[:, 1].astype(float))
    validation = verify_exact_smt(gp, frozen, args.beta, box["lower"], box["upper"],
                                  args.validation_points, args.seed, "ordinary")
    rng = np.random.default_rng(900000 + args.seed)
    sample_x = np.vstack((rng.uniform(box["lower"], box["upper"],
                                     (args.sample_points, frozen.ndim)),
                          box["lower"], box["upper"],
                          0.5*(box["lower"]+box["upper"]), frozen.xtrain))
    sampled_min = float(np.min(frozen.numeric_lcb(sample_x, args.beta)))

    np.savez_compressed(args.output_dir / "frozen_gp.npz",
                        xtrain=xtrain, ytrain=ytrain, theta=frozen.theta,
                        xoffset=frozen.xoffset, xscale=frozen.xscale,
                        gamma=frozen.gamma, C=frozen.C, Q=frozen.Q, G=frozen.G,
                        Rinv=frozen.Rinv, sigma2=frozen.sigma2,
                        beta0=frozen.beta0, ymean=frozen.ymean, ystd=frozen.ystd,
                        lcb_beta=args.beta)
    save_metadata(args, frozen, affinity, validation, sampled_min)
    print("Common frozen GP validated:", validation, flush=True)
    print(f"Fixed sample-set minimum LCB (not certified): {sampled_min:.9g}", flush=True)
    if args.solvers in ("both", "maingo"):
        try:
            import maingopy as mai
        except ImportError as exc:
            raise SystemExit("maingopy is not importable; install it in your HiOpBBpy environment") from exc
    else:
        mai = None
    acq = LCBacquisition(gp, beta=args.beta)
    tasks = []
    if args.solvers in ("both", "hiop"):
        tasks.extend(("hiopbbpy", budget) for budget in args.hiop_budget_list)
    if args.solvers in ("both", "maingo"):
        tasks.extend(("maingo", budget) for budget in args.maingo_budget_list)
    # Alternate solvers at roughly increasing budget quantiles; all jobs serial.
    hiop_jobs = [(s,b) for s,b in tasks if s == "hiopbbpy"]
    maingo_jobs = [(s,b) for s,b in tasks if s == "maingo"]
    tasks = []
    for i in range(max(len(hiop_jobs), len(maingo_jobs))):
        if i < len(hiop_jobs):
            tasks.append(hiop_jobs[i])
        if i < len(maingo_jobs):
            tasks.append(maingo_jobs[i])
    rows = []
    print("\n%-10s %9s %11s %14s %14s %13s  %s" %
          ("Solver", "Cap", "Wall(s)", "Incumbent", "Global LB", "Gap", "Status"), flush=True)
    for name, budget in tasks:
        if name == "hiopbbpy":
            row = run_hiop_checkpoint(acq, frozen, box, args.beta, budget, args)
        else:
            row = run_maingo_checkpoint(mai, frozen, box, args.beta, budget, args)
        # Feasible sample points are used for validity diagnostics, never to
        # seed either solver or to alter the reported incumbent.
        if row["lower_bound"] is not None and row["lower_bound"] > sampled_min + (
                1e-5*max(1., abs(sampled_min), abs(row["lower_bound"]))):
            violation = (f"Lower-bound contradiction: LBD={row['lower_bound']} "
                         f"exceeds sampled feasible LCB={sampled_min}")
            row["error"] = ((row["error"] + "\n") if row["error"] else "") + violation
        rows.append(row)
        save_records(rows, args.output_dir)  # survives interruptions/solver failures
        save_time_to_targets(rows, args.output_dir)
        def fmt(k):
            v = row.get(k)
            return f"{v:.6g}" if v is not None else "N/A"
        print(f"{name:10s} {budget:9d} {fmt('time_seconds'):>11s} "
              f"{fmt('incumbent_value'):>14s} {fmt('lower_bound'):>14s} "
              f"{fmt('optimality_gap'):>13s}  {row['status']}", flush=True)
        if row["error"]:
            print("  ERROR:", row["error"].splitlines()[0], flush=True)
    best = save_records(rows, args.output_dir)
    save_time_to_targets(rows, args.output_dir)
    if not args.no_plots:
        try:
            plot_records(rows, args.output_dir)
        except ImportError as exc:
            print("WARNING: plotting skipped; matplotlib unavailable:", exc, flush=True)
    print(f"\nBest observed incumbent LCB across runs: {best} (not a certified optimum)", flush=True)
    print("CSV:", args.output_dir / "checkpoints.csv", flush=True)
    print("Time to target:", args.output_dir / "time_to_gap.csv", flush=True)
    print("Plots:", args.output_dir, flush=True)
    if any(row["error"] for row in rows):
        print("WARNING: Some checkpoints encountered errors; inspect checkpoints.csv", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
