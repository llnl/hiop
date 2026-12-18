#!/usr/bin/env python3
"""Compare lower bounds for a frozen SMT/HiOpBBpy LCB on identical boxes.

This is a *lower-bound* experiment, not a Bayesian-optimization iteration.

Requirements (in the same Python environment): numpy, scipy, SMT,
HiOpBBpy from LLNL HiOp's branch-bound branch, maingopy, and HiOpBBpy's
CVXPY lower-bounding solver dependencies (e.g. Clarabel).

Typical invocation (from a working HiOpBBpy environment):
    python compare_maingo_hiop_lcb_lb_v3.py --include-quadrants --output-dir lb_comparison

Run `python compare_maingo_hiop_lcb_lb_v3.py --help` for more options.

Scientific caveat: HiOpBBpy's bound is the direct box relaxation. MAiNGO's
get_final_LBD() after BAB_maxIterations=1 is the solver's *global* lower
bound at termination. It has NOT been established that this is precisely
the unmodified root-node lower-bounding problem value. Accordingly the
MAiNGO result is labeled 'one_iteration_global_LBD' and remains provisional
for a paper-level apples-to-apples comparison until logs/source verify it.

The model retains an explicit SMT ordinary-kriging mean/variance expression.
With --maingo-native-kernel, its kernel factors use MAiNGO/MC++ intrinsic
covariance functions; otherwise elementary operations are used. Neither
option is a direct MeLOn GP object.

Diagnostics added in v2: --maingo-variance-cap exploits a rigorous globally
valid upper bound on the SMT ordinary-kriging variance, and
--maingo-component=mean/neg_std (with --only-maingo) isolates the lower
bounds on the GP mean and exploration term. A sampled feasible acquisition
value and sampled slack are also exported, but are NOT certified optima. The exact
SMT posterior mean and ordinary-kriging variance are reproduced, and the
numeric expression is validated against SMT before any bound is compared.

Optional v3 feature: --maingo-native-kernel uses MAiNGO/MC++ intrinsic
covariance functions rather than elementary exponentials. For squared
exponential, covar_sqrexp(2 * sum(theta * normalized_distance**2)) is
pointwise identical to the SMT kernel. For tensor-product Matern kernels,
the corresponding one-dimensional intrinsic functions are multiplied.
This may strengthen the relaxation, but is not a guarantee of equivalence to
all the model-specific relaxations in Schweidtmann et al.
"""

from __future__ import annotations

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
        # Valid worldwide for a stationary correlation with k(x,x)=1:
        # ||C^{-1}r(x)||<=1 by the Schur complement of the GP covariance.
        # Together with ||Q||=1 and w=1/G, this implies
        #   0 <= var(x) <= sigma2*(1+|w|)^2.
        # A small positive margin accommodates floating-point rounding.
        self.variance_upper_cap = self.sigma2 * (1. + abs(self.w))**2 * (1. + 1e-10)
        self.Cinv = solve_triangular(
            self.C, np.eye(self.xtrain.shape[0]), lower=True, check_finite=True,
        )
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

    def numeric_lcb(self, points, beta):
        mean, var = self.numeric_mean_variance(points)
        if np.min(var) < -1e-8 * max(1., self.sigma2):
            raise ArithmeticError(f"Significantly negative GP variance: {np.min(var)}")
        return mean - beta * np.sqrt(np.maximum(0., var))

    def maingo_lcb(self, optvars, mai, beta, *, variance_cap=False,
                   component="lcb", native_kernel=False):
        """Return exact SMT LCB, GP mean, or -beta*GP standard deviation.

        If variance_cap=True, use a mathematically guaranteed upper bound
        on the predictive variance to strengthen MAiNGO's overestimator.
        Both versions represent the same underlying GP/LCB pointwise.
        """
        if len(optvars) != self.ndim:
            raise ValueError("MAiNGO dimension mismatch")
        r = []
        for i in range(self.ntrain):
            if self.kernel in ("pow_exp", "squar_exp", "abs_exp"):
                power = (self.power if self.kernel == "pow_exp"
                         else (2. if self.kernel == "squar_exp" else 1.))
                exponent = 0.
                if native_kernel and power == 1.:
                    # SMT exponential correlation is a product of 1D
                    # Matern-1/2 correlations. The native intrinsic accepts
                    # squared normalized distance as its argument.
                    corr = 1.
                    for j in range(self.ndim):
                        dx = (optvars[j] - float(self.xtrain[i, j])) / float(self.xscale[j])
                        t = float(self.theta[j]) * dx
                        corr = corr * mai.covar_matern_1(t*t)
                    r.append(corr)
                    continue
                for j in range(self.ndim):
                    dx = (optvars[j] - float(self.xtrain[i, j])) / float(self.xscale[j])
                    exponent = exponent + float(self.theta[j]) * (
                        dx*dx if power == 2. else mai.abs(dx))
                if native_kernel and power == 2.:
                    # MAiNGO's covar_sqrexp(q) = exp(-q/2).
                    # SMT's power exponential is exp(-sum_j theta_j*d_j**2).
                    r.append(mai.covar_sqrexp(2. * exponent))
                else:
                    r.append(mai.exp(-exponent))
            else:
                root = math.sqrt(3. if self.kernel == "matern32" else 5.)
                correl = 1.
                for j in range(self.ndim):
                    dx = (optvars[j] - float(self.xtrain[i, j])) / float(self.xscale[j])
                    if native_kernel:
                        # SMT uses separable/tensor-product Matern factors.
                        # MAiNGO's intrinsic argument is squared distance.
                        t = float(self.theta[j]) * dx
                        if self.kernel == "matern32":
                            factor = mai.covar_matern_3(t*t)
                        else:
                            factor = mai.covar_matern_5(t*t)
                        correl = correl * factor
                    else:
                        t = (root * float(self.theta[j])) * mai.abs(dx)
                        poly = 1. + t
                        if self.kernel == "matern52":
                            poly = poly + (t*t)/3.
                        correl = correl * poly * mai.exp(-t)
                r.append(correl)
        mean = self.ymean + self.ystd * (
            self.beta0 + sum(float(self.gamma[i]) * r[i] for i in range(self.ntrain)))
        if component == "mean":
            return mean
        z = [sum(float(self.Cinv[i, j]) * r[j] for j in range(i+1))
             for i in range(self.ntrain)]
        u = self.w - sum(float(self.Q[i]) * z[i] for i in range(self.ntrain))
        variance = self.sigma2 * (1. - sum(v*v for v in z) + u*u)
        # A true GP's predictive variance is nonnegative. This is helpful
        # because naive interval evaluations can produce a negative interval.
        if variance_cap:
            variance = mai.bounding_func(variance, 0., float(self.variance_upper_cap))
        else:
            variance = mai.lb_func(variance, 0.)
        exploration = -float(beta) * mai.sqrt(variance)
        if component == "neg_std":
            return exploration
        if component != "lcb":
            raise ValueError(f"Invalid MAiNGO objective component {component}")
        return mean + exploration


def verify_exact_smt(gp, frozen, beta, lower, upper, npoints, seed):
    """Fail closed if the exported model disagrees with SMT prediction."""
    rng = np.random.default_rng(seed + 12345)
    pts = rng.uniform(lower, upper, (npoints, frozen.ndim))
    pts = np.vstack([pts, frozen.xtrain, lower, upper, 0.5 * (lower + upper)])
    true_mu = np.asarray(gp.mean(pts), float).reshape(-1)
    true_v = np.asarray(gp.variance(pts), float).reshape(-1)
    mu, v = frozen.numeric_mean_variance(pts)
    scale_mu = max(1., np.max(np.abs(true_mu)))
    scale_v = max(1., np.max(np.abs(true_v)))
    err_mu = float(np.max(np.abs(mu - true_mu)))
    err_v = float(np.max(np.abs(v - true_v)))
    ref_lcb = true_mu - beta * np.sqrt(np.maximum(0., true_v))
    export_lcb = frozen.numeric_lcb(pts, beta)
    err_lcb = float(np.max(np.abs(export_lcb - ref_lcb)))
    scale_lcb = max(1., np.max(np.abs(ref_lcb)))
    metrics = dict(n_points=len(pts), max_mean_abs_err=err_mu,
                   max_variance_abs_err=err_v, max_lcb_abs_err=err_lcb,
                   scale_mean=scale_mu, scale_variance=scale_v,
                   scale_lcb=scale_lcb)
    tol = 2e-6  # relative to a global value scale, including training points
    if err_mu > tol*scale_mu or err_v > tol*scale_v or err_lcb > tol*scale_lcb:
        raise RuntimeError(
            "Frozen MAiNGO GP formula does not reproduce SMT: " + json.dumps(metrics)
        )
    # Evaluate the same expression-building path used for MAiNGO, but with
    # ordinary Python scalars, to test for transcription/assembly errors.
    class ScalarOps:
        exp = staticmethod(math.exp)
        sqrt = staticmethod(math.sqrt)
        abs = staticmethod(abs)
        covar_sqrexp = staticmethod(lambda q: math.exp(-q / 2.))
        covar_matern_1 = staticmethod(lambda q: math.exp(-math.sqrt(q)))
        covar_matern_3 = staticmethod(
            lambda q: (1. + math.sqrt(3.*q)) * math.exp(-math.sqrt(3.*q)))
        covar_matern_5 = staticmethod(
            lambda q: (1. + math.sqrt(5.*q) + 5.*q/3.) * math.exp(-math.sqrt(5.*q)))

        @staticmethod
        def lb_func(value, lower):
            if value < lower - 1e-9 * max(1., abs(value)):
                raise ArithmeticError(f"Negative variance in symbolic expression: {value}")
            return value

        @staticmethod
        def bounding_func(value, lower, upper):
            if not lower - 1e-9 * max(1., abs(value)) <= value <= upper * (1. + 1e-9):
                raise ArithmeticError(f"Variance exceeds established range: {value}, {upper}")
            return value

    expression_points = rng.uniform(lower, upper, (min(npoints, 64), frozen.ndim))
    evals = np.array([frozen.maingo_lcb(pt, ScalarOps, beta)
                      for pt in expression_points], dtype=float)
    expected = frozen.numeric_lcb(expression_points, beta)
    err_expr = float(np.max(np.abs(evals - expected)))
    metrics["max_scalar_maingo_expression_abs_err"] = err_expr
    metrics["variance_upper_cap"] = frozen.variance_upper_cap
    metrics["max_sampled_variance"] = float(np.max(v))
    if np.min(v) < -tol * max(1., frozen.sigma2) or np.max(v) > frozen.variance_upper_cap * (1. + tol):
        raise RuntimeError("Ordinary-kriging variance outside proved GP cap")
    evals_capped = np.array([frozen.maingo_lcb(pt, ScalarOps, beta,
                              variance_cap=True) for pt in expression_points], dtype=float)
    err_capped = float(np.max(np.abs(evals_capped - expected)))
    metrics["max_scalar_maingo_capped_expression_abs_err"] = err_capped
    if err_capped > tol * max(1., np.max(np.abs(expected))):
        raise RuntimeError("Capped MAiNGO expression disagrees with SMT")
    native_evals = np.array([frozen.maingo_lcb(pt, ScalarOps, beta,
                              native_kernel=True, variance_cap=True)
                              for pt in expression_points], dtype=float)
    err_native = float(np.max(np.abs(native_evals - expected)))
    metrics["max_scalar_maingo_native_capped_expression_abs_err"] = err_native
    if err_native > tol * max(1., np.max(np.abs(expected))):
        raise RuntimeError("Native-intrinsic MAiNGO expression disagrees with SMT")
    if err_expr > tol * max(1., np.max(np.abs(expected))):
        raise RuntimeError("MAiNGO objective expression does not match frozen LCB: "
                           + json.dumps(metrics))
    return metrics


def generate_boxes(domain, args):
    full_l, full_u = domain[:, 0].copy(), domain[:, 1].copy()
    boxes = [{"name": "root", "lower": full_l, "upper": full_u}]
    if args.include_quadrants:
        if full_l.size != 2:
            raise ValueError("Quadrants are only defined for Branin (2D)")
        mid = 0.5 * (full_l + full_u)
        for a in range(2):
            for b in range(2):
                lo = np.array([full_l[0] if a == 0 else mid[0],
                               full_l[1] if b == 0 else mid[1]])
                up = np.array([mid[0] if a == 0 else full_u[0],
                               mid[1] if b == 0 else full_u[1]])
                boxes.append({"name": f"quadrant_{a}{b}", "lower": lo, "upper": up})
    rng = np.random.default_rng(args.seed + 1989)
    for i in range(args.random_boxes):
        width = args.random_box_fraction * (full_u - full_l)
        lo = rng.uniform(full_l, full_u - width)
        boxes.append({"name": f"random_{i:03d}", "lower": lo, "upper": lo + width})
    if args.boxes_json is not None:
        raw = json.loads(Path(args.boxes_json).read_text())
        if not isinstance(raw, list):
            raise ValueError("--boxes-json must contain a list of boxes")
        for i, item in enumerate(raw):
            boxes.append({"name": str(item.get("name", f"custom_{i:03d}")),
                          "lower": np.asarray(item["lower"], float),
                          "upper": np.asarray(item["upper"], float)})
    for b in boxes:
        lo, up = b["lower"], b["upper"]
        if (lo.shape != full_l.shape or up.shape != full_u.shape
                or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(up))
                or np.any(lo >= up) or np.any(lo < full_l - 1e-12)
                or np.any(up > full_u + 1e-12)):
            raise ValueError(f"Invalid box {b['name']}: {lo}..{up}")
    return boxes


def solve_hiop_box(worker, box):
    t0 = time.perf_counter()
    lb, _ub, _argmin, diag = worker.compute_acqf_bounds(
        box["lower"], box["upper"], skip_UB=True)
    lb = float(lb)
    if not np.isfinite(lb):
        raise RuntimeError(f"HiOpBBpy did not produce a finite lower bound: {lb}")
    return dict(lb=lb, seconds=time.perf_counter()-t0,
                diagnostics=str(diag).strip()[:10000], status="ok")


def make_maingo_model(mai, frozen, beta, box, args):
    class LCBModel(mai.MAiNGOmodel):
        def __init__(self):
            super().__init__()

        def get_variables(self):
            return [mai.OptimizationVariable(
                mai.Bounds(float(box["lower"][j]), float(box["upper"][j])),
                f"x{j}") for j in range(frozen.ndim)]

        def get_initial_point(self):
            return (0.5 * (box["lower"] + box["upper"])).tolist()

        def evaluate(self, optvars):
            result = mai.EvaluationContainer()
            result.objective = frozen.maingo_lcb(
                optvars, mai, beta,
                variance_cap=args.maingo_variance_cap,
                component=args.maingo_component,
                native_kernel=args.maingo_native_kernel,
            )
            return result

    return LCBModel()


def set_option_checked(solver, key, value):
    out = solver.set_option(key, value)
    if out is False:
        raise RuntimeError(f"MAiNGO rejected option {key}={value!r}")


def solve_maingo_box(mai, frozen, beta, box, args, index):
    model = make_maingo_model(mai, frozen, beta, box, args)
    solver = mai.MAiNGO(model)
    for key, val in (
        ("BAB_maxIterations", int(args.maingo_max_iterations)),
        ("maxwTime", int(args.maingo_time_limit)),
        ("epsilonA", 1e-10),
        ("epsilonR", 1e-10),
        ("PRE_maxLocalSearches", 0),
        ("PRE_obbtMaxRounds", 0),
        ("BAB_alwaysSolveObbt", False),
        ("BAB_constraintPropagation", False),
        ("BAB_dbbt", False),
        ("BAB_probing", False),
        ("BAB_printFreq", 1),
        ("BAB_logFreq", 1),
        ("writeCsv", bool(args.maingo_logs)),
        ("writeResultFile", False),
    ):
        set_option_checked(solver, key, val)
    if args.maingo_logs:
        prefix = Path(args.output_dir).resolve() / f"maingo_{index:03d}"
        for method, suffix in (
            ("set_log_file_name", ".log"),
            ("set_iterations_csv_file_name", "_iterations.csv"),
            ("set_solution_and_statistics_csv_file_name", "_statistics.csv"),
        ):
            fn = getattr(solver, method, None)
            if fn is not None:
                fn(str(prefix) + suffix)
    t0 = time.perf_counter()
    retcode = solver.solve()
    elapsed = time.perf_counter() - t0
    lb = float(solver.get_final_LBD())
    iterations = int(solver.get_iterations())
    lbp_count = int(solver.get_LBP_count())
    if not np.isfinite(lb) or lbp_count < 1:
        raise RuntimeError(
            f"MAiNGO did not return a usable LBD: lb={lb}, "
            f"iterations={iterations}, LBP_count={lbp_count}, status={retcode}")
    return dict(
        lb=lb, seconds=elapsed, iterations=iterations, lbp_count=lbp_count,
        status=str(retcode), bound_type=f"{args.maingo_max_iterations}_iteration_global_LBD_provisional",
        root_LBP_confirmed=False,
    )


def pointwise_sanity_check(lb, box, frozen, beta, seed, nsamples,
                            component="lcb"):
    if lb is None:
        return None
    rng = np.random.default_rng(seed)
    points = rng.uniform(box["lower"], box["upper"], (nsamples, frozen.ndim))
    points = np.vstack([points, box["lower"], box["upper"],
                        0.5*(box["lower"]+box["upper"])])
    if component == "lcb":
        vals = frozen.numeric_lcb(points, beta)
    else:
        mu, var = frozen.numeric_mean_variance(points)
        if component == "mean":
            vals = mu
        elif component == "neg_std":
            vals = -beta * np.sqrt(np.maximum(0., var))
        else:
            raise ValueError(f"Unsupported sanity-check component: {component}")
    observed_min = float(np.min(vals))
    # This is *not* a proof of validity, just a test for clear contradictions.
    tol = 1e-6 * max(1., abs(lb), abs(observed_min))
    return bool(lb <= observed_min + tol), observed_min


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kernel", choices=["se", "matern12", "matern32", "matern52"],
                   default="se", help="SMT kernel; default squared exponential")
    p.add_argument("--ntrain", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float, default=3.,
                   help="LCB coefficient on predictive standard deviation")
    p.add_argument("--hiop-opt-mode", type=int, default=3)
    p.add_argument("--maingo-variance-cap", action="store_true",
                   help="Use mathematically valid GP variance upper bound in MAiNGO")
    p.add_argument("--maingo-native-kernel", action="store_true",
                   help="Use MAiNGO/MC++ intrinsic GP covariance functions instead of exp/product")
    p.add_argument("--maingo-component", choices=["lcb", "mean", "neg_std"],
                   default="lcb", help="Diagnostic objective: mean or negative exploration; "
                                       "requires --only-maingo")
    p.add_argument("--maingo-max-iterations", type=int, default=1,
                   help="One visited BnB node by default; global LBD may differ from root LBP")
    p.add_argument("--maingo-time-limit", type=int, default=120,
                   help="MAiNGO wall-clock limit in seconds per box")
    p.add_argument("--include-quadrants", action="store_true")
    p.add_argument("--random-boxes", type=int, default=0)
    p.add_argument("--random-box-fraction", type=float, default=0.20)
    p.add_argument("--boxes-json", type=Path, default=None,
                   help='Append named boxes [{"name":"B1","lower":[-5,0],"upper":[0,10]}]')
    p.add_argument("--validation-points", type=int, default=1024)
    p.add_argument("--sanity-points", type=int, default=128)
    p.add_argument("--output-dir", type=Path, default=Path("lb_comparison"))
    p.add_argument("--maingo-logs", action="store_true",
                   help="Write separate MAiNGO iteration CSV/log for each box")
    p.add_argument("--only-hiop", action="store_true")
    p.add_argument("--only-maingo", action="store_true")
    args = p.parse_args(argv)
    if args.only_hiop and args.only_maingo:
        p.error("Select at most one of --only-hiop and --only-maingo")
    if args.maingo_component != "lcb" and not args.only_maingo:
        p.error("--maingo-component=mean/neg_std requires --only-maingo")
    if (args.ntrain < 3 or args.validation_points < 10 or args.sanity_points < 1
            or args.random_boxes < 0 or not 0 < args.random_box_fraction <= 1
            or args.beta <= 0 or args.maingo_max_iterations < 1
            or args.maingo_time_limit < 1):
        p.error("Check ntrain, beta, point counts, box fraction, and solver limits")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Resolve dependencies *after* --help, to make requirements easy to inspect.
    if not args.only_hiop:
        try:
            import maingopy as mai
        except ImportError as e:
            raise SystemExit("Missing maingopy. Install it in the same Python environment as HiOpBBpy.") from e
    else:
        mai = None

    problem, gp, xtrain, ytrain, AcquisitionClass = make_frozen_problem(
        args.ntrain, args.seed, args.kernel)
    frozen = FrozenSMTGP(gp)
    acq = AcquisitionClass(gp, beta=args.beta)
    domain = np.asarray(problem.xlimits, float)
    lower, upper = domain[:, 0], domain[:, 1]
    verification = verify_exact_smt(
        gp, frozen, args.beta, lower, upper, args.validation_points, args.seed)
    print("SMT mean/variance/LCB reconstruction validated:", verification, flush=True)
    print("Proved GP variance cap:", frozen.variance_upper_cap,
          "(sigma2=", frozen.sigma2, "w=", frozen.w, ")", flush=True)
    print("MAiNGO objective:", args.maingo_component,
          "variance cap enabled:", args.maingo_variance_cap,
          "native kernels enabled:", args.maingo_native_kernel, flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "frozen_smt_gp.npz",
                        training_x=xtrain, training_y=ytrain, theta=frozen.theta,
                        x_offset=frozen.xoffset, x_scale=frozen.xscale,
                        C=frozen.C, Q=frozen.Q, G=frozen.G,
                        gamma=frozen.gamma, beta0=frozen.beta0,
                        sigma2=frozen.sigma2, y_mean=frozen.ymean,
                        y_std=frozen.ystd, lcb_beta=args.beta,
                        kernel=np.array(args.kernel))
    boxes = generate_boxes(domain, args)
    hiop_worker = None
    if not args.only_maingo:
        from hiopbbpy.opt.bnbalgorithm import branching_wrapper
        hiop_worker = branching_wrapper(acq, LUB=np.inf,
                                        opt_mode=args.hiop_opt_mode,
                                        random_seed=args.seed, diagnostics=False)

    records = []
    print("\n%-16s %19s %19s %13s %10s" %
          ("box", "HiOp LBD", "MAiNGO LBD*", "H-M", "MAi LBP"), flush=True)
    for index, box in enumerate(boxes):
        row = {"box": box["name"], "lower": box["lower"].tolist(),
               "upper": box["upper"].tolist(), "hiop_lb": None,
               "maingo_global_lb": None, "delta_hiop_minus_maingo": None,
               "hiop_seconds": None, "maingo_seconds": None,
               "maingo_iterations": None, "maingo_LBP_count": None,
               "hiop_error": None, "maingo_error": None,
               "hiop_sanity": None, "maingo_sanity": None,
               "hiop_sampled_min": None, "maingo_sampled_min": None,
               "hiop_sample_slack": None, "maingo_sample_slack": None}
        if hiop_worker is not None:
            try:
                result = solve_hiop_box(hiop_worker, box)
                row["hiop_lb"] = result["lb"]
                row["hiop_seconds"] = result["seconds"]
                row["hiop_diagnostics"] = result["diagnostics"]
                sanity = pointwise_sanity_check(result["lb"], box, frozen, args.beta,
                                                args.seed+index, args.sanity_points)
                row["hiop_sanity"] = sanity[0]
                row["hiop_sampled_min"] = sanity[1]
                row["hiop_sample_slack"] = sanity[1] - row["hiop_lb"]
                if not sanity[0]:
                    row["hiop_error"] = "LB ABOVE evaluated feasible acquisition value"
            except Exception as exc:
                row["hiop_error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        if mai is not None:
            try:
                result = solve_maingo_box(mai, frozen, args.beta, box, args, index)
                row["maingo_global_lb"] = result["lb"]
                row["maingo_seconds"] = result["seconds"]
                row["maingo_iterations"] = result["iterations"]
                row["maingo_LBP_count"] = result["lbp_count"]
                row["maingo_retcode"] = result["status"]
                sanity = pointwise_sanity_check(result["lb"], box, frozen, args.beta,
                                                args.seed+index, args.sanity_points,
                                                component=args.maingo_component)
                row["maingo_sanity"] = sanity[0]
                row["maingo_sampled_min"] = sanity[1]
                row["maingo_sample_slack"] = sanity[1] - row["maingo_global_lb"]
                if not sanity[0]:
                    row["maingo_error"] = "LBD ABOVE evaluated feasible acquisition value"
            except Exception as exc:
                row["maingo_error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        a, b = row["hiop_lb"], row["maingo_global_lb"]
        if (a is not None and b is not None and args.maingo_component == "lcb"
                and row["hiop_sanity"] is True and row["maingo_sanity"] is True):
            row["delta_hiop_minus_maingo"] = a-b
        print(f'{row["box"]:<16s} '
              f'{a if a is not None else float("nan"):19.10g} '
              f'{b if b is not None else float("nan"):19.10g} '
              f'{row["delta_hiop_minus_maingo"] if row["delta_hiop_minus_maingo"] is not None else float("nan"):13.6g} '
              f'{row["maingo_LBP_count"] if row["maingo_LBP_count"] is not None else "-":>10}',
              flush=True)
        records.append(row)
        # Write partial results after each box, so failures do not destroy data.
        document = {
            "method": "frozen Branin SMT/HiOpBBpy LCB, direct HiOp box LB vs MAiNGO one-iteration global LBD",
            "maingo_root_relaxation_confirmed": False,
            "maingo_expression_model": (
                "MAiNGO/MC++ intrinsic GP covariance functions; ordinary SMT variance expression"
                if args.maingo_native_kernel else
                "elementary McCormick FFVar (not specialized MeLOn GP intrinsic)"),
            "variance_cap_method": "SMT QR orthonormality plus GP covariance Schur complement",
            "variance_cap_value": frozen.variance_upper_cap,
            "scientific_caveat": (
                "MAiNGO get_final_LBD after the iteration cap is a global lower bound; "
                "not yet demonstrated to equal the original root-node relaxation bound. "
                "Do not report a strict relaxation-strength comparison until verified."
            ),
            "settings": {
                "problem": "Branin", "ntrain": args.ntrain, "seed": args.seed,
                "kernel": args.kernel, "lcb_beta": args.beta,
                "hiop_opt_mode": args.hiop_opt_mode,
                "maingo_max_iterations": args.maingo_max_iterations,
                "maingo_component": args.maingo_component,
                "maingo_variance_cap": args.maingo_variance_cap,
                "maingo_native_kernel": args.maingo_native_kernel,
                "maingo_time_limit_seconds": args.maingo_time_limit,
                "model_domain": domain.tolist(),
            },
            "gp_parameters": {"theta_normalized": frozen.theta.tolist(),
                              "sigma2": frozen.sigma2,
                              "y_mean": frozen.ymean, "y_std": frozen.ystd,
                              "kernel": frozen.kernel},
            "gp_validation": verification,
            "boxes": records,
        }
        (args.output_dir / "comparison.json").write_text(json.dumps(document, indent=2))
        with (args.output_dir / "comparison.csv").open("w", newline="") as f:
            columns = ["box", "lower", "upper", "hiop_lb", "maingo_global_lb",
                       "delta_hiop_minus_maingo", "hiop_seconds", "maingo_seconds",
                       "maingo_iterations", "maingo_LBP_count", "maingo_retcode",
                       "hiop_error", "maingo_error", "hiop_sanity", "maingo_sanity",
                       "hiop_sampled_min", "maingo_sampled_min",
                       "hiop_sample_slack", "maingo_sample_slack"]
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for record in records:
                writer.writerow(record)
    print(f"\nResults saved under: {args.output_dir.resolve()}")
    print("* MAiNGO LBD is the global bound at the iteration cap; equality with the raw root LBP is unverified.")
    return 0 if all(not r["hiop_error"] and not r["maingo_error"] for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
