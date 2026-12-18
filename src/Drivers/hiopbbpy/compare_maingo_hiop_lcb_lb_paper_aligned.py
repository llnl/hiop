#!/usr/bin/env python3
"""Paper-aligned lower-bound comparison: Schweidtmann et al. (2021) vs HiOpBBpy.

This is a *methodology* comparison on frozen Branin/SMT GP data, NOT a
reproduction of the published paper's actual experiment/data/results.

Core choices matching the reduced-space methodology of the paper:
  * optimize only the original input variables (no lifted GP variables)
  * use MAiNGO's native covariance-function intrinsic envelopes
  * use native sqr(dx) for nonnegative squared distances (interval-safe)
  * use MAiNGO's native af_lcb(mu, sigma, kappa)
  * express GP variance via k(x,X) @ K^{-1} @ k(X,x), per paper Eq. (2)
  * no custom mean or variance upper caps / analytical tightening
  * squared covariance distances use sqr() to preserve nonnegative ranges
  * one visited MAiNGO BnB node, log iterations/LBP count

Two distinct GP posterior models are supported:
  ordinary: Same SMT constant-trend / ordinary-kriging predictive mean AND
            predictive variance as HiOpBBpy (with GLS mean correction).
            Only this mode permits numerical *paired* HiOp comparison.
  paper:    Same frozen SMT mean, but known-mean predictive variance from
            Eq. (2) of Schweidtmann et al. (2021). This is NOT the same
            acquisition function as HiOpBBpy; requires --only-maingo.
            Subtracting the frozen constant trend corresponds to a zero-mean
            GP with centered training outputs, with physical mean restored.

IMPORTANT DIFFERENCES FROM A REPRODUCTION OF SCHWEIDTMANN ET AL.:
  * Uses SMT model coefficients, not the published MeLOn training/export path.
  * SMT Matérn kernels are separable products; the paper uses weighted-radial
    Matérn functions. SE kernels agree in d>1 (after scaling).
  * The published paper's BO application illustrates EI, whereas here LCB.
  * MAiNGO get_final_LBD after BAB_maxIterations=1 is a *global* bound at
    termination, not yet verified as the exact unmodified root LBP value.
  * No solver runtimes or accuracy are claimed before actual environment tests.

Install in the same Python environment: HiOpBBpy, SMT, maingopy, scipy,
NumPy, and CVXPY/HiOpBBpy required solvers (unless --only-maingo,
which still requires HiOpBBpy/SMT to construct the frozen surrogate).

Example:
 python compare_maingo_hiop_lcb_lb_paper_aligned.py --kernel se \
   --ntrain 20 --seed 0 --beta 3 --include-quadrants --maingo-logs \
   --output-dir paper_aligned_matched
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
                   component="lcb"):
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
        if len(optvars) != self.ndim:
            raise ValueError("MAiNGO dimension mismatch")
        if posterior not in ("ordinary", "paper"):
            raise ValueError(f"Unknown posterior model {posterior}")
        r = []
        for i in range(self.ntrain):
            # Correlations in SMT's normalized x coordinate convention.
            if self.kernel in ("pow_exp", "squar_exp", "abs_exp"):
                power = (self.power if self.kernel == "pow_exp" else
                         (2.0 if self.kernel == "squar_exp" else 1.0))
                if power == 2.0:
                    d = 0.
                    for j in range(self.ndim):
                        dx = (optvars[j] - float(self.xtrain[i,j])) / float(self.xscale[j])
                        # Use the intrinsic square: interval(dx * dx) can
                        # contain negative values when dx spans zero, even
                        # though dx**2 is always nonnegative. Covariance
                        # intrinsics require an argument with range >= 0.
                        d = d + (2.*float(self.theta[j])) * mai.sqr(dx)
                    r.append(mai.covar_sqrexp(d))
                else:
                    # Separable exponential (SMT pow_exp p=1).
                    corr = 1.
                    for j in range(self.ndim):
                        dx = (optvars[j] - float(self.xtrain[i,j])) / float(self.xscale[j])
                        t = float(self.theta[j]) * dx
                        corr = corr * mai.covar_matern_1(mai.sqr(t))
                    r.append(corr)
            else:
                # Unlike the paper's radial Matern, SMT Matern is separable.
                corr = 1.
                for j in range(self.ndim):
                    dx = (optvars[j] - float(self.xtrain[i,j])) / float(self.xscale[j])
                    t = float(self.theta[j]) * dx
                    if self.kernel == "matern32":
                        corr = corr * mai.covar_matern_3(mai.sqr(t))
                    else:
                        corr = corr * mai.covar_matern_5(mai.sqr(t))
                r.append(corr)
        # The fitted constant trend is a frozen parameter. Subtracting it
        # from training outputs gives the paper's zero-mean GP mean equation.
        mu = self.ymean + self.ystd * (
            self.beta0 + sum(float(self.gamma[i]) * r[i] for i in range(self.ntrain)))
        if component == "mean":
            return mu

        # k^T R^{-1} k, with r in *correlation* rather than covariance units.
        inv_r = [sum(float(self.Rinv[i,j]) * r[j] for j in range(self.ntrain))
                 for i in range(self.ntrain)]
        quadratic = sum(r[i] * inv_r[i] for i in range(self.ntrain))
        if posterior == "paper":
            # Schweidtmann et al. (2021), Eq. (2), with fixed mean.
            variance = self.sigma2 * (1. - quadratic)
        else:
            # SMT ordinary kriging has an additional GLS mean-estimation
            # correction absent from the original paper's Eq. (2).
            trend = 1. - sum(float(self.ones_Rinv[i]) * r[i]
                             for i in range(self.ntrain))
            variance = self.sigma2 * (
                1. - quadratic + trend*trend/float(self.ones_denominator))
        variance = mai.lb_func(variance, 0.)
        std = mai.sqrt(variance)
        if component == "neg_std":
            return -float(beta) * std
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
        def lb_func(value, lower):
            if value < lower - 1e-9*max(1., abs(value)):
                raise ArithmeticError(f"Negative symbolic posterior variance: {value}")
            return max(value, lower)  # compensate only for roundoff in scalar test

    eval_points = rng.uniform(lower, upper, (min(64, npoints), frozen.ndim))
    # Validate exact expression used in MAiNGO, with numerical scalar operations.
    lcb_expr = np.asarray([frozen.maingo_lcb(pt, ScalarOps, beta,
                  posterior=posterior) for pt in eval_points], float)
    lcb_exact = frozen.numeric_lcb(eval_points, beta, posterior)
    expr_err = float(np.max(np.abs(lcb_expr - lcb_exact)))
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
        "ordinary_vs_paper_max_variance_difference": float(np.max(correction)),
        "note": ("This posterior is identical to SMT's ordinary kriging" if
                 posterior == "ordinary" else
                 "This predictive variance differs from SMT's ordinary-kriging variance"),
    }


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
                posterior=args.posterior,
                component=args.maingo_component,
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
                            component="lcb", posterior="ordinary"):
    if lb is None:
        return None
    rng = np.random.default_rng(seed)
    points = rng.uniform(box["lower"], box["upper"], (nsamples, frozen.ndim))
    points = np.vstack([points, box["lower"], box["upper"],
                        0.5*(box["lower"]+box["upper"])])
    if component == "lcb":
        vals = frozen.numeric_lcb(points, beta, posterior=posterior)
    else:
        mu, var = frozen.numeric_mean_variance_model(points, posterior)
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
    p.add_argument("--posterior", choices=["ordinary", "paper"], default="ordinary",
                   help="ordinary: match HiOp/SMT; paper: known-mean variance (MAiNGO-only)")
    p.add_argument("--ack-separable-matern", action="store_true",
                   help="Acknowledge SMT Matern is separable, unlike paper's radial Matern")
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
    if args.posterior == "paper" and not args.only_maingo:
        p.error("--posterior paper changes the acquisition function; use --only-maingo. "
                "HiOpBBpy's SMT relaxation assumes ordinary kriging.")
    if args.kernel.startswith("matern") and not args.ack_separable_matern:
        p.error("SMT Matern kernels are separable, while the paper uses radial Matern. "
                "Add --ack-separable-matern to compare identical SMT kernels, not exact paper kernels.")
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
        gp, frozen, args.beta, lower, upper, args.validation_points, args.seed,
        args.posterior)
    print("GP posterior / scalar MAiNGO LCB expression checks passed:", verification, flush=True)
    print("Posterior model:", args.posterior, "objective:", args.maingo_component,
          "; native kernel and acquisition intrinsics ON; extra variance/mean caps OFF",
          flush=True)
    if args.posterior == "paper":
        print("NOTE: Published known-mean variance differs from HiOpBBpy/SMT ordinary kriging",
              flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "frozen_smt_gp.npz",
                        training_x=xtrain, training_y=ytrain, theta=frozen.theta,
                        x_offset=frozen.xoffset, x_scale=frozen.xscale,
                        C=frozen.C, Q=frozen.Q, G=frozen.G,
                        gamma=frozen.gamma, beta0=frozen.beta0,
                        sigma2=frozen.sigma2, y_mean=frozen.ymean,
                        y_std=frozen.ystd, lcb_beta=args.beta,
                        kernel=np.array(args.kernel),
                        posterior=np.array(args.posterior),
                        Rinv=frozen.Rinv, ones_Rinv=frozen.ones_Rinv,
                        ones_denominator=frozen.ones_denominator)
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
                                                args.seed+index, args.sanity_points,
                                                posterior=args.posterior)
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
                                                component=args.maingo_component,
                                                posterior=args.posterior)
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
        def fmt(value, spec):
            return format(float(value), spec) if value is not None else "N/A"
        print(f'{row["box"]:<16s} '
              f'{fmt(a,".10g"):>19s} '
              f'{fmt(b,".10g"):>19s} '
              f'{fmt(row["delta_hiop_minus_maingo"],".6g"):>13s} '
              f'{str(row["maingo_LBP_count"]) if row["maingo_LBP_count"] is not None else "-":>10s}',
              flush=True)
        records.append(row)
        # Write partial results after each box, so failures do not destroy data.
        document = {
            "method": "paper-aligned MAiNGO/MC++ native GP kernel and LCB intrinsics, matrix covariance; HiOp box LB for matched ordinary-kriging only",
            "reference": "Schweidtmann et al., Mathematical Programming Computation 13 (2021), Eqs (1)-(2), Section 4",
            "maingo_root_relaxation_confirmed": False,
            "maingo_expression_model": "native covariance intrinsics + native LCB; reduced space; explicit r^T Rinv r; not MeLOn GP object",
            "nonstandard_tightening": "none (except variance>=0 domain for sqrt)",
            "covariance_distance_expression": "intrinsic sqr for nonnegative squared distances",
            "posterior": args.posterior,
            "gp_model_matched_across_solvers": args.posterior == "ordinary",
            "kernel_matches_paper_multidimensional_form": args.kernel == "se",
            "scientific_caveat": (
                "MAiNGO get_final_LBD after one visited node is a global lower bound; "
                "unmodified root LBP equality not established. This is not the authors' "
                "MeLOn model and is not a reproduction of their published EI experiment."
            ),
            "software_versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "maingopy": _installed_version("maingopy"),
                "smt": _installed_version("smt"),
                "scipy": _installed_version("scipy"),
            },
            "settings": {
                "problem": "Branin", "ntrain": args.ntrain, "seed": args.seed,
                "kernel": args.kernel, "lcb_beta": args.beta,
                "hiop_opt_mode": args.hiop_opt_mode,
                "maingo_max_iterations": args.maingo_max_iterations,
                "maingo_component": args.maingo_component,
                "maingo_native_covariance": True,
                "maingo_native_lcb": True,
                "posterior": args.posterior,
                "extra_mean_or_variance_caps": False,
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
