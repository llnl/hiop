#!/usr/bin/env python
# coding: utf-8
import numpy as np
import matplotlib.pyplot as plt

from hiopbbpy.problems import Problem, BraninProblem
from hiopbbpy.surrogate_modeling import smtKRG
from hiopbbpy.opt import BnBAlgorithm, BOAlgorithm, LCBacquisition, EIacquisition
from hiopbbpy.utils import MPIEvaluator
import argparse
import random
import time as time      
from pathlib import Path







def evaluate_gp_fit(problem, gp_model, n_test=10000, seed=12345,
                    make_plots=True, output_dir="gp_diagnostics",
                    batch_size=1000):
  """
  Evaluate GP prediction accuracy and uncertainty calibration
  using independent, space-filling test points.

  Parameters
  ----------
  problem : Problem
    Black-box objective with evaluate(), ndim, and xlimits.

  gp_model : smtKRG
    Trained Gaussian process surrogate.

  n_test : int
    Number of independent test points.

  seed : int
    Random seed for test point generation.

  make_plots : bool
    Whether to generate diagnostic plots.

  output_dir : str
    Directory for diagnostic output.

  batch_size : int
    Number of points evaluated per batch.

  Returns
  -------
  dict
    Prediction arrays and diagnostic metrics.
  """
  from scipy.stats import qmc, norm

  if n_test < 1 or batch_size < 1:
    raise ValueError("n_test and batch_size must be positive")

  output_dir = Path(output_dir)

  # --------------------------------------------------
  # Generate independent test points
  # --------------------------------------------------

  ndim = problem.ndim

  sampler = qmc.LatinHypercube(d=ndim, seed=seed)
  x_unit = sampler.random(n=n_test)

  lower = np.asarray(problem.xlimits[:, 0], dtype=float)
  upper = np.asarray(problem.xlimits[:, 1], dtype=float)

  x_test = lower + (upper - lower) * x_unit

  # --------------------------------------------------
  # Evaluate objective and GP in batches
  # --------------------------------------------------

  y_true = np.empty(n_test)
  mu = np.empty(n_test)
  var = np.empty(n_test)

  for start in range(0, n_test, batch_size):
    stop = min(start + batch_size, n_test)
    x_batch = x_test[start:stop]

    y_true[start:stop] = (
      problem.evaluate(x_batch).reshape(-1)
    )

    mu[start:stop] = (
      gp_model.mean(x_batch).reshape(-1)
    )

    var[start:stop] = (
      gp_model.variance(x_batch).reshape(-1)
    )

  if not np.all(np.isfinite(y_true)):
    raise RuntimeError("Nonfinite objective values")

  if not np.all(np.isfinite(mu)):
    raise RuntimeError("Nonfinite GP mean predictions")

  if not np.all(np.isfinite(var)):
    raise RuntimeError("Nonfinite GP predictive variances")

  # Allow small negative variances caused by roundoff.
  var_tol = 1e-12 * max(1.0, np.max(np.abs(var)))

  if np.any(var < -var_tol):
    raise RuntimeError("Significantly negative GP predictive variance")

  sigma = np.sqrt(np.maximum(var, 0.0))

  # --------------------------------------------------
  # Prediction accuracy
  # --------------------------------------------------

  error = y_true - mu
  abs_error = np.abs(error)

  rmse = np.sqrt(np.mean(error**2))
  mae = np.mean(abs_error)
  max_error = np.max(abs_error)

  ss_res = np.sum(error**2)
  ss_tot = np.sum((y_true - np.mean(y_true))**2)

  r2 = (
    1.0 - ss_res / ss_tot
    if ss_tot > 0.0
    else np.nan
  )

  # --------------------------------------------------
  # Standardized prediction errors
  # --------------------------------------------------

  # Avoid division by zero in nearly interpolated regions.
  sigma_floor = 1e-12 * max(
    1.0,
    float(np.std(y_true))
  )

  sigma_safe = np.maximum(sigma, sigma_floor)
  z = error / sigma_safe
  abs_z = np.abs(z)

  mean_z = np.mean(z)
  rms_z = np.sqrt(np.mean(z**2))
  max_abs_z = np.max(abs_z)

  frac_z_gt_2 = np.mean(abs_z > 2.0)
  frac_z_gt_3 = np.mean(abs_z > 3.0)

  # --------------------------------------------------
  # Empirical coverage
  # --------------------------------------------------

  coverage_68 = np.mean(abs_error <= sigma)
  coverage_95 = np.mean(abs_error <= 1.96 * sigma)
  coverage_99 = np.mean(abs_error <= 2.576 * sigma)

  # Full calibration curve.
  nominal_coverage = np.linspace(0.05, 0.99, 50)

  empirical_coverage = np.array([
    np.mean(
      abs_error <=
      norm.ppf((1.0 + c) / 2.0) * sigma
    )
    for c in nominal_coverage
  ])

  calibration_error = np.mean(
    np.abs(empirical_coverage - nominal_coverage)
  )

  # --------------------------------------------------
  # Diagnostics in promising objective regions
  # --------------------------------------------------

  # Select the best 10% of test points by true objective.
  # Appropriate for minimization problems.

  threshold = np.quantile(y_true, 0.10)
  promising = y_true <= threshold

  promising_rmse = np.sqrt(
    np.mean(error[promising]**2)
  )

  promising_coverage_95 = np.mean(
    abs_error[promising] <=
    1.96 * sigma[promising]
  )

  promising_mean_sigma = np.mean(
    sigma[promising]
  )

  # --------------------------------------------------
  # Print diagnostics
  # --------------------------------------------------

  print("\n" + "=" * 55)
  print("GP FIT DIAGNOSTICS")
  print("=" * 55)

  print(f"Test points:                 {n_test}")
  print(f"Input dimension:             {ndim}")

  print("\nPrediction accuracy")
  print("-" * 55)
  print(f"RMSE:                        {rmse:.6e}")
  print(f"MAE:                         {mae:.6e}")
  print(f"Maximum absolute error:      {max_error:.6e}")
  print(f"R-squared:                   {r2:.6f}")

  print("\nPredictive uncertainty")
  print("-" * 55)
  print(f"Mean predicted std:          {np.mean(sigma):.6e}")
  print(f"Median predicted std:        {np.median(sigma):.6e}")
  print(f"Minimum predicted std:       {np.min(sigma):.6e}")
  print(f"Maximum predicted std:       {np.max(sigma):.6e}")

  print("\nEmpirical coverage")
  print("-" * 55)
  print(f"Coverage 68% (target 68%):    {coverage_68:.4f}")
  print(f"Coverage 95% (target 95%):    {coverage_95:.4f}")
  print(f"Coverage 99% (target 99%):    {coverage_99:.4f}")
  print(f"Mean calibration error:      {calibration_error:.4f}")

  print("\nStandardized residuals")
  print("-" * 55)
  print(f"Mean z:                      {mean_z:.6e}")
  print(f"RMS z:                       {rms_z:.6e}")
  print(f"Maximum |z|:                 {max_abs_z:.6e}")
  print(f"Fraction |z| > 2:            {frac_z_gt_2:.4f}")
  print(f"Fraction |z| > 3:            {frac_z_gt_3:.4f}")

  print("\nPromising region (best 10%)")
  print("-" * 55)
  print(f"Objective threshold:         {threshold:.6e}")
  print(f"Number of test points:       {np.sum(promising)}")
  print(f"RMSE:                        {promising_rmse:.6e}")
  print(f"Coverage 95%:                {promising_coverage_95:.4f}")
  print(f"Mean predicted std:          {promising_mean_sigma:.6e}")

  print("=" * 55 + "\n")

  # --------------------------------------------------
  # Save diagnostic data
  # --------------------------------------------------

  if make_plots:
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.column_stack((
      x_test,
      y_true,
      mu,
      sigma,
      error,
      z
    ))

    header = (
      ",".join(f"x{i}" for i in range(ndim))
      + ",y_true,mu,sigma,error,z"
    )

    np.savetxt(
      output_dir / "gp_test_predictions.csv",
      data,
      delimiter=",",
      header=header,
      comments=""
    )

    # ----------------------------------------------
    # Plot 1: Absolute error versus predicted std
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(
      sigma,
      abs_error,
      s=8,
      alpha=0.35
    )

    upper_plot = max(
      np.max(sigma),
      np.max(abs_error)
    )

    reference = np.linspace(0.0, upper_plot, 200)

    ax.plot(
      reference,
      reference,
      "k--",
      label=r"$|e|=\sigma$"
    )

    ax.plot(
      reference,
      1.96 * reference,
      "r--",
      label=r"$|e|=1.96\sigma$"
    )

    ax.set_xlabel("GP predicted standard deviation")
    ax.set_ylabel("Absolute prediction error")
    ax.set_title("GP prediction error vs uncertainty")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
      output_dir / "error_vs_uncertainty.png",
      dpi=200
    )
    plt.close(fig)

    # ----------------------------------------------
    # Plot 2: Calibration curve
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
      nominal_coverage,
      empirical_coverage,
      "o-",
      label="GP empirical coverage"
    )

    ax.plot(
      [0.0, 1.0],
      [0.0, 1.0],
      "k--",
      label="Ideal calibration"
    )

    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("GP uncertainty calibration")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
      output_dir / "calibration_curve.png",
      dpi=200
    )
    plt.close(fig)

    # ----------------------------------------------
    # Plot 3: Standardized residual histogram
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 5))

    # Restrict display range so a few extreme
    # residuals do not obscure the distribution.
    z_plot = z[np.abs(z) <= 8.0]

    ax.hist(
      z_plot,
      bins=50,
      density=True,
      alpha=0.6,
      label="Standardized residuals"
    )

    z_ref = np.linspace(-8.0, 8.0, 400)

    ax.plot(
      z_ref,
      norm.pdf(z_ref),
      "k--",
      label="Standard normal"
    )

    ax.set_xlabel(r"Standardized residual $z$")
    ax.set_ylabel("Density")
    ax.set_title("GP standardized prediction errors")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
      output_dir / "standardized_residuals.png",
      dpi=200
    )
    plt.close(fig)

  # --------------------------------------------------
  # Return results
  # --------------------------------------------------

  return {
    "x_test": x_test,
    "y_true": y_true,
    "mu": mu,
    "sigma": sigma,
    "error": error,
    "z": z,
    "rmse": rmse,
    "mae": mae,
    "max_error": max_error,
    "r2": r2,
    "coverage_68": coverage_68,
    "coverage_95": coverage_95,
    "coverage_99": coverage_99,
    "calibration_error": calibration_error,
    "frac_z_gt_2": frac_z_gt_2,
    "frac_z_gt_3": frac_z_gt_3,
    "promising_rmse": promising_rmse,
    "promising_coverage_95": promising_coverage_95,
    "nominal_coverage": nominal_coverage,
    "empirical_coverage": empirical_coverage
  }













class QuadraticShift(Problem):
  """
  f(x) = ||x - c||^2
  - Global minimizer: x* = c
  - Global minimum:   f* = 0
  """
  def __init__(self, ndim=2, xlimits=None, c=None, constraints=[]):
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "QuadraticShift"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)

    # choose center if not provided
    if c is None:
      c = self.xlimits.mean(axis=1)
    self.c = np.asarray(c, dtype=float)
    assert self.c.shape == (ndim,), "c must be a {0:d}D point".format(ndim)

    # expose known solution for checking later
    # below is true when c is in xlimits
    self.x_star = self.c.copy()
    self.f_star = 0.0 

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    assert nx == self.ndim
    diff = x - self.c[None, :]
    y = np.sum(diff * diff, axis=1, dtype=float).reshape(ne, 1)
    return y

class PeriodicObjective(Problem):
  """
  f(x) = sum_{i in dim(x)} sin(2*pi * x_i)
  - Global minimizer: x* = (3/8,) * dim(x) + (1/2) * Z^{dim(x)}
  - Global minimum:   f* = -dim(x)
  """
  def __init__(self, ndim=2, xlimits=None, constraints=[], sleep_time=0.0):
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "Periodic"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)
    # expose known solution for checking later
        
    self.x_star = np.array([0.375,] * ndim)
    self.f_star = -1.0 * ndim

    # artificially increase the compute time required to 
    # evaluate the "black-box" periodic objective
    # sleep_time is the per-sample time required to evaluate
    # the "black-box" objective
    self.sleep_time = sleep_time

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, _ = x.shape
    time.sleep(ne * self.sleep_time) # sleep to artifically increase computational time to evaluate 
    y = np.sum(np.sin(4. * np.pi * x), axis=1).reshape(ne, 1)
    return y


class HartmannProblem(Problem):
  """
     Standard 6D Hartmann
  """
  def __init__(self, xlimits=None, constraints=[], sleep_time=0.0):
    ndim = 6
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "Hartmann"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)
    # expose known solution for checking later
    self.A = np.array([[10. , 3.0, 17. , 3.5, 1.7, 8.0],
                       [0.05, 10., 17. , 0.1, 8.0, 14.],
                       [3.0 , 3.5, 1.7 , 10., 17., 8.0],
                       [17. , 8.0, 0.05, 10., 0.1, 14.]])
    self.P = np.array([[1312., 1696., 5569., 124. , 8283., 5886.],
                       [2329., 4135., 8307., 3736., 1004., 9991.],
                       [2348., 1451., 3522., 2883., 3047., 6650.],
                       [4047., 8828., 8732., 5743., 1091., 381.0]])
    self.P = 1.e-4 * self.P
    self.alpha = np.array([1.0, 1.2, 3.0, 3.2])
    self.sleep_time = sleep_time

    
    #self.x_star = np.array([0.375,] * ndim)
    #self.f_star = -1.0 * ndim 

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    #y = np.sum(np.sin(4. * np.pi * x), axis=1).reshape(ne, 1)
    y = np.zeros(ne)
    for k in range(ne):
      time.sleep(self.sleep_time)
      for i in range(len(self.alpha)):
        y[k] += -1.0 * self.alpha[i] * np.exp( -1.0 * np.inner(self.A[i,:], (x[k] - self.P[i,:])**2.))
    y = y.reshape(ne, 1)
    return y


class HartmannLikeProblem(Problem):
  """
     6D Hartmann-like anisotropic mixture
  """
  def __init__(self, xlimits=None, constraints=[]):
    ndim = 6
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "HartmannLike"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)
    self.c1 = np.array([0.20, 0.25, 0.70, 0.70, 0.30, 0.40])
    self.c2 = np.array([0.75, 0.75, 0.20, 0.25, 0.75, 0.70])
    

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    y = np.zeros(ne)
    for k in range(ne):
      y[k] += 0.88 * np.exp(-18. * np.linalg.norm(x[k] - self.c1, 2)**2.)
      y[k] += 0.84 * np.exp(-18. * np.linalg.norm(x[k] - self.c2, 2)**2.)
      arg = -450. * ((x[k][0] - 0.72)**2. + (x[k][1] - 0.14)**2.)
      arg += -70. * sum( (x[k][2:] - 0.63)**2.)
      y[k] += 1.20 * np.exp(arg)
      y[k] *= -1.0
    y = y.reshape(ne, 1)
    return y

"""
global minimum -0.801264 at 2.204461 for mode # 1
global minimum -0.999900 at 1.569224 for mode # 2
global minimum -0.959006 at 1.286198 for mode # 3
global minimum -0.937941 at 1.924579 for mode # 4
global minimum -0.988775 at 1.720171 for mode # 5
global minimum -0.999110 at 1.569224 for mode # 6
global minimum -0.992231 at 1.452869 for mode # 7
global minimum -0.981497 at 1.754763 for mode # 8
"""
class MichalewiczObjective(Problem):
  """
  f(x) = sum_{i in dim(x)} sin(x_i) * [sin( i * x_{i}^2 / pi)]
  """
  def __init__(self, ndim=2, xlimits=None, m=10, constraints=[]):
    if xlimits is None:
      xlimits = np.array([[0.0, np.pi]] * ndim, dtype=float)
    name = "Michalewicz"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)
    # expose known solution for checking later
    self.m = m
    
    #self.x_star = np.array([0.375,] * ndim)
    #self.f_star = -1.0 * ndim 

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    scale = [i+1. for i in range(nx)]
    x_scaled = np.array([[xj[i] * scale[i] for i in range(nx)] for xj in x])
    assert x_scaled.shape == x.shape, "error in shaping x_scaled"
    y = -1. * np.sum(np.sin(x) * np.sin(x_scaled * x / np.pi)**(2. * self.m), axis=1).reshape(ne, 1)
    return y

class ShekelProblem(Problem):
  """
     4D Shekel-like rational multi-peak function
  """
  def __init__(self, xlimits=None, constraints=[], sleep_time=0.0):
    ndim = 4
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "Shekel"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)

    self.sleep_time = sleep_time
    self.alpha = np.array([0.92, 0.89, 0.87, 0.85, 1.25])
    c0 = np.array([0.15, 0.20, 0.80, 0.60])
    c1 = np.array([0.70, 0.20, 0.25, 0.80])
    c2 = np.array([0.25, 0.75, 0.30, 0.20])
    c3 = np.array([0.80, 0.70, 0.70, 0.30])
    c4 = np.array([0.62, 0.58, 0.66, 0.61])
    self.cs = [c0, c1, c2, c3, c4]
    self.Ds = []
    for i in range(4):
      self.Ds.append(5. * np.identity(ndim))
    self.Ds.append(18. * np.identity(ndim))
    

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    y = np.zeros(ne)
    for k in range(ne):
      time.sleep(self.sleep_time)
      for i in range(5):
        y[k] += self.alpha[i] / (1. + np.linalg.norm(self.Ds[i].dot(x[k] - self.cs[i]))**2.)
    y *= -1.0
    y = y.reshape(ne, 1)
    return y


class SparseActiveProblem(Problem):
  """
     10D Sparse-active-variable function
  """
  def __init__(self, xlimits=None, constraints=[]):
    ndim = 10
    if xlimits is None:
      xlimits = np.array([[0.0, 1.0]] * ndim, dtype=float)
    name = "SparseActive"
    super().__init__(ndim, xlimits, name=name, constraints=constraints)
    

  def _evaluate(self, x: np.ndarray) -> np.ndarray:
    ne, nx = x.shape
    y = np.zeros(ne)
    for k in range(ne):
      arg0 = -220. * ((x[k][0] - 0.64)**2. + (x[k][1] - 0.18) **2.0)
      arg1 = -18.0 * (x[k][0] + x[k][1] -1.)**2.0
      y[k] = 1.10 * np.exp(arg0) + 0.70 * np.exp(arg1) - 0.04 * sum((x[k][2:] - 0.5)**2.)
    y *= -1.0
    y = y.reshape(ne, 1)
    return y

class InvalidComputingModelError(RuntimeError):
    pass
  

if __name__ == "__main__":
  parser = argparse.ArgumentParser(prog='myprogram')
  parser.add_argument("--nx", type=int, default=2, help="dimension of problem")
  parser.add_argument("--boiter", type=int, default=2, help="BO iterations") 
  parser.add_argument("--bnbtol", type=float, default=0.01, help="abs tolerance for bnb optimizer")
  parser.add_argument("--relbnbtol", type=float, default=0.01, help="rel tolerance for bnb optimizer")
  parser.add_argument("--bnbmaxiter", type=int, default=1000, help="maximum number of bnb iterations") 
  parser.add_argument("--bnbmaxtime", type=float, default=180., help="maximum time for bnb opt") 
  parser.add_argument("--bnb", action=argparse.BooleanOptionalAction, type=bool, default=True, help="BnB or multistart")
  parser.add_argument("--nsamples", type=int, default=6, help="number of initial samples")
  parser.add_argument("--gp_kernel", type=str, default="se", help="GP kernel: se, matern12, matern32, or matern52")
  parser.add_argument("--nretraingp", type=int, default=1, help="number of BO iterations after which the GP is fully retrained")
  parser.add_argument("--bo_batch_size", type=int, default=1, help="Number of batches used by the batched BO algorithm")
  parser.add_argument("--bo_bnb_batch_max_add", type=int, default=1, help="Number of batches added to the GP by the batched BO algorithm")
  parser.add_argument("--seed", type=int, default=42, help="random seed")
  parser.add_argument("--problem", type=str, default="Periodic", help="black-box objective") 
  parser.add_argument("--make_plts", action=argparse.BooleanOptionalAction, type=bool, default=False, help="create plots or not")
  parser.add_argument("--save_data", action=argparse.BooleanOptionalAction, type=bool, default=False, help="save data or not")
  parser.add_argument("--optmode", type=int, default=5, help="LCB convex relaxation strategy")
  parser.add_argument("--mpimode", action=argparse.BooleanOptionalAction, type=bool, default=False, help="enable MPI parallelism and use MPI_COMM_WORLD.Get_size()-1 workers.")
  parser.add_argument("--num_workers", type=int, default=0, help="specify number of workers for non-mpimode with default value zero in which case multiprocessing.cpu_count()-1 will be used.") 
  parser.add_argument("--bnb_warmstart", action=argparse.BooleanOptionalAction, type=bool, default=False, help="use a partition of BnB node from previous iteration to initialize BnB search.")
  parser.add_argument("--bnb_warmstart_nodes", type=int, default=1, help="max number of BnB nodes the warmstart partition should have")
  parser.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, type=bool, default=False, help="build and print diagnostics")
  args = parser.parse_args()

  executor = None
  if args.mpimode:
    # for MPI mode the number of workers will be MPI_COMM_WORLD.Get_size()-1
    #
    # Examples of srun commands with 64 MPI workers on node and on two nodes
    # srun -N1 -n65 python -u -m mpi4py.futures BnBBoDriverEX_clean.py --mpimode [remaining_options]
    # srun -N2 -n65 python -u -m mpi4py.futures BnBBoDriverEX_clean.py --mpimode [remaining_options]
    
    if args.num_workers>0:
      raise ValueError("option --num_workers should not be used or should be zero with --mpimode")
    from mpi4py import MPI
    from mpi4py.futures import MPIPoolExecutor
    import sys
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if rank != 0:
      MPIPoolExecutor()  # Workers enter executor loop
      sys.exit(0)

    # Master (rank 0) continues here
    executor = MPIPoolExecutor()
  else:
    # for non-MPI mode one can specify the number of workers. Ideally this should be set
    # to total number of cores/threads minus 1
    #
    # Example of srun command with 64 workers 
    # srun -n1 -c65 python -u BnBBoDriverEX_clean.py  --num_workers 64 [remaining_options]
    
    from concurrent.futures import ProcessPoolExecutor
    if args.num_workers>0:
      executor = ProcessPoolExecutor(max_workers=args.num_workers)

    try:
      from mpi4py import MPI
      comm = MPI.COMM_WORLD
      num_ranks = comm.Get_size()
      if num_ranks > 1:
        raise InvalidComputingModelError("Multiple MPI ranks detected without option --mpimode being specified.")
    except InvalidComputingModelError:
      raise
    except Exception:
      pass
    
  nx = args.nx # dimension of the problem
  boiter = args.boiter
  bnbtol = args.bnbtol # tolerance for bnb optimizer
  relbnbtol = args.relbnbtol
  bnbmaxiter = args.bnbmaxiter
  bnbmaxtime = args.bnbmaxtime
  batch_size = args.bo_batch_size
  bo_bnb_batch_max_add = args.bo_bnb_batch_max_add
  if bo_bnb_batch_max_add>batch_size or bo_bnb_batch_max_add<1:
    raise ValueError("Invalid value for input argument 'bo_bnb_batch_max_add': must be 1 <= bo_bnb_batch_max_add <= batch_size")
  
  randseed = args.seed
  n_samples = args.nsamples
  gp_kernel = args.gp_kernel
  problem_name = args.problem
  make_plts = args.make_plts
  random.seed(randseed)
  np.random.seed(randseed)
  save_data = args.save_data

  acquisition_type = 'LCB' 
  BnB = args.bnb
  assert problem_name in ["QuadraticShift", "Periodic", "Michalewicz", "Branin", "Hartmann", "HartmannLike", "Shekel", "SparseActive"], "unrecognized problem name"
  
  if problem_name == "QuadraticShift":
    c = 0.5 * np.ones(nx) #np.linspace(0.25, 0.75, num=nx)
    problem = QuadraticShift(ndim=nx, c=c)
  elif problem_name == "Periodic":
    problem = PeriodicObjective(ndim=nx)
  elif problem_name == "Michalewicz":
    problem = MichalewiczObjective(ndim=nx)
  elif problem_name == "Branin":
    problem = BraninProblem()
  elif problem_name == "HartmannLike":
    problem = HartmannLikeProblem()
  elif problem_name == "Shekel":
    problem = ShekelProblem()
  elif problem_name == "SparseActive":
    problem = SparseActiveProblem()
  else:
    problem = HartmannProblem()
  
  # overwrite the problem dim if Branin or Hartmann
  if problem.name in ["Branin", "Hartmann", "HartmannLike", "Shekel", "SparseActive"]:
    nx = problem.ndim
  problem.set_constraints([])  

  problem.set_seed(randseed)
  x_train = problem.sample(n_samples)
  y_train = problem.evaluate(x_train)


  theta = 1.  # hyperparameter for GP kernel
  fix_theta = False
  theta_bounds = [0.05, 5]

  pow_exp_power = 2.0 #1. or 2., only relevant for pow_exp kernel
  corr = "pow_exp" #"matern52" # "pow_exp", "matern32", "matern52"
  if gp_kernel == "matern12":
    pow_exp_power = 1.0
  elif gp_kernel == "matern32" or gp_kernel == "matern52":
    corr = gp_kernel
  else:
    if gp_kernel != "se":
      raise ValueError("Unexpected value for input argument 'gp_kernel'")

  eval_noise = False

  hyper_opt="Cobyla" #More robust, derivative-free hyperparameter optimization
  #hyper_opt="TNC" # Faster/default, but more sensitive
  # hyper_opt="NoOp" # Freeze theta at theta0, useful for debugging BnB/Clarabel issues
  if fix_theta:
    hyper_opt="NoOp"
 
  nugget = 1e-12

  gp_model = smtKRG(theta, problem.xlimits, nx, corr=corr, pow_exp_power=pow_exp_power, eval_noise=eval_noise, fix_theta=fix_theta, theta_bounds=theta_bounds, hyper_opt=hyper_opt, nugget=nugget)
  gp_model.train(x_train, y_train)
  
  #x_test = problem.sample(100)

  #mu_before = gp_model.mean(x_test)
  #var_before = gp_model.variance(x_test)
  #variance_factors = [1.0]#, 2.0, 4.0]
  #sm = gp_model.surrogatesmt
  #init_sig2 = np.asarray(sm.optimal_par["sigma2"], dtype=float).copy()
  #for variance_factor in variance_factors:
  #  print("variance factor:", variance_factor)
  #  sm.optimal_par["sigma2"] = variance_factor * init_sig2

  #  print("Physical theta:", gp_model.get_physical_theta())
  #  print("Physical beta:", gp_model.get_physical_beta())
  #  print("Process variance:", sm.optimal_par["sigma2"])
  #  print("Training output variance:", np.var(y_train))

  #  mu_after = gp_model.mean(x_test)
  #  var_after = gp_model.variance(x_test)

  #  print("Mean unchanged:", np.allclose(mu_before, mu_after))
  #  print("variance ratio:", np.mean(var_after / var_before))
  #
  #  throwaway = evaluate_gp_fit(problem, gp_model)
  #sm.optimal_par["sigma2"] = init_sig2.copy()
  #exit()


  beta = 3
  if acquisition_type == 'LCB':
    acqf = LCBacquisition(gp_model, beta=beta)
  else:
    acqf = EIacquisition(gp_model)

  save_data_dir = 'data08122026/'
  # problems with fixed dim or not
  if problem.name in ["Branin", "Hartmann", "HartmannLike", "Shekel", "SparseActive"]:
    save_data_dir = save_data_dir + problem.name + '/'
  else:
    save_data_dir = save_data_dir + problem.name + 'dim' + str(nx) + '/'
  Path(save_data_dir).mkdir(parents=True, exist_ok=True)
  bnb_solver_options = {
      'epsilon_prune' : 1.e-12,
      'abs_tol' : bnbtol,
      'rel_tol' : relbnbtol,
      'epsilon_diam' : bnbtol / 100.,
      'max_iter': bnbmaxiter,
      'max_bnbtime': bnbmaxtime,
      'pure_BBS' : True,
      'synchronous' : False,
      'save_data' : save_data,
      'save_data_dir' : save_data_dir,
      'acqf_ub_solver': 'IPOPT',
      'min_diameter': 0.001,
      'opt_mode': args.optmode,
      'random_seed': randseed,
      'bnb_warmstart': args.bnb_warmstart,
      'bnb_warmstart_nodes': args.bnb_warmstart_nodes,
      'diagnostics' : args.diagnostics,
  }
  bnb_solver_options['node_evaluator'] = MPIEvaluator(function_mode=False, executor=executor, task_name="BO_BNB_NODE", profiling=False)
  
  if problem.name == "Michalewicz":
    bnb_solver_options['min_diameter'] *= np.pi

  options = {
    'acquisition_type' : acquisition_type,
    'LCB_beta': beta,
    'bo_maxiter' : boiter, 
    # Number of evaluated BnB-CV batch points actually assimilated into the GP at each BO iteration.
    'bnb_batch_max_add': bo_bnb_batch_max_add,
    'batch_size' : batch_size,
    'opt_solver' : 'SLSQP',
    'bnb_warmstart' : args.bnb_warmstart,
    'nretraingp' : args.nretraingp,
    'bnb_affordable_lcb_transfer': False,
  }
  if BnB:
    options['opt_solver'] = 'BnB'
    options['solver_options'] = bnb_solver_options 
    options['bnb_batch_method'] = "conditional_variance" #CV
    options['bnb_batch_options'] = { "delta": 0.25, # absolute; None uses the final absolute BnB gap 
                                     "noise_variance": 0.0,
                                     "duplicate_tol": 1.e-2, #duplicates and training points exclusion radius
                                     "variance_rtol": 1.e-2, #min variance for selecting batch candidates with CV 
                                     "exclude_training": False,
                                     "require_full": False}  # error out if batch_size cannot be honored #fixme remove this
    
  options['executor'] = executor
  options['obj_evaluator'] = MPIEvaluator(function_mode=True, executor=executor, task_name="BO_OBJ", profiling=False)
  if BnB:
    options['opt_evaluator'] = MPIEvaluator(function_mode=True, executor=executor, task_name="BO_OPT", profiling=False)
  else:
    options['opt_evaluator'] = MPIEvaluator(function_mode=False, executor=executor, task_name="BO_OPT", profiling=False)
    
  start_time = time.perf_counter()
  bo = BOAlgorithm(problem, gp_model, x_train, y_train, options=options)
  bo.optimize()
  end_time = time.perf_counter()
  print(f"Elapsed time: {end_time - start_time} seconds")
  print(bo.best_y_nobj_eval_pairs)

  best_y_pair_file_name = "data11172026/besty_vs_nobj_evals_"
  if BnB:
    best_y_pair_file_name += "bnb_maxboxes_" + str(bnbmaxiter)
  else:
    best_y_pair_file_name += "multistart"
  best_y_pair_file_name += "_seed" + str(randseed) + ".dat"
  np.savetxt(best_y_pair_file_name, bo.best_y_nobj_eval_pairs)

  #x_bo = bo.getOptimizationHistory()[0]
  #x_train_superset = np.concatenate((x_train, x_bo), axis=0)

  #optimal_thetas = []
  #
  #if nx == 1:
  #  X = np.linspace(problem.xlimits[:,0], problem.xlimits[:,1], num=100)
  #  Yobj = problem.evaluate(X) 
  #if not BnB:
  #  save_data_dir = save_data_dir + 'multistart_'

  #if save_data:
  #  acqf_min_vals = []
  #  for i in range(boiter):
  #    x_train2 = x_train_superset[:(-boiter+i)*batch_size]
  #    y_train2 = problem.evaluate(x_train2)
  #    gp_model2 = smtKRG(theta, problem.xlimits, nx, pow_exp_power=pow_exp_power, eval_noise=eval_noise, fix_theta=fix_theta, theta_bounds=theta_bounds, hyper_opt=hyper_opt)
  #    gp_model2.train(x_train2, y_train2)
  #    optimal_thetas.append(gp_model2.surrogatesmt.optimal_theta)
  #    if acquisition_type == "LCB":
  #      acqf2 = LCBacquisition(gp_model2, beta=beta)
  #    else:
  #      acqf2 = EIacquisition(gp_model2)
  #    for k in range(batch_size):
  #      acqf_min_vals.append(acqf2.evaluate(np.atleast_2d(x_bo[i*batch_size + k]))[0][0])
  #    if not make_plts:
  #      continue
  #    if nx == 1 and save_data:
  #      Y_acqf2 = [acqf2.evaluate(x)[0] for x in X]
  #      x_batch = np.array([x_bo[k] for k in range(i*batch_size, (i+1)*batch_size)])
  #      y_batch = acqf2.evaluate(np.atleast_2d(x_batch))
  #      plt.plot(X, Y_acqf2,'k--', label=r''+acquisition_type+'$(x)$')
  #      plt.plot(x_batch, y_batch, r'r*', markersize=12, label=r'batch minimizer')
  #      plt.xlabel("x")
  #      plt.legend()
  #      plt.title(r""+acquisition_type+"$(x)$ at BO iteration {0:d}".format(i))
  #      plt.savefig(save_data_dir + "acqf_BOit"+str(i)+".png")
  #      plt.close()
  #      # plot the GP
  #      muX = gp_model2.mean(X)
  #      sigmaX = np.sqrt(gp_model2.variance(X))
  #      plt.plot(X, Yobj, 'k', label=r'$f(x)$')
  #      plt.plot(X, muX, 'r--', label=r'$\mu(x)$')
  #      plt.fill_between(X.flatten(), (muX-sigmaX).flatten(), (muX + sigmaX).flatten(),
  #                       label=r'$\tilde{f}$ confidence region', alpha=0.25)
  #      plt.scatter(x_train2, y_train2, marker='o', s=30, c='magenta', label='training points')
  #      plt.xlabel("x")
  #      plt.legend()
  #      plt.savefig(save_data_dir + "GP_BOit" + str(i) + ".png")
  #      plt.close()
  #      dmuX = gp_model2.mean_gradient(X)
  #      #dvarianceX = gp_model2.variance_gradient(X)
  #      plt.plot(X.flatten(), dmuX.flatten())
  #      plt.scatter(x_train2, y_train2, marker='o', s=30, c='magenta', label='training points')
  #      plt.xlabel("x")
  #      plt.savefig(save_data_dir + "dmean" + str(i) + ".png")
  #      plt.close()
  #    elif nx == 2: 
  #      l = problem.xlimits[:, 0].astype(float)
  #      u = problem.xlimits[:, 1].astype(float)
  #      X1D = [np.linspace(l[k], u[k],  100) for k in range(nx)]
  #      Xx, Xy = np.meshgrid(X1D[0], X1D[1])
  #      Z = np.array([[acqf2.evaluate(np.atleast_2d([Xx[k, j], Xy[k, j]])).flatten()[0] for j in range(Xx.shape[1])] for k in range(Xx.shape[0])])
  #      plt.contourf(Xx, Xy, Z, levels=40, cmap='viridis')
  #      # x, y points from BO batch
  #      xpts_batch = np.array([x_bo[j][0] for j in range(i*batch_size, (i+1)*batch_size)])
  #      ypts_batch = np.array([x_bo[j][1] for j in range(i*batch_size, (i+1)*batch_size)])
  #      plt.plot(xpts_batch, ypts_batch, r'r*', markersize=12)
  #      plt.xlabel(r'$x$')
  #      plt.ylabel(r'$y$')
  #      plt.colorbar(label=r'$\varphi(x,y)$, acquisition function')
  #      plt.savefig(save_data_dir + "acqf_BOit"+str(i)+".png")
  #      plt.close()
  #  np.savetxt(save_data_dir + 'optimal_thetas.dat', optimal_thetas)
  #  np.savetxt(save_data_dir + 'bnb_branches.dat', bo.bnb_num_branch_hist)
  #  np.savetxt(save_data_dir + 'bohist_xpts.dat', x_bo)
  #  np.savetxt(save_data_dir + 'init_xtrain.dat', x_train)
  #  np.savetxt(save_data_dir + 'init_obj.dat', y_train)
  #  np.savetxt(save_data_dir + 'bohist_obj.dat', problem.evaluate(x_bo))
  #  np.savetxt(save_data_dir + 'acqf_min_vals.dat', acqf_min_vals)
  #  if nx == 2 and make_plts:
  #    l = problem.xlimits[:, 0].astype(float)
  #    u = problem.xlimits[:, 1].astype(float)
  #    X1D = [np.linspace(l[i], u[i], 100) for i in range(nx)]
  #    Xx, Xy = np.meshgrid(X1D[0], X1D[1])
  #    Z = np.array([[problem.evaluate(np.atleast_2d([Xx[i, j], Xy[i, j]])).flatten()[0] for j in range(Xx.shape[1])] for i in range(Xx.shape[0])])
  #    plt.contourf(Xx, Xy, Z, levels=40, cmap='viridis')
  #    plt.plot((x_bo.T)[0], (x_bo.T)[1], r'r*', markersize=12, label = "BO samples")
  #    plt.plot(x_train[:,0], x_train[:,1], r'k*', markersize=12, label= "Initial samples")
  #    plt.xlabel(r'$x$')
  #    plt.ylabel(r'$y$')
  #    plt.colorbar(label=r'$f(x,y)$, objective function')
  #    plt.legend()
  #    plt.savefig(save_data_dir + "obj.png")
  #    plt.close()
