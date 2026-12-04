'''
A subclass of GaussianProcess that implements a Kriging surrogate model using package SMT

Authors:    Tucker Hartland <hartland1@llnl.gov>
            Nai-Yuan Chiang <chiang7@llnl.gov>
            Cosmin G. Petra <petra1@llnl.gov>
'''

import numpy as np
from .gp import GaussianProcess
from smt.surrogate_models import KRG
from smt.design_space import DesignSpace 
from smt.utils.misc import standardization
from scipy.linalg import solve_triangular

def _smt_input_power(sm):
  """Conversion exponent between SMT-normalized and raw theta."""
  corr = str(sm.options["corr"]).lower()

  if corr == "pow_exp":
    return float(sm.options["pow_exp_power"])
  if corr == "squar_exp":
    return 2.0
  if corr in ("abs_exp", "matern12", "matern32", "matern52",):
    return 1.0

  raise NotImplementedError(f"Cannot preserve the prior for corr={corr}")


class smtKRG(GaussianProcess):
  def __init__(self, theta0, xlimits, ndim, corr="pow_exp", pow_exp_power=1.0, noise0=0.0, nugget = 100. * np.finfo(np.double).eps, random_state=None, hyper_opt="TNC", eval_noise=False, fix_theta = False, theta_bounds=[0.1,10.]):
    super().__init__(ndim, xlimits)
    if random_state is None:
      random_state = 42
    design_space = DesignSpace(xlimits, seed=random_state)
    if fix_theta:
      theta_bounds = [theta0-1.e-8, theta0+1.e-8]
      assert hyper_opt == "NoOp", "fix_theta=True should be used with hyper_opt='NoOp'"

    self._full_hyper_opt = hyper_opt
    self.surrogatesmt = KRG(design_space=design_space,
                            print_global=False,
                            noise0=[noise0],
                            eval_noise=False,
                            corr=corr,
                            pow_exp_power=pow_exp_power,
                            hyper_opt=hyper_opt,
                            theta0 = [theta0] * ndim,
                            nugget=nugget,
                            theta_bounds=theta_bounds)
    self.trained = False

  def mean(self, x):
    if not self.trained:
      raise ValueError("must train kriging model before utilizing it to predict mean or variances")
    return self.surrogatesmt.predict_values(x)

  def variance(self, x):
    if not self.trained:
      raise ValueError("must train kriging model before utilizing it to predict mean or variances")
    return self.surrogatesmt.predict_variances(x)

  def get_physical_theta(self):
    sm = self.surrogatesmt
    theta = np.asarray(sm.optimal_theta, dtype=float).reshape(-1)
    scale = np.asarray(sm.X_scale, dtype=float).reshape(-1)
    power = _smt_input_power(sm)
    return theta / scale ** power
  def get_physical_beta(self):
    """
    Return the GP regression mean in physical output coordinates.
  
    Currently supports constant regression and scalar-valued outputs.
    """
    if not self.trained:
      raise RuntimeError("GP must be trained before accessing physical beta")
  
    sm = self.surrogatesmt
  
    if sm.options["poly"] != "constant":
      raise NotImplementedError(
        "get_physical_beta currently supports constant regression only"
      )
  
    beta = float(np.asarray(sm.optimal_par["beta"]).item())
    y_mean = float(np.asarray(sm.y_mean).item())
    y_std = float(np.asarray(sm.y_std).item())
  
    return y_mean + y_std * beta



  def train(self, x, y, *, optimize_theta=True, theta_bounds=None,
            preserve_covariance_hyperparameters=False,
            preserve_prior_mean=False):
    """
    Refit the GP.
  
    preserve_covariance_hyperparameters=True preserves:
      * kernel parameters in physical input coordinates,
      * physical process variance sigma2,
      * nugget.

    The regression mean is re-estimated unless preserve_prior_mean=True

    preserve_prior_mean=True additionally preserves the physical
    constant regression mean

    The correlation matrix and posterior coefficients are 
    recomputed using the updated training data.

    Note: Fixed-mean predictive variance is not yet implemented
    consistently in SMT.
    """
  
    if theta_bounds is not None and not optimize_theta:
      raise ValueError("Changing theta bounds requires theta optimization")
  
    if preserve_covariance_hyperparameters and optimize_theta:
      raise ValueError("preserve_covariance_hyperparameters and optimize_theta are mutually exclusive")
  
    if preserve_covariance_hyperparameters and not self.trained:
      raise ValueError("A previous fit is required to preserve covariance hyperparameters")

    if preserve_prior_mean and not preserve_covariance_hyperparameters:
      raise ValueError("preserve_prior_mean=True requires preserve_covariance_hyperparameters=True")
  
    sm = self.surrogatesmt
  
    if preserve_prior_mean and sm.options["poly"] != "constant":
      raise NotImplementedError(
        "Fixed physical prior mean currently requires constant regression"
      )
  
    configured_bounds = np.asarray(
      sm.options["theta_bounds"], dtype=float
    ).copy()
  
    if theta_bounds is not None:
      bounds = np.asarray(theta_bounds, dtype=float).reshape(-1)
  
      if bounds.size != 2 or not 0.0 < bounds[0] < bounds[1]:
        raise ValueError(f"Invalid theta_bounds: {theta_bounds}")
  
      sm.options["theta_bounds"] = bounds.tolist()
    else:
      bounds = configured_bounds
  
    fixed_sigma2 = None
    fixed_beta_physical = None
    restore_bounds = False
  
    if preserve_covariance_hyperparameters:
  
      # --------------------------------------------------
      # Preserve physical correlation parameters
      # --------------------------------------------------
  
      power = _smt_input_power(sm)
  
      old_scale = np.asarray(
        sm.X_scale, dtype=float
      ).reshape(-1)
  
      old_theta = np.asarray(
        sm.optimal_theta, dtype=float
      ).reshape(-1)
  
      if np.any(old_scale <= 0.0):
        raise RuntimeError("Invalid old SMT input scaling")
  
      raw_theta = old_theta / old_scale**power
  
      x_array = np.asarray(x, dtype=float)
      y_array = np.asarray(y, dtype=float)
  
      if y_array.ndim == 1:
        y_array = y_array[:, None]
  
      _, _, _, _, new_scale, _ = standardization(
        x_array.copy(), y_array.copy()
      )
  
      new_scale = np.asarray(
        new_scale, dtype=float
      ).reshape(-1)
  
      theta0 = raw_theta * new_scale**power
  
      if np.any(theta0 <= 0.0) or not np.all(np.isfinite(theta0)):
        raise RuntimeError("Invalid fixed-prior theta")
  
      # --------------------------------------------------
      # Preserve physical process variance
      # --------------------------------------------------
  
      fixed_sigma2 = np.asarray(
        sm.optimal_par["sigma2"], dtype=float
      ).copy()
  
      # --------------------------------------------------
      # Optionally preserve physical prior mean
      # --------------------------------------------------
  
      # Capture the mean from the previous fitted model.
      # For repeated preserve_prior calls, this remains
      # invariant up to floating-point roundoff.
  
      if preserve_prior_mean:
        old_beta = float(
          np.asarray(sm.optimal_par["beta"]).item()
        )
  
        old_y_mean = float(
          np.asarray(sm.y_mean).item()
        )
  
        old_y_std = float(
          np.asarray(sm.y_std).item()
        )
  
        fixed_beta_physical = old_y_mean + old_y_std * old_beta
  
      # --------------------------------------------------
      # Temporarily expand theta bounds for NoOp
      # --------------------------------------------------
  
      lower = min(
        bounds[0],
        max(
          np.finfo(float).tiny,
          np.nextafter(theta0.min(), 0.0)
        )
      )
  
      upper = max(
        bounds[1],
        np.nextafter(theta0.max(), np.inf)
      )
  
      sm.options["theta_bounds"] = [lower, upper]
      restore_bounds = True
  
    else:
  
      # Existing fixed-theta/full-retrain behavior
  
      theta0 = (
        np.asarray(sm.optimal_theta, dtype=float).reshape(-1)
        if self.trained
        else np.asarray(sm.options["theta0"], dtype=float).reshape(-1)
      )
  
      theta0 = np.clip(theta0, bounds[0], bounds[1])
  
    sm.options["theta0"] = theta0.tolist()
  
    old_n_start = sm.options["n_start"]
  
    sm.options["hyper_opt"] = (
      self._full_hyper_opt if optimize_theta else "NoOp"
    )
  
    if not optimize_theta:
      sm.options["n_start"] = 1
  
    self.trained = False
  
    try:
  
      self.training_x = x
      self.training_y = y
  
      sm.set_training_values(x, y)
      sm.train()
  
      if preserve_covariance_hyperparameters:
  
        if not np.allclose(
          sm.optimal_theta, theta0,
          rtol=2e-13, atol=0.0
        ):
          raise RuntimeError("SMT NoOp changed the fixed theta")
  
        # ----------------------------------------------
        # Restore process variance
        # ----------------------------------------------
  
        sm.optimal_par["sigma2"] = fixed_sigma2
  
        sm.corr.theta = np.asarray(
          sm.optimal_theta, dtype=float
        ).copy()
  
        # ----------------------------------------------
        # Optionally preserve the physical regression mean
        # ----------------------------------------------
        if preserve_prior_mean:
          y_mean = float(
            np.asarray(sm.y_mean).item()
          )
  
          y_std = float(
            np.asarray(sm.y_std).item()
          )
  
          if y_std <= 0.0:
            raise RuntimeError("Invalid SMT output scaling")
  
          beta_fixed = np.array([
            [(fixed_beta_physical - y_mean) / y_std]
          ])
  
          # ----------------------------------------------
          # Recompute gamma using fixed beta
          # ----------------------------------------------
  
          y_normalized = (
            np.asarray(y, dtype=float).reshape(-1, 1)
            - y_mean
          ) / y_std
  
          rho = y_normalized - beta_fixed.item()
  
          C = sm.optimal_par["C"]
  
          z = solve_triangular(
            C, rho, lower=True
          )
  
          gamma_fixed = solve_triangular(
            C.T, z, lower=False
          )
  
          # Update SMT predictor coefficients.
  
          sm.optimal_par["beta"] = beta_fixed
          sm.optimal_par["gamma"] = gamma_fixed
  
          # Verify preservation of physical mean.
  
          beta_physical_new = (
            y_mean + y_std * beta_fixed.item()
          )
  
          if not np.isclose(
            beta_physical_new,
            fixed_beta_physical,
            rtol=1e-12,
            atol=1e-12
          ):
            raise RuntimeError(
              "Failed to preserve physical prior mean"
            )
  
      self.trained = True
  
    finally:
  
      sm.options["hyper_opt"] = self._full_hyper_opt
      sm.options["n_start"] = old_n_start
  
      if restore_bounds:
        sm.options["theta_bounds"] = configured_bounds.tolist()



  #def train(self, x, y, *, optimize_theta=True, theta_bounds=None, preserve_prior=False):
  #  """
  #  Refit the GP.

  #  preserve_prior=True keeps:
  #    * the kernel in physical x coordinates,
  #    * the physical process variance sigma2,
  #    * the nugget.

  #  C, beta, and gamma are still recomputed using the enlarged dataset.
  #  """
  #  if theta_bounds is not None and not optimize_theta:
  #    raise ValueError("Changing theta bounds requires theta optimization")
  #  if preserve_prior and optimize_theta:
  #    raise ValueError("preserve_prior and optimize_theta are mutually exclusive")
  #  if preserve_prior and not self.trained:
  #    raise ValueError("A previous fit is required for preserve_prior=True")

  #  sm = self.surrogatesmt
  #  configured_bounds = np.asarray(sm.options["theta_bounds"], dtype=float,).copy()

  #  if theta_bounds is not None:
  #    bounds = np.asarray(theta_bounds, dtype=float).reshape(-1)
  #    if(bounds.size != 2 or not 0.0 < bounds[0] < bounds[1]):
  #      raise ValueError(f"Invalid theta_bounds: {theta_bounds}")
  #    sm.options["theta_bounds"] = bounds.tolist()
  #  else:
  #    bounds = configured_bounds

  #  fixed_sigma2 = None
  #  restore_bounds = False

  #  if preserve_prior:
  #    power = _smt_input_power(sm)
  #    old_scale = np.asarray(sm.X_scale, dtype=float).reshape(-1)
  #    old_theta = np.asarray(sm.optimal_theta, dtype=float).reshape(-1)

  #    if np.any(old_scale <= 0.0):
  #      raise RuntimeError("Invalid old SMT input scaling")

  #    # Physical kernel:
  #    #   theta_raw = theta_normalized / X_scale**power.
  #    raw_theta = old_theta / old_scale**power

  #    x_array = np.asarray(x, dtype=float)
  #    y_array = np.asarray(y, dtype=float)
  #    if y_array.ndim == 1:
  #      y_array = y_array[:, None]

  #    # Use exactly the same standardization routine as SMT.
  #    _, _, _, _, new_scale, _ = standardization(x_array.copy(), y_array.copy())
  #    new_scale = np.asarray(new_scale, dtype=float).reshape(-1)

  #    theta0 = raw_theta * new_scale**power
  #    fixed_sigma2 = np.asarray(sm.optimal_par["sigma2"], dtype=float).copy()

  #    if(np.any(theta0 <= 0.0) or not np.all(np.isfinite(theta0))):
  #      raise RuntimeError("Invalid fixed-prior theta")

  #    # NoOp still checks theta_bounds. Temporarily widen them
  #    # if input restandardization moved normalized theta outside.
  #    lower = min(bounds[0], max(np.finfo(float).tiny, np.nextafter(theta0.min(), 0.0)))
  #    upper = max(bounds[1], np.nextafter(theta0.max(), np.inf))
  #    sm.options["theta_bounds"] = [lower, upper]
  #    restore_bounds = True

  #  else:
  #    # Preserve the current behavior for ordinary fixed-theta fits.
  #    theta0 = (np.asarray(sm.optimal_theta, dtype=float).reshape(-1) if self.trained else np.asarray(sm.options["theta0"], dtype=float).reshape(-1))
  #    theta0 = np.clip(theta0, bounds[0], bounds[1])

  #  sm.options["theta0"] = theta0.tolist()

  #  old_n_start = sm.options["n_start"]
  #  sm.options["hyper_opt"] = (self._full_hyper_opt if optimize_theta else "NoOp")
  #  if not optimize_theta:
  #    sm.options["n_start"] = 1

  #  self.trained = False
  #  try:
  #    self.training_x = x
  #    self.training_y = y
  #    sm.set_training_values(x, y)
  #    sm.train()

  #    if preserve_prior:
  #      if not np.allclose(sm.optimal_theta, theta0, rtol=2e-13, atol=0.0):
  #        raise RuntimeError("SMT NoOp changed the fixed theta")

  #      # SMT profiles sigma2 even for NoOp. Restore the old
  #      # physical value while retaining the new C/beta/gamma.
  #      sm.optimal_par["sigma2"] = fixed_sigma2
  #      sm.corr.theta = np.asarray(sm.optimal_theta, dtype=float).copy()

  #    self.trained = True

  #  finally:
  #    sm.options["hyper_opt"] = self._full_hyper_opt
  #    sm.options["n_start"] = old_n_start

  #    if restore_bounds:
  #      sm.options["theta_bounds"] = (configured_bounds.tolist())

  def cov_cond_info(self):
    """
    Returns a string with covariance conditioning and related info.

    Performs an SVD on the C matrix
    """
    sm = self.surrogatesmt
    par = sm.optimal_par
    C = np.asarray(par["C"], dtype=float)
    gamma = np.asarray(par["gamma"], dtype=float).ravel()
    y_std  = getattr(sm, "y_std",  None)
    y_std = float(y_std[0])
    sigma2 = np.asarray(par.get("sigma2", 1.0), float).reshape(()).item()
      
    singular_values = np.linalg.svd(C, compute_uv=False)

    if singular_values[-1] > 0.0:
      log10_cond_C = (np.log10(singular_values[0]) - np.log10(singular_values[-1]))
    else:
      log10_cond_C = np.inf
        
    mean_coeff_z = float(y_std) * (C.T @ gamma)

    info = f"GP conditioning: log10_cond_C={log10_cond_C:.3f} "
    info+= f"log10_cond_R_est={2.0*log10_cond_C:.3f} "
    info+= f"min_diag_C={np.min(np.diag(C)):.3e} "
    info+= f"gamma_nrm1={np.linalg.norm(gamma, 1):.3e} "
    info+= f"gamma_nrminf={np.linalg.norm(gamma, np.inf):.3e} "
    info+= f"mean_coeff_z_nrm2={np.linalg.norm(mean_coeff_z):.3e} "
    info+= f"sigma2={float(sigma2):.3e}"
    return info

  def train2(self, x, y, *, optimize_theta=True, theta_bounds=None):
    assert (theta_bounds is None) or (optimize_theta is True),  "Changing GP theta bounds requires reoptimizing theta"

    sm = self.surrogatesmt

    if theta_bounds is not None:
      bounds = np.asarray(theta_bounds, dtype=float).ravel()
      if bounds.size != 2 or not 0.0 < bounds[0] < bounds[1]:
        raise ValueError(f"Invalid theta_bounds: {theta_bounds}")
      sm.options["theta_bounds"] = bounds.tolist()
    else:
      bounds = np.asarray(sm.options["theta_bounds"], dtype=float)
      
    # Warm-start from the last (anisotropic) fit
    theta0 = np.asarray(sm.optimal_theta, dtype=float).ravel() if self.trained else np.asarray(sm.options["theta0"], dtype=float).ravel()
    sm.options["theta0"] = np.clip(theta0, bounds[0], bounds[1]).tolist()

    old_n_start = sm.options["n_start"]
    sm.options["hyper_opt"] = self._full_hyper_opt if optimize_theta else "NoOp"

    # NoOp uses only the first supplied theta; avoid unnecessary LHS starts.
    if not optimize_theta:
      sm.options["n_start"] = 1

    self.trained = False
    try:
      self.training_x = x
      self.training_y = y
      sm.set_training_values(x, y)
      sm.train()
      self.trained = True
    finally:
      # Keep the persistent configuration representing a full retrain.
      sm.options["hyper_opt"] = self._full_hyper_opt
      sm.options["n_start"] = old_n_start  

  def mean_gradient(self, x: np.ndarray) -> np.ndarray:
    if not self.trained:
      raise ValueError("must train kriging model before utilizing it to predict gradient")
    assert (np.size(x,-1) == self.ndim)
    gradient = [self.surrogatesmt._predict_derivatives(x, kx) for kx in range(self.ndim)]
    return np.atleast_2d(gradient).T

  def variance_gradient(self, x: np.ndarray) -> np.ndarray:
    if not self.trained:
      raise ValueError("must train kriging model before utilizing it to predict gradient")
    return self.surrogatesmt.predict_variance_gradient(x)

  def set_nugget(self, nugget):
    assert nugget >= 0., "nugget value must be non-negative"
    self.surrogatesmt.options["nugget"] = nugget

def smt_theta_bounds(S: int, N: int, corr: str = "squar_exp", pow_exp_power: float = 2., min_half_corr_spacing: float = 0.5, max_half_corr_widths: float = 2.0) -> np.ndarray:
    """
    Estimate common lower/upper bounds for SMT's per-dimension theta.

    The rule of thumb implemented here is very crude, does NOT consider the actual sample values, 
    and should be used under the assumptions below, for example, with the initial BO samples.

    Assumptions
    -----------
    - S locations are independent and approximately uniform in an N-dimensional hyperrectangle.
    - Input coordinate are standardized by the training-set std dev by SMT.

    The bounds allow the one-coordinate half-correlation distance to range from half the nominal 
    sample spacing to twice the standardized domain width.

    Returns: ndarray, shape (2,)
        Directly usable as SMT's ``theta_bounds``.
    """
    if S < 2:
        raise ValueError(f"S must be an integer >= 2; got {S}")

    if N < 1:
        raise ValueError(f"N must be an integer >= 1; got {N!r}")

    if min_half_corr_spacing <= 0.0 or max_half_corr_widths <= 0.0:
        raise ValueError("Half-correlation distance factors must be positive")

    corr = str(corr).lower()
    if corr == "pow_exp":
        p = float(pow_exp_power)
        if not np.isfinite(p) or not 0.0 < p <= 2.0:
            raise ValueError("pow_exp_power must be in (0, 2]")
        coefficient = np.log(2.0)
    elif corr in ("abs_exp", "matern12"):
        p = 1.0
        coefficient = np.log(2.0)
    elif corr == "squar_exp":
        p = 2.0
        coefficient = np.log(2.0)
    elif corr == "matern32":
        p = 1.0
        # theta * a when (1 + sqrt(3)*theta*a)
        # exp(-sqrt(3)*theta*a) == 0.5
        coefficient = 0.9689940864797172
    elif corr == "matern52":
        p = 1.0
        # theta * a when (1 + z + z**2/3) exp(-z) == 0.5,
        # with z = sqrt(5)*theta*a
        coefficient = 1.042122250130133
    else:
        raise ValueError("corr must be one of pow_exp, abs_exp/matern12, squar_exp, matern32, or matern52")

    # Nominal grid resolution of S points in N dimensions.
    points_per_dimension = np.exp(np.log(float(S)) / float(N))

    # A uniform coordinate of width L has std = L/sqrt(12), so after SMT standardization its domain width is
    # approximately sqrt(12).
    standardized_width = np.sqrt(12.0)

    shortest_half_corr_distance = min_half_corr_spacing * standardized_width / points_per_dimension
    longest_half_corr_distance = max_half_corr_widths * standardized_width

    # Small theta means long/smooth correlation; large theta means short/rough correlation.
    lower = coefficient / longest_half_corr_distance**p
    upper = coefficient / shortest_half_corr_distance**p

    return np.array([lower, upper], dtype=float)
