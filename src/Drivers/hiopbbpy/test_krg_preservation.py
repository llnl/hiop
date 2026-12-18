"""Standalone regression test for fixed covariance / re-estimated GP mean."""

import numpy as np
from scipy.linalg import solve_triangular
from hiopbbpy.surrogate_modeling import smtKRG


def objective(x):
    """A deterministic, nonconstant 2D training function."""
    return (
        1.5 + 2.0 * x[:, 0] - 3.0 * x[:, 1]
        + np.sin(6.0 * x[:, 0]) + 0.25 * np.cos(5.0 * x[:, 1])
    ).reshape(-1, 1)


rng = np.random.default_rng(7)
x_initial = rng.uniform(0.05, 0.95, size=(16, 2))
y_initial = objective(x_initial)
x_added = np.array([[0.95, 0.08], [0.15, 0.92], [0.75, 0.75]])
x_updated = np.vstack((x_initial, x_added))
y_updated = objective(x_updated)

gp = smtKRG(
    theta0=0.6,
    xlimits=np.array([[0.0, 1.0], [0.0, 1.0]]),
    ndim=2,
    corr="squar_exp",
    hyper_opt="NoOp",
    theta_bounds=[1e-4, 10.0],
)

# Create the prior fitted model (deterministic fixed theta for this test).
gp.train(x_initial, y_initial, optimize_theta=False)
sm = gp.surrogatesmt
theta_before = np.asarray(gp.get_physical_theta(), dtype=float).copy()
sigma2_before = np.asarray(sm.optimal_par["sigma2"], dtype=float).copy()
nugget_before = np.asarray(sm.options["nugget"], dtype=float).copy()
beta_before = float(gp.get_physical_beta())

# The exact configuration whose behavior we want to verify.
gp.train(
    x_updated,
    y_updated,
    optimize_theta=False,
    preserve_covariance_hyperparameters=True,
    preserve_prior_mean=False,
)

sm = gp.surrogatesmt
theta_after = np.asarray(gp.get_physical_theta(), dtype=float)
sigma2_after = np.asarray(sm.optimal_par["sigma2"], dtype=float)
nugget_after = np.asarray(sm.options["nugget"], dtype=float)
beta_after = float(gp.get_physical_beta())

# Covariance parameters must remain fixed in physical coordinates.
np.testing.assert_allclose(theta_after, theta_before, rtol=1e-10, atol=1e-12)
np.testing.assert_allclose(sigma2_after, sigma2_before, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(nugget_after, nugget_before, rtol=0, atol=0)

# Independently verify that the mean was RE-ESTIMATED by GLS using the
# enlarged training set and its new correlation-matrix factorization.
assert sm.options["poly"] == "constant"
C = np.asarray(sm.optimal_par["C"], dtype=float)
y_mean = float(np.asarray(sm.y_mean).item())
y_std = float(np.asarray(sm.y_std).item())
y_normalized = (y_updated - y_mean) / y_std
w = solve_triangular(C, np.ones_like(y_normalized), lower=True)
v = solve_triangular(C, y_normalized, lower=True)
beta_gls_normalized = float((w.T @ v).item() / (w.T @ w).item())
beta_gls_physical = y_mean + y_std * beta_gls_normalized
np.testing.assert_allclose(beta_after, beta_gls_physical, rtol=1e-9, atol=1e-9)

# Check prediction methods still work with the enlarged data.
x_query = np.array([[0.2, 0.3], [0.6, 0.4], [0.85, 0.9]])
assert np.all(np.isfinite(gp.mean(x_query)))
assert np.all(np.isfinite(gp.variance(x_query)))
assert len(gp.training_x) == len(x_updated)

print("Physical theta: before", theta_before, "after", theta_after)
print("SMT sigma2:     before", sigma2_before, "after", sigma2_after)
print("Physical beta:  before", beta_before, "after", beta_after)
print("Expected beta (independent GLS check):", beta_gls_physical)
print("PASS: covariance fixed, regression mean re-estimated, predictions finite")
