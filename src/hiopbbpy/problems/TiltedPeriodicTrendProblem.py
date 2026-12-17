"""Tilted periodic benchmark with an interior global minimizer and a broad trend.

On [0, 1]^d, minimize

    F(x) = sum_i [g(T_q(r(x_i))) + theta * P(r(x_i))],
    g(t) = -cos(2*pi*t) - alpha*cos(pi*t) - lam*(1-t)**4,
    T_q(t) = t / (q + (1-q)*t),
    P(t) = t**3 * (10 - 15*t + 6*t**2).

For the specified parameter ranges the unique global minimizer is c*ones(d)
with objective -d*(1+alpha+lam). Setting theta=0 removes the broad term.

The broad term is used to make the globally optimal region easier for the GP to 
identify without making it necessarily easier for multistart LCB optimization to reach.
"""

import time

import numpy as np

from .problem import Problem


class TiltedPeriodicTrendProblem(Problem):
    def __init__(self, ndim=2, q=0.25, theta=1.0, c=0.15,
                 delta=0.01, eta=None, t_left=0.15, alpha=0.25,
                 lam=0.5, constraints=None, sleep_time=0.0):
        """Construct the box-constrained benchmark.

        If eta is None, choose it so T_q(r(0)) == t_left. This keeps
        the original tilted component's left boundary value fixed as q
        varies. Pass eta explicitly to keep the transformation r fixed
        in a q sweep. The defaults match the earlier q=0.25, theta=1
        modified-interior example (up to rounding of eta).

        theta here is the objective trend weight, not a GP hyperparameter.
        """
        if not isinstance(ndim, (int, np.integer)) or ndim < 1:
            raise ValueError("ndim must be a positive integer")
        if not (0.0 < q <= 1.0 and 0.0 < c < 1.0 and delta > 0.0):
            raise ValueError("Require 0 < q <= 1, 0 < c < 1, delta > 0")
        if not (0.0 < alpha < 4.0 and lam > 0.0 and theta >= 0.0):
            raise ValueError("Require 0 < alpha < 4, lam > 0, theta >= 0")
        if not np.all(np.isfinite([q, theta, c, delta, alpha, lam, sleep_time])):
            raise ValueError("Parameters must be finite")
        if sleep_time < 0.0:
            raise ValueError("sleep_time must be nonnegative")

        self.q = float(q)
        self.theta = float(theta)
        self.c = float(c)
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.sleep_time = float(sleep_time)

        # Rationalized form of sqrt((1-c)**2 + delta**2) - delta.
        z = 1.0 - self.c
        self.C = z*z / (np.hypot(z, self.delta) + self.delta)

        if eta is None:
            if not 0.0 < t_left < 0.5:
                raise ValueError("Require 0 < t_left < 0.5 when calibrating eta")
            u_left = self.q*t_left / (1.0 - t_left + self.q*t_left)
            inv_eta = 1.0/(self.C*u_left) - 2.0*self.delta/self.c**2
            if inv_eta <= 0.0:
                raise ValueError("Cannot calibrate positive eta; adjust c, delta or t_left")
            eta = 1.0/inv_eta
        if not (np.isfinite(eta) and eta > 0.0):
            raise ValueError("eta must be finite and positive")
        self.eta = float(eta)
        r0 = self.c**2 / (2.0*self.delta + self.c**2/self.eta) / self.C
        if not r0 <= 1.0:
            raise ValueError("Require r(0) <= 1 so r maps [0,1] into [0,1]")
        self.t_left = r0 / (self.q + (1.0-self.q)*r0)

        xlimits = np.tile([0.0, 1.0], (ndim, 1))
        super().__init__(ndim, xlimits, name="TiltedPeriodicTrend",
                         constraints=[] if constraints is None else constraints)
        self.x_star = np.full(ndim, self.c)
        self.f_star = -ndim*(1.0 + self.alpha + self.lam)

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate a batch of points of shape (ne, ndim)."""
        x = np.asarray(x, dtype=float)
        ne, nx = x.shape
        assert nx == self.ndim

        z = x - self.c
        z2 = z*z
        # Rationalized right branch avoids cancellation near x = c.
        r = np.where(z < 0.0,
                     z2 / (2.0*self.delta + z2/self.eta),
                     z2 / (np.hypot(z, self.delta) + self.delta)) / self.C
        t = r / (self.q + (1.0-self.q)*r)
        g = (-np.cos(2.0*np.pi*t) - self.alpha*np.cos(np.pi*t) - self.lam*(1.0-t)**4)
        p = r**3 * (10.0 + r*(-15.0 + 6.0*r))

        if self.sleep_time > 0.0:
            time.sleep(ne*self.sleep_time)
        return np.sum(g + self.theta*p, axis=1).reshape(ne, 1)
