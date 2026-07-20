"""Closed-form posterior-median bias for a Gaussian likelihood under a bounded flat prior.

Setup: true value Y ~ Uniform[A, B], data X | Y ~ Normal(Y, s^2). The posterior for Y
given X = x is a Normal(x, s^2) truncated to [A, B]. All functions are vectorised over
the data argument and take A, B, s explicitly.
"""

import numpy as np
from scipy.stats import norm


def _trunc_mass(u, v):
    """Phi(v) - Phi(u), computed to avoid catastrophic cancellation in the tails."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    # For u > 0 both endpoints are in the upper tail: use sf so we subtract small numbers.
    return np.where(u > 0, norm.sf(u) - norm.sf(v), norm.cdf(v) - norm.cdf(u))


def _h(u, v):
    """Phi^{-1}( (Phi(u)+Phi(v))/2 ), evaluated stably in both tails.

    For p near 1 the cdf form loses precision, so switch to the sf form
    q = (sf(u)+sf(v))/2 = 1 - p and use isf, which is accurate for small q.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    p = (norm.cdf(u) + norm.cdf(v)) / 2.0
    q = (norm.sf(u) + norm.sf(v)) / 2.0
    return np.where(p <= 0.5, norm.ppf(p), norm.isf(q))


def posterior_median(x, A, B, s):
    """Median of Normal(x, s^2) truncated to [A, B] (Step 2)."""
    x = np.asarray(x, dtype=float)
    return x + s * _h((A - x) / s, (B - x) / s)


def delta_med(y, A, B, s):
    """Closed-form median bias Delta_med(y) = median[Yhat_med | Y=y] - y (Step 6)."""
    y = np.asarray(y, dtype=float)
    return s * _h((A - y) / s, (B - y) / s)


def posterior_grid(x, A, B, s, ngrid=2001):
    """Normalised truncated-normal posterior on a grid over [A, B] (for plotting only)."""
    y = np.linspace(A, B, ngrid)
    dens = norm.pdf((y - x) / s) / s
    dens = dens / (_trunc_mass((A - x) / s, (B - x) / s) * s)
    return y, dens
