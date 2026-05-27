"""
Numerical evaluation of the dimensionless Planckian integral

    I(a, b) = int_a^b  x / (exp(x) - 1)  dx.

The spot-flux integrand reduces to this canonical form using
    g^3 B_nu(nu/g, T) = 2 h nu^3 / [c^2 (e^x - 1)],
with x = h nu / (g k_B T), so any (nu, T, g(b)) integral with Planckian
emission and a redshift factor can be expressed as a scalar prefactor
times I(x0, x_c) over the corresponding x interval.

Method: Taylor-root partial-fraction integration for x <~ x_split, plus
the analytic Bose-Einstein tail (geometric in e^{-x}) beyond it.
Achieves ~1e-12 relative accuracy across all interesting (x0, x_c).
"""

from math import factorial
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# Taylor-root machinery
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _taylor_root_data(N):
    """
    Roots r_k and residues a_k = 1/P_N'(r_k) of the truncated polynomial
    P_N(x) = sum_{k=0}^{N} x^k / (k+1)!.
    """
    den_low = np.array([1.0 / factorial(k + 1) for k in range(N + 1)])
    den_high = den_low[::-1]
    roots = np.roots(den_high)
    deriv_high = np.polyder(den_high)
    residues = 1.0 / np.polyval(deriv_high, roots)
    return roots, residues


def _taylor_root_eval(a, b, N):
    """
    Compute int_a^b 1/P_N(x) dx using the numerically stable form
        F(b) - F(a) = sum_k a_k * log1p((a - b)/(r_k - a)),
    where log1p((1-b/r)/(1-a/r) - 1) = log((b-r)/(a-r)).
    Robust against catastrophic cancellation when |a|, |b| << 1.
    """
    roots, residues = _taylor_root_data(N)
    arg = (a - b) / (roots - a)
    val = np.sum(residues * np.log1p(arg))
    return float(val.real)


# ---------------------------------------------------------------------------
# Small-x Bernoulli series
# ---------------------------------------------------------------------------
# x / (exp(x) - 1) = sum_{n>=0} B_n x^n / n!,  B_n the Bernoulli numbers.
# Antiderivative coefficient at order n+1 is (B_n / n!) / (n + 1).
# Series radius of convergence is 2 pi; for |x| <= 1, 20 terms give
# ~1e-15 accuracy with no cancellation.

_BERNOULLI_OVER_FACTORIAL = (
    1.0,                                # B_0 / 0!
    -0.5,                               # B_1 / 1!
    1.0 / 12.0,                         # B_2 / 2!
    0.0,
    -1.0 / 720.0,                       # B_4 / 4!
    0.0,
    1.0 / 30240.0,                      # B_6 / 6!
    0.0,
    -1.0 / 1209600.0,                   # B_8 / 8!
    0.0,
    1.0 / 47900160.0,                   # B_10 / 10!
    0.0,
    -691.0 / 1307674368000.0,           # B_12 / 12!
    0.0,
    1.0 / 74724249600.0,                # B_14 / 14!
    0.0,
    -3617.0 / 10670622842880000.0,      # B_16 / 16!
    0.0,
    43867.0 / 5109094217170944000.0,    # B_18 / 18!
    0.0,
)


def _bernoulli_series_eval(a, b):
    """
    int_a^b x/(e^x - 1) dx via Bernoulli antiderivative.  Accurate to
    machine precision for max(|a|, |b|) <~ 1, and cancellation-free when
    both endpoints are very small.
    """
    s = 0.0
    ap = a
    bp = b
    for n, c in enumerate(_BERNOULLI_OVER_FACTORIAL):
        if c != 0.0:
            s += c / (n + 1) * (bp - ap)
        ap *= a
        bp *= b
    return s


# ---------------------------------------------------------------------------
# Wien (Bose-Einstein) tail
# ---------------------------------------------------------------------------

def _wien_tail_eval(a, b, n_terms):
    """
    int_a^b x/(e^x - 1) dx via
        sum_{n>=1} [(1 + n a) e^{-n a} - (1 + n b) e^{-n b}] / n^2.
    Each successive term shrinks by ~e^{-a}; truncating at n_terms is
    safe whenever a is large enough that e^{-n_terms * a} is below the
    target tolerance.
    """
    if not np.isfinite(b):
        b_terms = 0.0
    else:
        n = np.arange(1, n_terms + 1)
        b_terms = np.sum((1.0 + n * b) * np.exp(-n * b) / n**2)
    n = np.arange(1, n_terms + 1)
    a_terms = np.sum((1.0 + n * a) * np.exp(-n * a) / n**2)
    return float(a_terms - b_terms)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def planck_xdx_integral(x0, xc, N_taylor=24, x_split=10.0, n_wien_terms=6,
                        x_small=1.0):
    """
    Compute int_{x0}^{xc} x / (exp(x) - 1) dx.

    Strategy:
      - xc <= x_small     : Bernoulli antiderivative (cancellation-free
                            even when both endpoints are tiny).
      - xc <= x_split     : Taylor-root partial-fraction.
      - x0 >= x_split     : Bose-Einstein (Wien) series.
      - otherwise         : split at x_split, use Taylor-root below and
                            Wien series above.

    Defaults achieve ~1e-12 relative accuracy across the (x0, xc) ranges
    relevant for the white-hole spot.
    """
    if xc < x0:
        return -planck_xdx_integral(xc, x0, N_taylor, x_split, n_wien_terms,
                                    x_small)
    if xc <= x_small:
        return _bernoulli_series_eval(x0, xc)
    if xc <= x_split:
        return _taylor_root_eval(x0, xc, N_taylor)
    if x0 >= x_split:
        return _wien_tail_eval(x0, xc, n_wien_terms)
    return (_taylor_root_eval(x0, x_split, N_taylor)
            + _wien_tail_eval(x_split, xc, n_wien_terms))


# ---------------------------------------------------------------------------
# Vectorized convenience
# ---------------------------------------------------------------------------

def planck_xdx_integral_vec(x0, xc, **kwargs):
    """
    Vectorised wrapper.  x0 and xc may be scalars or 1D arrays of the
    same shape; returns an array of integrals.
    """
    x0a = np.atleast_1d(x0).astype(float)
    xca = np.atleast_1d(xc).astype(float)
    out = np.empty(np.broadcast(x0a, xca).shape, dtype=float)
    it = np.nditer([x0a, xca, out], op_flags=[['readonly'], ['readonly'],
                                                ['writeonly']])
    for u, v, o in it:
        o[...] = planck_xdx_integral(float(u), float(v), **kwargs)
    return out if out.ndim else float(out)
