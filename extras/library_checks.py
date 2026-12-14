"""Accuracy checks of the geodesic library (Appendix A.1 of the paper).

1. Residual of the first integral  u1^2 + u^2 (1 - 2u) = 1/b^2  along every
   stored ray, normalized by the sum of the absolute values of its terms.
2. Total angle swept by the scattered rays against an adaptive quadrature of
   the orbit equation (endpoint singularity removed by r = r_tp + s^2).
3. Step halving of a fixed-step fourth-order Runge-Kutta integration of the
   same system, and its Richardson-extrapolated value against the adaptive
   solver with the tolerances of the library.

    python extras/library_checks.py [--quadrature-every 1]

With the default every scattered ray is compared with the quadrature.
"""
import argparse
import time
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, solve_ivp

import _common
from compute_image import BCRIT, _deflection_by_quadrature, _effective_R


def rhs(y):
    return np.array([y[1], -y[0] + 3.0 * y[0] * y[0]])


def rk4(y0, Phi_end, n):
    """u(Phi_end) from n equal steps of the classical Runge-Kutta method."""
    h = Phi_end / n
    y = np.array(y0, dtype=float)
    for _ in range(n):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * h * k1)
        k3 = rhs(y + 0.5 * h * k2)
        k4 = rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[0]


def adaptive(y0, Phi_end, rtol=1e-10, atol=1e-12):
    """u(Phi_end) from the adaptive solver with the settings of the library."""
    sol = solve_ivp(lambda t, y: rhs(y), [0.0, Phi_end], y0,
                    rtol=rtol, atol=atol, max_step=0.1)
    return sol.y[0, -1]


def first_integral(library):
    b, captured = library['b'], library['is_captured']
    drift = np.zeros(b.size)
    for i in range(b.size):
        if b[i] < 1e-12:
            continue
        u = 1.0 / library['r_arrays'][i]
        u1 = library['dudPhi_arrays'][i]
        residual = u1 * u1 + u * u - 2.0 * u**3 - 1.0 / b[i]**2
        scale = u1 * u1 + u * u + 2.0 * u**3 + 1.0 / b[i]**2
        drift[i] = np.max(np.abs(residual) / scale)
    print("\n1. Residual of the first integral (largest value along each ray)")
    for name, sel in (('scattered', ~captured), ('captured', captured & (b > 0))):
        print(f"   {name:9s} ({int(sel.sum())} rays): median {np.median(drift[sel]):.1e}, "
              f"largest {drift[sel].max():.1e}")


def quadrature(library, every):
    b, captured = library['b'], library['is_captured']
    r_obs = library['r_observer']
    idx = np.where(~captured)[0][::every]
    t0 = time.time()
    with warnings.catch_warnings():
        # the tolerance requested from the quadrature is at the limit of double precision
        warnings.simplefilter('ignore', IntegrationWarning)
        rel = np.array([abs(library['Phi_total'][i] / _deflection_by_quadrature(b[i], r_obs) - 1.0)
                        for i in idx])
    offset = b[idx] - BCRIT
    print(f"\n2. Total angle of the scattered rays against quadrature "
          f"({idx.size} rays, {time.time() - t0:.0f} s)")
    for label, sel in (('b - b_c >= 1e-3', offset >= 1e-3), ('b - b_c <  1e-3', offset < 1e-3)):
        if sel.any():
            print(f"   {label} ({int(sel.sum())} rays): median {np.median(rel[sel]):.1e}, "
                  f"largest {rel[sel].max():.1e}")


def step_halving(library):
    b, captured = library['b'], library['is_captured']
    u_obs = 1.0 / library['r_observer']
    scattered = b[~captured]
    rays = [(v, 'scattered') for v in scattered[np.linspace(0, scattered.size - 1, 5, dtype=int)]]
    rays += [(v, 'captured') for v in (1.0, 3.0, 5.0, b[captured][-1])]
    print("\n3. Step halving of the fixed-step method (N, 2N and 4N steps; relative values)")
    print(f"   {'ray':>9s} {'b - b_c':>10s} {'N':>6s} {'|u_N - u_2N|':>13s} {'|u_2N - u_4N|':>14s} "
          f"{'ratio':>9s} {'adaptive - extrapolated':>24s}")
    for value, kind in rays:
        i = int(np.argmin(np.abs(b - value)))
        Phi_i, r_i = library['Phi_arrays'][i], library['r_arrays'][i]
        if kind == 'scattered':
            Phi_end = 0.9 * Phi_i[-1]                         # past the turning point
        else:
            Phi_end = Phi_i[np.argmin(np.abs(r_i - 1.0))]     # inside the horizon
        y0 = [u_obs, np.sqrt(_effective_R(u_obs, b[i]))]
        n = int(np.ceil(Phi_end / 0.004))
        u_1, u_2, u_4 = (rk4(y0, Phi_end, k * n) for k in (1, 2, 4))
        extrapolated = u_4 + (u_4 - u_2) / 15.0
        d_1, d_2 = abs(u_1 - u_2) / extrapolated, abs(u_2 - u_4) / extrapolated
        # below about 1e-13 the differences are round-off, and their ratio says nothing
        ratio = f"{d_1 / d_2:9.1f}" if d_2 > 1e-13 else f"{'round-off':>9s}"
        print(f"   {kind:>9s} {b[i] - BCRIT:10.2e} {n:6d} {d_1:13.1e} {d_2:14.1e} {ratio} "
              f"{abs(adaptive(y0, Phi_end) / extrapolated - 1.0):24.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--quadrature-every', type=int, default=1,
                        help='compare every k-th scattered ray with the quadrature')
    args = parser.parse_args()
    _, library = _common.load_setup()
    print(f"library: {library['b'].size} rays, observer at r = {library['r_observer']:g}")
    first_integral(library)
    quadrature(library, args.quadrature_every)
    step_halving(library)


if __name__ == '__main__':
    main()
