"""Share of <|V|^2> in the angular modes of the visibility (Section 4).

V(q, phi) is evaluated by a direct Fourier sum over the lit pixels on circles
of constant q and expanded as sum_m V_m(q) exp(i m phi).  The shares of
m = 0, |m| = 1 and |m| >= 2 in sum_m |V_m|^2 are printed for two origins of
the polar coordinates: the projected centre of the black hole, and the
centre of the feature (mean centre of the circles fitted to its inner and
outer edge).  Moving the origin multiplies V by a phase, so <|V|^2> itself
is the same for both.  Each share is averaged over a window in q.

    python extras/mode_shares.py [--size 2048] [--centres 0.3 1 2 3 5 8 10]

About six minutes with the defaults.
"""
import argparse
import contextlib
import io
import time

import numpy as np

import _common
from compute_image import compute_observer_image

# feature: (order, radial grid of the edge fit)
FEATURES = {'disk_n0': ('disk', 0, np.arange(4.8, 11.6, 2e-3)),
            'disk_n1': ('photon ring', 1, np.arange(5.25, 5.95, 2e-4))}


def feature_centre(library, config, order, b):
    psi, intensity = _common.polar_intensity(library, config, b, 360, order)
    centres = [_common.fit_circle(e * np.sin(psi), e * np.cos(psi))[:2]
               for e in _common.edges(b, intensity)]
    return np.mean(centres, axis=0)


def circle_visibility(x, y, flux, q, n_phi, batch=24):
    """V on the circle of radius q at n_phi equally spaced position angles."""
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    V = np.empty(n_phi, dtype=complex)
    for s in range(0, n_phi, batch):
        ph = phi[s:s + batch]
        V[s:s + batch] = np.exp(-2j * np.pi * q * (np.outer(np.cos(ph), x) + np.outer(np.sin(ph), y))) @ flux
    return phi, V


def half_window(centre):
    return 0.25 if centre >= 1 else (0.15 if centre >= 0.5 else 0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--size', type=int, default=2048, help='pixels per side of the image')
    parser.add_argument('--centres', type=float, nargs='+', default=[0.3, 1, 2, 3, 5, 8, 10],
                        help='baselines around which the shares are averaged')
    args = parser.parse_args()

    config, library = _common.load_setup()
    with contextlib.redirect_stdout(io.StringIO()):
        Alpha, Beta, images = compute_observer_image(library, config, resolution=args.size)
    alpha, beta = Alpha[0, :], Beta[:, 0]
    dx = alpha[1] - alpha[0]
    for key, (name, order, b_grid) in FEATURES.items():
        x_c, y_c = feature_centre(library, config, order, b_grid)
        jj, ii = np.nonzero(images[key])
        x, y, flux = alpha[ii], beta[jj], images[key][jj, ii] * dx * dx
        reach = np.hypot(x, y).max() + np.hypot(x_c, y_c)
        t0 = time.time()
        print(f"\n{name}: centre of the feature at (alpha, beta) = ({x_c:.3f}, {y_c:.3f})")
        print(f"{'q':>6s} | origin at the black hole | origin at the centre of the feature")
        print(f"{'':>6s} | m = 0  |m| = 1 |m| >= 2 | m = 0  |m| = 1 |m| >= 2")
        for centre in args.centres:
            hw = half_window(centre)
            # modes up to |m| ~ 2 pi q b are populated; the angular sampling must resolve them
            n_phi = max(256, int(2 ** np.ceil(np.log2(2.0 * np.pi * (centre + hw) * reach + 16))))
            acc = np.zeros((2, 3))
            for q in np.linspace(centre - hw, centre + hw, 7):
                phi, V = circle_visibility(x, y, flux, q, n_phi)
                for k, (x_0, y_0) in enumerate(((0.0, 0.0), (x_c, y_c))):
                    shifted = V * np.exp(2j * np.pi * q * (np.cos(phi) * x_0 + np.sin(phi) * y_0))
                    power = np.abs(np.fft.fft(shifted) / n_phi) ** 2
                    acc[k] += [power[0], power[1] + power[-1], power.sum() - power[0] - power[1] - power[-1]]
            share = acc / acc.sum(axis=1, keepdims=True)
            print(f"{centre:6.2f} | {share[0, 0]:5.3f}  {share[0, 1]:5.3f}   {share[0, 2]:5.3f}   "
                  f"| {share[1, 0]:5.3f}  {share[1, 1]:5.3f}   {share[1, 2]:5.3f}", flush=True)
        print(f"   ({flux.size} pixels, {time.time() - t0:.0f} s)")


if __name__ == '__main__':
    main()
