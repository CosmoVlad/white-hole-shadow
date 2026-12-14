"""Accuracy of the emission radius looked up in the table r(b, Phi) (Section 3.2).

For a random sample of the image pixels that fall on the disk at crossing
order n, the radius from the bilinear table lookup is compared with a direct
integration of the same ray to the same angle, with tolerances 100 times
tighter than those of the library.

    python extras/lookup_accuracy.py [--n-sample 300] [--seed 1]
"""
import argparse

import numpy as np
from scipy.integrate import solve_ivp

import _common
from compute_image import BCRIT, _effective_R, build_r_interpolator


def direct_radius(b, Phi, r_obs):
    u_obs = 1.0 / r_obs
    sol = solve_ivp(lambda t, y: [y[1], -y[0] + 3.0 * y[0] ** 2], [0.0, Phi],
                    [u_obs, np.sqrt(_effective_R(u_obs, b))],
                    rtol=1e-12, atol=1e-14, max_step=0.1)
    return 1.0 / sol.y[0, -1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--n-sample', type=int, default=300, help='pixels sampled per order')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    config, library = _common.load_setup()
    r_obs = library['r_observer']
    physics, image = config['physics'], config['image']
    iota = np.radians(float(physics['inclination_deg']))
    r_in, r_out = float(physics['r_in']), float(physics['r_out'])
    half = float(image['fov_bcrit']) * BCRIT
    axis = np.linspace(-half, half, int(image['resolution']))
    Alpha, Beta = np.meshgrid(axis, axis)
    b = np.hypot(Alpha, Beta).ravel()
    Phi_0 = np.arctan2(-1.0 / np.tan(iota), np.cos(np.arctan2(Alpha, Beta)))
    Phi_0 = np.where(Phi_0 < 0, Phi_0 + np.pi, Phi_0).ravel()

    interpolator = build_r_interpolator(library, 5)
    rng = np.random.default_rng(args.seed)
    for order in (0, 1):
        Phi = Phi_0 + order * np.pi
        r_table = interpolator(np.column_stack([b, Phi]))
        hit = np.where(np.isfinite(r_table) & (r_table >= r_in) & (r_table <= r_out))[0]
        sample = rng.choice(hit, size=min(args.n_sample, hit.size), replace=False)
        error = np.array([abs(r_table[k] - direct_radius(b[k], Phi[k], r_obs)) for k in sample])
        print(f"n = {order}: {hit.size} disk pixels, {sample.size} sampled; error of the radius: "
              f"median {np.median(error):.1e}, largest {error.max():.1e}")


if __name__ == '__main__':
    main()
