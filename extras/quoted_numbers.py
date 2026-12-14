"""Numbers quoted in the text that follow from closed-form expressions.

Each line names the place in the paper and prints the value.  The inputs
are the entries of config.yaml and the source parameters of Section 3.2.

    python extras/quoted_numbers.py
"""
import numpy as np

import _common
from compute_constraints import G_SI, Mpc_SI, Msun_SI, c_SI
from compute_image import BCRIT

M_SOLAR, D_MPC = 6.5e9, 16.8      # M87*, the calibration of the angular and baseline axes
UAS = np.radians(1.0 / 3.6e9)


def main():
    config, _ = _common.load_setup()
    physics, image, vis = config['physics'], config['image'], config['visibility']
    nu = float(config['physical_normalization']['nu_obs_GHz']) * 1e9
    r_m = float(physics['r_min'])

    r_0 = float(physics['r_observer'])
    kruskal = np.sqrt(r_0 / 2.0 - 1.0) * np.exp(r_0 / 4.0)
    print(f"Section 2: Kruskal radius of the observer at r_0 = {r_0:g}: {kruskal:.1f}; "
          f"its arctan is within {1.0 - np.arctan(kruskal) / (np.pi / 2):.2%} of pi/2")

    L = 2.0 * float(image['fov_bcrit']) * BCRIT
    theta_g = G_SI * M_SOLAR * Msun_SI / c_SI**2 / (D_MPC * Mpc_SI)
    n_image = int(image['resolution'])
    print(f"Section 3.2: field of view L = {L:.2f}; pixel of the {n_image}-pixel image: "
          f"{L / n_image * theta_g / UAS:.4f} uas")

    glambda = 1.0 / theta_g / 1e9
    print(f"Section 4: baseline per unit q: {glambda:.1f} Glambda; Fourier cell 1/L: {glambda / L:.3f} Glambda; "
          f"a baseline of 8 Glambda is q = {8.0 / glambda:.3f}")

    z = r_m / np.sqrt(2.0 / r_m - 1.0)
    edge = (z * z / (z * z + BCRIT**2)) ** 1.5
    print(f"Section 4.1: z = {z:.4f} at r_m = {r_m:g}; spot intensity at b_c over the central one: {edge:.2e}; "
          f"tail takes over at q = {3.0 * np.log(BCRIT / z) / (2.0 * np.pi * z):.2f}")

    n_vis = int(vis['resolution'])
    pad = int(vis['zero_pad_factor']) * int(vis['lattice_refinement'])
    print(f"Appendix A.2: sampling step {1.0 / (pad * L):.4f}, bins of "
          f"{(float(vis['q_max']) - 1e-4) / (int(vis['n_q']) - 1):.4f}, "
          f"Nyquist limit {n_vis / (2.0 * L):.1f} (N = {n_vis}) and {1024 / (2.0 * L):.1f} (N = 1024)")
    print("Appendix A.2: fringe period 1/(2b): "
          + ', '.join(f"{1.0 / (2.0 * b):.3f} at b = {b:g}" for b in (10.2, 5.4, 5.8)))

    stretch = np.sqrt(1.0 + BCRIT**2 / (z * z))      # h nu / (g k T) at b_c over its central value
    for xi_0 in (v for panel in config['planck_visibility']['xi0_panels'] for v in panel):
        print(f"Appendix C: xi_0 = {xi_0:g}: b_eff = {z / xi_0:.2f}, 2 pi q z = xi_0 at q = "
              f"{xi_0 / (2.0 * np.pi * z):.2f}, black-body intensity at b_c over the central one: "
              f"{np.expm1(xi_0) / np.expm1(xi_0 * stretch):.2%}")


if __name__ == '__main__':
    main()
