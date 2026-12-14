"""Mode sum against the FFT for the disk and the photon ring (Appendix A.2, third check).

The intensity is sampled directly in polar coordinates, decomposed into
azimuthal modes, and the Hankel transforms of the modes are summed into
sqrt(<|V|^2>).  Neither the pixel image nor the bins in q enter.  The result
is compared, at every k-th baseline of the figure, with the FFT curves
stored by compute_visibility_convergence.py.

    python extras/mode_sum.py [--every 4]

The disk takes about a quarter of an hour.  The curves are saved to
data/extras/mode_sum.npz.
"""
import argparse
import os
import time

import numpy as np

import _common

PROFILES = 'data/visibility_convergence.npz'
# feature: (order, radial grid, number of position angles, largest mode)
GRIDS = {'disk_n1': (1, np.arange(5.25, 5.95, 1e-4), 1440, 20),
         'disk_n0': (0, np.arange(4.8, 11.6, 1e-3), 1440, 80)}
NAMES = {'disk_n0': 'disk', 'disk_n1': 'photon ring'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--every', type=int, default=4, help='use every k-th baseline')
    args = parser.parse_args()
    if not os.path.exists(PROFILES):
        raise SystemExit(f"{PROFILES} not found; run compute_visibility_convergence.py first")
    reference = np.load(PROFILES)
    n_ref = int(reference['resolutions'][-1])
    q = reference['q'][::args.every]
    config, library = _common.load_setup()

    out = {'q': q}
    for name, (order, b, n_psi, m_max) in GRIDS.items():
        t0 = time.time()
        _, intensity = _common.polar_intensity(library, config, b, n_psi, order)
        modes = _common.azimuthal_modes(intensity, m_max)
        out[name] = _common.rms_from_modes(_common.hankel_transforms(b, modes, q))
        diff = _common.relative_difference(out[name], reference[f'{name}_N{n_ref}'][::args.every])
        ok = np.isfinite(diff)
        print(f"{NAMES[name]}: |m| <= {m_max}, {q.size} baselines ({time.time() - t0:.0f} s); "
              f"against the FFT at N = {n_ref}: median {np.median(diff[ok]):.2%}, "
              f"largest {diff[ok].max():.1%} (at q = {q[ok][np.argmax(diff[ok])]:.2f})", flush=True)
    os.makedirs(_common.OUTPUT_DIR, exist_ok=True)
    np.savez(os.path.join(_common.OUTPUT_DIR, 'mode_sum.npz'), **out)


if __name__ == '__main__':
    main()
