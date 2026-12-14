"""Focal expansion of the photon ring against the FFT (Appendix A.2, fourth check).

Both curves are stored by compute_visibility_convergence.py.  This script
prints their point-by-point difference over the baselines of the figure.

    python extras/focal_expansion_statistics.py
"""
import os

import numpy as np

import _common

PROFILES = 'data/visibility_convergence.npz'


def main():
    if not os.path.exists(PROFILES):
        raise SystemExit(f"{PROFILES} not found; run compute_visibility_convergence.py first")
    data = np.load(PROFILES)
    q = data['q']
    n_ref = int(data['resolutions'][-1])
    diff = _common.relative_difference(data['ring_focal'], data[f'disk_n1_N{n_ref}'])
    ok = np.isfinite(diff)
    print(f"photon ring, focal expansion against the FFT at N = {n_ref}, {int(ok.sum())} baselines")
    print(f"   all baselines: median {np.median(diff[ok]):.2%}, largest {diff[ok].max():.2%} "
          f"(at q = {q[ok][np.argmax(diff[ok])]:.2f})")
    for lo, hi in ((0.0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, q[-1] + 1e-9)):
        sel = ok & (q >= lo) & (q < hi)
        print(f"   {lo:4.1f} <= q < {hi:4.1f}: median {np.median(diff[sel]):.2%}, "
              f"largest {diff[sel].max():.2%}")


if __name__ == '__main__':
    main()
