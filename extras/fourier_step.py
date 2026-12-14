"""Sensitivity of the FFT curves to the sampling step of the Fourier plane (Appendix A.2, second check).

The disk and the photon ring are transformed as in compute_visibility.py,
but with the Fourier lattice refined by another factor of two (half the
sampling step) and the same bins in q.  The result is compared, baseline by
baseline, with the curves stored by compute_visibility_convergence.py.

    python extras/fourier_step.py

Four times as many transforms as the production run, with the same memory.
The curves are saved to data/extras/fourier_step.npz.
"""
import contextlib
import io
import os
import time

import numpy as np

import _common
from compute_image import compute_observer_image
from compute_visibility import ring_averaged_visibility

PROFILES = 'data/visibility_convergence.npz'
NAMES = {'disk_n0': 'disk', 'disk_n1': 'photon ring'}


def main():
    if not os.path.exists(PROFILES):
        raise SystemExit(f"{PROFILES} not found; run compute_visibility_convergence.py first")
    reference = np.load(PROFILES)
    config, library = _common.load_setup()
    vis = config['visibility']
    n_pix, pad, refine = int(vis['resolution']), int(vis['zero_pad_factor']), int(vis['lattice_refinement'])
    q = np.linspace(1e-4, float(vis['q_max']), int(vis['n_q']))
    if int(reference['resolutions'][-1]) != n_pix or not np.allclose(reference['q'], q):
        raise SystemExit(f"{PROFILES} was computed with other settings; "
                         "rerun compute_visibility_convergence.py")

    with contextlib.redirect_stdout(io.StringIO()):
        Alpha, _, images = compute_observer_image(library, config, resolution=n_pix)
    dx = Alpha[0, 1] - Alpha[0, 0]
    print(f"N = {n_pix}, sampling step {1.0 / (pad * refine * n_pix * dx):.4f} (stored curves) "
          f"and {1.0 / (pad * 2 * refine * n_pix * dx):.4f}, bins of {q[1] - q[0]:.4f}")
    out = {'q': q}
    for name in NAMES:
        t0 = time.time()
        out[name] = ring_averaged_visibility(images[name], dx, q, pad, 2 * refine)
        diff = _common.relative_difference(reference[f'{name}_N{n_pix}'], out[name])
        ok = np.isfinite(diff)
        print(f"{NAMES[name]} ({time.time() - t0:.0f} s): median {np.median(diff[ok]):.2%}, "
              f"largest {diff[ok].max():.2%} (at q = {q[ok][np.argmax(diff[ok])]:.2f})", flush=True)
    os.makedirs(_common.OUTPUT_DIR, exist_ok=True)
    np.savez(os.path.join(_common.OUTPUT_DIR, 'fourier_step.npz'), **out)


if __name__ == '__main__':
    main()
