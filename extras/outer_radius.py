"""Dependence of the disk and ring visibilities on the outer radius of the disk (Section 4.1).

For each outer radius the image is rendered and transformed as in
compute_visibility.py.  The geodesic library does not depend on the outer
radius.  The script prints the ratio of the ring level to the disk level,
both taken as the rms of the curve in a sliding window in q.

    python extras/outer_radius.py [--r-out 7.5 9 12 15 18] [--window 0.5]

Each outer radius costs one production run of the two features.  The curves
are saved to data/extras/outer_radius.npz and reused on the next call.
"""
import argparse
import contextlib
import copy
import io
import os
import time

import numpy as np

import _common
from compute_image import compute_observer_image
from compute_visibility import ring_averaged_visibility
from compute_visibility_convergence import windowed_level

CENTRES = (1, 2, 3, 4, 5, 6, 8, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--r-out', type=float, nargs='+', default=[7.5, 9.0, 12.0, 15.0, 18.0])
    parser.add_argument('--window', type=float, default=0.5, help='width in q of the sliding window')
    args = parser.parse_args()

    config, library = _common.load_setup()
    vis = config['visibility']
    n_pix, pad, refine = int(vis['resolution']), int(vis['zero_pad_factor']), int(vis['lattice_refinement'])
    q = np.linspace(1e-4, float(vis['q_max']), int(vis['n_q']))
    path = os.path.join(_common.OUTPUT_DIR, 'outer_radius.npz')
    data = dict(np.load(path)) if os.path.exists(path) else {}
    if 'q' in data and not (data['q'].size == q.size and np.allclose(data['q'], q)):
        data = {}
    data['q'] = q

    os.makedirs(_common.OUTPUT_DIR, exist_ok=True)
    for r_out in args.r_out:
        if f'disk_n1_{r_out:g}' in data:
            continue
        t0 = time.time()
        cfg = copy.deepcopy(config)
        cfg['physics']['r_out'] = r_out
        with contextlib.redirect_stdout(io.StringIO()):
            Alpha, Beta, images = compute_observer_image(library, cfg, resolution=n_pix)
        dx = Alpha[0, 1] - Alpha[0, 0]
        lit = images['disk_n0'] > 0
        data[f'extent_{r_out:g}'] = np.hypot(Alpha[lit], Beta[lit]).max()
        images = {name: images[name] for name in ('disk_n0', 'disk_n1')}   # frees the other features
        del Alpha, Beta, lit
        for name in ('disk_n0', 'disk_n1'):
            data[f'{name}_{r_out:g}'] = ring_averaged_visibility(images[name], dx, q, pad, refine)
        np.savez(path, **data)
        print(f"r_out = {r_out:g} done ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nRatio of the ring level to the disk level (windows of {args.window:g} in q)")
    print(f"{'r_out':>6s} {'image out to b':>15s} | " + ' '.join(f"q={c:<4g}" for c in CENTRES)
          + " | ratio above 0.8 for")
    for r_out in args.r_out:
        ratio = (windowed_level(q, data[f'disk_n1_{r_out:g}'], args.window)
                 / windowed_level(q, data[f'disk_n0_{r_out:g}'], args.window))
        ok = np.isfinite(ratio)
        above = q[ok][ratio[ok] > 0.8]
        span = f"{above.min():.1f} < q < {above.max():.1f}" if above.size else "no baseline"
        print(f"{r_out:6g} {float(data[f'extent_{r_out:g}']):15.2f} | "
              + ' '.join(f"{np.interp(c, q[ok], ratio[ok]):6.2f}" for c in CENTRES)
              + f" | {span} (largest {ratio[ok].max():.2f})")


if __name__ == '__main__':
    main()
