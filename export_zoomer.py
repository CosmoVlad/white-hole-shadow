"""
Export geodesics for the interactive Penrose-diagram widget (docs/).

Integrates the same null geodesics as compute_penrose.py (vertical
cross section of the observer's sky, 3-colour classification) and
writes them as null Kruskal-Szekeres pairs (P, Q) = (V + U, V - U)
to docs/zoomer_data.js.  The null pairs are scale-invariant: the
widget applies the compactification u = [arctan(P/S) - arctan(Q/S)]/2,
v = [arctan(P/S) + arctan(Q/S)]/2 in the browser for any S.

Usage:
    python export_zoomer.py
"""

import json
import os

import numpy as np

from compute_penrose import BCRIT, _crosses_disk, _integrate_ef_geodesic
from helpers import load_config

EXP_CLIP = 250.0


def _exp_clipped(x):
    """exp with the same +-250 exponent guard as coordinates.py."""
    return np.exp(np.clip(x, -EXP_CLIP, EXP_CLIP))


def _ef_segment_to_null_ks(r, coord, is_v):
    """EF segment -> null KS pair (P, Q) via the exact identities.

    Ingoing v:  P = e^{v/4},                Q = (1 - r/2) e^{r/2} e^{-v/4}
    Outgoing u: P = (r/2 - 1) e^{r/2} e^{u/4},  Q = -e^{-u/4}
    (right hemisphere; pure exponentials, no cancellation).
    """
    r = np.asarray(r, dtype=float)
    coord = np.asarray(coord, dtype=float)

    with np.errstate(divide='ignore'):
        log_abs = np.where(r == 2.0, -np.inf, np.log(np.abs(r / 2.0 - 1.0)))

    if is_v:
        P = _exp_clipped(coord / 4.0)
        Q = np.where(r >= 2.0, -1.0, 1.0) * _exp_clipped(
            log_abs + r / 2.0 - coord / 4.0)
    else:
        P = np.where(r >= 2.0, 1.0, -1.0) * _exp_clipped(
            log_abs + r / 2.0 + coord / 4.0)
        Q = -_exp_clipped(-coord / 4.0)
    return P, Q


def _compactify(P, Q, scale):
    a = np.arctan(P / scale)
    b = np.arctan(Q / scale)
    return 0.5 * (a - b), 0.5 * (a + b)


def _thin(P, Q, tol=0.006, scales=(1.0, 10.0)):
    """Keep points spaced >= tol in compactified space at reference scales."""
    n = len(P)
    if n <= 2:
        return P, Q
    uv = [_compactify(P, Q, s) for s in scales]
    keep = [0]
    last = 0
    for i in range(1, n):
        d = max(np.hypot(u[i] - u[last], v[i] - v[last]) for u, v in uv)
        if d >= tol:
            keep.append(i)
            last = i
    if keep[-1] != n - 1:
        keep.append(n - 1)
    idx = np.array(keep)
    return P[idx], Q[idx]


def _round6(x):
    return float(f'{x:.6g}')


def main():
    config = load_config()
    physics = config.get('physics', {})
    img_cfg = config.get('image', {})
    geo_cfg = config.get('geodesic_library', {})
    pen_cfg = config.get('penrose', {})

    r_obs = float(physics.get('r_observer', 500.0))
    r_in = float(physics.get('r_in', 6.0))
    r_out = float(physics.get('r_out', 30.0))
    r_min = float(pen_cfg.get('r_min', physics.get('r_min', 1.0)))
    r_cutoff = float(geo_cfg.get('r_cutoff', 0.01))
    scale = float(img_cfg.get('scale', 2.0))
    fov_bcrit = float(img_cfg.get('fov_bcrit', 4.0))
    alpha_max = fov_bcrit * BCRIT

    # --- b selection: mirrors compute_penrose.main() exactly ---
    b_cap = np.array([1.0, 2.5, 4.0, BCRIT * 0.9, BCRIT * 0.99])
    b_scat_near = BCRIT * np.array([1.01, 1.03, 1.05, 1.08, 1.1,
                                    1.15, 1.2, 1.3, 1.5, 1.8])
    b_nodisk = np.sqrt(r_out**3 / (r_out - 2.0))
    b_scat_far_disk = np.array([b for b in [BCRIT * 2.0, BCRIT * 2.5,
                                            BCRIT * 3.0, BCRIT * 3.5]
                                if b < b_nodisk])
    b_scat_far_free = np.linspace(b_nodisk * 1.1,
                                  min(alpha_max, r_obs * 0.9), 3)

    b_all = np.concatenate([b_cap, b_scat_near,
                            b_scat_far_disk, b_scat_far_free])
    b_all = np.sort(np.unique(b_all[b_all > 0]))

    print(f"Widget export: {len(b_all)} geodesics, r_obs={r_obs}")

    geodesics = []
    n_pts = 0
    for b_val in b_all:
        is_captured = b_val < BCRIT
        segments = _integrate_ef_geodesic(b_val, r_obs, r_cutoff=r_cutoff)
        disk = _crosses_disk(segments, r_in, r_out)
        cls = 'cap' if is_captured else ('disk' if disk else 'free')

        segs = []
        for r_arr, coord_arr, is_v in segments:
            if len(r_arr) < 2:
                continue
            P, Q = _ef_segment_to_null_ks(r_arr, coord_arr, is_v)
            P, Q = _thin(P, Q)
            n_pts += len(P)
            segs.append([[_round6(p), _round6(q)] for p, q in zip(P, Q)])
        geodesics.append({'b': _round6(b_val), 'cls': cls, 'segs': segs})
        print(f"    b={b_val:8.3f}  {cls}  "
              f"({sum(len(s) for s in geodesics[-1]['segs'])} pts)")

    data = {
        'meta': {
            'r_obs': r_obs, 'r_in': r_in, 'r_out': r_out, 'r_min': r_min,
            'bcrit': _round6(BCRIT), 'scale_default': scale,
            'grid_r_exterior': pen_cfg.get('grid_r_exterior'),
            'grid_r_interior': pen_cfg.get('grid_r_interior'),
            'grid_t': pen_cfg.get('grid_t'),
        },
        'geodesics': geodesics,
    }

    os.makedirs('docs', exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'))
    with open('docs/zoomer_data.js', 'w') as f:
        f.write('// Generated by export_zoomer.py -- do not edit.\n')
        f.write(f'const ZOOMER_DATA = {payload};\n')
    kb = os.path.getsize('docs/zoomer_data.js') / 1024
    print(f"  {n_pts} points total -> docs/zoomer_data.js ({kb:.0f} KB)")


if __name__ == '__main__':
    main()
