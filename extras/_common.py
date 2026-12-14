"""Shared pieces of the check scripts.

Importing this module puts the repository root on the import path, so that
the scripts of this folder can use the pipeline modules.  The scripts are
meant to be run from the repository root, where config.yaml and data/ live:

    python extras/<script>.py
"""
import os
import sys

import numpy as np
from scipy.special import jv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from compute_image import (build_r_interpolator, g_disk,     # noqa: E402
                           image_observer_radius, load_library)
from helpers import load_config                              # noqa: E402

LIBRARY = 'data/geodesic_library.npz'
OUTPUT_DIR = 'data/extras'


def load_setup():
    """Configuration and geodesic library, with a check of the observer radius."""
    if not os.path.exists('config.yaml'):
        raise SystemExit("config.yaml not found; run the script from the repository root")
    config = load_config()
    library = load_library(LIBRARY)
    if abs(library['r_observer'] - image_observer_radius(config)) > 0.01:
        raise SystemExit(f"{LIBRARY} was built for another observer radius; "
                         "run compute_image.py first")
    return config, library


def polar_intensity(library, config, b, n_psi, order):
    """Intensity of the disk image of a given order on a polar grid (b, psi).

    The same recipe as for a pixel of the image, evaluated at the nodes of
    the polar grid: order 0 is the direct image, order 1 the photon ring.
    Points of a higher order that are covered by the direct image are dark,
    because the disk is opaque.

    Returns (psi, intensity) with intensity[i, k] at b[i], psi[k].
    """
    physics = config['physics']
    r_obs = image_observer_radius(config)
    iota = np.radians(float(physics['inclination_deg']))
    r_in, r_out = float(physics['r_in']), float(physics['r_out'])
    r_interp = build_r_interpolator(library, 5)
    psi = 2.0 * np.pi * np.arange(n_psi) / n_psi
    B, PSI = np.meshgrid(b, psi, indexing='ij')
    Phi_0 = np.arctan2(-1.0 / np.tan(iota), np.cos(PSI))
    Phi_0 = np.where(Phi_0 < 0, Phi_0 + np.pi, Phi_0)

    def emission_radius(n):
        pts = np.column_stack([B.ravel(), (Phi_0 + n * np.pi).ravel()])
        r_e = r_interp(pts).reshape(B.shape)
        return r_e, np.isfinite(r_e) & (r_e >= r_in) & (r_e <= r_out)

    r_e, hit = emission_radius(order)
    if order > 0:
        hit &= ~emission_radius(0)[1]
    intensity = np.zeros(B.shape)
    b_phi = B * np.sin(PSI) * np.sin(iota)
    intensity[hit] = g_disk(r_e[hit], b_phi[hit], r_obs) ** 3
    return psi, intensity


def azimuthal_modes(intensity, m_max):
    """g_m(b) for m = 0..m_max, with I(b, psi) = sum_m g_m(b) exp(i m psi)."""
    return (np.fft.fft(intensity, axis=1) / intensity.shape[1])[:, :m_max + 1]


def hankel_transforms(b, modes, q):
    """int g_m(b) J_m(2 pi b q) b db for every mode (trapezoidal rule in b)."""
    weight = np.gradient(b) * b
    weight[0] *= 0.5
    weight[-1] *= 0.5
    arg = 2.0 * np.pi * np.outer(q, b)
    out = np.empty((q.size, modes.shape[1]), dtype=complex)
    for m in range(modes.shape[1]):
        out[:, m] = jv(m, arg) @ (modes[:, m] * weight)
    return out


def rms_from_modes(transforms):
    """sqrt(<|V|^2>) = 2 pi sqrt(sum over all integer m), with |V_-m| = |V_m|."""
    power = np.abs(transforms) ** 2
    return 2.0 * np.pi * np.sqrt(power[:, 0] + 2.0 * power[:, 1:].sum(axis=1))


def fit_circle(x, y):
    """Least-squares circle through the points (x, y): centre and radius."""
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    (x0, y0, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    return x0, y0, np.sqrt(c + x0 * x0 + y0 * y0)


def edges(b, intensity):
    """Inner and outer edge b(psi) of the lit region of a polar image."""
    lit = intensity > 0
    inner = b[np.argmax(lit, axis=0)]
    outer = b[len(b) - 1 - np.argmax(lit[::-1], axis=0)]
    return inner, outer


def relative_difference(x, reference):
    return np.abs(x / reference - 1.0)
