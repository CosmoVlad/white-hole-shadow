"""
FFT convention validation.

Verifies that the FFT routines of compute_visibility.py reproduce the
known analytical visibility of a uniform solid circle,
V(q) = 2 * J1(2*pi*q*R) / (2*pi*q*R), normalised so V(0) = 1, and that the
normalisation of the 2D transform obeys Parseval's theorem.
"""

import numpy as np
import pytest
from scipy.special import j1

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from compute_visibility import compute_visibility_2d, ring_averaged_visibility


def _make_circle_image(N, R_pix):
    """Create an N×N image of a uniform circle with radius R_pix pixels."""
    x = np.arange(N) - N // 2
    X, Y = np.meshgrid(x, x)
    return (X**2 + Y**2 <= R_pix**2).astype(float)


def _analytic_circle_visibility(q, R):
    """Analytic visibility of a uniform circle of radius R.

    V(q) = 2 * J1(2*pi*q*R) / (2*pi*q*R),  normalised to V(0) = 1.
    """
    arg = 2.0 * np.pi * q * R
    v = np.ones_like(arg)
    nz = arg != 0
    v[nz] = 2.0 * j1(arg[nz]) / arg[nz]
    return np.abs(v)


class TestFFTConventions:
    """Validate the FFT pipeline against an analytical Fourier transform."""

    @pytest.mark.parametrize("zero_pad_factor, refine", [(2, 4), (4, 2)])
    def test_circle_visibility(self, zero_pad_factor, refine):
        """sqrt(<|V|^2>) of a solid circle in bins of q matches the Airy pattern.

        The numerical value is an rms over the points of the Fourier lattice
        that fall in a bin.  The analytical pattern is therefore averaged in
        the same way, over the same lattice points and bins, and not taken
        at the bin centres: next to its nulls the two would differ by a
        large factor for any finite bin width.
        """
        N = 1024
        R_pix = 200
        pixel_scale = 0.05                  # physical units per pixel
        R_phys = R_pix * pixel_scale
        image = _make_circle_image(N, R_pix)

        # 60 bins over the first three lobes of the pattern
        q = np.linspace(1e-4, 3.0 / R_phys, 60)
        dq = q[1] - q[0]
        flux = image.sum() * pixel_scale**2
        rms = ring_averaged_visibility(image, pixel_scale, q,
                                       zero_pad_factor, refine) / flux

        # The refined lattice is that of an image padded by zero_pad_factor * refine.
        # Row by row, to keep the memory low.
        k = np.fft.fftfreq(zero_pad_factor * refine * N, d=pixel_scale)
        power = np.zeros(q.size)
        count = np.zeros(q.size)
        for k_row in k:
            Q = np.hypot(k, k_row)
            idx = np.rint((Q - q[0]) / dq).astype(int)
            ok = (idx >= 0) & (idx < q.size)
            power += np.bincount(idx[ok], minlength=q.size,
                                 weights=_analytic_circle_visibility(Q[ok], R_phys)**2)
            count += np.bincount(idx[ok], minlength=q.size)
        assert np.all(count > 0), "Empty bins in the test grid"
        rms_analytic = np.sqrt(power / count)

        # The remaining difference comes from the pixelated edge of the circle
        rel_err = np.abs(rms / rms_analytic - 1.0)
        assert np.median(rel_err) < 0.005, (
            f"Median relative error {np.median(rel_err):.4f} exceeds 0.5%")
        assert np.max(rel_err) < 0.03, (
            f"Largest relative error {np.max(rel_err):.4f} exceeds 3%")

    def test_parseval(self):
        """Parseval's theorem: N_pad^2 * sum|V|^2 = sum|I|^2.

        Our V = FFT / N_pad^2, so the unnormalised Parseval relation
        sum|I|^2 = (1/N_pad^2)*sum|V_unnorm|^2 becomes
        sum|I|^2 = N_pad^2 * sum|V|^2.
        """
        N = 128
        image = _make_circle_image(N, 20)
        pixel_scale = 1.0
        zero_pad = 2
        N_pad = zero_pad * N
        freq_grid, vis_2d = compute_visibility_2d(image, pixel_scale, zero_pad)

        power_image = np.sum(image**2)
        power_fourier = np.sum(np.abs(vis_2d)**2) * N_pad**2

        ratio = power_fourier / power_image
        assert 0.95 < ratio < 1.05, (
            f"Parseval ratio {ratio:.4f} outside [0.95, 1.05]")
