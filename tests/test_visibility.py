"""
Phase 5: FFT convention validation.

Verifies that the 2D FFT pipeline (zero-padding, frequency grid,
azimuthal averaging) reproduces the known analytical visibility of a
uniform solid circle: V(q) = 2 * J1(2*pi*q*R) / (2*pi*q*R),
normalised so V(0) = 1.
"""

import numpy as np
import pytest
from scipy.special import j1

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from compute_visibility import compute_visibility_2d, azimuthal_average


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

    @pytest.mark.parametrize("zero_pad_factor", [2, 4])
    def test_circle_visibility(self, zero_pad_factor):
        """Azimuthally averaged |V(q)| of a solid circle matches the
        Bessel function envelope 2*J1(x)/x to within 5%."""
        N = 256
        R_pix = 30  # circle radius in pixels

        image = _make_circle_image(N, R_pix)

        # Pixel spacing: map the N-pixel grid to physical coordinates
        # where the circle has radius R in physical units
        pixel_scale = 1.0  # physical units per pixel
        R_phys = R_pix * pixel_scale

        freq_grid, vis_2d = compute_visibility_2d(
            image, pixel_scale, zero_pad_factor)
        q_bins, vis_avg = azimuthal_average(freq_grid, vis_2d)

        # Normalise both to V(0) = 1
        vis_avg = vis_avg / vis_avg[0]
        vis_analytic = _analytic_circle_visibility(q_bins, R_phys)

        # Compare in the region where the signal is above noise floor
        # (the first ~3 lobes of the Bessel function)
        q_max = 3.0 / R_phys  # roughly 3 lobes
        mask = (q_bins > 0) & (q_bins < q_max)
        assert np.sum(mask) > 5, "Not enough frequency bins to test"

        rel_err = np.abs(vis_avg[mask] - vis_analytic[mask]) / np.clip(
            vis_analytic[mask], 0.01, None)
        assert np.mean(rel_err) < 0.05, (
            f"Mean relative error {np.mean(rel_err):.3f} exceeds 5%")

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
