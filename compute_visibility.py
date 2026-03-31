"""
Phase 5: Visibility Analysis (Figures 3 and 4)

Loads the observer-sky image produced by compute_image.py, computes the
2D FFT visibility amplitudes (with and without the white-hole bright
spot), and produces:
  - Figure 3: Two-panel 2D visibility amplitude maps.
  - Figure 4: Azimuthally averaged visibility profiles.

Usage:
    python compute_visibility.py
"""

import numpy as np
from helpers import apply_global_plot_settings, load_config


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    visibility_cfg = config.get('visibility', {})
    zero_pad_factor = visibility_cfg.get('zero_pad_factor', 2)

    # ------------------------------------------------------------------
    # Phase 5.1: Compute 2D FFT
    # ------------------------------------------------------------------
    # TODO: Load image from compute_image.py output.
    # TODO: Zero-pad to 2N x 2N.
    # TODO: Compute V_tilde(u,v) = FFT2[I(alpha, beta)].
    # TODO: Produce two transforms: disk-only and disk+spot.

    # ------------------------------------------------------------------
    # Phase 5.2: Figure 3 — Two-panel 2D visibility amplitudes
    # ------------------------------------------------------------------
    # TODO: Panel (a): |V_tilde| disk-only.
    # TODO: Panel (b): |V_tilde| disk+spot.
    # TODO: Shared log colour scale and axis limits.
    # fig.savefig('figures/visibility_2d.png', dpi=150, bbox_inches='tight')

    # ------------------------------------------------------------------
    # Phase 5.3: Figure 4 — Azimuthally averaged visibility profile
    # ------------------------------------------------------------------
    # TODO: Azimuthal average in annular bins of q = sqrt(u^2 + v^2).
    # TODO: Curve (a): disk-only (dashed blue).
    # TODO: Curve (b): disk+spot (solid red).
    # TODO: Log scale y-axis, legend, grid.
    # fig.savefig('figures/visibility_profile.png', dpi=150, bbox_inches='tight')

    print("compute_visibility.py: not yet implemented (Phase 5)")


if __name__ == '__main__':
    main()
