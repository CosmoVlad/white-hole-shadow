"""Sizes of the image features quoted in the paper (Sections 4 and 4.1, Appendix A.2).

From the direct image and the photon ring sampled in polar coordinates:
the extent of the direct image, the width of the ring, the shift of each
feature from the projected centre of the black hole, and the parameter
w / (4 pi a) of the focal expansion (width over mean radius).

    python extras/image_geometry.py
"""
import numpy as np

import _common


def main():
    config, library = _common.load_setup()
    grids = {'disk': (0, np.arange(4.8, 11.6, 2e-3)), 'photon ring': (1, np.arange(5.25, 5.95, 2e-4))}
    for name, (order, b) in grids.items():
        psi, intensity = _common.polar_intensity(library, config, b, 360, order)
        inner, outer = _common.edges(b, intensity)
        width = outer - inner
        centres = [_common.fit_circle(e * np.sin(psi), e * np.cos(psi))[:2] for e in (inner, outer)]
        alpha_0, beta_0 = np.mean(centres, axis=0)
        flux = (intensity * b[:, None]).sum(axis=1)
        a = np.sum(flux * b) / np.sum(flux)
        print(f"{name}: b from {inner.min():.3f} to {outer.max():.3f}; "
              f"width median {np.median(width):.3f} (from {width.min():.3f} to {width.max():.3f}); "
              f"centre of the edges at (alpha, beta) = ({alpha_0:.3f}, {beta_0:.3f}); "
              f"mean radius a = {a:.3f}, w / (4 pi a) = {np.median(width) / (4 * np.pi * a):.4f}")


if __name__ == '__main__':
    main()
