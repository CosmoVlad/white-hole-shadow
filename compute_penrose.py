"""
Phase 4: Penrose Diagram (Figure 2)

Integrates null geodesics in EF coordinates, classifies them using the
3-colour scheme (disk-crossing vs. non-crossing), and renders the
colour-coded Penrose diagram with accretion-disk shading.

Usage:
    python compute_penrose.py
"""

import numpy as np
from diagram import PenroseDiagram
from trajectories import compute_null_geodesics
from helpers import apply_global_plot_settings, load_config


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    physics = config.get('physics', {})
    geodesic = config.get('geodesic_library', {})
    image = config.get('image', {})

    scale = image.get('scale', 2.0)
    diagram = PenroseDiagram(scale=scale)

    rays = compute_null_geodesics(
        r0=physics.get('r_observer', 500.0),
        b_max_ratio=geodesic.get('b_max_ratio', 2.0),
        num_b=geodesic.get('num_b', 2000),
        lambda_max=geodesic.get('lambda_max', 5000.0),
        r_max=geodesic.get('r_max', 50.0),
        r_min=physics.get('r_min', 0.1),
    )

    for (r, coord, is_v, is_captured) in rays:
        color = 'hotpink' if is_captured else 'cornflowerblue'
        diagram.add_ef_trajectory(r, coord, is_v=is_v, color=color, lw=1.0, alpha=0.7)

    diagram.save('figures/penrose_geodesics.png')
    print("Saved Figure 2 → figures/penrose_geodesics.png")


if __name__ == '__main__':
    main()
