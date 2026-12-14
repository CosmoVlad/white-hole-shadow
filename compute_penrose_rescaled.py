"""
Side-by-side Penrose diagrams of the eternal Schwarzschild spacetime and of the
collapse spacetime (dust shell) in the rescaled compactification (S > 1), with
colour-coded null geodesics through the observer.

The panel geometry, the crop, the infinity labels, and the font sizes are those
of compute_penrose_standard.py, so that the standard (S = 1) and the rescaled
figures can be compared directly.

Usage:
    python compute_penrose_rescaled.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import compute_penrose_standard as std
from compute_collapse import (_star_surface_cycloid, _draw_panel,
                              _draw_past_geodesics)
from compute_penrose import (BCRIT, _shade_singularity, _shade_disk_annulus,
                             _draw_eternal_geodesics)
from coordinates import schwarzschild_to_compactified
from diagram import PenroseDiagram
from helpers import apply_global_plot_settings, load_config


def _reference_crop(config, dpi):
    """Crop box of the standard figure, in inches (what bbox_inches='tight' gives)."""
    fig_ref = std.build_figure(config)
    fig_ref.set_dpi(dpi)
    bbox = fig_ref.get_tightbbox(fig_ref.canvas.get_renderer())
    plt.close(fig_ref)
    return bbox.padded(plt.rcParams['savefig.pad_inches'])


def _draw_eternal_panel(ax, config, layout):
    """Eternal diagram with the disk, the emitting surface, and the geodesics."""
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
    alpha_max = float(img_cfg.get('fov_bcrit', 4.0)) * BCRIT

    diagram = PenroseDiagram(
        scale=scale,
        grid_r_exterior=pen_cfg.get('grid_r_exterior'),
        grid_r_interior=pen_cfg.get('grid_r_interior'),
        grid_t=pen_cfg.get('grid_t'),
        ax=ax, labels=False, grid_lw=std.LW_GRID,
    )
    _shade_singularity(ax, r_min, scale)
    _shade_disk_annulus(ax, r_in, r_out, scale)
    _draw_eternal_geodesics(diagram, r_obs, r_in, r_out, r_cutoff, alpha_max)

    std.draw_infinity_labels(ax, left=True)

    # Region labels: near the bifurcation point, where the rescaled regions meet
    for x, y, name in [(0.25, 0, 'I'), (-0.25, 0, 'III'),
                       (0, 0.35, 'II'), (0, -0.35, 'IV')]:
        ax.text(x, y, rf'$\mathrm{{{name}}}$',
                ha='center', va='center', fontsize=std.FS_REGION)

    # Observer at t = 0
    u_obs, v_obs = schwarzschild_to_compactified(
        0.0, r_obs, scale=scale, hemisphere='right')
    ax.plot(u_obs, v_obs, 'ko', ms=std.MS_OBS, zorder=10)
    ax.annotate('Observer', (float(u_obs), float(v_obs)),
                xytext=(np.pi / 2 + 0.22, 0.30),
                ha='center', va='center', fontsize=std.FS_ANNOT, zorder=10,
                arrowprops=dict(std.ARROWPROPS))

    ax.set_xlim(layout['x_left_eternal'], np.pi / 2 + layout['x_right_pad'])
    ax.set_ylim(layout['y_bottom'], layout['y_top'])


def _draw_collapse_panel(ax, config, layout):
    """Collapse diagram with the disk and the past-directed geodesics."""
    physics = config.get('physics', {})
    img_cfg = config.get('image', {})
    pen_cfg = config.get('penrose', {})
    geo_cfg = config.get('geodesic_library', {})

    r_obs = float(physics.get('r_observer', 12.0))
    r_in = float(physics.get('r_in', 6.0))
    r_out = float(physics.get('r_out', 9.0))
    r_cutoff = float(geo_cfg.get('r_cutoff', 0.01))
    t_disk = float(physics.get('t_disk', -5.0))
    t_obs = float(physics.get('t_obs', 30.0))
    r_star_initial = float(physics.get('r_star_initial', 20.0))
    scale = float(img_cfg.get('scale', 10.0))
    r_min = float(pen_cfg.get('r_min', physics.get('r_min', 0.5)))

    grid_t = [float(t) for t in pen_cfg.get('grid_t', [-10, -5, -2, 0, 2, 5, 10])]
    grid_t_shifted = [t + t_obs for t in grid_t]

    r_star, v_star = _star_surface_cycloid(
        r_star_initial, r_cutoff=r_cutoff, v_horizon=0.0)

    x_right = np.pi / 2 + layout['x_right_pad']
    _draw_panel(ax, 0.0, scale, grid_t_shifted, None,
                r_star=r_star, v_star=v_star,
                grid_r_ext=pen_cfg.get('grid_r_exterior'), grid_t=grid_t,
                r_in=r_in, r_out=r_out, t_disk=t_disk, t_obs=t_obs,
                r_obs=r_obs, r_min_disp=r_min, matter_width_factor=0.5,
                x_right=x_right, y_bottom=layout['y_bottom'],
                y_top=layout['y_top'],
                draw_infty_labels=False, fs_observer=std.FS_ANNOT,
                x_observer_text=np.pi / 2 + 0.20)
    _draw_past_geodesics(ax, scale, 0.0, r_star=r_star, v_star=v_star,
                         r_star_initial=r_star_initial, r_obs=r_obs,
                         r_in=r_in, r_out=r_out, t_disk=t_disk, t_obs=t_obs,
                         r_cutoff=r_cutoff)

    std.draw_infinity_labels(ax, left=False)

    # Same left margin of the stellar interior as in the standard figure
    x_clip = layout['x_left_matter']
    clip = Rectangle((x_clip, layout['y_bottom']), x_right - x_clip,
                     layout['y_top'] - layout['y_bottom'],
                     transform=ax.transData)
    for artist in ax.lines + ax.patches:
        artist.set_clip_path(clip)

    ax.set_xlim(layout['x_left_col'], x_right)
    ax.set_ylim(layout['y_bottom'], layout['y_top'])


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    physics = config.get('physics', {})
    geo_cfg = config.get('geodesic_library', {})
    r_star_initial = float(physics.get('r_star_initial', 20.0))
    r_cutoff = float(geo_cfg.get('r_cutoff', 0.01))

    dpi = 200
    layout = std.two_panel_layout(r_star_initial, r_cutoff)
    crop = _reference_crop(config, dpi)

    print("\nPenrose rescaled-coords comparison with geodesics")
    fig, axes = std.make_two_panel_figure(layout)
    _draw_eternal_panel(axes[0], config, layout)
    _draw_collapse_panel(axes[1], config, layout)

    os.makedirs('figures', exist_ok=True)
    outpath = 'figures/penrose_rescaled_geodesics.png'
    fig.savefig(outpath, dpi=dpi, bbox_inches=crop)
    plt.close(fig)
    print(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
