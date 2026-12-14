"""
Side-by-side Penrose diagrams of the eternal Schwarzschild spacetime and of the
collapse spacetime (dust shell) in the standard (S = 1) compactification, with
two stationary observers in each panel.  Motivates the observer-adapted
rescaling of Section 2 of the paper.

Usage:
    python compute_penrose_standard.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path

from coordinates import (schwarzschild_to_compactified,
                         schwarzschild_to_ks, ks_to_compactified,
                         ef_to_compactified)
from compute_collapse import (_star_surface_cycloid, _singularity_curve,
                              _matter_polygon, _clip_polygon,
                              _draw_collapse_background, _draw_star_surface)
from helpers import apply_global_plot_settings, load_config


LW_BDY = 1.6          # boundaries, horizons, singularities
LW_GRID = 0.8         # coordinate grid
MS_OBS = 5            # observer marker size
FS_INFTY = 22         # infinity labels
FS_REGION = 24        # region labels
FS_ANNOT = 20         # observer annotations

ARROWPROPS = dict(arrowstyle='simple,head_length=5,head_width=3,tail_width=0.3',
                  connectionstyle='arc3,rad=-0.3',
                  facecolor='black', edgecolor='black',
                  mutation_scale=2, shrinkB=8)


def _annotate_observer(ax, xy, xytext, label, rad=-0.3):
    """Draw a curved arrow from xytext to xy with a label centered at xytext."""
    arrowprops = dict(ARROWPROPS)
    arrowprops['connectionstyle'] = f'arc3,rad={rad}'
    ax.annotate(label, xy, xytext=xytext,
                ha='center', va='center', fontsize=FS_ANNOT, zorder=10,
                arrowprops=arrowprops)


def draw_infinity_labels(ax, left=True):
    """Infinity labels of the right exterior and, optionally, of the left one.

    Offsets are perpendicular to the diagonal boundaries and tuned for the
    two-panel layout of this module (fig_h = 6).
    """
    off = 0.09
    ax.text(3 * np.pi / 8 + off, np.pi / 8 + off, r'$\mathscr{I}^+$',
            ha='center', va='center', rotation=-45, fontsize=FS_INFTY)
    ax.text(3 * np.pi / 8 + off, -np.pi / 8 - off, r'$\mathscr{I}^-$',
            ha='center', va='center', rotation=45, fontsize=FS_INFTY)
    if left:
        ax.text(-3 * np.pi / 8 - off, np.pi / 8 + off, r'$\mathscr{I}^+$',
                ha='center', va='center', rotation=45, fontsize=FS_INFTY)
        ax.text(-3 * np.pi / 8 - off, -np.pi / 8 - off, r'$\mathscr{I}^-$',
                ha='center', va='center', rotation=-45, fontsize=FS_INFTY)
    ax.text(np.pi / 2 + 0.04, 0, r'$i^0$',
            ha='left', va='center', fontsize=FS_INFTY)
    if left:
        ax.text(-np.pi / 2 - 0.04, 0, r'$i^0$',
                ha='right', va='center', fontsize=FS_INFTY)
    ax.text(np.pi / 4, np.pi / 4 + 0.05, r'$i^+$',
            ha='center', va='bottom', fontsize=FS_INFTY)
    ax.text(np.pi / 4, -np.pi / 4 - 0.05, r'$i^-$',
            ha='center', va='top', fontsize=FS_INFTY)
    if left:
        ax.text(-np.pi / 4, np.pi / 4 + 0.05, r'$i^+$',
                ha='center', va='bottom', fontsize=FS_INFTY)
        ax.text(-np.pi / 4, -np.pi / 4 - 0.05, r'$i^-$',
                ha='center', va='top', fontsize=FS_INFTY)


def _plot_rmin(ax, r_min, scale, hemispheres=('right', 'left'), u_min=None):
    """Draw the surface r = r_min as a blue line matching the singularity.

    Constant-r curves are Killing orbits, so the loci are independent of any
    time translation.  *u_min* clips the line for the collapse panel, where
    only the singularity segment to the future of the stellar surface
    survives.
    """
    t_sweep = np.linspace(-50, 50, 4000)

    for hemisphere in hemispheres:
        u_rm, v_rm = schwarzschild_to_compactified(
            t_sweep, np.full_like(t_sweep, r_min),
            scale=scale, hemisphere=hemisphere)
        if u_min is not None:
            mask_rm = u_rm >= u_min
            u_rm, v_rm = u_rm[mask_rm], v_rm[mask_rm]
        ax.plot(u_rm, v_rm, color='#0066ff', linewidth=2.0, zorder=3)


# =====================================================================
# Eternal panel
# =====================================================================

def _draw_eternal_panel(ax, scale, grid_r_exterior, grid_r_interior, grid_t,
                        r_close, r_distant, x_right_pad, r_min=None):
    """Four-region Penrose diagram, no disk or geodesics, two observers."""
    t_sweep = np.linspace(-15, 15, 2000)
    t_raw = np.linspace(-15, 15, 1000)
    r_sing = np.zeros_like(t_raw)

    # Emitting surface r = r_min (Regions II and IV)
    if r_min is not None:
        _plot_rmin(ax, r_min, scale)

    # Singularities
    for hemisphere in ('right', 'left'):
        U, V = schwarzschild_to_ks(t_raw, r_sing, hemisphere=hemisphere)
        u, v = ks_to_compactified(U, V, scale=scale)
        ax.plot(u, v, color='#0066ff', linewidth=2.0, zorder=3)

    # Horizons
    U_horiz = np.linspace(-1000, 1000, 2000)
    for Vsign in (+1, -1):
        uh, vh = ks_to_compactified(U_horiz, Vsign * U_horiz, scale=scale)
        ax.plot(uh, vh, color='black', linestyle='--',
                linewidth=LW_BDY, zorder=2)

    # Conformal boundary (null infinity)
    u_inf_right = np.linspace(np.pi / 4, np.pi / 2, 100)
    ax.plot(u_inf_right, np.pi / 2 - u_inf_right, 'k-', lw=LW_BDY)
    ax.plot(u_inf_right, u_inf_right - np.pi / 2, 'k-', lw=LW_BDY)
    u_inf_left = np.linspace(-np.pi / 2, -np.pi / 4, 100)
    ax.plot(u_inf_left, u_inf_left + np.pi / 2, 'k-', lw=LW_BDY)
    ax.plot(u_inf_left, -u_inf_left - np.pi / 2, 'k-', lw=LW_BDY)

    # Infinity labels
    draw_infinity_labels(ax, left=True)

    # Coordinate grid
    gc, ga, gw = 'gray', 0.4, LW_GRID
    for r_val in (grid_r_exterior or [2.5, 3, 4, 6, 10, 20, 50]):
        for hemisphere in ('right', 'left'):
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r_val),
                                       hemisphere=hemisphere)
            u, v = ks_to_compactified(U, V, scale=scale)
            ax.plot(u, v, color=gc, alpha=ga, lw=gw)
    for r_val in (grid_r_interior or [0.5, 1.0, 1.5, 1.9]):
        for hemisphere in ('right', 'left'):
            U, V = schwarzschild_to_ks(t_sweep, np.full_like(t_sweep, r_val),
                                       hemisphere=hemisphere)
            u, v = ks_to_compactified(U, V, scale=scale)
            ax.plot(u, v, color=gc, alpha=ga, lw=gw)
    r_sweep_out = np.exp(np.linspace(np.log(2.001), np.log(1000), 2000))
    r_sweep_in = np.linspace(0.001, 1.999, 1000)
    for t_val in (grid_t or [-10, -5, -2, 0, 2, 5, 10]):
        for r_sweep in (r_sweep_out, r_sweep_in):
            for hemisphere in ('right', 'left'):
                U, V = schwarzschild_to_ks(np.full_like(r_sweep, t_val), r_sweep,
                                           hemisphere=hemisphere)
                u, v = ks_to_compactified(U, V, scale=scale)
                ax.plot(u, v, color=gc, alpha=ga, lw=gw)

    # Region labels (placed inside each region)
    ax.text(np.pi / 4, 0, r'$\mathrm{I}$',
            ha='center', va='center', fontsize=FS_REGION)
    ax.text(-np.pi / 4, 0, r'$\mathrm{III}$',
            ha='center', va='center', fontsize=FS_REGION)
    ax.text(0, 0.35, r'$\mathrm{II}$',
            ha='center', va='center', fontsize=FS_REGION)
    ax.text(0, -0.35, r'$\mathrm{IV}$',
            ha='center', va='center', fontsize=FS_REGION)

    # Observers at t = 0
    u_c, v_c = schwarzschild_to_compactified(0.0, r_close,
                                             scale=scale, hemisphere='right')
    u_d, v_d = schwarzschild_to_compactified(0.0, r_distant,
                                             scale=scale, hemisphere='right')
    ax.plot(u_c, v_c, marker='o', markerfacecolor='black',
            markeredgecolor='black', ms=MS_OBS, linestyle='None', zorder=10)
    ax.plot(u_d, v_d, marker='o', markerfacecolor='white',
            markeredgecolor='black', markeredgewidth=1.0,
            ms=MS_OBS, linestyle='None', zorder=10)

    # Curved-arrow annotations (text centered horizontally at arrow start)
    x_text = np.pi / 2 + 0.22
    _annotate_observer(ax, (float(u_c), float(v_c)),
                       (x_text, 0.55),
                       rf'$r_0 = {int(r_close)}$', rad=0.35)
    _annotate_observer(ax, (float(u_d), float(v_d)),
                       (x_text, -0.55),
                       rf'$r_0 = {int(r_distant)}$', rad=-0.35)

    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_xlim(-np.pi / 2 - 0.12, np.pi / 2 + x_right_pad)


# =====================================================================
# Collapse panel
# =====================================================================

def _draw_collapse_panel(ax, scale, t_shift, r_star_initial, r_cutoff,
                         grid_r_ext, grid_t, r_close, r_distant,
                         x_right_pad, r_min=None):
    """Collapse Penrose diagram, no disk, two observers."""
    matter_width_factor = 0.5

    r_star, v_star = _star_surface_cycloid(r_star_initial,
                                           r_cutoff=r_cutoff, v_horizon=0.0)
    u_star_pen, v_star_pen = ef_to_compactified(r_star, v_star, is_v=True,
                                                scale=scale, t_shift=t_shift)
    u_star_at_sing = u_star_pen[-1]

    # Surface r = r_min (surviving BH segment only)
    if r_min is not None:
        _plot_rmin(ax, r_min, scale, hemispheres=('right',),
                   u_min=u_star_at_sing)

    u_sing, v_sing = _singularity_curve(scale, u_star_at_sing)
    u_poly, v_poly = _matter_polygon(u_star_pen, v_star_pen, u_sing, v_sing,
                                     width_factor=matter_width_factor)
    u_clip, v_clip = _clip_polygon(u_star_pen, v_star_pen, u_sing, v_sing)
    clip_path = Path(np.column_stack([u_clip, v_clip]))
    full_u_left = min(np.min(u_star_pen), u_sing[0]) - 0.05
    u_left = u_star_at_sing - matter_width_factor * (u_star_at_sing - full_u_left)

    _draw_collapse_background(ax, scale, grid_r_ext, grid_t,
                              t_shift=t_shift,
                              u_star_at_sing=u_star_at_sing,
                              u_left_shading=u_left,
                              poly_path=clip_path,
                              t_labels=None,
                              grid_t_interior=grid_t,
                              draw_infty_labels=False)
    _draw_star_surface(ax, u_star_pen, v_star_pen, u_poly, v_poly)

    # Infinity labels matching the eternal panel
    draw_infinity_labels(ax, left=False)

    # Region labels (inside each region, clear of the stellar interior and singularity)
    ax.text(np.pi / 3, 0.18, r'$\mathrm{I}$',
            ha='center', va='center', fontsize=FS_REGION)
    u_II = 0.5 * (u_star_at_sing + np.pi / 4)
    v_II = np.pi / 4 - 0.15
    ax.text(u_II, v_II, r'$\mathrm{II}$',
            ha='center', va='center', fontsize=FS_REGION)

    # Observers at t = 0
    u_c, v_c = schwarzschild_to_compactified(0.0, r_close, scale=scale,
                                             hemisphere='right', t_shift=t_shift)
    u_d, v_d = schwarzschild_to_compactified(0.0, r_distant, scale=scale,
                                             hemisphere='right', t_shift=t_shift)
    ax.plot(u_c, v_c, marker='o', markerfacecolor='black',
            markeredgecolor='black', ms=MS_OBS, linestyle='None', zorder=10)
    ax.plot(u_d, v_d, marker='o', markerfacecolor='white',
            markeredgecolor='black', markeredgewidth=1.0,
            ms=MS_OBS, linestyle='None', zorder=10)

    x_text = np.pi / 2 + 0.20
    _annotate_observer(ax, (float(u_c), float(v_c)),
                       (x_text, 0.42),
                       rf'$r_0 = {int(r_close)}$', rad=0.35)
    _annotate_observer(ax, (float(u_d), float(v_d)),
                       (x_text, -0.42),
                       rf'$r_0 = {int(r_distant)}$', rad=-0.35)

    ax.set_aspect('equal')
    ax.axis('off')
    x_left = u_left - 0.05
    ax.set_xlim(x_left, np.pi / 2 + x_right_pad)
    return x_left


# =====================================================================
# Main
# =====================================================================

def two_panel_layout(r_star_initial, r_cutoff):
    """Geometry of the eternal + collapse two-panel figure (shared with the
    rescaled geodesics figure, so that both figures have the same proportions)."""
    # Vertical extent: crop to just cover the content (diamond corners + labels)
    y_bottom, y_top = -np.pi / 4 - 0.15, np.pi / 4 + 0.15
    y_range = y_top - y_bottom

    # Right-side padding for observer annotations (same in both panels)
    x_right_pad = 0.50

    # Eternal width (full diamond + annotation space)
    x_left_eternal = -np.pi / 2 - 0.12
    w_eternal = (np.pi / 2 + x_right_pad) - x_left_eternal

    # Collapse width (estimate x_left from star surface, plus annotation space)
    r_star, v_star = _star_surface_cycloid(r_star_initial,
                                           r_cutoff=r_cutoff, v_horizon=0.0)
    u_pre, _ = ef_to_compactified(r_star, v_star, is_v=True,
                                  scale=1.0, t_shift=0.0)
    u_at_sing = u_pre[-1]
    u_sing_pre, _ = _singularity_curve(1.0, u_at_sing)
    full_ul = min(np.min(u_pre), u_sing_pre[0]) - 0.05
    ul = u_at_sing - 0.5 * (u_at_sing - full_ul)
    x_left_col = ul - 0.05
    w_collapse = (np.pi / 2 + x_right_pad) - x_left_col

    fig_h = 6.0
    total_w = fig_h * (w_eternal + w_collapse) / y_range
    return dict(y_bottom=y_bottom, y_top=y_top, x_right_pad=x_right_pad,
                x_left_eternal=x_left_eternal, x_left_col=x_left_col,
                x_left_matter=ul,
                w_eternal=w_eternal, w_collapse=w_collapse,
                fig_h=fig_h, total_w=total_w)


def make_two_panel_figure(layout):
    """Empty two-panel figure with the shared geometry."""
    return plt.subplots(1, 2, figsize=(layout['total_w'], layout['fig_h']),
                        gridspec_kw={'width_ratios': [layout['w_eternal'],
                                                      layout['w_collapse']],
                                     'wspace': 0.02})


def build_figure(config):
    """Draw the standard (S = 1) two-panel figure and return it unsaved."""
    physics = config.get('physics', {})
    pen_cfg = config.get('penrose', {})
    geo_cfg = config.get('geodesic_library', {})

    r_close = 5.0
    r_distant = 12.0
    r_min = float(pen_cfg.get('r_min', physics.get('r_min', 0.5)))
    r_star_initial = float(physics.get('r_star_initial', 20.0))
    r_cutoff = float(geo_cfg.get('r_cutoff', 0.01))

    grid_r_ext = pen_cfg.get('grid_r_exterior')
    grid_r_int = pen_cfg.get('grid_r_interior')
    grid_t = pen_cfg.get('grid_t', [-10, -5, -2, 0, 2, 5, 10])
    grid_t = [float(t) for t in grid_t]

    layout = two_panel_layout(r_star_initial, r_cutoff)
    y_bottom, y_top = layout['y_bottom'], layout['y_top']
    x_right_pad = layout['x_right_pad']
    fig, axes = make_two_panel_figure(layout)

    _draw_eternal_panel(axes[0], scale=1.0,
                        grid_r_exterior=grid_r_ext,
                        grid_r_interior=grid_r_int,
                        grid_t=grid_t,
                        r_close=r_close, r_distant=r_distant,
                        x_right_pad=x_right_pad, r_min=r_min)
    axes[0].set_ylim(y_bottom, y_top)

    _draw_collapse_panel(axes[1], scale=1.0, t_shift=0.0,
                         r_star_initial=r_star_initial, r_cutoff=r_cutoff,
                         grid_r_ext=grid_r_ext, grid_t=grid_t,
                         r_close=r_close, r_distant=r_distant,
                         x_right_pad=x_right_pad, r_min=r_min)
    axes[1].set_ylim(y_bottom, y_top)
    return fig


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    print("\nPenrose standard-coords comparison (S = 1)")
    fig = build_figure(config)

    os.makedirs('figures', exist_ok=True)
    outpath = 'figures/penrose_standard_observers.png'
    fig.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
