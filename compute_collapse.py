"""
Phase 6: Collapse Spacetime Penrose Diagram

Generates two separate figures demonstrating the frozen-star effect:
  (a) Standard coordinate frame — star surface clearly visible
  (b) Observer-centered frame — star surface crushed against past horizon

The collapsing surface uses the cycloid parametrisation for a dust shell
starting from rest at finite r_star_initial.  Regions III/IV are excised
and replaced by the grey-shaded stellar interior.

Usage:
    python compute_collapse.py
"""

import os

import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path

from coordinates import (schwarzschild_to_compactified, ef_to_compactified,
                         schwarzschild_to_ks, ks_to_compactified)
from helpers import apply_global_plot_settings, load_config


# ===================================================================
# Star surface — cycloid solution
# ===================================================================

def _star_surface_cycloid(r_star_initial, r_cutoff=0.01, v_horizon=0.0):
    """Collapsing dust surface via the cycloid parametrisation.

    A dust shell starting from rest at ``r = r_star_initial`` follows

        r(eta) = R/2 (1 + cos eta),   eta in [0, pi]

    The EF ingoing time v(eta) is obtained by integrating
    dv/deta = (dt/deta) + (dr*/deta), which has a *removable* singularity
    at the horizon crossing (L'Hopital gives a finite limit).

    Parameters
    ----------
    r_star_initial : float
        Initial stellar radius (must be > 2).
    r_cutoff : float
        Inner radius cutoff (near the singularity).
    v_horizon : float
        EF ingoing time assigned to the horizon crossing.

    Returns
    -------
    r_arr, v_arr : arrays, sorted from large r to small r.
    """
    R = float(r_star_initial)
    N = 5000
    eta = np.linspace(0, np.pi, N)

    r = R / 2.0 * (1.0 + np.cos(eta))
    E = np.sqrt(1.0 - 2.0 / R)
    sin_eta = np.sin(eta)
    one_plus_cos = 1.0 + np.cos(eta)

    # dv/deta = (numer_dt + numer_dr) / denom
    denom = R * one_plus_cos - 4.0
    numer_dt = E * R**2 * np.sqrt(R / 2.0) / 2.0 * one_plus_cos**2
    numer_dr = -R**2 * sin_eta * one_plus_cos / 2.0

    # Horizon crossing: eta_c where R(1+cos eta_c) = 4, i.e. r = 2
    cos_c = 4.0 / R - 1.0
    sin_c = np.sqrt(max(1.0 - cos_c**2, 0.0))
    eta_c = np.arccos(np.clip(cos_c, -1.0, 1.0))

    # L'Hopital value at eta_c  (numerator and denominator both vanish)
    d_denom = -R * sin_c
    d_numer_dt = -E * R**2 * np.sqrt(R / 2.0) * (4.0 / R) * sin_c
    d_numer_dr = -R**2 / 2.0 * (cos_c + 2.0 * cos_c**2 - 1.0)
    dvdeta_horizon = (d_numer_dt + d_numer_dr) / d_denom

    # Evaluate dv/deta everywhere, using L'Hopital near the horizon
    safe_denom = np.where(np.abs(denom) > 0.01, denom, 1.0)
    dvdeta = np.where(
        np.abs(denom) > 0.01,
        (numer_dt + numer_dr) / safe_denom,
        dvdeta_horizon,
    )

    # Cumulative integration: v(eta) = int_0^eta dv/deta' deta' + C
    v_raw = np.zeros(N)
    v_raw[1:] = cumulative_trapezoid(dvdeta, eta)

    # Shift so that v(eta_c) = v_horizon
    v_at_horizon = np.interp(eta_c, eta, v_raw)
    v = v_raw + (v_horizon - v_at_horizon)

    # Trim to r >= r_cutoff
    mask = r >= r_cutoff
    return r[mask], v[mask]


# ===================================================================
# Drawing helpers
# ===================================================================

def _singularity_curve(scale, u_max):
    """Compute the BH singularity curve in Penrose coords up to u_max.

    Returns (u_s, v_s) sorted by increasing u, trimmed to u <= u_max.
    """
    t_raw = np.linspace(-50, 50, 2000)
    r_sing = np.full_like(t_raw, 1e-4)
    U_s, V_s = schwarzschild_to_ks(t_raw, r_sing, hemisphere='right')
    u_s, v_s = ks_to_compactified(U_s, V_s, scale=scale)
    order = np.argsort(u_s)
    u_s, v_s = u_s[order], v_s[order]
    mask = u_s <= u_max
    return u_s[mask], v_s[mask]


def _matter_polygon(u_pen, v_pen, u_sing, v_sing, width_factor=1.0):
    """Build matter polygon for grey shading (tight left boundary).

    Top boundary follows the singularity curve (not a flat line).
    width_factor < 1 shrinks the horizontal extent of the upper boundary.
    """
    full_u_left = min(np.min(u_pen), u_sing[0]) - 0.05
    u_left = u_pen[-1] - width_factor * (u_pen[-1] - full_u_left)
    # Truncate singularity curve at u_left
    mask = u_sing >= u_left
    u_s, v_s = u_sing[mask], v_sing[mask]
    # star surface → singularity (right-to-left) → vertical left edge → close
    u_poly = np.concatenate([u_pen, u_s[::-1], [u_left, u_left]])
    v_poly = np.concatenate([v_pen, v_s[::-1], [v_s[0], v_pen[0]]])
    return u_poly, v_poly


def _clip_polygon(u_pen, v_pen, u_sing, v_sing):
    """Build wide polygon for grid clipping (extends far left to catch stubs).

    Top boundary follows the singularity curve.
    """
    u_left = min(np.min(u_pen), u_sing[0]) - 1.0
    u_poly = np.concatenate([u_pen, u_sing[::-1], [u_left, u_left]])
    v_poly = np.concatenate([v_pen, v_sing[::-1], [v_sing[0], v_pen[0]]])
    return u_poly, v_poly


def _clip_line(u_g, v_g, poly_path):
    """Replace points inside the matter polygon with NaN."""
    pts = np.column_stack([u_g, v_g])
    inside = poly_path.contains_points(pts)
    return np.where(~inside, u_g, np.nan), np.where(~inside, v_g, np.nan)


def _draw_collapse_background(ax, scale, grid_r_ext, grid_t_values,
                              t_shift=0.0, u_star_at_sing=None,
                              u_left_shading=None,
                              poly_path=None, t_labels=None, label_r=(3.0, 4.0),
                              grid_t_interior=None):
    """Draw right-half Penrose diamond: conformal boundary, horizon, grid.

    Grid lines are clipped at the matter polygon so nothing appears
    inside the stellar interior.
    """

    # Right conformal boundary
    u_bdy = np.linspace(np.pi / 4, np.pi / 2, 100)
    ax.plot(u_bdy, np.pi / 2 - u_bdy, 'k-', lw=1.6)    # I^+
    ax.plot(u_bdy, u_bdy - np.pi / 2, 'k-', lw=1.6)    # I^-

    # Future horizon (V = U → u = v line in Penrose coords)
    # Extend from the left boundary of the shading to i⁺
    if u_left_shading is None:
        u_left_shading = (u_star_at_sing - 0.05) if u_star_at_sing is not None else 0.0
    uh = np.array([u_left_shading, np.pi / 4])
    ax.plot(uh, uh, 'k--', lw=1.6, label=r'Horizon ($r=2M$)')

    # BH singularity (red line) — truncated at star surface
    t_raw = np.linspace(-15, 15, 1000)
    r_sing = np.full_like(t_raw, 1e-4)
    U_s, V_s = schwarzschild_to_ks(t_raw, r_sing, hemisphere='right')
    u_s, v_s = ks_to_compactified(U_s, V_s, scale=scale)
    if u_star_at_sing is not None:
        mask = u_s >= u_star_at_sing
        u_s, v_s = u_s[mask], v_s[mask]
    ax.plot(u_s, v_s, color='#ff3333', lw=1.6)

    # Conformal infinity labels
    ax.text(3 * np.pi / 8 + 0.05, np.pi / 8 + 0.05,
            r'$\mathscr{I}^+$', ha='center', va='center', rotation=-45, fontsize=24)
    ax.text(3 * np.pi / 8 + 0.05, -np.pi / 8 - 0.05,
            r'$\mathscr{I}^-$', ha='center', va='center', rotation=45, fontsize=24)
    ax.text(np.pi / 2 + 0.06, 0, r'$i^0$', ha='left', va='center', fontsize=24)
    ax.text(np.pi / 4 - 0.01, np.pi / 4 + 0.06,
            r'$i^+$', ha='left', va='bottom', fontsize=24)
    ax.text(np.pi / 4 - 0.01, -np.pi / 4 - 0.06,
            r'$i^-$', ha='left', va='top', fontsize=24)

    # --- Coordinate grid (clipped at matter polygon) ---
    t_sweep = np.linspace(-50, 50, 4000)
    gc, ga, gw = 'gray', 0.35, 0.8

    # Constant-r lines (exterior)
    for r_val in (grid_r_ext or [2.5, 3, 4, 6, 10, 20, 50]):
        u_g, v_g = schwarzschild_to_compactified(
            t_sweep, np.full_like(t_sweep, r_val),
            scale=scale, hemisphere='right', t_shift=t_shift)
        if poly_path is not None:
            u_g, v_g = _clip_line(u_g, v_g, poly_path)
        ax.plot(u_g, v_g, color=gc, alpha=ga, lw=gw)

    # Constant-r lines (interior)
    for r_val in [0.5, 1.0, 1.5, 1.9]:
        u_g, v_g = schwarzschild_to_compactified(
            t_sweep, np.full_like(t_sweep, r_val),
            scale=scale, hemisphere='right', t_shift=t_shift)
        if poly_path is not None:
            u_g, v_g = _clip_line(u_g, v_g, poly_path)
        ax.plot(u_g, v_g, color=gc, alpha=ga, lw=gw)

    # Constant-t lines — EXTERIOR (Region I, with labels)
    # Dense sampling near the horizon so lines reach close to the star surface
    r_ext = np.concatenate([
        np.linspace(2.00001, 2.01, 300),
        np.exp(np.linspace(np.log(2.01), np.log(1000), 2000)),
    ])
    for idx, t_val in enumerate(grid_t_values or [-10, -5, -2, 0, 2, 5, 10]):
        u_g, v_g = schwarzschild_to_compactified(
            np.full_like(r_ext, t_val), r_ext,
            scale=scale, hemisphere='right', t_shift=t_shift)
        if poly_path is not None:
            u_g, v_g = _clip_line(u_g, v_g, poly_path)
        ax.plot(u_g, v_g, color=gc, alpha=ga, lw=gw)

        # Annotate t grid line in Region I (midpoint between two r-lines)
        if t_labels is not None and idx < len(t_labels):
            r1, r2 = label_r
            u1, v1 = schwarzschild_to_compactified(
                t_val, r1, scale=scale, hemisphere='right', t_shift=t_shift)
            u2, v2 = schwarzschild_to_compactified(
                t_val, r2, scale=scale, hemisphere='right', t_shift=t_shift)
            u_lab = 0.5 * (float(u1) + float(u2))
            v_lab = 0.5 * (float(v1) + float(v2)) + 0.01
            if poly_path is None or not poly_path.contains_point((u_lab, v_lab)):
                ax.text(u_lab, v_lab, t_labels[idx],
                        fontsize=20, ha='center', va='bottom')

    # Constant-t lines — INTERIOR (Region II)
    # Always use original grid_t values; the boost transforms them naturally.
    r_int = np.linspace(0.001, 1.999, 1000)
    t_int = grid_t_interior if grid_t_interior is not None else grid_t_values
    for t_val in (t_int or [-10, -5, -2, 0, 2, 5, 10]):
        u_g, v_g = schwarzschild_to_compactified(
            np.full_like(r_int, t_val), r_int,
            scale=scale, hemisphere='right', t_shift=t_shift)
        if poly_path is not None:
            u_g, v_g = _clip_line(u_g, v_g, poly_path)
        ax.plot(u_g, v_g, color=gc, alpha=ga, lw=gw)

    ax.set_aspect('equal')
    ax.axis('off')


def _draw_star_surface(ax, u_pen, v_pen, u_poly, v_poly):
    """Draw the collapsing star surface and shade the matter region."""
    ax.plot(u_pen, v_pen, 'k-', lw=2.0, zorder=5)
    ax.fill(u_poly, v_poly, color='gray', alpha=0.3, zorder=1)


def _shade_truncated_disk(ax, r_in, r_out, t_disk, scale, t_shift=0.0):
    """Shade the disk annulus for t >= t_disk.

    The bottom edge explicitly follows the constant-t = t_disk hypersurface.
    """
    t_sweep = np.linspace(t_disk, 50, 4000)
    r_bottom = np.linspace(r_out, r_in, 200)

    # Left / right edges: constant-r curves
    u_in, v_in = schwarzschild_to_compactified(
        t_sweep, np.full_like(t_sweep, r_in),
        scale=scale, hemisphere='right', t_shift=t_shift)
    u_out, v_out = schwarzschild_to_compactified(
        t_sweep, np.full_like(t_sweep, r_out),
        scale=scale, hemisphere='right', t_shift=t_shift)

    # Bottom edge: constant-t = t_disk hypersurface
    u_bot, v_bot = schwarzschild_to_compactified(
        np.full_like(r_bottom, t_disk), r_bottom,
        scale=scale, hemisphere='right', t_shift=t_shift)

    u_poly = np.concatenate([u_in, u_out[::-1], u_bot])
    v_poly = np.concatenate([v_in, v_out[::-1], v_bot])
    ax.fill(u_poly, v_poly, color='seagreen', alpha=0.15, zorder=0)


# ===================================================================
# Main
# ===================================================================

def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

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

    grid_r_ext = pen_cfg.get('grid_r_exterior')
    grid_t = pen_cfg.get('grid_t', [-10, -5, -2, 0, 2, 5, 10])
    grid_t = [float(t) for t in grid_t]
    scale_zoomed = float(img_cfg.get('scale', 10.0))

    # --- Compute star surface (cycloid) ---
    print("\nPhase 6: Collapse Penrose diagram (cycloid)")
    print(f"  r_star_initial={r_star_initial}, t_obs={t_obs}")
    r_star, v_star = _star_surface_cycloid(
        r_star_initial, r_cutoff=r_cutoff, v_horizon=0.0)
    print(f"  Star surface: r=[{r_star[-1]:.3f}, {r_star[0]:.1f}], "
          f"v=[{v_star[0]:.2f}, {v_star[-1]:.2f}]")

    # --- t grid line labels (actual values, in units of M) ---
    grid_t_b = [t + t_obs for t in grid_t]
    def _fmt(t):
        return rf'${int(t)}$' if t == int(t) else rf'${t}$'
    labels_a = [_fmt(t) for t in grid_t]
    labels_b = [_fmt(t) for t in grid_t_b]

    # --- Panel specs ---
    # (t_shift, scale, grid_t_values, t_labels)
    matter_width_factor = 0.5
    y_bottom, y_top = -np.pi / 4 - 0.15, np.pi / 4 + 0.25
    x_right = np.pi / 2 + 0.15

    panel_specs = [
        (0.0,   1.0,          grid_t,   labels_a),   # (a)
        (t_obs, 1.0,          grid_t_b, labels_b),   # (b)
    ]

    def _draw_panel(ax, t_shift, scale, t_grid_values, t_lab, show_legend=False):
        """Draw a single collapse panel on the given axes."""
        u_star_pen, v_star_pen = ef_to_compactified(
            r_star, v_star, is_v=True, scale=scale, t_shift=t_shift)
        u_star_at_sing = u_star_pen[-1]

        u_sing, v_sing = _singularity_curve(scale, u_star_at_sing)
        u_poly, v_poly = _matter_polygon(u_star_pen, v_star_pen, u_sing, v_sing,
                                         width_factor=matter_width_factor)
        u_clip, v_clip = _clip_polygon(u_star_pen, v_star_pen, u_sing, v_sing)
        clip_path = Path(np.column_stack([u_clip, v_clip]))
        full_u_left = min(np.min(u_star_pen), u_sing[0]) - 0.05
        u_left = u_star_at_sing - matter_width_factor * (u_star_at_sing - full_u_left)

        _draw_collapse_background(ax, scale, grid_r_ext, t_grid_values,
                                  t_shift=t_shift,
                                  u_star_at_sing=u_star_at_sing,
                                  u_left_shading=u_left,
                                  poly_path=clip_path,
                                  t_labels=t_lab,
                                  grid_t_interior=grid_t)
        _draw_star_surface(ax, u_star_pen, v_star_pen, u_poly, v_poly)
        _shade_truncated_disk(ax, r_in, r_out, t_disk, scale, t_shift=t_shift)

        u_obs, v_obs = schwarzschild_to_compactified(
            t_obs, r_obs, scale=scale, hemisphere='right', t_shift=t_shift)
        ax.plot(u_obs, v_obs, 'ko', ms=5, zorder=10)
        ax.annotate('Observer', (float(u_obs), float(v_obs)),
                    xytext=(np.pi / 2, 0.25),
                    ha='center', fontsize=26, zorder=10,
                    arrowprops=dict(arrowstyle='simple,head_length=5,head_width=3,tail_width=0.3',
                                    connectionstyle='arc3,rad=-0.3',
                                    facecolor='black', edgecolor='black',
                                    mutation_scale=2, shrinkB=8))

        if scale == 1.0:
            ax.text(0.85, 0.1, r'$\mathrm{I}$',
                    ha='center', va='center', fontsize=26)
            ax.text(0.35, 0.55, r'$\mathrm{II}$',
                    ha='center', va='center', fontsize=26)

        x_left = min(-0.3, u_left - 0.10)
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(y_bottom, y_top)

        if show_legend:
            legend_handles = [
                Patch(facecolor='gray', alpha=0.3, label='Stellar interior'),
                Patch(facecolor='seagreen', alpha=0.2, label='Disk'),
                Line2D([0], [0], color='black', ls='--', lw=2, label='Horizon'),
            ]
            ax.legend(handles=legend_handles, loc='upper right',
                      bbox_to_anchor=(1.08, 1.0),
                      frameon=False, fontsize=24,
                      handlelength=2.0, handletextpad=0.8)

        return x_left

    # --- Combined figure for panels (a) + (b) ---
    # Pre-compute x_left per panel to set width ratios
    x_lefts = []
    for t_shift, scale, _, _ in panel_specs:
        u_pre, _ = ef_to_compactified(
            r_star, v_star, is_v=True, scale=scale, t_shift=t_shift)
        u_at_sing = u_pre[-1]
        u_sing_pre, _ = _singularity_curve(scale, u_at_sing)
        full_ul = min(np.min(u_pre), u_sing_pre[0]) - 0.05
        ul = u_at_sing - matter_width_factor * (u_at_sing - full_ul)
        x_lefts.append(min(-0.3, ul - 0.10))

    widths = [x_right - xl for xl in x_lefts]
    y_range = y_top - y_bottom
    fig_h = 10.0
    total_w = fig_h * sum(widths) / y_range
    fig, axes = plt.subplots(1, 2, figsize=(total_w, fig_h),
                             gridspec_kw={'width_ratios': widths, 'wspace': 0.01})

    for idx, (t_shift, scale, t_grid_values, t_lab) in enumerate(panel_specs):
        _draw_panel(axes[idx], t_shift, scale, t_grid_values, t_lab,
                    show_legend=(idx == 1))

    os.makedirs('figures', exist_ok=True)
    outpath_ab = 'figures/penrose_collapse_ab.png'
    fig.savefig(outpath_ab, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {outpath_ab}")

    # --- Standalone panel (c) ---
    t_shift_c, scale_c = t_obs, scale_zoomed
    u_pre_c, _ = ef_to_compactified(
        r_star, v_star, is_v=True, scale=scale_c, t_shift=t_shift_c)
    u_at_sing_c = u_pre_c[-1]
    u_sing_c, _ = _singularity_curve(scale_c, u_at_sing_c)
    full_ul_c = min(np.min(u_pre_c), u_sing_c[0]) - 0.05
    ul_c = u_at_sing_c - matter_width_factor * (u_at_sing_c - full_ul_c)
    x_left_c = min(-0.3, ul_c - 0.10)
    fig_w_c = fig_h * (x_right - x_left_c) / y_range
    fig_c, ax_c = plt.subplots(figsize=(fig_w_c, fig_h))
    _draw_panel(ax_c, t_shift_c, scale_c, grid_t_b, None)
    outpath_c = 'figures/penrose_collapse_c.png'
    fig_c.savefig(outpath_c, dpi=150, bbox_inches='tight')
    plt.close(fig_c)
    print(f"  Saved -> {outpath_c}")


if __name__ == '__main__':
    main()
