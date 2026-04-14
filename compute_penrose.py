"""
Phase 4: Penrose Diagram with geodesic classification (Figure 2)

Integrates null geodesics in EF coordinates along the vertical cross
section (alpha=0) of the observer's sky.  Classifies them using a
3-colour scheme (captured/disk-crossing, scattered/disk-crossing,
scattered/no-disk) and renders the Penrose diagram with accretion-disk
annulus shading and singularity-adjacent region shading.

Usage:
    python compute_penrose.py
"""

import os

import numpy as np
from scipy.integrate import solve_ivp

from coordinates import schwarzschild_to_compactified, schwarzschild_to_ks, ks_to_compactified
from diagram import PenroseDiagram
from helpers import apply_global_plot_settings, load_config

BCRIT = 3.0 * np.sqrt(3.0)


# ===================================================================
# EF geodesic integration
# ===================================================================

def _r_star(r):
    """Tortoise coordinate r* = r + 2 ln|r/2 - 1|."""
    return r + 2.0 * np.log(np.abs(r / 2.0 - 1.0))


def _integrate_ef_geodesic(b, r0, lambda_max=5000.0, r_cutoff=0.01):
    """Integrate a null geodesic in EF coordinates.

    Returns a list of (r_arr, coord_arr, is_v) trajectory segments
    covering both the future and past halves of the geodesic.
    """
    r_escape = max(r0 * 1.1, 500.0)

    v0 = _r_star(r0)       # t=0: v = t + r*
    u0 = -_r_star(r0)      # t=0: u = t - r*

    def event_turning(lam, state, direction, b_):
        r = state[0]
        return 1.0 - (b_**2 / r**2) * (1.0 - 2.0 / r)
    event_turning.terminal = True
    event_turning.direction = -1  # only fire when R decreases through 0

    def event_singularity(lam, state, direction, b_):
        return state[0] - r_cutoff
    event_singularity.terminal = True

    def event_escape(lam, state, direction, b_):
        return state[0] - r_escape
    event_escape.terminal = True
    event_escape.direction = 1   # only fire when r *increases* through r_escape

    events = [event_turning, event_singularity, event_escape]

    def deriv(lam, state, direction, b_):
        r, coord, phi = state
        if r < r_cutoff:
            return [0.0, 0.0, 0.0]
        R = max(1.0 - (b_**2 / r**2) * (1.0 - 2.0 / r), 0.0)
        dr = -np.sqrt(R) if direction == 'in' else np.sqrt(R)
        denom = 1.0 + np.sqrt(R)
        dcoord = (b_**2 / r**2) / denom
        dphi = (b_ / r**2) / denom
        return [dr, dcoord, dphi]

    segments = []

    # --- Future half: observer → BH singularity or future null infinity ---
    res_in = solve_ivp(deriv, [0, lambda_max], [r0, v0, 0.0],
                       args=('in', b), events=events, max_step=0.5,
                       rtol=1e-10, atol=1e-12)
    segments.append((res_in.y[0], res_in.y[1], True))

    if res_in.status == 1 and res_in.t_events[0].size > 0:
        rt, vt, phit = res_in.y[0][-1], res_in.y[1][-1], res_in.y[2][-1]
        rt += 1e-6  # nudge past turning point to escape sqrt singularity
        ut = vt - 2 * _r_star(rt)
        res_out = solve_ivp(deriv, [0, lambda_max], [rt, ut, phit],
                            args=('out', b), events=events, max_step=0.5,
                            rtol=1e-10, atol=1e-12)
        segments.append((res_out.y[0], res_out.y[1], False))

    # --- Past half: observer ← WH singularity or past null infinity ---
    res_back = solve_ivp(deriv, [0, -lambda_max], [r0, u0, 0.0],
                         args=('out', b), events=events, max_step=0.5,
                         rtol=1e-10, atol=1e-12)
    segments.append((res_back.y[0], res_back.y[1], False))

    if res_back.status == 1 and res_back.t_events[0].size > 0:
        rt, ut, phit = res_back.y[0][-1], res_back.y[1][-1], res_back.y[2][-1]
        rt += 1e-6  # nudge past turning point to escape sqrt singularity
        vt = ut + 2 * _r_star(rt)
        res_back_in = solve_ivp(deriv, [0, -lambda_max], [rt, vt, phit],
                                args=('in', b), events=events, max_step=0.5,
                                rtol=1e-10, atol=1e-12)
        segments.append((res_back_in.y[0], res_back_in.y[1], True))

    return segments


def _crosses_disk(segments, r_in, r_out):
    """Check if any trajectory segment passes through [r_in, r_out]."""
    for r_arr, _, _ in segments:
        if np.any((r_arr >= r_in) & (r_arr <= r_out)):
            return True
    return False


# ===================================================================
# Region shading
# ===================================================================

def _shade_singularity(ax, r_min, scale):
    """Shade the r < r_min region adjacent to both singularities."""
    t_sweep = np.linspace(-50, 50, 4000)
    r_sing = 1e-4  # proxy for r=0

    for hemisphere, label in [('right', 'BH'), ('left', 'WH')]:
        # r = r_min curve
        u_rm, v_rm = schwarzschild_to_compactified(
            t_sweep, np.full_like(t_sweep, r_min),
            scale=scale, hemisphere=hemisphere)

        # r ≈ 0 curve (singularity boundary)
        U_s, V_s = schwarzschild_to_ks(
            t_sweep, np.full_like(t_sweep, r_sing), hemisphere=hemisphere)
        u_s, v_s = ks_to_compactified(U_s, V_s, scale=scale)

        # Polygon: r_min curve forward, singularity curve backward
        u_poly = np.concatenate([u_rm, u_s[::-1]])
        v_poly = np.concatenate([v_rm, v_s[::-1]])
        ax.fill(u_poly, v_poly, color='gray', alpha=0.25, zorder=0)


def _shade_disk_annulus(ax, r_in, r_out, scale):
    """Shade the disk annulus (r_in ≤ r ≤ r_out) in Region I only."""
    t_sweep = np.linspace(-50, 50, 4000)

    u_in, v_in = schwarzschild_to_compactified(
        t_sweep, np.full_like(t_sweep, r_in),
        scale=scale, hemisphere='right')
    u_out, v_out = schwarzschild_to_compactified(
        t_sweep, np.full_like(t_sweep, r_out),
        scale=scale, hemisphere='right')

    u_poly = np.concatenate([u_in, u_out[::-1]])
    v_poly = np.concatenate([v_in, v_out[::-1]])
    ax.fill(u_poly, v_poly, color='seagreen', alpha=0.15, zorder=0)


# ===================================================================
# Main
# ===================================================================

def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    physics = config.get('physics', {})
    img_cfg = config.get('image', {})
    geo_cfg = config.get('geodesic_library', {})

    r_obs = float(physics.get('r_observer', 500.0))
    r_in = float(physics.get('r_in', 6.0))
    r_out = float(physics.get('r_out', 30.0))
    r_min = float(physics.get('r_min', 1.0))
    r_cutoff = float(geo_cfg.get('r_cutoff', 0.01))
    scale = float(img_cfg.get('scale', 2.0))
    fov_bcrit = float(img_cfg.get('fov_bcrit', 4.0))
    alpha_max = fov_bcrit * BCRIT

    # --- Set up diagram ---
    pen_cfg = config.get('penrose', {})
    diagram = PenroseDiagram(
        scale=scale,
        grid_r_exterior=pen_cfg.get('grid_r_exterior'),
        grid_r_interior=pen_cfg.get('grid_r_interior'),
        grid_t=pen_cfg.get('grid_t'),
    )

    # --- Shading ---
    _shade_singularity(diagram.ax, r_min, scale)
    _shade_disk_annulus(diagram.ax, r_in, r_out, scale)

    # --- Geodesic colours (contrasting) ---
    COL_CAP = '#e74c3c'         # red — captured (all cross disk)
    COL_SCAT_DISK = '#1a9850'   # green — scattered, disk-crossing
    COL_SCAT_FREE = '#8e44ad'   # purple — scattered, no disk

    # --- Select b values along vertical cross section (alpha=0) ---
    # Captured rays
    b_cap = np.array([1.0, 2.5, 4.0, BCRIT * 0.9, BCRIT * 0.99])

    # Scattered rays near b_c (disk-crossing)
    b_scat_near = BCRIT * np.array([1.01, 1.03, 1.05, 1.08, 1.1,
                                    1.15, 1.2, 1.3, 1.5, 1.8])

    # Scattered rays far from b_c — need b_nodisk threshold
    # r_tp = r_out when b² = r_out³ / (r_out - 2)
    b_nodisk = np.sqrt(r_out**3 / (r_out - 2.0))
    b_scat_far_disk = np.array([b for b in [BCRIT * 2.0, BCRIT * 2.5,
                                            BCRIT * 3.0, BCRIT * 3.5]
                                if b < b_nodisk])
    b_scat_far_free = np.linspace(b_nodisk * 1.1,
                                  min(alpha_max, r_obs * 0.9), 3)

    b_all = np.concatenate([b_cap,
                            b_scat_near,
                            b_scat_far_disk,
                            b_scat_far_free])
    b_all = b_all[b_all > 0]
    b_all = np.sort(np.unique(b_all))

    print(f"\nPhase 4: Penrose diagram")
    print(f"  {len(b_all)} geodesics, r_obs={r_obs}, "
          f"disk=[{r_in}, {r_out}], b_nodisk={b_nodisk:.1f}")

    for b_val in b_all:
        is_captured = b_val < BCRIT
        segments = _integrate_ef_geodesic(b_val, r_obs, r_cutoff=r_cutoff)
        disk = _crosses_disk(segments, r_in, r_out)

        if is_captured:
            color = COL_CAP
        elif disk:
            color = COL_SCAT_DISK
        else:
            color = COL_SCAT_FREE

        for r_arr, coord_arr, is_v in segments:
            diagram.add_ef_trajectory(r_arr, coord_arr, is_v=is_v,
                                      color=color, lw=1.5, alpha=0.8)

        tag = 'cap' if is_captured else ('scat+disk' if disk else 'scat')
        print(f"    b={b_val:8.3f}  {tag}")

    # --- Region labels ---
    ax = diagram.ax
    ax.text(0.25, 0, r'$\mathrm{I}$',
            ha='center', va='center', fontsize=20)
    ax.text(-0.25, 0, r'$\mathrm{III}$',
            ha='center', va='center', fontsize=20)
    ax.text(0, 0.35, r'$\mathrm{II}$',
            ha='center', va='center', fontsize=20)
    ax.text(0, -0.35, r'$\mathrm{IV}$',
            ha='center', va='center', fontsize=20)

    # --- Observer marker (t=0 for eternal diagram) ---
    u_obs, v_obs = schwarzschild_to_compactified(
        0.0, r_obs, scale=scale, hemisphere='right')
    ax.plot(u_obs, v_obs, 'ko', ms=5, zorder=10)
    ax.annotate('Observer', (float(u_obs), float(v_obs)),
                xytext=(np.pi / 2, 0.25),
                ha='center', fontsize=16, zorder=10,
                arrowprops=dict(arrowstyle='simple,head_length=5,head_width=3,tail_width=0.3',
                                connectionstyle='arc3,rad=-0.3',
                                facecolor='black', edgecolor='black',
                                mutation_scale=2, shrinkB=8))

    # --- Legend ---
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    old_legend = ax.get_legend()
    if old_legend is not None:
        old_legend.remove()

    legend_handles = [
        Patch(facecolor='gray', alpha=0.3,
              label=r'$r < r_{\rm min}$'),
        Patch(facecolor='seagreen', alpha=0.2,
              label='Disk'),
        Line2D([0], [0], color='black', ls='--', lw=1.6,
               label='Horizons'),
    ]
    ax.legend(handles=legend_handles,
              loc='upper right', bbox_to_anchor=(1.08, 1.0),
              frameon=False, fontsize=16,
              handlelength=2.0, handletextpad=0.8)

    # --- Save ---
    os.makedirs('figures', exist_ok=True)
    diagram.save('figures/penrose_eternal_geodesics.png')
    print("  Saved Figure 2 -> figures/penrose_eternal_geodesics.png")


if __name__ == '__main__':
    main()
