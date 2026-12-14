"""
Collapse-spacetime Penrose diagrams

Generates the collapse-spacetime figures: the time-translation pair
(penrose_collapse.png: standard frame beside the observer-centered frame,
where the star surface hugs the past horizon) and the past-directed
geodesic classification panel (penrose_collapse_geodesics.png).  An
optional shadow image is gated by the collapse.compute_shadow flag.

The collapsing surface uses the cycloid parametrisation for a dust shell
starting from rest at finite r_star_initial.  Regions III/IV are excised
and replaced by the grey-shaded stellar interior.

Usage:
    python compute_collapse.py
"""

import os

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path

from coordinates import (schwarzschild_to_compactified, ef_to_compactified,
                         schwarzschild_to_ks, ks_to_compactified)
from helpers import apply_global_plot_settings, load_config

BCRIT = 3.0 * np.sqrt(3.0)   # critical impact parameter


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
# Past-directed geodesics for the collapse spacetime
# ===================================================================

def _r_star(r):
    """Tortoise coordinate r* = r + 2 ln|r/2 - 1|."""
    return r + 2.0 * np.log(np.abs(r / 2.0 - 1.0))


def _integrate_past_geodesic(b, r0, t_obs=0.0, lambda_max=5000.0,
                             r_cutoff=0.01, rtol=1e-10, atol=1e-12,
                             max_step=0.5):
    """Integrate a null geodesic backward from the observer at t = t_obs.

    Returns a list of (r_arr, coord_arr, is_v) segments covering the
    past half only (tracing the photon's history).
    """
    r_escape = max(r0 * 1.1, 500.0)
    u0 = t_obs - _r_star(r0)   # u = t - r*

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
    event_escape.direction = 1

    events = [event_turning, event_singularity, event_escape]

    def deriv(lam, state, direction, b_):
        r, coord, phi = state
        if r < r_cutoff:
            return [0.0, 0.0, 0.0]
        R = max(1.0 - (b_**2 / r**2) * (1.0 - 2.0 / r), 0.0)
        dr = -np.sqrt(R) if direction == 'in' else np.sqrt(R)
        denom = 1.0 + np.sqrt(R)
        dcoord = (b_**2 / r**2) / denom
        dphi = b_ / r**2
        return [dr, dcoord, dphi]

    segments = []

    # Past half outward: observer → past
    res_back = solve_ivp(deriv, [0, -lambda_max], [r0, u0, 0.0],
                         args=('out', b), events=events, max_step=max_step,
                         rtol=rtol, atol=atol)
    segments.append((res_back.y[0], res_back.y[1], False))

    # If turning point reached, continue inward (toward past null infinity).
    # Nudge r slightly past the turning point so the integrator escapes the
    # sqrt singularity in dr/dlambda ~ sqrt(R).
    if res_back.status == 1 and res_back.t_events[0].size > 0:
        rt = res_back.y[0][-1] + 1e-6
        ut = res_back.y[1][-1]
        phit = res_back.y[2][-1]
        vt = ut + 2 * _r_star(rt)
        res_back_in = solve_ivp(deriv, [0, -lambda_max], [rt, vt, phit],
                                args=('in', b), events=events,
                                max_step=max_step, rtol=rtol, atol=atol)
        segments.append((res_back_in.y[0], res_back_in.y[1], True))

    return segments


def _disk_crossing_times(segments, r_in, r_out):
    """Find Schwarzschild time at each disk crossing along a geodesic.

    Returns a list of t values, one per crossing (ordered from the
    observer backward in time).  A "crossing" is a contiguous stretch
    where r is in [r_in, r_out]; the time recorded is the midpoint.
    """
    t_crossings = []
    for r_arr, coord_arr, is_v in segments:
        if is_v:
            t_arr = coord_arr - _r_star(r_arr)
        else:
            t_arr = coord_arr + _r_star(r_arr)
        in_disk = (r_arr >= r_in) & (r_arr <= r_out)
        if not np.any(in_disk):
            continue
        # Find contiguous groups
        diff = np.diff(in_disk.astype(int))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1
        if in_disk[0]:
            starts = np.concatenate([[0], starts])
        if in_disk[-1]:
            ends = np.concatenate([ends, [len(in_disk)]])
        for s, e in zip(starts, ends):
            t_crossings.append(np.mean(t_arr[s:e]))
    return t_crossings


def _truncate_at_star(segments, r_surface_of_v):
    """Truncate geodesic segments at the collapsing star surface.

    Parameters
    ----------
    segments : list of (r_arr, coord_arr, is_v)
    r_surface_of_v : callable
        Interpolator giving r_surface(v_EF) for the star surface.

    Returns
    -------
    truncated : list of (r_arr, coord_arr, is_v)
    hit_star : bool
        True if the geodesic was truncated by the star surface.
    """
    truncated = []
    hit_star = False

    for r_arr, coord_arr, is_v in segments:
        if hit_star:
            break
        if is_v:
            # coord is v (EF ingoing time); star surface r_s(v) is defined
            v_arr = coord_arr
            try:
                r_surf = r_surface_of_v(v_arr)
            except ValueError:
                # v outside interpolation range — keep segment as is
                truncated.append((r_arr, coord_arr, is_v))
                continue
            # Geodesic hits star when r_geodesic < r_surface(v)
            inside = r_arr < r_surf
            if np.any(inside):
                idx = np.argmax(inside)
                if idx > 0:
                    truncated.append((r_arr[:idx+1], coord_arr[:idx+1], is_v))
                hit_star = True
            else:
                truncated.append((r_arr, coord_arr, is_v))
        else:
            # coord is u (EF outgoing); convert to v = u + 2r*
            u_arr = coord_arr
            v_arr = u_arr + 2.0 * _r_star(r_arr)
            try:
                r_surf = r_surface_of_v(v_arr)
            except ValueError:
                truncated.append((r_arr, coord_arr, is_v))
                continue
            inside = r_arr < r_surf
            if np.any(inside):
                idx = np.argmax(inside)
                if idx > 0:
                    truncated.append((r_arr[:idx+1], coord_arr[:idx+1], is_v))
                hit_star = True
            else:
                truncated.append((r_arr, coord_arr, is_v))

    return truncated, hit_star


def _compute_star_gfactor(r_hit, r_star_initial, r_obs):
    """Gravitational redshift for a photon emitted at the star surface.

    For an Oppenheimer-Snyder dust shell starting from rest at R,
    the surface 4-velocity has specific energy E = sqrt(1 - 2/R) and
    radial velocity dr/dtau = -sqrt(2/r - 2/R).

    The g-factor is g = (k_mu u^mu)_obs / (k_mu u^mu)_emit.
    For a static observer at r_obs, g_obs = sqrt(1 - 2/r_obs).
    For the emitter on the freely falling surface at r_hit, the
    contraction k_mu u^mu depends on both the shell velocity and
    the photon direction.  For a radial outgoing photon in
    Schwarzschild coordinates:

        k_mu u^mu|_emit = E / (1-2/r) - v_r / (1-2/r)

    where v_r = dr/dtau < 0 for infall.
    """
    R = r_star_initial
    E = np.sqrt(1.0 - 2.0 / R)
    v_r = -np.sqrt(np.clip(2.0 / r_hit - 2.0 / R, 0.0, None))
    f_metric = 1.0 - 2.0 / r_hit
    # g = (observer normalization) / (emitter k·u)
    g_obs = np.sqrt(1.0 - 2.0 / r_obs)
    g = g_obs * f_metric / (E - v_r)
    return g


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
                              grid_t_interior=None, draw_infty_labels=True):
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
    ax.plot(u_s, v_s, color='#0066ff', lw=2.0)

    # Conformal infinity labels
    if draw_infty_labels:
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


def _draw_panel(ax, t_shift, scale, t_grid_values, t_lab, *, r_star, v_star,
                grid_r_ext, grid_t, r_in, r_out, t_disk, t_obs, r_obs,
                r_min_disp, matter_width_factor, x_right, y_bottom, y_top,
                show_legend=False, draw_infty_labels=True, fs_observer=26,
                x_observer_text=np.pi / 2):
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
                              grid_t_interior=grid_t,
                              draw_infty_labels=draw_infty_labels)
    _draw_star_surface(ax, u_star_pen, v_star_pen, u_poly, v_poly)
    _shade_truncated_disk(ax, r_in, r_out, t_disk, scale, t_shift=t_shift)

    # Surface r = r_min (blue, surviving BH segment only)
    t_sw = np.linspace(-50, 50, 4000)
    u_rm, v_rm = schwarzschild_to_compactified(
        t_sw, np.full_like(t_sw, r_min_disp),
        scale=scale, hemisphere='right', t_shift=t_shift)
    m = u_rm >= u_star_at_sing
    ax.plot(u_rm[m], v_rm[m], color='#0066ff', lw=2.0, zorder=3)

    u_obs, v_obs = schwarzschild_to_compactified(
        t_obs, r_obs, scale=scale, hemisphere='right', t_shift=t_shift)
    ax.plot(u_obs, v_obs, 'ko', ms=5, zorder=10)
    ax.annotate('Observer', (float(u_obs), float(v_obs)),
                xytext=(x_observer_text, float(v_obs) + 0.25),
                ha='center', fontsize=fs_observer, zorder=10,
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


def _draw_past_geodesics(ax, scale, t_shift, *, r_star, v_star, r_star_initial,
                         r_obs, r_in, r_out, t_disk, t_obs, r_cutoff):
    """Integrate and draw the past-directed geodesics of the collapse panel."""
    # --- Past-directed geodesics ---
    # Build star surface interpolator: r_surface(v_EF)
    # r_star is sorted large→small, v_star is sorted small→large
    r_surface_of_v = interp1d(v_star, r_star, kind='cubic',
                              bounds_error=False, fill_value='extrapolate')

    # Select impact parameters: disk-crossing, escaping, star-hitting
    b_nodisk = np.sqrt(r_out**3 / (r_out - 2.0))
    b_disk = np.concatenate([
        BCRIT * np.array([1.01, 1.05, 1.1, 1.2]),       # near b_c (may hit star)
        np.linspace(BCRIT * 1.3, b_nodisk * 0.99, 10),   # dense in actual disk range
    ])
    b_escape = np.linspace(b_nodisk * 1.01, b_nodisk * 1.15, 10)
    b_captured = np.concatenate([
        np.linspace(0.5, BCRIT * 0.8, 6),                   # uniform spread
        BCRIT * np.array([0.9, 0.95, 0.99]),                 # dense near b_c
    ])

    b_all_c = np.sort(np.unique(np.concatenate([b_captured, b_disk, b_escape])))

    COL_DISK = '#1a9850'     # green — disk-crossing
    COL_ESCAPE = '#8e44ad'   # purple — escapes to I⁻
    COL_STAR = '#e74c3c'     # red — hits star surface

    print("\n  Past-directed geodesics:")
    for b_val in b_all_c:
        segments = _integrate_past_geodesic(b_val, r_obs, t_obs=t_obs,
                                              r_cutoff=r_cutoff)
        segs_trunc, hit_star = _truncate_at_star(segments, r_surface_of_v)

        # Classification (disk crossing only counts if t >= t_disk)
        t_crossings = _disk_crossing_times(segs_trunc, r_in, r_out)
        crosses_disk = any(t >= t_disk for t in t_crossings)

        is_captured = b_val < BCRIT

        if is_captured:
            # Captured geodesics always shown as star-hitting (red)
            color = COL_STAR
            tag = 'star'
            if hit_star:
                r_hit = segs_trunc[-1][0][-1]
                g = _compute_star_gfactor(r_hit, r_star_initial, r_obs)
                tag += f'  g={float(g):.2e}'
        elif crosses_disk:
            color = COL_DISK
            tag = 'disk'
        elif hit_star and b_val <= b_nodisk:
            color = COL_STAR
            tag = 'star'
            last_r, last_coord, last_is_v = segs_trunc[-1]
            r_hit = last_r[-1]
            g = _compute_star_gfactor(r_hit, r_star_initial, r_obs)
            tag += f'  g={float(g):.2e}'
        elif hit_star:
            # Pre-collapse star aureole — skip
            continue
        else:
            color = COL_ESCAPE
            tag = 'escape'

        # Plot
        for r_arr, coord_arr, is_v in segs_trunc:
            u_pen, v_pen = ef_to_compactified(
                r_arr, coord_arr, is_v=is_v,
                scale=scale, t_shift=t_shift)
            ax.plot(u_pen, v_pen, color=color, lw=1.5, alpha=0.8, zorder=3)

        print(f"    b={b_val:8.3f}  {tag}")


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
    r_min_disp = float(pen_cfg.get('r_min', physics.get('r_min', 0.5)))

    # --- Compute star surface (cycloid) ---
    print("\nCollapse Penrose diagram (cycloid)")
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
        (0.0,   1.0,          grid_t,   labels_a),   # standard frame
        (t_obs, 1.0,          grid_t_b, labels_b),   # observer-centered frame
    ]

    panel_kw = dict(r_star=r_star, v_star=v_star, grid_r_ext=grid_r_ext,
                    grid_t=grid_t, r_in=r_in, r_out=r_out, t_disk=t_disk,
                    t_obs=t_obs, r_obs=r_obs, r_min_disp=r_min_disp,
                    matter_width_factor=matter_width_factor,
                    x_right=x_right, y_bottom=y_bottom, y_top=y_top)

    # --- Two-panel figure (standard and observer-centered frames) ---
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
                    show_legend=(idx == 1), **panel_kw)

    os.makedirs('figures', exist_ok=True)
    outpath_ab = 'figures/penrose_collapse.png'
    fig.savefig(outpath_ab, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {outpath_ab}")

    # --- Standalone panel with past-directed geodesics ---
    # Unshifted frame (t_shift = 0): the geodesic classes fan out legibly and
    # the stellar surface stays manifestly timelike; the observer-adapted
    # (shifted) frame is illustrated at S = 1 by the two-panel figure instead.
    t_shift_c, scale_c = 0.0, scale_zoomed
    u_pre_c, _ = ef_to_compactified(
        r_star, v_star, is_v=True, scale=scale_c, t_shift=t_shift_c)
    u_at_sing_c = u_pre_c[-1]
    u_sing_c, _ = _singularity_curve(scale_c, u_at_sing_c)
    full_ul_c = min(np.min(u_pre_c), u_sing_c[0]) - 0.05
    ul_c = u_at_sing_c - matter_width_factor * (u_at_sing_c - full_ul_c)
    x_left_c = min(-0.3, ul_c - 0.10)
    fig_w_c = fig_h * (x_right - x_left_c) / y_range
    fig_c, ax_c = plt.subplots(figsize=(fig_w_c, fig_h))
    _draw_panel(ax_c, t_shift_c, scale_c, grid_t_b, None, **panel_kw)

    _draw_past_geodesics(ax_c, scale_c, t_shift_c, r_star=r_star, v_star=v_star,
                         r_star_initial=r_star_initial, r_obs=r_obs,
                         r_in=r_in, r_out=r_out, t_disk=t_disk, t_obs=t_obs,
                         r_cutoff=r_cutoff)

    outpath_c = 'figures/penrose_collapse_geodesics.png'
    fig_c.savefig(outpath_c, dpi=200, bbox_inches='tight')
    plt.close(fig_c)
    print(f"  Saved -> {outpath_c}")

    # --- Collapse shadow image (optional) ---
    outpath_img = 'figures/observer_collapse_inferno.png'
    compute_shadow = config.get('collapse', {}).get('compute_shadow', False)
    if not compute_shadow:
        if os.path.exists(outpath_img):
            os.remove(outpath_img)
            print(f"\n  Removed stale {outpath_img} (compute_shadow=false)")
        else:
            print("\n  Skipping collapse shadow image (compute_shadow=false)")
        return

    print("\n  Computing star surface g(b) for collapse shadow image...")
    N_b_star = 100
    b_star_grid = np.linspace(0.01, BCRIT * 0.999, N_b_star)
    g_star_arr = np.full(N_b_star, np.nan)

    for i, b_val in enumerate(b_star_grid):
        segs = _integrate_past_geodesic(b_val, r_obs, t_obs=t_obs,
                                        r_cutoff=r_cutoff)
        segs_t, hit = _truncate_at_star(segs, r_surface_of_v)
        if hit and len(segs_t) > 0:
            last_r = segs_t[-1][0]
            r_hit = last_r[-1]
            g_star_arr[i] = _compute_star_gfactor(r_hit, r_star_initial, r_obs)

    valid = np.isfinite(g_star_arr)
    if np.any(valid):
        g_star_interp = interp1d(b_star_grid[valid], g_star_arr[valid],
                                 kind='cubic', bounds_error=False,
                                 fill_value=0.0)
        print(f"    g_star range: [{g_star_arr[valid].min():.4f}, "
              f"{g_star_arr[valid].max():.4f}]")
        print(f"    g^4 range: [{g_star_arr[valid].min()**4:.2e}, "
              f"{g_star_arr[valid].max()**4:.2e}]")
    else:
        print("    WARNING: no geodesics hit the star surface")
        g_star_interp = None

    # Build image using existing library + camera model
    from compute_image import compute_observer_image, load_library
    import matplotlib.colors as mcolors

    library = load_library('data/geodesic_library.npz')
    Alpha, Beta, images_eternal = compute_observer_image(library, config)

    # Replace white hole spot with star surface glow
    b_grid = np.sqrt(Alpha**2 + Beta**2)
    image_glow = np.zeros_like(Alpha)
    if g_star_interp is not None:
        spot_mask = b_grid < BCRIT
        g_vals = g_star_interp(b_grid[spot_mask])
        image_glow[spot_mask] = np.clip(g_vals, 0, None)**4

    images_collapse = {k: v for k, v in images_eternal.items() if k != 'spot'}
    images_collapse['star_glow'] = image_glow

    # --- Disk time-validity: mask out crossings that occur before t_disk ---
    disk_keys = sorted([k for k in images_collapse if k.startswith('disk_n')])
    if disk_keys:
        n_max = max(int(k.split('n')[1]) for k in disk_keys)
        N_b_disk = 80
        b_disk_grid = np.linspace(BCRIT * 1.001, b_grid.max(), N_b_disk)
        t_cross_arr = np.full((N_b_disk, n_max + 1), np.nan)

        print(f"\n  Computing disk crossing times...")
        for i, bv in enumerate(b_disk_grid):
            segs = _integrate_past_geodesic(bv, r_obs, t_obs=t_obs,
                                            r_cutoff=r_cutoff,
                                            rtol=1e-6, atol=1e-8,
                                            max_step=1.0)
            segs_t, hit_star = _truncate_at_star(segs, r_surface_of_v)
            t_list = _disk_crossing_times(segs_t, r_in, r_out)
            for n_idx, tc in enumerate(t_list[:n_max + 1]):
                t_cross_arr[i, n_idx] = tc
            # Star-blocked: higher-order crossings can't exist → mark masked
            if hit_star:
                for n_idx in range(len(t_list), n_max + 1):
                    t_cross_arr[i, n_idx] = -np.inf

        n_masked_total = 0
        for k in disk_keys:
            n = int(k.split('n')[1])
            if n > n_max:
                continue
            col = t_cross_arr[:, n]
            valid = ~np.isnan(col)       # include -inf (star-blocked)
            if np.sum(valid) < 2:
                continue
            t_cross_interp = interp1d(b_disk_grid[valid], col[valid],
                                      kind='linear', bounds_error=False,
                                      fill_value=np.nan)
            t_cross_map = t_cross_interp(b_grid)
            too_early = t_cross_map < t_disk   # NaN → False, -inf → True
            n_masked = np.sum(too_early & (images_collapse[k] > 0))
            if n_masked > 0:
                images_collapse[k][too_early] = 0.0
                n_masked_total += n_masked
                print(f"    {k}: masked {n_masked} pixels (crossing before t_disk={t_disk})")

        if n_masked_total == 0:
            print(f"    No disk pixels masked (all crossings after t_disk={t_disk})")

    print(f"\n  Star glow: max g^4 = {image_glow.max():.2e}, "
          f"disk max = {sum(v for k, v in images_collapse.items() if 'disk' in k).max():.2e}")

    # Plot
    image_total = sum(images_collapse.values())
    vmax = image_total.max()
    vmin_log = vmax * 1e-4   # deeper log range to see the faint glow
    img_log = np.clip(image_total, vmin_log, None)
    extent = [Alpha[0, 0], Alpha[0, -1], Beta[0, 0], Beta[-1, 0]]

    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(img_log, extent=extent, origin='lower',
                   norm=mcolors.LogNorm(vmin=vmin_log, vmax=vmax),
                   cmap='inferno', interpolation='bilinear', aspect='equal')
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(BCRIT * np.cos(theta), BCRIT * np.sin(theta),
            'w--', lw=0.8, alpha=0.5)
    ax.set_xlabel(r'$\alpha\;[M]$')
    ax.set_ylabel(r'$\beta\;[M]$')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(r'$I_\nu^{\,\mathrm{obs}}$')
    fig.savefig(outpath_img, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {outpath_img}")


if __name__ == '__main__':
    main()
