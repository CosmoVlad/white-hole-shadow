"""
1D geodesic library and observer-sky image

Part 1 — Builds the 1D geodesic library: integrates the orbital-plane
equations in u = 1/r for a dense array of impact parameters b, computes
g-factors (disk + bright spot), and fits a CubicSpline for scattered
rays.  Saves the library to disk for reuse by compute_penrose.py and
compute_visibility.py.  Auto-rebuilds when config parameters change.

Part 2 — Assembles the Luminet-method observer-sky image: camera model,
spherical trigonometric projection, emission-radius interpolation, disk
brightness (g^3 specific intensity at the observed frequency,
for a flat rest-frame spectrum) with Doppler shift, and
white-hole bright spot.  Saves per-feature images (spot, disk_n0,
disk_n1, ...) for independent visibility analysis.  Produces
figures/observer_eternal_*.png.

Usage:
    python compute_image.py
"""

import glob
import os
import time

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import (CubicHermiteSpline, CubicSpline,
                               RegularGridInterpolator)
from scipy.optimize import brentq

from helpers import apply_global_plot_settings, load_config

BCRIT = 3.0 * np.sqrt(3.0)


# ===================================================================
# Impact parameter array and orbital-plane integration
# ===================================================================

def build_impact_parameter_array(num_b, num_b_critical, b_max):
    """Build b array with dense log-spacing near b_c.

    Combines a uniform grid of `num_b` points over [0, b_max] with
    `num_b_critical` extra log-spaced samples flanking b_c.
    """
    # Uniform grid
    b_uniform = np.linspace(0, b_max, num_b)

    # Log-spaced offsets near b_c on both sides
    n_half = num_b_critical // 2
    offset_max = min(BCRIT * 0.9, b_max - BCRIT)
    offsets = np.logspace(-6, np.log10(offset_max), n_half)

    b_above = BCRIT + offsets
    b_below = BCRIT - offsets
    b_below = b_below[b_below > 0]
    b_above = b_above[b_above <= b_max]

    return np.unique(np.concatenate([b_uniform, b_above, b_below]))


def _effective_R(u, b):
    """R(u; b) = 1/b^2 - u^2(1-2u).  u = 1/r."""
    return 1.0 / (b * b) - u * u + 2.0 * u * u * u


def integrate_single_geodesic(b, r_obs, r_cutoff, Phi_max=200.0,
                              return_drift=False):
    """Integrate one orbital-plane geodesic in a form regular at turning points.

    State (u, p) with u = 1/r and p = du/dPhi:

        du/dPhi = p,    dp/dPhi = -u + 3 u^2.

    The first integral p^2 = 1/b^2 - u^2 (1 - 2u) fixes the initial slope
    and serves as an accuracy monitor.  No square root enters the
    right-hand side, so a turning point needs no special treatment.

    Returns (Phi_arr, r_arr, dudPhi_arr, is_captured), sampled at the steps
    of the solver.  The slope p is kept for cubic Hermite interpolation
    between the steps.  With return_drift=True, also returns the largest
    violation of the first integral along the ray, normalized by the sum
    of the magnitudes of its terms.
    """
    # Radial infall
    if b < 1e-12:
        out = (np.array([0.0, 0.0]), np.array([r_obs, r_cutoff]),
               np.array([0.0, 0.0]), True)
        return out + (0.0,) if return_drift else out

    u_obs = 1.0 / r_obs
    u_cut = 1.0 / r_cutoff
    p_obs = np.sqrt(_effective_R(u_obs, b))   # inward-directed at the observer

    def deriv(Phi, state):
        u = state[0]
        return [state[1], -u + 3.0 * u * u]

    def event_singularity(Phi, state):
        return u_cut - state[0]
    event_singularity.terminal = True
    event_singularity.direction = -1

    def event_escape(Phi, state):
        return state[0] - u_obs
    event_escape.terminal = True
    event_escape.direction = -1

    sol = solve_ivp(deriv, [0.0, Phi_max], [u_obs, p_obs],
                    events=[event_singularity, event_escape],
                    rtol=1e-10, atol=1e-12, max_step=0.1)

    u, p = sol.y
    # a ray that does not return to the observer radius is captured
    is_captured = sol.t_events[1].size == 0
    out = (sol.t, 1.0 / u, p, is_captured)
    if not return_drift:
        return out

    inv_b2 = 1.0 / (b * b)
    residual = p * p + u * u - 2.0 * u**3 - inv_b2
    scale = p * p + u * u + 2.0 * u**3 + inv_b2
    return out + (float(np.max(np.abs(residual) / scale)),)


def image_observer_radius(config):
    """Observer radius r_0 of the sky image and of the visibilities.

    It is separate from physics.r_observer, the observer of the Penrose diagrams.
    """
    return float(config['image']['r_observer'])


def build_geodesic_library(config):
    """Build the complete 1D geodesic library."""
    physics = config.get('physics', {})
    geo_cfg = config.get('geodesic_library', {})

    r_obs = image_observer_radius(config)
    r_min = physics.get('r_min', 0.1)
    r_cutoff = geo_cfg.get('r_cutoff', 0.01)
    b_max = geo_cfg.get('b_max_ratio', 2.0) * BCRIT
    num_b = geo_cfg.get('num_b', 2000)
    num_b_critical = geo_cfg.get('num_b_critical', 500)

    b_array = build_impact_parameter_array(num_b, num_b_critical, b_max)
    N = len(b_array)

    print(f"Building geodesic library: {N} impact parameters, "
          f"r_obs={r_obs}, r_cutoff={r_cutoff}")
    print(f"  b range: [0, {b_array[-1]:.4f}],  b_c = {BCRIT:.6f}")

    is_captured = np.zeros(N, dtype=bool)
    Phi_total = np.zeros(N)
    Phi_arrays = []
    r_arrays = []
    dudPhi_arrays = []

    t0 = time.time()
    for i, b_val in enumerate(b_array):
        if (i + 1) % 500 == 0 or i == N - 1:
            print(f"  [{i+1}/{N}] b={b_val:.6f}  ({time.time()-t0:.1f}s)")

        Phi, r, dudPhi, capt = integrate_single_geodesic(b_val, r_obs, r_cutoff)
        is_captured[i] = capt
        Phi_total[i] = Phi[-1]
        Phi_arrays.append(Phi.copy())
        r_arrays.append(r.copy())
        dudPhi_arrays.append(dudPhi.copy())

    elapsed = time.time() - t0
    n_cap = int(np.sum(is_captured))
    print(f"\nDone in {elapsed:.1f}s: {n_cap} captured, {N - n_cap} scattered")

    # --- Demagnification spline (scattered rays) ---
    mask_scat = ~is_captured & (Phi_total > 0)
    b_scat = b_array[mask_scat]
    Phi_scat = Phi_total[mask_scat]

    # sort by ascending Phi (which is descending b)
    order = np.argsort(Phi_scat)
    Phi_sorted = Phi_scat[order]
    b_sorted = b_scat[order]

    # deduplicate for spline
    unique = np.concatenate([[True], np.diff(Phi_sorted) > 1e-12])
    spline_scattered = CubicSpline(Phi_sorted[unique], b_sorted[unique])

    return {
        'b': b_array,
        'is_captured': is_captured,
        'Phi_total': Phi_total,
        'Phi_arrays': Phi_arrays,
        'r_arrays': r_arrays,
        'dudPhi_arrays': dudPhi_arrays,
        'spline_scattered': spline_scattered,
        'spline_scat_Phi': Phi_sorted[unique],
        'spline_scat_b': b_sorted[unique],
        'r_observer': r_obs,
        'r_min': r_min,
        'r_cutoff': r_cutoff,
    }


# ===================================================================
# g-factor functions (paper Section 3)
# ===================================================================

def g_disk(r_emit, b_phi, r_observer):
    """Disk g-factor (Section 3.2 of the paper).

    g = sqrt(1-3/r) / [sqrt(1-2/r_obs) * (1 - b_phi * Omega(r))]

    b_phi = alpha * sin(iota) is signed: positive on the approaching
    side, negative on the receding side.  Observed specific intensity ∝ g^3.
    """
    Omega = 1.0 / r_emit**1.5
    return (np.sqrt(1.0 - 3.0 / r_emit)
            / (np.sqrt(1.0 - 2.0 / r_observer) * (1.0 - b_phi * Omega)))


def g_spot(b, r_min, r_observer):
    """Spot g-factor (Section 3.1 of the paper).

    g = [sqrt(1-2/r_obs) * sqrt(1/(2/r_min - 1) + b^2/r_min^2)]^{-1}

    Blueshifted (g > 1) for small b when r_min < 1; heavily redshifted
    for b approaching b_c.  Observed specific intensity ∝ g^3.
    """
    bracket = 1.0 / (2.0 / r_min - 1.0) + b**2 / r_min**2
    return 1.0 / (np.sqrt(1.0 - 2.0 / r_observer) * np.sqrt(bracket))


# ===================================================================
# Geodesic library validation
# ===================================================================

def _deflection_by_quadrature(b, r_obs):
    """Total azimuthal sweep via numerical quadrature (independent check).

    Phi_total = 2 * integral_{r_tp}^{r_obs} b / (r^2 sqrt(R)) dr,

    evaluated in the variable s with r = r_tp + s^2, which removes the
    inverse-square-root singularity of the integrand at the turning point.
    """
    def R_of_r(r):
        return 1.0 - (b**2 / r**2) * (1.0 - 2.0 / r)

    try:
        r_tp = brentq(R_of_r, 3.0 + 1e-12, r_obs, xtol=1e-15, rtol=1e-15)
    except ValueError:
        return np.nan

    def integrand(s):
        r = r_tp + s * s
        R = R_of_r(r)
        return 2.0 * s * b / (r * r * np.sqrt(R)) if (s > 0 and R > 0) else 0.0

    Phi_half, _ = quad(integrand, 0.0, np.sqrt(r_obs - r_tp), limit=2000,
                       epsabs=1e-13, epsrel=1e-13,
                       points=[1e-3, 1e-2, 0.1, 1.0, 3.0])
    return 2.0 * Phi_half


def validate_library(library):
    """Run geodesic-library validation checks (print statements + assertions)."""
    b = library['b']
    is_captured = library['is_captured']
    Phi_total = library['Phi_total']
    r_obs = library['r_observer']
    r_min = library['r_min']
    spline = library['spline_scattered']

    print("\n" + "=" * 60)
    print("  Geodesic library validation")
    print("=" * 60)

    # --- 1. Weak-field limit: alpha_hat ≈ 4/b + 15*pi/(4*b^2) + 128/(3*b^3) ---
    # Only meaningful when b << r_obs (asymptotic regime). Skip otherwise.
    mask_wf = (~is_captured) & (b > 3.0 * BCRIT) & (b < 0.1 * r_obs)
    if np.sum(mask_wf) >= 10:
        b_wf = b[mask_wf]
        alpha_hat = (Phi_total[mask_wf] - np.pi
                     + 2.0 * np.arcsin(b_wf / r_obs))
        alpha_exp = (4.0 / b_wf + 15.0 * np.pi / (4.0 * b_wf**2)
                     + 128.0 / (3.0 * b_wf**3))
        rel_err = np.abs(alpha_hat - alpha_exp) / alpha_exp

        print(f"\n1. Weak-field limit (b > {3.0*BCRIT:.1f}, b < {0.1*r_obs:.1f}, "
              f"n={np.sum(mask_wf)}):")
        print(f"   Max rel error:  {np.max(rel_err):.2e}")
        print(f"   Mean rel error: {np.mean(rel_err):.2e}")
        assert np.max(rel_err) < 0.1, "Weak-field check FAILED"
        print("   PASSED")
    else:
        print(f"\n1. Weak-field limit: SKIPPED (r_obs={r_obs:.0f} too small "
              f"for asymptotic comparison)")

    # --- 2. Logarithmic divergence near b_c ---
    mask_near = (~is_captured) & (b > BCRIT) & (b < BCRIT + 0.1)
    if np.sum(mask_near) > 10:
        b_near = b[mask_near]
        phi_near = Phi_total[mask_near]
        log_db = -np.log(b_near - BCRIT)
        coeffs = np.polyfit(log_db, phi_near, 1)
        residuals = phi_near - np.polyval(coeffs, log_db)
        r2 = 1.0 - np.var(residuals) / np.var(phi_near)

        print(f"\n2. Log divergence (b_c < b < b_c+0.1, n={np.sum(mask_near)}):")
        print(f"   Fit: Phi ~ {coeffs[0]:.3f}*(-log(b-b_c)) + {coeffs[1]:.3f}")
        print(f"   R^2 = {r2:.6f}")
        assert r2 > 0.95, f"Log divergence fit poor: R^2={r2:.4f}"
        print("   PASSED (R^2 > 0.95)")

    # --- 3. Radial infall: b=0 → Phi=0 ---
    if b[0] < 1e-12:
        print(f"\n3. Radial infall (b=0):")
        print(f"   Phi_total = {Phi_total[0]:.2e} (expected 0)")
        assert Phi_total[0] < 1e-6, "Radial infall Phi not zero"
        print("   PASSED")

    # --- 4. Cross-check ODE vs numerical quadrature ---
    print(f"\n4. ODE vs quadrature cross-check:")
    # pick several scattered b values across the range
    scattered_b = b[~is_captured]
    test_indices = np.linspace(0, len(scattered_b) - 1, 5, dtype=int)
    for idx_s in test_indices:
        b_act = scattered_b[idx_s]
        idx_full = np.argmin(np.abs(b - b_act))
        phi_ode = Phi_total[idx_full]
        phi_quad = _deflection_by_quadrature(b_act, r_obs)
        if np.isnan(phi_quad):
            continue
        rel = abs(phi_ode - phi_quad) / phi_quad
        tag = "OK" if rel < 1e-5 else "WARN"
        drift = integrate_single_geodesic(b_act, r_obs, library['r_cutoff'],
                                          return_drift=True)[4]
        print(f"   b={b_act:8.4f}  ODE={phi_ode:.8f}  "
              f"quad={phi_quad:.8f}  rel={rel:.2e}  [{tag}]  "
              f"first-integral drift={drift:.1e}")
        assert drift < 1e-8, "First integral not conserved"

    # --- 5. Spot g-factor sanity ---
    print(f"\n5. Spot g-factor (r_min={r_min}):")
    b_test_spot = np.array([0.0, 1.0, 3.0, BCRIT * 0.99])
    g_vals = g_spot(b_test_spot, r_min, r_obs)
    for bi, gi in zip(b_test_spot, g_vals):
        print(f"   g_spot(b={bi:.3f}) = {gi:.6f}")
    assert np.all(g_vals > 0), "g_spot must be positive"
    assert g_vals[-1] < g_vals[0], "g_spot should decrease with b"
    print("   PASSED (positive, decreasing with b)")

    # --- 6. Demagnification spline ---
    print(f"\n6. Demagnification spline (scattered):")
    Phi_domain = library['spline_scat_Phi']
    print(f"   Phi domain: [{Phi_domain[0]:.4f}, {Phi_domain[-1]:.4f}]")

    db_dPhi = spline.derivative()
    # test at mid-range
    Phi_test = 0.5 * (Phi_domain[0] + Phi_domain[-1])
    b_sp = float(spline(Phi_test))
    dbdp = float(db_dPhi(Phi_test))
    print(f"   At Phi={Phi_test:.4f}: b(Phi)={b_sp:.4f}, db/dPhi={dbdp:.4e}")
    # b decreases as Phi increases → db/dPhi < 0
    assert dbdp < 0, "db/dPhi should be negative for scattered rays"
    print("   PASSED")

    print("\n" + "=" * 60)
    print("  All validation checks passed.")
    print("=" * 60 + "\n")


# ===================================================================
# I/O
# ===================================================================

def save_library(library, path='data/geodesic_library.npz'):
    """Save the geodesic library to disk as compressed npz."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # flatten variable-length trajectory arrays
    Phi_flat = np.concatenate(library['Phi_arrays'])
    r_flat = np.concatenate(library['r_arrays'])
    dudPhi_flat = np.concatenate(library['dudPhi_arrays'])
    lengths = np.array([len(p) for p in library['Phi_arrays']])
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    np.savez_compressed(
        path,
        b=library['b'],
        is_captured=library['is_captured'],
        Phi_total=library['Phi_total'],
        Phi_flat=Phi_flat,
        r_flat=r_flat,
        dudPhi_flat=dudPhi_flat,
        traj_offsets=offsets,
        spline_scat_Phi=library['spline_scat_Phi'],
        spline_scat_b=library['spline_scat_b'],
        r_observer=np.float64(library['r_observer']),
        r_min=np.float64(library['r_min']),
        r_cutoff=np.float64(library['r_cutoff']),
        bcrit=np.float64(BCRIT),
    )

    size_mb = os.path.getsize(path) / 1e6
    print(f"Saved geodesic library to {path} ({size_mb:.1f} MB)")


# ===================================================================
# Observer-sky image
# ===================================================================

def load_library(path='data/geodesic_library.npz'):
    """Load geodesic library from disk."""
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run compute_image.py first")
    data = np.load(path)
    if 'dudPhi_flat' not in data.files:
        raise SystemExit(f"{path} has an outdated format; "
                         "rebuild it with compute_image.py")
    offsets = data['traj_offsets']
    N = len(data['b'])
    # Load flat arrays once to avoid repeated decompression
    Phi_flat = data['Phi_flat']
    r_flat = data['r_flat']
    dudPhi_flat = data['dudPhi_flat']
    Phi_arrays = [Phi_flat[offsets[i]:offsets[i + 1]] for i in range(N)]
    r_arrays = [r_flat[offsets[i]:offsets[i + 1]] for i in range(N)]
    dudPhi_arrays = [dudPhi_flat[offsets[i]:offsets[i + 1]] for i in range(N)]
    spline = CubicSpline(data['spline_scat_Phi'], data['spline_scat_b'])
    return {
        'b': data['b'],
        'is_captured': data['is_captured'],
        'Phi_total': data['Phi_total'],
        'Phi_arrays': Phi_arrays,
        'r_arrays': r_arrays,
        'dudPhi_arrays': dudPhi_arrays,
        'spline_scattered': spline,
        'spline_scat_Phi': data['spline_scat_Phi'],
        'spline_scat_b': data['spline_scat_b'],
        'r_observer': float(data['r_observer']),
        'r_min': float(data['r_min']),
        'r_cutoff': float(data['r_cutoff']),
    }


def build_r_interpolator(library, n_crossings=5):
    """Build 2D interpolator r(b, Phi) from stored trajectories.

    Resamples each trajectory onto a common Phi grid and wraps the result
    in a RegularGridInterpolator for fast vectorised queries.  Between the
    steps of the solver, u = 1/r is interpolated by the cubic Hermite
    polynomial built on the stored values and slopes.  Grid points beyond
    a trajectory's range are NaN, which propagates correctly through the
    bilinear interpolation.
    """
    b_lib = library['b']
    Phi_max = (n_crossings + 1) * np.pi          # enough for all orders
    n_Phi = 2000
    Phi_grid = np.linspace(0, Phi_max, n_Phi)

    r_table = np.full((len(b_lib), n_Phi), np.nan)
    for i in range(len(b_lib)):
        Phi_i = library['Phi_arrays'][i]
        r_i = library['r_arrays'][i]
        if len(Phi_i) < 2 or Phi_i[-1] <= Phi_i[0]:
            continue
        mask = Phi_grid <= Phi_i[-1]
        if np.any(mask):
            u_of_Phi = CubicHermiteSpline(Phi_i, 1.0 / r_i,
                                          library['dudPhi_arrays'][i])
            r_table[i, mask] = 1.0 / u_of_Phi(Phi_grid[mask])

    return RegularGridInterpolator(
        (b_lib, Phi_grid), r_table,
        method='linear', bounds_error=False, fill_value=np.nan)


def compute_observer_image(library, config, resolution=None):
    """Compute the Luminet-style observer-sky image.

    Camera model, spherical trig projection, emission-radius
    interpolation, disk brightness with g-factors, and white-hole
    bright spot.

    *resolution* overrides image.resolution of the config.

    Returns (Alpha, Beta, images) where images is a dict mapping
    feature names ('spot', 'disk_n0', 'disk_n1', ...) to 2D arrays.
    """
    physics = config['physics']
    img_cfg = config['image']

    r_obs = image_observer_radius(config)
    iota = np.radians(float(physics['inclination_deg']))
    r_in = float(physics['r_in'])
    r_out = float(physics['r_out'])
    r_min = float(physics.get('r_min', 0.1))
    N_pix = int(img_cfg['resolution'] if resolution is None else resolution)
    n_crossings = 5

    b_max = float(library['b'][-1])
    fov_bcrit = float(img_cfg.get('fov_bcrit', 4.0))
    alpha_max = fov_bcrit * BCRIT

    print(f"\nObserver-sky image")
    print(f"  {N_pix}x{N_pix}, iota={np.degrees(iota):.1f} deg, "
          f"b_max={b_max:.2f}, fov={alpha_max:.2f}")

    # --- Camera model (image plane in impact parameter space) ---
    alpha_1d = np.linspace(-alpha_max, alpha_max, N_pix)
    beta_1d = np.linspace(-alpha_max, alpha_max, N_pix)
    Alpha, Beta = np.meshgrid(alpha_1d, beta_1d)
    b_grid = np.sqrt(Alpha**2 + Beta**2)

    # --- Spherical trigonometric projection ---
    psi = np.arctan2(Alpha, Beta)                        # screen position angle
    Phi_0 = np.arctan2(-1.0 / np.tan(iota), np.cos(psi))  # raw branch of the arctangent
    Phi_0 = np.where(Phi_0 < 0, Phi_0 + np.pi, Phi_0)  # first crossing > 0

    # --- Build r(b, Phi) interpolator ---
    print("  Building r(b, Phi) interpolator...")
    r_interp = build_r_interpolator(library, n_crossings)

    # --- Per-order disk images ---
    images = {}
    occluded = np.zeros(N_pix * N_pix, dtype=bool)  # opaque disk occlusion mask
    b_flat = b_grid.ravel()
    alpha_flat = Alpha.ravel()

    for n in range(n_crossings):
        Phi_disk = (Phi_0 + n * np.pi).ravel()

        # Emission radius via 2D interpolation
        r_emit = r_interp(np.column_stack([b_flat, Phi_disk]))

        # Disk bounds: r_in <= r_emit <= r_out, skip pixels blocked by an earlier crossing
        hit = (np.isfinite(r_emit) & (r_emit >= r_in)
               & (r_emit <= r_out) & ~occluded)
        if not np.any(hit):
            print(f"    n={n}: 0 disk pixels")
            continue

        r_e = r_emit[hit]
        b_phi = alpha_flat[hit] * np.sin(iota)         # signed
        g = g_disk(r_e, b_phi, r_obs)

        # Specific intensity at the observed frequency ∝ g^3
        # (unit flat rest-frame spectrum)
        flux = g**3

        img_n = np.zeros(N_pix * N_pix)
        img_n[hit] = flux
        images[f'disk_n{n}'] = img_n.reshape(N_pix, N_pix)

        # Opaque disk: a crossing inside the annulus blocks everything behind it
        occluded[hit] = True

        print(f"    n={n}: {np.sum(hit)} pixels, max I={flux.max():.4f}")

    # --- White hole bright spot ---
    image_spot = np.zeros((N_pix, N_pix))
    # The spot is seen only along rays that reach r = r_min without crossing the disk
    spot_mask = (b_grid < BCRIT) & ~occluded.reshape(N_pix, N_pix)
    if np.any(spot_mask):
        g_sp = g_spot(b_grid[spot_mask], r_min, r_obs)
        image_spot[spot_mask] = g_sp**3
        print(f"    Spot: {np.sum(spot_mask)} px, "
              f"g=[{g_sp.min():.3f}, {g_sp.max():.3f}], "
              f"I=[{(g_sp**3).min():.4f}, {(g_sp**3).max():.1f}]")
    images['spot'] = image_spot

    return Alpha, Beta, images


def plot_observer_image(Alpha, Beta, images,
                        filename='figures/observer_eternal.png',
                        colormaps=None):
    """Plot and save the combined observer-sky image (sum of all features).

    If *colormaps* is given (list of cmap names), produces one log-scale
    file per cmap.  Otherwise produces the default inferno.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    image = sum(images.values())
    vmax = image.max()
    vmin_log = vmax * 1e-2
    img_log = np.clip(image, vmin_log, None)

    extent = [Alpha[0, 0], Alpha[0, -1], Beta[0, 0], Beta[-1, 0]]
    os.makedirs('figures', exist_ok=True)

    # Angular scale of 1 M on the sky for M87*: GM/c^2 = 1.477 km/Msun,
    # M = 6.5e9 Msun, D = 16.8 Mpc = 16.8e3 * 3.086e16 km.
    # Derived from Eq. (4) of Popov & Strokov 2021 (with corrected distance scaling).
    MU_AS_PER_M_M87 = (1.477 * 6.5e9) / (16.8e3 * 3.086e16) * 206264806247.0  # ~3.82

    if colormaps is None:
        colormaps = ['inferno']

    base, ext = os.path.splitext(filename)
    for cmap_name in colormaps:
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(img_log, extent=extent, origin='lower',
                       norm=mcolors.LogNorm(vmin=vmin_log, vmax=vmax),
                       cmap=cmap_name, interpolation='bilinear',
                       aspect='equal')
        ax.set_xlabel(r'$\alpha\;[M]$')
        ax.set_ylabel(r'$\beta\;[M]$')

        secax = ax.secondary_xaxis(
            'top',
            functions=(lambda a: a * MU_AS_PER_M_M87,
                       lambda u: u / MU_AS_PER_M_M87),
        )
        secax.set_xlabel(r'$\alpha\;[\mu\mathrm{as}]$')

        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label(r'$I_\nu^{\,\mathrm{obs}}$')

        suffix = f'_{cmap_name}' if len(colormaps) > 1 else ''
        fname = f'{base}{suffix}{ext}'
        fig.savefig(fname, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved -> {fname}")


# ===================================================================
# Main
# ===================================================================

def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    # ------------------------------------------------------------------
    # Build or load the geodesic library
    # ------------------------------------------------------------------
    library_path = 'data/geodesic_library.npz'
    rebuild = not os.path.exists(library_path)
    if not rebuild and 'dudPhi_flat' not in np.load(library_path).files:
        print("Library file has an outdated format — rebuilding...")
        rebuild = True

    if not rebuild:
        library = load_library(library_path)
        # Check if key config parameters have changed since the library was built
        geo_cfg = config.get('geodesic_library', {})
        physics = config.get('physics', {})
        b_max_expected = geo_cfg.get('b_max_ratio', 2.0) * BCRIT
        if (abs(library['b'][-1] - b_max_expected) > 0.01
                or abs(library['r_observer'] - image_observer_radius(config)) > 0.01
                or abs(library['r_min'] - physics.get('r_min', 0.1)) > 0.01):
            print("Config changed — rebuilding geodesic library...")
            rebuild = True
        else:
            print("Loading existing geodesic library...")

    if rebuild:
        library = build_geodesic_library(config)
        validate_library(library)
        save_library(library)

    # ------------------------------------------------------------------
    # Observer-sky image
    # ------------------------------------------------------------------
    Alpha, Beta, images = compute_observer_image(library, config)
    colormaps = config.get('image', {}).get('colormaps', ['inferno'])
    plot_observer_image(Alpha, Beta, images, colormaps=colormaps)

    # Save per-feature image data for the visibility analysis
    # Remove stale files first (resolution may have changed)
    os.makedirs('data', exist_ok=True)
    for old in glob.glob('data/image_*.npz'):
        os.remove(old)
    alpha_1d = Alpha[0, :]
    beta_1d = Beta[:, 0]
    for name, img in images.items():
        path = f'data/image_{name}.npz'
        np.savez_compressed(path, alpha=alpha_1d, beta=beta_1d, image=img)
    print(f"  Saved {len(images)} feature images -> data/image_*.npz")


if __name__ == '__main__':
    main()
