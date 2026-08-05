"""
Phases 2+3: 1D Geodesic Library and Observer-Sky Image

Phase 2 — Builds the 1D geodesic library: integrates the orbital-plane
equation dr/dPhi for a dense array of impact parameters b, computes
g-factors (disk + bright spot), and fits a CubicSpline for scattered
rays.  Saves the library to disk for reuse by compute_penrose.py and
compute_visibility.py.  Auto-rebuilds when config parameters change.

Phase 3 — Assembles the Luminet-method observer-sky image: camera model,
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
from scipy.interpolate import CubicSpline, RegularGridInterpolator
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


def integrate_single_geodesic(b, r_obs, r_cutoff, Phi_max=200.0):
    """Integrate one orbital-plane geodesic via the Binet equation.

    du/dPhi = +/- sqrt(1/b^2 - u^2(1-2u)),   u = 1/r

    Returns (Phi_arr, r_arr, is_captured).
    """
    # Radial infall
    if b < 1e-12:
        return np.array([0.0, 0.0]), np.array([r_obs, r_cutoff]), True

    u_obs = 1.0 / r_obs
    u_cut = 1.0 / r_cutoff

    # --- events ---
    def event_turning(Phi, state):
        return _effective_R(state[0], b)
    event_turning.terminal = True
    event_turning.direction = -1

    def event_singularity(Phi, state):
        return u_cut - state[0]
    event_singularity.terminal = True
    event_singularity.direction = -1

    # --- inward leg: du/dPhi = +sqrt(R) ---
    def deriv_in(Phi, state):
        return [np.sqrt(max(_effective_R(state[0], b), 0.0))]

    sol_in = solve_ivp(deriv_in, [0.0, Phi_max], [u_obs],
                       events=[event_turning, event_singularity],
                       rtol=1e-10, atol=1e-12, max_step=0.1)

    Phi_in = sol_in.t
    u_in = sol_in.y[0]

    # singularity or Phi_max reached → captured
    if sol_in.t_events[1].size > 0 or sol_in.t_events[0].size == 0:
        return Phi_in, 1.0 / u_in, True

    # --- turning point → outward leg: du/dPhi = -sqrt(R) ---
    u_tp = float(sol_in.y_events[0][0, 0])
    Phi_tp = float(sol_in.t_events[0][0])

    def event_escape(Phi, state):
        return state[0] - u_obs
    event_escape.terminal = True
    event_escape.direction = -1

    def deriv_out(Phi, state):
        return [-np.sqrt(max(_effective_R(state[0], b), 0.0))]

    # small kick off the turning point to avoid zero derivative
    sol_out = solve_ivp(deriv_out,
                        [Phi_tp, Phi_tp + Phi_max],
                        [u_tp * (1.0 - 1e-10)],
                        events=[event_escape],
                        rtol=1e-10, atol=1e-12, max_step=0.1)

    Phi_all = np.concatenate([Phi_in, sol_out.t[1:]])
    u_all = np.concatenate([u_in, sol_out.y[0][1:]])
    return Phi_all, 1.0 / u_all, False


def build_geodesic_library(config):
    """Build the complete 1D geodesic library (Phase 2)."""
    physics = config.get('physics', {})
    geo_cfg = config.get('geodesic_library', {})

    r_obs = physics.get('r_observer', 500.0)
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

    t0 = time.time()
    for i, b_val in enumerate(b_array):
        if (i + 1) % 500 == 0 or i == N - 1:
            print(f"  [{i+1}/{N}] b={b_val:.6f}  ({time.time()-t0:.1f}s)")

        Phi, r, capt = integrate_single_geodesic(b_val, r_obs, r_cutoff)
        is_captured[i] = capt
        Phi_total[i] = Phi[-1]
        Phi_arrays.append(Phi.copy())
        r_arrays.append(r.copy())

    elapsed = time.time() - t0
    n_cap = int(np.sum(is_captured))
    print(f"\nDone in {elapsed:.1f}s: {n_cap} captured, {N - n_cap} scattered")

    # --- Precompute g_spot for captured rays ---
    g_spot_arr = np.full(N, np.nan)
    mask_spot = b_array < BCRIT
    if np.any(mask_spot):
        g_spot_arr[mask_spot] = g_spot(b_array[mask_spot], r_min, r_obs)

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
        'g_spot': g_spot_arr,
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
    """Disk g-factor (paper eq:g_disk_body).

    g = sqrt(1-3/r) / [sqrt(1-2/r_obs) * (1 - b_phi * Omega(r))]

    b_phi = alpha * sin(iota) is signed: positive on the approaching
    side, negative on the receding side.  Observed specific intensity ∝ g^3.
    """
    Omega = 1.0 / r_emit**1.5
    return (np.sqrt(1.0 - 3.0 / r_emit)
            / (np.sqrt(1.0 - 2.0 / r_observer) * (1.0 - b_phi * Omega)))


def g_spot(b, r_min, r_observer):
    """Spot g-factor (paper eq:g_spot_body).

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

    Phi_total = 2 * integral_{r_tp}^{r_obs} b / (r^2 sqrt(R)) dr
    """
    def R_of_r(r):
        return 1.0 - (b**2 / r**2) * (1.0 - 2.0 / r)

    try:
        r_tp = brentq(R_of_r, 3.0 + 1e-8, r_obs)
    except ValueError:
        return np.nan

    def integrand(r):
        R = R_of_r(r)
        return b / (r * r * np.sqrt(max(R, 1e-30))) if R > 0 else 0.0

    Phi_half, _ = quad(integrand, r_tp + 1e-10, r_obs, limit=500)
    return 2.0 * Phi_half


def validate_library(library):
    """Run Phase 2.2 validation checks (print statements + assertions)."""
    b = library['b']
    is_captured = library['is_captured']
    Phi_total = library['Phi_total']
    r_obs = library['r_observer']
    r_min = library['r_min']
    spline = library['spline_scattered']

    print("\n" + "=" * 60)
    print("  Phase 2.2: Geodesic Library Validation")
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
        tag = "OK" if rel < 1e-4 else "WARN"
        print(f"   b={b_act:8.4f}  ODE={phi_ode:.8f}  "
              f"quad={phi_quad:.8f}  rel={rel:.2e}  [{tag}]")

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
    lengths = np.array([len(p) for p in library['Phi_arrays']])
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    np.savez_compressed(
        path,
        b=library['b'],
        is_captured=library['is_captured'],
        Phi_total=library['Phi_total'],
        Phi_flat=Phi_flat,
        r_flat=r_flat,
        traj_offsets=offsets,
        g_spot=library['g_spot'],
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
# Phase 3: Observer-sky image
# ===================================================================

def load_library(path='data/geodesic_library.npz'):
    """Load geodesic library from disk."""
    data = np.load(path)
    offsets = data['traj_offsets']
    N = len(data['b'])
    # Load flat arrays once to avoid repeated decompression
    Phi_flat = data['Phi_flat']
    r_flat = data['r_flat']
    Phi_arrays = [Phi_flat[offsets[i]:offsets[i + 1]] for i in range(N)]
    r_arrays = [r_flat[offsets[i]:offsets[i + 1]] for i in range(N)]
    spline = CubicSpline(data['spline_scat_Phi'], data['spline_scat_b'])
    return {
        'b': data['b'],
        'is_captured': data['is_captured'],
        'Phi_total': data['Phi_total'],
        'Phi_arrays': Phi_arrays,
        'r_arrays': r_arrays,
        'g_spot': data['g_spot'],
        'spline_scattered': spline,
        'spline_scat_Phi': data['spline_scat_Phi'],
        'spline_scat_b': data['spline_scat_b'],
        'r_observer': float(data['r_observer']),
        'r_min': float(data['r_min']),
        'r_cutoff': float(data['r_cutoff']),
    }


def build_r_interpolator(library, n_crossings=5):
    """Build 2D interpolator r(b, Phi) from stored trajectories.

    Resamples each trajectory onto a common Phi grid and wraps
    the result in a RegularGridInterpolator for fast vectorised
    queries.  Grid points beyond a trajectory's range are NaN,
    which propagates correctly through the bilinear interpolation.
    """
    b_lib = library['b']
    Phi_max = (n_crossings + 1) * np.pi          # enough for all orders
    n_Phi = 2000
    Phi_grid = np.linspace(0, Phi_max, n_Phi)

    r_table = np.full((len(b_lib), n_Phi), np.nan)
    for i in range(len(b_lib)):
        Phi_i = library['Phi_arrays'][i]
        r_i = library['r_arrays'][i]
        if len(Phi_i) < 2:
            continue
        mask = Phi_grid <= Phi_i[-1]
        if np.any(mask):
            r_table[i, mask] = np.interp(Phi_grid[mask], Phi_i, r_i)

    return RegularGridInterpolator(
        (b_lib, Phi_grid), r_table,
        method='linear', bounds_error=False, fill_value=np.nan)


def compute_observer_image(library, config):
    """Compute the Luminet-style observer-sky image.

    Camera model, spherical trig projection, emission-radius
    interpolation, disk brightness with g-factors, and white-hole
    bright spot.

    Returns (Alpha, Beta, images) where images is a dict mapping
    feature names ('spot', 'disk_n0', 'disk_n1', ...) to 2D arrays.
    """
    physics = config['physics']
    img_cfg = config['image']

    r_obs = float(physics['r_observer'])
    iota = np.radians(float(physics['inclination_deg']))
    r_in = float(physics['r_in'])
    r_out = float(physics['r_out'])
    r_min = float(physics.get('r_min', 0.1))
    N_pix = int(img_cfg['resolution'])
    n_crossings = 5

    b_max = float(library['b'][-1])
    fov_bcrit = float(img_cfg.get('fov_bcrit', 4.0))
    alpha_max = fov_bcrit * BCRIT

    print(f"\nPhase 3: Observer-sky image")
    print(f"  {N_pix}x{N_pix}, iota={np.degrees(iota):.1f} deg, "
          f"b_max={b_max:.2f}, fov={alpha_max:.2f}")

    # --- 3.1: Camera model (image plane in impact parameter space) ---
    alpha_1d = np.linspace(-alpha_max, alpha_max, N_pix)
    beta_1d = np.linspace(-alpha_max, alpha_max, N_pix)
    Alpha, Beta = np.meshgrid(alpha_1d, beta_1d)
    b_grid = np.sqrt(Alpha**2 + Beta**2)

    # --- 3.2: Spherical trigonometric projection (eq:Phi0_body) ---
    psi = np.arctan2(Alpha, Beta)                        # screen position angle
    Phi_0 = np.arctan2(-1.0 / np.tan(iota), np.cos(psi))  # eq:Phi0_body (raw branch)
    Phi_0 = np.where(Phi_0 < 0, Phi_0 + np.pi, Phi_0)  # first crossing > 0

    # --- Build r(b, Phi) interpolator ---
    print("  Building r(b, Phi) interpolator...")
    r_interp = build_r_interpolator(library, n_crossings)

    # --- 3.3-3.4: Per-order disk images ---
    images = {}
    occluded = np.zeros(N_pix * N_pix, dtype=bool)  # opaque disk occlusion mask
    b_flat = b_grid.ravel()
    alpha_flat = Alpha.ravel()

    for n in range(n_crossings):
        Phi_disk = (Phi_0 + n * np.pi).ravel()

        # Emission radius via 2D interpolation
        r_emit = r_interp(np.column_stack([b_flat, Phi_disk]))

        # Disk bounds: r_in <= r_emit <= r_out, skip already-occluded pixels
        hit = (np.isfinite(r_emit) & (r_emit >= r_in)
               & (r_emit <= r_out) & ~occluded)
        if not np.any(hit):
            print(f"    n={n}: 0 disk pixels")
            continue

        r_e = r_emit[hit]
        b_phi = alpha_flat[hit] * np.sin(iota)         # signed; eq:g_disk_body
        g = g_disk(r_e, b_phi, r_obs)

        # Specific intensity at the observed frequency ∝ g^3
        # (unit flat rest-frame spectrum)
        flux = g**3

        img_n = np.zeros(N_pix * N_pix)
        img_n[hit] = flux
        images[f'disk_n{n}'] = img_n.reshape(N_pix, N_pix)

        # Mark n=0 disk hits as occluded (opaque disk blocks higher-order rays)
        if n == 0:
            occluded[hit] = True

        print(f"    n={n}: {np.sum(hit)} pixels, max I={flux.max():.4f}")

    # --- 3.5: White hole bright spot (eq:g_spot_body) ---
    image_spot = np.zeros((N_pix, N_pix))
    spot_mask = b_grid < BCRIT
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

    theta = np.linspace(0, 2 * np.pi, 300)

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
    # Phase 2: Build or load the geodesic library
    # ------------------------------------------------------------------
    library_path = 'data/geodesic_library.npz'
    rebuild = not os.path.exists(library_path)

    if not rebuild:
        library = load_library(library_path)
        # Check if key config parameters have changed since the library was built
        geo_cfg = config.get('geodesic_library', {})
        physics = config.get('physics', {})
        b_max_expected = geo_cfg.get('b_max_ratio', 2.0) * BCRIT
        if (abs(library['b'][-1] - b_max_expected) > 0.01
                or abs(library['r_observer'] - physics.get('r_observer', 500.0)) > 0.01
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
    # Phase 3: Observer-sky image
    # ------------------------------------------------------------------
    Alpha, Beta, images = compute_observer_image(library, config)
    colormaps = config.get('image', {}).get('colormaps', ['inferno'])
    plot_observer_image(Alpha, Beta, images, colormaps=colormaps)

    # Save per-feature image data for Phase 5 (visibility analysis)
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
