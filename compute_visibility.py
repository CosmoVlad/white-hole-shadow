"""
Visibility analysis

Per-feature visibility profiles sqrt(<|V|^2>)(q) of the observer-sky image
(figures/visibility_per_feature.png):

  - Disk orders (disk_n0, disk_n1, ...): the image is rendered at
    visibility.resolution, transformed with a zero-padded 2D FFT, and |V|^2
    is averaged over bins of the baseline length q that are narrow enough
    to resolve the fringes.
  - Spot: adaptive quadrature of the known radial profile g^3(b) up to b_c.
    The analytical exponential of the untruncated profile is overlaid.

With visibility.extra_figures the script also produces the two-panel 2D
visibility maps and the mode-sum profiles (azimuthal modes of the polar
resampled image + Hankel transforms).  These are not used in the paper: the
polar resampling acts as a low-pass filter, and the mode sum is truncated,
so they underestimate the disk and ring visibilities at long baselines.

Usage:
    python compute_visibility.py
"""

import os
import glob

import numpy as np

from helpers import apply_global_plot_settings, load_config


# ===================================================================
# Core FFT utilities
# ===================================================================

def compute_visibility_2d(image, pixel_scale, zero_pad_factor=2):
    """Compute the 2D visibility (Fourier transform) of an image.

    Parameters
    ----------
    image : 2D array (N x N)
        Real-space image.
    pixel_scale : float
        Physical size per pixel (e.g. M/pixel).
    zero_pad_factor : int
        Pad to (zero_pad_factor * N) before FFT.

    Returns
    -------
    freq_grid : 1D array
        Spatial frequency values along each axis (cycles per physical unit).
    vis_2d : 2D complex array
        Normalised visibility V(u,v) with V(0,0) = mean intensity.
    """
    N = image.shape[0]
    N_pad = zero_pad_factor * N

    # Zero-pad and shift so the image centre is at index (0,0)
    padded = np.zeros((N_pad, N_pad))
    padded[:N, :N] = image
    padded = np.fft.ifftshift(padded)

    # 2D FFT, normalised so V(0) = sum(I) / N_pad^2
    vis_2d = np.fft.fft2(padded) / N_pad**2

    # Shift zero frequency to centre
    vis_2d = np.fft.fftshift(vis_2d)

    # Frequency grid (cycles per physical unit)
    freq = np.fft.fftshift(np.fft.fftfreq(N_pad, d=pixel_scale))

    return freq, vis_2d


def ring_averaged_visibility(image, pixel_scale, q_centers, zero_pad_factor=2,
                             refine=1, workers=4):
    """sqrt(<|V|^2>) in bins of q centred on q_centers, from the 2D FFT.

    V(u, v) = dx^2 * sum I exp[-2 pi i (u x + v y)].  Only |V| enters, so the
    position of the image origin does not matter.  The bins have the width
    of the spacing of q_centers.

    The Fourier plane is sampled with the step 1/(zero_pad_factor * refine * L),
    L = N * pixel_scale, as for an image zero-padded by zero_pad_factor * refine.
    To keep the memory at that of zero_pad_factor alone, the finer lattice is
    assembled from refine^2 transforms: the lattice shifted by (s_u, s_v)
    fractions of a cell is the FFT of the image times a linear phase ramp.
    """
    import scipy.fft as sfft

    N = image.shape[0]
    Np = zero_pad_factor * N
    dq = q_centers[1] - q_centers[0]
    nb = q_centers.size
    psum = np.zeros(nb)
    wsum = np.zeros(nb)
    k = sfft.fftfreq(Np, d=1.0) * Np               # signed integer frequencies
    n = np.arange(N)
    buf = np.zeros((Np, Np), dtype=np.complex128)
    for iu in range(refine):
        for iv in range(refine):
            su, sv = iu / refine, iv / refine
            buf[:] = 0.0
            ramp_u = np.exp(-2j * np.pi * su * n / Np)   # along axis 1 (u)
            ramp_v = np.exp(-2j * np.pi * sv * n / Np)   # along axis 0 (v)
            buf[:N, :N] = image * ramp_v[:, None] * ramp_u[None, :]
            V = sfft.fft2(buf, overwrite_x=True, workers=workers)
            fu = (k + su) / (Np * pixel_scale)
            fv = (k + sv) / (Np * pixel_scale)
            for j in range(Np):                        # row by row keeps memory low
                q = np.hypot(fu, fv[j])
                idx = np.rint((q - q_centers[0]) / dq).astype(np.int64)
                ok = (idx >= 0) & (idx < nb)
                row = V[j]
                power = (row.real ** 2 + row.imag ** 2)[ok]
                psum += np.bincount(idx[ok], weights=power, minlength=nb)
                wsum += np.bincount(idx[ok], minlength=nb)
            if V is not buf:
                del V
    out = np.full(nb, np.nan)
    good = wsum > 0
    out[good] = np.sqrt(psum[good] / wsum[good]) * pixel_scale ** 2
    return out


def _decompose_polar(image, alpha, beta, n_rho=500, n_phi=360):
    """Resample image onto polar grid and decompose into azimuthal modes.

    Returns (rho, I_modes) where I_modes[i, m] is the m-th Fourier
    coefficient at radius rho[i].
    """
    from scipy.interpolate import RegularGridInterpolator

    rho_max = min(alpha.max(), beta.max())
    rho = np.linspace(0, rho_max, n_rho)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)

    RHO, PHI = np.meshgrid(rho, phi, indexing='ij')
    alpha_polar = RHO * np.cos(PHI)
    beta_polar = RHO * np.sin(PHI)

    # image[i, j] = I(beta[i], alpha[j])  (meshgrid xy convention)
    interp = RegularGridInterpolator(
        (beta, alpha), image, method='linear',
        bounds_error=False, fill_value=0.0)
    pts = np.column_stack([beta_polar.ravel(), alpha_polar.ravel()])
    I_polar = interp(pts).reshape(n_rho, n_phi)

    I_modes = np.fft.fft(I_polar, axis=1) / n_phi
    return rho, I_modes


def _hankel_trapezoidal(rho, I_modes, pixel_scale, M_max=10, n_k=500):
    """Hankel transform via trapezoidal quadrature."""
    from scipy.special import jv

    d_rho = rho[1] - rho[0]
    k_max = min(0.5 / pixel_scale, 0.5 / d_rho)
    k = np.linspace(1e-4, k_max, n_k)

    weights = rho * d_rho
    total_power = np.zeros(n_k)

    for m in range(M_max + 1):
        I_m = I_modes[:, m]
        arg = 2 * np.pi * np.outer(k, rho)
        J = jv(m, arg)
        I_tilde = J @ (I_m * weights)

        if m == 0:
            total_power += np.abs(I_tilde)**2
        else:
            total_power += 2 * np.abs(I_tilde)**2

    return k, 2 * np.pi * np.sqrt(total_power)


def _hankel_qdht(rho, I_modes, pixel_scale, M_max=10, n_k=500):
    """Hankel transform via quasi-discrete Hankel transform (pyhank)."""
    from pyhank import HankelTransform

    k_max = min(0.5 / pixel_scale, 0.5 / (rho[1] - rho[0]))
    total_power = None

    for m in range(M_max + 1):
        I_m = I_modes[:, m]

        ht = HankelTransform(order=m, radial_grid=rho)
        # Resample I_m onto the QDHT grid (Bessel zeros)
        I_m_on_grid = np.interp(ht.r, rho, np.real(I_m)) \
                    + 1j * np.interp(ht.r, rho, np.imag(I_m))
        F_m = ht.qdht(I_m_on_grid)

        # pyhank kr is the radial wavevector; our k = kr / (2*pi)
        k_qdht = ht.kr / (2 * np.pi)

        # Interpolate onto a common k grid
        if total_power is None:
            k = np.linspace(1e-4, min(k_max, k_qdht.max() * 0.9), n_k)
            total_power = np.zeros(n_k)

        F_interp = np.interp(k, k_qdht, np.abs(F_m))

        if m == 0:
            total_power += F_interp**2
        else:
            total_power += 2 * F_interp**2

    return k, np.sqrt(total_power)


def hankel_visibility(image, alpha, beta, n_rho=500, n_phi=360,
                      M_max=10, n_k=500, method='qdht'):
    """Compute azimuthally averaged visibility via Hankel decomposition.

    Decomposes the image into azimuthal Fourier modes I_m(rho), then
    computes the m-th order Hankel transform for each mode.  The result
    is the RMS visibility:

        sqrt(<|V|^2>(k)) = 2*pi * sqrt( sum_m |Itilde_m(k)|^2 )

    Parameters
    ----------
    method : str
        'qdht' (default, pyhank quasi-discrete Hankel) or 'trapezoidal'.

    Returns (k_array, rms_visibility).
    """
    pixel_scale = alpha[1] - alpha[0]
    rho, I_modes = _decompose_polar(image, alpha, beta, n_rho, n_phi)

    if method == 'qdht':
        return _hankel_qdht(rho, I_modes, pixel_scale, M_max, n_k)
    else:
        return _hankel_trapezoidal(rho, I_modes, pixel_scale, M_max, n_k)


# ===================================================================
# I/O helpers
# ===================================================================

def _load_feature_images(data_dir='data'):
    """Load all per-feature image files from data/.

    Returns dict mapping feature name -> 2D array, plus alpha/beta grids.
    """
    images = {}
    alpha = beta = None

    for path in sorted(glob.glob(os.path.join(data_dir, 'image_*.npz'))):
        name = os.path.basename(path).replace('image_', '').replace('.npz', '')
        data = np.load(path)
        images[name] = data['image']
        if alpha is None:
            alpha = data['alpha']
            beta = data['beta']

    return images, alpha, beta


# ===================================================================
# Plotting
# ===================================================================

def _plot_visibility_2d(freq, vis_disk, vis_full, filename):
    """Two-panel 2D visibility amplitude maps."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    amp_disk = np.abs(vis_disk)
    amp_full = np.abs(vis_full)

    # Common colour scale
    vmax = max(amp_disk.max(), amp_full.max())
    vmin = vmax * 1e-4

    extent = [freq[0], freq[-1], freq[0], freq[-1]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.imshow(amp_disk, extent=extent, origin='lower',
               norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
               cmap='inferno', aspect='equal')
    ax1.set_title('Disk only')
    ax1.set_xlabel(r'$u\;[1/M]$')
    ax1.set_ylabel(r'$v\;[1/M]$')

    im2 = ax2.imshow(amp_full, extent=extent, origin='lower',
                     norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
                     cmap='inferno', aspect='equal')
    ax2.set_title('Disk + spot')
    ax2.set_xlabel(r'$u\;[1/M]$')

    fig.colorbar(im2, ax=[ax1, ax2], shrink=0.8, pad=0.02,
                 label=r'$|\tilde{V}(u,v)|$')

    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {filename}")


def _plot_visibility_profile(q_disk, avg_disk, q_full, avg_full, filename):
    """Azimuthally averaged visibility profiles."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    # Plot disk+spot first (solid) so the dashed disk-only is visible on top
    ax.semilogy(q_full, avg_full, 'r-', lw=1.5, label='Disk + spot')
    ax.semilogy(q_disk, avg_disk, 'b--', lw=1.5, label='Disk only')
    ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$')
    ax.set_ylabel(r'$\sqrt{\langle|V|^2\rangle}$')
    ax.legend()
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {filename}")


def _spot_visibility_analytic(k, r_min, r_obs):
    """Analytical visibility of the untruncated white hole spot.

    Hankel transform of the g^3 profile C^3 (A + B*rho^2)^{-3/2}:

    V(k) = 2*pi*C^3 / (B^{3/2} z) * exp(-2*pi*k*z)

    where A = 1/(2/r_min - 1), B = 1/r_min^2, C = (1 - 2/r_obs)^{-1/2},
    z = sqrt(A/B) = r_min / sqrt(2/r_min - 1).
    """
    A = 1.0 / (2.0 / r_min - 1.0)
    B = 1.0 / r_min**2
    C3 = (1.0 - 2.0 / r_obs)**-1.5
    z = np.sqrt(A / B)

    return 2 * np.pi * C3 / (B**1.5 * z) * np.exp(-2 * np.pi * k * z)


def _spot_visibility_quadrature(k, r_min, r_obs):
    """High-precision visibility of the truncated spot via adaptive quadrature.

    Computes V(k) = 2*pi * int_0^{b_c} g^3(rho) J_0(2*pi*k*rho) rho drho
    directly, without polar interpolation.
    """
    from scipy.integrate import quad
    from scipy.special import j0
    from compute_image import g_spot, BCRIT

    V = np.zeros_like(k)
    for i, kv in enumerate(k):
        def integrand(rho):
            g = float(g_spot(np.atleast_1d(rho), r_min, r_obs))
            return g**3 * j0(2 * np.pi * kv * rho) * rho
        V[i], _ = quad(integrand, 0, BCRIT, limit=2000)
    V *= 2 * np.pi
    return np.abs(V)


def _plot_per_feature_profile(feature_profiles, filename, config=None):
    """Per-feature azimuthally averaged visibility (disk, ring, spot).

    All curves solid (the small-scale oscillations render poorly with
    dashed/dotted styles); the analytical spot envelope is dashed.
    Only includes disk_n0, disk_n1, and spot (n >= 2 omitted).
    Overlays the analytical exponential envelope for the spot if config is provided.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    styles = {
        'disk_n0': ('C0', '-', r'Disk ($n=0$)'),
        'disk_n1': ('C1', '-', r'Photon ring ($n=1$)'),
        'spot':    ('C3', '-', 'WH spot'),
    }

    # the disk is drawn over the ring, the spot over both
    zorders = {'disk_n0': 3, 'disk_n1': 2, 'spot': 4}
    for name in ['disk_n0', 'disk_n1', 'spot']:
        if name not in feature_profiles:
            continue
        q, avg = feature_profiles[name]
        color, ls, label = styles[name]
        ax.semilogy(q, avg, color=color, ls=ls, lw=1.2, label=label,
                    zorder=zorders[name])

    # Overlay analytical spot visibility
    if config is not None and 'spot' in feature_profiles:
        physics = config.get('physics', {})
        r_min = float(physics.get('r_min', 1.0))
        from compute_image import image_observer_radius
        r_obs = image_observer_radius(config)
        q_spot = feature_profiles['spot'][0]
        V_an = _spot_visibility_analytic(q_spot, r_min, r_obs)
        ax.semilogy(q_spot, V_an, color='k', ls='--', lw=1.2, alpha=0.9,
                    label=r'Spot (analytical)', zorder=5)

    ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$')
    ax.set_ylabel(r'$\sqrt{\langle|V|^2\rangle}$')
    ax.set_ylim(1e-5, 1e2)

    # Physical baseline for M87* fiducials: 1/theta_g = c^2 r_0 / (GM)
    # = 54.0 Glambda per unit q [1/M]  (M = 6.5e9 Msun, r_0 = 16.8 Mpc).
    GLAMBDA_PER_INV_M_M87 = (16.8e3 * 3.086e16) / (1.477 * 6.5e9) * 1e-9  # ~54.0
    secax = ax.secondary_xaxis(
        'top',
        functions=(lambda a: a * GLAMBDA_PER_INV_M_M87,
                   lambda u: u / GLAMBDA_PER_INV_M_M87),
    )
    secax.set_xlabel(r'baseline $[\mathrm{G}\lambda]$', labelpad=8)
    secax.tick_params(length=3, width=0.5, direction='in')
    ax.legend(fontsize=13)
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved per-feature profile -> {filename}")


def _plot_disk_ring_profile(feature_profiles, filename):
    """Disk n=0 + n=1 comparison plot (no spot, for literature comparison).

    Individual contributions as dashed, cumulative as solid.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    styles = {
        'disk_n0': ('C0', '--', 1.2, r'Disk $n=0$'),
        'disk_n1': ('C1', ':', 1.5, r'Photon ring $n=1$'),
    }

    cumulative = None
    for name in ['disk_n0', 'disk_n1']:
        if name not in feature_profiles:
            continue
        q, avg = feature_profiles[name]
        color, ls, lw, label = styles[name]
        ax.semilogy(q, avg, color=color, ls=ls, lw=lw, label=label)

        if cumulative is None:
            cumulative = avg.copy()
        else:
            cumulative = cumulative + avg

    if cumulative is not None:
        ax.semilogy(q, cumulative, 'k-', lw=2, label=r'$n=0 + n=1$')

    ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$')
    ax.set_ylabel(r'$\sqrt{\langle|V|^2\rangle}$')
    ax.legend(fontsize=11)
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved disk/ring profile -> {filename}")


# ===================================================================
# Main
# ===================================================================

def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    from compute_image import (load_library, compute_observer_image,
                               image_observer_radius)

    vis_cfg = config['visibility']
    zero_pad = int(vis_cfg['zero_pad_factor'])
    refine = int(vis_cfg['lattice_refinement'])
    n_vis = int(vis_cfg['resolution'])
    q = np.linspace(1e-4, float(vis_cfg['q_max']), int(vis_cfg['n_q']))
    r_min = float(config['physics']['r_min'])
    r_obs = image_observer_radius(config)

    # ------------------------------------------------------------------
    # Per-feature visibility profiles
    # ------------------------------------------------------------------
    library = load_library('data/geodesic_library.npz')
    if abs(library['r_observer'] - r_obs) > 0.01:
        raise SystemExit("data/geodesic_library.npz was built for another "
                         "observer radius; run compute_image.py first")
    Alpha, _, big = compute_observer_image(library, config, resolution=n_vis)
    dx = Alpha[0, 1] - Alpha[0, 0]
    print(f"\nVisibility analysis")
    print(f"  {n_vis}x{n_vis}, pixel_scale={dx:.4f} M/px, zero_pad={zero_pad}, "
          f"refinement={refine}, Fourier step={1.0 / (zero_pad * refine * n_vis * dx):.4f}, "
          f"bin width={q[1] - q[0]:.4f}, Nyquist={0.5 / dx:.1f}, q <= {q[-1]:.2f}")

    feature_profiles = {}
    for name in ('disk_n0', 'disk_n1'):     # the direct image and the photon ring
        if big[name].max() == 0:
            continue
        rms = ring_averaged_visibility(big[name], dx, q, zero_pad, refine)
        feature_profiles[name] = (q, rms)
        print(f"    {name}: rms_vis max={np.nanmax(rms):.4e}")
    # Adaptive quadrature for the axisymmetric spot
    rms = _spot_visibility_quadrature(q, r_min, r_obs)
    feature_profiles['spot'] = (q, rms)
    print(f"    spot: rms_vis max={rms.max():.4e} (quadrature)")
    del big

    os.makedirs('figures', exist_ok=True)
    _plot_per_feature_profile(feature_profiles,
                              'figures/visibility_per_feature.png',
                              config=config)

    if not bool(vis_cfg['extra_figures']):
        return

    # ------------------------------------------------------------------
    # Extra figures (not used in the paper), from the stored images
    # ------------------------------------------------------------------
    blur_sigma = float(vis_cfg.get('gaussian_blur_sigma', 0))
    hankel_method = vis_cfg.get('hankel_method', 'qdht')
    images, alpha, beta = _load_feature_images()
    pixel_scale = alpha[1] - alpha[0]  # M per pixel
    N = len(alpha)

    _plot_disk_ring_profile(feature_profiles,
                            'figures/visibility_disk_ring.png')

    # Composite images (disk-only and disk+spot)
    disk_keys = [k for k in images if k.startswith('disk_')]
    image_disk = sum(images[k] for k in disk_keys)
    image_full = sum(images.values())

    freq, vis_disk = compute_visibility_2d(image_disk, pixel_scale, zero_pad)
    freq, vis_full = compute_visibility_2d(image_full, pixel_scale, zero_pad)

    if blur_sigma > 0:
        vis_disk = _apply_gaussian_blur(vis_disk, freq, blur_sigma,
                                        pixel_scale, zero_pad, N)
        vis_full = _apply_gaussian_blur(vis_full, freq, blur_sigma,
                                        pixel_scale, zero_pad, N)

    # 2D visibility maps
    _plot_visibility_2d(freq, vis_disk, vis_full,
                        'figures/visibility_2d.png')

    # Azimuthally averaged profiles (mode sum)
    k_disk, rms_disk = hankel_visibility(image_disk, alpha, beta,
                                         method=hankel_method)
    k_full, rms_full = hankel_visibility(image_full, alpha, beta,
                                         method=hankel_method)
    _plot_visibility_profile(k_disk, rms_disk, k_full, rms_full,
                             'figures/visibility_profile.png')


def _apply_gaussian_blur(vis, freq, sigma, pixel_scale, zero_pad, N):
    """Apply Gaussian blur in the Fourier domain."""
    U, V = np.meshgrid(freq, freq)
    kernel = np.exp(-2.0 * (np.pi * sigma / (zero_pad * N))**2
                    * (U**2 + V**2))
    return vis * kernel


if __name__ == '__main__':
    main()
