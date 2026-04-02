"""
Phase 5: Visibility Analysis (Figures 3 and 4)

Loads per-feature observer-sky images produced by compute_image.py,
computes 2D FFT visibility amplitudes, and produces:
  - Figure 3: Two-panel 2D visibility amplitude maps (disk-only vs disk+spot).
  - Figure 4: Azimuthally averaged visibility profiles (disk-only vs disk+spot).
  - Per-feature visibility comparison (disk_n0 vs disk_n1 vs spot).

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


def azimuthal_average(freq_grid, vis_2d, n_bins=200):
    """Azimuthally average |V(u,v)| in annular bins of q = sqrt(u²+v²).

    Returns (q_bins, vis_avg) where q_bins are bin centres.
    """
    U, V = np.meshgrid(freq_grid, freq_grid)
    Q = np.sqrt(U**2 + V**2)
    amp = np.abs(vis_2d)

    q_max = freq_grid.max()
    bin_edges = np.linspace(0, q_max, n_bins + 1)
    q_bins = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    vis_avg = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (Q >= bin_edges[i]) & (Q < bin_edges[i + 1])
        if np.any(mask):
            vis_avg[i] = np.mean(amp[mask])

    return q_bins, vis_avg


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
    """Figure 3: two-panel 2D visibility amplitude maps."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    amp_disk = np.abs(vis_disk)
    amp_full = np.abs(vis_full)

    # Common colour scale
    vmax = max(amp_disk.max(), amp_full.max())
    vmin = vmax * 1e-4

    extent = [freq[0], freq[-1], freq[0], freq[-1]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    im1 = ax1.imshow(amp_disk, extent=extent, origin='lower',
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

    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved Figure 3 -> {filename}")


def _plot_visibility_profile(q_disk, avg_disk, q_full, avg_full, filename):
    """Figure 4: azimuthally averaged visibility profiles."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    # Plot disk+spot first (solid) so the dashed disk-only is visible on top
    ax.semilogy(q_full, avg_full, 'r-', lw=1.5, label='Disk + spot')
    ax.semilogy(q_disk, avg_disk, 'b--', lw=1.5, label='Disk only')
    ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$')
    ax.set_ylabel(r'$|\tilde{V}|$')
    ax.legend()
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved Figure 4 -> {filename}")


def _plot_per_feature_profile(feature_profiles, filename):
    """Per-feature azimuthally averaged visibility (all features).

    Shows individual features as dashed/dotted and cumulative as solid.
    Only includes disk_n0, disk_n1, and spot (n >= 2 omitted).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    styles = {
        'disk_n0': ('C0', '--', r'Disk $n=0$'),
        'disk_n1': ('C1', ':', r'Photon ring $n=1$'),
        'spot':    ('C3', '-.', 'WH spot'),
    }

    cumulative = None
    for name in ['disk_n0', 'disk_n1', 'spot']:
        if name not in feature_profiles:
            continue
        q, avg = feature_profiles[name]
        color, ls, label = styles[name]
        ax.semilogy(q, avg, color=color, ls=ls, lw=1.2, label=label)

        if cumulative is None:
            cumulative = avg.copy()
        else:
            cumulative = cumulative + avg

    if cumulative is not None:
        ax.semilogy(q, cumulative, 'k-', lw=2, label='Total')

    ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$')
    ax.set_ylabel(r'$|\tilde{V}|$')
    ax.legend(fontsize=11)
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=150, bbox_inches='tight')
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
    ax.set_ylabel(r'$|\tilde{V}|$')
    ax.legend(fontsize=11)
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved disk/ring profile -> {filename}")


# ===================================================================
# Main
# ===================================================================

def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))

    vis_cfg = config.get('visibility', {})
    zero_pad = int(vis_cfg.get('zero_pad_factor', 2))
    blur_sigma = float(vis_cfg.get('gaussian_blur_sigma', 0))

    # ------------------------------------------------------------------
    # Load per-feature images
    # ------------------------------------------------------------------
    images, alpha, beta = _load_feature_images()
    pixel_scale = alpha[1] - alpha[0]  # M per pixel
    N = len(alpha)
    print(f"\nPhase 5: Visibility analysis")
    print(f"  {len(images)} features, {N}x{N}, "
          f"pixel_scale={pixel_scale:.4f} M/px, zero_pad={zero_pad}")

    # ------------------------------------------------------------------
    # 5.0: Per-feature FFT and azimuthal profiles
    # ------------------------------------------------------------------
    feature_profiles = {}
    for name, img in images.items():
        if img.max() == 0:
            continue
        freq, vis = compute_visibility_2d(img, pixel_scale, zero_pad)
        if blur_sigma > 0:
            vis = _apply_gaussian_blur(vis, freq, blur_sigma, pixel_scale,
                                       zero_pad, N)
        q, avg = azimuthal_average(freq, vis)
        feature_profiles[name] = (q, avg)
        print(f"    {name}: |V| max={np.abs(vis).max():.4e}")

    os.makedirs('figures', exist_ok=True)
    _plot_per_feature_profile(feature_profiles,
                              'figures/visibility_per_feature.png')
    _plot_disk_ring_profile(feature_profiles,
                            'figures/visibility_disk_ring.png')

    # ------------------------------------------------------------------
    # 5.2: Composite images (disk-only and disk+spot)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 5.3: Figure 3 — 2D visibility maps
    # ------------------------------------------------------------------
    _plot_visibility_2d(freq, vis_disk, vis_full,
                        'figures/visibility_2d.png')

    # ------------------------------------------------------------------
    # 5.4: Figure 4 — Azimuthally averaged profiles
    # ------------------------------------------------------------------
    q_disk, avg_disk = azimuthal_average(freq, vis_disk)
    q_full, avg_full = azimuthal_average(freq, vis_full)
    _plot_visibility_profile(q_disk, avg_disk, q_full, avg_full,
                             'figures/visibility_profile.png')


def _apply_gaussian_blur(vis, freq, sigma, pixel_scale, zero_pad, N):
    """Apply Gaussian blur in the Fourier domain (Eq. 5.1 of plan)."""
    U, V = np.meshgrid(freq, freq)
    kernel = np.exp(-2.0 * (np.pi * sigma / (zero_pad * N))**2
                    * (U**2 + V**2))
    return vis * kernel


if __name__ == '__main__':
    main()
