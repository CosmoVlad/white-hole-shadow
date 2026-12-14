"""
Convergence of the FFT visibilities with the image size

For the disk (n = 0), the photon ring (n = 1) and the white-hole spot, the
image is rendered at several resolutions N and transformed exactly as in
compute_visibility.py.  The profiles sqrt(<|V|^2>)(q), averaged over a
sliding window in q, are shown relative to the largest N.  For the spot,
the adaptive quadrature of the radial profile is shown in the same way.
For the photon ring, an independent curve is added: the leading order of the
focal expansion (Niewiński & Johnson 2026) of the azimuthal modes of the ring,
sampled directly in polar image coordinates.  The profiles are stored in
data/visibility_convergence.npz and reused while the settings stay the same.
Produces figures/visibility_convergence.png.

Usage:
    python compute_visibility_convergence.py
"""

import os

import numpy as np
from scipy.special import jv, jvp

from compute_image import (load_library, compute_observer_image,
                           image_observer_radius, build_r_interpolator, g_disk)
from compute_visibility import (ring_averaged_visibility,
                                _spot_visibility_quadrature)
from helpers import apply_global_plot_settings, load_config

FEATURES = (('disk_n0', 'Disk'),
            ('disk_n1', 'Photon ring'),
            ('spot', 'WH spot'))


def windowed_level(q, profile, width):
    """rms of the profile in a sliding window of the given width in q."""
    out = np.full(q.size, np.nan)
    half = 0.5 * width
    for i, centre in enumerate(q):
        if centre - q[0] < half or q[-1] - centre < half:
            continue
        sel = np.abs(q - centre) <= half
        out[i] = np.sqrt(np.nanmean(profile[sel] ** 2))
    return out


def ring_polar_intensity(library, config, b, n_psi):
    """Intensity of the n = 1 ring on a polar grid (b, psi) of the image plane.

    The same recipe as for a pixel of the image, evaluated at the nodes of
    the polar grid.  Points covered by the direct image are dark, because
    the disk is opaque.
    """
    physics = config['physics']
    r_obs = image_observer_radius(config)
    iota = np.radians(float(physics['inclination_deg']))
    r_in, r_out = float(physics['r_in']), float(physics['r_out'])
    r_interp = build_r_interpolator(library, 5)
    psi = 2.0 * np.pi * np.arange(n_psi) / n_psi
    B, PSI = np.meshgrid(b, psi, indexing='ij')
    Phi_0 = np.arctan2(-1.0 / np.tan(iota), np.cos(PSI))
    Phi_0 = np.where(Phi_0 < 0, Phi_0 + np.pi, Phi_0)

    def emission_radius(order):
        pts = np.column_stack([B.ravel(), (Phi_0 + order * np.pi).ravel()])
        r_e = r_interp(pts).reshape(B.shape)
        return r_e, np.isfinite(r_e) & (r_e >= r_in) & (r_e <= r_out)

    r_e, hit = emission_radius(1)
    _, hit_direct = emission_radius(0)
    hit &= ~hit_direct
    intensity = np.zeros(B.shape)
    b_phi = B * np.sin(PSI) * np.sin(iota)
    intensity[hit] = g_disk(r_e[hit], b_phi[hit], r_obs) ** 3
    return intensity


def focal_expansion_profile(b, intensity, q, m_max):
    """sqrt(<|V|^2>)(q) of a ringlike image from the leading-order focal expansion.

    For each azimuthal mode g_m(b) of the intensity, the Hankel transform
    int g_m(b) J_m(2 pi b q) b db is approximated by

        C_m(q) J_m(z) + S_m(q) J_m'(z),   z = 2 pi a q,
        C_m, S_m = int b g_m(b) {cos, sin}[2 pi q (b - a)] db,

    with a the flux-weighted mean radius of the image.  The modes are then
    summed as in the exact identity <|V|^2> = (2 pi)^2 sum_m |.|^2.

    Reference: Niewiński & Johnson (2026), arXiv:2604.05199,
    https://arxiv.org/abs/2604.05199
    """
    modes = (np.fft.fft(intensity, axis=1) / intensity.shape[1])[:, :m_max + 1]
    weight = np.gradient(b) * b
    weight[0] *= 0.5
    weight[-1] *= 0.5
    flux_weight = np.abs(modes[:, 0]) * b
    a = np.sum(flux_weight * b) / np.sum(flux_weight)
    phase = 2.0 * np.pi * np.outer(q, b - a)
    cos, sin = np.cos(phase), np.sin(phase)
    z = 2.0 * np.pi * a * q
    power = np.zeros(q.size)
    for m in range(m_max + 1):
        h = modes[:, m] * weight
        term = (cos @ h) * jv(m, z) + (sin @ h) * jvp(m, z)
        power += (1.0 if m == 0 else 2.0) * np.abs(term) ** 2
    return 2.0 * np.pi * np.sqrt(power)


def compute_profiles(config):
    """Profiles of the three features for every resolution of the config."""
    vis_cfg = config['visibility']
    conv_cfg = config['visibility_convergence']
    zero_pad = int(vis_cfg['zero_pad_factor'])
    refine = int(vis_cfg['lattice_refinement'])
    q = np.linspace(1e-4, float(vis_cfg['q_max']), int(vis_cfg['n_q']))
    resolutions = [int(n) for n in conv_cfg['resolutions']]

    library = load_library('data/geodesic_library.npz')
    r_obs = image_observer_radius(config)
    if abs(library['r_observer'] - r_obs) > 0.01:
        raise SystemExit("data/geodesic_library.npz was built for another "
                         "observer radius; run compute_image.py first")

    profiles = {}
    for n_pix in resolutions:
        Alpha, _, images = compute_observer_image(library, config,
                                                  resolution=n_pix)
        dx = Alpha[0, 1] - Alpha[0, 0]
        for name, _ in FEATURES:
            profiles[(name, n_pix)] = ring_averaged_visibility(
                images[name], dx, q, zero_pad, refine)
        del images
        print(f"  N = {n_pix} done")
    r_min = float(config['physics']['r_min'])
    profiles[('spot', 'quadrature')] = _spot_visibility_quadrature(q, r_min, r_obs)

    focal = conv_cfg['focal_expansion']
    b = np.arange(float(focal['b_min']), float(focal['b_max']), float(focal['b_step']))
    ring = ring_polar_intensity(library, config, b, int(focal['n_psi']))
    profiles[('disk_n1', 'focal')] = focal_expansion_profile(
        b, ring, q, int(focal['m_max']))
    print("  focal expansion of the ring done")
    return q, resolutions, profiles


def load_or_compute_profiles(config, path='data/visibility_convergence.npz'):
    """Reuse the stored profiles if they were made with the same settings."""
    vis_cfg = config['visibility']
    settings = np.array([float(vis_cfg['q_max']), int(vis_cfg['n_q']),
                         int(vis_cfg['zero_pad_factor']),
                         int(vis_cfg['lattice_refinement']),
                         image_observer_radius(config),
                         float(config['physics']['r_min']),
                         float(config['physics']['r_out'])]
                        + [int(n) for n in config['visibility_convergence']['resolutions']]
                        + [float(config['visibility_convergence']['focal_expansion'][k])
                           for k in ('b_min', 'b_max', 'b_step', 'n_psi', 'm_max')])
    if os.path.exists(path):
        data = np.load(path)
        if (data['settings'].shape == settings.shape and np.allclose(data['settings'], settings)
                and 'ring_focal' in data.files):
            print(f"  Loading stored profiles from {path}")
            resolutions = [int(n) for n in data['resolutions']]
            profiles = {('spot', 'quadrature'): data['spot_quadrature'],
                        ('disk_n1', 'focal'): data['ring_focal']}
            for name, _ in FEATURES:
                for n_pix in resolutions:
                    profiles[(name, n_pix)] = data[f'{name}_N{n_pix}']
            return data['q'], resolutions, profiles
    q, resolutions, profiles = compute_profiles(config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, settings=settings, q=q, resolutions=np.array(resolutions),
        spot_quadrature=profiles[('spot', 'quadrature')],
        ring_focal=profiles[('disk_n1', 'focal')],
        **{f'{name}_N{n_pix}': profiles[(name, n_pix)]
           for name, _ in FEATURES for n_pix in resolutions})
    return q, resolutions, profiles


def plot_convergence(q, resolutions, profiles, width, filename, extra=None):
    """extra: optional {feature: (label, profile on q, plot kwargs)} drawn in the same way."""
    import matplotlib.pyplot as plt

    label_size, legend_size = 20, 15      # sized for a full-width figure
    # the legend sits right under the annotation in the top left corner
    legend_kw = dict(fontsize=legend_size, loc='upper left',
                     bbox_to_anchor=(0.0, 0.86), handlelength=1.4,
                     borderpad=0.35, labelspacing=0.3, handletextpad=0.5)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True,
                             gridspec_kw=dict(wspace=0.07))
    colors = ['C3', 'C1', 'C2', 'C4']
    n_ref = resolutions[-1]
    for ax, (name, title) in zip(axes, FEATURES):
        reference = windowed_level(q, profiles[(name, n_ref)], width)
        for n_pix, color in zip(resolutions[:-1], colors):
            ratio = windowed_level(q, profiles[(name, n_pix)], width) / reference
            ax.plot(q, ratio, color=color, lw=1.6, label=rf'$N={n_pix}$')
        ax.axhline(1.0, color='k', ls='--', lw=1.4, label=rf'$N={n_ref}$')
        if extra and name in extra:
            label, profile, kwargs = extra[name]
            ax.plot(q, windowed_level(q, profile, width) / reference, label=label, **kwargs)
        if name == 'spot':
            quad = windowed_level(q, profiles[('spot', 'quadrature')], width)
            line, = ax.plot(q, quad / reference, color='C0', ls='-', lw=1.6)
            ax.legend([line], ['quadrature'], **legend_kw)
        if (name, 'focal') in profiles:
            focal = windowed_level(q, profiles[(name, 'focal')], width)
            line, = ax.plot(q, focal / reference, color='C2', ls='-', lw=1.6)
            ax.legend([line], ['focal expansion'], **legend_kw)
        ax.text(0.05, 0.94, rf'\underline{{{title}}}', transform=ax.transAxes,
                ha='left', va='top', fontsize=legend_size)
        ax.set_xlabel(r'$q\;[1/M]$', fontsize=label_size)
        ax.set_xlim(0, q[-1])
        ax.set_ylim(0.9, 1.6)
        ax.set_xticks(np.arange(0, 11, 2))
        ax.grid(True, which='major', linestyle=':', linewidth='1.')
        ax.xaxis.set_ticks_position('both')
        ax.yaxis.set_ticks_position('both')
        ax.tick_params('both', length=3, width=0.5, which='both',
                       direction='in', pad=8, labelsize=label_size)
    axes[0].legend(**legend_kw)
    axes[0].set_ylabel(r'$\sqrt{\langle|V|^2\rangle}$ / reference', fontsize=label_size)
    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {filename}")


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))
    width = float(config['visibility_convergence']['window'])

    print("Convergence of the FFT visibilities with the image size")
    q, resolutions, profiles = load_or_compute_profiles(config)

    n_ref = resolutions[-1]
    for name, _ in FEATURES:
        reference = windowed_level(q, profiles[(name, n_ref)], width)
        shown = [(f"N = {n}", profiles[(name, n)]) for n in resolutions[:-1]]
        if name == 'spot':
            shown.append(('quadrature', profiles[('spot', 'quadrature')]))
        for label, profile in shown:
            ratio = windowed_level(q, profile, width) / reference
            parts = []
            for q_hi in (3.0, 6.0, 10.5):
                sel = np.isfinite(ratio) & (q <= q_hi)
                parts.append(f"q <= {q_hi:g}: {np.abs(ratio[sel] - 1).max():.1%}")
            print(f"    {name}, {label}: largest |ratio - 1| for " + ', '.join(parts))

    os.makedirs('figures', exist_ok=True)
    plot_convergence(q, resolutions, profiles, width,
                     'figures/visibility_convergence.png')


if __name__ == '__main__':
    main()
