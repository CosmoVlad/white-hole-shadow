"""Visibility of a black-body WH spot.

Two panels in the style of the per-feature visibility figure.  For several values of
ξ_0 = z/b_eff, with b_eff = r_m T/(hν), and for the flat spectrum, the solid colored curve
is the transform of the profile truncated at b_c (quadrature).  For the black body, the black dashed curve
is the profile extended to infinity, given by the series
    V(q) ∝ Σ_n (n/b_eff) (1 + z ρ_n) e^{-z ρ_n} / ρ_n^3,  ρ_n = sqrt((2πq)^2 + n^2/b_eff^2).
z = r_m / sqrt(2/r_m - 1).
"""
import os
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt
from helpers import load_config, apply_global_plot_settings

BCRIT = 3 * np.sqrt(3)


def planck_spot_visibility(q, z, b_eff, n_terms):
    """Series for the black-body spot visibility, without the physical prefactor."""
    n = np.arange(1, n_terms + 1)[:, None]
    rho = np.sqrt((2 * np.pi * q[None, :]) ** 2 + (n / b_eff) ** 2)
    return np.sum((n / b_eff) * (1 + z * rho) * np.exp(-z * rho) / rho ** 3, axis=0)


@lru_cache(maxsize=None)
def _gauss_legendre(n_nodes):
    return np.polynomial.legendre.leggauss(n_nodes)


def truncated_visibility(q, profile, n_nodes):
    """Direct Hankel transform of a radial profile truncated at b_c (Gauss-Legendre quadrature).

    A fixed-node rule is used because adaptive quadrature loses the narrow Wien core at long baselines.
    """
    from scipy.special import j0
    x, w = _gauss_legendre(n_nodes)
    b = 0.5 * BCRIT * (x + 1)
    return j0(2 * np.pi * q[:, None] * b[None, :]) @ (0.5 * BCRIT * w * b * profile(b))


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))
    r_min = float(config['physics']['r_min'])
    pv = config['planck_visibility']
    z = r_min / np.sqrt(2 / r_min - 1)
    q = np.linspace(0, float(pv['q_max']), int(pv['n_q']))

    # Each black-body case is a pair: the profile truncated at b_c (solid, colored) and the
    # profile extended to infinity (black dashed), both in units of the zero-baseline value
    # of the truncated profile.  The flat spectrum (red, drawn on top) is the reference and
    # is shown truncated only.
    n_nodes = int(pv['n_quad'])
    flat_trunc = truncated_visibility(q, lambda b: (b * b + z * z) ** -1.5, n_nodes)

    panels = pv['xi0_panels']
    label_size, ytick_size, legend_size, title_size = 22, 24, 19, 21      # sized for a full-width figure
    colors = iter(pv['colors'])
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 5), sharey=True)
    GLAMBDA_PER_INV_M_M87 = (16.8e3 * 3.086e16) / (1.477 * 6.5e9) * 1e-9  # ~54.0
    for ax, xi0_values, title in zip(axes, panels, pv['panel_titles']):
        ax.semilogy(q, np.abs(flat_trunc) / flat_trunc[0], color='C3', lw=1.2, zorder=5,
                    label='Flat spectrum')
        for xi0 in xi0_values:
            b_eff = z / float(xi0)
            Vt = truncated_visibility(q, lambda b: 1 / np.expm1(np.sqrt(b * b + z * z) / b_eff), n_nodes)
            V = planck_spot_visibility(q, z, b_eff, int(pv['n_terms']))
            ax.semilogy(q, np.abs(Vt) / Vt[0], color=next(colors), lw=1.2,
                        label=rf'$\xi_0 = {xi0:g}$')
            ax.semilogy(q, V / Vt[0], 'k--', lw=1.2, alpha=0.9)
            print(f'xi_0 = {xi0:g} (b_eff = {b_eff:.3g}): V_ext(0)/V_trunc(0) = {V[0] / Vt[0]:.3f}')
        ax.plot([], [], 'k--', lw=1.2, label=r'$V_{\infty}$')

        ax.text(0.05, 0.94, rf'\underline{{{title}}}', transform=ax.transAxes,
                ha='left', va='top', fontsize=title_size)
        ax.set_xlabel(r'$q = \sqrt{u^2+v^2}\;[1/M]$', fontsize=label_size, labelpad=8)
        ax.set_xlim(0, float(pv['q_max']))
        ax.set_ylim(*[float(y) for y in pv['y_lim']])
        secax = ax.secondary_xaxis(
            'top', functions=(lambda a: a * GLAMBDA_PER_INV_M_M87,
                              lambda u: u / GLAMBDA_PER_INV_M_M87))
        secax.set_xlabel(r'baseline $[\mathrm{G}\lambda]$', fontsize=label_size, labelpad=12)
        secax.tick_params(length=3, width=0.5, direction='in', labelsize=label_size)
        ax.legend(fontsize=legend_size, loc='upper right', handlelength=1.4,
                  borderpad=0.35, labelspacing=0.3, handletextpad=0.5)
        ax.grid(True, which='major', ls=':', lw=0.5)
        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('both')
        ax.tick_params('both', length=3, width=0.5, which='both', direction='in', pad=10,
                       labelsize=label_size)
        ax.tick_params('y', labelsize=ytick_size)   # powers of ten read smaller than plain numbers
    axes[0].set_ylabel(r'$|V(q)|/V(0)$', fontsize=label_size, labelpad=10)
    fig.subplots_adjust(wspace=0.1)
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/visibility_planck_spot.png', dpi=200, bbox_inches='tight')
    print(f'z = {z:.4f}; saved figures/visibility_planck_spot.png')


if __name__ == '__main__':
    main()
