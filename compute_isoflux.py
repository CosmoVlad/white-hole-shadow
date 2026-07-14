"""
Iso-flux contours at 230 GHz in the (M_9, D) plane for the RIAF disk and
the white hole Planckian spot.  Produces the physical-normalization figure
for Section 4.2 of Paper/white-hole.tex.

Underlying physics — RIAF synchrotron (Rayleigh--Jeans) and Planckian spot
with Wien truncation — is documented in Eqs. F_RIAF, F_spot_integral,
F_spot_RJ, F_spot_Wien.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as const

from helpers import load_config, apply_global_plot_settings
from planck_integrals import planck_xdx_integral


# ---------------------------------------------------------------------------
# Physical constants (SI floats, via astropy)
# ---------------------------------------------------------------------------

G_SI    = const.G.si.value
c_SI    = const.c.si.value
h_SI    = const.h.si.value
hbar_SI = const.hbar.si.value
kB_SI   = const.k_B.si.value
Msun_SI = const.M_sun.si.value
Mpc_SI  = (1.0 * u.Mpc).to(u.m).value

l_P_SI  = np.sqrt(hbar_SI * G_SI / c_SI**3)
T_P_SI  = np.sqrt(hbar_SI * c_SI**5 / G_SI) / kB_SI

SQRT3 = np.sqrt(3.0)


# ---------------------------------------------------------------------------
# Flux formulas (SI, W/m^2/Hz)
# ---------------------------------------------------------------------------

def F_nu_RIAF_SI(M9, T_e, c_R, nu, D):
    """RIAF synchrotron flux in the Rayleigh-Jeans limit (Eq. F_RIAF)."""
    M_kg = M9 * 1e9 * Msun_SI
    M_len = G_SI * M_kg / c_SI**2
    R_s = c_R * M_len
    B_RJ = 2.0 * kB_SI * T_e * nu**2 / c_SI**2
    return B_RJ * np.pi * R_s**2 / D**2


def F_nu_spot_SI(M9, nu, D):
    """
    White hole Planckian spot flux at the Planck-star radius r_m, observed
    from infinity.  Dimensionless reduction (see Eq. F_spot_integral and
    planck_integrals.planck_xdx_integral): the integrand g^3 B_nu(nu/g, T)
    b db becomes (2 h nu^3 / c^2) (r_m^2 / alpha^2) x / (exp(x) - 1) dx
    after change of variable to x = h nu / (g k_B T).
    """
    M_kg = M9 * 1e9 * Msun_SI
    M_len = G_SI * M_kg / c_SI**2
    r_min = (48.0 ** (1.0 / 6.0)) * (M_len ** (1.0 / 3.0)) * (l_P_SI ** (2.0 / 3.0))
    b_c = 3.0 * SQRT3 * M_len

    A = 1.0 / (2.0 * M_len / r_min - 1.0)
    alpha = h_SI * nu / (kB_SI * T_P_SI)
    x0 = alpha * np.sqrt(A)
    xc = alpha * np.sqrt(A + (b_c / r_min) ** 2)

    integral = planck_xdx_integral(x0, xc)
    prefactor = 4.0 * np.pi * nu * kB_SI**2 * T_P_SI**2 * r_min**2 / (h_SI * c_SI**2 * D**2)
    return prefactor * integral


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_isoflux(config):
    norm = config.get('physical_normalization', {})
    T_e    = float(norm.get('T_e_K',      5.0e10))
    c_R    = float(norm.get('c_R',        3.0))
    nu_GHz = float(norm.get('nu_obs_GHz', 230.0))
    nu_obs = (nu_GHz * u.GHz).to(u.Hz).value

    M9_arr = np.logspace(-4.5, 2.0, 400)
    M_arr  = M9_arr * 1e9  # mass in solar units for plotting

    F0_RIAF_Jy     = F_nu_RIAF_SI(1.0, T_e, c_R, nu_obs, Mpc_SI) * 1e26
    F_spot_1Mpc_Jy = np.array(
        [F_nu_spot_SI(m, nu_obs, Mpc_SI) for m in M9_arr]
    ) * 1e26

    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    xlim = (1e5, 1e11)   # mass in solar units
    ylim = (1e-4, 1e4)

    # RIAF iso-flux contours: D = M9 * sqrt(F0 / F), plotted vs M in M_sun
    riaf_levels = [1e-3, 1e0, 1e3]
    riaf_names  = [r'1$\,$mJy', r'1$\,$Jy', r'1$\,$kJy']
    riaf_styles = ['-.', '--', '-']
    riaf_lbl_M  = [3e6, 3e7, 3e8]  # M in M_sun
    for F_lev, name, ls, m_lbl in zip(riaf_levels, riaf_names, riaf_styles, riaf_lbl_M):
        D_line = M9_arr * np.sqrt(F0_RIAF_Jy / F_lev)
        mask = (D_line >= ylim[0]) & (D_line <= ylim[1])
        if np.any(mask):
            ax.loglog(M_arr[mask], D_line[mask],
                      color='steelblue', lw=1.8, ls=ls)
            D_at_lbl = (m_lbl / 1e9) * np.sqrt(F0_RIAF_Jy / F_lev)
            if ylim[0] <= D_at_lbl <= ylim[1]:
                ax.text(m_lbl, D_at_lbl * 1.4, name, color='steelblue',
                        fontsize=14, rotation=42, ha='center', va='bottom',
                        fontweight='bold',
                        bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))

    # Spot iso-flux contours: D = sqrt(F_spot(M9, 1Mpc) / F)
    spot_levels = [1e-12, 1e-9, 1e-6]
    spot_names  = [r'1$\,$pJy', r'1$\,$nJy', r'1$\,\mu$Jy']
    spot_styles = ['-.', '--', '-']
    spot_lbl_M  = [3e9, 3e10, 3e10]  # M in M_sun
    for F_lev, name, ls, m_lbl in zip(spot_levels, spot_names, spot_styles, spot_lbl_M):
        D_line = np.sqrt(np.maximum(F_spot_1Mpc_Jy, 0.0) / F_lev)
        mask = ((D_line >= ylim[0]) & (D_line <= ylim[1])
                & (M_arr >= xlim[0]) & (M_arr <= xlim[1]))
        if np.any(mask):
            ax.loglog(M_arr[mask], D_line[mask],
                      color='crimson', lw=1.8, ls=ls)
            idx = np.argmin(np.abs(np.log10(M_arr) - np.log10(m_lbl)))
            D_at_lbl = D_line[idx]
            if ylim[0] <= D_at_lbl <= ylim[1] and xlim[0] <= m_lbl <= xlim[1]:
                ax.text(m_lbl, D_at_lbl * 1.4, name, color='crimson',
                        fontsize=14, rotation=15, ha='center', va='bottom',
                        fontweight='bold',
                        bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))

    # Component legend.  Each handle is a stack of the three line styles in
    # the source colour (custom handler).
    # Display T_e in energy units (k_B = 1 convention).  Round to MeV.
    T_e_MeV = T_e * kB_SI / (const.e.si.value * 1e6)  # K -> MeV
    riaf_label = rf'RIAF ($T_e \approx {T_e_MeV:.0f}\,$MeV)'

    class _StackedLines:
        def __init__(self, color, linestyles, linewidth=1.6):
            self.color = color
            self.linestyles = linestyles
            self.linewidth = linewidth

    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D as _L2D

    class _StackedHandler(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            n = len(orig_handle.linestyles)
            return [
                _L2D([-xdescent, width - xdescent],
                     [height * (i + 0.5) / n - ydescent] * 2,
                     linestyle=ls, color=orig_handle.color,
                     linewidth=orig_handle.linewidth, transform=trans)
                for i, ls in enumerate(orig_handle.linestyles)
            ]

    riaf_handle = _StackedLines('steelblue', riaf_styles)
    spot_handle = _StackedLines('crimson',   spot_styles)
    ax.legend(
        [riaf_handle, spot_handle],
        [riaf_label, 'White hole spot'],
        handler_map={
            _StackedLines: _StackedHandler(),
        },
        loc='upper left', frameon=True, handlelength=2.6, handleheight=2.2,
    )

    # Targets (M in M_sun, D in Mpc)
    targets = [
        ( 6.5e9,    16.9,     r'M87$^\star$',                (12,   8)),
        ( 4.15e6,   8.178e-3, r'Sgr A$^\star$ (8.2 kpc)',     (12, -10)),
    ]
    for M_t, D_pos, label, xy_off in targets:
        ax.plot(M_t, D_pos, '*', color='gold', ms=22, mec='k', mew=1.0, zorder=10)
        ax.annotate(label, (M_t, D_pos), xytext=xy_off,
                    textcoords='offset points', fontsize=14, fontweight='bold')

    ax.set_xlabel(r'$M\;[M_\odot]$')
    ax.set_ylabel(r'$r_0$ [Mpc]')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.grid(True, which='major', linestyle=':', linewidth=1.0)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=4, width=0.6, which='major',
                   direction='in', pad=6)
    ax.tick_params('both', length=2, width=0.4, which='minor',
                   direction='in')

    fig.tight_layout()
    out_dir = 'figures'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'flux_isoflux_{int(nu_GHz)}GHz.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')

    # Diagnostic numbers for the paper's M87* and Sgr A* claims
    print()
    print(f'  nu = {nu_GHz:.1f} GHz,  T_e = {T_e:.2e} K,  c_R = {c_R}')
    print()
    for M_t, D_pos, label, _ in targets:
        M9 = M_t / 1e9
        D_m = D_pos * Mpc_SI
        F_R = F_nu_RIAF_SI(M9, T_e, c_R, nu_obs, D_m) * 1e26
        F_S = F_nu_spot_SI(M9, nu_obs, D_m) * 1e26
        clean = label.replace(r'$^\star$', '*').split('(')[0].strip()
        print(f'  {clean:<8s} (M={M_t:.3g} M_sun, D={D_pos:.3g} Mpc):')
        print(f'      F_RIAF = {F_R:.3e} Jy')
        print(f'      F_spot = {F_S:.3e} Jy')
        print(f'      Ratio  = {F_S/F_R:.3e}')


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))
    plot_isoflux(config)


if __name__ == '__main__':
    main()
