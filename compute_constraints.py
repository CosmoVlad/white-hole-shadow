"""
Iso-flux contours of the white hole spot in the (r_m, T) plane for fixed
M87* and Sgr A* source parameters.  This is the model-agnostic
constraints figure for Section 4.2 of Paper/white-hole.tex.

Treats the transparency-surface radius r_m (in units of M) and emission
temperature T at r_m as free parameters of a generic Planckian patch.
Plots iso-flux contours at three reference levels matched to current and
future instruments:

  ~ EHT    : 1 Jy        (M87* total compact flux at 230 GHz)
  ~ ngEHT  : 1 mJy       (photon-ring detection sensitivity, ground array)
  ~ BHEX   : 10 microJy  (long-baseline visibility sensitivity)

Numerical integration uses the full Planck function (no asymptotic
approximation), so the contours interpolate smoothly through the
Rayleigh-Jeans / Wien crossover.  Planck-star reference points
(T = T_P, r_m = 48^(1/6)(l_P/M)^(2/3)) are marked for each source.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import astropy.units as u
import astropy.constants as const

from helpers import load_config, apply_global_plot_settings


# ---------------------------------------------------------------------------
# Physical constants (SI)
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


def B_nu_planck(nu_Hz, T_K):
    """Full Planck spectrum, overflow-safe."""
    T = np.asarray(T_K, dtype=float)
    nu = np.asarray(nu_Hz, dtype=float)
    x = h_SI * nu / (kB_SI * np.maximum(T, 1e-30))
    return (2.0 * h_SI * nu**3 / c_SI**2) / np.expm1(np.clip(x, 1e-300, 700.0))


def F_nu_spot_general(r_m_over_M, T_K, M_len, D, nu, n_b=2000):
    """Spot flux in Jy for arbitrary (r_m/M, T) at fixed (M, D, nu)."""
    if r_m_over_M <= 0 or r_m_over_M >= 2:
        return 1e-50

    r_m = r_m_over_M * M_len
    b_c = 3.0 * SQRT3 * M_len

    log_b_min = np.log10(r_m) - 2.0
    log_b_max = np.log10(b_c)
    b_grid = np.logspace(log_b_min, log_b_max, n_b)

    A = 1.0 / (2.0 / r_m_over_M - 1.0)
    g_spot = 1.0 / np.sqrt(A + (b_grid / r_m) ** 2)

    nu_em = nu / np.maximum(g_spot, 1e-300)
    I_nu_obs = g_spot**3 * B_nu_planck(nu_em, T_K)

    integrand = I_nu_obs * 2.0 * np.pi * b_grid
    F = np.trapz(integrand, b_grid) / D**2
    return max(F * 1e26, 1e-50)


def compute_F_grid(M_solar, D_Mpc, nu_GHz, log_rm_arr, log_T_arr):
    M_len = G_SI * M_solar * Msun_SI / c_SI**2
    D_SI = D_Mpc * Mpc_SI
    nu_obs = nu_GHz * 1e9

    F_grid = np.zeros((len(log_T_arr), len(log_rm_arr)))
    for i, lT in enumerate(log_T_arr):
        for j, lr in enumerate(log_rm_arr):
            F_grid[i, j] = F_nu_spot_general(
                10**lr, 10**lT, M_len, D_SI, nu_obs
            )
    rm_planck_over_M = 48 ** (1 / 6) * (l_P_SI / M_len) ** (2 / 3)
    return F_grid, rm_planck_over_M


def loglog_line_angle(ax, slope=-1.0):
    """Display-space angle (degrees) of a line with the given log-log slope."""
    pt1 = ax.transData.transform([1e-15, 1e25])
    pt2 = ax.transData.transform([1e-14, 1e25 * 10.0**slope])
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    return float(np.degrees(np.arctan2(dy, dx)))


def plot_constraints(config):
    norm = config.get('physical_normalization', {})
    nu_GHz = float(norm.get('nu_obs_GHz', 230.0))

    # Sources
    M87  = {'M_solar': 6.5e9,   'D_Mpc': 16.8,     'label': r'M87$^\star$'}
    SgrA = {'M_solar': 4.15e6,  'D_Mpc': 8.178e-3, 'label': r'Sgr A$^\star$'}

    # Grid: r_m/M in (10^-35, ~2), T in (10^5, 10^33) K.
    log_rm_arr = np.linspace(-35, np.log10(1.9), 70)
    log_T_arr  = np.linspace(5, 33, 55)

    F_M87,  rm_planck_M87  = compute_F_grid(
        M87['M_solar'], M87['D_Mpc'], nu_GHz, log_rm_arr, log_T_arr
    )
    F_SgrA, rm_planck_SgrA = compute_F_grid(
        SgrA['M_solar'], SgrA['D_Mpc'], nu_GHz, log_rm_arr, log_T_arr
    )

    # Linear-value grids for use with log-scale axes.
    rm_arr = 10**log_rm_arr
    T_arr  = 10**log_T_arr

    fig, ax = plt.subplots(figsize=(8, 5))

    # Iso-flux contour levels, separated by three decades.
    levels_Jy = [1e-6, 1e-3, 1, 1e3]
    labels    = [r'1$\,\mu$Jy', r'1$\,$mJy', r'1$\,$Jy', r'1$\,$kJy']

    cs_M87 = ax.contour(rm_arr, T_arr, F_M87,
                        levels=levels_Jy,
                        colors='crimson', linewidths=2.0,
                        linestyles='solid')
    cs_SgrA = ax.contour(rm_arr, T_arr, F_SgrA,
                         levels=levels_Jy,
                         colors='steelblue', linewidths=2.0,
                         linestyles='dashed')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(rm_arr[0], rm_arr[-1])
    ax.set_ylim(T_arr[0], T_arr[-1])

    # Horizon reference line (no annotation text).
    ax.axvline(2.0, color='black', linestyle='--',
               linewidth=1.2, alpha=0.5)

    # Planck-star reference points: small filled stars in the source colour.
    for rm_planck, color in [
        (rm_planck_M87,  'crimson'),
        (rm_planck_SgrA, 'steelblue'),
    ]:
        ax.plot(rm_planck, T_P_SI, marker='*',
                markerfacecolor=color, markeredgecolor=color,
                ms=14, linestyle='None', zorder=10)

    # "Planck-star" annotation centred below the two markers, with curved
    # arrows pointing up to each.  Same "simple" arrowstyle as the Penrose
    # observer annotations, scaled down (mutation_scale = 1.5).  Both arrows
    # curve the same way (negative rad) for a hand-drawn look; lengths,
    # curvatures, and clearances are deliberately slightly asymmetric.
    label_pos = (10**-30.5, 10**28.0)
    ax.text(label_pos[0], label_pos[1], 'Planck-star',
            ha='center', va='center', fontsize=13, zorder=11)
    # Start points lifted slightly above the label and offset left/right.
    left_start  = (label_pos[0] * 10**-0.3, label_pos[1] * 10**+0.3)
    right_start = (label_pos[0] * 10**+0.3, label_pos[1] * 10**+0.45)
    arrowprops_common = dict(
        arrowstyle='simple,head_length=5,head_width=3,tail_width=0.3',
        facecolor='black', edgecolor='black',
        mutation_scale=1.5,
    )
    ax.annotate('', xy=(rm_planck_M87, T_P_SI), xytext=left_start,
                arrowprops=dict(arrowprops_common,
                                shrinkA=4, shrinkB=11,
                                connectionstyle='arc3,rad=+0.55'))
    ax.annotate('', xy=(rm_planck_SgrA, T_P_SI), xytext=right_start,
                arrowprops=dict(arrowprops_common,
                                shrinkA=4, shrinkB=9,
                                connectionstyle='arc3,rad=+0.35'))

    # Legend: contour linestyle only (Planck-star markers identified by the
    # in-plot annotation).
    legend_handles = [
        Line2D([0], [0], color='crimson',   lw=2.0, linestyle='solid',
               label=r"M87$^\star$"),
        Line2D([0], [0], color='steelblue', lw=2.0, linestyle='dashed',
               label=r"Sgr A$^\star$"),
    ]
    ax.legend(handles=legend_handles, loc='lower left')

    ax.set_xlabel(r'$r_m\;[M]$')
    ax.set_ylabel(r'$T\;[\mathrm{K}]$')

    ax.grid(True, which='major', linestyle=':', linewidth=1.0)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)

    # Inline contour labels on both M87 and Sgr A* lines, placed manually so
    # that consecutive labels are perpendicular projections of each other
    # (shift by 1.5 decades in both log r_m and log T per 3-decade flux step,
    # exact in the RJ regime where the iso-flux contours satisfy
    # T*r_m = const).  A white bounding box masks the part of either contour
    # passing under the label, leaving a clean visual break in both lines.
    fig.canvas.draw()
    line_angle = loglog_line_angle(ax, slope=-1.0)

    # Anchor: 1 kJy M87 contour at (log_rm, log_T) = (-10, 23.74).  Per
    # step, shift right and down by (+1.5, -4.5) so each label sits on the
    # next lower-flux contour and the labels visually walk down the figure
    # (lower T, higher r_m) along the contour direction.
    log_rm0, log_T0 = -10.0, 23.74
    label_positions = [
        (log_rm0 + 4.5, log_T0 - 13.5),  # 1 uJy
        (log_rm0 + 3.0, log_T0 -  9.0),  # 1 mJy
        (log_rm0 + 1.5, log_T0 -  4.5),  # 1 Jy
        (log_rm0,        log_T0),          # 1 kJy
    ]
    for (log_rm, log_T), label_text in zip(label_positions, labels):
        ax.text(10**log_rm, 10**log_T, label_text,
                ha='center', va='center', color='crimson',
                rotation=line_angle, rotation_mode='anchor', fontsize=14,
                bbox=dict(facecolor='white', edgecolor='none',
                          alpha=1.0, pad=3))

    out_dir = 'figures'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'constraints_rm_T_{int(nu_GHz)}GHz.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')

    # Diagnostic
    M_len_M87 = G_SI * M87['M_solar'] * Msun_SI / c_SI**2
    D_M87_SI = M87['D_Mpc'] * Mpc_SI
    M_len_SgrA = G_SI * SgrA['M_solar'] * Msun_SI / c_SI**2
    D_SgrA_SI = SgrA['D_Mpc'] * Mpc_SI
    nu = nu_GHz * 1e9
    F_pl_M87 = F_nu_spot_general(
        rm_planck_M87, T_P_SI, M_len_M87, D_M87_SI, nu
    )
    F_pl_SgrA = F_nu_spot_general(
        rm_planck_SgrA, T_P_SI, M_len_SgrA, D_SgrA_SI, nu
    )
    print()
    print(f'  Planck-star spot fluxes at {nu_GHz:.1f} GHz:')
    print(f'    M87*:   {F_pl_M87:.3e} Jy')
    print(f'    Sgr A*: {F_pl_SgrA:.3e} Jy')


def main():
    config = load_config()
    apply_global_plot_settings(config.get('plot_settings', {}))
    plot_constraints(config)


if __name__ == '__main__':
    main()
