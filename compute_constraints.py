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
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
import astropy.units as u
import astropy.constants as const

from helpers import load_config, apply_global_plot_settings
from planck_integrals import planck_xdx_integral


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
EV_PER_K = const.k_B.to('eV/K').value     # 8.617e-5 eV/K
T_P_eV   = T_P_SI * EV_PER_K              # ~1.22e28 eV
SQRT3 = np.sqrt(3.0)


def F_nu_spot_general(r_m_over_M, T_K, M_len, D, nu):
    """
    Spot flux in Jy for arbitrary (r_m/M, T) at fixed (M, D, nu).

    Uses the dimensionless reduction
        F_nu = (4 pi nu kB^2 T^2 r_m^2) / (h c^2 D^2)
               * int_{x_0}^{x_c} x / (exp(x) - 1) dx,
    with x = h nu / (g k_B T),  alpha = h nu / (k_B T),
        x_0 = alpha sqrt(A),  x_c = alpha sqrt(A + (b_c/r_m)^2),
        A = 1 / (2/r_m - 1).
    The integral is evaluated by Taylor-root + Wien-tail (planck_integrals).
    """
    if r_m_over_M <= 0 or r_m_over_M >= 2:
        return 1e-50

    r_m = r_m_over_M * M_len
    b_c = 3.0 * SQRT3 * M_len

    A = 1.0 / (2.0 / r_m_over_M - 1.0)
    alpha = h_SI * nu / (kB_SI * max(T_K, 1e-30))
    x0 = alpha * np.sqrt(A)
    xc = alpha * np.sqrt(A + (b_c / r_m) ** 2)

    integral = planck_xdx_integral(x0, xc)
    prefactor = 4.0 * np.pi * nu * kB_SI**2 * T_K**2 * r_m**2 / (h_SI * c_SI**2 * D**2)
    F = prefactor * integral
    return max(F * 1e26, 1e-50)


def compute_F_grid(M_solar, D_Mpc, nu_GHz, log_rm_arr, log_E_arr):
    """T-axis is in eV; convert to K when calling F_nu_spot_general."""
    M_len = G_SI * M_solar * Msun_SI / c_SI**2
    D_SI = D_Mpc * Mpc_SI
    nu_obs = nu_GHz * 1e9

    F_grid = np.zeros((len(log_E_arr), len(log_rm_arr)))
    for i, lE in enumerate(log_E_arr):
        T_K = (10 ** lE) / EV_PER_K
        for j, lr in enumerate(log_rm_arr):
            F_grid[i, j] = F_nu_spot_general(
                10**lr, T_K, M_len, D_SI, nu_obs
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

    # Non-uniform r_m grid:
    #   bulk      -- uniform log r_m from 10^-35 up to 1,
    #   horizon   -- uniform log(2 - r_m) from 1 down to 10^-8, i.e.,
    #                r_m in (1, 1.99999999), resolving the upward bend as
    #                r_m -> 2 driven by the spot's vanishing angular size.
    log_rm_bulk = np.linspace(-35, 0.0, 60)
    log_eps     = np.linspace(0.0, -8.0, 60)  # log10(2 - r_m)
    log_rm_near = np.log10(2.0 - 10**log_eps)
    log_rm_arr  = np.sort(np.unique(np.concatenate([log_rm_bulk, log_rm_near])))
    log_E_arr   = np.linspace(0, 29, 59)       # T in eV (k_B = 1 convention)

    F_M87,  rm_planck_M87  = compute_F_grid(
        M87['M_solar'], M87['D_Mpc'], nu_GHz, log_rm_arr, log_E_arr
    )
    F_SgrA, rm_planck_SgrA = compute_F_grid(
        SgrA['M_solar'], SgrA['D_Mpc'], nu_GHz, log_rm_arr, log_E_arr
    )

    # Linear-value grids for use with log-scale axes.
    rm_arr = 10**log_rm_arr
    T_arr  = 10**log_E_arr                     # eV

    fig = plt.figure(figsize=(11.0, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[8.0, 2.6], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])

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
    ax.set_xlim(rm_arr[0], 2.0)
    ax.set_ylim(T_arr[0], T_arr[-1])

    # Horizon reference line (no annotation text).
    ax.axvline(2.0, color='black', linestyle='--',
               linewidth=1.2, alpha=0.5)

    # Planck-star reference points: small filled stars in the source colour.
    for rm_planck, color in [
        (rm_planck_M87,  'crimson'),
        (rm_planck_SgrA, 'steelblue'),
    ]:
        ax.plot(rm_planck, T_P_eV, marker='*',
                markerfacecolor=color, markeredgecolor=color,
                ms=14, linestyle='None', zorder=10)

    # "Planck-star" annotation centred below the two markers, with curved
    # arrows pointing up to each.  Same "simple" arrowstyle as the Penrose
    # observer annotations, scaled down (mutation_scale = 1.5).  Both arrows
    # curve the same way (negative rad) for a hand-drawn look; lengths,
    # curvatures, and clearances are deliberately slightly asymmetric.
    # Place the "Planck-star" text ~4 dex below T_P_eV (same relative offset
    # as before in K), so the arrow geometry is preserved.
    label_pos = (10**-30.5, 10**24.0)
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
    ax.annotate('', xy=(rm_planck_M87, T_P_eV), xytext=left_start,
                arrowprops=dict(arrowprops_common,
                                shrinkA=4, shrinkB=11,
                                connectionstyle='arc3,rad=+0.55'))
    ax.annotate('', xy=(rm_planck_SgrA, T_P_eV), xytext=right_start,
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
    ax.set_ylabel(r'$T\;[\mathrm{eV}]$')

    ax.grid(True, which='major', linestyle=':', linewidth=1.0)
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params('both', length=3, width=0.5, which='both',
                   direction='in', pad=10)
    # x-ticks at step 10^5, rightmost tick at 10^0.  The 10^0 label is
    # hidden because the same value is the leftmost tick of the zoom
    # panel; we draw a single shared label centred in the gap below.
    def _hide_log10_zero(x, pos):
        if abs(np.log10(x)) < 0.01:
            return ''
        return rf'$10^{{{int(round(np.log10(x)))}}}$'

    ax.xaxis.set_major_locator(FixedLocator(np.logspace(-35, 0, 8)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(_hide_log10_zero))
    # y-ticks at step 5 dex, plus a one-off marker at 10^28 eV (~ T_P).
    y_ticks_eV = [10.0 ** k for k in range(0, 26, 5)] + [1e28]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks_eV))

    # Inline contour labels: diagonal walk down the contours (step +1.5 in
    # log r_m and -4.5 in log T per 1000x flux step), anchored on the
    # 1 kJy contour at (-10, 23.74).
    fig.canvas.draw()
    line_angle = loglog_line_angle(ax, slope=-1.0)

    # Anchor on the 1 kJy contour: in eV units the RJ relation log T + log r_m
    # = const has const = -10.74 - log10(EV_PER_K) ~= -10.74 + 4.06 = -6.67.
    # So the kJy contour at log_rm = -10 sits at log T = 3 - (-10) - (-6.67)
    # ~= 19.68 in eV (i.e., 4.06 dex below the K value of 23.74).
    log_rm0, log_T0 = -10.0, 23.74 + np.log10(EV_PER_K)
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

    # Truncate the main panel at r_m = 1: the bending region (r_m in
    # [1, 2)) is shown in the zoom panel only.
    ax.set_xlim(rm_arr[0], 1.0)

    # Zoom panel: r_m in [1, 2), plotted as x = sqrt(2 - r_m) on log scale
    # with the axis inverted so that r_m increases left-to-right in both
    # panels.  On these coordinates the asymptote T ~ 1/sqrt(2 - r_m)
    # appears as a straight line.
    rm_mask = (rm_arr >= 1.0) & (rm_arr < 2.0)
    rm_zoom_data = rm_arr[rm_mask]
    eps_zoom = 2.0 - rm_zoom_data
    order = np.argsort(eps_zoom)
    x_zoom = np.sqrt(eps_zoom[order])
    F_M87_zoom  = F_M87[:,  rm_mask][:, order]
    F_SgrA_zoom = F_SgrA[:, rm_mask][:, order]

    ax_zoom.contour(x_zoom, T_arr, F_M87_zoom, levels=levels_Jy,
                    colors='crimson', linewidths=2.0, linestyles='solid')
    ax_zoom.contour(x_zoom, T_arr, F_SgrA_zoom, levels=levels_Jy,
                    colors='steelblue', linewidths=2.0, linestyles='dashed')
    ax_zoom.set_xscale('log')
    ax_zoom.set_yscale('log')
    x_min = np.sqrt(2.0 - rm_arr[-1])     # closest grid point to horizon
    ax_zoom.set_xlim(1.0, x_min)          # inverted: r_m grows left-to-right
    ax_zoom.set_ylim(T_arr[0], T_arr[-1])
    ax_zoom.set_xlabel(r'$\sqrt{2 - r_m}$', labelpad=2)
    ax_zoom.tick_params('both', length=3, width=0.5, which='both',
                        direction='in', pad=10, labelleft=False)
    ax_zoom.xaxis.set_ticks_position('both')
    ax_zoom.yaxis.set_ticks_position('both')
    ax_zoom.xaxis.set_major_locator(FixedLocator([1.0, 1e-2, 1e-4]))
    ax_zoom.xaxis.set_minor_locator(NullLocator())
    ax_zoom.xaxis.set_major_formatter(FuncFormatter(_hide_log10_zero))
    ax_zoom.yaxis.set_major_locator(FixedLocator(y_ticks_eV))
    ax_zoom.grid(True, which='major', linestyle=':', linewidth=1.0)

    # Torn-paper edge: hide the inner spines and draw matching wavy lines
    # on the right edge of the main panel and the left edge of the zoom
    # panel.  Both edges are drawn in figure-fraction coordinates with
    # the same oscillation profile, so the two tears have identical
    # physical amplitude (despite the panels having different widths)
    # and look like complementary halves of one tear.
    ax.spines['right'].set_visible(False)
    ax.tick_params(right=False)
    ax_zoom.spines['left'].set_visible(False)
    ax_zoom.tick_params(left=False)

    fig.canvas.draw()
    pos_main = ax.get_position()
    pos_zoom = ax_zoom.get_position()

    n_wave = 800
    t = np.linspace(0.0, 1.0, n_wave)
    amp = 0.005   # figure-fraction
    osc = amp * (np.sin(2*np.pi*7*t)
                 + 0.50 * np.sin(2*np.pi*11.3*t + 0.7))
    y_fig = pos_main.y0 + t * (pos_main.y1 - pos_main.y0)
    for x_anchor in [pos_main.x1, pos_zoom.x0]:
        fig.add_artist(Line2D(x_anchor + osc, y_fig,
                              transform=fig.transFigure,
                              color='black', linewidth=1.0,
                              clip_on=False, zorder=5))

    # Shared $10^0$ tick label centred in the gap between the panels.
    # Aligned vertically with the tick labels (pad=10 on both axes ->
    # ~13 pt below the axes; at fig height 5 in this is ~0.036 fig-frac).
    fontsize = plt.rcParams['xtick.labelsize']
    fig.text(0.5 * (pos_main.x1 + pos_zoom.x0),
             pos_main.y0 - 0.036,
             r'$10^{0}$',
             ha='center', va='top', fontsize=fontsize)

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
