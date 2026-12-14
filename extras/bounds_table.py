"""Bounds on r_m T from a flux level of the white-hole spot (Section 4.2, Table 1).

For each source and flux level the script prints the Rayleigh-Jeans bound on
r_m T, and the bound obtained by solving F_spot(r_m, T) = F with the flux
routine of the constraints figure at several values of r_m.  It also prints
the solid angle (M/r_0)^2, the flux at which the Rayleigh-Jeans and Wien
formulas cross, the Planck-star values, and the mass at which the Planck
star crosses from one regime to the other.

    python extras/bounds_table.py [--levels-Jy 1e-3 1e-5] [--r-m 1e-6 1e-2 0.5]
"""
import argparse

import numpy as np
from scipy.optimize import brentq

import _common
from compute_constraints import (EV_PER_K, F_nu_spot_general, G_SI, Mpc_SI, Msun_SI, T_P_eV,
                                 c_SI, h_SI, kB_SI, l_P_SI)

# mass, distance and observed compact flux at 230 GHz, as in compute_constraints.py and Section 4.2
SOURCES = {'M87*': dict(M_solar=6.5e9, D_Mpc=16.8, F_obs_Jy=0.5),
           'Sgr A*': dict(M_solar=4.15e6, D_Mpc=8.178e-3, F_obs_Jy=2.4)}
BCRIT = 3.0 * np.sqrt(3.0)
UAS = np.radians(1.0 / 3.6e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--levels-Jy', type=float, nargs='+', default=[1e-3, 1e-5],
                        help='flux levels in addition to the observed compact flux')
    parser.add_argument('--r-m', type=float, nargs='+', default=[1e-6, 1e-2, 0.5],
                        help='values of r_m (in units of M) for the bound from the full flux formula')
    args = parser.parse_args()

    config, _ = _common.load_setup()
    nu = float(config['physical_normalization']['nu_obs_GHz']) * 1e9
    h_nu_eV = h_SI * nu / kB_SI * EV_PER_K
    crossover_eV = 6.0 / np.pi**2 * BCRIT * h_nu_eV
    print(f"nu = {nu / 1e9:g} GHz, h nu = {h_nu_eV:.3e} eV, T_P = {T_P_eV:.3e} eV")
    print(f"Rayleigh-Jeans and Wien formulas cross at r_m T = {crossover_eV:.2e} eV")
    m_star = l_P_SI * (48 ** (1 / 6) * T_P_eV / (h_nu_eV * BCRIT)) ** 1.5 * c_SI**2 / G_SI / Msun_SI
    print(f"Planck star with b_eff = b_c: M = {m_star:.2e} M_sun")
    m6 = G_SI * 1e6 * Msun_SI / c_SI**2
    print(f"Planck star of 1e6 M_sun: r_m M = {48 ** (1 / 6) * (l_P_SI / m6) ** (2 / 3) * m6 * 100:.2e} cm")

    for name, src in SOURCES.items():
        M_len = G_SI * src['M_solar'] * Msun_SI / c_SI**2
        D = src['D_Mpc'] * Mpc_SI
        solid = (M_len / D) ** 2
        K = 4.0 * np.pi * nu**2 / c_SI**2 * BCRIT * solid       # F [W/m^2/Hz] = K * (r_m T [J])
        r_m_planck = 48 ** (1 / 6) * (l_P_SI / M_len) ** (2 / 3)
        planck_eV = r_m_planck * T_P_eV
        print(f"\n{name}: (M/r_0)^2 = {solid:.3e} sr = {solid / UAS**2:.1f} uas^2")
        print(f"   crossover flux {K * crossover_eV / EV_PER_K * kB_SI * 1e26 * 1e9:.2f} nJy")
        print(f"   Planck star: r_m = {r_m_planck:.2e}, r_m T_P = {planck_eV:.2e} eV "
              f"({'Rayleigh-Jeans' if planck_eV > crossover_eV else 'Wien'}), "
              f"b_eff / b_c = {planck_eV / h_nu_eV / BCRIT:.2e}, "
              f"flux {F_nu_spot_general(r_m_planck, T_P_eV / EV_PER_K, M_len, D, nu):.1e} Jy")
        for F in [src['F_obs_Jy']] + list(args.levels_Jy):
            rj_eV = F * 1e-26 / K / kB_SI * EV_PER_K
            row = f"   F = {F:8.1e} Jy: Rayleigh-Jeans bound r_m T = {rj_eV:.3e} eV; full formula:"
            for r_m in args.r_m:
                log_T = brentq(lambda x: np.log(F_nu_spot_general(r_m, 10.0**x, M_len, D, nu) / F), -5, 45)
                row += f" {r_m * 10.0**log_T * EV_PER_K:.3e} (r_m = {r_m:g})"
            print(row + f"; ratio to the Planck star {rj_eV / planck_eV:.1e}")


if __name__ == '__main__':
    main()
