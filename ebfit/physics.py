"""Turn fitted orbital/eclipse parameters into absolute masses and radii.

Uses IAU 2015 nominal solar values (Prsa et al. 2016), which is the standard
for eclipsing-binary work.
"""

import numpy as np

GM_SUN = 1.3271244e20      # m^3 s^-2 (nominal)
R_SUN = 6.957e8            # m (nominal)
G_SI = 6.67430e-11         # m^3 kg^-1 s^-2
DAY = 86400.0


def absolute_parameters(P, e, inc, K1, K2, r1, r2):
    """Masses (Msun), radii (Rsun), a (Rsun), log g (cgs).

    P in days, inc in radians, K1, K2 in km/s. Works element-wise on arrays,
    so pass posterior samples to get posterior distributions.
    """
    P_s = np.asarray(P) * DAY
    K1_ms, K2_ms = np.asarray(K1) * 1e3, np.asarray(K2) * 1e3
    sini = np.sin(inc)
    fac = (1 - np.asarray(e) ** 2) ** 1.5 * P_s * (K1_ms + K2_ms) ** 2 / (2 * np.pi)
    M1 = fac * K2_ms / sini**3 / GM_SUN
    M2 = fac * K1_ms / sini**3 / GM_SUN
    a = P_s * (K1_ms + K2_ms) * np.sqrt(1 - np.asarray(e) ** 2) / (2 * np.pi * sini)
    R1 = np.asarray(r1) * a / R_SUN
    R2 = np.asarray(r2) * a / R_SUN
    logg1 = np.log10(M1 * GM_SUN / (R1 * R_SUN) ** 2 * 100)   # m/s^2 -> cgs
    logg2 = np.log10(M2 * GM_SUN / (R2 * R_SUN) ** 2 * 100)
    return dict(M1=M1, M2=M2, R1=R1, R2=R2, a=a / R_SUN,
                logg1=logg1, logg2=logg2, q=K1_ms / K2_ms)


def masses(P, e, inc, K1, K2):
    """(M1, M2) in Msun, as in absolute_parameters (without the radii)."""
    P_s = np.asarray(P) * DAY
    K1_ms, K2_ms = np.asarray(K1) * 1e3, np.asarray(K2) * 1e3
    fac = (1 - np.asarray(e) ** 2) ** 1.5 * P_s * (K1_ms + K2_ms) ** 2 / (2 * np.pi) / np.sin(inc) ** 3
    return fac * K2_ms / GM_SUN, fac * K1_ms / GM_SUN


def semi_major_axis(P_days, Mtot_msun):
    """Kepler's third law, a in Rsun. Handy for building simulations."""
    P_s = P_days * DAY
    return (GM_SUN * Mtot_msun * P_s**2 / (4 * np.pi**2)) ** (1 / 3) / R_SUN


def semi_amplitudes(P_days, M1, M2, inc, e=0.0):
    """K1, K2 in km/s for given masses (Msun) and inclination (rad)."""
    a = semi_major_axis(P_days, M1 + M2) * R_SUN
    K_tot = 2 * np.pi * a * np.sin(inc) / (P_days * DAY * np.sqrt(1 - e**2))
    return K_tot * M2 / (M1 + M2) / 1e3, K_tot * M1 / (M1 + M2) / 1e3
