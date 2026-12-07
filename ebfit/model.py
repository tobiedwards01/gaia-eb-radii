"""Forward model for a detached, double-lined eclipsing binary.

Two spherical, limb-darkened stars on a Keplerian orbit. No tidal distortion,
reflection, Doppler beaming or spots, so this is only valid for well-detached
systems (fractional radii r1 + r2 of roughly 0.3 or less).

Conventions
-----------
* Time unit: days. Internally the pipeline uses BTJD = BJD - 2457000.
* omega is the argument of periastron of the PRIMARY star's orbit (standard
  spectroscopic convention). The primary's radial velocity is
      v1 = gamma + K1 [cos(omega + nu) + e cos(omega)]
  and the primary is furthest from us (and eclipsed by the secondary) when
  omega + nu = 90 deg. That moment defines t0, the time of primary eclipse.
* r1 = R1/a and r2 = R2/a are fractional radii (a = relative semi-major axis).
* J is the ratio of disk-averaged surface brightness (star 2 / star 1) in the
  photometric band, so the light ratio is L2/L1 = J * (r2/r1)**2.
"""

from __future__ import annotations

import numpy as np

N_ANNULI = 64  # nodes for the partly covered ring in the occultation integral


# --------------------------------------------------------------------------
# Orbit
# --------------------------------------------------------------------------
def solve_kepler(M, e, tol=1e-12, maxiter=50):
    """Eccentric anomaly E from mean anomaly M (vectorised Newton iteration)."""
    M = np.mod(M, 2 * np.pi)
    E = M + e * np.sin(M) if e < 0.8 else np.full_like(M, np.pi)
    for _ in range(maxiter):
        f = E - e * np.sin(E) - M
        dE = f / (1 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def t_periastron_from_t0(t0, P, e, omega):
    """Time of periastron passage given time of primary eclipse t0."""
    nu_ecl = np.pi / 2 - omega
    E_ecl = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu_ecl / 2))
    M_ecl = E_ecl - e * np.sin(E_ecl)
    return t0 - P * M_ecl / (2 * np.pi)


def true_anomaly(t, P, t0, e, omega):
    tp = t_periastron_from_t0(t0, P, e, omega)
    M = 2 * np.pi * (np.asarray(t, float) - tp) / P
    if e == 0:
        return M
    E = solve_kepler(M, e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2),
                          np.sqrt(1 - e) * np.cos(E / 2))


# --------------------------------------------------------------------------
# Radial velocities
# --------------------------------------------------------------------------
def radial_velocities(t, P, t0, e, omega, K1, K2, gamma):
    """Return (v1, v2) in the same units as K1, K2, gamma."""
    nu = true_anomaly(t, P, t0, e, omega)
    c = np.cos(omega + nu) + e * np.cos(omega)
    return gamma + K1 * c, gamma - K2 * c


# --------------------------------------------------------------------------
# Light curve
# --------------------------------------------------------------------------
def _ld_profile(rho, u1, u2):
    mu = np.sqrt(np.clip(1 - rho**2, 0, 1))
    return 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2


def _cumulative_flux(rho, u1, u2):
    """Integral of I(r) 2r dr from 0 to rho, exact for quadratic limb darkening."""
    mu = np.sqrt(np.clip(1 - np.asarray(rho, float) ** 2, 0, 1))

    def A(m):
        return (1 - u1 - u2) * m**2 + (2 / 3) * (u1 + 2 * u2) * m**3 - 0.5 * u2 * m**4

    return A(1.0) - A(mu)


def occulted_fraction(z, p, u1, u2, n=N_ANNULI):
    """Fraction of a limb-darkened star's flux hidden by an opaque disk.

    z : centre separation in units of the occulted star's radius
    p : radius of the occulting disk in units of the occulted star's radius
    Quadratic limb darkening (u1, u2).

    The fully covered inner disk (rho < p - z) is integrated analytically; the
    partly covered ring |z - p| < rho < min(z + p, 1) is integrated numerically
    with nodes clustered at both ends (rho = a + (b - a)(1 - cos phi)/2), which
    absorbs the square-root behaviour at the ring edges and at the stellar limb.
    """
    z = np.atleast_1d(np.asarray(z, float))
    out = np.zeros_like(z)
    m = z < 1 + p
    if not np.any(m):
        return out
    zz = z[m]
    total = _cumulative_flux(1.0, u1, u2)

    full = _cumulative_flux(np.clip(p - zz, 0, 1), u1, u2)   # fully covered core
    a = np.abs(zz - p)
    b = np.minimum(zz + p, 1.0)
    part = np.zeros_like(zz)
    k = (a < b) & (zz > 0)
    if np.any(k):
        phi = (np.arange(n) + 0.5) * np.pi / n
        ak, bk, zk = a[k][:, None], b[k][:, None], zz[k][:, None]
        rho = ak + (bk - ak) * (1 - np.cos(phi)) / 2
        drho = (bk - ak) / 2 * np.sin(phi) * (np.pi / n)
        cos_t = (rho**2 + zk**2 - p**2) / (2 * rho * zk)
        frac = np.arccos(np.clip(cos_t, -1, 1)) / np.pi
        part[k] = np.sum(frac * _ld_profile(rho, u1, u2) * 2 * rho * drho, axis=1)
    out[m] = (full + part) / total
    return out


def light_curve(t, P, t0, e, omega, inc, r1, r2, J,
                ld1=(0.5, 0.2), ld2=(0.5, 0.2), l3=0.0):
    """Normalised flux (1 = combined out-of-eclipse flux, before third light).

    inc in radians. ld1/ld2 are quadratic (u1, u2) for each star in this band.
    l3 is third light as a fraction of the binary's total flux.
    """
    nu = true_anomaly(t, P, t0, e, omega)
    r = (1 - e**2) / (1 + e * np.cos(nu))
    s = np.sin(omega + nu)
    d = r * np.sqrt(1 - (s * np.sin(inc)) ** 2)   # sky-projected separation / a

    k = r2 / r1
    lum2 = J * k**2
    F1, F2 = 1 / (1 + lum2), lum2 / (1 + lum2)

    loss1 = np.zeros_like(d)
    loss2 = np.zeros_like(d)
    front2 = s > 0                                   # star 2 in front of star 1
    if np.any(front2):
        loss1[front2] = occulted_fraction(d[front2] / r1, r2 / r1, *ld1)
    if np.any(~front2):
        loss2[~front2] = occulted_fraction(d[~front2] / r2, r1 / r2, *ld2)

    flux = F1 * (1 - loss1) + F2 * (1 - loss2)
    return (flux + l3) / (1 + l3)
