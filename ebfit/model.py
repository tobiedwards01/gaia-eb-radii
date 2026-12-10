"""Forward model for a detached, double-lined eclipsing binary.

Two spherical, limb-darkened (quadratic or power-2 law) stars on a Keplerian orbit. No tidal distortion,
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
# Limb-darkening laws, I(mu) / I(1), each with two coefficients (a, b):
#   "quad"   : 1 - a (1 - mu) - b (1 - mu)^2          (a, b) = (u1, u2)
#   "power2" : 1 - a (1 - mu^b)                        (a, b) = (c, alpha)
# (power-2: Hestroffer 1997; Claret & Southworth 2022, 2023 call them g, h.)
LD_LAWS = ("quad", "power2")

# Tanh-sinh (double-exponential) nodes on [-1, 1] for the partly covered ring:
# they cluster doubly-exponentially at both ends, which absorbs the
# square-root behaviour of the covered arc at the ring edges and the mu^alpha
# cusp of the power-2 law at the stellar limb. 20 nodes give < 2e-9 absolute
# error in the occulted fraction for both laws (tests/test_model.py), where
# the earlier cosine-mapped midpoint rule needed 64 nodes for ~4e-5.
N_NODES = 20
TS_HALFWIDTH = 2.5


def _tanh_sinh(n, h=TS_HALFWIDTH):
    t = np.linspace(-h, h, n)
    s = 0.5 * np.pi * np.sinh(t)
    x = np.tanh(s)
    w = (t[1] - t[0]) * 0.5 * np.pi * np.cosh(t) / np.cosh(s) ** 2
    return x, w


_NODES = {N_NODES: _tanh_sinh(N_NODES)}


def ld_intensity(mu, a, b, law="quad"):
    """I(mu) / I(1) for the given law and coefficients."""
    mu = np.asarray(mu, float)
    if law == "quad":
        return 1 - a * (1 - mu) - b * (1 - mu) ** 2
    if law == "power2":
        return 1 - a * (1 - mu ** b)
    raise ValueError(f"unknown limb-darkening law {law!r}; use one of {LD_LAWS}")


def _ld_profile(rho, a, b, law="quad"):
    return ld_intensity(np.sqrt(np.clip(1 - rho**2, 0, 1)), a, b, law)


def _cumulative_flux(rho, a, b, law="quad"):
    """Integral of I(r) 2r dr from 0 to rho (exact for both laws)."""
    mu = np.sqrt(np.clip(1 - np.asarray(rho, float) ** 2, 0, 1))
    if law == "quad":
        def A(m):
            return (1 - a - b) * m**2 + (2 / 3) * (a + 2 * b) * m**3 - 0.5 * b * m**4
        return A(1.0) - A(mu)
    if law == "power2":   # int mu^alpha 2r dr = 2 / (alpha + 2) (1 - mu^(alpha + 2))
        return (1 - a) * (1 - mu**2) + a * 2 / (b + 2) * (1 - mu ** (b + 2))
    raise ValueError(f"unknown limb-darkening law {law!r}; use one of {LD_LAWS}")


def occulted_fraction(z, p, u1, u2, n=N_NODES, law="quad"):
    """Fraction of a limb-darkened star's flux hidden by an opaque disk.

    z : centre separation in units of the occulted star's radius
    p : radius of the occulting disk in units of the occulted star's radius
    (u1, u2): the two coefficients of the limb-darkening `law` ("quad":
    u1, u2; "power2": c, alpha).

    The fully covered inner disk (rho < p - z) is integrated analytically; the
    partly covered ring |z - p| < rho < min(z + p, 1) numerically with `n`
    tanh-sinh nodes (see N_NODES).
    """
    z = np.atleast_1d(np.asarray(z, float))
    out = np.zeros_like(z)
    m = z < 1 + p
    if not np.any(m):
        return out
    zz = z[m]
    total = _cumulative_flux(1.0, u1, u2, law)

    full = _cumulative_flux(np.clip(p - zz, 0, 1), u1, u2, law)   # fully covered core
    a = np.abs(zz - p)
    b = np.minimum(zz + p, 1.0)
    k = (a < b) & (zz > 0)
    if np.any(k):
        if n not in _NODES:
            _NODES[n] = _tanh_sinh(n)
        x, w = _NODES[n]
        ak, bk, zk = a[k][:, None], b[k][:, None], zz[k][:, None]
        half = 0.5 * (bk - ak)
        rho = ak + half * (1 + x)
        cos_t = (rho * rho + (zk * zk - p * p)) / (2 * rho * zk)
        frac = np.arccos(np.clip(cos_t, -1, 1))
        prof = _ld_profile(rho, u1, u2, law)
        # sum_j w_j frac_j I_j 2 rho_j * half / pi
        full[k] += (frac * prof * rho) @ w * (2 / np.pi) * half[:, 0]
    out[m] = full / total
    return out


def sky_separation(t, P, t0, e, omega, inc):
    """(d, s): sky-projected separation of the two stars in units of a, and
    sin(omega + nu) (> 0: star 2 in front of star 1), at times t."""
    nu = true_anomaly(t, P, t0, e, omega)
    r = (1 - e**2) / (1 + e * np.cos(nu))
    s = np.sin(omega + nu)
    return r * np.sqrt(1 - (s * np.sin(inc)) ** 2), s


def eclipse_losses(t, P, t0, e, omega, inc, r1, r2, ld1=(0.5, 0.2), ld2=(0.5, 0.2),
                   law="quad"):
    """Fractions of each star's flux that is hidden, (loss1, loss2), at times t.
    They depend on geometry and limb darkening only, not on the surface-
    brightness ratio, third light or normalisation: see combine_flux."""
    d, s = sky_separation(t, P, t0, e, omega, inc)
    loss1 = np.zeros_like(d)
    loss2 = np.zeros_like(d)
    front2 = s > 0                                   # star 2 in front of star 1
    if np.any(front2):
        loss1[front2] = occulted_fraction(d[front2] / r1, r2 / r1, *ld1, law=law)
    if np.any(~front2):
        loss2[~front2] = occulted_fraction(d[~front2] / r2, r1 / r2, *ld2, law=law)
    return loss1, loss2


SMEAR_GRID_DT = 0.5 / 86400   # [d] phase-grid spacing for the exposure-averaged losses


def eclipse_losses_integrated(t, texp, nsub, P, t0, e, omega, inc, r1, r2, ld1=(0.5, 0.2),
                              ld2=(0.5, 0.2), law="quad", grid_dt=SMEAR_GRID_DT):
    """eclipse_losses averaged over each exposure: point i is the mean of
    nsub[i] sub-samples at t[i] + texp[i] ((j + 1/2) / nsub[i] - 1/2), j = 0..nsub[i]-1
    (midpoint rule; texp in days). The flux is linear in the losses (see
    combine_flux), so averaging them is averaging the flux.

    Only points that can be eclipsed at some time during their exposure are
    supersampled: the projected separation changes by at most
    2 pi / P (1 + e) / sqrt(1 - e^2) (in units of a per day), so points whose
    central separation exceeds r1 + r2 by more than that times texp / 2 have
    zero loss over the whole exposure. This is exact, not an approximation.

    Speed: the losses are strictly periodic in this model (fixed Keplerian
    orbit), so with grid_dt > 0 the sub-samples are not computed one by one:
    the losses are evaluated at the nodes of a grid in orbital phase (spacing
    P / ceil(P / grid_dt), only the nodes next to some sub-sample) and
    interpolated linearly. With many sectors that is fewer evaluations than
    even the unsmeared model needs; the interpolation error is
    ~ grid_dt^2 / 8 x the curvature of the eclipse: <~ 2e-7 for 0.5 s
    (tests/test_audit_fixes.py). grid_dt=0: every sub-sample directly."""
    t = np.asarray(t, float)
    texp = np.broadcast_to(np.asarray(texp, float), t.shape)
    nsub = np.broadcast_to(np.asarray(nsub, int), t.shape)
    sup = (nsub > 1) & (texp > 0)
    if not np.any(sup):
        return eclipse_losses(t, P, t0, e, omega, inc, r1, r2, ld1, ld2, law)
    loss1, loss2 = np.zeros(t.size), np.zeros(t.size)
    plain = np.flatnonzero(~sup)
    if plain.size:
        loss1[plain], loss2[plain] = eclipse_losses(t[plain], P, t0, e, omega, inc, r1, r2,
                                                    ld1, ld2, law)
    i = np.flatnonzero(sup)
    d, _ = sky_separation(t[i], P, t0, e, omega, inc)
    vmax = 2 * np.pi / P * (1 + e) / np.sqrt(1 - e**2)
    i = i[d < r1 + r2 + 0.5 * texp[i] * vmax * 1.01 + 1e-9]
    if i.size:
        n = nsub[i]
        grp = np.repeat(np.arange(i.size), n)
        j = np.arange(grp.size) - np.repeat(np.cumsum(n) - n, n)
        ts = t[i][grp] + texp[i][grp] * ((j + 0.5) / n[grp] - 0.5)
        if grid_dt and grid_dt > 0:
            # ASSUMES STRICT PERIODICITY: the losses are taken as a function of
            # orbital phase alone, which holds for this fixed Keplerian orbit but
            # not with apsidal motion (omega changing in time) or light-travel-time
            # effects (a third body). Adding either to the model means dropping
            # the phase grid (grid_dt=0) or building one per epoch.
            nb = int(np.ceil(P / grid_dt))
            x = (((ts - t0) / P) % 1.0) * nb
            k = np.minimum(np.floor(x).astype(np.int64), nb - 1)
            f = x - k
            mark = np.zeros(nb + 1, bool)
            mark[k] = True
            mark[k + 1] = True
            nodes = np.flatnonzero(mark)
            n1, n2 = eclipse_losses(t0 + P * (nodes / nb), P, t0, e, omega, inc, r1, r2,
                                    ld1, ld2, law)
            pos = np.searchsorted(nodes, k)          # node k + 1 is at pos + 1
            l1 = (1 - f) * n1[pos] + f * n1[pos + 1]
            l2 = (1 - f) * n2[pos] + f * n2[pos + 1]
        else:
            l1, l2 = eclipse_losses(ts, P, t0, e, omega, inc, r1, r2, ld1, ld2, law)
        w = 1.0 / n[grp]
        loss1[i] = np.bincount(grp, l1 * w, i.size)
        loss2[i] = np.bincount(grp, l2 * w, i.size)
    return loss1, loss2


def combine_flux(loss1, loss2, k, J, l3=0.0):
    """Normalised flux from the eclipse losses: light ratio L2/L1 = J k^2,
    third light l3 as a fraction of the binary's flux."""
    lum2 = J * k**2
    flux = ((1 - loss1) + lum2 * (1 - loss2)) / (1 + lum2)
    return (flux + l3) / (1 + l3)


def light_curve(t, P, t0, e, omega, inc, r1, r2, J,
                ld1=(0.5, 0.2), ld2=(0.5, 0.2), l3=0.0, law="quad", texp=0.0, nsub=1):
    """Normalised flux (1 = combined out-of-eclipse flux, before third light).

    inc in radians. ld1/ld2 are the two coefficients of `law` for each star in
    this band (quadratic (u1, u2) by default; "power2": (c, alpha)).
    l3 is third light as a fraction of the binary's total flux.
    texp [d], nsub: average over the exposure with nsub sub-samples (see
    eclipse_losses_integrated); the default is the instantaneous flux.
    """
    loss1, loss2 = eclipse_losses_integrated(t, texp, nsub, P, t0, e, omega, inc, r1, r2,
                                             ld1, ld2, law)
    return combine_flux(loss1, loss2, r2 / r1, J, l3)
