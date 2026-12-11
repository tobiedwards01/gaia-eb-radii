"""Predicted TESS light ratio of an M-dwarf pair from its dynamical masses.

For partial eclipses of two similar stars the radius ratio k and the
surface-brightness ratio J are degenerate: the eclipse depths fix roughly J
(their ratio) and the sum of the radii, but not k. The light ratio
L2/L1 = J k^2 (model.combine_flux; J is the ratio of the disc-averaged surface
brightnesses, so the limb-darkening normalisation is already inside it) breaks
that degeneracy, and an empirical mass-luminosity relation predicts it from
the masses, which the RVs give. This module provides that prediction, its
error budget, and the prior used by fit.EBFitter (light_ratio_prior).

Mass -> M_Ks: Mann et al. (2019, ApJ 871, 63; arXiv:1811.06938), eq. (4) with
the n = 5 coefficients of their Table 6 (no [Fe/H] term, the recommended
relation; zero point zp = 7.5):

    log10(M / Msun) = sum_i a_i (M_Ks - 7.5)^i,

valid for 4.0 < M_Ks < 11.0 (0.075-0.75 Msun; "safer" 4.5-10.5, 0.08-0.70).
Coefficients copied from the paper's LaTeX source (Table 6) and checked against
its Table 7 (posterior-median mass at fixed M_Ks; tests/test_lightratio.py):
the best-fit coefficients reproduce those masses to < 1% (the paper notes the
best fit sits slightly off the posterior median). Intrinsic scatter: sigma_e =
0.020 in mass at fixed M_Ks (Table 6; their code applies it per star). The
fractional 1-sigma uncertainty of the relation's SLOPE d log M / d M_Ks
(MANN19_SLOPE_FRAC_SD) was computed from their published MCMC posterior
(github.com/awmann/M_-M_K-, resources/Mk-M_7_trim.fits): 2-5% for M_Ks
5-10, 16% at 4.5 and 35% at 4.0, where few calibrators constrain it.

M_Ks -> M_T (TESS band). Two routes, both on the mean dwarf colour sequence
of Mamajek (2022.04.16; Pecaut & Mamajek 2013; ebfit/data/mamajek_dwarf_km.csv),
smoothed with degree-4 polynomials in M_Ks over 3.8 < M_Ks < 10.5:
  * "muirhead" (adopted): T = 0.8536 + 0.9972 V - 0.6793 (V - Ks), the V, Ks
    relation of Muirhead et al. (2018, AJ 155, 180, eq. 6), fitted to
    synthetic photometry of 183 spectrophotometrically calibrated K7-M7 dwarfs
    (Mann et al. 2015; 0.08-0.74 Msun; rms 0.055 mag), with V - Ks(M_Ks);
  * "tic8": T = G + poly(BP - RP), Stassun et al. (2019, AJ 158, 138, eq. 1;
    the TIC-8 relation, which "degrades considerably for M dwarfs"), with
    M_G(M_Ks) and BP - RP(M_Ks).
Only differences enter: for a pair, Dm_T = M_T(M2) - M_T(M1), so zero points
(and the distance modulus) cancel and only the slope dM_T/dM matters. The
two routes' slopes agree to ~1-3% at M_Ks 6-8.5 and differ by up to ~15% at
K7-M0; the difference of their predictions is taken as the conversion error.

Error budget of the predicted Dm_T (magnitudes, all added in quadrature):
  * sigma_int: Mann's sigma_e in mass at fixed M_Ks, for each star, turned
    into T magnitudes with the local slope |dM_T / d ln M|, and the two stars
    treated as INDEPENDENT (rho = config.LIGHT_RATIO_SCATTER_RHO, default 0): an upper
    bound, because part of sigma_e is age, [Fe/H] and activity, which two stars
    of one binary share, and part is measurement error of the calibrators;
  * sigma_conv: |Dm_T(muirhead) - Dm_T(tic8)|;
  * sigma_slope: Mann's slope uncertainty x |Dm_T|;
  * a floor (config.LIGHT_RATIO_SIGMA_FLOOR) for unmodelled differences
    between the components (one more active than the other: Feiden 2016
    models, as quoted by Mann et al. 2019, give 1-3% in mass at fixed M_Ks).
The masses' (K1, K2) uncertainty is NOT in this budget: inside the fit the
prediction is computed from the current K1, K2, P, e and i (fit.EBFitter
prior_terms), so the posterior propagates it self-consistently.

Physics caveat. Magnetic activity and spots make M dwarfs larger and cooler
than models while their luminosities still agree (Morales, Ribas & Jordi
2008, A&A 478, 507: active stars are cooler than inactive ones of similar
luminosity; Chabrier, Gallardo & Baraffe 2007, A&A 472, L17: reduced
convective efficiency or spots give larger radii and cooler Teff), so a
mass-luminosity relation is much less sensitive to inflation than a
mass-radius relation would be. It is not entirely insensitive: Mann et al.
(2019, comparison with eclipsing binaries) find EB masses ~2% above their
relation (within sigma_e),
and Feiden (2016) models give 1-3% in mass at fixed M_Ks for EB activity
levels; for two similar stars that offset is largely common and cancels in
Dm_T. A mass-radius relation is NOT used: that would be circular for a
project that measures radius inflation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
MAMAJEK_KM = DATA / "mamajek_dwarf_km.csv"

# Mann et al. (2019) Table 6, n = 5, no [Fe/H] term
MANN19_A = (-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4)
MANN19_ZP = 7.5
MANN19_SIGMA_E = 0.020
MANN19_MKS_RANGE = (4.0, 11.0)        # "restrict use to"; mass 0.075-0.75 Msun
# fractional 1-sigma of d log M / d M_Ks from the published posterior, at M_Ks 4.0, 4.5, ..., 11.0
MANN19_SLOPE_MKS = np.arange(4.0, 11.01, 0.5)
MANN19_SLOPE_FRAC_SD = (0.346, 0.156, 0.056, 0.044, 0.033, 0.023, 0.019, 0.020, 0.021, 0.024,
                        0.035, 0.051, 0.072, 0.190, 0.625)
# Muirhead et al. (2018) eq. 6: T = c0 + c1 V + c2 (V - Ks)
MUIRHEAD18_TVK = (0.8536, 0.9972, -0.6793)
# Stassun et al. (2019) eq. 1: T - G = sum c_i (BP - RP)^(3 - i)  (same as contamination.TIC8_COEFFS)
TIC8_COEFFS = (-0.00522555, 0.0891337, -0.633923, 0.0324473)
COLOUR_FIT_DEG = 4
COLOUR_FIT_MKS = (3.8, 10.5)
ROUTES = ("muirhead", "tic8")
ADOPTED_ROUTE = "muirhead"


# ------------------------------------------------------------------ Mann et al. 2019
def mann_log_mass(mks):
    """log10(M/Msun) at absolute Ks magnitude mks (Mann et al. 2019, n = 5)."""
    return np.polyval(MANN19_A[::-1], np.asarray(mks, float) - MANN19_ZP)


def mann_mass(mks):
    return 10.0 ** mann_log_mass(mks)


_MKS_GRID = np.linspace(*MANN19_MKS_RANGE, 7001)
_LOGM_GRID = mann_log_mass(_MKS_GRID)          # strictly decreasing over the range


def mks_from_mass(mass):
    """Inverse of the Mann relation; NaN outside 4.0 < M_Ks < 11.0."""
    lm = np.log10(np.asarray(mass, float))
    x = np.interp(lm, _LOGM_GRID[::-1], _MKS_GRID[::-1], left=np.nan, right=np.nan)
    return x


def mass_range():
    """(min, max) mass [Msun] of the relation's validity range."""
    return float(10 ** _LOGM_GRID[-1]), float(10 ** _LOGM_GRID[0])


def slope_frac_sd(mks):
    return np.interp(mks, MANN19_SLOPE_MKS, MANN19_SLOPE_FRAC_SD)


# ------------------------------------------------------------------ M_Ks -> M_T
@lru_cache(maxsize=1)
def colour_fits():
    """Degree-4 polynomial fits in M_Ks to the Mamajek sequence: V - Ks,
    M_G - M_Ks and BP - RP (3.8 < M_Ks < 10.5). Returns {name: coeffs}."""
    d = pd.read_csv(MAMAJEK_KM, comment="#")
    d = d[(d.M_Ks >= COLOUR_FIT_MKS[0]) & (d.M_Ks <= COLOUR_FIT_MKS[1])]
    x = d.M_Ks.to_numpy(float)
    return {"V_Ks": np.polyfit(x, d.V_Ks.to_numpy(float), COLOUR_FIT_DEG),
            "G_Ks": np.polyfit(x, (d.M_G - d.M_Ks).to_numpy(float), COLOUR_FIT_DEG),
            "bp_rp": np.polyfit(x, d.bp_rp.to_numpy(float), COLOUR_FIT_DEG)}


def abs_tmag(mks, route=ADOPTED_ROUTE):
    """Absolute TESS magnitude at M_Ks along the dwarf sequence (up to an
    additive constant that cancels in differences: for "muirhead" the
    distance modulus enters with coefficient 0.9972, not 1)."""
    mks = np.asarray(mks, float)
    c = colour_fits()
    if route == "muirhead":
        c0, c1, c2 = MUIRHEAD18_TVK
        vk = np.polyval(c["V_Ks"], mks)
        return c0 + c1 * (mks + vk) + c2 * vk
    if route == "tic8":
        br = np.polyval(c["bp_rp"], mks)
        return mks + np.polyval(c["G_Ks"], mks) + np.polyval(TIC8_COEFFS, br)
    raise ValueError(f"route must be one of {ROUTES}")


def delta_tmag(m1, m2, route=ADOPTED_ROUTE):
    """Predicted M_T(star 2) - M_T(star 1) for masses m1, m2 [Msun]
    (NaN outside the Mann relation's range). L2/L1 = 10^(-0.4 x this)."""
    return abs_tmag(mks_from_mass(m2), route) - abs_tmag(mks_from_mass(m1), route)


def dtmag_dlnm(mass, route=ADOPTED_ROUTE, h=1e-3):
    """Local slope dM_T / d ln M [mag] at mass [Msun] (negative)."""
    x = mks_from_mass(mass)
    dt = (abs_tmag(x + h, route) - abs_tmag(x - h, route)) / (2 * h)
    dlm = (mann_log_mass(x + h) - mann_log_mass(x - h)) / (2 * h)
    return dt / (dlm * np.log(10.0))


def prediction(m1, m2, sigma_e=MANN19_SIGMA_E, rho=0.0, floor=0.05):
    """Predicted TESS light ratio and its error budget for masses m1, m2.

    Returns dict(in_range, dm_pred (adopted route), dm_routes, L_pred,
    sigma_int, sigma_conv, sigma_slope, sigma_floor, sigma [mag], slopes)."""
    lo, hi = mass_range()
    ok = bool(lo <= m1 <= hi and lo <= m2 <= hi)
    out = dict(in_range=ok, mass_range=[lo, hi], m1=float(m1), m2=float(m2),
               relation="Mann et al. 2019 (n=5) + Mamajek colours + Muirhead et al. 2018 T(V, Ks)")
    if not ok:
        return out
    dm = {r: float(delta_tmag(m1, m2, r)) for r in ROUTES}
    s1, s2 = (float(abs(dtmag_dlnm(m))) for m in (m1, m2))
    sig_int = sigma_e * np.sqrt(s1**2 + s2**2 - 2 * rho * s1 * s2)
    sig_conv = abs(dm["muirhead"] - dm["tic8"])
    frac = float(np.max(slope_frac_sd(mks_from_mass(np.array([m1, m2])))))
    sig_slope = frac * abs(dm[ADOPTED_ROUTE])
    sig = float(np.sqrt(sig_int**2 + sig_conv**2 + sig_slope**2))
    out.update(dm_pred=dm[ADOPTED_ROUTE], dm_routes=dm, L_pred=float(10 ** (-0.4 * dm[ADOPTED_ROUTE])),
               dT_dlnM=[-s1, -s2], sigma_int=float(sig_int), rho=float(rho),
               sigma_conv=float(sig_conv), sigma_slope=float(sig_slope), sigma_floor=float(floor),
               sigma=float(max(sig, floor)), floor_applied=bool(sig < floor))
    return out


@dataclass
class LightRatioPrior:
    """Gaussian prior on the mean TESS magnitude difference of the two stars,
    Dm_fit = mean over the band's data sets of -2.5 log10(J_set k^2), centred
    on Dm_pred(M1, M2) computed from the CURRENT masses (K1, K2, P, e, i) on
    the tabulated relation, with a fixed width sigma [mag]. Picklable (plain
    arrays), so it travels with the fitter to worker processes."""
    sigma: float
    band: str = "TESS"
    route: str = ADOPTED_ROUTE
    logm: np.ndarray | None = None      # ascending log10 mass grid
    tmag: np.ndarray | None = None      # M_T on that grid

    def __post_init__(self):
        if self.logm is None:
            lm = _LOGM_GRID[::-1].copy()
            self.logm = lm
            self.tmag = abs_tmag(_MKS_GRID[::-1], self.route)

    def predict(self, m1, m2):
        """Dm_pred = M_T(m2) - M_T(m1); masses outside the relation's range
        are clamped to its ends (the prior is only switched on when both
        masses lie inside)."""
        a = np.interp(np.log10(m2), self.logm, self.tmag)
        b = np.interp(np.log10(m1), self.logm, self.tmag)
        return a - b


def eclipse_geometry(p):
    """Projected separation at each conjunction (units of a) and whether each
    eclipse is partial (|r1 - r2| < d < r1 + r2), total/annular (d <= |r1 - r2|)
    or missed. p: fitter parameter dict."""
    e = p["secosw"] ** 2 + p["sesinw"] ** 2
    w = np.arctan2(p["sesinw"], p["secosw"])
    cosi = p["cosi"]
    r1 = p["rsum"] / (1 + p["k"])
    r2 = p["rsum"] * p["k"] / (1 + p["k"])
    out = {}
    for name, sgn in (("primary", 1.0), ("secondary", -1.0)):
        d = abs(cosi) * (1 - e**2) / (1 + sgn * e * np.sin(w))
        kind = "missed" if d >= r1 + r2 else ("total/annular" if d <= abs(r1 - r2) else "partial")
        out[name] = dict(d_min=float(d), kind=kind)
    out["partial"] = any(v["kind"] == "partial" for k, v in out.items() if k != "partial")
    return out


def fitted_dm(fitter, p, band="TESS"):
    """(mean, per-set dict) of the fitted -2.5 log10(J k^2) over the band's sets."""
    per = {}
    for s in fitter.phot:
        if s.band == band:
            per[s.name] = float(-2.5 * np.log10(fitter.surface_brightness_ratio(p, s) * p["k"] ** 2))
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


def _k_covariance(fitter, p, rel=1e-3):
    """Covariance of (K1, K2) from the curvature of the log posterior in K1, K2
    with everything else held at p (conditional errors: K1, K2 hardly
    correlate with the light-curve parameters). Computed WITHOUT the
    light-ratio prior, so it is the RVs' information alone."""
    import dataclasses
    f = dataclasses.replace(fitter, light_ratio_prior=None) if fitter.light_ratio_prior is not None else fitter
    th0 = np.array([p[n] for n in f.names], float)
    i1, i2 = f.idx["K1"], f.idx["K2"]
    h = np.array([rel * p["K1"], rel * p["K2"]])

    def lp(d1, d2):
        th = th0.copy()
        th[i1] += d1
        th[i2] += d2
        return f.log_prob(th)

    f0 = lp(0, 0)
    H = np.empty((2, 2))
    H[0, 0] = (lp(h[0], 0) - 2 * f0 + lp(-h[0], 0)) / h[0] ** 2
    H[1, 1] = (lp(0, h[1]) - 2 * f0 + lp(0, -h[1])) / h[1] ** 2
    H[0, 1] = H[1, 0] = (lp(h[0], h[1]) - lp(h[0], -h[1]) - lp(-h[0], h[1])
                         + lp(-h[0], -h[1])) / (4 * h[0] * h[1])
    try:
        return np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        return np.full((2, 2), np.nan)


def diagnostic(fitter, p, sigma_e=MANN19_SIGMA_E, rho=0.0, floor=0.05, q_min=0.9, band="TESS"):
    """Predicted vs fitted TESS light ratio at the solution p, for summary.json:
    masses, q, the prediction and its error budget (prediction()), the error
    of Dm_pred from K1, K2 (sigma_dm_K, RVs only), the fitted Dm (mean over
    the band's sets and per set; sigma_dm_sectors = sd of the per-set values /
    sqrt(N)), the pull (Dm_fit - Dm_pred) / sqrt(sigma^2 + sigma_dm_K^2 +
    sigma_dm_sectors^2), the eclipse geometry and whether the system is
    eligible for the automatic prior (near twin: min(q, 1/q) > q_min; a
    partial eclipse; both masses inside the relation's range)."""
    from .physics import masses
    e = p["secosw"] ** 2 + p["sesinw"] ** 2
    inc = np.arccos(p["cosi"])
    m1, m2 = (float(x) for x in masses(p["P"], e, inc, p["K1"], p["K2"]))
    q = m2 / m1
    out = dict(band=band, M1=m1, M2=m2, q=q, q_twin=min(q, 1 / q))
    pred = prediction(m1, m2, sigma_e=sigma_e, rho=rho, floor=floor)
    out["prediction"] = pred
    dm_fit, per = fitted_dm(fitter, p, band)
    vals = np.array(list(per.values()))
    s_sec = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    out.update(dm_fit=dm_fit, L_fit=float(10 ** (-0.4 * dm_fit)) if np.isfinite(dm_fit) else float("nan"),
               dm_fit_per_set=per, sigma_dm_sectors=s_sec, k=float(p["k"]))
    geo = eclipse_geometry(p)
    out["geometry"] = geo
    why = []
    if not per:
        why.append(f"no {band} data")
    if out["q_twin"] <= q_min:
        why.append(f"not a near twin (min(q, 1/q) = {out['q_twin']:.3f} <= {q_min})")
    if not geo["partial"]:
        why.append("no partial eclipse (total/annular: k is constrained by the light curve)")
    if not pred["in_range"]:
        lo, hi = pred["mass_range"]
        why.append(f"a mass outside the Mann et al. 2019 range {lo:.3f}-{hi:.3f} Msun")
    out["eligible"] = not why
    out["eligible_reason"] = "; ".join(why) if why else (
        f"near twin (min(q, 1/q) = {out['q_twin']:.3f} > {q_min}) with partial eclipses, masses in range")
    if pred["in_range"] and per:
        C = _k_covariance(fitter, p)
        g = []
        for name in ("K1", "K2"):
            hi_p, lo_p = dict(p), dict(p)
            hi_p[name] *= 1 + 1e-3
            lo_p[name] *= 1 - 1e-3
            a = masses(p["P"], e, inc, hi_p["K1"], hi_p["K2"])
            b = masses(p["P"], e, inc, lo_p["K1"], lo_p["K2"])
            g.append((delta_tmag(*a) - delta_tmag(*b)) / (2e-3 * p[name]))
        g = np.array(g, float)
        s_k = float(np.sqrt(g @ C @ g)) if np.all(np.isfinite(C)) else float("nan")
        tot = float(np.sqrt(pred["sigma"] ** 2 + s_k**2 + s_sec**2))
        k1, k2 = p["K1"], p["K2"]
        out.update(sigma_K1=float(np.sqrt(C[0, 0])), sigma_K2=float(np.sqrt(C[1, 1])),
                   sigma_q=float(q * np.sqrt(C[0, 0] / k1**2 + C[1, 1] / k2**2 - 2 * C[0, 1] / (k1 * k2))),
                   sigma_dm_K=s_k, sigma_total=tot, pull=float((dm_fit - pred["dm_pred"]) / tot))
    return out
