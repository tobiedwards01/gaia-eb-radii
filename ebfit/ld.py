"""Theoretical limb-darkening coefficients, used as prior centres.

Power-2 law, I(mu)/I(1) = 1 - c (1 - mu^alpha), tabulated by Claret &
Southworth (2022, A&A 664, A128: ATLAS plane-parallel models, Teff >= 3500 K)
and Claret & Southworth (2023, A&A 674, A63: PHOENIX-COND spherical models,
Teff 2300-12000 K, solar metallicity), for the TESS and Gaia G passbands
(ebfit/data/ld_power2_claret_southworth.csv). M dwarfs need the PHOENIX grid.

Fitting is done in Maxted's (2018, A&A 616, A39) h1, h2 parametrisation,

    h1 = I(1/2) = 1 - c (1 - 2^-alpha),    h2 = I(1/2) - I(0) = c 2^-alpha,

because c and alpha are strongly correlated in light-curve fits while h1, h2
are nearly independent, so independent Gaussian priors on them are sensible.

Teff for the prior centre: from Gaia BP-RP through the Mamajek dwarf colour
sequence (ebfit/data/teff_bp_rp_mamajek.csv; Pecaut & Mamajek 2013), and for
the secondary from the fitted surface-brightness ratio J (black body at the
band's effective wavelength). That is crude, but the coefficients change
slowly with Teff, and the prior widths allow for it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
LD_TABLE = DATA / "ld_power2_claret_southworth.csv"
TEFF_TABLE = DATA / "teff_bp_rp_mamajek.csv"

# effective wavelengths [nm] for the black-body J -> Teff2 conversion
BAND_WAVELENGTH = {"TESS": 800.0, "G": 640.0, "BP": 520.0, "RP": 780.0}


# ------------------------------------------------------------ parametrisation
def power2_to_h(c, alpha):
    """(c, alpha) -> (h1, h2) of Maxted (2018)."""
    return 1 - c * (1 - 2.0 ** -alpha), c * 2.0 ** -alpha


def h_to_power2(h1, h2):
    """(h1, h2) -> (c, alpha). Needs h2 > 0 and h1 < 1 (then c > h2 > 0, alpha > 0);
    h2 > h1 is fine (c > 1, as tabulated for Teff below ~3250 K)."""
    c = 1 - h1 + h2
    with np.errstate(divide="ignore", invalid="ignore"):
        return c, np.log2(c / h2)


# ------------------------------------------------------------ tables
@lru_cache(maxsize=None)
def load_table(path=LD_TABLE):
    return pd.read_csv(path, comment="#")


def power2_coefficients(band, teff, logg, atmosphere="PHOENIX-COND", method="M1", feh=0.0,
                        clamp=False):
    """(c, alpha) interpolated bilinearly in (Teff, logg) on the tabulated grid
    (in h1, h2, which vary more smoothly). PHOENIX-COND exists for [M/H] = 0
    only; ATLAS at the nearest tabulated [M/H]. Outside the grid: raises,
    or with clamp=True uses the nearest valid grid point (see power2_lookup)."""
    c, alpha, _ = power2_lookup(band, teff, logg, atmosphere, method, feh, clamp)
    return c, alpha


def power2_lookup(band, teff, logg, atmosphere="PHOENIX-COND", method="M1", feh=0.0,
                  clamp=True):
    """As power2_coefficients, plus a dict describing what was done:
    teff, logg (requested), logg_used, teff_used (per bracketing logg row),
    clamped (bool) and notes (list of human-readable reasons).

    Interpolation: linear in Teff along each of the two logg rows that
    bracket logg (using the models that exist: the PHOENIX grid has holes,
    and interior holes are interpolated across), then linear in logg.
    With clamp=True a logg outside the grid is moved to the nearest grid
    edge, and a Teff outside the models of a row (outside the grid, or in a
    hole at the end of the row: low-logg rows stop at lower Teff) to the
    nearest Teff that row has; each case is listed in notes. Otherwise those
    cases raise ValueError."""
    tab = load_table()
    sel = (tab.band == band) & (tab.atmosphere == atmosphere)
    if atmosphere == "PHOENIX-COND":
        sel &= tab.method == method
    else:
        fehs = np.unique(tab.feh[sel])
        if fehs.size:
            sel &= tab.feh == fehs[np.argmin(np.abs(fehs - feh))]
    d = tab[sel]
    if d.empty:
        raise ValueError(f"no {atmosphere}/{method} limb darkening for band {band!r}")
    T = np.unique(d.teff)
    G = np.unique(d.logg)
    info = dict(band=band, teff=float(teff), logg=float(logg), clamped=False, notes=[])
    grid = f"{atmosphere} grid ({T[0]:.0f}-{T[-1]:.0f} K, logg {G[0]}-{G[-1]})"
    if not (T[0] <= teff <= T[-1] and G[0] <= logg <= G[-1]) and not clamp:
        raise ValueError(f"Teff={teff:.0f}, logg={logg:.2f} outside the {grid}")
    lg = float(np.clip(logg, G[0], G[-1]))
    if lg != logg:
        info["clamped"] = True
        info["notes"].append(f"logg {logg:.2f} outside the {grid}: using logg {lg:.2f}")
    h1, h2 = power2_to_h(d.c.to_numpy(), d.alpha.to_numpy())
    d = d.assign(h1=h1, h2=h2)
    j = int(np.clip(np.searchsorted(G, lg) - 1, 0, len(G) - 2))
    wg = (lg - G[j]) / (G[j + 1] - G[j])
    rows, used = [], {}
    for g, wgt in ((G[j], 1 - wg), (G[j + 1], wg)):
        r = d[d.logg == g].sort_values("teff")
        lo, hi = r.teff.iloc[0], r.teff.iloc[-1]
        tu = float(np.clip(teff, lo, hi))
        if tu != teff and wgt > 0:
            if not clamp:
                raise ValueError(f"Teff={teff:.0f} outside the {atmosphere} models at logg={g}")
            info["clamped"] = True
            info["notes"].append(f"Teff {teff:.0f} K outside the {atmosphere} models at logg {g} "
                                 f"({lo:.0f}-{hi:.0f} K): using {tu:.0f} K")
        if wgt > 0:
            used[f"{g:g}"] = tu
            k = np.searchsorted(r.teff.to_numpy(), tu)
            if 0 < k < len(r) and not np.isin(tu, r.teff) and                     np.any((T > r.teff.iloc[k - 1]) & (T < r.teff.iloc[k])):
                info["notes"].append(f"Teff {tu:.0f} K at logg {g} lies in a hole of the {atmosphere} "
                                     f"grid: interpolated between {r.teff.iloc[k - 1]:.0f} and "
                                     f"{r.teff.iloc[k]:.0f} K")
        rows.append([np.interp(tu, r.teff, r[h]) for h in ("h1", "h2")])
    h = (1 - wg) * np.array(rows[0]) + wg * np.array(rows[1])
    c, alpha = h_to_power2(*h)
    info.update(logg_used=lg, teff_used=used)
    return float(c), float(alpha), info


def teff_from_bp_rp(bp_rp):
    """Teff [K] of a main-sequence star with this (unreddened) Gaia BP-RP, from
    the Mamajek mean dwarf sequence (linear interpolation)."""
    d = load_table(TEFF_TABLE).sort_values("teff", ascending=False)
    d = d[d.teff >= 2500]                       # colour turns over below ~M9
    return float(np.interp(bp_rp, d.bp_rp.to_numpy(), d.teff.to_numpy()))


def _planck_ratio(T2, T1, lam_nm):
    x = 1.4387769e7 / lam_nm                    # h c / k in nm K
    return np.expm1(x / T1) / np.expm1(x / T2)


def component_teffs(teff_sys, J, k, band="TESS"):
    """Primary and secondary Teff from the system Teff (e.g. from BP-RP) and
    the surface-brightness ratio J in `band`: T2 from J = B(T2)/B(T1) at the
    band's effective wavelength, T1 such that the flux-weighted Teff of the
    pair (weights 1 and J k^2) equals teff_sys."""
    from scipy.optimize import brentq
    lam = BAND_WAVELENGTH.get(band, 700.0)

    def t2_of(t1):
        return brentq(lambda t2: _planck_ratio(t2, t1, lam) - J, 500.0, 1e5)

    def resid(t1):
        return (t1 + J * k**2 * t2_of(t1)) / (1 + J * k**2) - teff_sys

    t1 = brentq(resid, 0.3 * teff_sys, 3.0 * teff_sys)
    return float(t1), float(t2_of(t1))
