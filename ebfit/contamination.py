"""Physically based TESS third-light prior from Gaia DR3 neighbours.

SPOC's PDCSAP flux has had (1 - CROWDSAP) of the median aperture flux
subtracted as contamination (CROWDSAP from its PRF model and the TIC). If the
true contaminating fraction of the aperture flux is C, the PDCSAP light curve
of the binary is (f + l3) / (1 + l3) (model.combine_flux) with

    l3 = CROWDSAP / (1 - C) - 1        (pipeline.l3_from_contamination;
    C  = 1 - CROWDSAP / (1 + l3)        its inverse, pipeline.contamination_fraction)

so l3 < 0 when SPOC subtracted more than was there. This module estimates C
per TESS light-curve file, independently of the TIC: the Gaia DR3 sources
within SEARCH_RADIUS_ARCMIN are propagated with their proper motions to the
sector's mid-time, placed on the pixels with the APERTURE extension's WCS,
converted to TESS magnitudes, spread with a Gaussian PSF and summed over the
optimal-aperture pixels (bit 2 of the APERTURE image).

TESS magnitudes: the TIC-8 relation of Stassun et al. (2019, AJ 158, 138),
eq. (1), checked against the paper's text:

    T = G - 0.00522555 c^3 + 0.0891337 c^2 - 0.633923 c + 0.0324473,  c = G_BP - G_RP,

formally valid for -0.2 < c < 3.5 (scatter 0.006 mag; the paper puts the true
error at "at most 0.1 mag in most cases" and notes the relation "degrades
considerably for M dwarfs (c > 2)"); outside that range the polynomial is
extrapolated with 0.1 mag added in quadrature to the error, and without a
colour T = G - 0.430 (eq. 2) with a 0.6 mag error. Errors adopted here:
0.10 mag for c <= 2; 0.14 mag (0.1 (+) 0.1) for c > 2 (our choice: the paper
does not quantify the M-dwarf degradation) and outside the valid range;
0.6 mag without a colour; T = RP with 0.3 mag if G itself is missing (our
fallback, not TIC-8). No de-reddening (TIC-8 de-reddens first): extinction
moves G and the colour together, and is inside these errors for the nearby,
bright targets here.

PSF: a circular Gaussian. Its width is set per light-curve file so that the
fraction of the TARGET's flux inside the aperture equals SPOC's FLFRCSAP
(that is SPOC's own PRF-model value for this aperture, sector, camera and
CCD), i.e. the Gaussian reproduces the real PRF's enclosed flux at the
aperture scale, which is what sets how much of a neighbour's light falls in.
TIC-8 describes the TESS PSF as "typically 1-2 pixels in radius" (pixel 21");
the FLFRCSAP-matched sigma came out at 0.82-1.09 px (FWHM 1.9-2.6 px, 40-54")
for all 39 sector files of our five targets, consistent with that. Without
a usable FLFRCSAP, PSF_SIGMA_DEFAULT_PX (their median). Using SPOC's PRF (through FLFRCSAP)
but our own catalogue means C_true - (1 - CROWDSAP) isolates the catalogue
(the TIC vs Gaia DR3) rather than the PSF model.

Uncertainties: Monte Carlo over (i) each star's T error (common to all
sectors), (ii) the Gaussian's width, ln sigma perturbed by PSF_LNSIGMA_COMMON
(common: a Gaussian is not the PRF's shape) and PSF_LNSIGMA_SECTOR (per
sector: field-position changes of the PRF that one FLFRCSAP number does not
capture), (iii) a pointing / WCS offset of POINTING_SIGMA_PX per axis per
sector. The l3 draws are split into a part common to all sectors and an
independent per-sector part (sector_contamination), since averaging many
sectors must not shrink the shared catalogue / PSF-model error.

Gaia queries go to the ESA archive's TAP sync endpoint (ADQL, CSV): the
target's row first, then a plain CONTAINS(POINT, CIRCLE) cone around it (the
archive times out on complex cone joins). Results are cached to disk.
"""

from __future__ import annotations

import io
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import erf

GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_TABLE = "gaiadr3.gaia_source"
GAIA_COLUMNS = ("source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch", "phot_g_mean_mag",
                "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp")
SEARCH_RADIUS_ARCMIN = 2.5      # ~7 TESS pixels: a Gaussian of sigma <~ 1.2 px puts < 1e-5 of a
                                # star's light more than 5 px away, so beyond 2.5' only stars
                                # > 10 mag brighter than the target could matter
APERTURE_BIT = 2                # TESS APERTURE image: bit 2 (value 2) = in the optimal aperture
TESS_BTJD_ZERO_JD = 2457000.0

# TIC-8 (Stassun et al. 2019) eq. (1), cubic -> constant term, and its validity range
TIC8_COEFFS = (-0.00522555, 0.0891337, -0.633923, 0.0324473)
TIC8_COLOUR_RANGE = (-0.2, 3.5)
TIC8_NO_COLOUR_OFFSET = 0.430   # eq. (2): T = G - 0.430 (error 0.6 mag)
TMAG_SIGMA = 0.10               # TIC-8: true error "at most 0.1 mag in most cases"
TMAG_SIGMA_RED = 0.14           # c > 2 or outside the valid range: 0.1 (+) 0.1
TMAG_SIGMA_NO_COLOUR = 0.6
TMAG_SIGMA_RP_ONLY = 0.3        # no G: T = RP (our fallback)

PSF_SIGMA_DEFAULT_PX = 0.95     # without FLFRCSAP: median of the FLFRCSAP-matched values
PSF_SIGMA_RANGE_PX = (0.2, 4.0)
PSF_LNSIGMA_COMMON = 0.20       # +-20% on the Gaussian's width, shared by all sectors
PSF_LNSIGMA_SECTOR = 0.10       # +-10% per sector
POINTING_SIGMA_PX = 0.10        # per axis per sector (~2")
N_DRAWS = 400


# ----------------------------------------------------------------- Gaia
def tap_query(adql: str, timeout=60.0, url=GAIA_TAP_SYNC) -> pd.DataFrame:
    """Run a synchronous ADQL query; the result as a DataFrame (CSV)."""
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv",
                                       QUERY=adql)).encode()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "ebfit-contamination"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode()
    return pd.read_csv(io.StringIO(text))


def query_neighbours(source_id: int, radius_arcmin=SEARCH_RADIUS_ARCMIN, cache_dir=None,
                     timeout=60.0, refresh=False) -> pd.DataFrame:
    """Gaia DR3 sources within radius_arcmin of `source_id` (the target
    included, flagged by column is_target). Cached as
    cache_dir/gaia_neighbours_<id>_r<radius>_cache.csv (gitignored data/*_cache.csv)."""
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"gaia_neighbours_{int(source_id)}_r{radius_arcmin:g}_cache.csv"
        if cache.exists() and not refresh:
            return pd.read_csv(cache)
    cols = ", ".join(GAIA_COLUMNS)
    t = tap_query(f"SELECT {cols} FROM {GAIA_TABLE} WHERE source_id = {int(source_id)}", timeout)
    if not len(t):
        raise LookupError(f"Gaia DR3 source {source_id} not found")
    ra0, dec0 = float(t.ra.iloc[0]), float(t.dec.iloc[0])
    nb = tap_query(f"SELECT {cols} FROM {GAIA_TABLE} WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
                   f"CIRCLE('ICRS', {ra0!r}, {dec0!r}, {radius_arcmin / 60.0!r}))", timeout)
    if not (nb.source_id == int(source_id)).any():
        nb = pd.concat([t, nb], ignore_index=True)
    nb["is_target"] = nb.source_id == int(source_id)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        nb.to_csv(cache, index=False)
    return nb


def propagate(ra, dec, pmra, pmdec, ref_epoch, epoch):
    """Positions [deg] at `epoch` (Julian year) from Gaia's at ref_epoch,
    linear in the proper motion (pmra = mu_alpha* = mu_alpha cos dec, mas/yr);
    no proper motion (2-parameter solutions): unchanged. Parallax ignored
    (< 0.1" for these stars, against 21" pixels)."""
    dt = np.asarray(epoch, float) - np.asarray(ref_epoch, float)
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    dec = np.asarray(dec, float)
    dec_new = dec + pmdec * dt / 3.6e6
    ra_new = np.asarray(ra, float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
    return ra_new, dec_new


def btjd_to_jyear(btjd):
    return 2000.0 + (np.asarray(btjd, float) + TESS_BTJD_ZERO_JD - 2451545.0) / 365.25


# ----------------------------------------------------------------- magnitudes
def tess_mag(g, bp_rp, rp=None):
    """(T, sigma_T, method) arrays from Gaia G, BP - RP (and RP), with the
    TIC-8 relation (Stassun et al. 2019, eqs. 1-2; see the module doc for
    the errors). method: 'tic8', 'tic8_extrapolated', 'g_offset' (no
    colour), 'rp' (no G), 'none' (no usable magnitude: T = NaN)."""
    g = np.atleast_1d(np.asarray(g, float))
    c = np.atleast_1d(np.asarray(bp_rp, float))
    rp = np.full(g.shape, np.nan) if rp is None else np.atleast_1d(np.asarray(rp, float))
    a3, a2, a1, a0 = TIC8_COEFFS
    T = np.full(g.shape, np.nan)
    sig = np.full(g.shape, np.nan)
    meth = np.full(g.shape, "none", dtype=object)
    hasg, hasc = np.isfinite(g), np.isfinite(c)
    m = hasg & hasc
    T[m] = g[m] + a3 * c[m] ** 3 + a2 * c[m] ** 2 + a1 * c[m] + a0
    inside = m & (c > TIC8_COLOUR_RANGE[0]) & (c < TIC8_COLOUR_RANGE[1])
    meth[inside], meth[m & ~inside] = "tic8", "tic8_extrapolated"
    sig[m] = np.where(inside[m] & (c[m] <= 2.0), TMAG_SIGMA, TMAG_SIGMA_RED)
    m = hasg & ~hasc
    T[m], sig[m], meth[m] = g[m] - TIC8_NO_COLOUR_OFFSET, TMAG_SIGMA_NO_COLOUR, "g_offset"
    m = ~hasg & np.isfinite(rp)
    T[m], sig[m], meth[m] = rp[m], TMAG_SIGMA_RP_ONLY, "rp"
    return T, sig, meth


# ----------------------------------------------------------------- aperture
def read_aperture(path) -> dict:
    """From a SPOC light-curve file: sector, the optimal-aperture mask
    (bit APERTURE_BIT of the APERTURE image, [row, col]), its WCS, CROWDSAP,
    FLFRCSAP, the mid-time (BTJD and Julian year) and the exposure time [s]."""
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(path) as h:
        h0, h1, h2 = h[0].header, h[1].header, h["APERTURE"].header
        img = np.asarray(h["APERTURE"].data)
        wcs = WCS(h2)
    tmid = 0.5 * (float(h1["TSTART"]) + float(h1["TSTOP"]))
    num = lambda v: float(v) if v is not None else float("nan")  # noqa: E731
    texp = h1.get("TIMEDEL")
    return dict(file=str(path), sector=int(h0.get("SECTOR", h1.get("SECTOR", -1))),
                mask=(img & APERTURE_BIT) > 0, wcs=wcs, crowdsap=num(h1.get("CROWDSAP")),
                flfrcsap=num(h1.get("FLFRCSAP")), tmid_btjd=tmid, epoch=float(btjd_to_jyear(tmid)),
                exptime_s=num(texp) * 86400.0 if texp is not None else float("nan"))


def aperture_fractions(x, y, sigma, mask):
    """Fraction of each star's flux inside the aperture `mask` ([row, col])
    for a circular Gaussian PSF of width sigma [px] centred at pixel
    coordinates (x = column, y = row; 0-based, pixel centres at integers):
    the PSF integrated exactly over each aperture pixel (a product of erf
    differences) and summed. x, y: scalars or arrays (one value per star);
    sigma: a scalar or one per star."""
    rows, cols = np.nonzero(np.asarray(mask, bool))
    x = np.atleast_1d(np.asarray(x, float))[:, None]
    y = np.atleast_1d(np.asarray(y, float))[:, None]
    s = np.sqrt(2.0) * np.atleast_1d(np.asarray(sigma, float))[:, None] * np.ones_like(x)
    fx = 0.5 * (erf((cols + 0.5 - x) / s) - erf((cols - 0.5 - x) / s))
    fy = 0.5 * (erf((rows + 0.5 - y) / s) - erf((rows - 0.5 - y) / s))
    return np.sum(fx * fy, axis=1)


def match_psf_sigma(x, y, mask, frac, lo=PSF_SIGMA_RANGE_PX[0], hi=PSF_SIGMA_RANGE_PX[1]):
    """Gaussian width [px] for which a star at (x, y) has the fraction `frac`
    of its flux in the aperture (the enclosed fraction falls with sigma);
    None if frac is not finite or no width in [lo, hi] gives it."""
    if not np.isfinite(frac) or not 0 < frac < 1:
        return None
    fun = lambda s: float(aperture_fractions(x, y, s, mask)[0]) - frac  # noqa: E731
    if fun(lo) < 0 or fun(hi) > 0:
        return None
    return float(brentq(fun, lo, hi, xtol=1e-4))


def contamination(T, x, y, is_target, sigma, mask):
    """True contaminating fraction of the aperture flux, sum(others) /
    (target + sum(others)), for stars of TESS magnitudes T at pixel (x, y),
    Gaussian PSF width sigma [px]. Stars with T = NaN are left out. Also
    returns the target's enclosed fraction and each star's flux in the
    aperture relative to the target's total flux."""
    T, is_target = np.asarray(T, float), np.asarray(is_target, bool)
    ok = np.isfinite(T)
    flux = np.where(ok, 10 ** (-0.4 * (np.where(ok, T, 0) - T[is_target][0])), 0.0)
    fin = flux * aperture_fractions(x, y, sigma, mask)
    tgt = float(fin[is_target].sum())
    oth = float(fin[~is_target].sum())
    return oth / (tgt + oth), float(aperture_fractions(x[is_target], y[is_target], sigma, mask)[0]), fin


def l3_from_contamination(crowdsap, C):
    """Third light l3 (model.combine_flux convention) in PDCSAP flux that had
    (1 - crowdsap) of the aperture flux subtracted when the true contaminating
    fraction is C: l3 = crowdsap / (1 - C) - 1. Inverse of
    pipeline.contamination_fraction. Derivation: aperture flux A = (1 - C) F f
    + C F for binary flux f (1 out of eclipse) and F the median aperture flux;
    PDCSAP ~ A - (1 - crowdsap) F = (1 - C) [f + (C + crowdsap - 1) / (1 - C)],
    i.e. (f + l3) / (1 + l3) after normalisation, l3 = (C + crowdsap - 1) / (1 - C)."""
    return np.asarray(crowdsap, float) / (1.0 - np.asarray(C, float)) - 1.0


# ----------------------------------------------------------------- per sector
def sector_contamination(lc_files, source_id, neighbours: pd.DataFrame | None = None,
                         cache_dir=None, radius_arcmin=SEARCH_RADIUS_ARCMIN, n_draws=N_DRAWS,
                         seed=1, timeout=60.0, verbose=False):
    """C_true and the implied l3 for each light-curve file.

    Returns (rows, info): rows a DataFrame, one per file, with sector, file,
    exptime_s, crowdsap, flfrcsap, psf_sigma_px (nominal), psf_matched (True:
    from FLFRCSAP), C_true (nominal), C_sigma, l3_implied (nominal), l3_sigma
    (total), l3_sigma_indep (the per-sector part), frac_target (enclosed
    fraction of the target, nominal), n_stars (Gaia sources with any flux in
    the aperture above 1e-5 of the target's), top_contaminants (source_id:
    flux in the aperture / the target's flux, the largest three); info a dict
    with l3_sigma_common (the part shared by all files), the target's Gaia
    row, n_neighbours and the error model's settings.

    neighbours: query_neighbours' result (queried, and cached under
    cache_dir, if None)."""
    if neighbours is None:
        neighbours = query_neighbours(source_id, radius_arcmin, cache_dir, timeout)
    nb = neighbours.reset_index(drop=True)
    is_t = (nb.source_id == int(source_id)).to_numpy()
    if is_t.sum() != 1:
        raise ValueError(f"target {source_id} not (uniquely) in the neighbour table")
    T0, sT, meth = tess_mag(nb.phot_g_mean_mag, nb.bp_rp, nb.phot_rp_mean_mag)
    rng = np.random.default_rng(seed)
    n = len(nb)
    dmag = rng.normal(size=(n_draws, n)) * np.nan_to_num(sT)     # common to all files
    lnpsf_c = rng.normal(size=n_draws) * PSF_LNSIGMA_COMMON
    aps = [read_aperture(f) for f in lc_files]
    rows, l3_draws = [], []
    for ap in aps:
        ra, dec = propagate(nb.ra, nb.dec, nb.pmra, nb.pmdec, nb.ref_epoch, ap["epoch"])
        x, y = ap["wcs"].world_to_pixel_values(ra, dec)
        x, y = np.asarray(x, float), np.asarray(y, float)
        mask = ap["mask"]
        if not mask.any():
            continue
        s0 = match_psf_sigma(x[is_t][0], y[is_t][0], mask, ap["flfrcsap"])
        matched = s0 is not None
        s0 = s0 if matched else PSF_SIGMA_DEFAULT_PX
        C0, ft, fin = contamination(T0, x, y, is_t, s0, mask)
        l30 = float(l3_from_contamination(ap["crowdsap"], C0))
        # Monte Carlo: magnitudes and the common PSF factor shared, the rest per file
        lnpsf_s = rng.normal(size=n_draws) * PSF_LNSIGMA_SECTOR
        dxy = rng.normal(size=(n_draws, 2)) * POINTING_SIGMA_PX
        Cd = np.empty(n_draws)
        for d in range(n_draws):
            Cd[d] = contamination(T0 + dmag[d], x + dxy[d, 0], y + dxy[d, 1], is_t,
                                  s0 * np.exp(lnpsf_c[d] + lnpsf_s[d]), mask)[0]
        l3d = l3_from_contamination(ap["crowdsap"], Cd)
        l3_draws.append(l3d)
        rel = fin                        # flux in the aperture / the target's total flux
        order = [i for i in np.argsort(-rel) if not is_t[i]][:3]
        rows.append(dict(sector=ap["sector"], file=ap["file"], exptime_s=ap["exptime_s"],
                         crowdsap=ap["crowdsap"], flfrcsap=ap["flfrcsap"], epoch=ap["epoch"],
                         psf_sigma_px=float(s0), psf_matched=bool(matched), frac_target=ft,
                         C_true=float(C0), C_sigma=float(np.std(Cd)), l3_implied=l30,
                         l3_sigma=float(np.std(l3d)),
                         n_stars=int(np.sum((rel > 1e-5) & ~is_t)),
                         top_contaminants={str(int(nb.source_id[i])): float(rel[i]) for i in order
                                           if rel[i] > 0}))
    out = pd.DataFrame(rows)
    sig_c = 0.0
    if l3_draws:
        L = np.array(l3_draws).T                       # draws x files
        cov = np.atleast_2d(np.cov(L, rowvar=False, ddof=0))
        k = cov.shape[0]
        sig_c = float(np.sqrt(max(np.mean(cov[~np.eye(k, dtype=bool)]), 0.0))) if k > 1 else \
            float(np.sqrt(cov[0, 0]))                  # one file: all of it is "common"
        out["l3_sigma_indep"] = np.sqrt(np.clip(np.diag(cov) - sig_c ** 2, 0.0, None))
    tgt = nb[is_t].iloc[0]
    info = dict(l3_sigma_common=sig_c, n_neighbours=int(n - 1), radius_arcmin=radius_arcmin,
                target=dict(source_id=int(tgt.source_id), ra=float(tgt.ra), dec=float(tgt.dec),
                            pmra=float(tgt.pmra), pmdec=float(tgt.pmdec),
                            G=float(tgt.phot_g_mean_mag), bp_rp=float(tgt.bp_rp),
                            T=float(T0[is_t][0]), T_method=str(meth[is_t][0])),
                error_model=dict(psf_lnsigma_common=PSF_LNSIGMA_COMMON,
                                 psf_lnsigma_sector=PSF_LNSIGMA_SECTOR,
                                 pointing_sigma_px=POINTING_SIGMA_PX, n_draws=n_draws,
                                 tmag="TIC-8, Stassun et al. 2019 eq. 1-2"))
    if verbose and len(out):
        print(f"  Gaia DR3 contamination ({n - 1} neighbours within {radius_arcmin:g}'; target "
              f"T = {info['target']['T']:.2f}):")
        for _, r in out.iterrows():
            print(f"    s{r.sector:<3d} C_true {100 * r.C_true:5.2f} +- {100 * r.C_sigma:4.2f}%  "
                  f"CROWDSAP {r.crowdsap:.4f}  l3_implied {r.l3_implied:+.4f} +- {r.l3_sigma:.4f}  "
                  f"PSF sigma {r.psf_sigma_px:.2f} px{'' if r.psf_matched else ' (default)'}")
    return out, info
