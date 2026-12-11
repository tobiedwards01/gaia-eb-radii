"""Glue: data frames -> fitter -> initial guess -> MCMC -> results on disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import fit, model
from .contamination import l3_from_contamination  # noqa: F401  (inverse of contamination_fraction)


def make_fitter(phot_frames: dict, rv_frame: pd.DataFrame | None, cfg, priors=None,
                fit_l3=(), fit_ld=(), band_options=None, **fitter_kw):
    """phot_frames: {set_name: DataFrame(time_btjd, flux, flux_err, band)}, plus
    optional columns win, xwin (eclipse windows, see eclipse_window_sets) and
    exptime_s (exposure time [s], see add_exposure_times: the model is then
    averaged over the exposure with supersample_factor sub-samples).
    fit_l3: bands whose third light is a free parameter; fit_ld: bands with
    free limb darkening shared by both stars. band_options: {band: dict of
    BandSettings fields} overriding the config defaults (cfg.LD_LAW,
    cfg.J_PER_SET, cfg.L3_PER_SET, cfg.BASELINE_DEG, ...)."""
    phot = []
    for name, df in phot_frames.items():
        if not len(df):
            continue
        win = df.win.to_numpy(int) if "win" in df else None
        xwin = df.xwin.to_numpy(float) if "xwin" in df else None
        texp_s = float(np.nanmedian(df.exptime_s)) if "exptime_s" in df else 0.0
        texp_s = texp_s if np.isfinite(texp_s) else 0.0
        crowd, l3g, l3g_sig, l3g_w = (_col_median(df, c) for c in
                                      ("crowdsap", "l3_gaia", "l3_gaia_sigma", "l3_gaia_weight"))
        phot.append(fit.PhotSet(name, str(df.band.iloc[0]), df.time_btjd.to_numpy(float),
                                df.flux.to_numpy(float), df.flux_err.to_numpy(float), win, xwin,
                                texp=texp_s / 86400.0, nsub=supersample_factor(texp_s, cfg),
                                crowdsap=crowd, l3_gaia=l3g, l3_gaia_sigma=l3g_sig,
                                l3_gaia_weight=l3g_w if np.isfinite(l3g_w) else 1.0))
    # bands with a Gaia-based third light (columns l3_gaia*, attached by gaia_l3_prior's
    # caller only when the prior is in use): the band l3 becomes a common offset whose
    # prior width is the error shared by all sectors (l3_gaia_sigma_common)
    gaia_common = {}
    for name, df in phot_frames.items():
        if len(df) and np.isfinite(_col_median(df, "l3_gaia")):
            gaia_common.setdefault(str(df.band.iloc[0]), []).append(
                _col_median(df, "l3_gaia_sigma_common"))
    rv = None
    if rv_frame is not None and len(rv_frame):
        rv = fit.RVSet(*(rv_frame[c].to_numpy(float) for c in
                         ("time_btjd", "rv1", "rv1_err", "rv2", "rv2_err")))
    bands = {}
    band_options = band_options or {}
    for p in phot:
        if p.band in bands:
            continue
        ld1, ld2 = cfg.LIMB_DARKENING.get(p.band, ((0.5, 0.2), (0.5, 0.2)))
        kw = dict(ld1=ld1, ld2=ld2, l3=cfg.THIRD_LIGHT.get(p.band, 0.0),
                  fit_l3=p.band in fit_l3, fit_ld=p.band in fit_ld,
                  l3_sigma=getattr(cfg, "THIRD_LIGHT_PRIOR_SIGMA", fit.L3_PRIOR_SIGMA),
                  j_per_set=getattr(cfg, "J_PER_SET", {}).get(p.band, False),
                  l3_per_set=getattr(cfg, "L3_PER_SET", {}).get(p.band, False),
                  l3_set_sigma=getattr(cfg, "L3_SET_PRIOR_SIGMA", fit.L3_SET_PRIOR_SIGMA),
                  baseline_deg=getattr(cfg, "BASELINE_DEG", 2))
        if p.band in gaia_common:
            sig = np.nanmax(np.fmax(gaia_common[p.band], getattr(cfg, "L3_GAIA_SIGMA_FLOOR", 0.0)))
            kw.update(l3_from_gaia=True, l3=0.0, l3_sigma=float(sig))   # offset prior: 0 +- sig
        kw.update(band_options.get(p.band, {}))
        bands[p.band] = fit.BandSettings(**kw)
    return fit.EBFitter(phot, rv, bands, priors or {},
                        rv_outliers=getattr(cfg, "RV_OUTLIERS", True), **fitter_kw)


def _col_median(df, col):
    """nanmedian of column col of df, NaN if absent or all NaN."""
    if col not in df or not df[col].notna().any():
        return float("nan")
    return float(np.nanmedian(df[col].to_numpy(float)))


def fill_guess(fitter: fit.EBFitter, g: dict, strict=True):
    """A starting dict with every parameter of `fitter`: values in g are kept;
    per-set parameters missing from g (e.g. after splitting a band into
    sectors) start from the band's value (J_<band>, l3_<band>; initial_guess
    stores those too), the data (norm, jitter) or the band settings (LD)."""
    out = {n: g[n] for n in fitter.names if n in g}
    for s in fitter.phot:
        b = fitter.bands[s.band]
        J = g.get(f"J_{s.band}", np.median([v for k, v in g.items() if k.startswith("J_")]
                                            or [0.8]))
        out.setdefault(f"J_{s.name}", J)
        out.setdefault(f"l3_{s.band}", b.l3)
        gl3 = fitter.gaia_l3(s)      # Gaia-based l3: the band value is an offset from it
        off = g.get(f"l3_{s.band}", b.l3)
        out.setdefault(f"l3_{s.name}", gl3[0] + gl3[2] * off if gl3 else off)
        out.setdefault(f"norm_{s.name}", float(np.median(s.flux)))
        out.setdefault(f"lnjit_{s.name}", float(np.log(0.1 * np.median(s.err))))
        for n, v in b.ld_start(s.band).items():
            out.setdefault(n, v)
    if not strict:                   # e.g. before the shape parameters are drawn
        return {**g, **out}
    missing = [n for n in fitter.names if n not in out]
    if missing:
        raise ValueError(f"Initial guess missing: {missing}")
    return {n: out[n] for n in fitter.names}


def supersample_factor(texp_s, cfg=None):
    """Sub-samples per exposure for an exposure time texp_s [s]: 1 (no
    smearing) up to cfg.EXPOSURE_UNSMEARED_MAX_S (20 s: TESS fast cadence;
    Gaia's per-CCD integrations are ~4 s), else cfg.EXPOSURE_SUBSAMPLES_PER_120S
    (5) per 120 s, at least 2: 5 for TESS 2-min data, 9 for 200 s and 75 for
    30-min FFIs. The midpoint-rule error falls as 1/nsub^2."""
    short = getattr(cfg, "EXPOSURE_UNSMEARED_MAX_S", 20.0)
    n120 = getattr(cfg, "EXPOSURE_SUBSAMPLES_PER_120S", 5)
    if not np.isfinite(texp_s) or texp_s <= short:
        return 1
    return int(max(2, np.ceil(n120 * texp_s / 120.0 - 1e-9)))


def add_exposure_times(df: pd.DataFrame, column="exptime_s"):
    """df with a column of exposure times [s]. Values already there (from the
    light-curve headers: tess_io.read_lightcurve, attach_sector_headers) are
    kept; missing ones are filled per sector (if there is a sector column)
    with the median time step. TESS co-adds 2-s frames over the whole
    cadence, so the light is smeared over the full cadence interval."""
    t = df.time_btjd.to_numpy(float)
    out = (df[column].to_numpy(float).copy() if column in df else np.full(len(df), np.nan))
    keys = df.sector.to_numpy() if "sector" in df else np.zeros(len(df))
    for k in pd.unique(keys):
        m = (keys == k) & ~np.isfinite(out)
        tt = np.sort(t[keys == k])
        if m.any() and tt.size > 1:
            out[m] = 86400.0 * float(np.median(np.diff(tt)))
    return df.assign(**{column: out})


def attach_sector_headers(df: pd.DataFrame, headers: pd.DataFrame, rtol=0.1):
    """Copy exptime_s, crowdsap and flfrcsap from light-curve headers
    (tess_io.sector_headers) into df, for light curves saved without them.
    A sector can have several files (2-min and 20-s): the one whose cadence
    matches the median time step of that sector's data (within rtol) is used;
    sectors without a match are left alone (add_exposure_times then uses the
    median time step). Columns already in df are kept where finite."""
    if headers is None or not len(headers) or "sector" not in df:
        return df
    cols = ("exptime_s", "crowdsap", "flfrcsap")
    vals = {c: (df[c].to_numpy(float).copy() if c in df else np.full(len(df), np.nan)) for c in cols}
    sector = df.sector.to_numpy()
    t = df.time_btjd.to_numpy(float)
    for sec in pd.unique(sector):
        m = sector == sec
        tt = np.sort(t[m])
        h = headers[headers.sector == sec]
        if tt.size < 2 or not len(h):
            continue
        dt = 86400.0 * float(np.median(np.diff(tt)))
        dev = np.abs(h.exptime_s.to_numpy(float) - dt)
        if not np.isfinite(dev).any():
            continue                    # only NaN header rows
        j = int(np.nanargmin(dev))      # NaN rows are never chosen
        if not abs(h.exptime_s.iloc[j] - dt) <= rtol * dt:
            continue
        for c in cols:
            fill = m & ~np.isfinite(vals[c])
            vals[c][fill] = float(h[c].iloc[j])
    return df.assign(**vals)


def contamination_fraction(crowdsap, l3):
    """True fraction of the aperture flux from other sources implied by a
    third light l3 fitted to PDCSAP flux with SPOC's CROWDSAP: 1 - c / (1 + l3)
    (SPOC assumed 1 - c). Inverse of l3_from_contamination (derivation there)."""
    return 1 - np.asarray(crowdsap, float) / (1 + np.asarray(l3, float))


class GaiaL3Error(RuntimeError):
    """The Gaia-based l3 could not be computed (raised with require=True)."""


def gaia_l3_prior(df: pd.DataFrame, raw_dir, source_id, cfg, cache_dir=None, verbose=True,
                  neighbours=None, require=False):
    """Per-sector Gaia DR3 third light (ebfit.contamination) for the TESS
    frame df (column sector). Used as a DIAGNOSTIC always (when possible) and
    as the fit's l3 prior when the driver says so.

    Returns (df_prior, info): df_prior is df plus the columns that switch the
    prior on in make_fitter: l3_gaia (l3 implied by the true contamination
    C_true and the sector's CROWDSAP), l3_gaia_sigma (the sector's
    independent error, at least cfg.L3_GAIA_SET_SIGMA_FLOOR), l3_gaia_weight
    (the sector's sensitivity to the one common offset: its loading on the
    common error / the median loading) and l3_gaia_sigma_common (the common
    offset's prior width: the median loading, at least
    cfg.L3_GAIA_SIGMA_FLOOR); NaN for sectors without a usable value. info:
    the per-sector values for summary.json (prior_sigma_total = sqrt(indep^2 +
    (weight x sigma_common)^2)). With several light-curve files for a sector
    the one whose CROWDSAP matches df's is used.

    On failure (offline, no light-curve files, no usable sector, ...):
    (df unchanged, None), or GaiaL3Error with require=True. Sectors whose
    files fail are left out (NaN), the others are unaffected."""
    from pathlib import Path as _P
    from . import contamination as cm

    def fail(msg):
        if require:
            raise GaiaL3Error(msg)
        if verbose:
            print(f"  Gaia l3: {msg}: not available (CROWDSAP-based l3 prior)")
        return df, None
    files = sorted(_P(raw_dir).rglob("*_lc.fits")) if raw_dir is not None else []
    if not files or "sector" not in df:
        return fail("no TESS light-curve files (APERTURE extensions) found")
    try:
        rows, info = cm.sector_contamination(
            files, source_id, neighbours=neighbours, cache_dir=cache_dir,
            radius_arcmin=getattr(cfg, "L3_GAIA_SEARCH_ARCMIN", cm.SEARCH_RADIUS_ARCMIN),
            timeout=getattr(cfg, "L3_GAIA_TIMEOUT_S", 60.0), verbose=False)
    except Exception as err:   # network, archive or catalogue problems
        return fail(f"failed ({type(err).__name__}: {err})")
    for f in info.get("failed_files", []):
        if verbose:
            print(f"  WARNING: Gaia l3: {_P(f['file']).name} not used: {f['problem']}")
    if not len(rows) or not rows.ok.any():
        return fail("no light-curve file gave a usable contamination")
    rows = rows[rows.ok.astype(bool)]
    floor_c = float(getattr(cfg, "L3_GAIA_SIGMA_FLOOR", 0.0))
    floor_s = float(getattr(cfg, "L3_GAIA_SET_SIGMA_FLOOR", 0.0))
    sig_common = float(np.fmax(info["l3_sigma_common"], floor_c))
    ref = info["l3_sigma_common"]
    crowd = (df.groupby("sector").crowdsap.median() if "crowdsap" in df else pd.Series(dtype=float))
    per = {}
    for sec in pd.unique(df.sector):
        r = rows[rows.sector == int(sec)]
        if not len(r):
            continue
        c = crowd.get(sec, np.nan)
        rc = r.crowdsap.to_numpy(float)
        j = int(np.nanargmin(np.abs(rc - c))) if np.isfinite(c) and np.isfinite(rc).any() else 0
        r = r.iloc[j]
        load = float(r.l3_sigma_common)
        w = load / ref if np.isfinite(ref) and ref > 0 and np.isfinite(load) else 1.0
        sig_set = float(np.fmax(r.l3_sigma_indep, floor_s))
        vals = (float(r.l3_implied), sig_set, w)
        if not np.isfinite(vals).all():
            continue
        per[int(sec)] = dict(C_true=float(r.C_true), C_sigma=float(r.C_sigma),
                             crowdsap=float(r.crowdsap), flfrcsap=float(r.flfrcsap),
                             l3_implied=float(r.l3_implied), l3_sigma=float(r.l3_sigma),
                             l3_sigma_indep=float(r.l3_sigma_indep), l3_sigma_common_mc=load,
                             common_weight=float(w), prior_sigma_set=sig_set,
                             prior_sigma_total=float(np.hypot(sig_set, w * sig_common)),
                             psf_sigma_px=float(r.psf_sigma_px), psf_matched=bool(r.psf_matched),
                             frac_target=float(r.frac_target), n_stars=int(r.n_stars),
                             top_contaminants=r.top_contaminants, file=_P(r.file).name)
    if not per:
        return fail("no sector of the fit has a usable Gaia contamination")
    sec = df.sector.to_numpy()
    get = lambda k: np.array([per.get(int(s), {}).get(k, np.nan) for s in sec], float)  # noqa: E731
    df_prior = df.assign(l3_gaia=get("l3_implied"), l3_gaia_sigma=get("prior_sigma_set"),
                         l3_gaia_weight=get("common_weight"),
                         l3_gaia_sigma_common=np.where(np.isfinite(get("l3_implied")), sig_common,
                                                       np.nan))
    miss = sorted({int(s) for s in sec} - set(per))
    if require and miss:
        raise GaiaL3Error(f"no Gaia l3 for sector(s) {miss}")
    out = dict(per_sector=per, l3_sigma_common_mc=float(info["l3_sigma_common"]),
               prior_sigma_common=sig_common, sigma_floors=dict(common=floor_c, per_set=floor_s),
               missing_sectors=miss, failed_files=info.get("failed_files", []),
               tap_overflow=info.get("tap_overflow"),
               n_neighbours=info["n_neighbours"], radius_arcmin=info["radius_arcmin"],
               target=info["target"], error_model=info["error_model"])
    if verbose:
        print(f"  Gaia DR3 third light ({info['n_neighbours']} neighbours within "
              f"{info['radius_arcmin']:g}'; target T {info['target']['T']:.3f} from "
              f"{info['target']['T_method']}; common error {sig_common:.4f}):")
        for s, v in sorted(per.items()):
            print(f"    s{s:<3d} C_true {100 * v['C_true']:5.2f} +- {100 * v['C_sigma']:4.2f}%, CROWDSAP "
                  f"{v['crowdsap']:.4f} -> l3_implied {v['l3_implied']:+.4f} +- {v['prior_sigma_set']:.4f} "
                  f"(indep) + {v['common_weight']:.2f} x common")
        if miss:
            print(f"    no Gaia l3 for sector(s) {miss}")
    return df_prior, out


def gaia_l3_tension(per_sector: dict, l3_fit: dict, sigma_common: float):
    """Fitted TESS l3 against the Gaia l3_implied. per_sector: gaia_l3_prior's
    info["per_sector"]; l3_fit: {sector: l3 the sector's model used};
    sigma_common: the common offset's width. With r_s = l3_fit - l3_implied,
    D = diag(prior_sigma_set^2) and w the common weights:
    pulls r_s / prior_sigma_total; the common offset (fit - Gaia) delta =
    sum(w r / D) / sum(w^2 / D) +- 1 / sqrt(sum(w^2 / D)) and its tension
    delta / sqrt(sigma_common^2 + err^2); the sector scatter about it,
    chi2_scatter = sum((r - w delta)^2 / D) with n - 1 degrees of freedom;
    and chi2 = r^T (D + sigma_common^2 w w^T)^-1 r (n dof). None if no sector."""
    from scipy.stats import chi2 as chi2_dist
    secs = sorted(s for s in per_sector if s in l3_fit and np.isfinite(l3_fit[s]))
    if not secs:
        return None
    r = np.array([l3_fit[s] - per_sector[s]["l3_implied"] for s in secs])
    d = np.array([per_sector[s]["prior_sigma_set"] for s in secs]) ** 2
    w = np.array([per_sector[s]["common_weight"] for s in secs])
    tot = np.array([per_sector[s]["prior_sigma_total"] for s in secs])
    pulls = r / tot
    a = float(np.sum(w * w / d))
    delta = float(np.sum(w * r / d) / a) if a > 0 else float("nan")
    delta_err = float(1 / np.sqrt(a)) if a > 0 else float("nan")
    n = len(secs)
    chi2_sc = float(np.sum((r - w * delta) ** 2 / d))
    cov = np.diag(d) + sigma_common ** 2 * np.outer(w, w)
    chi2_all = float(r @ np.linalg.solve(cov, r))
    k = int(np.argmax(np.abs(pulls)))
    return dict(sectors=secs, pulls={int(s): float(p) for s, p in zip(secs, pulls)},
                max_abs_pull=float(abs(pulls[k])), max_pull_sector=int(secs[k]),
                common_offset=delta, common_offset_err=delta_err,
                common_offset_tension=float(delta / np.hypot(sigma_common, delta_err)),
                chi2_scatter=chi2_sc, dof_scatter=n - 1,
                p_scatter=float(chi2_dist.sf(chi2_sc, n - 1)) if n > 1 else float("nan"),
                chi2=chi2_all, dof=n, p=float(chi2_dist.sf(chi2_all, n)))


def gaia_l3_tension_line(t: dict, prior_used: bool, reason: str) -> str:
    """One-line summary of gaia_l3_tension's result."""
    return (f"  Gaia l3 tension: {len(t['sectors'])} sector(s); common offset (fit - Gaia) "
            f"{t['common_offset']:+.4f} +- {t['common_offset_err']:.4f} "
            f"({t['common_offset_tension']:+.1f} sigma); sector scatter chi2 {t['chi2_scatter']:.1f}"
            f"/{t['dof_scatter']}; max |pull| {t['max_abs_pull']:.1f} (s{t['max_pull_sector']}); "
            f"Gaia prior {'USED' if prior_used else 'not used'} ({reason})")


def crowding_summary(df: pd.DataFrame, warn_below=0.9, verbose=True):
    """Per sector, SPOC's CROWDSAP (fraction of the aperture flux from the
    target; PDCSAP has had the rest subtracted) and FLFRCSAP, from columns of
    df; {} if df has no crowdsap column. Prints a WARNING when any sector has
    CROWDSAP < warn_below: then an error of a few percent in the subtracted
    contamination is a third light of that size (of either sign) in the
    PDCSAP flux, which biases the radius ratio and the limb darkening; fit
    it (--fit-l3 TESS, and --l3-per-set TESS: the correction differs
    between sectors). Negative l3 means SPOC over-subtracted: do not
    restrict it to l3 >= 0. contamination_fraction(crowdsap, l3) converts
    a fitted l3 into the true contaminating fraction of the aperture flux."""
    if "crowdsap" not in df or "sector" not in df:
        return {}
    g = df.groupby("sector")
    out = {}
    for k, v in g:
        c = float(v.crowdsap.iloc[0])
        # PDCSAP = SAP - (1 - c) x aperture flux, so with a true contaminant
        # flux C (fraction of the aperture flux) the PDCSAP third light is
        # l3 = (C - (1 - c)) / (1 - C), and conversely C = 1 - c / (1 + l3).
        # l3_if_no_contaminant: the l3 if the subtracted contamination were
        # not there at all (C = 0): c - 1. Compare with the fitted l3.
        out[int(k)] = dict(crowdsap=c,
                           flfrcsap=float(v.flfrcsap.iloc[0]) if "flfrcsap" in v else float("nan"),
                           l3_if_no_contaminant=float(c - 1))
    vals = np.array([v["crowdsap"] for v in out.values()], float)
    if verbose and np.isfinite(vals).any():
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        print(f"  TESS CROWDSAP per sector: {lo:.3f}-{hi:.3f} (PDCSAP had {100 * (1 - hi):.1f}-"
              f"{100 * (1 - lo):.1f}% of the aperture flux removed as contamination)")
        if lo < warn_below:
            print(f"  WARNING: crowded target (CROWDSAP < {warn_below:g}). Errors in SPOC's "
                  "contamination estimate act as third light of either sign: fit it per sector "
                  "(--fit-l3 TESS --l3-per-set TESS, the default for crowded targets) and expect "
                  "the radius ratio to depend on it.")
    return out


def split_sectors(df: pd.DataFrame, prefix="tess"):
    """{f"{prefix}_s<sector>": rows of that sector} (one set per sector, so
    each gets its own normalisation, jitter and, if enabled, J and l3)."""
    if "sector" not in df:
        return {prefix: df}
    return {f"{prefix}_s{int(s)}": d for s, d in df.groupby("sector", sort=True)}


MIN_SIDE_FRACTION = 0.5   # an eclipse needs >= this fraction of a complete wing's points per side
MIN_SIDE_FLOOR = 1        # ... and at least this many
SPARSE_WING_POINTS = 3    # warn when a complete wing has fewer points than this


def eclipse_window_sets(raw: pd.DataFrame, g: dict, inflate=2.0, ecl_inflate=1.05, min_side=None,
                        prefix="tess", verbose=True, min_side_fraction=MIN_SIDE_FRACTION,
                        min_side_floor=MIN_SIDE_FLOOR):
    """One data set per sector for fitting with eclipse-window baselines.

    Window = all points within `inflate` x (r1 + r2) of a conjunction (as
    near_eclipse, i.e. the trimming mask), one per eclipse event. The RAW
    flux (sector-normalised PDCSAP, `raw`) is used: the fit multiplies the
    model in each window by a local polynomial (see fit.EBFitter), so no
    detrending can bias the eclipse baselines.

    Points outside all windows are NOT kept. The model has no out-of-eclipse
    variation (no ellipsoidal, reflection or beaming terms), so they carry
    no information on the radii; they only set a normalisation of their own
    and, sharing the set's jitter with the raw in-window points, would
    misweight the eclipses (detrended out-of-eclipse flux is far cleaner
    than raw flux under a quadratic baseline).

    An event is kept only with enough out-of-eclipse points (beyond
    `ecl_inflate` x (r1 + r2)) on EACH side within its window: a baseline
    fitted on one side only would be extrapolated across the eclipse. Events
    cut by data gaps are dropped (all their points) and reported. "Enough"
    adapts to the cadence: per sector and eclipse type, n_full = the larger of
    the most out-of-eclipse points any event has on one side and the number
    expected geometrically for a complete wing, (inflate - ecl_inflate) (r1 +
    r2) P sqrt(1 - e^2) / (2 pi (1 +- e sin w)) / cadence (primary +,
    secondary -; otherwise a sector whose events are ALL truncated would
    measure a truncated "complete" wing and keep them), and
    each side needs >= max(min_side_floor, ceil(min_side_fraction * n_full))
    (2-min data, CM Dra: n_full ~ 20 -> 10; 30-min FFIs: n_full ~ 1-2 -> 1,
    instead of dropping every eclipse). An integer `min_side` overrides this
    with a fixed number of points. With fewer than SPARSE_WING_POINTS points
    in a complete wing a WARNING is printed: the baselines are then poorly
    constrained (widen the windows: `inflate`, driver --window-inflate).
    Returns ({set name: frame with columns win (window index), xwin (time
    from the conjunction / the window's half-width) and wkind (0 primary,
    1 secondary)}, list of dropped events (sector, kind, time of
    conjunction, n_left, n_right))."""
    sets, dropped = {}, []
    e = g["secosw"] ** 2 + g["sesinw"] ** 2
    w = np.arctan2(g["sesinw"], g["secosw"])
    esinw, ecosw = e**0.5 * g["sesinw"], e**0.5 * g["secosw"]
    ph_sec = secondary_phase(ecosw, esinw)
    for sec, d in raw.groupby("sector", sort=True) if "sector" in raw else [(0, raw)]:
        t = d.time_btjd.to_numpy(float)
        nu = model.true_anomaly(t, g["P"], g["t0"], e, w)
        u = w + nu
        r = (1 - e**2) / (1 + e * np.cos(nu))
        proj = r * np.abs(np.cos(u))
        inwin = proj < inflate * g["rsum"]
        inecl = proj < ecl_inflate * g["rsum"]
        prim = np.sin(u) > 0
        n_p = np.round((t - g["t0"]) / g["P"])
        n_s = np.round((t - g["t0"]) / g["P"] - ph_sec)
        ev = np.where(prim, 2 * n_p, 2 * n_s + 1).astype(np.int64)
        before = np.cos(u) * np.where(prim, 1, -1) > 0
        tc = g["t0"] + g["P"] * np.where(prim, n_p, n_s + ph_sec)
        win = np.full(t.size, -1, np.int64)
        xwin = np.zeros(t.size)
        wkind = np.zeros(t.size, np.int64)
        n_kept = 0
        events = []
        for k in np.unique(ev[inwin]):
            m = inwin & (ev == k)
            if not np.any(m & inecl):
                continue                        # nothing of the eclipse itself: no information
            events.append((k, m, int(np.sum(m & before & ~inecl)), int(np.sum(m & ~before & ~inecl))))
        need = {}
        dt_cad = float(np.median(np.diff(np.sort(t)))) if t.size > 1 else np.nan
        for kk in (0, 1):                       # per eclipse type: wings differ if e > 0
            full = max([max(nl, nr) for k, _, nl, nr in events if k % 2 == kk] or [0])
            if events and any(k % 2 == kk for k, *_ in events):
                # expected points in a complete wing from the geometry: the projected
                # separation changes at (2 pi / P) (1 +- e sin w) / sqrt(1 - e^2) per unit
                # of a at conjunction (primary +, secondary -), and a wing spans
                # (inflate - ecl_inflate) (r1 + r2) of it. If every event of this kind is
                # truncated the observed maximum is itself truncated.
                half = ((inflate - ecl_inflate) * g["rsum"] * g["P"] * np.sqrt(1 - e**2)
                        / (2 * np.pi * (1 + (-1 if kk else 1) * esinw)))
                if np.isfinite(dt_cad) and dt_cad > 0:
                    full = max(full, half / dt_cad)
            need[kk] = (int(min_side) if min_side is not None else
                        max(int(min_side_floor), int(np.ceil(min_side_fraction * full - 1e-9))))
            if verbose and 0 < full < SPARSE_WING_POINTS:
                print(f"  WARNING: {prefix}_s{int(sec)}: only {full:.0f} point(s) in a complete "
                      f"{'secondary' if kk else 'primary'} eclipse wing (cadence too long for the "
                      "window): the local baselines are poorly constrained. Widen the windows "
                      "(--window-inflate) or lower --baseline-deg.")
        for k, m, nl, nr in events:
            kind = "secondary" if k % 2 else "primary"
            if nl < need[k % 2] or nr < need[k % 2]:
                dropped.append((int(sec), kind, float(tc[m][0]), nl, nr))
                continue
            dt = t[m] - tc[m]
            win[m] = n_kept                     # compact, non-negative window index
            n_kept += 1
            xwin[m] = dt / max(np.max(np.abs(dt)), 1e-9)
            wkind[m] = k % 2
        keep = win >= 0
        if keep.any():
            name = f"{prefix}_s{int(sec)}"
            sets[name] = d[keep].assign(win=win[keep], xwin=xwin[keep], wkind=wkind[keep])
            if verbose:
                c = window_type_counts({name: sets[name]})[name]
                print(f"  {name}: {n_kept} eclipse windows ({c['primary']} primary, "
                      f"{c['secondary']} secondary), {keep.sum()} raw points")
        elif verbose:
            print(f"  {prefix}_s{int(sec)}: no usable eclipse window: sector not used")
    if dropped and verbose:
        rule = (f"< {min_side}" if min_side is not None else
                f"< {min_side_fraction:g} x a complete wing's")
        print(f"  dropped {len(dropped)} eclipse(s) cut by data gaps ({rule} out-of-eclipse "
              "points on a side):")
        for sec, kind, tcen, nl, nr in dropped:
            print(f"    sector {sec} {kind} at BTJD {tcen:.3f} ({nl} before, {nr} after)")
    return sets, dropped


def window_type_counts(sets: dict):
    """{set name: dict(primary=n, secondary=m)}: eclipse windows of each type
    in each set (frames from eclipse_window_sets, with columns win, wkind)."""
    out = {}
    for name, df in sets.items():
        if "win" not in df or "wkind" not in df:
            continue
        k = df[df.win >= 0].groupby("win").wkind.first()
        out[name] = dict(primary=int(np.sum(k == 0)), secondary=int(np.sum(k == 1)))
    return out


def warn_missing_eclipse_types(counts: dict, j_per_set=False, l3_per_set=False):
    """Print a WARNING for each set whose eclipse windows are all primaries
    or all secondaries; returns the list of those set names. The surface-
    brightness ratio is fixed mainly by the ratio of the two eclipse depths,
    so with one eclipse type a per-set J (and l3) is set by one depth alone."""
    one = [n for n, c in counts.items() if (c["primary"] == 0) != (c["secondary"] == 0)]
    for n in one:
        c = counts[n]
        has = "primary" if c["primary"] else "secondary"
        msg = (f"  WARNING: {n} has only {has} eclipses ({c[has]} window(s)), no "
               f"{'secondary' if has == 'primary' else 'primary'}.")
        if j_per_set:
            msg += f" Its J_{n} is set by one eclipse depth only."
        if l3_per_set:
            msg += (f" J_{n} and l3_{n} are then separated only by the l3 prior "
                    "(L3_SET_PRIOR_SIGMA).")
        print(msg)
    return one


def ld_prior_centres(guess: dict, bands, teff_sys, atmosphere="PHOENIX-COND", method="M1",
                     ref_band="TESS", verbose=True):
    """Theoretical power-2 (c, alpha) for each star in each band, at Teffs from
    the system Teff and the surface-brightness ratio in `ref_band` (or the
    first band), and log g from the solution `guess` (the starting guess at
    first, then the MAP solution: see refresh_ld_centres).

    Outside the tables (or in a hole at the end of a logg row) the nearest
    valid grid point is used, with a WARNING (ld.power2_lookup): the run
    goes on, and info['clamped'] / info['notes'] record it for summary.json.
    Returns ({band: (ld1, ld2)}, info dict)."""
    from . import ld as ldmod
    from .physics import absolute_parameters
    e = guess["secosw"] ** 2 + guess["sesinw"] ** 2
    k = guess["k"]
    r1, r2 = guess["rsum"] / (1 + k), guess["rsum"] * k / (1 + k)
    der = absolute_parameters(guess["P"], e, np.arccos(guess["cosi"]), guess["K1"], guess["K2"], r1, r2)
    ref = ref_band if ref_band in bands else list(bands)[0]
    Js = [v for n, v in guess.items() if n == f"J_{ref}" or
          (n.startswith("J_") and n.lower().startswith(f"j_{ref.lower()}"))]
    J = float(np.median(Js)) if Js else 1.0
    T1, T2 = ldmod.component_teffs(teff_sys, J, k, ref)
    g1, g2 = float(der["logg1"]), float(der["logg2"])
    out, notes, clamped = {}, [], False
    for b in bands:
        pair = []
        for star, T, lg in ((1, T1, g1), (2, T2, g2)):
            c, a, inf = ldmod.power2_lookup(b, T, lg, atmosphere, method, clamp=True)
            pair.append((c, a))
            clamped |= inf["clamped"]
            for n in inf["notes"]:
                notes.append(f"{b} star {star}: {n}")
                if verbose:
                    word = "WARNING" if "using" in n else "NOTE"
                    print(f"  {word}: limb darkening, {b} star {star}: {n}.")
        out[b] = tuple(pair)
    info = dict(teff_sys=float(teff_sys), teff1=T1, teff2=T2, logg1=g1, logg2=g2,
                J_ref=J, ref_band=ref, atmosphere=atmosphere, method=method,
                coefficients={b: [list(v[0]), list(v[1])] for b, v in out.items()},
                clamped=bool(clamped), notes=notes)
    return out, info


def refresh_ld_centres(fitter: fit.EBFitter, p: dict, teff_sys, sigma, atmosphere="PHOENIX-COND",
                       method="M1", threshold=0.25, verbose=True):
    """Recompute the power-2 LD prior centres (or fixed values) from the
    solution p (its log g, J and the system Teff) and compare them, in
    Maxted's h1, h2, with those in the fitter's band settings, in units of
    the prior widths `sigma` = (sigma_h1, sigma_h2) (also for bands whose
    LD is fixed). If any moved by more than `threshold` sigma, all power-2
    bands are updated in place (fitter.bands[b].ld1, ld2: the next MAP fit
    uses them).
    Returns (updated?, {band: [(star, d_h1/sigma, d_h2/sigma), ...]}, info)."""
    bands = [b for b in fitter.bands_present if fitter.bands[b].ld_law == "power2"]
    if not bands:
        return False, {}, {}
    new, info = ld_prior_centres(p, bands, teff_sys, atmosphere, method, verbose=verbose)
    shifts, worst = {}, 0.0
    for b in bands:
        bs = fitter.bands[b]
        shifts[b] = []
        for star, old, nw in ((1, bs.ld1, new[b][0]), (2, bs.ld2, new[b][1])):
            dh = (np.subtract(fit.ldmod.power2_to_h(*nw), fit.ldmod.power2_to_h(*old))
                  / np.asarray(sigma, float))
            shifts[b].append((star, float(dh[0]), float(dh[1])))
            worst = max(worst, float(np.max(np.abs(dh))))
    update = worst > threshold
    if verbose:
        print(f"  LD centres at the MAP solution (log g {info['logg1']:.3f} / {info['logg2']:.3f}, "
              f"Teff {info['teff1']:.0f} / {info['teff2']:.0f} K): largest shift {worst:.2f} sigma"
              + (f" > {threshold:g}: updating and refitting." if update else ": kept."))
        for b in bands:
            for (star, d1, d2), nw in zip(shifts[b], new[b]):
                old = fitter.bands[b].ld1 if star == 1 else fitter.bands[b].ld2
                print(f"    {b} star {star}: c {old[0]:.4f} -> {nw[0]:.4f}, alpha {old[1]:.4f} -> "
                      f"{nw[1]:.4f} (h1 {d1:+.2f} sigma, h2 {d2:+.2f} sigma)")
    if update:
        for b in bands:
            fitter.bands[b].ld1, fitter.bands[b].ld2 = new[b]
        fitter._cache = {}
    return update, shifts, info


LD_SANITY_NSIGMA = 3.0     # warn when a fitted h is further than this from its prior centre
LD_SANITY_I0_MIN = -0.05   # ... or when the fitted limb intensity I(0) = h1 - h2 is below this


def ld_summary(fitter: fit.EBFitter, p: dict, nsigma=LD_SANITY_NSIGMA, i0_min=LD_SANITY_I0_MIN,
               verbose=True):
    """Per band and star, the limb darkening of solution p: (c, alpha) and
    (h1, h2) for the power-2 law, (u1, u2) for the quadratic, whether it was
    fitted, and the table/prior values (BandSettings.ld1, ld2).

    Sanity check of fitted power-2 laws: each star's offsets from the prior
    centre in prior widths (h1_sigma, h2_sigma), I(0) = h1 - h2 and the
    table's I(0); a WARNING (printed, and listed under 'warnings') when an
    h is more than `nsigma` widths off or I(0) < i0_min. On CM Dra such a
    limb-darkening runaway turned out to be the LD absorbing a wrong third
    light (PDCSAP crowding over-correction), with k biased by 2%: check l3
    (--fit-l3 TESS) before trusting the radii."""
    out = {}
    for b in fitter.bands_present:
        bs = fitter.bands[b]
        ld1, ld2 = fitter.ld_coeffs(p, b)
        rows, warns = {}, []
        for star, v, ref in (("star1", ld1, bs.ld1), ("star2", ld2, bs.ld2)):
            v = [float(x) for x in v]
            if bs.ld_law == "power2":
                h = fit.ldmod.power2_to_h(*v)
                hr = fit.ldmod.power2_to_h(*ref)
                r = rows[star] = dict(c=v[0], alpha=v[1], h1=float(h[0]), h2=float(h[1]),
                                      I0=float(h[0] - h[1]),
                                      table_c=float(ref[0]), table_alpha=float(ref[1]),
                                      table_h1=float(hr[0]), table_h2=float(hr[1]),
                                      table_I0=float(hr[0] - hr[1]))
                if not bs.fit_ld:
                    continue
                if bs.ld_prior_sigma is not None:
                    for j, n in enumerate(("h1", "h2")):
                        z = (h[j] - hr[j]) / bs.ld_prior_sigma[j]
                        r[f"{n}_sigma"] = float(z)
                        if abs(z) > nsigma:
                            warns.append(f"{b} {star}: {n} = {h[j]:.3f} is {z:+.1f} sigma from its "
                                         f"prior centre {hr[j]:.3f}")
                if r["I0"] < i0_min:
                    warns.append(f"{b} {star}: limb intensity I(0) = h1 - h2 = {r['I0']:+.3f} "
                                 f"< {i0_min:g} (table {r['table_I0']:+.3f})")
            else:
                rows[star] = dict(u1=v[0], u2=v[1], ref_u1=float(ref[0]), ref_u2=float(ref[1]))
        out[b] = dict(law=bs.ld_law, fitted=bs.fit_ld or "fixed",
                      prior_sigma=list(bs.ld_prior_sigma) if bs.ld_prior_sigma else None,
                      i0_min=bs.ld_i0_min, warnings=warns, **rows)
        if verbose:
            for w in warns:
                print(f"  WARNING: limb darkening {w}.")
            if warns:
                print(f"  WARNING: {b} limb darkening ran away from the tables: it is probably "
                      "absorbing something else (third light / crowding correction, baselines). "
                      "Compare a fit with --fit-l3 before trusting the radii.")
    return out


def l3_physical_check(fitter: fit.EBFitter, p: dict, verbose=True):
    """Is the third light of each set with a known CROWDSAP physical? PDCSAP
    has had (1 - CROWDSAP) of the aperture flux removed as contamination, so
    the implied true contamination C = 1 - CROWDSAP / (1 + l3) (see
    contamination_fraction) is >= 0 only for l3 >= CROWDSAP - 1. A fitted l3
    below that means SPOC's correction would have to ADD flux: not physical,
    usually l3 trading off against limb darkening or the baselines. The l3
    used by each set is checked (per-set l3, else the band's, fitted or
    fixed). Prints a WARNING per offending set. Returns {'sets': {name:
    dict(band, l3, crowdsap, l3_min, contamination, unphysical)},
    'unphysical': [set names]}."""
    rows, bad = {}, []
    for s in fitter.phot:
        c = float(s.crowdsap)
        if not np.isfinite(c):
            continue
        l3 = float(fitter.third_light(p, s))
        C = float(contamination_fraction(c, l3))
        un = bool(l3 < c - 1.0)
        rows[s.name] = dict(band=s.band, l3=l3, crowdsap=c, l3_min=c - 1.0, contamination=C,
                            unphysical=un)
        if un:
            bad.append(s.name)
            if verbose:
                print(f"  WARNING: {s.name}: l3 = {l3:+.4f} < CROWDSAP - 1 = {c - 1:+.4f}: the "
                      f"implied contamination is negative ({100 * C:.1f}%), which is not physical.")
    return dict(sets=rows, unphysical=bad)


def l3_ld_escalation(l3_check: dict, ld: dict, verbose=True):
    """True (with an escalated WARNING) when an unphysical third light
    (l3_physical_check) and a limb-darkening warning (ld_summary: an h more
    than 3 sigma from its prior centre, or I(0) < -0.05) occur together:
    l3 and limb darkening are then trading off, and the radii are not
    reliable without an external light ratio."""
    ld_warn = any(v.get("warnings") for v in ld.values())
    both = bool(l3_check.get("unphysical")) and ld_warn
    if both and verbose:
        print("  WARNING: unphysical third light AND limb darkening far from the tables: l3 and "
              "limb darkening are trading off. The radii are not reliable without an external "
              "light ratio.")
    return both


def _shift_t0_to_middle(t0, P, fitter):
    ts = np.concatenate([p.t for p in fitter.phot] + ([fitter.rv.t] if fitter.rv else []))
    n = np.round((np.median(ts) - t0) / P)
    return t0 + n * P


def _sqrt_e_params(ecosw, esinw):
    e = np.hypot(ecosw, esinw)
    w = np.arctan2(esinw, ecosw)
    return np.sqrt(e) * np.cos(w), np.sqrt(e) * np.sin(w)


def _deepest_time(t, f, P):
    """Time of the deepest part of the light curve folded on P: for dense data
    (TESS) the minimum of a running median over phase-adjacent points (>= 3),
    so that a single outlier cannot set it. Sparse data (Gaia alone: ~2
    points per eclipse) keep the deepest point, since smoothing would remove
    a lone eclipse point and one point cannot be told from an outlier."""
    from scipy.ndimage import median_filter
    k = int(np.clip(len(t) // 500, 3, 51)) | 1 if len(t) >= 1000 else 1
    o = np.argsort(((t - t.min()) / P) % 1)
    i = np.argmin(median_filter(f[o], size=k, mode="wrap"))
    return t[o][i]


def initial_guess(fitter: fit.EBFitter, P, t0=None, e=0.0, omega_deg=90.0,
                  K1=None, K2=None, gamma=0.0, n_random=3000, seed=1, ecosw=None):
    """Build a starting point: eclipse time from the data, orbit from the RVs,
    then a random search over the light-curve shape parameters.
    ecosw: if given (e.g. measured from the secondary-eclipse phase, see
    measure_eclipse_phases), e cos(omega) is held at this value in the RV
    pre-fit, which then only fits e sin(omega), K1, K2, gamma. Otherwise the
    returned dict also has 'ecosw_err', the RV pre-fit's 1-sigma error on
    e cos(omega) (not a fit parameter; see apply_eclipse_phases)."""
    rng = np.random.default_rng(seed)
    if t0 is None:   # deepest part of the best-sampled data set = primary eclipse
        best = max(fitter.phot, key=lambda p: len(p.t))
        t0 = _deepest_time(best.t, best.flux / np.median(best.flux), P)
    t0 = _shift_t0_to_middle(t0, P, fitter)
    w = np.radians(omega_deg)
    g = dict(P=P, t0=t0, secosw=np.sqrt(e) * np.cos(w), sesinw=np.sqrt(e) * np.sin(w),
             K1=K1 or 50.0, K2=K2 or 60.0, gamma=gamma)

    if fitter.rv is not None:   # RV-only pre-fit with P, t0 fixed
        rv = fitter.rv
        if K1 is None:
            g["gamma"] = np.nanmedian(np.r_[rv.rv1, rv.rv2])
            g["K1"] = 0.5 * np.ptp(np.nanpercentile(rv.rv1, [5, 95]))   # not set by outliers
            g["K2"] = 0.5 * np.ptp(np.nanpercentile(rv.rv2, [5, 95]))

        def unpack(x):   # -> secosw, sesinw, K1, K2, gamma
            return (*_sqrt_e_params(ecosw, x[0]), *x[1:]) if ecosw is not None else tuple(x)

        obs = np.isfinite(np.c_[rv.rv1, rv.rv2]).ravel()
        keep = np.ones(obs.sum(), bool)     # RVs used; outliers dropped after the robust pass
        labels = None                       # per-epoch swap flags, frozen for the plain refit

        def rho(z):   # per-epoch labelling cost in which one wild RV can't dominate
            return np.nansum(np.log1p((z / 5) ** 2), 1)

        def resid(x, which=False):
            x = unpack(x)
            ecc = x[0] ** 2 + x[1] ** 2
            if ecc >= 0.9:
                return np.full(keep.sum(), 1e3)
            v1, v2 = model.radial_velocities(rv.t, P, t0, ecc, np.arctan2(x[1], x[0]), *x[2:])
            same = np.c_[(rv.rv1 - v1) / rv.err1, (rv.rv2 - v2) / rv.err2]
            use_swap = np.zeros(len(rv.t), bool)
            if fitter.rv_allow_swaps:   # per epoch, use whichever labelling fits better
                swap = np.c_[(rv.rv1 - v2) / rv.err1, (rv.rv2 - v1) / rv.err2]
                use_swap = rho(swap) < rho(same) if labels is None else labels
                same = np.where(use_swap[:, None], swap, same)
            return use_swap if which else same.ravel()[obs][keep]

        if ecosw is None:
            starts = ([g["secosw"], g["sesinw"]], [0.0, 0.0], [0.3, 0.3], [-0.3, 0.3])
        else:
            starts = ([np.sqrt(e) * g["sesinw"]], [0.0], [0.1], [-0.1])
        best = None
        for x0e in starts:   # robust pass: a few wild RVs must not pull the orbit
            sol = least_squares(resid, [*x0e, g["K1"], g["K2"], g["gamma"]],
                                loss="soft_l1", f_scale=3.0)
            if best is None or sol.cost < best.cost:
                best = sol
        # then drop > 5 robust sigma (min 3 sigma_err) and refit plainly, with each
        # epoch's labelling frozen: re-choosing it as the parameters move makes
        # chi^2 discontinuous, and a flip inside a finite-difference step ruins
        # the Jacobian and so ecosw_err
        r = resid(best.x)
        labels = resid(best.x, which=True)
        keep = np.abs(r) <= 5 * max(1.4826 * np.median(np.abs(r)), 3.0 / 5)
        if keep.sum() > len(best.x) + 2:
            best = least_squares(resid, best.x)
        else:
            keep[:] = True
        x = unpack(best.x)
        g.update(secosw=x[0], sesinw=x[1], K1=abs(x[2]), K2=abs(x[3]), gamma=x[4])
        if ecosw is None:   # linearised error on e cos(omega) = sqrt(e) secosw
            n, npar = best.jac.shape
            s2 = max(1.0, 2 * best.cost / max(n - npar, 1))
            cov = np.linalg.pinv(best.jac.T @ best.jac) * s2
            sc, ss = best.x[:2]
            se = np.hypot(sc, ss)
            grad = np.array([se + sc**2 / se, sc * ss / se]) if se > 1e-9 else np.zeros(2)
            g["ecosw_err"] = float(np.sqrt(max(grad @ cov[:2, :2] @ grad, 0.0)))
        g["lnjit_rv"] = np.log(0.1 * np.nanmedian(np.r_[rv.err1, rv.err2]))
        if fitter.rv_outliers:   # fraction of RVs the robust pre-fit dropped
            g["f_out_rv"] = float(np.clip(np.mean(~keep), 0.01, 0.5 * fit.F_OUT_RV_MAX))
    elif ecosw is not None:
        g["secosw"], g["sesinw"] = _sqrt_e_params(ecosw, np.sqrt(e) * g["sesinw"])

    g = fill_guess(fitter, g, strict=False)

    # random search over light-curve shape (rsum, k, cosi, J)
    bands = sorted({p.band for p in fitter.phot})
    jnames = {b: [n for n in fitter.names if n == f"J_{b}" or
                  any(n == f"J_{s.name}" for s in fitter.phot if s.band == b)] for b in bands}
    best_lp, best_g = -np.inf, None
    for _ in range(n_random):
        trial = dict(g)
        trial["rsum"] = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
        trial["k"] = rng.uniform(0.3, 1.3)
        trial["cosi"] = rng.uniform(0, min(0.99, 1.1 * trial["rsum"]))
        for b in bands:
            J = rng.uniform(0.05, 1.5)
            for n in jnames[b]:
                trial[n] = J
            if fitter.bands[b].fit_l3:   # draw from the prior, inside the bounds
                bs = fitter.bands[b]
                lo, hi = fit.L3_RANGE   # band-level l3: global bounds
                trial[f"l3_{b}"] = float(np.clip(rng.normal(bs.l3, bs.l3_sigma),
                                                 lo + 1e-6, hi - 1e-6))
        lp = fitter.log_prob(fitter.initial_vector(trial))
        if lp > best_lp:
            best_lp, best_g = lp, trial
    for b in bands:      # band-level aliases, so per-set parameters can start from them later
        if jnames[b]:
            best_g.setdefault(f"J_{b}", float(np.median([best_g[n] for n in jnames[b]])))
    return best_g


def _phase_template(ph, f, nb):
    """Binned mean of f in nb phase bins; empty bins filled periodically."""
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    n = np.bincount(idx, minlength=nb)
    tpl = np.bincount(idx, f, minlength=nb) / np.maximum(n, 1)
    ok = n > 0
    if not ok.all():
        c = (np.arange(nb) + 0.5) / nb
        tpl[~ok] = np.interp(c[~ok], c[ok], tpl[ok], period=1.0)
    return tpl


def _template_chi2(ph, f, tpl):
    """chi^2 of f against the (linearly interpolated, periodic) template, with
    a free offset and a non-negative scale (bands differ in eclipse depth)."""
    nb = tpl.size
    x = ph * nb - 0.5
    i0 = np.floor(x).astype(int)
    w = x - i0
    m = (1 - w) * tpl[i0 % nb] + w * tpl[(i0 + 1) % nb]
    dm, df = m - m.mean(), f - f.mean()
    smm = np.sum(dm**2)
    b = max(0.0, np.sum(dm * df) / smm) if smm > 0 else 0.0
    return np.sum((df - b * dm) ** 2)


def refine_period(phot_frames: dict, P0, P_err=None, n_sigma=20, min_rel=2e-5, nbins=200,
                  max_points=60000, min_dense=1000, guard_sigma=5.0, guard_dchi2=25.0,
                  guard_dense_z=5.0):
    """Period search over a narrow window around P0, using all photometric data
    sets (each normalised per sector). Needed because a Gaia period error of
    ~1e-5 d grows to a visible phase shift over the ~10 yr between Gaia
    (2014-19) and TESS (2018-25). nbins only sets the grid step (0.1 of 1/nbins
    in phase drift over the whole baseline).

    Statistic, summed (each term ~ noise^2 / variance at the right period, ~1
    at a wrong one):
    * per set, the Lafler-Kinman string length (sum of squared differences of
      phase-adjacent points / twice the sum of squared deviations). Unlike
      binned PDM it has no empty/single-point bins, which let a sparse set
      (Gaia: ~100 points) favour any period that isolates its eclipse points.
    * cross-term, for every other set, against a binned phase template of the
      densest set (if it has >= min_dense points): chi^2 with a free offset
      and scale / sum of squared deviations. This is what ties the phase of
      the Gaia eclipses to the TESS ones across the gap; string lengths alone
      never compare the two sets, so with one TESS sector (no period
      information of its own) the answer was the Gaia-only period.

    Guard: if the result is more than guard_sigma * P_err from P0 it is
    compared with the best period within guard_sigma and kept if either
    * the cross-term prefers it by chi^2 > guard_dchi2 (noise estimated from
      the cross-term residuals), or
    * the densest set's own string length prefers it significantly. Its
      improvement converts to chi^2 ~ N * dsl / sl (sl ~ N sigma^2 / var at the
      right period). That chi^2 is noisy: a period change reorders the
      phase-adjacent points, and for white noise the difference between two
      unrelated orderings has sd ~ sqrt(6 N). So it must exceed
      guard_dense_z * sqrt(6 N). Two TESS sectors years apart pin the period
      far better than Gaia does; without this, a correct period > 5 sigma from
      the Gaia one was rejected whenever the Gaia eclipses were noisy.
    Otherwise the best period within guard_sigma is returned. Either way a
    warning is printed.
    """
    sets = []
    for df in phot_frames.values():
        d = df.iloc[:: max(1, len(df) // max_points)]
        f = d.flux.to_numpy().astype(float)
        if "sector" in d:                      # remove sector-to-sector offsets
            for sec in np.unique(d.sector):
                m = (d.sector == sec).to_numpy()
                f[m] /= np.median(f[m])
        else:
            f /= np.median(f)
        sets.append((d.time_btjd.to_numpy(float), f, np.sum((f - f.mean()) ** 2)))
    sig = float(P_err) if P_err is not None and np.isfinite(P_err) and P_err > 0 else np.nan
    t_all = np.concatenate([s[0] for s in sets])
    T = np.ptp(t_all)
    half = max(n_sigma * sig if np.isfinite(sig) else 0.0, min_rel * P0)
    step = 0.1 / nbins * P0**2 / T              # 0.1 bin of phase drift over the baseline
    grid = np.arange(P0 - half, P0 + half + step, step)
    sl_set = np.zeros((len(sets), grid.size))
    tref = np.median(t_all)
    for j, (t, f, v) in enumerate(sets):
        for i, P in enumerate(grid):
            o = np.argsort(((t - tref) / P) % 1)
            sl_set[j, i] = np.sum(np.diff(f[o]) ** 2) / (2 * v)
    sl = sl_set.sum(axis=0)

    # cross-terms against the densest set's phase template
    chi2 = np.zeros((len(sets), grid.size))
    dense = int(np.argmax([len(s[0]) for s in sets]))
    dense_ok = len(sets[dense][0]) >= min_dense
    others = [j for j in range(len(sets)) if j != dense] if dense_ok else []
    if others:
        td, fd, _ = sets[dense]
        nb = int(np.clip(len(td) // 15, 50, 2000))
        for i, P in enumerate(grid):
            tpl = _phase_template(((td - tref) / P) % 1, fd, nb)
            for j in others:
                t, f, _ = sets[j]
                chi2[j, i] = _template_chi2(((t - tref) / P) % 1, f, tpl)
    cross = sum(chi2[j] / sets[j][2] for j in others) if others else np.zeros_like(grid)
    theta = sl + cross
    ib = int(np.argmin(theta))
    best = grid[ib]
    msg = (f"  period refined: {P0:.7f} -> {best:.7f} d (shift {(best - P0) / sig:+.1f} "
           f"sigma_Gaia, searched +/-{half:.2e} d, {len(others)} set(s) phase-linked to the densest)")
    if np.isfinite(sig) and abs(best - P0) > guard_sigma * sig:
        inner = np.abs(grid - P0) <= guard_sigma * sig
        ii = np.flatnonzero(inner)[np.argmin(theta[inner])]
        dchi2 = 0.0
        for j in others:   # noise variance from the residuals at the best period
            s2 = chi2[j, ib] / max(len(sets[j][0]) - 2, 1)
            dchi2 += (chi2[j, ii] - chi2[j, ib]) / s2
        # the densest set's own evidence, in units of its reordering noise
        z_dense = 0.0
        if dense_ok:
            n_d = len(sets[dense][0])
            sl_d = sl_set[dense]
            z_dense = n_d * (sl_d[ii] - sl_d[ib]) / sl_d[ib] / np.sqrt(6 * n_d)
        print(msg)
        if dchi2 > guard_dchi2 or z_dense > guard_dense_z:
            why = (f"the Gaia-TESS phase link prefers it by chi^2 = {dchi2:.0f}" if dchi2 > guard_dchi2
                   else f"the densest data set alone prefers it at {z_dense:.0f} x its noise")
            print(f"  WARNING: refined period is {(best - P0) / sig:+.1f} sigma from the Gaia period; "
                  f"kept, since {why}. Check the folded light curves.")
        else:
            if not dense_ok:
                why = "there is no dense data set to phase-link the sparse ones to"
            else:
                why = (f"the densest set alone prefers it only at {z_dense:.1f} x its noise"
                       + (f" and the Gaia-TESS phase link by chi^2 = {dchi2:.1f}" if others else ""))
            print(f"  WARNING: refined period is {(best - P0) / sig:+.1f} sigma from the Gaia period, "
                  f"but {why}: using the best period within {guard_sigma:g} sigma, "
                  f"{grid[ii]:.7f} d, instead. Check the folded light curves.")
            best = grid[ii]
        return best, grid, theta
    print(msg)
    return best, grid, theta


def _mean_anomaly(nu, e):
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return E - e * np.sin(E)


def secondary_phase(ecosw, esinw):
    """Phase of secondary eclipse (centre) after primary, in (0, 1), for an
    edge-on orbit."""
    e, w = np.hypot(ecosw, esinw), np.arctan2(esinw, ecosw)
    dM = _mean_anomaly(1.5 * np.pi - w, e) - _mean_anomaly(0.5 * np.pi - w, e)
    return (dM / (2 * np.pi)) % 1


def ecosw_from_secondary_phase(phase, esinw):
    """Invert secondary_phase for e cos(omega) at fixed e sin(omega) (from the
    RVs). To first order phase - 0.5 = (2/pi) e cos(omega)."""
    from scipy.optimize import brentq
    cmax = np.sqrt(max(0.9**2 - esinw**2, 1e-6))
    g = lambda c: secondary_phase(c, esinw) - phase   # noqa: E731
    try:
        return brentq(g, -0.999 * cmax, 0.999 * cmax, xtol=1e-10)
    except ValueError:   # no root (unphysical combination): first-order value
        return float(np.clip(0.5 * np.pi * (phase - 0.5), -cmax, cmax))


def measure_eclipse_phases(df, guess, min_points=1000, nsig=6.0, wing_halfwidths=3.0,
                           _dph=None):
    """Primary and secondary eclipse positions measured from dense photometry
    (TESS), so that the eclipse masks don't depend on e cos(omega) from the RV
    pre-fit (an error of 0.02-0.04 there moves the secondary out of the masks).

    The flux, normalised per sector, is high-passed with a running median of
    ~5 eclipse durations, folded on guess P, t0 and median-binned (bins of
    ~1/8 eclipse duration). Primary = dip within 2 durations of phase 0;
    secondary = deepest dip elsewhere, if deeper than `nsig` x the bin scatter.
    Centres are depth-weighted centroids of the bins around each minimum.

    Sanity checks:
    * the primary must be deeper than `nsig` x the bin scatter, else None.
    * the primary's half-width is measured (contiguous bins below the
      baseline). If the eclipse is much wider than the guess (rsum too small),
      the measurement is redone once with the measured width: a median filter
      shorter than the eclipse eats its core and leaves a shoulder that looked
      like a second dip right next to the primary (e cos(omega) ~ +-0.8).
    * secondary candidates within `wing_halfwidths` primary half-widths of
      the primary are rejected (searched beyond that, too), and so is a
      secondary deeper than the primary.
    Returns dict(t0=refined primary time, phase_sec=secondary phase after the
    primary or None, depth_pri, depth_sec, noise, halfwidth (phase),
    issues=list of reasons a candidate secondary was rejected), or None if
    there are too few points or no significant primary.
    """
    from scipy.ndimage import median_filter
    if len(df) < min_points:
        return None
    P, t0, rsum = guess["P"], guess["t0"], guess["rsum"]
    t = df.time_btjd.to_numpy(float)
    f = df.flux.to_numpy(float).copy()
    secs = df.sector.to_numpy() if "sector" in df else np.zeros(len(df))
    o = np.argsort(t)
    t, f, secs = t[o], f[o], secs[o]
    # eclipse duration in phase (edge-on, circular)
    dph = _dph if _dph is not None else min(max(rsum, 0.01) / np.pi, 0.2)
    cad = np.median(np.diff(t))
    for sec in np.unique(secs):
        m = secs == sec
        f[m] /= np.median(f[m])
        n = int(np.clip(5 * dph * P / cad, 5, m.sum()))
        f[m] /= median_filter(f[m], size=n, mode="nearest")
    ph = ((t - t0) / P + 0.5) % 1 - 0.5           # primary near 0
    nb = int(np.clip(np.ceil(8 / dph), 50, 5000))
    idx = np.minimum(((ph + 0.5) * nb).astype(int), nb - 1)
    centres = (np.arange(nb) + 0.5) / nb - 0.5
    o = np.argsort(idx)
    cuts = np.searchsorted(idx[o], np.arange(1, nb))
    b = np.array([np.median(x) if x.size else np.nan for x in np.split(f[o], cuts)])

    def wrap(x):
        return (x + 0.5) % 1 - 0.5

    def dip(around, halfwidth):
        """centroid phase, depth and minimum bin of the dip within +-halfwidth of `around`"""
        near = (np.abs(wrap(centres - around)) < halfwidth) & np.isfinite(b)
        if not near.any():
            return None, 0.0, None
        imin = np.flatnonzero(near)[np.nanargmin(b[near])]
        c0 = centres[imin]
        ring = np.abs(wrap(centres - c0))
        base = np.nanmedian(b[(ring > 1.5 * dph) & (ring < 3 * dph)])
        sel = (ring < 0.75 * dph) & np.isfinite(b)
        w = np.clip(base - b[sel], 0, None)
        if w.sum() <= 0:
            return None, 0.0, None
        return c0 + np.sum(w * wrap(centres[sel] - c0)) / w.sum(), base - b[imin], imin

    c_pri, d_pri, i_pri = dip(0.0, 2 * dph)
    if c_pri is None:
        return None
    away = np.abs(wrap(centres - c_pri)) > 2 * dph
    noise = 1.4826 * np.nanmedian(np.abs(b[away] - np.nanmedian(b[away])))
    if not d_pri > nsig * noise:
        print(f"  WARNING: primary eclipse in TESS not significant (depth {1e3 * d_pri:.2f} ppt, "
              f"bin scatter {1e3 * noise:.2f} ppt).")
        return None

    # primary half-width: contiguous run of bins below the baseline (1-bin gaps allowed)
    base0 = np.nanmedian(b[away])
    low = np.where(np.isfinite(b), b, base0) < base0 - 3 * noise
    low |= np.roll(low, 1) & np.roll(low, -1)

    def run(step):
        k = 0
        while k < nb // 2 and low[(i_pri + (k + 1) * step) % nb]:
            k += 1
        return k

    hw = (max(run(1), run(-1)) + 0.5) / nb
    if _dph is None and 2 * hw > 1.5 * dph and 2 * hw < 0.4:
        print(f"  primary eclipse is {2 * hw / dph:.1f} x wider than the starting guess "
              "implies: remeasuring with the measured width.")
        return measure_eclipse_phases(df, guess, min_points, nsig, wing_halfwidths, _dph=2 * hw)
    hw = max(hw, 0.5 * dph)

    issues = []
    excl = max(2 * dph, wing_halfwidths * hw)
    cand = (np.abs(wrap(centres - c_pri)) > excl) & np.isfinite(b)
    c_sec, d_sec, _ = (dip(centres[cand][np.argmin(b[cand])], dph) if cand.any()
                       else (None, 0.0, None))
    if c_sec is None or d_sec < nsig * noise:
        c_sec = None
    elif abs(wrap(c_sec - c_pri)) < wing_halfwidths * hw:
        issues.append(f"the candidate secondary is only {abs(wrap(c_sec - c_pri)) / hw:.1f} primary "
                      "half-widths from the primary: it is the primary's wing")
        c_sec = None
    notes = []
    if c_sec is not None and d_sec > d_pri + max(3 * noise, 0.02 * d_pri):
        # Still a valid measurement: t0 (and the RV pre-fit's omega) refer to the
        # shallower eclipse, and the eclipse spacing gives e cos(omega) in that
        # same convention. The fit sorts out which star is hotter via J.
        notes.append(f"the secondary ({1e3 * d_sec:.1f} ppt) is deeper than the eclipse at t0 "
                     f"({1e3 * d_pri:.1f} ppt): t0 is on the shallower eclipse (J > 1)")
    return dict(t0=t0 + c_pri * P, depth_pri=float(d_pri), depth_sec=float(d_sec),
                phase_sec=None if c_sec is None else float((c_sec - c_pri) % 1),
                noise=float(noise), halfwidth=float(hw), issues=issues, notes=notes)


def apply_eclipse_phases(guess, meas, max_dev=0.05, n_sigma=5.0):
    """Starting guess updated from a measure_eclipse_phases result: t0 from the
    TESS primary and e cos(omega) from the secondary phase (with e sin(omega)
    from the guess, i.e. the RVs). Falls back to the guess's (RV pre-fit)
    e cos(omega), with a warning, if there is no usable secondary or if the
    measured value differs from it by more than max(max_dev, n_sigma x
    guess['ecosw_err']); the error comes from the RV pre-fit, and without it
    (no epoch RVs) that comparison is skipped.
    Returns (new guess, measured e cos(omega) or None)."""
    g = dict(guess)
    bar = "!" * 78
    if meas is None:
        print("  WARNING: could not locate the primary eclipse in TESS; masks use the RV orbit.")
        return g, None
    g["t0"] = meas["t0"]
    e = g["secosw"] ** 2 + g["sesinw"] ** 2
    esinw, old = np.sqrt(e) * g["sesinw"], np.sqrt(e) * g["secosw"]
    if meas.get("issues"):
        print(f"\n{bar}\n  WARNING: " + ";\n  ".join(meas["issues"]) + ".\n  Ignoring it: "
              f"e cos(omega) from the RVs ({old:+.4f}) sets where the masks expect the "
              f"secondary. Check the folded TESS light curve.\n{bar}")
        return g, None
    if meas["phase_sec"] is None:
        print(f"  WARNING: no significant secondary eclipse in TESS (deepest dip "
              f"{1e3 * meas['depth_sec']:.2f} ppt, bin scatter {1e3 * meas['noise']:.2f} ppt); "
              "e cos(omega) from the RVs sets where the masks expect it.")
        return g, None
    for n in meas.get("notes", []):
        print(f"  NOTE: {n}.")
    ecosw = ecosw_from_secondary_phase(meas["phase_sec"], esinw)
    print(f"  secondary eclipse at phase {meas['phase_sec']:.4f}: e cos(omega) = "
          f"{ecosw:+.4f} (RV pre-fit gave {old:+.4f})")
    err = g.get("ecosw_err")
    if err is not None and np.isfinite(err):
        lim = max(max_dev, n_sigma * err)
        if abs(ecosw - old) > lim:
            print(f"\n{bar}\n  WARNING: that differs from the RV pre-fit by {abs(ecosw - old):.3f} "
                  f"(> {lim:.3f} = max({max_dev:g}, {n_sigma:g} sigma_RV)): implausible, so the "
                  f"dip at phase {meas['phase_sec']:.4f} is probably not the secondary.\n  Using "
                  f"the RV e cos(omega). Check the folded TESS light curve.\n{bar}")
            return g, None
    g["secosw"], g["sesinw"] = _sqrt_e_params(ecosw, esinw)
    return g, ecosw


def map_fit_with_mask_check(build, g_mask, g_start, masks_missed):
    """MAP fit, then check that every eclipse of the MAP solution lies inside
    the detrending and trimming masks; if not, redo both around the MAP
    solution once and refit.
    build(g_mask, g_start) -> (fitter, starting dict) detrends + trims with
    masks from g_mask; masks_missed(p, g_mask) -> (n outside the detrending
    mask, n outside the trimming mask).
    Returns (fitter, starting dict, theta_map, misses after the last fit)."""
    fitter, guess = build(g_mask, g_start)
    theta_map = fitter.optimise(fitter.initial_vector(guess))
    p_map = fitter.unpack(theta_map)
    miss = masks_missed(p_map, g_mask)
    if any(miss):
        bar = "!" * 78
        print(f"\n{bar}\n  WARNING: the MAP solution has {miss[0]} in-eclipse TESS points outside "
              f"the detrending mask and {miss[1]} outside the trimming mask:\n  the eclipses are "
              "not where the starting guess put them. Redoing detrend + trim + MAP fit around the "
              f"MAP solution.\n{bar}")
        g_mask = dict(p_map)
        fitter, guess = build(g_mask, p_map)
        theta_map = fitter.optimise(fitter.initial_vector(guess))
        p_map = fitter.unpack(theta_map)
        miss = masks_missed(p_map, g_mask)
        if any(miss):
            print(f"{bar}\n  WARNING: still {miss[0]} / {miss[1]} in-eclipse points outside the "
                  "detrending / trimming masks. Do not trust this fit; inspect the light curve."
                  f"\n{bar}")
    return fitter, guess, theta_map, miss


def eclipse_mask_check(t, p_fit, p_mask, inflate, depth=1e-4):
    """Number of times in `t` at which the model of p_fit is eclipsed (by more
    than `depth`) but which lie outside near_eclipse(t, p_mask, inflate).
    Non-zero means the masks used for detrending/trimming missed (part of) an
    eclipse of the fitted solution."""
    e = p_fit["secosw"] ** 2 + p_fit["sesinw"] ** 2
    w = np.arctan2(p_fit["sesinw"], p_fit["secosw"])
    k = p_fit["k"]
    r1, r2 = p_fit["rsum"] / (1 + k), p_fit["rsum"] * k / (1 + k)
    fl = model.light_curve(np.asarray(t, float), p_fit["P"], p_fit["t0"], e, w,
                           np.arccos(p_fit["cosi"]), r1, r2, 1.0, (0.5, 0.2), (0.5, 0.2))
    return int(np.sum((fl < 1 - depth) & ~near_eclipse(t, p_mask, inflate)))


def near_eclipse(t, guess, inflate=2.0):
    """True for times within `inflate` x (r1 + r2) of conjunction (edge-on geometry)."""
    e = guess["secosw"] ** 2 + guess["sesinw"] ** 2
    w = np.arctan2(guess["sesinw"], guess["secosw"])
    nu = model.true_anomaly(np.asarray(t, float), guess["P"], guess["t0"], e, w)
    r = (1 - e**2) / (1 + e * np.cos(nu))
    return r * np.abs(np.cos(w + nu)) < inflate * guess["rsum"]


def trim_photometry(phot_frames: dict, guess: dict, keep_every=20, inflate=2.0, min_points=2000):
    """Keep points near eclipses (generously, by `inflate` x the guessed radius
    sum) plus every `keep_every`-th point elsewhere. Out-of-eclipse points carry
    no shape information in this model but cost time. Small sets are left alone."""
    out = {}
    for name, df in phot_frames.items():
        if len(df) < min_points:
            out[name] = df
            continue
        near = near_eclipse(df.time_btjd, guess, inflate)
        keep = near | (np.arange(len(df)) % keep_every == 0)
        out[name] = df[keep]
        print(f"  {name}: kept {keep.sum()} of {len(df)} points ({near.sum()} near eclipse)")
    return out


def rv_swap_summary(fitter, p):
    """Number of RV epochs whose Gaia labels look swapped; empty (and nothing
    printed) unless the fit allowed swaps, since otherwise none were used."""
    if fitter.rv is None or not fitter.rv_allow_swaps:
        return {}
    ps = fitter.rv_swap_probability(p)
    print(f"  Gaia RV labels swapped at {np.sum(ps > 0.5)} of {len(ps)} epochs")
    return dict(rv_epochs_swapped=int(np.sum(ps > 0.5)), rv_epochs=int(len(ps)))


def rv_outlier_summary(fitter, p):
    """Number of RV measurements (rv1 and rv2 counted separately) more likely
    outliers than not; empty unless the fit modelled outliers."""
    if fitter.rv is None or not fitter.rv_outliers:
        return {}
    po = fitter.rv_outlier_probability(p)
    n = int(np.sum(po > 0.5))
    print(f"  RV outliers (p > 0.5): {n} of {int(np.isfinite(po).sum())} measurements "
          f"(f_out_rv = {p['f_out_rv']:.3f})")
    return dict(rv_points_outliers=n, rv_points=int(np.isfinite(po).sum()))


def photometry_summary(fitter, p):
    """Per data set: points, eclipse windows, rms of the residuals [ppt],
    jitter, J, l3, normalisation (1 for eclipse-window sets: each window has
    its own baseline), exposure time and sub-samples. Printed and returned
    for summary.json."""
    rows = {}
    for s in fitter.phot:
        r = s.flux - fitter.model_flux(p, s)
        rows[s.name] = dict(
            band=s.band, n=int(len(s.t)),
            n_windows=int(np.unique(s.win[s.win >= 0]).size) if s.windowed else 0,
            rms_ppt=float(1e3 * np.std(r)),
            jitter_ppt=float(1e3 * (np.exp(p[f"lnjit_{s.name}"]) if s.fit_jitter else s.jitter_frozen)),
            J=float(fitter.surface_brightness_ratio(p, s)), l3=float(fitter.third_light(p, s)),
            norm=float(fitter.norm(p, s)), exptime_s=float(86400 * s.texp), nsub=int(s.nsub))
        if not s.fit_jitter:        # red-noise inflated errors, jitter frozen at its white MAP value
            rows[s.name].update(red_noise_beta=float(s.beta), jitter_frozen=True)
    if len(rows) > 1:
        print("  set              N  windows  rms[ppt]  jit[ppt]     J       l3")
        for n, d in rows.items():
            print(f"  {n:12s} {d['n']:6d} {d['n_windows']:6d} {d['rms_ppt']:9.3f} {d['jitter_ppt']:9.3f}"
                  f" {d['J']:8.4f} {d['l3']:+8.4f}")
    return rows


def run(fitter, guess, outdir: Path, mcmc: dict, label="", theta_map=None, extra=None,
        marginalise_baselines=False):
    """MAP fit (skipped if theta_map is given), then MCMC (skipped if
    mcmc['nsteps'] == 0), then plots + summary (plus the dict `extra`).
    marginalise_baselines: sample the posterior marginalised over the
    eclipse-window baseline coefficients (fit.EBFitter.marginalise_baselines)
    instead of the profile posterior; the MAP fit (least squares) is always on
    the profile, which is a fine starting point."""
    outdir.mkdir(parents=True, exist_ok=True)
    theta0 = (np.asarray(theta_map, float) if theta_map is not None
              else fitter.optimise(fitter.initial_vector(guess)))
    print("MAP estimate:")
    for n, v in zip(fitter.names, theta0):
        print(f"  {n:20s} {v: .8g}")
    from . import plots
    if mcmc["nsteps"] == 0:
        flat = theta0[None, :]
        tau = np.full(len(fitter.names), np.nan)
    else:
        if marginalise_baselines and fitter._win:
            fitter.marginalise_baselines = True
            print("  MCMC: eclipse-window baselines marginalised (log det term included)")
        thin_by = int(mcmc.get("thin_by") or 1)
        ckpt = (outdir / "chain_checkpoint.h5") if mcmc.get("checkpoint", True) else None
        meta = dict(mcmc.get("meta") or {}, marginalise_baselines=bool(fitter.marginalise_baselines),
                    n_phot=[int(len(s.t)) for s in fitter.phot],
                    n_rv=None if fitter.rv is None else int(len(fitter.rv.t)))
        sampler, info = fitter.sample(theta0, nwalkers=mcmc.get("nwalkers"), nsteps=mcmc["nsteps"],
                                      checkpoint=ckpt, meta=meta,
                                      converge=bool(mcmc.get("converge", True)), thin_by=thin_by,
                                      min_steps=int(mcmc.get("min_steps") or 0))
        stored = sampler.iteration
        try:
            tau_all = sampler.get_autocorr_time(tol=0)
        except Exception:  # noqa: BLE001
            tau_all = np.full(len(fitter.names), np.nan)
        # burn-in and thinning from tau (stored-step units) unless given explicitly:
        # discard 3 tau_max, keep every tau_min/2 (emcee docs), never more than half the chain
        if mcmc.get("burn") is not None:
            burn = int(np.ceil(mcmc["burn"] / thin_by))
        elif np.isfinite(tau_all).all():
            burn = int(np.ceil(3 * np.max(tau_all)))
        else:
            burn = stored // 2
        burn = min(burn, stored // 2)
        if mcmc.get("thin") is not None:
            thin = max(1, int(mcmc["thin"]) // thin_by)
        elif np.isfinite(tau_all).all():
            thin = max(1, int(0.5 * np.min(tau_all)))
        else:
            thin = 1
        flat = sampler.get_chain(discard=burn, thin=thin, flat=True)
        try:
            tau = sampler.get_autocorr_time(discard=burn, quiet=True)
        except Exception:  # noqa: BLE001
            tau = np.full(len(fitter.names), np.nan)
        mcmc_info = dict(converged=info["converged"], steps=info["steps"], thin_by=thin_by,
                         stored_steps=int(stored), burn_steps=int(burn * thin_by),
                         thin_steps=int(thin * thin_by), resumed=bool(info["resumed"]),
                         nwalkers=int(sampler.nwalkers),
                         acceptance_mean=float(np.mean(sampler.acceptance_fraction)),
                         tau_steps={n: float(t * thin_by) for n, t in zip(fitter.names, tau_all)},
                         convergence_rule=f"length > {fit.MCMC_CONVERGE_NTAU} tau for every parameter,"
                                          f" tau stable to {fit.MCMC_CONVERGE_DTAU:.0%}",
                         history=info["history"])
        if info["converged"] is False:
            print(f"  WARNING: MCMC NOT converged after {info['steps']} steps"
                  f" (length/tau_max = {stored / np.nanmax(tau_all):.1f}); errors are provisional."
                  " Rerun to continue the chain from the checkpoint with a larger --nsteps.")

    der = fit.derived_samples(fitter, flat)
    p_med = fitter.unpack(np.median(flat, axis=0))
    stored_len = (stored - burn) if mcmc["nsteps"] != 0 else 0
    summary = dict(label=label, n_samples=int(len(flat)), map_only=mcmc["nsteps"] == 0,
                   autocorr_time=dict(zip(fitter.names, map(float, tau))),
                   chain_length_over_tau=float(stored_len / np.nanmax(tau))
                   if np.isfinite(tau).any() else float("nan"),
                   fitted=fit.summarise({n: flat[:, i] for n, i in fitter.idx.items()}),
                   derived=fit.summarise(der))
    summary.update(rv_swap_summary(fitter, p_med))
    summary.update(rv_outlier_summary(fitter, p_med))
    summary["photometry"] = photometry_summary(fitter, p_med)
    summary["limb_darkening_fit"] = ld_summary(fitter, p_med)
    summary["marginalise_baselines"] = bool(fitter.marginalise_baselines)
    if mcmc["nsteps"] != 0:
        summary["mcmc"] = mcmc_info
    summary.update(extra or {})
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "chain.npz", flat=flat, names=np.array(fitter.names),
                        **{f"derived_{k}": v for k, v in der.items()})
    plots.light_curves(fitter, p_med, outdir / "light_curves.png", label)
    plots.eclipse_zoom(fitter, p_med, outdir / "eclipse_zoom.png", label)
    for b in dict.fromkeys(s.band for s in fitter.phot):
        # the exact photometry that was fitted (detrended and trimmed; raw flux in
        # eclipse windows), one file per band, with the model and its baseline
        parts = []
        for s in fitter.phot:
            if s.band != b:
                continue
            m0, base = fitter.components(p_med, s)
            parts.append(pd.DataFrame(dict(set=s.name, time_btjd=s.t, flux=s.flux, flux_err=s.err,
                                           model=base * m0, baseline=base, eclipse_model=m0,
                                           win=s.win if s.win is not None else -1)))
        sets_b = [s.name for s in fitter.phot if s.band == b]
        name = sets_b[0] if len(sets_b) == 1 else b
        pd.concat(parts).to_csv(outdir / f"fitted_phot_{name}.csv", index=False)
    if fitter.rv is not None:
        plots.rv_curve(fitter, p_med, outdir / "rv_curve.png", label)
    if len(flat) > 100:
        plots.corner_plot(der, outdir / "corner_absolute.png")
    return summary


# ------------------------------------------------------------------ jackknife
JACKKNIFE_KEYS = ("r1", "r2", "k", "R1", "R2", "M1", "M2")


def set_sector(name):
    """TESS sector of a set named like '<prefix>_s<sector>', else None."""
    import re
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def sector_groups(sector_times: dict, n_groups=None, gap_days=75.0, min_groups=3, max_groups=8,
                  default_groups=4):
    """Split sectors into contiguous groups (in time) for the jackknife.

    sector_times: {sector: (first time, last time)}. With n_groups None the
    sectors are split at gaps of more than gap_days between consecutive
    sectors (i.e. by observing season, roughly TESS year), if that gives
    min_groups..max_groups groups; otherwise (or with n_groups given) into
    n_groups (default default_groups) contiguous groups of as equal a number
    of sectors as possible, never more groups than sectors.
    Returns (list of lists of sectors, description of the rule used)."""
    secs = sorted(sector_times, key=lambda s: sector_times[s][0])
    if not secs:
        return [], "no sectors"
    if n_groups is None:
        groups = [[secs[0]]]
        for a, b in zip(secs[:-1], secs[1:]):
            if sector_times[b][0] - sector_times[a][1] > gap_days:
                groups.append([])
            groups[-1].append(b)
        if min_groups <= len(groups) <= max_groups:
            return groups, f"observing seasons (gaps > {gap_days:g} d between sectors)"
        n_groups = default_groups
    n = int(min(max(n_groups, 1), len(secs)))
    return [list(map(int, g)) for g in np.array_split(np.array(secs), n)], \
        f"{n} contiguous groups of sectors"


def subset_fitter(fitter: fit.EBFitter, keep_sets):
    """A fitter with the same settings (bands, priors, RVs, flags) but only
    the photometric sets named in keep_sets."""
    import copy
    import dataclasses
    phot = [s for s in fitter.phot if s.name in set(keep_sets)]
    bands = {b: copy.deepcopy(fitter.bands[b]) for b in {s.band for s in phot}}
    return dataclasses.replace(fitter, phot=phot, bands=bands)


def subset_start(sub: fit.EBFitter, p_full: dict):
    """Starting dict for a subset fitter from a solution of the full one: a
    band that had J (or l3) per set but has one set left gets the band-level
    parameter from the median of its sets' values."""
    g = dict(p_full)
    for b in sub.bands_present:
        for pre in ("J_", "l3_"):
            vals = [p_full[f"{pre}{s.name}"] for s in sub.phot
                    if s.band == b and f"{pre}{s.name}" in p_full]
            if vals and f"{pre}{b}" not in g:
                g[f"{pre}{b}"] = float(np.median(vals))
    return fill_guess(sub, g)


def jackknife_statistics(replicates, full=None):
    """Delete-one-group jackknife of one quantity from its G replicates
    theta_(-g) (all data except group g):

        var = (G - 1) / G * sum_g (theta_(-g) - theta_bar)^2,

    theta_bar the mean of the replicates; err_jackknife = sqrt(var) is the
    error of the all-data value. mean_minus_full: theta_bar - full (the
    all-data value), if given (a diagnostic: a value much larger than
    err_jackknife means one group pulls the fit); bias_jk = (G - 1) x that is
    the jackknife bias estimate (full - bias_jk is the bias-corrected value),
    but with a handful of groups it is noise unless it is several
    err_jackknife.
    With G groups the error is itself uncertain by ~1/sqrt(2 (G - 1))
    (err_rel_uncertainty: 71% for G = 2, 50% for G = 3, 41% for G = 4), so
    t68 = Student-t quantile for 68.27% with G - 1 degrees of freedom
    (1.84, 1.32, 1.20, 1.14 for G = 2..5) and err68 = t68 x err_jackknife
    is the half-width of a 68% interval. Groups are treated alike whatever
    their size (the standard delete-a-group jackknife)."""
    from scipy.stats import t as student_t
    x = np.asarray(replicates, float)
    G = x.size
    out = dict(n_groups=G, mean=float(x.mean()) if G else np.nan)
    if full is not None:
        out["full"] = float(full)
        out["mean_minus_full"] = float(x.mean() - full) if G else np.nan
        out["bias_jk"] = float((G - 1) * (x.mean() - full)) if G else np.nan
    if G < 2:
        return dict(out, err_jackknife=np.nan, err_rel_uncertainty=np.nan, t68=np.nan, err68=np.nan)
    err = float(np.sqrt((G - 1) / G * np.sum((x - x.mean()) ** 2)))
    t68 = float(student_t.ppf(0.5 + 0.5 * 0.682689492, G - 1))
    return dict(out, err_jackknife=err, err_rel_uncertainty=float(1 / np.sqrt(2 * (G - 1))),
                t68=t68, err68=t68 * err)


def _jk_values(f: fit.EBFitter, p: dict):
    d = fit.derived_samples(f, np.array([[p[n] for n in f.names]]))
    out = {k: float(np.ravel(d[k])[0]) for k in JACKKNIFE_KEYS if k in d}
    out["k"] = float(p["k"])
    out["a"] = float(np.ravel(d["a"])[0])
    if any(s.band == "TESS" for s in f.phot):   # TESS light ratio, as in lightratio.fitted_dm
        from .lightratio import fitted_dm
        out["dm_TESS"] = fitted_dm(f, p, "TESS")[0]
    return out


def jackknife_fit(fitter: fit.EBFitter, theta_full, groups, band="TESS", keep_other_phot=True,
                  per_group=False, verbose=True):
    """Delete-one-group jackknife over groups of `band` sectors: MAP fit
    (least squares, started from the all-data solution theta_full) of all
    data except group g, for each g; see jackknife_statistics. The RVs (and,
    with keep_other_phot, the other photometry, e.g. Gaia G) are in every
    fit. Without keep_other_phot the reference 'full' values come from a
    refit of the RVs plus all `band` data, so that the replicates and the
    reference see the same kinds of data.
    per_group: also fit each group ALONE (RVs plus that group), a cruder
    diagnostic of the scatter between groups (same cost again).
    Returns {'groups': [dict(group, sectors, sets, n_points, values[, values_alone])],
    'stats': {key: jackknife_statistics}, 'full': all-data values}."""
    theta_full = np.asarray(theta_full, float)
    p_full = fitter.unpack(theta_full)
    is_band = {s.name: s.band == band and set_sector(s.name) is not None for s in fitter.phot}
    other = [s.name for s in fitter.phot if not is_band[s.name] and keep_other_phot]
    if keep_other_phot or len(other) == len([s for s in fitter.phot if not is_band[s.name]]):
        full = _jk_values(fitter, p_full)
    else:   # Gaia photometry left out: the reference is refitted without it too
        ref = subset_fitter(fitter, [n for n, b in is_band.items() if b])
        th = ref.optimise(ref.initial_vector(subset_start(ref, p_full)), verbose=False)
        full = _jk_values(ref, ref.unpack(th))

    def fit_sets(names):
        sub = subset_fitter(fitter, names)
        th = sub.optimise(sub.initial_vector(subset_start(sub, p_full)), verbose=False)
        return _jk_values(sub, sub.unpack(th))

    rows = []
    groups = list(groups)
    todo = []                 # (index, sectors, sets left out, sets kept): groups actually fitted
    for i, secs in enumerate(groups):
        grp = [n for n, b in is_band.items() if b and set_sector(n) in secs]
        rest = [n for n, b in is_band.items() if b and n not in grp]
        if grp and rest:
            todo.append((i, secs, grp, rest))
    for i, secs, grp, rest in todo:
        n_pts = int(sum(len(s.t) for s in fitter.phot if s.name in grp))
        if verbose:
            print(f"[progress] jackknife group {len(rows) + 1} of {len(todo)}", flush=True)
        row = dict(group=i + 1, sectors=[int(s) for s in secs], sets=grp, n_points=n_pts,
                   values=fit_sets(rest + other))
        if per_group:
            row["values_alone"] = fit_sets(grp + other)
        rows.append(row)
        if verbose:
            v = row["values"]
            print(f"  without group {i + 1} (sectors {', '.join(map(str, secs))}; {n_pts} points): "
                  + ", ".join(f"{k} {v[k]:.5f}" for k in JACKKNIFE_KEYS))
            if per_group:
                v = row["values_alone"]
                print(f"     group {i + 1} alone: " + ", ".join(f"{k} {v[k]:.5f}" for k in JACKKNIFE_KEYS))
    stats = {}
    if rows:
        extra_keys = ("dm_TESS",) if all("dm_TESS" in r["values"] for r in rows) and "dm_TESS" in full else ()
        for k in (*JACKKNIFE_KEYS, "a", *extra_keys):
            stats[k] = jackknife_statistics([r["values"][k] for r in rows], full[k])
            if per_group:
                alone = np.array([r["values_alone"][k] for r in rows])
                stats[k]["sd_groups_alone"] = float(np.std(alone, ddof=1)) if alone.size > 1 else np.nan
    return dict(groups=rows, stats=stats, full=full)


def _normalise_options(opts):
    """Run options as they come back from summary.json (tuples -> lists)."""
    return None if opts is None else json.loads(json.dumps(opts, default=lambda x: x.item()
                                                           if isinstance(x, np.generic) else str(x)))


def variant_fitter(fitter: fit.EBFitter, band_changes: dict):
    """Copy of `fitter` (same data, priors, RVs, flags) with BandSettings
    fields changed per band: {band: {field: value}}. The same mechanism as
    subset_fitter; used for the systematics block."""
    import copy
    import dataclasses
    bands = {b: copy.deepcopy(v) for b, v in fitter.bands.items()}
    for b, ch in band_changes.items():
        for k, v in ch.items():
            setattr(bands[b], k, v)
    return dataclasses.replace(fitter, bands=bands)


def systematics_fits(fitter: fit.EBFitter, theta_map, band="TESS", verbose=True):
    """Model-systematic variations of the MAP solution: rerun the MAP (started
    from the main solution) with (i) the `band` third light fixed at 0 (no
    per-set l3 and no Gaia-based l3 either) and (ii) the limb darkening fixed at the table values
    (the fitter's ld1, ld2: the prior centres) with l3 as in the main fit.
    A variant that would not differ from the main fit (no free l3 / no free
    LD) is skipped. Returns {'main': values, 'l3_fixed_0' / 'ld_fixed':
    dict(values, dR_over_R={R1, R2}, max_dR_over_R), 'max_dR_over_R': the
    largest over the variants (None if none ran)}, values being r1, r2, k, R1,
    R2, M1, M2 (JACKKNIFE_KEYS). The max |dR|/R is the model-systematic term
    to quote beside the jackknife error."""
    p_main = fitter.unpack(np.asarray(theta_map, float))
    main = _jk_values(fitter, p_main)
    changes = {}
    bs = fitter.bands.get(band)
    if bs is not None and (bs.fit_l3 or bs.l3_per_set or bs.l3_from_gaia):
        changes["l3_fixed_0"] = {band: dict(fit_l3=False, l3_per_set=False, l3=0.0,
                                            l3_from_gaia=False)}
    ld_bands = {b: dict(fit_ld=False) for b, v in fitter.bands.items() if v.fit_ld}
    if ld_bands:
        changes["ld_fixed"] = ld_bands
    out = dict(main=main, max_dR_over_R=None)
    worst = []
    for k, (name, ch) in enumerate(changes.items(), 1):
        if verbose:
            print(f"[progress] systematics {k} of {len(changes)}: {name}", flush=True)
        sub = variant_fitter(fitter, ch)
        start = fill_guess(sub, p_main)
        th = sub.optimise(sub.initial_vector(start), verbose=False)
        vals = _jk_values(sub, sub.unpack(th))
        d = {k: float(abs(vals[k] - main[k]) / main[k]) for k in ("R1", "R2")}
        out[name] = dict(values=vals, dR_over_R=d, max_dR_over_R=max(d.values()))
        worst.append(out[name]["max_dR_over_R"])
    if worst:
        out["max_dR_over_R"] = float(max(worst))
    if verbose:
        keys = [k for k in JACKKNIFE_KEYS if k in main]
        print("  systematics (MAP refits from the main solution):")
        print(f"    {'':22s}" + "".join(f"{k:>10s}" for k in keys) + "   max|dR|/R")
        print(f"    {'main':22s}" + "".join(f"{main[k]:10.5f}" for k in keys))
        for name in changes:
            v = out[name]
            print(f"    {name:22s}" + "".join(f"{v['values'][k]:10.5f}" for k in keys)
                  + f"   {100 * v['max_dR_over_R']:7.2f}%")
        for name in ("l3_fixed_0", "ld_fixed"):
            if name not in changes:
                print(f"    {name:22s} skipped: nothing free to fix")
    return out


def combine_radius_errors(stats: dict, chain_path, options=None):
    """Radius errors combining the light curve and the MCMC (scale): R = r a, so

        sigma_R^2 = (a sigma_r)^2 + (r sigma_a,MCMC)^2,

    where the light-curve part is sigma_r = max(sigma_r,jk, sigma_r,MCMC): the
    jackknife error of the fractional radius (in the *_68 values t68 x that:
    see jackknife_statistics) can come out below the formal MCMC error with
    few groups, and the MCMC error is a floor. sigma_a is the MCMC error of
    the semi-major axis (from the RVs: K1 + K2, P, i). The two parts are
    independent to a good approximation (r comes from the light curve, a
    mostly from the RVs). Masses: the MCMC values alone (the RVs are shared by
    every jackknife fit). chain_path: chain.npz of step 4 (an MCMC run, not
    --map-only). Returns a dict, or None without a usable chain.

    options: the run options of the jackknife fit (the driver's
    extra['options']). If given and the chain's (summary.json next to
    chain_path) differ or are missing, the two belong to different models
    (third light, limb darkening, baselines, ...) and are NOT combined: a
    message is printed and the jackknife-only result is returned
    (combined=False): the all-data MAP R with errors a sigma_r,jk (and
    t68 x that for the 68% value), the masses without errors."""
    from pathlib import Path as _P
    path = _P(chain_path)
    if not path.exists():
        return None
    ch = np.load(path)
    if "derived_a" not in ch or np.size(ch["derived_a"]) < 100:
        return None
    if options is not None:
        try:
            chain_opts = json.loads((path.parent / "summary.json").read_text()).get("options")
        except (OSError, ValueError):
            chain_opts = None
        mine = _normalise_options(options)
        if chain_opts != mine:
            diff = sorted(k for k in set(mine) | set(chain_opts or {})
                          if (chain_opts or {}).get(k) != mine.get(k)) if chain_opts else ["(unreadable)"]
            print("  WARNING: the chain's run options differ from the jackknife's "
                  f"({', '.join(diff)}): the MCMC belongs to another model setup, so the errors "
                  "are NOT combined. Reporting the jackknife-only result: the all-data MAP R "
                  "with errors a sigma_r,jk. Rerun step 4 with the same options for the combination.")
            a = stats["a"]["full"]
            out = dict(chain=str(path), combined=False, options_mismatch=diff, a=float(a))
            for i in (1, 2):
                st = stats[f"r{i}"]
                out[f"R{i}"] = dict(value=float(stats[f"R{i}"]["full"]),
                                    sigma=float(a * st["err_jackknife"]),
                                    sigma_68=float(a * st["err68"]),
                                    from_jackknife=float(a * st["err_jackknife"]),
                                    source="jackknife only (all-data MAP)")
                out[f"M{i}"] = dict(value=float(stats[f"M{i}"]["full"]), sigma=float("nan"),
                                    source="all-data MAP, no error (chain not comparable)")
            return out

    def ms(x):
        lo, med, hi = np.percentile(np.asarray(x, float), [15.865, 50, 84.135])
        return float(med), float(0.5 * (hi - lo))
    a, sa = ms(ch["derived_a"])
    out = dict(chain=str(path), combined=True, a=a, sigma_a_mcmc=sa)
    for i in (1, 2):
        r, sr_mc = ms(ch[f"derived_r{i}"])
        R, sR_mc = ms(ch[f"derived_R{i}"])
        st = stats[f"r{i}"]
        sr = max(st["err_jackknife"], sr_mc)
        sr68 = max(st["err68"], sr_mc)
        out[f"R{i}"] = dict(value=R, sigma_mcmc=sR_mc,
                            sigma=float(np.hypot(a * sr, r * sa)),
                            sigma_68=float(np.hypot(a * sr68, r * sa)),
                            from_jackknife=float(a * st["err_jackknife"]),
                            from_light_curve=float(a * sr), from_a=float(r * sa),
                            sigma_r=float(sr), sigma_r_jackknife=float(st["err_jackknife"]),
                            sigma_r_mcmc=sr_mc)
        M, sM = ms(ch[f"derived_M{i}"])
        out[f"M{i}"] = dict(value=M, sigma=sM, source="MCMC (RVs shared by all jackknife fits)")
    return out
