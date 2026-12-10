"""Optional: TESS light curves from MAST, to pin down the radii.

Gaia gives ~100-200 photometric epochs over 66 months, so only a handful land
inside an eclipse. That is enough to get the inclination and a rough radius
sum, but percent-level radii need a densely sampled light curve; TESS gives
2-min or 10/30-min cadence for most of the sky.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def find_tic(ra, dec, pmra=0.0, pmdec=0.0, gmag=None, epoch=2017.5, radius_arcsec=10.0):
    """TIC entry for a Gaia source.

    TIC positions are at epoch J2000, Gaia DR4's at J2017.5, so nearby stars
    can have moved many arcsec: the Gaia position is first moved back to J2000
    with its proper motion. Among TIC stars within `radius_arcsec` the one
    closest in position, with Tmag close to what the Gaia G suggests, wins.
    Returns (tic_id, table_of_neighbours)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs
    dt = 2000.0 - epoch
    dec0 = dec + (pmdec or 0.0) * dt / 3.6e6
    ra0 = ra + (pmra or 0.0) * dt / 3.6e6 / np.cos(np.radians(dec))
    tab = Catalogs.query_region(SkyCoord(ra0 * u.deg, dec0 * u.deg),
                                radius=radius_arcsec * u.arcsec, catalog="TIC")
    if len(tab) == 0:
        return None, None
    score = np.asarray(tab["dstArcSec"], float)
    if gmag is not None:   # for red stars Tmag is ~0.5-1.5 mag brighter than G
        score = score + 3.0 * np.abs(np.asarray(tab["Tmag"], float) - (gmag - 1.0))
    tab = tab[np.argsort(score)]
    return int(tab["ID"][0]), tab


def download_lightcurves(tic: int, outdir: Path):
    """SPOC 2-min light curves, falling back to TESS-SPOC FFI light curves."""
    from astroquery.mast import Observations
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for coll, prov in (("TESS", "SPOC"), ("HLSP", "TESS-SPOC")):
        obs = Observations.query_criteria(target_name=str(tic), obs_collection=coll,
                                          dataproduct_type="timeseries", provenance_name=prov)
        if len(obs) == 0:
            continue
        prods = Observations.get_product_list(obs)
        # 2-min "lc.fits" only: 20-s "fast-lc.fits" files duplicate the same sectors
        prods = prods[[str(d).endswith("lc.fits") and not str(d).endswith("fast-lc.fits")
                       for d in prods["productFilename"]]]
        if len(prods) == 0:
            continue
        man = Observations.download_products(prods, download_dir=str(outdir))
        paths += [Path(p) for p in man["Local Path"]]
        break
    return paths


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def exposure_from_header(hdr) -> float:
    """Exposure (smearing) time [s] of one cadence from a TESS light-curve
    header (extension 1): TIMEDEL [d], the cadence (TESS co-adds 2-s frames
    over the whole cadence, so the light is spread over all of it), else
    FRAMETIM [s] x NUM_FRM; NaN if neither is there."""
    td = _num(hdr.get("TIMEDEL"))
    if np.isfinite(td) and td > 0:
        return 86400.0 * td
    ft, nf = _num(hdr.get("FRAMETIM")), _num(hdr.get("NUM_FRM"))
    if np.isfinite(ft) and np.isfinite(nf) and ft * nf > 0:
        return ft * nf
    return np.nan


def header_info(path) -> dict:
    """sector, exptime_s (see exposure_from_header), crowdsap and flfrcsap
    (SPOC's crowding metric: fraction of the aperture flux from the target,
    which PDCSAP has removed the rest of; and the fraction of the target's
    flux inside the aperture) of one light-curve file."""
    from astropy.io import fits
    h0, h1 = fits.getheader(path, 0), fits.getheader(path, 1)
    return dict(sector=int(h0.get("SECTOR", -1)), exptime_s=exposure_from_header(h1),
                crowdsap=_num(h1.get("CROWDSAP")), flfrcsap=_num(h1.get("FLFRCSAP")),
                file=Path(path).name)


def sector_headers(raw_dir) -> pd.DataFrame:
    """header_info of every light-curve file below raw_dir (the download
    directory of 03_download_tess.py), one row per file; empty if none."""
    rows = [header_info(f) for f in sorted(Path(raw_dir).rglob("*lc.fits"))]
    return pd.DataFrame(rows, columns=["sector", "exptime_s", "crowdsap", "flfrcsap", "file"])


def read_lightcurve(path) -> pd.DataFrame:
    """PDCSAP flux, good-quality cadences, normalised to the file median,
    with the exposure time and crowding metrics of the file's header
    (columns exptime_s, crowdsap, flfrcsap; see header_info)."""
    from astropy.io import fits
    info = header_info(path)
    with fits.open(path) as h:
        d = h[1].data
        sector = h[0].header.get("SECTOR", -1)
        crowd = h[1].header.get("CROWDSAP")
        if crowd is not None and crowd < 0.5:
            print(f"  WARNING sector {sector}: CROWDSAP={crowd:.3f}, i.e. only {100 * crowd:.0f}% of the "
                  "aperture flux is from this TIC star. Wrong TIC match, or a blended target.")
        t, f, e, q = (np.array(d[c], float) for c in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY"))
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
    med = np.median(f[m])
    return pd.DataFrame(dict(time_btjd=t[m], flux=f[m] / med, flux_err=e[m] / med,
                             band="TESS", sector=sector, exptime_s=info["exptime_s"],
                             crowdsap=info["crowdsap"], flfrcsap=info["flfrcsap"]))


def _clipped_lstsq(A, y, nsig=3.0):
    """Linear least squares, refitted once without upward outliers (flares)."""
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ c
    keep = r < nsig * 1.4826 * np.median(np.abs(r)) + 1e-12
    if keep.sum() > A.shape[1] + 5 and not keep.all():
        c = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
    return c


def _clipped_polyfit(x, y, deg, nsig=3.0):
    """Polynomial fit, refitted once without upward outliers (flares).
    Coefficients highest power first, as np.polyval wants."""
    return _clipped_lstsq(np.vander(x, deg + 1), y, nsig)


def _mad_std(r):
    r = r[np.isfinite(r)]
    return 1.4826 * np.median(np.abs(r - np.median(r))) if r.size else np.nan


def _bridge_design(t, tm, hw, deg, period, t0, nharm):
    """Polynomial in (t - tm) / hw, plus `nharm` harmonics of the orbital phase."""
    x = (t - tm) / hw
    cols = [x**j for j in range(deg + 1)]
    if period:
        ph = 2 * np.pi * (t - t0) / period
        for n in range(1, nharm + 1):
            cols += [np.cos(n * ph), np.sin(n * ph)]
    return np.column_stack(cols)


def _harmonic_bridge(t, f, oot, local, span, tm, hw, deg, period, t0, nharm, min_pts):
    """Harmonics of the orbital phase plus a degree-`deg` polynomial in time,
    fitted to the out-of-eclipse points within `hw` of `tm` and evaluated on
    `span`; None unless it follows that light as well as the short local fit
    `local` does (it won't if the spots are not synchronised, or change within
    the window)."""
    use = oot & (np.abs(t - tm) <= hw)
    dd = (deg, period, t0, nharm)
    if use.sum() < 2 * nharm + deg + 1 + min_pts:
        return None
    A = _bridge_design(t[use], tm, hw, *dd)
    c = _clipped_lstsq(A, f[use])
    rh = _mad_std(f[use] - A @ c)
    rl = _mad_std(f[use] - local[use])
    if not (np.isfinite(rl) and rh <= 1.2 * rl):
        return None
    return _bridge_design(t[span], tm, hw, *dd) @ c


def _plausible(b, fref, lref):
    """Is the bridge `b` a believable trend, given the out-of-eclipse flux `fref`
    near it and the local trend `lref` there? It must be positive and stay
    within the range the local trend covers there, give or take 10 x the
    point-to-point scatter (or half that range, for spot minima that fall
    inside the mask)."""
    lr = lref[np.isfinite(lref)]
    if not np.all(np.isfinite(b)) or np.any(b <= 0) or lr.size < 2:
        return False
    noise = _mad_std(fref - lref)
    m = max(10 * noise if np.isfinite(noise) else 0.0, 0.5 * np.ptp(lr), 1e-3)
    return b.min() >= lr.min() - m and b.max() <= lr.max() + m


def detrend(t, f, oot, window=1.0, deg=2, min_side=10, period=None, t0=0.0, nharm=2,
            bridge_halfwidth=None, min_gap_frac=0.05, max_hole=0.25):
    """Divide out slow variability (spots, systematics). Call once per sector.

    Returns f / trend, with NaN where no trend could be trusted (eclipses cut
    by a data gap that can't be bridged safely): callers must drop those.

    Out of eclipse: local degree-`deg` fit to out-of-eclipse points within
    `window` days (evaluated every window/20 and interpolated; flares clipped;
    not extrapolated beyond the points it was fitted to).

    Across each eclipse (each run of ~oot; runs are split at data gaps longer
    than `max_hole` days) the trend is bridged by a model fitted only to
    out-of-eclipse points (a running median lags curved spot modulation and is
    one-sided at eclipse edges, which distorts ingress/egress - exactly the
    part of the light curve that sets the radii):

    * Only if there are >= `min_side` out-of-eclipse points within one run
      length (at least 0.05 d) of BOTH edges of the run (plus the length of a
      data hole of up to `max_hole` days right next to that edge):

      - `period` given (recommended): spots on stars in close binaries
        co-rotate with the orbit, so the bridge is `nharm` harmonics of the
        orbital phase (phase zero at `t0`) plus a degree-`deg` polynomial in
        time for slow changes, fitted to the out-of-eclipse points within
        `bridge_halfwidth` (default 0.75 P, at least 3 run lengths) of the
        eclipse centre. Those points cover every out-of-eclipse phase, so the
        harmonics are pinned down on the same orbit(s) and interpolate the
        masked phases exactly for synchronised spots. (A quadratic in time
        cannot: with the pipeline's mask, 2.5 x the radius sum, the gap is
        ~0.2 P at r1 + r2 = 0.24 and a quadratic over it biased r1, r2 by
        ~+1%/-1% for 3% spots.) Used only for gaps longer than
        `min_gap_frac` x P (shorter ones are bridged well by the polynomial
        below) and only if, on the points it was fitted to, its residual
        scatter is within 20% of that of the local `window` fit; otherwise
        (spots not synchronised, or evolving within the window) the
        polynomial bridge is used.
      - otherwise: degree-`deg` polynomial in time fitted to the points within
        one run length of the edges.

    * One-sided support (an eclipse cut by the start or end of the data or a
      gap): polynomials are never extrapolated. With `period` given, the
      harmonics plus only a linear term in time are fitted to the
      out-of-eclipse points within 2 x the bridge half-width, and used if they
      follow that light as well as above. Otherwise the run is set to NaN.

    Every bridge must also pass a sanity check (positive, and within the range
    of the local trend nearby give or take 10 x the scatter); a final guard
    sets to NaN any trend that is non-positive, outside 0.5-1.5 x the sector's
    out-of-eclipse median, or more than max(10 MAD, 0.05) from it.
    """
    t, f, oot = np.asarray(t, float), np.asarray(f, float), np.asarray(oot, bool)
    to, fo = t[oot], f[oot]
    # local quadratic on a coarse grid, one clip of flares (upward outliers);
    # only where the grid point is inside the span of the points (no extrapolation)
    step = window / 20
    grid = np.arange(t.min(), t.max() + step, step)
    gv = np.full(grid.size, np.nan)
    lo = np.searchsorted(to, grid - window / 2)
    hi = np.searchsorted(to, grid + window / 2)
    for i in np.flatnonzero(hi - lo >= 10):
        x, y = to[lo[i]:hi[i]] - grid[i], fo[lo[i]:hi[i]]
        if x[0] > step or x[-1] < -step:
            continue
        gv[i] = _clipped_polyfit(x, y, deg)[-1]
    ok = np.isfinite(gv)
    trend = np.full_like(f, np.nan)
    if ok.any():
        trend = np.interp(t, grid[ok], gv[ok])
        # don't extrapolate across long gaps with no out-of-eclipse support
        near = np.searchsorted(to, t)
        dist = np.minimum(np.abs(t - to[np.clip(near - 1, 0, to.size - 1)]),
                          np.abs(t - to[np.clip(near, 0, to.size - 1)]))
        trend[dist > window] = np.nan

    # bridges over each in-eclipse run (split runs at long data gaps)
    local = trend.copy()
    flag = np.zeros(t.size, bool)
    ine = np.flatnonzero(~oot)
    if ine.size:
        breaks = np.flatnonzero((np.diff(ine) > 1) | (np.diff(t[ine]) > max_hole)) + 1
        for run in np.split(ine, breaks):
            ta, tb = t[run[0]], t[run[-1]]
            tm = 0.5 * (ta + tb)
            pad = max(tb - ta, 0.05)
            # support must be close to each edge; a data hole of up to
            # `max_hole` days right next to the run widens that side by its length
            hole_l = ta - t[run[0] - 1] if run[0] > 0 else np.inf
            hole_r = t[run[-1] + 1] - tb if run[-1] + 1 < t.size else np.inf
            pad_l = pad + (hole_l if hole_l <= max_hole else 0.0)
            pad_r = pad + (hole_r if hole_r <= max_hole else 0.0)
            left = oot & (t >= ta - pad_l) & (t < ta)
            right = oot & (t > tb) & (t <= tb + pad_r)
            span = (t >= ta - pad_l) & (t <= tb + pad_r)
            two_sided = left.sum() >= min_side and right.sum() >= min_side
            hw = bridge_halfwidth or max(0.75 * period if period else window,
                                         0.5 * (tb - ta) + pad)
            ref = oot & (np.abs(t - tm) <= hw)
            cands = []          # candidate trends on `span`, best first

            if two_sided:
                if period and tb - ta > min_gap_frac * period:
                    cands.append(_harmonic_bridge(t, f, oot, local, span, tm, hw,
                                                  deg, period, t0, nharm, min_side))
                use = left | right
                c = _clipped_polyfit(t[use] - tm, f[use], deg)
                cands.append(np.polyval(c, t[span] - tm))
            elif period:        # eclipse cut by a gap: no polynomial extrapolation
                cands.append(_harmonic_bridge(t, f, oot, local, span, tm, 2 * hw,
                                              min(deg, 1), period, t0, nharm, min_side))
            for b in cands:
                if b is not None and _plausible(b[~oot[span]], f[ref], local[ref]):
                    trend[span] = b
                    break
            else:
                flag[run] = True

    good = np.isfinite(trend)
    trend[~good] = np.interp(t[~good], t[good], trend[good]) if good.any() else 1.0
    # final guard: never divide by a trend that can't be right
    if fo.size:
        med = np.median(fo)
        bound = min(max(10 * _mad_std(fo), 0.05), 0.5 * med)
        flag |= ~(trend > 0) | (np.abs(trend - med) > bound)
    out = f / trend
    out[flag] = np.nan
    return out
