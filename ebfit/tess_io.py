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


def read_lightcurve(path) -> pd.DataFrame:
    """PDCSAP flux, good-quality cadences, normalised to the file median."""
    from astropy.io import fits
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
                             band="TESS", sector=sector))


def _clipped_polyfit(x, y, deg, nsig=3.0):
    """Polynomial fit, refitted once without upward outliers (flares)."""
    c = np.polyfit(x, y, deg)
    r = y - np.polyval(c, x)
    keep = r < nsig * 1.4826 * np.median(np.abs(r)) + 1e-12
    if keep.sum() > deg + 5 and not keep.all():
        c = np.polyfit(x[keep], y[keep], deg)
    return c


def detrend(t, f, oot, window=1.0, deg=2, min_side=10):
    """Divide out slow variability (spots, systematics).

    Out of eclipse: local degree-`deg` fit to out-of-eclipse points within
    `window` days (evaluated every window/20 and interpolated; flares clipped).
    Across each eclipse (each run of ~oot): a degree-`deg` polynomial fitted to
    the out-of-eclipse points on both sides, within one run-length (at least
    0.05 d) of the edges. (A running median lags curved spot modulation and is
    one-sided at eclipse edges, which distorts ingress/egress - exactly the
    part of the light curve that sets the radii.)
    """
    t, f, oot = np.asarray(t, float), np.asarray(f, float), np.asarray(oot, bool)
    to, fo = t[oot], f[oot]
    # local quadratic on a coarse grid, one clip of flares (upward outliers)
    grid = np.arange(t.min(), t.max() + window / 20, window / 20)
    gv = np.full(grid.size, np.nan)
    lo = np.searchsorted(to, grid - window / 2)
    hi = np.searchsorted(to, grid + window / 2)
    for i in np.flatnonzero(hi - lo >= 10):
        x, y = to[lo[i]:hi[i]] - grid[i], fo[lo[i]:hi[i]]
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

    # polynomial bridges over each in-eclipse run (split runs at data gaps)
    ine = np.flatnonzero(~oot)
    if ine.size:
        breaks = np.flatnonzero((np.diff(ine) > 1) | (np.diff(t[ine]) > 0.02)) + 1
        for run in np.split(ine, breaks):
            ta, tb = t[run[0]], t[run[-1]]
            pad = max(tb - ta, 0.05)
            left = oot & (t >= ta - pad) & (t < ta)
            right = oot & (t > tb) & (t <= tb + pad)
            if left.sum() < min_side or right.sum() < min_side:
                continue                     # eclipse at a gap edge: keep the median
            use = left | right
            tm = 0.5 * (ta + tb)
            c = _clipped_polyfit(t[use] - tm, f[use], deg)
            span = (t >= ta - pad) & (t <= tb + pad)
            trend[span] = np.polyval(c, t[span] - tm)

    good = np.isfinite(trend)
    trend[~good] = np.interp(t[~good], t[good], trend[good]) if good.any() else 1.0
    return f / trend
