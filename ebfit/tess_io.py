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


def find_tic(ra, dec, radius_arcsec=10.0):
    """Nearest TIC entry to a position. Check Tmag looks sensible for the star."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs
    c = SkyCoord(ra * u.deg, dec * u.deg)
    tab = Catalogs.query_region(c, radius=radius_arcsec * u.arcsec, catalog="TIC")
    if len(tab) == 0:
        return None, None
    tab.sort("dstArcSec")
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
        prods = prods[[str(d).endswith("lc.fits") for d in prods["productFilename"]]]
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
        t, f, e, q = (np.array(d[c], float) for c in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY"))
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
    med = np.median(f[m])
    return pd.DataFrame(dict(time_btjd=t[m], flux=f[m] / med, flux_err=e[m] / med,
                             band="TESS", sector=sector))


def detrend(t, f, oot, window=1.0):
    """Divide out slow variability (spots, systematics) with a running median of
    out-of-eclipse points only. `oot` is a boolean mask of out-of-eclipse points;
    `window` in days should be several eclipse durations long but shorter than
    the rotation period if the stars are spotted."""
    t, f = np.asarray(t), np.asarray(f)
    trend = np.full_like(f, np.nan)
    to, fo = t[oot], f[oot]
    for i, ti in enumerate(t):
        lo, hi = np.searchsorted(to, [ti - window / 2, ti + window / 2])
        if hi - lo >= 5:
            trend[i] = np.median(fo[lo:hi])
    good = np.isfinite(trend)
    trend[~good] = np.interp(t[~good], t[good], trend[good]) if good.any() else 1.0
    return f / trend
