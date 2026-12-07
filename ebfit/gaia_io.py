"""Query the Gaia archive and normalise epoch data into simple CSV tables.

Output formats (what the fitter reads):
    photometry CSV: time_btjd, flux, flux_err, band
    RV CSV:         time_btjd, rv1, rv1_err, rv2, rv2_err      (km/s)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BTJD_ZERO = 2457000.0


# ------------------------------------------------------------------ queries
def target_query(cfg) -> str:
    s = cfg.SAMPLE
    where = [f"g.phot_g_mean_mag < {s['gmag_max']}",
             f"g.parallax_over_error > {s['parallax_over_error_min']}",
             f"g.bp_rp > {s['bp_rp_min']}",
             f"g.phot_g_mean_mag + 5 * LOG10(g.parallax / 100.0) > {s['abs_g_min']}"]
    if s.get("ruwe_max"):
        where.append(f"g.ruwe < {s['ruwe_max']}")
    if s.get("require_sb2"):
        where.append("o.semi_amplitude_secondary IS NOT NULL")
    return f"""
SELECT TOP {s['max_rows']}
  g.source_id, g.ra, g.dec, g.parallax, g.parallax_over_error,
  g.phot_g_mean_mag, g.bp_rp, g.ruwe,
  eb.frequency AS eb_frequency, eb.global_ranking AS eb_ranking,
  o.nss_solution_type, o.period, o.period_error,
  o.eccentricity, o.eccentricity_error,
  o.arg_periastron, o.arg_periastron_error,
  o.semi_amplitude_primary, o.semi_amplitude_primary_error,
  o.semi_amplitude_secondary, o.semi_amplitude_secondary_error,
  o.center_of_mass_velocity, o.center_of_mass_velocity_error
FROM {cfg.TABLE_SOURCE} AS g
JOIN {cfg.TABLE_EB} AS eb ON eb.source_id = g.source_id
JOIN {cfg.TABLE_ORBIT} AS o ON o.source_id = g.source_id
WHERE {' AND '.join(where)}
ORDER BY g.phot_g_mean_mag
"""


def run_query(adql: str):
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    return Gaia.launch_job_async(adql).get_results()


def describe_schema(release: str, out_path: Path, pattern=r"eclips|nss_|epoch|vari_summ|gaia_source$"):
    """Write all table names in the release, plus columns of the relevant ones."""
    from astroquery.gaia import Gaia
    tables = Gaia.load_tables(only_names=True)
    names = sorted(t.get_qualified_name() for t in tables
                   if t.get_qualified_name().lower().startswith(release.lower() + "."))
    lines = [f"# Tables in {release}: {len(names)}", *names, ""]
    for n in names:
        if re.search(pattern, n, re.I):
            t = Gaia.load_table(n)
            lines.append(f"## {n}")
            for c in t.columns:
                lines.append(f"  {c.name:40s} {c.unit or '':12s} {(c.description or '')[:90]}")
            lines.append("")
    Path(out_path).write_text("\n".join(lines))
    return names


# ---------------------------------------------------------------- downloads
def download_epoch_products(source_ids, data_release, retrieval_type, outdir: Path):
    """Download one DataLink product for many sources; save raw tables as ECSV."""
    from astroquery.gaia import Gaia
    outdir.mkdir(parents=True, exist_ok=True)
    saved = []
    ids = [int(s) for s in source_ids]
    for start in range(0, len(ids), 500):                 # archive limit per call
        chunk = ids[start:start + 500]
        res = Gaia.load_data(ids=chunk, data_release=data_release,
                             retrieval_type=retrieval_type, data_structure="INDIVIDUAL",
                             format="votable", verbose=False)
        for key, tabs in res.items():
            for tab in tabs:
                t = tab.to_table() if hasattr(tab, "to_table") else tab
                sid = _source_id_of(t, key)
                path = outdir / f"{retrieval_type}_{sid}.ecsv"
                t.write(path, overwrite=True)
                saved.append(path)
    return saved


def _source_id_of(table, key):
    for c in table.colnames:
        if c.lower() == "source_id":
            return int(table[c][0])
    m = re.search(r"(\d{6,})", key)
    return int(m.group(1)) if m else key


# ---------------------------------------------------------------- times
def gaia_time_to_btjd(t, zero_jd):
    return np.asarray(t, float) + zero_jd - BTJD_ZERO


# ---------------------------------------------------------------- columns
def _find(cols, candidates, override=None):
    if override:
        return override
    low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:                              # substring fallback
        for lc, c in low.items():
            if cand in lc:
                return c
    return None


def normalise_photometry(table, zero_jd, overrides=None) -> pd.DataFrame:
    """Gaia epoch photometry (long or wide format) -> time_btjd, flux, flux_err, band."""
    ov = overrides or {}
    df = table.to_pandas() if hasattr(table, "to_pandas") else pd.DataFrame(table)
    cols = list(df.columns)

    rej = [c for c in cols if c.lower().startswith("rejected_by")]
    if rej:
        bad = np.zeros(len(df), bool)
        for c in rej:
            bad |= df[c].fillna(False).astype(bool).to_numpy()
        df = df[~bad]

    band_col = _find(cols, ["band"], ov.get("band"))
    if band_col:                                         # long format (DR3 DataLink style)
        tcol = _find(cols, ["time", "obs_time"], ov.get("time"))
        fcol = _find(cols, ["flux"], ov.get("flux"))
        ecol = _find(cols, ["flux_error"], ov.get("flux_err"))
        out = pd.DataFrame(dict(time=df[tcol], flux=df[fcol], flux_err=df[ecol],
                                band=df[band_col].astype(str).str.strip()))
    else:                                                # wide format
        frames = []
        for b, pre in (("G", "g"), ("BP", "bp"), ("RP", "rp")):
            tcol = _find(cols, [f"{pre}_transit_time", f"{pre}_obs_time"], ov.get(f"time_{b}"))
            fcol = _find(cols, [f"{pre}_transit_flux"], ov.get(f"flux_{b}"))
            ecol = _find(cols, [f"{pre}_transit_flux_error"], ov.get(f"flux_err_{b}"))
            if tcol and fcol and ecol and fcol != ecol:
                frames.append(pd.DataFrame(dict(time=df[tcol], flux=df[fcol],
                                                flux_err=df[ecol], band=b)))
        if not frames:
            raise KeyError(f"Could not identify photometry columns in {cols}. "
                           "Set PHOT_COLUMNS in config.py.")
        out = pd.concat(frames)

    out = out.dropna()
    out = out[(out.flux > 0) & (out.flux_err > 0)]
    out["time_btjd"] = gaia_time_to_btjd(out.pop("time"), zero_jd)
    return out[["time_btjd", "flux", "flux_err", "band"]].sort_values("time_btjd")


def normalise_rv_double(table, zero_jd, overrides=None) -> pd.DataFrame:
    """Gaia DR4 epoch RVs of double-lined stars -> time_btjd, rv1, rv1_err, rv2, rv2_err.

    The DR4 column names were not known when this was written, so this guesses
    from common patterns and stops loudly if it cannot. Check the result
    against the DR4 data model and set RV_COLUMNS in config.py if needed.
    """
    ov = overrides or {}
    df = table.to_pandas() if hasattr(table, "to_pandas") else pd.DataFrame(table)
    cols = list(df.columns)
    low = [c.lower() for c in cols]

    def pick(kind, comp):
        if ov.get(kind):
            return ov[kind]
        hits = []
        for c, lc in zip(cols, low):
            is_rv = "radial_velocity" in lc or re.search(r"(^|_)rv(_|$)", lc)
            is_err = "error" in lc or lc.endswith("_err")
            comp_ok = (re.search(rf"(_|comp|component){comp}(_|$)|_{comp}$", lc)
                       or (comp == 1 and "primary" in lc) or (comp == 2 and "secondary" in lc))
            if is_rv and comp_ok and (is_err == kind.endswith("err")):
                hits.append(c)
        return hits[0] if len(hits) == 1 else None

    tcol = _find(cols, ["obs_time", "time", "epoch_time", "transit_time"], ov.get("time"))
    m = dict(time=tcol, rv1=pick("rv1", 1), rv1_err=pick("rv1_err", 1),
             rv2=pick("rv2", 2), rv2_err=pick("rv2_err", 2))
    missing = [k for k, v in m.items() if v is None]
    if missing:
        raise KeyError(f"Could not identify RV columns {missing}. Columns are:\n  "
                       + "\n  ".join(cols) + "\nSet RV_COLUMNS in config.py.")
    out = pd.DataFrame({k: df[v].to_numpy(float) for k, v in m.items()})
    out["time_btjd"] = gaia_time_to_btjd(out.pop("time"), zero_jd)
    out = out[np.isfinite(out.time_btjd)]
    return out[["time_btjd", "rv1", "rv1_err", "rv2", "rv2_err"]].sort_values("time_btjd")
