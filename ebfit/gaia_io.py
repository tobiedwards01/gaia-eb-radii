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
def orbit_query(cfg) -> str:
    """Gaia orbit solutions (SB2 only if required). Kept to a single table:
    anonymous archive jobs are killed after 60 s, so joins with the
    eclipsing-binary table and gaia_source are done separately (eb_query,
    source_query) and merged locally."""
    sb2 = "WHERE semi_amplitude_secondary IS NOT NULL" if cfg.SAMPLE.get("require_sb2") else ""
    return f"""
SELECT source_id, solution_type AS nss_solution_type,
  period, period_error, eccentricity, eccentricity_error,
  arg_periastron, arg_periastron_error,
  semi_amplitude_primary, semi_amplitude_primary_error,
  semi_amplitude_secondary, semi_amplitude_secondary_error,
  center_of_mass_velocity, center_of_mass_velocity_error,
  inclination AS gaia_inclination, inclination_error AS gaia_inclination_error,
  r_sphere_sum AS gaia_r_sphere_sum, mass_ratio AS gaia_mass_ratio,
  eclipse_time_primary AS gaia_eclipse_time_primary,
  rv_n_good_obs_primary, rv_n_good_obs_secondary
FROM {cfg.TABLE_ORBIT}
{sb2}
"""


def eb_query(cfg, source_ids) -> str:
    ids = ", ".join(str(int(i)) for i in source_ids)
    return f"""
SELECT source_id, frequency AS eb_frequency, global_ranking AS eb_ranking
FROM {cfg.TABLE_EB}
WHERE source_id IN ({ids})
"""


def source_query(cfg, source_ids) -> str:
    ids = ", ".join(str(int(i)) for i in source_ids)
    return f"""
SELECT source_id, ra, dec, pmra, pmdec, parallax, parallax_over_error,
  phot_g_mean_mag, bp_rp, ruwe
FROM {cfg.TABLE_SOURCE}
WHERE source_id IN ({ids})
"""


def apply_cuts(df, cfg):
    s = cfg.SAMPLE
    mg = df.phot_g_mean_mag + 5 * np.log10(df.parallax.where(df.parallax > 0) / 100.0)
    keep = ((df.phot_g_mean_mag < s["gmag_max"]) & (df.parallax_over_error > s["parallax_over_error_min"])
            & (df.bp_rp > s["bp_rp_min"]) & (mg > s["abs_g_min"]))
    if s.get("ruwe_max"):
        keep &= df.ruwe < s["ruwe_max"]
    P = df.period.where(np.isfinite(df.period), 1 / df.eb_frequency)
    e = df.eccentricity.fillna(0)
    # minimum masses M sin^3 i from the Gaia SB2 orbit [Msun]
    fac = 1.036149e-7 * (1 - e**2) ** 1.5 * (df.semi_amplitude_primary + df.semi_amplitude_secondary) ** 2 * P
    df = df.assign(m1_sin3i=fac * df.semi_amplitude_secondary, m2_sin3i=fac * df.semi_amplitude_primary)
    if s.get("period_min"):
        keep &= P > s["period_min"]
    if s.get("msini_max"):
        keep &= ~(df.m1_sin3i > s["msini_max"])
    return df[keep.fillna(False)].head(s["max_rows"])


def run_query(adql: str, tries=5, wait=20):
    """Async ADQL query, retried: the archive returns sporadic HTTP 500s under load."""
    import time
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    for i in range(tries):
        try:
            return Gaia.launch_job_async(adql).get_results()
        except Exception as err:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"  query failed ({str(err)[:80]}); retry {i + 1}/{tries - 1} in {wait}s")
            time.sleep(wait)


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
                             retrieval_type=retrieval_type, data_structure="DATAMODEL_STANDARD",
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
            fcol = _find(cols, [f"{pre}_flux", f"{pre}_transit_flux"], ov.get(f"flux_{b}"))
            ecol = _find(cols, [f"{pre}_flux_error", f"{pre}_transit_flux_error"], ov.get(f"flux_err_{b}"))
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
    # DR4: drop epochs flagged invalid, and add the barycentric time correction
    for comp in ("1", "2"):
        flag = _find(cols, [f"rv_validity_flag_{'primary' if comp == '1' else 'secondary'}"])
        if flag and flag in df:
            bad = ~df[flag].fillna(False).astype(bool).to_numpy()
            out.loc[bad, f"rv{comp}"] = np.nan
    if "rv_assumed_sb2" in df:
        out = out[df["rv_assumed_sb2"].fillna(False).astype(bool).to_numpy()]
        df = df[df["rv_assumed_sb2"].fillna(False).astype(bool)]
    if "obs_time_bary_corr" in df:   # nanoseconds
        out["time"] = out["time"] + df["obs_time_bary_corr"].to_numpy(float) / 86400e9
    out["time_btjd"] = gaia_time_to_btjd(out.pop("time"), zero_jd)
    out = out[np.isfinite(out.time_btjd)]
    return out[["time_btjd", "rv1", "rv1_err", "rv2", "rv2_err"]].sort_values("time_btjd")
