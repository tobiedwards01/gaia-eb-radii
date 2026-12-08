"""Step 1: find double-lined eclipsing binaries that match the sample cuts.

Cuts live in config.SAMPLE. Output: data/targets.csv, plus a CMD plot.

    python scripts/01_select_targets.py            # run the query
    python scripts/01_select_targets.py --show     # only print the ADQL
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import gaia_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--show", action="store_true", help="print the query and stop")
args = ap.parse_args()

adql = gaia_io.orbit_query(config)
print(adql)
if args.show:
    sys.exit()

config.DATA.mkdir(exist_ok=True)
# cache the archive replies: anonymous jobs are killed after 60 s and the
# archive is busy, so do not repeat queries that already succeeded
cache = {k: config.DATA / f"{k}_cache.csv" for k in ("orbit", "eb", "gaia_source")}


def cached_lookup(name, ids, make_query, chunk=100):
    """Query `ids` in chunks, keeping what earlier runs already fetched."""
    have = pd.read_csv(cache[name]) if cache[name].exists() else pd.DataFrame(columns=["source_id"])
    todo = np.setdiff1d(np.asarray(ids, dtype=np.int64), have.source_id.to_numpy(dtype=np.int64))
    for part in np.array_split(todo, max(1, len(todo) // chunk + 1)) if len(todo) else []:
        have = pd.concat([have, gaia_io.run_query(make_query(config, part)).to_pandas()])
        have.to_csv(cache[name], index=False)
    return have


if cache["orbit"].exists():
    orb = pd.read_csv(cache["orbit"])
else:
    orb = gaia_io.run_query(adql).to_pandas()
    orb.to_csv(cache["orbit"], index=False)
print(f"{len(orb)} orbit solutions")
ids = orb.source_id.unique()
eb = cached_lookup("eb", ids, gaia_io.eb_query, chunk=500)
df = orb.merge(eb, on="source_id")
print(f"{df.source_id.nunique()} of them are Gaia eclipsing binaries")
src = cached_lookup("gaia_source", df.source_id.unique(), gaia_io.source_query)
df = df.merge(src, on="source_id")
df = gaia_io.apply_cuts(df, config)
df = df.sort_values("phot_g_mean_mag").drop_duplicates("source_id")  # >1 solution per source
df["P_days"] = np.where(np.isfinite(df.period), df.period, 1 / df.eb_frequency)
df["M_G"] = df.phot_g_mean_mag + 5 * np.log10(df.parallax / 100)
config.DATA.mkdir(exist_ok=True)
out = config.DATA / "targets.csv"
df.to_csv(out, index=False)
print(f"\n{len(df)} targets -> {out}")
print(df.nss_solution_type.value_counts().to_string())
print(df[["source_id", "phot_g_mean_mag", "bp_rp", "M_G", "P_days", "eccentricity",
          "m1_sin3i", "m2_sin3i", "gaia_inclination", "gaia_r_sphere_sum"]]
      .head(20).round(3).to_string(index=False))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(5, 6))
sc = ax.scatter(df.bp_rp, df.M_G, c=np.log10(df.P_days), s=12, cmap="viridis")
ax.invert_yaxis()
ax.set_xlabel("BP - RP")
ax.set_ylabel("$M_G$")
fig.colorbar(sc, label="log P [d]")
ax.set_title(f"{len(df)} SB2 eclipsing binaries ({config.RELEASE})")
fig.savefig(config.DATA / "targets_cmd.png", dpi=130, bbox_inches="tight")
