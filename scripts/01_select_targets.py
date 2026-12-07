"""Step 1: find double-lined eclipsing binaries that match the sample cuts.

Cuts live in config.SAMPLE. Output: data/targets.csv, plus a CMD plot.

    python scripts/01_select_targets.py            # run the query
    python scripts/01_select_targets.py --show     # only print the ADQL
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import gaia_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--show", action="store_true", help="print the query and stop")
args = ap.parse_args()

adql = gaia_io.target_query(config)
print(adql)
if args.show:
    sys.exit()

tab = gaia_io.run_query(adql)
df = tab.to_pandas()
df = df.drop_duplicates("source_id")      # a source can have >1 orbit solution
df["P_days"] = np.where(np.isfinite(df.period), df.period, 1 / df.eb_frequency)
df["M_G"] = df.phot_g_mean_mag + 5 * np.log10(df.parallax / 100)
config.DATA.mkdir(exist_ok=True)
out = config.DATA / "targets.csv"
df.to_csv(out, index=False)
print(f"\n{len(df)} targets -> {out}")
print(df.nss_solution_type.value_counts().to_string())
print(df[["source_id", "phot_g_mean_mag", "bp_rp", "P_days",
          "semi_amplitude_primary", "semi_amplitude_secondary"]].head(20).to_string(index=False))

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
