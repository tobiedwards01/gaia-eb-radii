"""Step 5: collect every fitted system and compare with stellar models.

    python scripts/05_mass_radius_plot.py
    python scripts/05_mass_radius_plot.py --isochrone path/to/iso.csv

The isochrone file needs columns `mass` (Msun) and `radius` (Rsun). For MIST,
download an isochrone (e.g. 5 Gyr, [Fe/H]=0) from the MIST web interface,
convert log_R -> radius = 10**log_R and star_mass -> mass, and save as CSV.
Then the key science number is the radius offset (R_obs - R_model)/R_model.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--isochrone", type=Path, nargs="+",
                help="one or more CSVs (mass, radius); residuals use the first")
ap.add_argument("--include-demo", action="store_true")
args = ap.parse_args()

rows = []
for f in sorted(config.RESULTS.glob("*/summary.json")):
    if f.parent.name.startswith("demo") and not args.include_demo:
        continue
    d = json.loads(f.read_text())["derived"]
    for star in ("1", "2"):
        M, R = d[f"M{star}"], d[f"R{star}"]
        rows.append(dict(system=f.parent.name, star=star, M=M["value"],
                         M_err=0.5 * (M["err_minus"] + M["err_plus"]),
                         R=R["value"], R_err=0.5 * (R["err_minus"] + R["err_plus"])))
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("No results yet: run 04_fit_system.py first.")

fig, axes = plt.subplots(2 if args.isochrone else 1, 1, figsize=(6, 7 if args.isochrone else 5),
                         sharex=True, squeeze=False)
ax = axes[0, 0]
ax.errorbar(df.M, df.R, xerr=df.M_err, yerr=df.R_err, fmt="o", ms=4, color="C0")
ax.set_ylabel(r"$R\,[R_\odot]$")
if args.isochrone:
    isos = [pd.read_csv(f).sort_values("mass") for f in args.isochrone]
    for i, (f, iso) in enumerate(zip(args.isochrone, isos)):
        ax.plot(iso.mass, iso.radius, color=f"C{3 + i}", lw=1, label=f.stem, zorder=0)
    ax.legend()
    ax.set_xlim(0.9 * df.M.min() - 0.02, 1.05 * df.M.max() + 0.02)
    ax.set_ylim(0.9 * df.R.min() - 0.02, 1.1 * df.R.max() + 0.02)
    iso = isos[0]
    Rm = np.interp(df.M, iso.mass, iso.radius)
    df["dR_pct"] = 100 * (df.R - Rm) / Rm
    df["dR_err_pct"] = 100 * df.R_err / Rm
    axr = axes[1, 0]
    axr.errorbar(df.M, df.dR_pct, yerr=df.dR_err_pct, fmt="o", ms=4, color="C0")
    for i, other in enumerate(isos[1:], start=1):   # age spread, relative to the first
        mm = np.linspace(df.M.min(), df.M.max(), 50)
        r0 = np.interp(mm, iso.mass, iso.radius)
        axr.plot(mm, 100 * (np.interp(mm, other.mass, other.radius) - r0) / r0,
                 color=f"C{3 + i}", lw=1)
    axr.axhline(0, color="C3")
    axr.set_ylabel(r"$(R_{obs}-R_{model})/R_{model}$ [%]")
axes[-1, 0].set_xlabel(r"$M\,[M_\odot]$")
fig.savefig(config.RESULTS / "mass_radius.png", dpi=150, bbox_inches="tight")
df.to_csv(config.RESULTS / "mass_radius.csv", index=False)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nPlot: {config.RESULTS / 'mass_radius.png'}")
