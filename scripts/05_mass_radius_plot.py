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


def model_radius(iso, m):
    """Model radius at mass m; NaN outside the isochrone's mass range (no extrapolation)."""
    m = np.asarray(m, float)
    r = np.interp(m, iso.mass, iso.radius)
    return np.where((m >= iso.mass.min()) & (m <= iso.mass.max()), r, np.nan)


import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--isochrone", type=Path, nargs="+",
                help="one or more CSVs (mass, radius); residuals use the first")
ap.add_argument("--include-demo", action="store_true")
ap.add_argument("--grid", nargs="+", type=Path, default=None,
                help="model CSVs spanning the plausible age / metallicity range: the radius offset of "
                     "each star is also computed against every one of them, and the residual panel "
                     "shows the spread of these models relative to the first --isochrone as a band")
args = ap.parse_args()

# Published values for the two benchmark systems: (M, R) of each star
LITERATURE = {"1431176943768690816": ("CM Dra (Martin+2024)", [(0.22507, 0.25113), (0.21017, 0.23732)]),
              "3187988785977092352": ("ASAS J0453 (Helminiak+2011)", [(0.8452, 0.848), (0.8390, 0.833)])}
LABELS = {"1431176943768690816": "CM Dra", "3187988785977092352": "ASAS J0453",
          "2054464556287815168": "V499 Cyg", "3205743218707306112": "PM J04208",
          "1865220153958197504": "PM J21076"}

rows = []
for f in sorted(config.RESULTS.glob("*/summary.json")):
    if f.parent.name.startswith("demo") and not args.include_demo:
        continue
    s = json.loads(f.read_text())
    if s.get("map_only") or not s.get("mcmc", {}).get("converged"):
        print(f"skipping {f.parent.name}: no converged MCMC")
        continue
    d = s["derived"]
    jk_file = f.parent / "jackknife.json"
    comb = json.loads(jk_file.read_text()).get("combined") if jk_file.exists() else None
    for star in ("1", "2"):
        M, R = d[f"M{star}"], d[f"R{star}"]
        R_err = 0.5 * (R["err_minus"] + R["err_plus"])
        if comb:   # light-curve (jackknife) and MCMC errors combined, see step 6
            R_err = max(R_err, comb[f"R{star}"]["sigma"])
        rows.append(dict(system=f.parent.name, name=LABELS.get(f.parent.name, f.parent.name),
                         star=star, M=M["value"], M_err=0.5 * (M["err_minus"] + M["err_plus"]),
                         R=R["value"], R_err=R_err,
                         reliable=not s.get("l3_ld_degeneracy_warning")))
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("No results yet: run 04_fit_system.py first.")

fig, axes = plt.subplots(2 if args.isochrone else 1, 1, figsize=(6, 7 if args.isochrone else 5),
                         sharex=True, squeeze=False)
ax = axes[0, 0]

def points(axis, y, yerr, xerr=True):
    """One colour per system; hollow symbols for results flagged unreliable."""
    for i, (name, g) in enumerate(df.groupby("name", sort=False)):
        c = ["C0", "C1", "C2", "C4", "C5", "C6"][i % 6]
        ok = bool(g.reliable.all())
        axis.errorbar(g.M, g[y], xerr=g.M_err if xerr else None, yerr=g[yerr], fmt="o", ms=5,
                      color=c, mfc=c if ok else "white",
                      label=name + ("" if ok else " (unreliable)"))


points(ax, "R", "R_err")
for sid, (label, stars) in LITERATURE.items():
    ax.plot(*zip(*stars), "kx", ms=7, label=label)
ax.set_ylabel(r"$R\,[R_\odot]$")
ax.legend(fontsize=7)
if args.isochrone:
    isos = [pd.read_csv(f).sort_values("mass") for f in args.isochrone]
    for i, (f, iso) in enumerate(zip(args.isochrone, isos)):
        ax.plot(iso.mass, iso.radius, color=["k", "0.5", "0.7"][i % 3], lw=1, label=f.stem, zorder=0)
    ax.legend(fontsize=7)
    ax.set_xlim(0.9 * df.M.min() - 0.02, 1.05 * df.M.max() + 0.02)
    ax.set_ylim(0.9 * df.R.min() - 0.02, 1.1 * df.R.max() + 0.02)
    iso = isos[0]
    Rm = np.interp(df.M, iso.mass, iso.radius)
    df["dR_pct"] = 100 * (df.R - Rm) / Rm
    # the model radius depends on the (uncertain) mass too: propagate sigma_M through the
    # local slope of the isochrone, dR_model/dM, together with sigma_R
    h = 0.01
    slope = (np.interp(df.M + h, iso.mass, iso.radius) - np.interp(df.M - h, iso.mass, iso.radius)) / (2 * h)
    df["dR_err_R_only_pct"] = 100 * df.R_err / Rm
    df["dR_err_pct"] = 100 * (df.R / Rm) * np.hypot(df.R_err / df.R, slope * df.M_err / Rm)
    df["dR_sigma"] = df.dR_pct / df.dR_err_pct
    axr = axes[1, 0]
    points(axr, "dR_pct", "dR_err_pct")
    for i, other in enumerate(isos[1:], start=1):   # age spread, relative to the first
        mm = np.linspace(df.M.min(), df.M.max(), 50)
        r0 = np.interp(mm, iso.mass, iso.radius)
        axr.plot(mm, 100 * (np.interp(mm, other.mass, other.radius) - r0) / r0,
                 color=["k", "0.5", "0.7"][i % 3], lw=1)
    if args.grid:
        grid = {f.stem: pd.read_csv(f).sort_values("mass") for f in args.grid}
        mm = np.linspace(df.M.min() - 0.03, df.M.max() + 0.03, 80)
        r0 = np.interp(mm, iso.mass, iso.radius)
        rel = np.array([100 * (model_radius(g, mm) - r0) / r0 for g in grid.values()])
        axr.fill_between(mm, np.nanmin(rel, 0), np.nanmax(rel, 0), color="0.85", zorder=0,
                         label=f"model range ({len(grid)} isochrones)")
        axr.legend(fontsize=7, loc="upper center")
        offs = pd.DataFrame({n: 100 * (df.R - model_radius(g, df.M)) / model_radius(g, df.M)
                             for n, g in grid.items()})
        df["dR_min_pct"], df["dR_max_pct"] = offs.min(axis=1), offs.max(axis=1)
        df["model_min"], df["model_max"] = offs.idxmin(axis=1), offs.idxmax(axis=1)
        offs.insert(0, "star", df.name + " " + df.star)
        offs.to_csv(config.RESULTS / "mass_radius_grid_offsets.csv", index=False, float_format="%.2f")
    axr.axhline(0, color="k", lw=1)
    axr.set_ylabel(r"$(R_{obs}-R_{model})/R_{model}$ [%]")
axes[-1, 0].set_xlabel(r"$M\,[M_\odot]$")
fig.savefig(config.RESULTS / "mass_radius.png", dpi=150, bbox_inches="tight")
df.to_csv(config.RESULTS / "mass_radius.csv", index=False)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nPlot: {config.RESULTS / 'mass_radius.png'}")
