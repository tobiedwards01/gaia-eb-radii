"""Step 4: fit one system and derive masses and radii.

    python scripts/04_fit_system.py --id 1234567890123
    python scripts/04_fit_system.py --id 1234567890123 --no-tess --nsteps 3000

Results go to results/<source_id>/: summary.json, chain.npz, light-curve, RV
and corner plots. Check the plots before trusting any number.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import pipeline, tess_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--id", type=int, required=True)
ap.add_argument("--no-tess", action="store_true")
ap.add_argument("--bands", nargs="*", default=["G"], help="Gaia bands to fit (G, BP, RP)")
ap.add_argument("--nsteps", type=int, default=config.MCMC["nsteps"])
ap.add_argument("--burn", type=int, default=config.MCMC["burn"])
ap.add_argument("--detrend-window", type=float, default=1.0, help="days")
args = ap.parse_args()

sid = args.id
row = pd.read_csv(config.DATA / "targets.csv").set_index("source_id").loc[sid]

# ------------------------------------------------------------------ data
phot = {}
gp = pd.read_csv(config.EPOCHS / f"{sid}_gaia_phot.csv")
for b in args.bands:
    d = gp[gp.band == b]
    if len(d):
        phot[f"gaia_{b}"] = d.assign(flux=d.flux / d.flux.median(),
                                     flux_err=d.flux_err / d.flux.median())
rv_path = config.EPOCHS / f"{sid}_gaia_rv.csv"
rv = pd.read_csv(rv_path) if rv_path.exists() else None
tess_path = config.EPOCHS / f"{sid}_tess.csv"
use_tess = tess_path.exists() and not args.no_tess
if use_tess:
    phot["tess"] = pd.read_csv(tess_path)

# ------------------------------------------------------------------ priors
priors = {}
if rv is None:
    print("No epoch RVs: using the Gaia orbit solution's K1, K2 as Gaussian priors.")
    for k, col in (("K1", "semi_amplitude_primary"), ("K2", "semi_amplitude_secondary")):
        priors[k] = (float(row[col]), float(row[f"{col}_error"]))

P = float(row.P_days)
e0 = float(row.eccentricity) if np.isfinite(row.eccentricity) else 0.0
w0 = float(row.arg_periastron) if np.isfinite(row.arg_periastron) else 90.0  # VERIFY convention
K1 = float(row.semi_amplitude_primary) if np.isfinite(row.semi_amplitude_primary) else None
K2 = float(row.semi_amplitude_secondary) if np.isfinite(row.semi_amplitude_secondary) else None
gam = float(row.center_of_mass_velocity) if np.isfinite(row.center_of_mass_velocity) else 0.0

# ------------------------------------------------------------------ guess
fitter = pipeline.make_fitter(phot, rv, config, priors)
guess = pipeline.initial_guess(fitter, P=P, e=e0, omega_deg=w0, K1=K1, K2=K2, gamma=gam)

if use_tess:   # detrend TESS using only out-of-eclipse points, per sector
    lc = phot["tess"]
    oot = ~pipeline.near_eclipse(lc.time_btjd, guess, inflate=2.5)
    parts = []
    for _, s in lc.groupby("sector"):
        m = oot[lc.index.get_indexer(s.index)]
        parts.append(s.assign(flux=tess_io.detrend(s.time_btjd.to_numpy(), s.flux.to_numpy(),
                                                   m, args.detrend_window)))
    phot["tess"] = pd.concat(parts)
    fitter = pipeline.make_fitter(phot, rv, config, priors)
    guess = pipeline.initial_guess(fitter, P=guess["P"], t0=guess["t0"],
                                   e=guess["secosw"] ** 2 + guess["sesinw"] ** 2,
                                   omega_deg=np.degrees(np.arctan2(guess["sesinw"], guess["secosw"])),
                                   K1=guess["K1"], K2=guess["K2"], gamma=guess["gamma"])

fitter = pipeline.make_fitter(pipeline.trim_photometry(phot, guess), rv, config, priors)
guess = {k: v for k, v in guess.items() if k in fitter.names}

out = config.RESULTS / str(sid)
summary = pipeline.run(fitter, guess, out,
                       dict(nsteps=args.nsteps, burn=args.burn, thin=config.MCMC["thin"],
                            nwalkers=config.MCMC["nwalkers"]),
                       label=f"Gaia {sid}")

print("\nAbsolute parameters:")
for k in ("M1", "M2", "R1", "R2", "logg1", "logg2", "inc_deg", "e", "a"):
    d = summary["derived"][k]
    print(f"  {k:8s} {d['value']:.4f}  -{d['err_minus']:.4f} +{d['err_plus']:.4f}")
print(f"\nchain length / max autocorrelation time = {summary['chain_length_over_tau']:.1f}"
      " (aim for > 50; rerun with more --nsteps if lower)")
print(f"Outputs in {out}")
