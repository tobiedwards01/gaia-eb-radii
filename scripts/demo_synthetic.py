"""Inject-and-recover test: simulate a Gaia DR4 + TESS data set for a known
M-dwarf binary, run the full fitting pipeline, compare with the truth.

    python scripts/demo_synthetic.py            # Gaia + TESS
    python scripts/demo_synthetic.py --gaia-only
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import model, physics, pipeline  # noqa: E402

TRUTH = dict(P=3.2150, t0=900.0, e=0.02, omega_deg=75.0, inc_deg=88.2,
             M1=0.60, M2=0.45, R1=0.600, R2=0.450, J_G=0.55, J_TESS=0.65, gamma=12.0)


def simulate(rng, with_tess=True):
    T = TRUTH
    inc, w = np.radians(T["inc_deg"]), np.radians(T["omega_deg"])
    a = physics.semi_major_axis(T["P"], T["M1"] + T["M2"])
    r1, r2 = T["R1"] / a, T["R2"] / a
    K1, K2 = physics.semi_amplitudes(T["P"], T["M1"], T["M2"], inc, T["e"])
    ld = config.LIMB_DARKENING

    # Gaia: ~70 scans over 66 months, each = 2 transits 106.5 min apart
    scans = np.sort(rng.uniform(-136, 1900, 70))
    tg = np.sort(np.r_[scans, scans + 106.5 / 1440])
    fg = model.light_curve(tg, T["P"], T["t0"], T["e"], w, inc, r1, r2, T["J_G"], *ld["G"])
    sig_g = 0.0015
    gaia = pd.DataFrame(dict(time_btjd=tg, flux=fg * (1 + sig_g * rng.standard_normal(tg.size)),
                             flux_err=sig_g, band="G"))

    # Gaia RVS: ~35 epochs, both components, 3 km/s errors
    tr = np.sort(rng.choice(tg, 35, replace=False))
    v1, v2 = model.radial_velocities(tr, T["P"], T["t0"], T["e"], w, K1, K2, T["gamma"])
    sr = 3.0
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1 + sr * rng.standard_normal(tr.size), rv1_err=sr,
                           rv2=v2 + sr * rng.standard_normal(tr.size), rv2_err=sr))

    phot = {"gaia_G": gaia}
    if with_tess:   # one TESS sector, 2-min cadence (with 2 x 1-day downlink gaps)
        tt = np.arange(1683.0, 1710.0, 2 / 1440)
        tt = tt[~(((tt > 1695.5) & (tt < 1696.5)) | (tt > 1709.0))]
        ft = model.light_curve(tt, T["P"], T["t0"], T["e"], w, inc, r1, r2, T["J_TESS"], *ld["TESS"])
        sig_t = 0.001
        phot["tess"] = pd.DataFrame(dict(time_btjd=tt, flux=ft + sig_t * rng.standard_normal(tt.size),
                                         flux_err=sig_t, band="TESS"))
    truth_extra = dict(K1=K1, K2=K2, r1=r1, r2=r2, a=a)
    return phot, rv, truth_extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaia-only", action="store_true")
    ap.add_argument("--nsteps", type=int, default=40000, help="maximum MCMC steps")
    ap.add_argument("--burn", type=int, default=None, help="default: 3 autocorrelation times")
    args = ap.parse_args()

    rng = np.random.default_rng(2026)
    phot, rv, extra = simulate(rng, with_tess=not args.gaia_only)
    tag = "gaia_only" if args.gaia_only else "gaia_plus_tess"
    out = config.RESULTS / f"demo_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    for k, df in phot.items():
        df.to_csv(out / f"sim_{k}.csv", index=False)
    rv.to_csv(out / "sim_rv.csv", index=False)

    fitter = pipeline.make_fitter(phot, rv, config)
    # Pretend the catalogue gave us the period (to ~1e-5 d) and nothing else.
    guess = pipeline.initial_guess(fitter, P=TRUTH["P"] + 1e-5)
    fitter = pipeline.make_fitter(pipeline.trim_photometry(phot, guess), rv, config)
    summary = pipeline.run(fitter, guess, out,
                           dict(config.MCMC, nsteps=args.nsteps, burn=args.burn),
                           label=f"Simulated ({tag})")

    print("\nRecovered vs truth:")
    rows = []
    for k in ("M1", "M2", "R1", "R2", "inc_deg", "e"):
        d = summary["derived"][k]
        truth = TRUTH[k] if k in TRUTH else None
        err = 0.5 * (d["err_minus"] + d["err_plus"])
        pull = (d["value"] - truth) / err
        rows.append(dict(param=k, truth=truth, fit=d["value"], err=err,
                         rel_err_pct=100 * err / abs(d["value"]), pull_sigma=pull))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    table.to_csv(out / "truth_vs_fit.csv", index=False)
    print(f"\nchain length / max autocorrelation time = {summary['chain_length_over_tau']:.1f}"
          " (want > 50)")
    print(f"Outputs in {out}")
    (out / "truth.json").write_text(json.dumps({**TRUTH, **extra}, indent=2))


if __name__ == "__main__":
    main()
