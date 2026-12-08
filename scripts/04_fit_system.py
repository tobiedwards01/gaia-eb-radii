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

DETREND_INFLATE = 2.5   # TESS out-of-eclipse = beyond 2.5 x (r1 + r2) of conjunction
TRIM_INFLATE = 2.0      # keep all points within 2 x (r1 + r2) of conjunction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--no-tess", action="store_true")
    ap.add_argument("--bands", nargs="*", default=["G"], help="Gaia bands to fit (G, BP, RP)")
    ap.add_argument("--nsteps", type=int, default=config.MCMC["nsteps"])
    ap.add_argument("--burn", type=int, default=config.MCMC["burn"])
    ap.add_argument("--detrend-window", type=float, default=None,
                    help="days (default: min(1, 0.3 P), since spots rotate with the orbit)")
    ap.add_argument("--fit-l3", nargs="*", default=[], help="bands with free third light, e.g. TESS")
    ap.add_argument("--fit-ld", nargs="*", default=[],
                    help="bands with free limb darkening (one law for both stars), e.g. TESS")
    ap.add_argument("--map-only", action="store_true",
                    help="stop after the best fit (minutes, not hours): check the plots first")
    ap.add_argument("--no-refine-period", action="store_true")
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
    w0 = float(row.arg_periastron) if np.isfinite(row.arg_periastron) else 90.0  # start only
    K1 = float(row.semi_amplitude_primary) if np.isfinite(row.semi_amplitude_primary) else None
    K2 = float(row.semi_amplitude_secondary) if np.isfinite(row.semi_amplitude_secondary) else None
    gam = float(row.center_of_mass_velocity) if np.isfinite(row.center_of_mass_velocity) else 0.0

    if rv is not None and K1 and K2:   # gross outliers: further from gamma than any orbit allows
        lim = 1.6 * (K1 + K2)
        for c in ("rv1", "rv2"):
            bad = (rv[c] - gam).abs() > lim
            if bad.any():
                print(f"  dropping {bad.sum()} {c} outlier(s): {rv.loc[bad, c].round(1).tolist()} km/s")
                rv.loc[bad, c] = np.nan

    # ------------------------------------------------------------------ period
    if not args.no_refine_period:
        P, *_ = pipeline.refine_period(phot, P, float(row.period_error))


    def subsample(frames, n=15000):
        """Cheap version of the data for building starting guesses."""
        return {k: d.iloc[:: max(1, len(d) // n)] for k, d in frames.items()}


    def guess_for(frames, **kw):
        f = pipeline.make_fitter(subsample(frames), rv, config, priors, args.fit_l3, args.fit_ld)
        return pipeline.initial_guess(f, **kw)


    # ------------------------------------------------------------------ guess
    guess = guess_for(phot, P=P, e=e0, omega_deg=w0, K1=K1, K2=K2, gamma=gam)
    ecosw = None

    if use_tess:   # e cos(omega) from the secondary-eclipse phase, not the RV pre-fit
        meas = pipeline.measure_eclipse_phases(phot["tess"], guess)
        if meas is None:
            print("  WARNING: could not locate the primary eclipse in TESS; masks use the RV orbit.")
        else:
            guess["t0"] = meas["t0"]
            esinw = np.sqrt(guess["secosw"] ** 2 + guess["sesinw"] ** 2) * guess["sesinw"]
            if meas["phase_sec"] is None:
                print(f"  WARNING: no significant secondary eclipse in TESS (deepest dip "
                      f"{1e3 * meas['depth_sec']:.2f} ppt, bin scatter {1e3 * meas['noise']:.2f} ppt); "
                      "e cos(omega) from the RVs sets where the masks expect it.")
            else:
                ecosw = pipeline.ecosw_from_secondary_phase(meas["phase_sec"], esinw)
                old = np.sqrt(guess["secosw"] ** 2 + guess["sesinw"] ** 2) * guess["secosw"]
                print(f"  secondary eclipse at phase {meas['phase_sec']:.4f}: e cos(omega) = "
                      f"{ecosw:+.4f} (RV pre-fit gave {old:+.4f})")
                guess["secosw"], guess["sesinw"] = pipeline._sqrt_e_params(ecosw, esinw)

    raw_tess = phot["tess"].reset_index(drop=True) if use_tess else None

    def detrended(g):
        """phot with TESS detrended per sector, out-of-eclipse points defined by g."""
        out = dict(phot)
        if use_tess:
            window = args.detrend_window or min(1.0, 0.3 * g["P"])
            oot = ~pipeline.near_eclipse(raw_tess.time_btjd, g, inflate=DETREND_INFLATE)
            parts = []
            for _, s in raw_tess.groupby("sector"):
                parts.append(s.assign(flux=tess_io.detrend(
                    s.time_btjd.to_numpy(), s.flux.to_numpy(), oot[s.index], window,
                    period=g["P"], t0=g["t0"])))
            out["tess"] = pd.concat(parts)
        return out

    def build(g_mask, g_start):
        """Detrend + trim with masks from g_mask; fitter and starting vector."""
        frames = pipeline.trim_photometry(detrended(g_mask), g_mask, inflate=TRIM_INFLATE)
        f = pipeline.make_fitter(frames, rv, config, priors, args.fit_l3, args.fit_ld)
        return f, {k: v for k, v in g_start.items() if k in f.names}

    def masks_missed(p_fit, g_mask):
        if not use_tess:
            return 0, 0
        t = raw_tess.time_btjd.to_numpy()
        return (pipeline.eclipse_mask_check(t, p_fit, g_mask, DETREND_INFLATE),
                pipeline.eclipse_mask_check(t, p_fit, g_mask, TRIM_INFLATE))

    g_mask = guess
    if use_tess:   # better shape parameters from the detrended light curve
        phot_d = detrended(g_mask)
        guess = guess_for(phot_d, P=guess["P"], t0=guess["t0"],
                          e=guess["secosw"] ** 2 + guess["sesinw"] ** 2,
                          omega_deg=np.degrees(np.arctan2(guess["sesinw"], guess["secosw"])),
                          K1=guess["K1"], K2=guess["K2"], gamma=guess["gamma"], ecosw=ecosw)
        g_mask = {**guess, "P": g_mask["P"], "t0": g_mask["t0"], "secosw": g_mask["secosw"],
                  "sesinw": g_mask["sesinw"], "rsum": max(guess["rsum"], g_mask["rsum"])}
    fitter, guess = build(g_mask, guess)

    # MAP fit, then check that every eclipse of the MAP solution lies inside the
    # detrending and trimming masks; if not, redo both around the MAP solution once
    theta_map = fitter.optimise(fitter.initial_vector(guess))
    p_map = fitter.unpack(theta_map)
    miss = masks_missed(p_map, g_mask)
    if any(miss):
        bar = "!" * 78
        print(f"\n{bar}\n  WARNING: the MAP solution has {miss[0]} in-eclipse TESS points outside "
              f"the detrending mask and {miss[1]} outside the trimming mask:\n  the eclipses are "
              "not where the starting guess put them. Redoing detrend + trim + MAP fit around the "
              f"MAP solution.\n{bar}")
        g_mask = dict(p_map)
        fitter, guess = build(g_mask, p_map)
        theta_map = fitter.optimise(fitter.initial_vector(guess))
        p_map = fitter.unpack(theta_map)
        miss = masks_missed(p_map, g_mask)
        if any(miss):
            print(f"{bar}\n  WARNING: still {miss[0]} / {miss[1]} in-eclipse points outside the "
                  "detrending / trimming masks. Do not trust this fit; inspect the light curve."
                  f"\n{bar}")
    if args.map_only:
        args.nsteps = 0

    out = config.RESULTS / str(sid)
    summary = pipeline.run(fitter, guess, out,
                           dict(nsteps=args.nsteps, burn=args.burn, thin=config.MCMC["thin"],
                                nwalkers=config.MCMC["nwalkers"]),
                           label=f"Gaia {sid}", theta_map=theta_map)

    print("\nAbsolute parameters:")
    for k in ("M1", "M2", "R1", "R2", "logg1", "logg2", "inc_deg", "e", "a"):
        d = summary["derived"][k]
        print(f"  {k:8s} {d['value']:.4f}  -{d['err_minus']:.4f} +{d['err_plus']:.4f}")
    if not args.map_only:
        print(f"\nchain length / max autocorrelation time = {summary['chain_length_over_tau']:.1f}"
              " (aim for > 50; rerun with more --nsteps if lower)")
    else:
        print("\n(best fit only: no uncertainties. Rerun without --map-only for the MCMC.)")
    print(f"Outputs in {out}")


if __name__ == "__main__":   # required: Windows MCMC workers re-import this file
    main()
