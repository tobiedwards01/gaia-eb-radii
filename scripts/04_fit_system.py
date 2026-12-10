"""Step 4: fit one system and derive masses and radii.

    python scripts/04_fit_system.py --id 1234567890123
    python scripts/04_fit_system.py --id 1234567890123 --no-tess --nsteps 3000

Results go to results/<source_id>/: summary.json, chain.npz, light-curve, RV
and corner plots. Check the plots before trusting any number. The MCMC errors
on the radii are formal ones; scripts/06_sector_jackknife.py gives realistic
ones from the scatter between groups of TESS sectors.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import fit, ld, lightratio, pipeline, rednoise, tess_io  # noqa: E402

DETREND_INFLATE = 2.5   # TESS out-of-eclipse = beyond 2.5 x (r1 + r2) of conjunction
TRIM_INFLATE = 2.0      # keep all points within 2 x (r1 + r2) of conjunction; this is
                        # also the default eclipse-window size for the local baselines
                        # (config.WINDOW_INFLATE, --window-inflate)


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--no-tess", action="store_true")
    ap.add_argument("--bands", nargs="*", default=["G"], help="Gaia bands to fit (G, BP, RP)")
    ap.add_argument("--nsteps", type=int, default=config.MCMC["nsteps"])
    ap.add_argument("--burn", type=int, default=config.MCMC["burn"],
                    help="burn-in steps (default: 3 x the longest autocorrelation time)")
    ap.add_argument("--fixed-steps", action="store_true",
                    help="run exactly --nsteps MCMC steps instead of stopping at convergence")
    ap.add_argument("--fresh-chain", action="store_true",
                    help="discard results/<id>/chain_checkpoint.h5 instead of resuming it")
    ap.add_argument("--detrend-window", type=float, default=None,
                    help="days (default: min(1, 0.3 P), since spots rotate with the orbit)")
    ap.add_argument("--fit-l3", nargs="*", default=list(config.FIT_L3_BANDS),
                    help="bands with free third light (Gaussian prior, config.THIRD_LIGHT_PRIOR_SIGMA); "
                         f"default {' '.join(config.FIT_L3_BANDS) or 'none'} (config.FIT_L3_BANDS); "
                         "give the flag with no bands to fix all: no free l3 and no per-set l3 "
                         "(l3 = config.THIRD_LIGHT, or with the Gaia l3 prior each TESS sector's "
                         "l3_implied). With the Gaia prior and TESS listed, l3_TESS is one common "
                         "offset from the per-sector l3_implied (plus per-sector terms, see "
                         "--l3-per-set)"),
    ap.add_argument("--fit-ld", nargs="*", default=[],
                    help="bands with free limb darkening (one law for both stars), e.g. TESS")
    ap.add_argument("--map-only", action="store_true",
                    help="stop after the best fit (minutes, not hours): check the plots first")
    ap.add_argument("--no-refine-period", action="store_true")
    ap.add_argument("--ld-law", choices=["quad", "power2"], default=config.LD_LAW,
                    help="limb-darkening law (power2: coefficients from Claret & Southworth "
                         "2022/2023 at each star's Teff and log g)")
    ap.add_argument("--ld-prior", nargs="*", default=list(config.LD_PRIOR_BANDS),
                    help="bands whose power-2 LD is fitted per star with Gaussian priors "
                         "(config.LD_PRIOR_SIGMA) on the theoretical values; other bands keep "
                         "them fixed. Give no bands to fix all")
    ap.add_argument("--teff", type=float, default=None,
                    help="system Teff [K] for the LD tables (default: from Gaia BP-RP)")
    ap.add_argument("--no-j-per-set", action="store_true",
                    help="one surface-brightness ratio per band instead of per TESS sector")
    ap.add_argument("--l3-per-set", nargs="*", default=None,
                    help="bands with third light per data set (TESS: per sector), Gaussian "
                         "prior of width config.L3_SET_PRIOR_SIGMA around the band value, or with "
                         "the Gaia l3 prior around l3_implied + w x the common offset with the "
                         "sector's independent error "
                         "(default: config.L3_PER_SET_BANDS, plus TESS when any sector has "
                         "CROWDSAP < config.CROWDSAP_WARN and config.L3_PER_SET_IF_CROWDED, or "
                         "when the Gaia l3 prior is in use and config.L3_PER_SET_WITH_GAIA_PRIOR; "
                         "only bands whose l3 is free (--fit-l3) get it. Give the flag with no "
                         "bands for none: with the Gaia prior each sector then has "
                         "l3 = l3_implied + w x one common offset)")
    ap.add_argument("--ld-i0-min", type=float, nargs="?", const=config.LD_I0_MIN,
                    default=config.LD_I0_MIN if config.LD_I0_CONSTRAIN else None,
                    help="limit the fitted power-2 limb intensity I(0) = h1 - h2 to >= this "
                         f"(default if given without a value: config.LD_I0_MIN = {config.LD_I0_MIN}); "
                         "off by default, see config.LD_I0_CONSTRAIN")
    ap.add_argument("--window-inflate", type=float, default=config.WINDOW_INFLATE,
                    help="eclipse-window half-width in units of (r1 + r2) of projected separation "
                         "(widen for long-cadence FFI data)")
    ap.add_argument("--min-side", type=int, default=None,
                    help="fixed minimum of out-of-eclipse points on each side of a kept eclipse "
                         "(default: adaptive, config.ECLIPSE_MIN_SIDE_FRACTION of a complete wing)")
    ap.add_argument("--baseline-deg", type=int, default=config.BASELINE_DEG,
                    help="degree of the per-eclipse baseline polynomial fitted (by linear least "
                         "squares) to the raw TESS flux around each eclipse; 0: fit the "
                         "detrended flux instead (the old way)")
    ap.add_argument("--map-workers", type=int, default=None,
                    help="processes sharing the finite-difference Jacobian of the best fit "
                         "(results unchanged). Default: automatic, min(16, 85%% of the logical cores) for big fits "
                         "(many TESS sectors), 1 for small ones; 1 forces serial")
    ap.add_argument("--map-workers-max", type=int, default=None,
                    help="cap on the automatic --map-workers (default 16, fit.MAP_WORKERS_MAX); "
                         "small fits stay serial. Used by 07_batch.py to share the cores")
    ap.add_argument("--mcmc-procs", type=int, default=None,
                    help="cap on the MCMC worker processes (default: 85%% of the logical cores, at most nwalkers / 2)")
    g3 = ap.add_mutually_exclusive_group()
    g3.add_argument("--gaia-l3-prior", action="store_true",
                    help="use the Gaia DR3 neighbours' third light (ebfit/contamination.py) as the "
                         "TESS l3 prior. Default: off (config.L3_PRIOR_FROM_GAIA), on for crowded "
                         "targets (median CROWDSAP < config.CROWDSAP_WARN, "
                         "config.L3_GAIA_PRIOR_IF_CROWDED). The Gaia l3 is computed as a "
                         "diagnostic either way (summary.json 'tess_l3_gaia')")
    g3.add_argument("--no-gaia-l3-prior", action="store_true",
                    help="never use the Gaia l3 as the prior (still computed as a diagnostic): "
                         "the CROWDSAP-based prior around 0")
    ap.add_argument("--require-gaia-l3", action="store_true",
                    help="fail (exit 2) if the Gaia l3 cannot be computed for every TESS sector, "
                         "instead of falling back (for batch runs)")
    g4 = ap.add_mutually_exclusive_group()
    g4.add_argument("--light-ratio-prior", action="store_true",
                    help="Gaussian prior on the TESS light ratio J k^2 predicted from the masses "
                         "(Mann et al. 2019 mass-M_Ks relation, ebfit/lightratio.py). Default: on "
                         "for near twins (min(q, 1/q) > config.LIGHT_RATIO_Q_MIN) with partial "
                         "eclipses and masses in the relation's range (config.LIGHT_RATIO_PRIOR_AUTO). "
                         "The predicted-vs-fitted diagnostic is in summary.json 'light_ratio' either way")
    g4.add_argument("--no-light-ratio-prior", action="store_true",
                    help="never use the light-ratio prior (diagnostic still computed)")
    g5 = ap.add_mutually_exclusive_group()
    g5.add_argument("--red-noise", action="store_true", default=None,
                    help="inflate each TESS sector's errors by the time-averaging beta of its MAP "
                         "residuals (red noise, ebfit/rednoise.py; jitter frozen) and refit. "
                         "Default: config.RED_NOISE (off)")
    g5.add_argument("--no-red-noise", dest="red_noise", action="store_false", default=None)
    ap.add_argument("--no-systematics", action="store_true",
                    help="skip the systematics block (MAP refits with TESS l3 fixed at 0, and with "
                         "LD fixed at the table values; summary.json 'systematics')")
    return ap


def gaia_prior_choice(args, crowding):
    """(use the Gaia l3 as the TESS l3 prior?, why): --no-gaia-l3-prior /
    --gaia-l3-prior, else on for crowded targets (median CROWDSAP <
    config.CROWDSAP_WARN and config.L3_GAIA_PRIOR_IF_CROWDED), else
    config.L3_PRIOR_FROM_GAIA (off by default)."""
    if getattr(args, "no_gaia_l3_prior", False):
        return False, "--no-gaia-l3-prior"
    if getattr(args, "gaia_l3_prior", False):
        return True, "--gaia-l3-prior"
    vals = [c["crowdsap"] for c in (crowding or {}).values() if np.isfinite(c["crowdsap"])]
    med = float(np.median(vals)) if vals else float("nan")
    if getattr(config, "L3_GAIA_PRIOR_IF_CROWDED", False) and med < config.CROWDSAP_WARN:
        return True, f"crowded: median CROWDSAP {med:.3f} < {config.CROWDSAP_WARN:g}"
    if getattr(config, "L3_PRIOR_FROM_GAIA", False):
        return True, "config.L3_PRIOR_FROM_GAIA"
    return False, "default: off" + (f" (median CROWDSAP {med:.3f})" if np.isfinite(med) else "")


def light_ratio_choice(args, diag):
    """(use the light-ratio prior?, why): --no-light-ratio-prior, else (masses
    inside the relation's range needed) --light-ratio-prior, else automatic
    for eligible near twins (lightratio.diagnostic) if
    config.LIGHT_RATIO_PRIOR_AUTO."""
    if getattr(args, "no_light_ratio_prior", False):
        return False, "--no-light-ratio-prior"
    if not diag["prediction"]["in_range"] or not diag["dm_fit_per_set"]:
        return False, "not available: " + diag["eligible_reason"]
    if getattr(args, "light_ratio_prior", False):
        return True, "--light-ratio-prior"
    if not getattr(config, "LIGHT_RATIO_PRIOR_AUTO", False):
        return False, "config.LIGHT_RATIO_PRIOR_AUTO off"
    if diag["eligible"]:
        return True, "automatic: " + diag["eligible_reason"]
    return False, "automatic, not eligible: " + diag["eligible_reason"]


def light_ratio_kw():
    return dict(sigma_e=config.LIGHT_RATIO_SIGMA_E, rho=config.LIGHT_RATIO_SCATTER_RHO,
                floor=config.LIGHT_RATIO_SIGMA_FLOOR, q_min=config.LIGHT_RATIO_Q_MIN)


def light_ratio_line(d):
    pr = d["prediction"]
    if not pr["in_range"]:
        return (f"  light ratio (TESS): fitted L2/L1 {d['L_fit']:.4f} (Dm {d['dm_fit']:+.4f} mag); no "
                f"prediction (M1 {d['M1']:.3f}, M2 {d['M2']:.3f} Msun outside the relation's range)")
    return (f"  light ratio (TESS): fitted L2/L1 {d['L_fit']:.4f} (Dm {d['dm_fit']:+.4f} mag), predicted "
            f"{pr['L_pred']:.4f} (Dm {pr['dm_pred']:+.4f} +/- {pr['sigma']:.4f} relation, "
            f"+/- {d.get('sigma_dm_K', float('nan')):.4f} from K1, K2) for q = {d['q']:.4f}; "
            f"pull {d.get('pull', float('nan')):+.2f}")


def default_l3_per_set(crowding, gaia_prior=False, fit_l3=None):
    """Bands with third light per data set by default: config.L3_PER_SET_BANDS,
    plus TESS when any sector's CROWDSAP < config.CROWDSAP_WARN (and
    config.L3_PER_SET_IF_CROWDED), or when the Gaia l3 prior is in use
    (gaia_prior, and config.L3_PER_SET_WITH_GAIA_PRIOR); TESS only if its l3
    is free (fit_l3: the --fit-l3 bands; None: not checked). crowding:
    pipeline.crowding_summary."""
    bands = list(config.L3_PER_SET_BANDS)
    if fit_l3 is not None and "TESS" not in fit_l3:
        return [b for b in bands if b in fit_l3]
    cmin = np.nanmin([c["crowdsap"] for c in crowding.values()] or [np.nan]) if crowding else np.nan
    if config.L3_PER_SET_IF_CROWDED and cmin < config.CROWDSAP_WARN and "TESS" not in bands:
        bands.append("TESS")
        print(f"  crowded (CROWDSAP down to {cmin:.3f}): TESS third light per sector "
              "(config.L3_PER_SET_IF_CROWDED; --l3-per-set with no bands to switch off)")
    if gaia_prior and getattr(config, "L3_PER_SET_WITH_GAIA_PRIOR", False) and "TESS" not in bands:
        bands.append("TESS")
        print("  Gaia l3 prior: TESS third light per sector around each sector's l3_implied "
              "(config.L3_PER_SET_WITH_GAIA_PRIOR; --l3-per-set with no bands for one common offset)")
    return bands


def prepare(args):
    """Everything up to and including the MAP fit: data, priors, period,
    starting guess, limb darkening, eclipse windows, MAP fit with the mask
    check and the LD-centre refresh. Also used by 06_sector_jackknife.py.
    Returns dict(fitter, guess, theta_map, extra, out, label, sid)."""
    sid = args.id
    fit.EBFitter.map_workers = getattr(args, "map_workers", None)   # every fitter built below
    fit.EBFitter.map_workers_max = getattr(args, "map_workers_max", None)
    fit.EBFitter.mcmc_processes = getattr(args, "mcmc_procs", None)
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
    crowding = {}
    if use_tess:   # exposure time per sector for the model smearing: from the light-curve
                   # headers (TIMEDEL) where known, else the median time step; crowding metrics
        df = pd.read_csv(tess_path)
        raw_dir = config.DATA / "tess_raw" / str(sid)
        have = "exptime_s" in df and np.isfinite(df.exptime_s).all() and "crowdsap" in df
        if not have and raw_dir.exists():   # CSVs written before the header columns existed
            df = pipeline.attach_sector_headers(df, tess_io.sector_headers(raw_dir))
        from_hdr = int(np.isfinite(df.exptime_s).sum()) if "exptime_s" in df else 0
        phot["tess"] = pipeline.add_exposure_times(df)
        cad = phot["tess"].groupby("sector").exptime_s.first() if "sector" in phot["tess"] else \
            phot["tess"].exptime_s.iloc[:1]
        print("  TESS exposure times [s] per sector: " + ", ".join(
            f"{v:.0f}" for v in sorted(set(np.round(cad.dropna().to_numpy())))) +
            f" ({'from the FITS headers' if from_hdr == len(df) else 'median time step' if not from_hdr else 'headers / median time step'}; "
            "model averaged over the exposure, see config.EXPOSURE_*)")
        crowding = pipeline.crowding_summary(phot["tess"], warn_below=config.CROWDSAP_WARN)
    # Gaia DR3 third light per sector: always as a diagnostic (when the light-curve files
    # are there), as the TESS l3 prior only when chosen (gaia_prior_choice)
    l3_gaia, gaia_used, gaia_reason = None, False, "no TESS data"
    if use_tess:
        require = getattr(args, "require_gaia_l3", False)
        gaia_used, gaia_reason = gaia_prior_choice(args, crowding)
        if getattr(config, "L3_GAIA_DIAGNOSTIC", True) or gaia_used or require:
            try:
                df_prior, l3_gaia = pipeline.gaia_l3_prior(
                    phot["tess"], raw_dir if raw_dir.exists() else None, sid, config,
                    cache_dir=getattr(config, "L3_GAIA_CACHE_DIR", config.DATA), require=require)
            except pipeline.GaiaL3Error as err:
                print(f"ERROR (--require-gaia-l3): Gaia l3 not available: {err}", flush=True)
                sys.exit(2)
        if gaia_used and l3_gaia is None:
            print(f"  WARNING: Gaia l3 prior wanted ({gaia_reason}) but not available: "
                  "CROWDSAP-based l3 prior instead")
            gaia_used, gaia_reason = False, gaia_reason + "; Gaia l3 not available"
        if gaia_used:
            phot["tess"] = df_prior      # the l3_gaia* columns switch the prior on (make_fitter)
        print(f"  Gaia l3 prior: {'USED' if gaia_used else 'not used'} ({gaia_reason})")
    if args.l3_per_set is None:   # default: per-sector TESS l3 for crowded targets / Gaia prior
        args.l3_per_set = default_l3_per_set(crowding, gaia_prior=gaia_used, fit_l3=args.fit_l3)
    fixed = [b for b in args.l3_per_set if b not in args.fit_l3]
    if fixed:   # --fit-l3 without a band fixes its l3: no per-set l3 either
        print(f"  NOTE: no per-set l3 for {', '.join(fixed)}: its third light is fixed "
              "(not in --fit-l3)")
        args.l3_per_set = [b for b in args.l3_per_set if b in args.fit_l3]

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


    # band settings beyond the config defaults; the power-2 LD values are filled
    # in from the starting guess's log g below and refreshed from the MAP
    # solution (the random-search guesses use the config's quadratic LD)
    band_opts = {"TESS": dict(j_per_set=not args.no_j_per_set, baseline_deg=args.baseline_deg)}
    for b in args.l3_per_set:
        band_opts.setdefault(b, {})["l3_per_set"] = True

    def guess_for(frames, **kw):
        f = pipeline.make_fitter(subsample(frames), rv, config, priors, args.fit_l3, args.fit_ld)
        return pipeline.initial_guess(f, **kw)


    # ------------------------------------------------------------------ guess
    guess = guess_for(phot, P=P, e=e0, omega_deg=w0, K1=K1, K2=K2, gamma=gam)
    ecosw = None

    if use_tess:   # e cos(omega) from the secondary-eclipse phase, not the RV pre-fit,
                   # unless that measurement fails its sanity checks
        guess, ecosw = pipeline.apply_eclipse_phases(
            guess, pipeline.measure_eclipse_phases(phot["tess"], guess))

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
            out["tess"] = pd.concat(parts).dropna(subset=["flux"])   # detrend flags unbridgeable points as NaN
        return out

    dropped, window_counts = [], {}
    windowed = use_tess and args.baseline_deg > 0

    def build(g_mask, g_start):
        """TESS split into one set per sector: only the eclipse windows (masks
        from g_mask), raw flux with a local baseline in each, unless
        --baseline-deg 0 (then detrended and trimmed). Fitter and starting dict."""
        if windowed:   # no detrending needed: out-of-window points are not fitted
            frames = pipeline.trim_photometry({k: v for k, v in phot.items() if k != "tess"},
                                              g_mask, inflate=args.window_inflate)
            sets, drop = pipeline.eclipse_window_sets(raw_tess, g_mask, inflate=args.window_inflate,
                                                      min_side=args.min_side,
                                                      min_side_fraction=config.ECLIPSE_MIN_SIDE_FRACTION)
            dropped[:] = drop
            window_counts.clear()
            window_counts.update(pipeline.window_type_counts(sets))
            pipeline.warn_missing_eclipse_types(window_counts, j_per_set=not args.no_j_per_set,
                                                l3_per_set="TESS" in args.l3_per_set)
            frames.update(sets)
        else:
            frames = pipeline.trim_photometry(detrended(g_mask), g_mask, inflate=TRIM_INFLATE)
            if use_tess:
                frames.update(pipeline.split_sectors(frames.pop("tess")))
        f = pipeline.make_fitter(frames, rv, config, priors, args.fit_l3, args.fit_ld,
                                 band_options=band_opts)
        return f, pipeline.fill_guess(f, g_start)

    def masks_missed(p_fit, g_mask):
        """(misses of the detrending mask, of the trimming / eclipse-window mask);
        with eclipse windows nothing is detrended, so only the second counts."""
        if not use_tess:
            return 0, 0
        t = raw_tess.time_btjd.to_numpy()
        return (0 if windowed else pipeline.eclipse_mask_check(t, p_fit, g_mask, DETREND_INFLATE),
                pipeline.eclipse_mask_check(t, p_fit, g_mask,
                                            args.window_inflate if windowed else TRIM_INFLATE))

    g_mask = guess
    if use_tess:   # better shape parameters from the detrended light curve
        phot_d = detrended(g_mask)
        guess = guess_for(phot_d, P=guess["P"], t0=guess["t0"],
                          e=guess["secosw"] ** 2 + guess["sesinw"] ** 2,
                          omega_deg=np.degrees(np.arctan2(guess["sesinw"], guess["secosw"])),
                          K1=guess["K1"], K2=guess["K2"], gamma=guess["gamma"], ecosw=ecosw)
        g_mask = {**guess, "P": g_mask["P"], "t0": g_mask["t0"], "secosw": g_mask["secosw"],
                  "sesinw": g_mask["sesinw"], "rsum": max(guess["rsum"], g_mask["rsum"])}

    extra = {}
    atm, meth = config.LD_TABLE["atmosphere"], config.LD_TABLE["method"]
    teff = None
    if args.ld_law == "power2":   # theoretical LD at each star's Teff, and log g from the
                                  # starting guess (refreshed from the MAP solution below)
        teff = args.teff or ld.teff_from_bp_rp(float(row.bp_rp))
        bands = sorted({df.band.iloc[0] for df in phot.values()})
        try:   # Teff / log g off the grid are clamped (with a WARNING), not fatal
            coeffs, info = pipeline.ld_prior_centres(guess, bands, teff, atm, meth)
        except ValueError as err:   # e.g. a band without tables
            sys.exit(f"Limb darkening: {err}. Use --ld-law quad, or leave that band out.")
        print(f"  power-2 LD for Teff {info['teff1']:.0f} / {info['teff2']:.0f} K (system "
              f"{teff:.0f} K{' from BP-RP' if not args.teff else ''}), log g "
              f"{info['logg1']:.2f} / {info['logg2']:.2f}:")
        for b in bands:
            fl = ("per star with priors" if b in args.ld_prior else
                  "shared, free" if b in args.fit_ld else "fixed")
            print(f"    {b}: star 1 c={coeffs[b][0][0]:.4f} alpha={coeffs[b][0][1]:.4f}, star 2 "
                  f"c={coeffs[b][1][0]:.4f} alpha={coeffs[b][1][1]:.4f} ({fl})")
            o = band_opts.setdefault(b, {})
            o.update(ld_law="power2", ld1=coeffs[b][0], ld2=coeffs[b][1])
            if b in args.ld_prior:
                o.update(fit_ld="per_star", ld_prior_sigma=tuple(config.LD_PRIOR_SIGMA),
                         ld_i0_min=args.ld_i0_min)
        extra["limb_darkening"] = dict(initial=info)
    elif args.ld_prior:
        print("  NOTE: theoretical LD priors exist for the power-2 law only; --ld-prior ignored "
              "with --ld-law quad (config.LIMB_DARKENING placeholders are used).")
    # MAP fit, then check that every eclipse of the MAP solution lies inside the
    # detrending and trimming masks; if not, redo both around the MAP solution once
    fitter, guess, theta_map, _ = pipeline.map_fit_with_mask_check(build, g_mask, guess,
                                                                   masks_missed)
    if args.ld_law == "power2":
        # the LD centres above used the starting guess's log g, J: recompute them
        # at the MAP solution and refit once if any moved by > LD_REFRESH_SIGMA
        updated, shifts, info_map = pipeline.refresh_ld_centres(
            fitter, fitter.unpack(theta_map), teff, config.LD_PRIOR_SIGMA, atm, meth,
            threshold=config.LD_REFRESH_SIGMA)
        if updated:
            for b in shifts:
                band_opts.setdefault(b, {}).update(ld1=fitter.bands[b].ld1, ld2=fitter.bands[b].ld2)
            theta_map = fitter.optimise(theta_map)   # LD does not move the eclipses: same masks
        extra["limb_darkening"].update(at_map=info_map, refit=bool(updated),
                                       shifts_sigma={b: [dict(star=st, h1=d1, h2=d2)
                                                         for st, d1, d2 in v]
                                                     for b, v in shifts.items()})
        extra["ld_table_clamped"] = bool(extra["limb_darkening"]["initial"]["clamped"]
                                         or info_map.get("clamped", False))

    # light-ratio prior (near twins): decided at the MAP, its width fixed from the MAP masses;
    # the prediction itself follows the current K1, K2 inside the fit
    lr_used, lr_reason, lr_before = False, "no TESS data", None
    if use_tess:
        d0 = lightratio.diagnostic(fitter, fitter.unpack(theta_map), **light_ratio_kw())
        lr_used, lr_reason = light_ratio_choice(args, d0)
        lr_before = dict(dm_fit=d0["dm_fit"], L_fit=d0["L_fit"], k=d0["k"], pull=d0.get("pull"),
                         M1=d0["M1"], M2=d0["M2"])
        print(light_ratio_line(d0))
        print(f"  light-ratio prior: {'USED' if lr_used else 'not used'} ({lr_reason})")
        if lr_used:
            fitter = dataclasses.replace(fitter, light_ratio_prior=lightratio.LightRatioPrior(
                sigma=d0["prediction"]["sigma"]))
            theta_map = fitter.optimise(theta_map)
    # red noise: beta per TESS sector, errors inflated (jitter frozen), MAP refitted
    rn_used = bool(use_tess and windowed and (config.RED_NOISE if args.red_noise is None else args.red_noise))
    if rn_used:
        print("  red-noise inflation of the TESS errors (time-averaging beta):")
        fitter, theta_map, rn_info = rednoise.red_noise_refit(
            fitter, theta_map, iterations=config.RED_NOISE_ITERATIONS)
        extra["red_noise"] = dict(rn_info, used=True)
    elif use_tess:
        extra["red_noise"] = dict(used=False, reason="off (--red-noise to use it)" if windowed
                                  else "needs eclipse windows (--baseline-deg > 0)")
    if use_tess:
        d1 = lightratio.diagnostic(fitter, fitter.unpack(theta_map), **light_ratio_kw())
        d1.update(prior_used=bool(lr_used), prior_reason=lr_reason, before_prior=lr_before,
                  prior_sigma=float(fitter.light_ratio_prior.sigma) if lr_used else None,
                  settings=light_ratio_kw())
        if lr_used or rn_used:
            print(light_ratio_line(d1) + "  (final)")
        extra["light_ratio"] = d1

    out = config.RESULTS / str(sid)
    extra["dropped_eclipses"] = [dict(sector=s, kind=k, t_conj=t, n_before=a, n_after=b)
                                 for s, k, t, a, b in dropped]
    if windowed:
        extra["eclipse_windows"] = dict(window_counts)
    pm = fitter.unpack(theta_map)
    if use_tess:   # l3 below CROWDSAP - 1 = negative implied contamination; with the LD warning
                   # it means l3 and limb darkening trade off
        l3c = pipeline.l3_physical_check(fitter, pm)
        extra["l3_physical_check"] = l3c
        extra["l3_ld_degeneracy_warning"] = pipeline.l3_ld_escalation(
            l3c, pipeline.ld_summary(fitter, pm, verbose=False))
    offset = gaia_used and "l3_TESS" in pm     # l3_TESS is then an offset, not a third light
    if crowding:
        l3s = {n: float(v) for n, v in pm.items() if n.startswith("l3_") and "tess" in n.lower()}
        if l3s:
            implied = np.nanmedian([c["l3_if_no_contaminant"] for c in crowding.values()])
            print("  TESS third light at the MAP: " + ", ".join(f"{n} {v:+.4f}" for n, v in l3s.items())
                  + (" (l3_TESS: the common OFFSET from the Gaia l3_implied)" if offset else "")
                  + f" (if SPOC's subtracted contamination were not there at all: {implied:+.4f}; "
                  "negative: SPOC over-subtracted)")
        for sec, c in crowding.items():
            s = next((s for s in fitter.phot if s.name == f"tess_s{sec}"), None)
            l3v = float(fitter.third_light(pm, s)) if s is not None else \
                l3s.get(f"l3_tess_s{sec}", l3s.get("l3_TESS"))   # the l3 the sector's model used
            if l3v is not None and np.isfinite(c["crowdsap"]):
                c["l3_map"] = l3v
                c["contamination_implied"] = float(pipeline.contamination_fraction(c["crowdsap"], l3v))
            g = (l3_gaia or {}).get("per_sector", {}).get(int(sec))
            if g is not None:   # Gaia-based values beside the fitted ones
                c.update(C_true_gaia=g["C_true"], C_true_gaia_sigma=g["C_sigma"],
                         l3_implied_gaia=g["l3_implied"], l3_gaia_sigma_total=g["prior_sigma_total"])
                if l3v is not None:
                    g["l3_map"] = l3v
                    g["pull"] = float((l3v - g["l3_implied"]) / g["prior_sigma_total"])
        extra["tess_crowding"] = dict(
            per_sector=crowding, l3_map=l3s, l3_TESS_is_offset=bool(offset),
            l3_map_note=("l3_map['l3_TESS'] is the common OFFSET d from the per-sector Gaia "
                         "l3_implied (sector l3 = l3_implied + common_weight x d, or per-sector "
                         "l3_tess_s<N> around that), NOT a third light; per_sector[*].l3_map is "
                         "the l3 each sector's model used" if offset else
                         "l3_map holds the fitted third-light parameters; per_sector[*].l3_map "
                         "is the l3 each sector's model used"))
    if use_tess:
        gl3 = dict(available=l3_gaia is not None, prior_used=bool(gaia_used),
                   prior_reason=gaia_reason, l3_TESS_is_offset=bool(offset))
        if l3_gaia is not None:
            l3_fit = {int(s): c["l3_map"] for s, c in crowding.items() if "l3_map" in c}
            t = pipeline.gaia_l3_tension(l3_gaia["per_sector"], l3_fit, l3_gaia["prior_sigma_common"])
            if t is not None:
                print(pipeline.gaia_l3_tension_line(t, gaia_used, gaia_reason))
            gl3.update(l3_gaia, tension=t)
        extra["tess_l3_gaia"] = gl3
    extra["options"] = dict(ld_law=args.ld_law, ld_prior=args.ld_prior, baseline_deg=args.baseline_deg,
                            ld_i0_min=args.ld_i0_min, window_inflate=args.window_inflate,
                            min_side=args.min_side,
                            j_per_set=not args.no_j_per_set, l3_per_set=args.l3_per_set,
                            fit_l3=args.fit_l3, fit_ld=args.fit_ld,
                            gaia_l3_prior=bool(gaia_used),
                            marginalise_baselines_mcmc=bool(windowed and config.MARGINALISE_BASELINES_MCMC))
    if lr_used:        # only when used, so the options of earlier runs (and their chains) still match
        extra["options"]["light_ratio_prior"] = True
    if rn_used:
        extra["options"]["red_noise"] = True
    return dict(fitter=fitter, guess=guess, theta_map=theta_map, extra=extra, out=out,
                label=f"Gaia {sid}", sid=sid)


def main():
    args = make_parser().parse_args()
    ctx = prepare(args)
    if args.map_only:
        args.nsteps = 0
    fitter, out = ctx["fitter"], ctx["out"]
    if args.fresh_chain:
        for f in (out / "chain_checkpoint.h5", out / "chain_checkpoint.h5.json"):
            if f.exists():
                f.unlink()
    if not args.no_systematics:
        print("\nSystematics block:")
        ctx["extra"]["systematics"] = pipeline.systematics_fits(fitter, ctx["theta_map"])
    summary = pipeline.run(fitter, ctx["guess"], out,
                           dict(nsteps=args.nsteps, burn=args.burn, thin=config.MCMC["thin"],
                                nwalkers=config.MCMC["nwalkers"], thin_by=config.MCMC["thin_by"],
                                converge=config.MCMC["converge"] and not args.fixed_steps,
                                min_steps=config.MCMC["min_steps"],
                                meta=dict(options=ctx["extra"].get("options"))),
                           label=ctx["label"], theta_map=ctx["theta_map"], extra=ctx["extra"],
                           marginalise_baselines=config.MARGINALISE_BASELINES_MCMC)

    print("\nAbsolute parameters:")
    for k in ("M1", "M2", "R1", "R2", "logg1", "logg2", "inc_deg", "e", "a"):
        d = summary["derived"][k]
        print(f"  {k:8s} {d['value']:.4f}  -{d['err_minus']:.4f} +{d['err_plus']:.4f}")
    if not args.map_only:
        m = summary["mcmc"]
        print(f"\nMCMC: {m['steps']} steps, {'CONVERGED' if m['converged'] else 'NOT converged' if m['converged'] is False else 'fixed length'};"
              f" post-burn-in length / max autocorrelation time = {summary['chain_length_over_tau']:.1f}"
              f", mean acceptance {m['acceptance_mean']:.2f}")
    else:
        print("\n(best fit only: no uncertainties. Rerun without --map-only for the MCMC.)")
    print(f"Outputs in {out}")


if __name__ == "__main__":   # required: Windows MCMC workers re-import this file
    main()
