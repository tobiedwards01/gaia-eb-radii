"""Glue: data frames -> fitter -> initial guess -> MCMC -> results on disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import fit, model


def make_fitter(phot_frames: dict, rv_frame: pd.DataFrame | None, cfg, priors=None,
                fit_l3=(), fit_ld=()):
    """phot_frames: {set_name: DataFrame(time_btjd, flux, flux_err, band)}
    fit_l3: bands whose third light is a free parameter."""
    phot = [fit.PhotSet(name, str(df.band.iloc[0]), df.time_btjd.to_numpy(),
                        df.flux.to_numpy(), df.flux_err.to_numpy())
            for name, df in phot_frames.items() if len(df)]
    rv = None
    if rv_frame is not None and len(rv_frame):
        rv = fit.RVSet(*(rv_frame[c].to_numpy(float) for c in
                         ("time_btjd", "rv1", "rv1_err", "rv2", "rv2_err")))
    bands = {}
    for p in phot:
        ld1, ld2 = cfg.LIMB_DARKENING.get(p.band, ((0.5, 0.2), (0.5, 0.2)))
        bands[p.band] = fit.BandSettings(ld1, ld2, cfg.THIRD_LIGHT.get(p.band, 0.0),
                                         fit_l3=p.band in fit_l3, fit_ld=p.band in fit_ld)
    return fit.EBFitter(phot, rv, bands, priors or {})


def _shift_t0_to_middle(t0, P, fitter):
    ts = np.concatenate([p.t for p in fitter.phot] + ([fitter.rv.t] if fitter.rv else []))
    n = np.round((np.median(ts) - t0) / P)
    return t0 + n * P


def initial_guess(fitter: fit.EBFitter, P, t0=None, e=0.0, omega_deg=90.0,
                  K1=None, K2=None, gamma=0.0, n_random=3000, seed=1):
    """Build a starting point: eclipse time from the data, orbit from the RVs,
    then a random search over the light-curve shape parameters."""
    rng = np.random.default_rng(seed)
    if t0 is None:   # deepest point in the best-sampled data set = primary eclipse
        best = max(fitter.phot, key=lambda p: len(p.t))
        f = best.flux / np.median(best.flux)
        t0 = best.t[np.argmin(f)]
    t0 = _shift_t0_to_middle(t0, P, fitter)
    w = np.radians(omega_deg)
    g = dict(P=P, t0=t0, secosw=np.sqrt(e) * np.cos(w), sesinw=np.sqrt(e) * np.sin(w),
             K1=K1 or 50.0, K2=K2 or 60.0, gamma=gamma)

    if fitter.rv is not None:   # RV-only pre-fit with P, t0 fixed
        rv = fitter.rv
        if K1 is None:
            g["gamma"] = np.nanmedian(np.r_[rv.rv1, rv.rv2])
            g["K1"] = 0.5 * np.ptp(rv.rv1[np.isfinite(rv.rv1)])
            g["K2"] = 0.5 * np.ptp(rv.rv2[np.isfinite(rv.rv2)])

        def resid(x):
            ecc = x[0] ** 2 + x[1] ** 2
            if ecc >= 0.9:
                return np.full(np.isfinite(rv.rv1).sum() + np.isfinite(rv.rv2).sum(), 1e3)
            v1, v2 = model.radial_velocities(rv.t, P, t0, ecc, np.arctan2(x[1], x[0]), *x[2:])
            same = np.c_[(rv.rv1 - v1) / rv.err1, (rv.rv2 - v2) / rv.err2]
            if fitter.rv_allow_swaps:   # per epoch, use whichever labelling fits better
                swap = np.c_[(rv.rv1 - v2) / rv.err1, (rv.rv2 - v1) / rv.err2]
                use_swap = np.nansum(swap**2, 1) < np.nansum(same**2, 1)
                same = np.where(use_swap[:, None], swap, same)
            r = same.ravel()
            return r[np.isfinite(r)]

        best = None
        for x0e in ([g["secosw"], g["sesinw"]], [0.0, 0.0], [0.3, 0.3], [-0.3, 0.3]):
            sol = least_squares(resid, [*x0e, g["K1"], g["K2"], g["gamma"]])
            if best is None or sol.cost < best.cost:
                best = sol
        g.update(secosw=best.x[0], sesinw=best.x[1], K1=abs(best.x[2]),
                 K2=abs(best.x[3]), gamma=best.x[4])
        g["lnjit_rv"] = np.log(0.1 * np.nanmedian(np.r_[rv.err1, rv.err2]))

    for p in fitter.phot:
        g[f"norm_{p.name}"] = np.median(p.flux)
        g[f"lnjit_{p.name}"] = np.log(0.1 * np.median(p.err))

    # random search over light-curve shape (rsum, k, cosi, J_band)
    bands = sorted({p.band for p in fitter.phot})
    best_lp, best_g = -np.inf, None
    for _ in range(n_random):
        trial = dict(g)
        trial["rsum"] = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
        trial["k"] = rng.uniform(0.3, 1.3)
        trial["cosi"] = rng.uniform(0, min(0.99, 1.1 * trial["rsum"]))
        for b in bands:
            trial[f"J_{b}"] = rng.uniform(0.05, 1.5)
            if fitter.bands[b].fit_l3:
                trial[f"l3_{b}"] = rng.uniform(0.0, 0.3)
            if fitter.bands[b].fit_ld:   # start from the config values
                u1, u2 = fitter.bands[b].ld1
                trial[f"q1_{b}"] = min(0.99, max(0.01, (u1 + u2) ** 2))
                trial[f"q2_{b}"] = min(0.99, max(0.01, u1 / (2 * (u1 + u2))))
        lp = fitter.log_prob(fitter.initial_vector(trial))
        if lp > best_lp:
            best_lp, best_g = lp, trial
    return best_g


def refine_period(phot_frames: dict, P0, P_err=None, n_sigma=20, min_rel=2e-5, nbins=200,
                  max_points=60000):
    """String-length period search over a narrow window around P0, using all
    photometric data sets (each normalised per sector, equal weight). nbins
    only sets the grid step (0.1 of 1/nbins in phase drift over the baseline). Needed because a
    Gaia period error of ~1e-5 d grows to a visible phase shift over the
    ~10 yr between Gaia (2014-19) and TESS (2018-25)."""
    sets = []
    for df in phot_frames.values():
        d = df.iloc[:: max(1, len(df) // max_points)]
        f = d.flux.to_numpy().astype(float)
        if "sector" in d:                      # remove sector-to-sector offsets
            for sec in np.unique(d.sector):
                m = (d.sector == sec).to_numpy()
                f[m] /= np.median(f[m])
        else:
            f /= np.median(f)
        sets.append((d.time_btjd.to_numpy(), f, 2 * np.sum((f - f.mean()) ** 2)))
    t_all = np.concatenate([s[0] for s in sets])
    T = np.ptp(t_all)
    half = max(n_sigma * (P_err or 0), min_rel * P0)
    step = 0.1 / nbins * P0**2 / T              # 0.1 bin of phase drift over the baseline
    grid = np.arange(P0 - half, P0 + half + step, step)
    theta = np.zeros_like(grid)
    tref = np.median(t_all)
    # Lafler-Kinman string length: sum of squared differences between
    # phase-adjacent points, normalised per set (~1 for a wrong period). Unlike
    # binned PDM it has no empty/single-point bins, which let a sparse set
    # (Gaia: ~100 points) favour any period that isolates its eclipse points.
    for t, f, v in sets:
        for i, P in enumerate(grid):
            o = np.argsort(((t - tref) / P) % 1)
            theta[i] += np.sum(np.diff(f[o]) ** 2) / v
    best = grid[np.argmin(theta)]
    print(f"  period refined: {P0:.7f} -> {best:.7f} d "
          f"(shift {(best - P0) / (P_err or np.nan):+.1f} sigma_Gaia, searched +/-{half:.2e} d)")
    return best, grid, theta


def near_eclipse(t, guess, inflate=2.0):
    """True for times within `inflate` x (r1 + r2) of conjunction (edge-on geometry)."""
    e = guess["secosw"] ** 2 + guess["sesinw"] ** 2
    w = np.arctan2(guess["sesinw"], guess["secosw"])
    nu = model.true_anomaly(np.asarray(t, float), guess["P"], guess["t0"], e, w)
    r = (1 - e**2) / (1 + e * np.cos(nu))
    return r * np.abs(np.cos(w + nu)) < inflate * guess["rsum"]


def trim_photometry(phot_frames: dict, guess: dict, keep_every=20, inflate=2.0, min_points=2000):
    """Keep points near eclipses (generously, by `inflate` x the guessed radius
    sum) plus every `keep_every`-th point elsewhere. Out-of-eclipse points carry
    no shape information in this model but cost time. Small sets are left alone."""
    out = {}
    for name, df in phot_frames.items():
        if len(df) < min_points:
            out[name] = df
            continue
        near = near_eclipse(df.time_btjd, guess, inflate)
        keep = near | (np.arange(len(df)) % keep_every == 0)
        out[name] = df[keep]
        print(f"  {name}: kept {keep.sum()} of {len(df)} points ({near.sum()} near eclipse)")
    return out


def run(fitter, guess, outdir: Path, mcmc: dict, label=""):
    """MAP fit, then MCMC (skipped if mcmc['nsteps'] == 0), then plots + summary."""
    outdir.mkdir(parents=True, exist_ok=True)
    theta0 = fitter.optimise(fitter.initial_vector(guess))
    print("MAP estimate:")
    for n, v in zip(fitter.names, theta0):
        print(f"  {n:20s} {v: .8g}")
    from . import plots
    if mcmc["nsteps"] == 0:
        flat = theta0[None, :]
        tau = np.full(len(fitter.names), np.nan)
    else:
        sampler = fitter.sample(theta0, nwalkers=mcmc.get("nwalkers"), nsteps=mcmc["nsteps"])
        flat = sampler.get_chain(discard=mcmc["burn"], thin=mcmc["thin"], flat=True)
        try:
            tau = sampler.get_autocorr_time(discard=mcmc["burn"], quiet=True)
        except Exception:  # noqa: BLE001
            tau = np.full(len(fitter.names), np.nan)

    der = fit.derived_samples(fitter, flat)
    p_med = fitter.unpack(np.median(flat, axis=0))
    summary = dict(label=label, n_samples=int(len(flat)), map_only=mcmc["nsteps"] == 0,
                   autocorr_time=dict(zip(fitter.names, map(float, tau))),
                   chain_length_over_tau=float(mcmc["nsteps"] / np.nanmax(tau))
                   if np.isfinite(tau).any() else float("nan"),
                   fitted=fit.summarise({n: flat[:, i] for n, i in fitter.idx.items()}),
                   derived=fit.summarise(der))
    if fitter.rv is not None:
        ps = fitter.rv_swap_probability(p_med)
        summary["rv_epochs_swapped"] = int(np.sum(ps > 0.5))
        summary["rv_epochs"] = int(len(ps))
        print(f"  Gaia RV labels swapped at {np.sum(ps > 0.5)} of {len(ps)} epochs")
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "chain.npz", flat=flat, names=np.array(fitter.names),
                        **{f"derived_{k}": v for k, v in der.items()})
    plots.light_curves(fitter, p_med, outdir / "light_curves.png", label)
    plots.eclipse_zoom(fitter, p_med, outdir / "eclipse_zoom.png", label)
    for s in fitter.phot:    # the exact (detrended, trimmed) photometry that was fitted
        pd.DataFrame(dict(time_btjd=s.t, flux=s.flux, flux_err=s.err,
                          model=fitter.model_flux(p_med, s))).to_csv(
            outdir / f"fitted_phot_{s.name}.csv", index=False)
    if fitter.rv is not None:
        plots.rv_curve(fitter, p_med, outdir / "rv_curve.png", label)
    if len(flat) > 100:
        plots.corner_plot(der, outdir / "corner_absolute.png")
    return summary
