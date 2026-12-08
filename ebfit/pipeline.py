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


def _sqrt_e_params(ecosw, esinw):
    e = np.hypot(ecosw, esinw)
    w = np.arctan2(esinw, ecosw)
    return np.sqrt(e) * np.cos(w), np.sqrt(e) * np.sin(w)


def initial_guess(fitter: fit.EBFitter, P, t0=None, e=0.0, omega_deg=90.0,
                  K1=None, K2=None, gamma=0.0, n_random=3000, seed=1, ecosw=None):
    """Build a starting point: eclipse time from the data, orbit from the RVs,
    then a random search over the light-curve shape parameters.
    ecosw: if given (e.g. measured from the secondary-eclipse phase, see
    measure_eclipse_phases), e cos(omega) is held at this value in the RV
    pre-fit, which then only fits e sin(omega), K1, K2, gamma."""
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

        def unpack(x):   # -> secosw, sesinw, K1, K2, gamma
            return (*_sqrt_e_params(ecosw, x[0]), *x[1:]) if ecosw is not None else tuple(x)

        def resid(x):
            x = unpack(x)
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

        if ecosw is None:
            starts = ([g["secosw"], g["sesinw"]], [0.0, 0.0], [0.3, 0.3], [-0.3, 0.3])
        else:
            starts = ([np.sqrt(e) * g["sesinw"]], [0.0], [0.1], [-0.1])
        best = None
        for x0e in starts:
            sol = least_squares(resid, [*x0e, g["K1"], g["K2"], g["gamma"]])
            if best is None or sol.cost < best.cost:
                best = sol
        x = unpack(best.x)
        g.update(secosw=x[0], sesinw=x[1], K1=abs(x[2]), K2=abs(x[3]), gamma=x[4])
        g["lnjit_rv"] = np.log(0.1 * np.nanmedian(np.r_[rv.err1, rv.err2]))
    elif ecosw is not None:
        g["secosw"], g["sesinw"] = _sqrt_e_params(ecosw, np.sqrt(e) * g["sesinw"])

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
                trial[f"l3_{b}"] = rng.uniform(*fit.L3_RANGE)
            if fitter.bands[b].fit_ld:   # start from the config values
                u1, u2 = fitter.bands[b].ld1
                trial[f"q1_{b}"] = min(0.99, max(0.01, (u1 + u2) ** 2))
                trial[f"q2_{b}"] = min(0.99, max(0.01, u1 / (2 * (u1 + u2))))
        lp = fitter.log_prob(fitter.initial_vector(trial))
        if lp > best_lp:
            best_lp, best_g = lp, trial
    return best_g


def _phase_template(ph, f, nb):
    """Binned mean of f in nb phase bins; empty bins filled periodically."""
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    n = np.bincount(idx, minlength=nb)
    tpl = np.bincount(idx, f, minlength=nb) / np.maximum(n, 1)
    ok = n > 0
    if not ok.all():
        c = (np.arange(nb) + 0.5) / nb
        tpl[~ok] = np.interp(c[~ok], c[ok], tpl[ok], period=1.0)
    return tpl


def _template_chi2(ph, f, tpl):
    """chi^2 of f against the (linearly interpolated, periodic) template, with
    a free offset and a non-negative scale (bands differ in eclipse depth)."""
    nb = tpl.size
    x = ph * nb - 0.5
    i0 = np.floor(x).astype(int)
    w = x - i0
    m = (1 - w) * tpl[i0 % nb] + w * tpl[(i0 + 1) % nb]
    dm, df = m - m.mean(), f - f.mean()
    smm = np.sum(dm**2)
    b = max(0.0, np.sum(dm * df) / smm) if smm > 0 else 0.0
    return np.sum((df - b * dm) ** 2)


def refine_period(phot_frames: dict, P0, P_err=None, n_sigma=20, min_rel=2e-5, nbins=200,
                  max_points=60000, min_dense=1000, guard_sigma=5.0, guard_dchi2=25.0):
    """Period search over a narrow window around P0, using all photometric data
    sets (each normalised per sector). Needed because a Gaia period error of
    ~1e-5 d grows to a visible phase shift over the ~10 yr between Gaia
    (2014-19) and TESS (2018-25). nbins only sets the grid step (0.1 of 1/nbins
    in phase drift over the whole baseline).

    Statistic, summed (each term ~ noise^2 / variance at the right period, ~1
    at a wrong one):
    * per set, the Lafler-Kinman string length (sum of squared differences of
      phase-adjacent points / twice the sum of squared deviations). Unlike
      binned PDM it has no empty/single-point bins, which let a sparse set
      (Gaia: ~100 points) favour any period that isolates its eclipse points.
    * cross-term, for every other set, against a binned phase template of the
      densest set (if it has >= min_dense points): chi^2 with a free offset
      and scale / sum of squared deviations. This is what ties the phase of
      the Gaia eclipses to the TESS ones across the gap; string lengths alone
      never compare the two sets, so with one TESS sector (no period
      information of its own) the answer was the Gaia-only period.

    Guard: if the result is more than guard_sigma * P_err from P0 it is kept
    only if the cross-term prefers it to the best period within guard_sigma
    by chi^2 > guard_dchi2 (noise estimated from the cross-term residuals);
    otherwise the best period within guard_sigma is returned. Either way a
    warning is printed.
    """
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
        sets.append((d.time_btjd.to_numpy(float), f, np.sum((f - f.mean()) ** 2)))
    sig = float(P_err) if P_err is not None and np.isfinite(P_err) and P_err > 0 else np.nan
    t_all = np.concatenate([s[0] for s in sets])
    T = np.ptp(t_all)
    half = max(n_sigma * sig if np.isfinite(sig) else 0.0, min_rel * P0)
    step = 0.1 / nbins * P0**2 / T              # 0.1 bin of phase drift over the baseline
    grid = np.arange(P0 - half, P0 + half + step, step)
    sl = np.zeros_like(grid)
    tref = np.median(t_all)
    for t, f, v in sets:
        for i, P in enumerate(grid):
            o = np.argsort(((t - tref) / P) % 1)
            sl[i] += np.sum(np.diff(f[o]) ** 2) / (2 * v)

    # cross-terms against the densest set's phase template
    chi2 = np.zeros((len(sets), grid.size))
    dense = int(np.argmax([len(s[0]) for s in sets]))
    others = [j for j in range(len(sets)) if j != dense] if len(sets[dense][0]) >= min_dense else []
    if others:
        td, fd, _ = sets[dense]
        nb = int(np.clip(len(td) // 15, 50, 2000))
        for i, P in enumerate(grid):
            tpl = _phase_template(((td - tref) / P) % 1, fd, nb)
            for j in others:
                t, f, _ = sets[j]
                chi2[j, i] = _template_chi2(((t - tref) / P) % 1, f, tpl)
    cross = sum(chi2[j] / sets[j][2] for j in others) if others else np.zeros_like(grid)
    theta = sl + cross
    ib = int(np.argmin(theta))
    best = grid[ib]
    msg = (f"  period refined: {P0:.7f} -> {best:.7f} d (shift {(best - P0) / sig:+.1f} "
           f"sigma_Gaia, searched +/-{half:.2e} d, {len(others)} set(s) phase-linked to the densest)")
    if np.isfinite(sig) and abs(best - P0) > guard_sigma * sig:
        inner = np.abs(grid - P0) <= guard_sigma * sig
        ii = np.flatnonzero(inner)[np.argmin(theta[inner])]
        dchi2 = 0.0
        for j in others:   # noise variance from the residuals at the best period
            s2 = chi2[j, ib] / max(len(sets[j][0]) - 2, 1)
            dchi2 += (chi2[j, ii] - chi2[j, ib]) / s2
        print(msg)
        if dchi2 > guard_dchi2:
            print(f"  WARNING: refined period is {(best - P0) / sig:+.1f} sigma from the Gaia period; "
                  f"kept, since the Gaia-TESS phase link prefers it by chi^2 = {dchi2:.0f}. Check the "
                  "folded light curves.")
        else:
            why = (f"the Gaia-TESS phase link prefers it only by chi^2 = {dchi2:.1f}" if others
                   else "there is no dense data set to phase-link the sparse ones to")
            print(f"  WARNING: refined period is {(best - P0) / sig:+.1f} sigma from the Gaia period, "
                  f"but {why}: using the best period within {guard_sigma:g} sigma, "
                  f"{grid[ii]:.7f} d, instead. Check the folded light curves.")
            best = grid[ii]
        return best, grid, theta
    print(msg)
    return best, grid, theta


def _mean_anomaly(nu, e):
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return E - e * np.sin(E)


def secondary_phase(ecosw, esinw):
    """Phase of secondary eclipse (centre) after primary, in (0, 1), for an
    edge-on orbit."""
    e, w = np.hypot(ecosw, esinw), np.arctan2(esinw, ecosw)
    dM = _mean_anomaly(1.5 * np.pi - w, e) - _mean_anomaly(0.5 * np.pi - w, e)
    return (dM / (2 * np.pi)) % 1


def ecosw_from_secondary_phase(phase, esinw):
    """Invert secondary_phase for e cos(omega) at fixed e sin(omega) (from the
    RVs). To first order phase - 0.5 = (2/pi) e cos(omega)."""
    from scipy.optimize import brentq
    cmax = np.sqrt(max(0.9**2 - esinw**2, 1e-6))
    g = lambda c: secondary_phase(c, esinw) - phase   # noqa: E731
    try:
        return brentq(g, -0.999 * cmax, 0.999 * cmax, xtol=1e-10)
    except ValueError:   # no root (unphysical combination): first-order value
        return float(np.clip(0.5 * np.pi * (phase - 0.5), -cmax, cmax))


def measure_eclipse_phases(df, guess, min_points=1000, nsig=6.0):
    """Primary and secondary eclipse positions measured from dense photometry
    (TESS), so that the eclipse masks don't depend on e cos(omega) from the RV
    pre-fit (an error of 0.02-0.04 there moves the secondary out of the masks).

    The flux, normalised per sector, is high-passed with a running median of
    ~5 eclipse durations, folded on guess P, t0 and median-binned (bins of
    ~1/8 eclipse duration). Primary = dip within 2 durations of phase 0;
    secondary = deepest dip elsewhere, if deeper than `nsig` x the bin scatter.
    Centres are depth-weighted centroids of the bins around each minimum.
    Returns dict(t0=refined primary time, phase_sec=secondary phase after the
    primary or None, depth_pri, depth_sec), or None if too few points.
    """
    from scipy.ndimage import median_filter
    if len(df) < min_points:
        return None
    P, t0, rsum = guess["P"], guess["t0"], guess["rsum"]
    t = df.time_btjd.to_numpy(float)
    f = df.flux.to_numpy(float).copy()
    secs = df.sector.to_numpy() if "sector" in df else np.zeros(len(df))
    o = np.argsort(t)
    t, f, secs = t[o], f[o], secs[o]
    dph = min(max(rsum, 0.01) / np.pi, 0.2)      # eclipse duration in phase (edge-on, circular)
    cad = np.median(np.diff(t))
    for sec in np.unique(secs):
        m = secs == sec
        f[m] /= np.median(f[m])
        n = int(np.clip(5 * dph * P / cad, 5, m.sum()))
        f[m] /= median_filter(f[m], size=n, mode="nearest")
    ph = ((t - t0) / P + 0.5) % 1 - 0.5           # primary near 0
    nb = int(np.clip(np.ceil(8 / dph), 50, 5000))
    idx = np.minimum(((ph + 0.5) * nb).astype(int), nb - 1)
    centres = (np.arange(nb) + 0.5) / nb - 0.5
    o = np.argsort(idx)
    cuts = np.searchsorted(idx[o], np.arange(1, nb))
    b = np.array([np.median(x) if x.size else np.nan for x in np.split(f[o], cuts)])

    def wrap(x):
        return (x + 0.5) % 1 - 0.5

    def dip(around, halfwidth):
        """centroid phase and depth of the dip within +-halfwidth of `around`"""
        near = (np.abs(wrap(centres - around)) < halfwidth) & np.isfinite(b)
        if not near.any():
            return None, 0.0
        imin = np.flatnonzero(near)[np.nanargmin(b[near])]
        c0 = centres[imin]
        ring = np.abs(wrap(centres - c0))
        base = np.nanmedian(b[(ring > 1.5 * dph) & (ring < 3 * dph)])
        sel = (ring < 0.75 * dph) & np.isfinite(b)
        w = np.clip(base - b[sel], 0, None)
        if w.sum() <= 0:
            return None, 0.0
        return c0 + np.sum(w * wrap(centres[sel] - c0)) / w.sum(), base - b[imin]

    c_pri, d_pri = dip(0.0, 2 * dph)
    if c_pri is None:
        return None
    away = np.abs(wrap(centres - c_pri)) > 2 * dph
    noise = 1.4826 * np.nanmedian(np.abs(b[away] - np.nanmedian(b[away])))
    cand = away & np.isfinite(b)
    c_sec, d_sec = (dip(centres[cand][np.argmin(b[cand])], dph) if cand.any() else (None, 0.0))
    if c_sec is None or d_sec < nsig * noise:
        c_sec = None
    return dict(t0=t0 + c_pri * P, depth_pri=float(d_pri), depth_sec=float(d_sec),
                phase_sec=None if c_sec is None else float((c_sec - c_pri) % 1),
                noise=float(noise))


def eclipse_mask_check(t, p_fit, p_mask, inflate, depth=1e-4):
    """Number of times in `t` at which the model of p_fit is eclipsed (by more
    than `depth`) but which lie outside near_eclipse(t, p_mask, inflate).
    Non-zero means the masks used for detrending/trimming missed (part of) an
    eclipse of the fitted solution."""
    e = p_fit["secosw"] ** 2 + p_fit["sesinw"] ** 2
    w = np.arctan2(p_fit["sesinw"], p_fit["secosw"])
    k = p_fit["k"]
    r1, r2 = p_fit["rsum"] / (1 + k), p_fit["rsum"] * k / (1 + k)
    fl = model.light_curve(np.asarray(t, float), p_fit["P"], p_fit["t0"], e, w,
                           np.arccos(p_fit["cosi"]), r1, r2, 1.0, (0.5, 0.2), (0.5, 0.2))
    return int(np.sum((fl < 1 - depth) & ~near_eclipse(t, p_mask, inflate)))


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


def rv_swap_summary(fitter, p):
    """Number of RV epochs whose Gaia labels look swapped; empty (and nothing
    printed) unless the fit allowed swaps, since otherwise none were used."""
    if fitter.rv is None or not fitter.rv_allow_swaps:
        return {}
    ps = fitter.rv_swap_probability(p)
    print(f"  Gaia RV labels swapped at {np.sum(ps > 0.5)} of {len(ps)} epochs")
    return dict(rv_epochs_swapped=int(np.sum(ps > 0.5)), rv_epochs=int(len(ps)))


def run(fitter, guess, outdir: Path, mcmc: dict, label="", theta_map=None):
    """MAP fit (skipped if theta_map is given), then MCMC (skipped if
    mcmc['nsteps'] == 0), then plots + summary."""
    outdir.mkdir(parents=True, exist_ok=True)
    theta0 = (np.asarray(theta_map, float) if theta_map is not None
              else fitter.optimise(fitter.initial_vector(guess)))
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
    summary.update(rv_swap_summary(fitter, p_med))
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
