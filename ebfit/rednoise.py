"""Time-correlated ("red") noise per photometric data set: the time-averaging
beta method (Pont, Zucchi & Queloz 2006, MNRAS 373, 231; Winn et al. 2008,
ApJ 683, 1076).

For white noise the rms of residuals averaged in bins of n points falls as
1/sqrt(n); correlated noise (spots crossed during eclipse, granulation,
instrumental drifts) makes it fall more slowly. beta is the ratio of the
observed binned rms to the white-noise expectation, evaluated for bin widths
around the eclipse ingress/egress duration (the timescale on which the
radii are measured); the per-point errors of the set are multiplied by beta.

White-noise expectation. Here the residuals are those of the MAP fit, which
includes a polynomial baseline (degree d) per eclipse window multiplying the
eclipse model m0, solved by least squares (fit.EBFitter._baseline). That fit
removes power on the window timescale, so the textbook expectation
sigma_1 / sqrt(n) x sqrt(m / (m - 1)) (Winn et al. 2008, eq. 2; m bins)
would bias beta low. Instead the exact expectation is used: with homoscedastic
white noise of variance s^2 and the window's design matrix X (columns
m0 x^j, j = 0..d), the residuals are (I - H) eps, H = X (X^T X)^-1 X^T, so

    E[r_i^2]          = s^2 (1 - H_ii),
    E[(bin mean)^2]   = s^2 (1/n - a^T (X^T X)^-1 a),   a = mean of X's rows in the bin,

and s^2 is estimated from the same residuals as sum r^2 / sum (1 - H_ii).
For a single constant baseline over one window this reduces to the classic
formula (up to its m/(m-1) sample-variance factor). Then, per bin width,

    beta(dt) = sqrt( sum_bins mean_b^2 / sum_bins E[mean_b^2] ),

using all in-window points (in and out of eclipse), bins never spanning two
windows, and beta = max(1, median over the bin widths). The median, not the
maximum: for white noise the maximum over several widths is biased above 1
by the noise of the estimates (tested in tests/test_rednoise.py), and the
widths are not independent; Winn et al. (2008) average over the widths.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import model

BIN_WIDTH_RANGE = (0.5, 2.0)    # bin widths from 0.5 to 2 x the ingress duration
N_WIDTHS = 8
MIN_BINS_PER_WINDOW = 3         # widest bin: a third of the median window length
MIN_CADENCES = 3                # narrowest bin: three exposures
MIN_BINS_TOTAL = 10             # a width needs at least this many bins in the set


def ingress_duration(fitter, p, n_grid=40000):
    """Mean duration [d] of ingress over the eclipses in one orbit: from first
    contact (projected separation d = r1 + r2) to second contact (d =
    |r1 - r2|) or, for a partial eclipse, to mid-eclipse."""
    e, omega, inc, r1, r2 = fitter.orbit(p)
    P = p["P"]
    t = p["t0"] - 0.25 * P + np.linspace(0.0, P, n_grid, endpoint=False)
    d, _ = model.sky_separation(t, P, p["t0"], e, omega, inc)
    inside = d < r1 + r2
    if not inside.any():
        return float("nan")
    # contiguous eclipse segments on the (periodic) grid
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
    starts, stops = edges[::2], edges[1::2]
    taus = []
    for a, b in zip(starts, stops):
        seg = slice(a, b)
        tt, dd = t[seg], d[seg]
        inner = abs(r1 - r2)
        i2 = np.flatnonzero(dd <= inner)
        j = i2[0] if i2.size else int(np.argmin(dd))
        taus.append(tt[j] - tt[0])
    return float(np.mean(taus))


def _design(fitter, p, s):
    """(window id per in-window point, X per point (n_in, d + 1), residuals per point)."""
    m0 = fitter.eclipse_model(p, s)
    base, _, _ = fitter._baseline(p, s, m0)
    r = s.flux - base * m0
    W = fitter._win[s.name]
    iw = W["iw"]
    X = (m0[iw][:, None] * W["xp"][: W["deg"] + 1].T)
    return W["wid"], X, r[iw], np.asarray(s.t, float)[iw]


def beta_for_set(fitter, p, s, tau, widths=None, verbose=False):
    """Red-noise factor of the windowed set s at the solution p (see module
    doc). tau: ingress duration [d] (bin widths BIN_WIDTH_RANGE x tau unless
    `widths` [d] is given). Returns dict(beta, beta_median, beta_max,
    widths_min, ratios, sigma1, n, n_windows, note)."""
    wid, X, r, t = _design(fitter, p, s)
    nw = int(wid.max()) + 1
    inv, h, groups = [], np.empty(len(r)), []
    for w in range(nw):
        idx = np.flatnonzero(wid == w)
        Xi = X[idx]
        A = np.linalg.pinv(Xi.T @ Xi)
        h[idx] = np.einsum("ij,jk,ik->i", Xi, A, Xi)
        inv.append(A)
        groups.append(idx)
    s2 = float(np.sum(r**2) / np.sum(1 - h))
    lengths = np.array([t[g].max() - t[g].min() for g in groups if g.size > 1])
    cad = float(np.median(np.diff(t)[np.diff(t) > 0])) if len(t) > 1 else 0.0
    note = ""
    if widths is None:
        lo, hi = BIN_WIDTH_RANGE[0] * tau, BIN_WIDTH_RANGE[1] * tau
        cap = float(np.median(lengths)) / MIN_BINS_PER_WINDOW if lengths.size else hi
        floor = MIN_CADENCES * cad
        if hi > cap:
            note += f"widest bins capped at window/{MIN_BINS_PER_WINDOW} ({cap * 1440:.0f} min); "
            hi = cap
        if lo < floor:
            lo = floor
        if hi <= lo:
            note += "bin-width range collapsed to one width; "
            hi = lo
        widths = np.geomspace(lo, hi, N_WIDTHS) if hi > lo else np.array([lo])
    rows = []
    for dt in np.atleast_1d(widths):
        obs, exp, nb = 0.0, 0.0, 0
        for g, A in zip(groups, inv):
            tg, rg, Xg = t[g], r[g], X[g]
            b = np.floor((tg - tg.min()) / dt).astype(int)
            for k in np.unique(b):
                sel = b == k
                n = int(sel.sum())
                if n < 2:
                    continue
                a = Xg[sel].mean(axis=0)
                v = 1.0 / n - float(a @ A @ a)
                if v <= 0:
                    continue
                obs += float(rg[sel].mean()) ** 2
                exp += s2 * v
                nb += 1
        if nb >= MIN_BINS_TOTAL and exp > 0:
            rows.append(dict(width_min=float(dt * 1440), n_bins=nb, ratio=float(np.sqrt(obs / exp))))
    ratios = np.array([x["ratio"] for x in rows])
    if not ratios.size:
        return dict(beta=1.0, beta_median=float("nan"), beta_max=float("nan"), ratios=[],
                    sigma1=float(np.sqrt(s2)), n=int(len(r)), n_windows=nw,
                    note=note + f"fewer than {MIN_BINS_TOTAL} bins at every width: beta = 1")
    med = float(np.median(ratios))
    return dict(beta=float(max(1.0, med)), beta_median=med, beta_max=float(ratios.max()),
                ratios=rows, sigma1=float(np.sqrt(s2)), n=int(len(r)), n_windows=nw,
                tau_min=float(tau * 1440), note=note.rstrip("; "))


def inflate(fitter, theta, betas, sigma_white=None):
    """Fitter whose sets named in `betas` have err = beta x sigma_white and no
    jitter parameter (fit_jitter False; the jitter frozen at its value in
    theta, already inside sigma_white). sigma_white: {set: per-point white
    sigma}; default sqrt(err^2 + jitter^2) at theta. Returns (fitter, start
    dict, sigma_white)."""
    p = fitter.unpack(np.asarray(theta, float))
    sw = dict(sigma_white or {})
    phot = []
    for s in fitter.phot:
        if s.name not in betas:
            phot.append(s)
            continue
        if s.name not in sw:
            if not s.fit_jitter:
                raise ValueError(f"{s.name}: jitter already frozen; pass sigma_white")
            jit = float(np.exp(p[f"lnjit_{s.name}"]))
            sw[s.name] = (np.sqrt(s.err**2 + jit**2), jit)
        sig, jit = sw[s.name]
        phot.append(dataclasses.replace(s, err=betas[s.name] * sig, fit_jitter=False,
                                        beta=float(betas[s.name]), jitter_frozen=jit))
    new = dataclasses.replace(fitter, phot=phot)
    start = {n: p[n] for n in new.names}
    return new, start, sw


def red_noise_refit(fitter, theta, band="TESS", iterations=2, verbose=True):
    """beta per windowed set of `band` at the MAP theta, errors inflated, MAP
    refitted; repeated `iterations` times in all (2: compute, refit,
    recompute, refit), each time relative to the original white sigma.
    Returns (fitter, theta, info) with info['sets'][name] = dict(beta per
    iteration, last details)."""
    sets = [s for s in fitter.phot if s.band == band and s.windowed]
    info = dict(method="time-averaging beta (Pont et al. 2006; Winn et al. 2008), exact white-noise "
                       "expectation through the per-window baseline fit; beta = max(1, median over "
                       f"bin widths {BIN_WIDTH_RANGE[0]}-{BIN_WIDTH_RANGE[1]} x ingress duration)",
                band=band, iterations=[], sets={})
    if not sets:
        info["note"] = f"no windowed {band} sets"
        return fitter, theta, info
    sw = None
    cur_f, cur_th = fitter, np.asarray(theta, float)
    for it in range(iterations):
        p = cur_f.unpack(cur_th)
        tau = ingress_duration(cur_f, p)
        names = {x.name for x in sets}
        res = {s.name: beta_for_set(cur_f, p, s, tau) for s in cur_f.phot if s.name in names}
        betas = {n: d["beta"] for n, d in res.items()}
        info["iterations"].append(dict(tau_min=float(tau * 1440), betas=betas))
        for n, d in res.items():
            row = info["sets"].setdefault(n, dict(beta_iter=[]))
            row["beta_iter"].append(d["beta"])
            row["last"] = d
        if verbose:
            print(f"  red noise, iteration {it + 1}: ingress {tau * 1440:.0f} min; beta "
                  + ", ".join(f"{n} {b:.3f} (median {res[n]['beta_median']:.3f}, max {res[n]['beta_max']:.3f})"
                              for n, b in betas.items()), flush=True)
        cur_f, start, sw = inflate(cur_f, cur_th, betas, sw)
        cur_th = cur_f.optimise(cur_f.initial_vector(start), verbose=False)
    for n in info["sets"]:
        info["sets"][n]["beta"] = info["sets"][n]["beta_iter"][-1]
    return cur_f, cur_th, info
