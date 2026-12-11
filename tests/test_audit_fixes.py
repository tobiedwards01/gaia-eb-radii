"""Coverage for the audit's follow-up items: lsq vs Powell at convergence,
the baseline marginalisation, eclipse windows on eccentric orbits, the LD
grid clamping, the (h1, h2) box, exposure-time smearing, the LD-centre
refresh, eclipse-type warnings and the sector jackknife."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import dblquad, quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import fit, ld, model, pipeline  # noqa: E402

P, T0 = 2.3725, 100.0
R1, R2, INC = 0.085, 0.0823, np.radians(88.83)
LD = ((0.70, 0.78), (0.69, 0.77))
POWER2 = dict(ld_law="power2", ld1=LD[0], ld2=LD[1])
KPRI = dict(K1=(80, 1), K2=(82, 1))


def _guess(**kw):
    g = dict(P=P, t0=T0, secosw=0.0, sesinw=0.0, cosi=np.cos(INC), rsum=R1 + R2, k=R2 / R1,
             K1=80.0, K2=82.0, gamma=0.0, J_TESS=0.9)
    g.update(kw)
    return g


def _tess(starts=(95.0,), days=5.0, cad_min=2.0, noise=1e-3, J=0.9, seed=0, ecc=(0.0, np.pi / 2),
          P_=P, gap=None):
    rng = np.random.default_rng(seed)
    out = []
    for i, st in enumerate(starts):
        t = np.arange(st, st + days, cad_min / 1440)
        if gap is not None:
            t = t[~((t > st + gap[0]) & (t < st + gap[1]))]
        f = model.light_curve(t, P_, T0, ecc[0], ecc[1], INC, R1, R2, J, *LD, law="power2")
        out.append(pd.DataFrame(dict(time_btjd=t, flux=f * (1 + noise * rng.standard_normal(t.size)),
                                     flux_err=noise, band="TESS", sector=10 + i)))
    return pd.concat(out, ignore_index=True)


def _rv_frame(seed=3, n=30, outlier=True, swap=True):
    rng = np.random.default_rng(seed)
    tr = np.sort(rng.uniform(0, 60, n))
    v1, v2 = model.radial_velocities(tr, P, T0, 0.0, np.pi / 2, 80.0, 82.0, 5.0)
    rv1, rv2 = v1 + rng.normal(0, 2, n), v2 + rng.normal(0, 2, n)
    if outlier:
        rv1[4] = v1[4] + 120.0
    if swap:
        rv1[9], rv2[9] = rv2[9], rv1[9]
    return pd.DataFrame(dict(time_btjd=tr, rv1=rv1, rv1_err=2.0, rv2=rv2, rv2_err=2.0))


# ------------------------------------------------------------------ optimiser
def test_lsq_and_powell_converge_to_the_same_map_with_rvs_and_ld_priors():
    """Converged (not one-round) comparison on a fit with epoch RVs (one wild
    RV, one swapped label: the mixture terms and f_out_rv) and per-star
    power-2 LD priors: both optimisers reach the same MAP."""
    rng = np.random.default_rng(3)
    t = np.arange(95.0, 100.0, 4 / 1440)
    fl = model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2, 0.9, *LD, law="power2")
    ph = pd.DataFrame(dict(time_btjd=t, flux=fl * (1 + 1e-3 * rng.standard_normal(t.size)),
                           flux_err=1e-3, band="TESS"))
    ph = ph[pipeline.near_eclipse(t, _guess(), 2.0)]                  # eclipses only: faster Powell
    opts = dict(POWER2, fit_ld="per_star", ld_prior_sigma=(0.02, 0.05))
    f = pipeline.make_fitter({"tess": ph}, _rv_frame(), config, band_options={"TESS": opts})
    assert {"f_out_rv", "lnjit_rv", "h1a_TESS", "h2b_TESS"} <= set(f.names)
    g = _guess(t0=T0 + 2e-4, secosw=0.01, sesinw=-0.01, cosi=0.025, rsum=1.01 * (R1 + R2), k=1.0,
               K1=78.0, K2=84.0, gamma=4.0, J_TESS=0.85, lnjit_rv=0.0, f_out_rv=0.05)
    th0 = f.initial_vector(pipeline.fill_guess(f, g))
    a = f.optimise(th0, verbose=False)
    b = f.optimise(th0, verbose=False, method="powell", max_rounds=20, tol=1e-3)
    assert f.log_prob(a) == pytest.approx(f.log_prob(b), abs=0.05)
    assert f.log_prob(a) >= f.log_prob(b) - 0.01
    pa, pb = f.unpack(a), f.unpack(b)
    ra, rb = f.orbit(pa)[3:], f.orbit(pb)[3:]
    assert ra == pytest.approx(rb, rel=2e-3)
    for n, tol in (("rsum", 1e-5), ("cosi", 1e-4), ("K1", 0.01), ("K2", 0.01), ("gamma", 0.01),
                   ("f_out_rv", 1e-3), ("J_TESS", 2e-3)):
        assert pa[n] == pytest.approx(pb[n], abs=tol), n
    assert f.rv_outlier_probability(pa)[4, 0] > 0.99      # the wild RV
    assert f.rv_swap_probability(pa)[9] > 0.99            # the swapped epoch


# ------------------------------------------------------------------ baselines
def test_baseline_marginalisation_matches_brute_force_integration():
    """-1/2 log det of the normal matrices is the exact Gaussian integral over
    the baseline coefficients (flat priors): compare with numerical
    integration over (c0, c1) of a degree-1 window and the out-of-window
    constant on a tiny data set."""
    rng = np.random.default_rng(5)
    t = np.r_[np.linspace(T0 - 0.12, T0 + 0.12, 14), np.linspace(T0 + 0.6, T0 + 0.7, 5)]
    win = np.r_[np.zeros(14, int), -np.ones(5, int)]
    xwin = np.where(win >= 0, (t - T0) / 0.12, 0.0)
    flux = model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2, 0.9, *LD, law="power2")
    flux = flux * (1.01 + 0.004 * xwin) + 2e-3 * rng.standard_normal(t.size)
    s = fit.PhotSet("w", "TESS", t, flux, np.full(t.size, 2e-3), win, xwin)
    kw = dict(phot=[s], rv=None, bands={"TESS": fit.BandSettings(**POWER2, baseline_deg=1)},
              gaussian_priors=KPRI)
    fm, fp = fit.EBFitter(**kw, marginalise_baselines=True), fit.EBFitter(**kw)
    p = pipeline.fill_guess(fm, _guess())
    p["lnjit_w"] = np.log(1e-3)
    var = s.err**2 + np.exp(2 * p["lnjit_w"])
    m0 = fm.eclipse_model(p, s)
    lnorm = -0.5 * np.sum(np.log(2 * np.pi * var))
    iw, io = win >= 0, win < 0

    def chi2_w(c0, c1):
        return np.sum((flux[iw] - (c0 + c1 * xwin[iw]) * m0[iw]) ** 2 / var[iw])

    def chi2_o(b):
        return np.sum((flux[io] - b * m0[io]) ** 2 / var[io])

    base, _, _ = fp._baseline(p, s, m0)
    c1h = (base[iw][-1] - base[iw][0]) / (xwin[iw][-1] - xwin[iw][0])
    c0h = base[iw][0] - c1h * xwin[iw][0]
    bh = base[io][0]
    cw, co = chi2_w(c0h, c1h), chi2_o(bh)
    Iw = dblquad(lambda c1, c0: np.exp(-0.5 * (chi2_w(c0, c1) - cw)),
                 c0h - 0.02, c0h + 0.02, c1h - 0.04, c1h + 0.04, epsabs=0, epsrel=1e-9)[0]
    Io = quad(lambda b: np.exp(-0.5 * (chi2_o(b) - co)), bh - 0.02, bh + 0.02,
              epsabs=0, epsrel=1e-11, points=[bh])[0]
    brute = lnorm - 0.5 * (cw + co) + np.log(Iw) + np.log(Io)
    # 3 coefficients: the Gaussian integral is (2 pi)^(3/2) det^-1/2 exp(-chi2_min / 2)
    assert fm.set_log_likelihood(p, s) + 1.5 * np.log(2 * np.pi) == pytest.approx(brute, abs=1e-6)
    # the profiled likelihood has no log-det term at all
    assert fp.set_log_likelihood(p, s) == pytest.approx(lnorm - 0.5 * (cw + co), abs=1e-9)


# ------------------------------------------------------------------ windows
def test_eclipse_window_sets_eccentric_orbit_with_gap():
    e, w = 0.2, np.radians(40.0)
    P_ = 3.1
    gap = (8.08, 8.4)          # cuts the primary at BTJD 103.1 from just before mid-eclipse
    raw = _tess(starts=(95.0,), days=20.0, noise=2e-4, ecc=(e, w), P_=P_, gap=gap)
    g = _guess(P=P_, secosw=np.sqrt(e) * np.cos(w), sesinw=np.sqrt(e) * np.sin(w))
    sets, dropped = pipeline.eclipse_window_sets(raw, g, verbose=False)
    (name, s), = sets.items()
    assert np.all(s.win >= 0) and np.all(np.abs(s.xwin) <= 1 + 1e-12)
    # every eclipse event in the data, with its type, from the model
    t = raw.time_btjd.to_numpy()
    l1, l2 = model.eclipse_losses(t, P_, T0, e, w, INC, R1, R2, *LD, law="power2")
    ph_sec = pipeline.secondary_phase(np.sqrt(e) * g["secosw"], np.sqrt(e) * g["sesinw"])
    assert abs(ph_sec - 0.5) > 0.05                                      # really eccentric
    n_pri = np.unique(np.round((t[l1 > 0] - T0) / P_)).size
    n_sec = np.unique(np.round((t[l2 > 0] - T0) / P_ - ph_sec)).size
    counts = pipeline.window_type_counts(sets)[name]
    assert len(dropped) == 1
    sec, kind, tc, nl, nr = dropped[0]
    assert gap[0] - 0.3 < tc - 95.0 < gap[1] + 0.3 and min(nl, nr) < 10
    exp = dict(primary=n_pri - (kind == "primary"), secondary=n_sec - (kind == "secondary"))
    assert counts == exp and counts["primary"] >= 5 and counts["secondary"] >= 5
    lw1, lw2 = model.eclipse_losses(s.time_btjd.to_numpy(), P_, T0, e, w, INC, R1, R2, *LD, law="power2")
    widths = {0: [], 1: []}
    for k in np.unique(s.win):
        m = (s.win == k).to_numpy()
        kind_k = int(s.wkind[m].iloc[0])
        assert np.all(s.wkind[m] == kind_k)
        lo = lw1 if kind_k == 0 else lw2
        assert lo[m].max() > 0.1 and (lw2 if kind_k == 0 else lw1)[m].max() == 0   # right star eclipsed
        x = s.xwin[m].to_numpy()
        assert x.min() < -0.9 and x.max() > 0.9                       # both sides covered
        assert abs(x[np.argmax(lo[m])]) < 0.1                         # centred on the eclipse
        widths[kind_k].append(np.ptp(s.time_btjd[m]))
    # eccentric: the two eclipses last differently long, and so do their windows
    assert abs(np.median(widths[0]) / np.median(widths[1]) - 1) > 0.05
    assert not np.any(np.abs(s.time_btjd - tc) < 0.1)                 # the cut eclipse is gone


def test_missing_eclipse_type_is_counted_and_warned(capsys):
    raw = _tess(starts=(95.0, 495.0), days=5.0)
    short = raw[(raw.sector == 10) | (raw.time_btjd < 497.0)]   # sector 11: one primary only
                                                                # (its secondary at 495.02 is cut)
    sets, _ = pipeline.eclipse_window_sets(short, _guess(), verbose=False)
    counts = pipeline.window_type_counts(sets)
    assert counts["tess_s11"] == dict(primary=1, secondary=0)
    assert counts["tess_s10"]["primary"] >= 2 and counts["tess_s10"]["secondary"] >= 2
    one = pipeline.warn_missing_eclipse_types(counts, j_per_set=True, l3_per_set=True)
    out = capsys.readouterr().out
    assert one == ["tess_s11"] and "WARNING: tess_s11 has only primary" in out
    assert "l3_tess_s11" in out and "prior" in out and "tess_s10" not in out
    pipeline.warn_missing_eclipse_types(counts, l3_per_set=False)
    assert "l3_" not in capsys.readouterr().out


# ------------------------------------------------------------------ LD tables
def test_ld_grid_clamping_at_edges_and_holes():
    with pytest.raises(ValueError):                                    # strict by default
        ld.power2_coefficients("TESS", 2000, 5.0)
    c, a, info = ld.power2_lookup("TESS", 2000, 5.0)                   # below the grid
    assert info["clamped"] and "2300" in info["notes"][0]
    assert (c, a) == pytest.approx(ld.power2_coefficients("TESS", 2300, 5.0))
    c, a, info = ld.power2_lookup("TESS", 3100, 6.4)                   # logg above the grid
    assert info["clamped"] and info["logg_used"] == 6.0
    assert (c, a) == pytest.approx(ld.power2_coefficients("TESS", 3100, 6.0))
    c, a, info = ld.power2_lookup("TESS", 13000, -0.5)                 # both
    assert info["clamped"] and len(info["notes"]) == 2
    # hole at the end of a row: PHOENIX logg 1.0 stops at 8200 K
    c, a, info = ld.power2_lookup("TESS", 9000, 1.0)
    assert info["clamped"] and info["teff_used"] == {"1": 8200.0}
    assert (c, a) == pytest.approx(ld.power2_coefficients("TESS", 8200, 1.0))
    with pytest.raises(ValueError):
        ld.power2_coefficients("TESS", 9000, 1.0)
    # ATLAS starts at 3500 K: an M dwarf is clamped there, with a warning
    c, a, info = ld.power2_lookup("G", 3200, 5.0, "ATLAS")
    assert info["clamped"] and (c, a) == pytest.approx(ld.power2_coefficients("G", 3500, 5.0, "ATLAS"))
    # interior hole (PHOENIX logg 5.0 has no 3000 K model): interpolated across, not clamped
    c, a, info = ld.power2_lookup("TESS", 3000, 5.0)
    assert not info["clamped"] and "hole" in info["notes"][0]
    h = ld.power2_to_h(c, a)
    h_lo = ld.power2_to_h(*ld.power2_coefficients("TESS", 2900, 5.0))
    h_hi = ld.power2_to_h(*ld.power2_coefficients("TESS", 3100, 5.0))
    assert h == pytest.approx(0.5 * (np.array(h_lo) + np.array(h_hi)))
    # inside the grid nothing changes
    _, _, info = ld.power2_lookup("TESS", 3150, 4.93)
    assert not info["clamped"]


def test_ld_prior_centres_clamp_instead_of_failing(capsys):
    g = _guess(rsum=0.012, K1=30.0, K2=31.0)      # tiny radii: log g above the grid, Teff below
    coeffs, info = pipeline.ld_prior_centres(g, ["TESS"], 2100.0)
    assert info["clamped"] and info["logg1"] > 6.0 and info["notes"]
    assert "WARNING" in capsys.readouterr().out
    assert coeffs["TESS"][0] == pytest.approx(ld.power2_coefficients("TESS", 2300, 6.0), abs=0.02)


def test_h_box_maps_to_valid_power2_laws():
    h1, h2 = np.meshgrid(np.linspace(1e-3, 1 - 1e-3, 60), np.linspace(1e-3, fit.H2_MAX - 1e-3, 60))
    c, a = ld.h_to_power2(h1, h2)
    assert np.all(c > 0) and np.all(a > 0) and np.all(np.isfinite(c * a))
    assert np.allclose(ld.power2_to_h(c, a), (h1, h2))
    # every tabulated law lies inside the box, including the c > 1 (h2 > h1) cool ones
    tab = ld.load_table()
    th1, th2 = ld.power2_to_h(tab.c.to_numpy(), tab.alpha.to_numpy())
    assert np.all((th1 > 0) & (th1 < 1) & (th2 > 0) & (th2 < fit.H2_MAX))
    assert np.any((th2 > th1) & (tab.teff < 3250))
    # the fitter: box limits and the explicit validity check
    raw = _tess(days=3.0)
    f = pipeline.make_fitter({"tess": raw}, None, config, priors=KPRI,
                             band_options={"TESS": dict(POWER2, fit_ld="per_star")})
    p = pipeline.fill_guess(f, _guess())
    lo, hi = f.param_bounds()
    assert hi[f.idx["h2a_TESS"]] == fit.H2_MAX and hi[f.idx["h1a_TESS"]] == 1.0
    q = dict(p, h1a_TESS=0.55, h2a_TESS=0.80)                         # h2 > h1: c > 1, allowed
    assert ld.h_to_power2(0.55, 0.80)[0] > 1 and np.isfinite(f.log_prior(q))
    for bad in (dict(h2a_TESS=1.55), dict(h1a_TESS=1.0), dict(h2b_TESS=0.0), dict(h1b_TESS=-0.1)):
        assert f.log_prior(dict(p, **bad)) == -np.inf
    assert fit.power2_valid(0.7, 0.6) and not fit.power2_valid(0.7, -0.1)
    assert not fit.power2_valid(-0.1, 0.5) and not fit.power2_valid(np.nan, 0.5)
    sp = dict(POWER2, fit_ld="shared")
    fs = pipeline.make_fitter({"tess": raw}, None, config, priors=KPRI, band_options={"TESS": sp})
    ps = pipeline.fill_guess(fs, _guess())
    assert np.isfinite(fs.log_prior(dict(ps, h2_TESS=1.2))) and fs.log_prior(dict(ps, h2_TESS=1.6)) == -np.inf


def test_ld_centres_refreshed_from_the_map_solution(capsys):
    raw = _tess(days=3.0)
    centres, _ = pipeline.ld_prior_centres(_guess(), ["TESS"], 3300.0)
    off = tuple(ld.power2_coefficients("TESS", 3300, 4.0) for _ in range(2))   # wrong log g
    opts = dict(ld_law="power2", ld1=off[0], ld2=off[1], fit_ld="per_star", ld_prior_sigma=(0.02, 0.05))
    f = pipeline.make_fitter({"tess": raw}, None, config, priors=KPRI, band_options={"TESS": opts})
    p = pipeline.fill_guess(f, _guess())
    upd, shifts, info = pipeline.refresh_ld_centres(f, p, 3300.0, (0.02, 0.05))
    assert upd and max(abs(x) for _, d1, d2 in shifts["TESS"] for x in (d1, d2)) > 0.25
    assert f.bands["TESS"].ld1 == pytest.approx(centres["TESS"][0])
    assert f.bands["TESS"].ld2 == pytest.approx(centres["TESS"][1])
    assert "updating" in capsys.readouterr().out
    # the prior is now centred on the new values
    q = dict(p)
    q["h1a_TESS"], q["h2a_TESS"] = ld.power2_to_h(*centres["TESS"][0])
    assert dict((n, r) for r, n in f.prior_terms(q))["h1a_TESS"] == pytest.approx(0, abs=1e-12)
    upd2, _, _ = pipeline.refresh_ld_centres(f, p, 3300.0, (0.02, 0.05))
    assert not upd2 and "kept" in capsys.readouterr().out
    s = pipeline.ld_summary(f, q)["TESS"]
    assert s["fitted"] == "per_star" and {"c", "alpha", "h1", "h2", "table_h1"} <= set(s["star1"])
    assert s["star1"]["h1"] == pytest.approx(s["star1"]["table_h1"])


# ------------------------------------------------------------------ exposure time
def test_supersample_factor_and_exposure_times():
    assert pipeline.supersample_factor(120.0, config) == 5
    assert pipeline.supersample_factor(20.0, config) == 1
    assert pipeline.supersample_factor(0.0, config) == 1
    assert pipeline.supersample_factor(200.0, config) == 9
    assert pipeline.supersample_factor(1800.0, config) == 75
    assert pipeline.supersample_factor(30.0, config) == 2
    raw = pd.concat([_tess(starts=(95.0,), days=1.0, cad_min=2.0),
                     _tess(starts=(495.0,), days=1.0, cad_min=20 / 60).assign(sector=11)])
    df = pipeline.add_exposure_times(raw)
    assert df.exptime_s[df.sector == 10].to_numpy() == pytest.approx(120.0)
    assert df.exptime_s[df.sector == 11].to_numpy() == pytest.approx(20.0)
    f = pipeline.make_fitter(pipeline.split_sectors(df), None, config, priors=KPRI)
    assert [(s.nsub, round(86400 * s.texp)) for s in f.phot] == [(5, 120), (1, 20)]
    g = pipeline.make_fitter({"gaia_G": raw.assign(band="G")}, None, config, priors=KPRI)
    assert g.phot[0].nsub == 1 and g.phot[0].texp == 0.0              # no exposure column: unsmeared


def test_phase_grid_smearing_matches_direct_supersampling():
    t = np.arange(95.0, 120.0, 2 / 1440)
    for e, w in ((0.0, np.pi / 2), (0.3, 0.7)):
        args = (P, T0, e, w, INC, R1, R2, *LD)
        a = model.eclipse_losses_integrated(t, 120 / 86400, 5, *args, law="power2", grid_dt=0)
        b = model.eclipse_losses_integrated(t, 120 / 86400, 5, *args, law="power2")
        assert np.max(np.abs(np.subtract(a, b))) < 2e-7
        # supersampling only near eclipse is exact: a point is skipped (loss exactly 0)
        # only if no part of its exposure is eclipsed, and every point with some
        # eclipsed part of its exposure gets a non-zero loss
        h = 0.5 * 120 / 86400
        lo, mid, hi = (np.add(*model.eclipse_losses(t + dt, *args, law="power2"))
                       for dt in (-h, 0.0, h))
        a_tot = np.add(*a)
        clear = (lo == 0) & (mid == 0) & (hi == 0)    # eclipses last far longer than 2 min
        assert clear.any() and (~clear).any()
        assert np.all(a_tot[clear] == 0)
        assert np.all(a_tot[mid > 0] > 0)


def test_exposure_smearing_recovered_without_bias():
    """2-min data smeared over the exposure (simulated with 51 sub-samples),
    deep near-total eclipses with short ingress (CM Dra-like): fitted with
    the exposure-averaged model (5 sub-samples) the radii are unbiased;
    with the instantaneous model they come out ~+0.04% too large."""
    Pc, r1, r2, inc = 1.268, 0.0665, 0.0634, np.radians(89.5)
    ldc = ((0.9, 0.45), (0.9, 0.45))
    cad = 120 / 86400
    rng = np.random.default_rng(0)
    parts = []
    for i in range(2):
        t = np.arange(95.0 + 400 * i, 100.0 + 400 * i, cad)
        l1, l2 = model.eclipse_losses_integrated(t, cad, 51, Pc, T0, 0.0, np.pi / 2, inc, r1, r2, *ldc,
                                                 law="power2", grid_dt=0)
        f = model.combine_flux(l1, l2, r2 / r1, 0.95) * (1 + 1e-5 * rng.standard_normal(t.size))
        parts.append(pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=1e-5, band="TESS", sector=10 + i)))
    raw = pd.concat(parts, ignore_index=True)
    g = _guess(P=Pc, cosi=np.cos(inc), rsum=r1 + r2, k=r2 / r1, J_TESS=0.95)
    res = {}
    for smear in (True, False):
        df = pipeline.add_exposure_times(raw) if smear else raw
        sets, _ = pipeline.eclipse_window_sets(df, g, verbose=False)
        f = pipeline.make_fitter(sets, None, config, priors=KPRI,
                                 band_options={"TESS": dict(ld_law="power2", ld1=ldc[0], ld2=ldc[1])})
        assert all(s.nsub == (5 if smear else 1) for s in f.phot)
        p = f.unpack(f.optimise(f.initial_vector(pipeline.fill_guess(f, g)), verbose=False))
        res[smear] = np.array(f.orbit(p)[3:]) / (r1, r2) - 1
    assert np.all(np.abs(res[True]) < 6e-5)
    assert np.all(res[False] > 2.5e-4)


# ------------------------------------------------------------------ jackknife
def test_sector_groups_by_season_or_equal():
    times = {s: (100.0 + 27 * s, 125.0 + 27 * s) for s in (16, 19, 22, 23, 24)}
    times.update({s: (1500.0 + 27 * (s - 49), 1525.0 + 27 * (s - 49)) for s in (49, 50, 51, 52)})
    times.update({s: (2400.0 + 27 * (s - 76), 2425.0 + 27 * (s - 76)) for s in (76, 77, 78)})
    groups, rule = pipeline.sector_groups(times)
    assert groups == [[16, 19, 22, 23, 24], [49, 50, 51, 52], [76, 77, 78]] and "season" in rule
    groups, rule = pipeline.sector_groups(times, n_groups=4)
    assert len(groups) == 4 and sum(groups, []) == sorted(times) and "4 contiguous" in rule
    one_season = {s: (27.0 * s, 27.0 * s + 25) for s in range(10, 16)}
    groups, _ = pipeline.sector_groups(one_season)                      # 1 season -> 4 equal groups
    assert [len(x) for x in groups] == [2, 2, 1, 1]
    assert len(pipeline.sector_groups({1: (0, 1), 2: (500, 501)})[0]) == 2   # never more than sectors


def test_jackknife_statistics():
    """Delete-one-group jackknife: var = (G-1)/G sum (x_-g - mean)^2, bias =
    mean - full, Student-t factor and the uncertainty of the error."""
    x = [1.0, 2.0, 3.0, 4.0]
    st = pipeline.jackknife_statistics(x, full=2.0)
    assert st["err_jackknife"] == pytest.approx(np.sqrt(3 / 4 * 5.0))
    assert st["mean_minus_full"] == pytest.approx(0.5) and st["full"] == 2.0
    assert st["bias_jk"] == pytest.approx(3 * 0.5) and "bias" not in st   # (G - 1)(mean - full)
    assert st["err_rel_uncertainty"] == pytest.approx(1 / np.sqrt(6))
    assert st["t68"] == pytest.approx(1.1969, abs=1e-3)               # t(0.8413, 3 dof)
    assert st["err68"] == pytest.approx(st["t68"] * st["err_jackknife"])
    assert pipeline.jackknife_statistics([1.0, 2.0, 3.0])["t68"] == pytest.approx(1.3213, abs=1e-3)
    # the delete-one replicates of a mean reproduce the standard error of the mean
    rng = np.random.default_rng(1)
    y = rng.normal(size=6)
    reps = [np.delete(y, g).mean() for g in range(6)]
    assert pipeline.jackknife_statistics(reps)["err_jackknife"] == pytest.approx(
        np.std(y, ddof=1) / np.sqrt(6))
    assert np.isnan(pipeline.jackknife_statistics([1.0])["err_jackknife"])


def test_jackknife_fit_on_synthetic_sectors(tmp_path):
    raw = _tess(starts=(95.0, 495.0, 895.0, 1295.0), days=4.0, noise=1e-3, seed=4)
    sets, _ = pipeline.eclipse_window_sets(raw, _guess(), verbose=False)
    f = pipeline.make_fitter(sets, _rv_frame(swap=False), config,
                             band_options={"TESS": dict(POWER2, j_per_set=True)})
    g = pipeline.fill_guess(f, {**_guess(), "lnjit_rv": 0.6, "f_out_rv": 0.03})
    th = f.optimise(f.initial_vector(g), verbose=False)
    times = {pipeline.set_sector(s.name): (s.t.min(), s.t.max()) for s in f.phot}
    groups, _ = pipeline.sector_groups(times, n_groups=4)
    res = pipeline.jackknife_fit(f, th, groups, verbose=False, per_group=True)
    assert len(res["groups"]) == 4
    assert all(len(r["sets"]) == 1 and r["sets"][0] not in [] for r in res["groups"])
    r1s = np.array([r["values"]["r1"] for r in res["groups"]])        # each without one sector
    assert np.all(np.abs(r1s / R1 - 1) < 0.01)
    st = res["stats"]["r1"]
    G = 4
    assert st["err_jackknife"] == pytest.approx(np.sqrt((G - 1) / G * np.sum((r1s - r1s.mean()) ** 2)))
    assert st["mean_minus_full"] == pytest.approx(r1s.mean() - res["full"]["r1"])
    assert st["bias_jk"] == pytest.approx((G - 1) * (r1s.mean() - res["full"]["r1"]))
    # leave-one-out replicates scatter ~(G-1) times less than single groups; the
    # jackknife error is close to the naive sd(alone)/sqrt(G)
    assert st["err_jackknife"] == pytest.approx(st["sd_groups_alone"] / 2, rel=0.5)
    assert set(res["stats"]) == set(pipeline.JACKKNIFE_KEYS) | {"a", "dm_TESS"}
    assert res["full"]["r1"] == pytest.approx(f.orbit(f.unpack(th))[3])
    # the subset fitter keeps the settings: one set left -> J_TESS from that set's J
    sub = pipeline.subset_fitter(f, ["tess_s11"])
    assert "J_TESS" in sub.names and sub.rv is f.rv and sub.bands["TESS"].ld1 == LD[0]
    assert pipeline.subset_start(sub, f.unpack(th))["J_TESS"] == pytest.approx(f.unpack(th)["J_tess_s11"])
    # radii: jackknife (light curve) and MCMC (scale) errors in quadrature; masses from the MCMC
    assert pipeline.combine_radius_errors(res["stats"], tmp_path / "none.npz") is None
    rng = np.random.default_rng(2)
    n = 4000
    a = rng.normal(10.0, 0.05, n)
    r1, r2 = rng.normal(R1, 1e-5, n), rng.normal(R2, 1e-5, n)
    np.savez(tmp_path / "chain.npz", derived_a=a, derived_r1=r1, derived_r2=r2, derived_R1=r1 * a,
             derived_R2=r2 * a, derived_M1=rng.normal(0.8, 0.01, n), derived_M2=rng.normal(0.7, 0.01, n))
    c = pipeline.combine_radius_errors(res["stats"], tmp_path / "chain.npz")
    sjk = max(res["stats"]["r1"]["err_jackknife"], 1e-5)   # light-curve part: max(jackknife, MCMC)
    assert c["R1"]["sigma"] == pytest.approx(np.hypot(c["a"] * sjk, R1 * 0.05), rel=0.05)
    assert c["R1"]["sigma_68"] > c["R1"]["sigma"]
    assert c["M2"]["sigma"] == pytest.approx(0.01, rel=0.1)


def test_jackknife_without_gaia_phot_refits_the_reference():
    raw = _tess(starts=(95.0, 495.0, 895.0), days=3.0, noise=1e-3, seed=7)
    sets, _ = pipeline.eclipse_window_sets(raw, _guess(), verbose=False)
    t = np.linspace(90, 1300, 150)
    gaia = pd.DataFrame(dict(time_btjd=t, flux=model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2,
                                                                 0.9, *LD, law="power2"),
                             flux_err=3e-3, band="G"))
    frames = dict(sets, gaia_G=gaia)
    f = pipeline.make_fitter(frames, _rv_frame(swap=False), config,
                             band_options={"TESS": dict(POWER2, j_per_set=True), "G": POWER2})
    g = pipeline.fill_guess(f, {**_guess(), "J_G": 0.9, "lnjit_rv": 0.6, "f_out_rv": 0.03})
    th = f.optimise(f.initial_vector(g), verbose=False)
    groups = [[10], [11], [12]]
    with_g = pipeline.jackknife_fit(f, th, groups, verbose=False)
    assert all("gaia_G" not in r["sets"] for r in with_g["groups"])   # never a jackknife group
    assert with_g["full"]["r1"] == pytest.approx(f.orbit(f.unpack(th))[3])
    without = pipeline.jackknife_fit(f, th, groups, keep_other_phot=False, verbose=False)
    assert without["stats"]["r1"]["n_groups"] == 3
    assert abs(without["full"]["r1"] / R1 - 1) < 0.01


# ------------------------------------------------------------------ LD sanity / I(0) limit
def _ld_fitter(**extra):
    raw = _tess(days=3.0)
    opts = dict(POWER2, fit_ld="per_star", ld_prior_sigma=(0.02, 0.05), **extra)
    f = pipeline.make_fitter({"tess": raw}, None, config, priors=KPRI, band_options={"TESS": opts})
    return f, pipeline.fill_guess(f, _guess())


def test_ld_summary_flags_runaway_limb_darkening(capsys):
    f, p = _ld_fitter()
    s = pipeline.ld_summary(f, p)["TESS"]                  # at the table values: no warnings
    assert s["warnings"] == [] and s["star1"]["h1_sigma"] == pytest.approx(0, abs=1e-9)
    assert s["star1"]["I0"] == pytest.approx(s["star1"]["table_I0"])
    h1, h2 = ld.power2_to_h(*LD[0])
    q = dict(p, h2a_TESS=h2 + 0.2)                         # +4 sigma in h2
    s = pipeline.ld_summary(f, q)["TESS"]
    out = capsys.readouterr().out
    assert s["star1"]["h2_sigma"] == pytest.approx(4.0)
    assert len(s["warnings"]) == 1 and "h2" in s["warnings"][0] and "WARNING" in out
    q = dict(p, h1a_TESS=0.60, h2a_TESS=0.66)              # I(0) = -0.06 < -0.05
    s = pipeline.ld_summary(f, q, verbose=False)["TESS"]
    assert any("I(0)" in w for w in s["warnings"]) and s["star1"]["I0"] == pytest.approx(-0.06)
    fx = pipeline.make_fitter({"tess": _tess(days=3.0)}, None, config, priors=KPRI,
                              band_options={"TESS": POWER2})
    assert pipeline.ld_summary(fx, pipeline.fill_guess(fx, _guess()))["TESS"]["warnings"] == []


def test_ld_i0_limit_is_a_one_sided_wall():
    f, p = _ld_fitter(ld_i0_min=-0.05)
    g, _ = _ld_fitter()
    n_terms = len(g.prior_terms(p))
    assert len(f.prior_terms(p)) == n_terms + 2            # one term per star, always present
    inside = dict(p, h1a_TESS=0.70, h2a_TESS=0.74)         # I(0) = -0.04: no penalty
    assert f.log_prior(inside) == pytest.approx(g.log_prior(inside))
    out = dict(p, h1a_TESS=0.70, h2a_TESS=0.76)            # I(0) = -0.06: 0.01 below the wall
    pen = (0.01 / fit.LD_I0_WALL) ** 2 / 2
    assert g.log_prior(out) - f.log_prior(out) == pytest.approx(pen, rel=1e-6)
    # a fit pushed towards I(0) << 0 (prior centre there) stops at the wall
    f2, _ = _ld_fitter(ld_i0_min=-0.05)
    f2.bands["TESS"].ld1 = ld.h_to_power2(0.6, 0.9)        # I(0) = -0.3 table value
    th = f2.optimise(f2.initial_vector(pipeline.fill_guess(f2, _guess())), verbose=False)
    q = f2.unpack(th)
    assert q["h1a_TESS"] - q["h2a_TESS"] > -0.05 - 3 * fit.LD_I0_WALL


# ------------------------------------------------------------------ cadence-adaptive windows
def test_min_side_adapts_to_long_cadence(capsys):
    g = _guess()
    fast = _tess(starts=(95.0,), days=12.0, cad_min=2.0)
    s_fast, d_fast = pipeline.eclipse_window_sets(fast, g, verbose=False)
    s_fix, d_fix = pipeline.eclipse_window_sets(fast, g, min_side=10, verbose=False)
    assert pipeline.window_type_counts(s_fast) == pipeline.window_type_counts(s_fix)
    ffi = _tess(starts=(95.0,), days=12.0, cad_min=30.0)
    s_old, _ = pipeline.eclipse_window_sets(ffi, g, min_side=10, verbose=False)
    assert s_old == {}                                     # the fixed rule dropped everything
    s_new, dropped = pipeline.eclipse_window_sets(ffi, g)
    c = pipeline.window_type_counts(s_new)["tess_s10"]
    assert c["primary"] >= 4 and c["secondary"] >= 4 and not dropped
    assert "WARNING" not in capsys.readouterr().out        # 3 points per wing here
    pipeline.eclipse_window_sets(_tess(starts=(95.0,), days=12.0, cad_min=60.0), g)
    assert "WARNING" in capsys.readouterr().out            # 1-2 points per wing: warned
    # a gap that removes one wing still drops that eclipse at any cadence
    gapped = ffi[~((ffi.time_btjd > T0 + 0.005) & (ffi.time_btjd < T0 + 0.3))]
    _, dropped = pipeline.eclipse_window_sets(gapped, g, verbose=False)
    assert len(dropped) == 1 and dropped[0][1] == "primary"


# ------------------------------------------------------------------ headers: exposure, crowding
def test_exposure_from_header_and_attach():
    from ebfit import tess_io
    assert tess_io.exposure_from_header({"TIMEDEL": 120 / 86400}) == pytest.approx(120.0)
    assert tess_io.exposure_from_header({"FRAMETIM": 2.0, "NUM_FRM": 900}) == pytest.approx(1800.0)
    assert np.isnan(tess_io.exposure_from_header({}))
    raw = pd.concat([_tess(starts=(95.0,), days=1.0, cad_min=2.0),
                     _tess(starts=(495.0,), days=1.0, cad_min=10.0).assign(sector=11),
                     _tess(starts=(895.0,), days=1.0, cad_min=2.0).assign(sector=12)])
    hdr = pd.DataFrame(dict(sector=[10, 10, 11], exptime_s=[20.0, 120.0, 600.0],
                            crowdsap=[0.6, 0.61, 0.95], flfrcsap=[0.8, 0.8, 0.9], file=list("abc")))
    df = pipeline.attach_sector_headers(raw, hdr)
    s10, s11, s12 = (df[df.sector == k] for k in (10, 11, 12))
    assert np.all(s10.exptime_s == 120.0) and np.all(s10.crowdsap == 0.61)   # the matching cadence
    assert np.all(s11.exptime_s == 600.0) and np.all(np.isnan(s12.exptime_s))
    df = pipeline.add_exposure_times(df)                   # header values kept, the gap filled
    assert np.all(df[df.sector == 12].exptime_s.round(3) == 120.0)
    assert np.all(df[df.sector == 11].exptime_s == 600.0)
    # a header exposure differing from the time step wins (e.g. a sector with dropped cadences)
    odd = raw[raw.sector == 10].assign(exptime_s=200.0)
    assert np.all(pipeline.add_exposure_times(odd).exptime_s == 200.0)


def test_crowding_summary_warns_for_crowded_targets(capsys):
    raw = _tess(starts=(95.0, 495.0), days=1.0)
    assert pipeline.crowding_summary(raw) == {}
    df = raw.assign(crowdsap=np.where(raw.sector == 10, 0.97, 0.56), flfrcsap=0.8)
    c = pipeline.crowding_summary(df)
    assert c[10]["crowdsap"] == pytest.approx(0.97) and c[11]["crowdsap"] == pytest.approx(0.56)
    assert c[10]["l3_if_no_contaminant"] == pytest.approx(-0.03)
    # PDCSAP model: aperture flux = binary + true contaminant C; SPOC subtracts (1 - c)
    # of it. The l3 seen in the normalised PDCSAP flux maps back to C
    for C_true, crowd in ((0.0, 0.97), (0.40, 0.56), (0.10, 0.85)):
        T, A = 1 - C_true, 1.0
        l3 = (A - T - (1 - crowd) * A) / T
        assert pipeline.contamination_fraction(crowd, l3) == pytest.approx(C_true)
    assert pipeline.contamination_fraction(0.97, -0.03) == pytest.approx(0.0)
    out = capsys.readouterr().out
    assert "WARNING: crowded" in out and "--fit-l3" in out
    pipeline.crowding_summary(df.assign(crowdsap=0.97))
    assert "WARNING" not in capsys.readouterr().out


# ------------------------------------------------------------------ audit round 3
def _driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_system", Path(__file__).resolve().parents[1] / "scripts" / "04_fit_system.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_default_free_tess_l3_and_flag_without_bands_gives_none():
    ap = _driver().make_parser()
    assert ap.parse_args(["--id", "1"]).fit_l3 == ["TESS"]
    assert ap.parse_args(["--id", "1", "--fit-l3"]).fit_l3 == []
    assert ap.parse_args(["--id", "1"]).no_systematics is False
    assert ap.parse_args(["--id", "1", "--no-systematics"]).no_systematics is True


def test_crowded_target_turns_on_per_set_l3():
    drv = _driver()
    crowded = {10: dict(crowdsap=0.97), 11: dict(crowdsap=0.80)}
    assert "TESS" in drv.default_l3_per_set(crowded)
    assert "TESS" not in drv.default_l3_per_set({10: dict(crowdsap=0.97), 11: dict(crowdsap=0.95)})
    assert "TESS" not in drv.default_l3_per_set({})


def _crowded_fitter(c10=0.535, c11=float("nan")):
    raw = _tess(starts=(95.0, 495.0), days=3.0, noise=1e-3)
    raw = raw.assign(crowdsap=np.where(raw.sector == 10, c10, c11))
    sets, _ = pipeline.eclipse_window_sets(raw, _guess(), verbose=False)
    sets = {k: v.assign(crowdsap=raw.crowdsap[v.index]) for k, v in sets.items()}
    f = pipeline.make_fitter(sets, None, config, priors=KPRI,
                             fit_l3=["TESS"], band_options={"TESS": dict(POWER2, l3_per_set=True)})
    return f, pipeline.fill_guess(f, _guess())


def test_per_set_l3_bounds_and_prior_sigma_from_crowdsap():
    import pickle
    f, p = _crowded_fitter()
    assert f.phot[0].crowdsap == pytest.approx(0.535) and np.isnan(f.phot[1].crowdsap)
    assert f.l3_bounds("l3_tess_s10") == (pytest.approx(0.535 - 1 - 0.05), fit.L3_RANGE[1])
    assert f.l3_bounds("l3_tess_s11") == fit.L3_RANGE            # unknown CROWDSAP: -0.1
    assert f.l3_bounds("l3_TESS") == fit.L3_RANGE
    lo, hi = f.param_bounds()
    assert lo[f.idx["l3_tess_s10"]] == pytest.approx(-0.515) and lo[f.idx["l3_tess_s11"]] == -0.1
    assert f._in_bounds(dict(p, l3_tess_s10=-0.4)) and not f._in_bounds(dict(p, l3_tess_s10=-0.52))
    assert not f._in_bounds(dict(p, l3_tess_s11=-0.2))
    # floor at -0.6
    b = f.bands["TESS"]
    assert b.l3_set_bounds(0.1)[0] == -0.6 and b.l3_set_bounds(0.99)[0] == pytest.approx(-0.06)
    # sigma_set = max(L3_SET_PRIOR_SIGMA, 0.1 (1 - CROWDSAP))
    q = dict(p, l3_TESS=0.0, l3_tess_s10=-0.1, l3_tess_s11=-0.1)
    terms = dict((n, r) for r, n in f.prior_terms(q))
    assert terms["l3_tess_s10"] == pytest.approx(-0.1 / (0.1 * (1 - 0.535)))
    assert terms["l3_tess_s11"] == pytest.approx(-0.1 / config.L3_SET_PRIOR_SIGMA)
    assert b.l3_set_sigma_for(0.99) == config.L3_SET_PRIOR_SIGMA
    # still picklable (Windows spawn pool) and the copy keeps the bounds
    f2 = pickle.loads(pickle.dumps(f))
    assert f2.l3_bounds("l3_tess_s10") == f.l3_bounds("l3_tess_s10")
    assert f2.log_prob(f.initial_vector(p)) == pytest.approx(f.log_prob(f.initial_vector(p)))
    sub = pipeline.subset_fitter(f, ["tess_s10"])
    assert sub.l3_bounds("l3_tess_s10")[0] == pytest.approx(-0.515)


def _gaia_fitter(per_set=True, fit_l3=True, weight=1.0, gaia=True, **extra):
    """Two sectors, CROWDSAP 0.97; sector 10 has a Gaia-based l3 of -0.01
    (per-set error 0.003, common 0.006, common weight `weight`), sector 11 none.
    gaia=False: the frames carry no l3_gaia columns (prior not in use)."""
    raw = _tess(starts=(95.0, 495.0), days=3.0, noise=1e-3)
    s10 = raw.sector == 10
    raw = raw.assign(crowdsap=0.97)
    if gaia:
        raw = raw.assign(l3_gaia=np.where(s10, -0.01, np.nan),
                         l3_gaia_sigma=np.where(s10, 0.003, np.nan),
                         l3_gaia_weight=np.where(s10, weight, np.nan),
                         l3_gaia_sigma_common=np.where(s10, 0.006, np.nan))
    sets, _ = pipeline.eclipse_window_sets(raw, _guess(), verbose=False)
    f = pipeline.make_fitter(sets, None, config, priors=KPRI, fit_l3=["TESS"] if fit_l3 else [],
                             band_options={"TESS": dict(POWER2, l3_per_set=per_set, **extra)})
    return f, pipeline.fill_guess(f, {**_guess(), "l3_TESS": 0.002})


def test_gaia_l3_prior_wiring_per_set():
    import pickle
    f, p = _gaia_fitter()
    b = f.bands["TESS"]
    s10, s11 = f.phot
    assert b.l3_from_gaia and b.l3_sigma == pytest.approx(0.006) and b.l3 == 0.0   # offset: 0 +- common
    assert s10.l3_gaia == pytest.approx(-0.01) and np.isnan(s11.l3_gaia)
    # per-set start: Gaia value + the band's offset; no Gaia value: the band value
    assert p["l3_tess_s10"] == pytest.approx(-0.008) and p["l3_tess_s11"] == pytest.approx(0.002)
    q = dict(p, l3_TESS=0.002, l3_tess_s10=-0.01, l3_tess_s11=-0.01)
    terms = dict((n, r) for r, n in f.prior_terms(q))
    assert terms["l3_TESS"] == pytest.approx(0.002 / 0.006)             # offset prior around 0
    assert terms["l3_tess_s10"] == pytest.approx((-0.01 - (-0.01 + 0.002)) / 0.003)
    assert terms["l3_tess_s11"] == pytest.approx((-0.01 - 0.002) / config.L3_SET_PRIOR_SIGMA)
    assert f.third_light(q, s10) == -0.01                               # per set: the parameter
    assert f.l3_bounds("l3_tess_s10")[0] == pytest.approx(0.97 - 1 - fit.L3_SET_SLACK)
    f2 = pickle.loads(pickle.dumps(f))
    assert f2.log_prob(f.initial_vector(p)) == pytest.approx(f.log_prob(f.initial_vector(p)))


def test_gaia_l3_common_offset_acts_with_per_sector_weight():
    """B5: one common offset d, each sector with its own sensitivity w_s."""
    f, p = _gaia_fitter(per_set=False, weight=2.5)
    q = dict(p, l3_TESS=0.004)
    assert f.third_light(q, f.phot[0]) == pytest.approx(-0.01 + 2.5 * 0.004)
    assert f.third_light(q, f.phot[1]) == pytest.approx(0.004)          # no Gaia value
    f, p = _gaia_fitter(per_set=True, weight=2.5)
    assert p["l3_tess_s10"] == pytest.approx(-0.01 + 2.5 * 0.002)
    c, sig = f.l3_set_prior(dict(p, l3_TESS=0.004), f.phot[0])
    assert c == pytest.approx(-0.01 + 2.5 * 0.004) and sig == pytest.approx(0.003)


def test_gaia_l3_prior_wiring_band_offset_fixed_and_off():
    # one common offset: sector l3 = l3_gaia + l3_TESS (no Gaia value: l3_TESS)
    f, p = _gaia_fitter(per_set=False)
    assert "l3_tess_s10" not in f.names
    q = dict(p, l3_TESS=0.003)
    assert f.third_light(q, f.phot[0]) == pytest.approx(-0.007)
    assert f.third_light(q, f.phot[1]) == pytest.approx(0.003)
    # B2: l3 not fitted: fixed at l3_implied, no l3 parameter at all
    f, p = _gaia_fitter(per_set=False, fit_l3=False)
    assert not any(n.startswith("l3_") for n in f.names)
    assert f.third_light(p, f.phot[0]) == pytest.approx(-0.01)
    # never fold the common width into a per-set width (even with the offset fixed)
    f, p = _gaia_fitter(per_set=True, fit_l3=False)
    assert f.l3_set_prior(p, f.phot[0]) == (pytest.approx(-0.01), pytest.approx(0.003))
    # the systematics variant fixes l3 at 0 for real (no Gaia offsets either)
    sub = pipeline.variant_fitter(f, {"TESS": dict(fit_l3=False, l3_per_set=False, l3=0.0,
                                                   l3_from_gaia=False)})
    assert sub.third_light(pipeline.fill_guess(sub, p), sub.phot[0]) == 0.0
    # prior not in use (no l3_gaia columns, whatever the config): the ordinary band l3
    f, p = _gaia_fitter(per_set=False, gaia=False)
    assert not f.bands["TESS"].l3_from_gaia and f.bands["TESS"].l3_sigma == config.THIRD_LIGHT_PRIOR_SIGMA
    assert f.third_light(dict(p, l3_TESS=0.003), f.phot[0]) == pytest.approx(0.003)


def test_systematics_l3_fixed_0_runs_with_only_a_gaia_l3():
    f, p = _gaia_fitter(per_set=False, fit_l3=False)
    res = pipeline.systematics_fits(f, f.initial_vector(p), verbose=False)
    assert "l3_fixed_0" in res


def test_driver_gaia_l3_prior_flags_and_choice(monkeypatch):
    """B1: the prior is off by default, on for crowded targets (median CROWDSAP
    < 0.9), and the flags override; --require-gaia-l3 exists."""
    drv = _driver()
    ap = drv.make_parser()
    a = ap.parse_args(["--id", "1"])
    assert not a.no_gaia_l3_prior and not a.gaia_l3_prior and not a.require_gaia_l3
    assert ap.parse_args(["--id", "1", "--require-gaia-l3"]).require_gaia_l3
    with pytest.raises(SystemExit):
        ap.parse_args(["--id", "1", "--gaia-l3-prior", "--no-gaia-l3-prior"])
    assert config.L3_PRIOR_FROM_GAIA is False and config.L3_GAIA_SET_SIGMA_FLOOR == 0.01
    calm = {10: dict(crowdsap=0.97), 11: dict(crowdsap=0.95)}
    crowded = {10: dict(crowdsap=0.6), 11: dict(crowdsap=0.7), 12: dict(crowdsap=0.97)}
    used, why = drv.gaia_prior_choice(a, calm)
    assert not used and "default" in why
    used, why = drv.gaia_prior_choice(a, crowded)
    assert used and "crowded" in why
    assert drv.gaia_prior_choice(ap.parse_args(["--id", "1", "--gaia-l3-prior"]), calm)[0]
    assert not drv.gaia_prior_choice(ap.parse_args(["--id", "1", "--no-gaia-l3-prior"]), crowded)[0]
    monkeypatch.setattr(config, "L3_GAIA_PRIOR_IF_CROWDED", False)
    assert not drv.gaia_prior_choice(a, crowded)[0]


def test_driver_fit_l3_none_means_no_per_set_l3():
    """B2: --fit-l3 with no bands: l3 fixed, no per-set l3 by default (crowded or
    Gaia prior); with TESS free, per-set l3 under the Gaia prior."""
    drv = _driver()
    calm = {10: dict(crowdsap=0.97)}
    crowded = {10: dict(crowdsap=0.6)}
    assert "TESS" in drv.default_l3_per_set(calm, gaia_prior=True, fit_l3=["TESS"])
    assert "TESS" not in drv.default_l3_per_set(calm, gaia_prior=False, fit_l3=["TESS"])
    assert "TESS" not in drv.default_l3_per_set(calm, gaia_prior=True, fit_l3=[])
    assert "TESS" not in drv.default_l3_per_set(crowded, gaia_prior=True, fit_l3=[])
    assert "--fit-l3" in drv.make_parser().format_help() and \
        "no per-set l3" in " ".join(drv.make_parser().format_help().split())


def test_unphysical_l3_warning_and_escalation(capsys):
    f, p = _crowded_fitter(c10=0.95, c11=0.95)
    ok = pipeline.l3_physical_check(f, dict(p, l3_tess_s10=-0.04, l3_tess_s11=0.0))
    assert ok["unphysical"] == [] and "WARNING" not in capsys.readouterr().out
    bad = pipeline.l3_physical_check(f, dict(p, l3_tess_s10=-0.06, l3_tess_s11=0.0))
    assert bad["unphysical"] == ["tess_s10"] and "WARNING: tess_s10" in capsys.readouterr().out
    r = bad["sets"]["tess_s10"]
    assert r["unphysical"] and r["contamination"] == pytest.approx(1 - 0.95 / 0.94) and r["contamination"] < 0
    ld_ok, ld_bad = {"TESS": dict(warnings=[])}, {"TESS": dict(warnings=["TESS star1: h1 off"])}
    assert not pipeline.l3_ld_escalation(bad, ld_ok) and not pipeline.l3_ld_escalation(ok, ld_bad)
    capsys.readouterr()
    assert pipeline.l3_ld_escalation(bad, ld_bad) is True
    out = capsys.readouterr().out
    assert "trading off" in out and "external light ratio" in out
    # sets without CROWDSAP are not checked
    f2, p2 = _crowded_fitter(c10=float("nan"))
    assert pipeline.l3_physical_check(f2, p2)["sets"] == {}


def test_truncated_only_events_are_dropped_by_the_geometric_wing_count():
    g = _guess()
    raw = _tess(starts=(95.0,), days=12.0, cad_min=2.0)
    half = g["rsum"] * P / (2 * np.pi)
    tc = T0 + P * np.arange(-5, 6)[:, None] + np.array([0.0, P / 2])[None, :]
    near = np.abs(raw.time_btjd.to_numpy()[:, None] - tc.reshape(1, -1)).min(axis=1)
    # every eclipse keeps only ~1/4 of each wing on both sides
    trunc = raw[near < 1.05 * half + 0.25 * 0.95 * half]
    sets, dropped = pipeline.eclipse_window_sets(trunc, g, verbose=False)
    assert sets == {} and len(dropped) >= 8
    # the old rule (observed maximum only) would have kept them
    nl = dropped[0][3]
    assert 0 < nl < 0.5 * (0.95 * half / (2 / 1440))
    sets_ok, dropped_ok = pipeline.eclipse_window_sets(raw, g, verbose=False)
    assert sets_ok and not dropped_ok


def _chain(tmp_path, sig_r=1e-4, options=None):
    rng = np.random.default_rng(5)
    n = 4000
    a = rng.normal(10.0, 0.05, n)
    r1, r2 = rng.normal(0.085, sig_r, n), rng.normal(0.08, sig_r, n)
    np.savez(tmp_path / "chain.npz", derived_a=a, derived_r1=r1, derived_r2=r2, derived_R1=r1 * a,
             derived_R2=r2 * a, derived_M1=rng.normal(0.8, 0.01, n), derived_M2=rng.normal(0.7, 0.01, n))
    if options is not None:
        import json
        (tmp_path / "summary.json").write_text(json.dumps(dict(options=options)))


def _stats(sjk):
    st = {k: dict(full=v, err_jackknife=sjk, err68=1.3 * sjk) for k, v in
          dict(r1=0.085, r2=0.08, R1=0.85, R2=0.8, M1=0.81, M2=0.71).items()}
    st["a"] = dict(full=10.0, err_jackknife=0.0, err68=0.0)
    return st


def test_combine_radius_errors_uses_max_and_refuses_on_options_mismatch(tmp_path, capsys):
    opts = dict(ld_law="power2", fit_l3=["TESS"], baseline_deg=2, ld_prior=("TESS",))
    _chain(tmp_path, sig_r=1e-4, options=opts)
    # jackknife error below the MCMC one: the MCMC error is the floor
    c = pipeline.combine_radius_errors(_stats(1e-5), tmp_path / "chain.npz", options=opts)
    assert c["combined"] and c["R1"]["sigma_r"] == pytest.approx(c["R1"]["sigma_r_mcmc"])
    assert c["R1"]["sigma_r_mcmc"] > 5e-5
    assert c["R1"]["sigma"] == pytest.approx(np.hypot(c["a"] * c["R1"]["sigma_r_mcmc"],
                                                      0.085 * c["sigma_a_mcmc"]), rel=0.02)
    # jackknife error above it: the jackknife one
    c = pipeline.combine_radius_errors(_stats(1e-3), tmp_path / "chain.npz", options=opts)
    assert c["R1"]["sigma_r"] == pytest.approx(1e-3)
    assert c["R1"]["sigma"] == pytest.approx(np.hypot(c["a"] * 1e-3, 0.085 * c["sigma_a_mcmc"]), rel=0.02)
    assert c["R1"]["sigma_68"] > c["R1"]["sigma"]
    capsys.readouterr()
    # different run options (free l3 vs fixed): not combined, jackknife-only on the all-data MAP R
    c = pipeline.combine_radius_errors(_stats(1e-3), tmp_path / "chain.npz",
                                       options=dict(opts, fit_l3=[]))
    out = capsys.readouterr().out
    assert c["combined"] is False and "NOT combined" in out and "fit_l3" in c["options_mismatch"]
    assert c["R1"]["value"] == 0.85 and c["R1"]["sigma"] == pytest.approx(10.0 * 1e-3)
    assert c["R1"]["sigma_68"] == pytest.approx(10.0 * 1.3e-3)
    # a chain without recorded options cannot be matched either
    (tmp_path / "summary.json").unlink()
    assert pipeline.combine_radius_errors(_stats(1e-3), tmp_path / "chain.npz",
                                          options=opts)["combined"] is False


def test_attach_sector_headers_ignores_nan_rows():
    raw = _tess(starts=(95.0,), days=1.0, cad_min=2.0)
    hdr = pd.DataFrame(dict(sector=[10, 10], exptime_s=[np.nan, 120.0], crowdsap=[0.1, 0.8],
                            flfrcsap=[0.5, 0.6], file=["a", "b"]))
    out = pipeline.attach_sector_headers(raw, hdr)
    assert np.all(out.crowdsap == 0.8) and np.all(out.exptime_s == 120.0)
    nan_only = hdr.assign(exptime_s=np.nan)
    assert "crowdsap" in pipeline.attach_sector_headers(raw, nan_only)    # no crash


def test_systematics_fits_report_variants():
    f, p = _crowded_fitter(c10=0.97, c11=0.97)
    f = pipeline.variant_fitter(f, {"TESS": dict(l3_per_set=False)})
    p = pipeline.fill_guess(f, {**_guess(), "l3_TESS": 0.0})
    th = f.initial_vector(p)
    res = pipeline.systematics_fits(f, th, verbose=False)
    assert "l3_fixed_0" in res and "ld_fixed" not in res          # LD was fixed in this fitter
    v = res["l3_fixed_0"]
    assert set(v["values"]) >= set(pipeline.JACKKNIFE_KEYS)
    assert v["max_dR_over_R"] == pytest.approx(max(v["dR_over_R"].values()))
    assert res["max_dR_over_R"] == v["max_dR_over_R"] and res["main"]["R1"] > 0
    assert f.bands["TESS"].fit_l3                                  # the original is untouched
