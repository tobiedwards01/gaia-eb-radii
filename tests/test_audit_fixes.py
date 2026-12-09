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
        # supersampling only near eclipse is exact: away from it the losses are 0 anyway
        c = model.eclipse_losses(t, *args, law="power2")
        assert np.all((np.asarray(a) == 0) | (np.asarray(c) > 0) | (np.abs(np.subtract(a, c)) < 1e-3))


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
    x = [1.0, 2.0, 3.0, 4.0]
    st = pipeline.jackknife_statistics(x)
    assert st["sd"] == pytest.approx(np.std(x, ddof=1))
    assert st["err_jackknife"] == pytest.approx(np.std(x, ddof=1) / 2)
    st = pipeline.jackknife_statistics([1.0, 3.0], weights=[3, 1])
    assert st["weighted_mean"] == pytest.approx(1.5)
    assert st["err_jackknife"] == pytest.approx(np.sqrt(0.75 * 0.25 + 0.25 * 2.25))


def test_jackknife_fit_on_synthetic_sectors():
    raw = _tess(starts=(95.0, 495.0, 895.0, 1295.0), days=4.0, noise=1e-3, seed=4)
    sets, _ = pipeline.eclipse_window_sets(raw, _guess(), verbose=False)
    f = pipeline.make_fitter(sets, _rv_frame(swap=False), config,
                             band_options={"TESS": dict(POWER2, j_per_set=True)})
    g = pipeline.fill_guess(f, {**_guess(), "lnjit_rv": 0.6, "f_out_rv": 0.03})
    th = f.optimise(f.initial_vector(g), verbose=False)
    times = {pipeline.set_sector(s.name): (s.t.min(), s.t.max()) for s in f.phot}
    groups, _ = pipeline.sector_groups(times, n_groups=4)
    res = pipeline.jackknife_fit(f, th, groups, verbose=False)
    assert len(res["groups"]) == 4 and all(len(r["sets"]) == 1 for r in res["groups"])
    r1s = np.array([r["values"]["r1"] for r in res["groups"]])
    assert np.all(np.abs(r1s / R1 - 1) < 0.01)
    st = res["stats"]["r1"]
    assert st["sd"] > 0 and st["err_jackknife"] == pytest.approx(st["sd"] / 2, rel=0.2)
    assert set(res["stats"]) == set(pipeline.JACKKNIFE_KEYS)
    assert res["full"]["r1"] == pytest.approx(f.orbit(f.unpack(th))[3])
    # the subset fitter keeps the settings: one set left -> J_TESS from that set's J
    sub = pipeline.subset_fitter(f, ["tess_s11"])
    assert "J_TESS" in sub.names and sub.rv is f.rv and sub.bands["TESS"].ld1 == LD[0]
    assert pipeline.subset_start(sub, f.unpack(th))["J_TESS"] == pytest.approx(f.unpack(th)["J_tess_s11"])
