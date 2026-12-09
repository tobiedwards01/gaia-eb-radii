"""Light-curve modelling: power-2 limb darkening, LD tables, per-set photometric
parameters, eclipse-window baselines (variable projection), the least-squares
MAP optimiser and the many-set plots."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import fit, ld, model, pipeline, plots  # noqa: E402


# ----------------------------------------------------------------- model
def _reference_occultation(z, p, a, b, law):
    """Adaptive 1-D integration over the covered arc at each radius (relative
    tolerance 1e-13): an independent brute-force reference."""
    lo, hi = abs(z - p), min(z + p, 1.0)
    full = model._cumulative_flux(max(p - z, 0.0), a, b, law) if p > z else 0.0

    def g(r):
        ct = (r * r + z * z - p * p) / (2 * r * z)
        return np.arccos(np.clip(ct, -1, 1)) / np.pi * model._ld_profile(r, a, b, law) * 2 * r
    part = quad(g, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=500)[0] if lo < hi else 0.0
    return (full + part) / model._cumulative_flux(1.0, a, b, law)


@pytest.mark.parametrize("law, a, b", [("quad", 0.4, 0.25), ("power2", 0.70, 0.60),
                                       ("power2", 1.03, 0.35), ("power2", 0.50, 2.5)])
def test_occultation_matches_brute_force_integration(law, a, b):
    """Both laws to < 1e-6 (requirement 1e-5). The 64-node cosine-mapped rule
    of the earlier version was off by up to 4e-5 for the quadratic law."""
    worst = 0.0
    for p in (0.1, 0.5, 0.97, 1.0, 1.05, 2.0):
        for z in np.r_[np.linspace(0.001, 1 + p - 0.001, 23), abs(1 - p) + 1e-6, p + 1e-7]:
            got = model.occulted_fraction(z, p, a, b, law=law)[0]
            worst = max(worst, abs(got - _reference_occultation(z, p, a, b, law)))
    assert worst < 1e-6


def test_power2_occultation_vs_pixel_grid():
    n = 2001
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    R2 = X**2 + Y**2
    c, al = 0.7, 0.6
    I = model.ld_intensity(np.sqrt(np.clip(1 - R2, 0, 1)), c, al, "power2") * (R2 < 1)
    for z, p in ((0.3, 0.5), (0.9, 0.97), (1.2, 0.4)):
        ref = (I * (((X - z) ** 2 + Y**2) < p**2)).sum() / I.sum()
        assert model.occulted_fraction(z, p, c, al, law="power2")[0] == pytest.approx(ref, abs=1e-3)


def test_power2_with_alpha_one_is_linear_law():
    z = np.linspace(0, 1.9, 50)
    assert np.allclose(model.occulted_fraction(z, 0.9, 0.6, 1.0, law="power2"),
                       model.occulted_fraction(z, 0.9, 0.6, 0.0, law="quad"), atol=1e-10)


def test_light_curve_is_losses_combined():
    t = np.linspace(0, 3, 500)
    args = (2.0, 0.3, 0.05, 1.2, np.radians(88), 0.1, 0.08)
    l1, l2 = model.eclipse_losses(t, *args, (0.7, 0.6), (0.65, 0.55), law="power2")
    assert np.allclose(model.combine_flux(l1, l2, 0.8, 0.7, 0.02),
                       model.light_curve(t, *args, 0.7, (0.7, 0.6), (0.65, 0.55), 0.02, law="power2"))


# ----------------------------------------------------------------- LD tables
def test_ld_table_values_and_parametrisation():
    # values straight from Claret & Southworth (2023) table 1 (PHOENIX, M1)
    assert ld.power2_coefficients("TESS", 3100, 5.0) == pytest.approx((1.0344, 0.3504), abs=1e-4)
    assert ld.power2_coefficients("TESS", 4500, 4.5) == pytest.approx((0.6973, 0.7750), abs=1e-4)
    # Claret & Southworth (2022), ATLAS
    assert ld.power2_coefficients("G", 4500, 4.5, "ATLAS") == pytest.approx((0.7711, 0.9652), abs=1e-4)
    c, a = ld.power2_coefficients("TESS", 3150, 4.93)      # between nodes, and across a grid hole
    assert 1.0 < c < 1.06 and 0.3 < a < 0.4
    h1, h2 = ld.power2_to_h(0.7, 0.6)
    assert ld.h_to_power2(h1, h2) == pytest.approx((0.7, 0.6))
    assert model.ld_intensity(0.5, 0.7, 0.6, "power2") == pytest.approx(h1)
    with pytest.raises(ValueError):
        ld.power2_coefficients("TESS", 2000, 5.0)


def test_teff_from_colour_and_component_teffs():
    assert ld.teff_from_bp_rp(2.94) == pytest.approx(3210, abs=5)    # M4V in the Mamajek table
    assert ld.teff_from_bp_rp(1.0) > ld.teff_from_bp_rp(1.5) > ld.teff_from_bp_rp(2.5)
    t1, t2 = ld.component_teffs(4000, 1.0, 1.0)
    assert t1 == pytest.approx(4000) and t2 == pytest.approx(4000)
    t1, t2 = ld.component_teffs(4000, 0.8, 0.9)
    assert t2 < 4000 < t1


# ----------------------------------------------------------------- synthetic sectors
P, T0 = 2.3725, 100.0
R1, R2, INC = 0.085, 0.0823, np.radians(88.83)
LD = ((0.70, 0.78), (0.69, 0.77))


def _sectors(Js=(0.92, 0.86, 0.92), l3s=(0.0, 0.0, 0.0), spot=0.0, noise=5e-4, days=7.2,
             seed=0, gap=None):
    rng = np.random.default_rng(seed)
    out = []
    for i, (J, l3) in enumerate(zip(Js, l3s)):
        start = 95.0 + 400 * i
        t = np.arange(start, start + days, 2 / 1440)
        if gap is not None:
            t = t[~((t > start + gap[0]) & (t < start + gap[1]))]
        f = model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2, J, *LD, l3=l3, law="power2")
        ph = 2 * np.pi * (t - T0) / P
        f = f * (1 + spot * np.sin(ph + 0.9 * i) + 0.4 * spot * np.cos(2 * ph + 0.4 * i))
        f = f * (1 + noise * rng.standard_normal(t.size))
        out.append(pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=noise, band="TESS",
                                     sector=10 + i)))
    return pd.concat(out, ignore_index=True)


def _guess(**kw):
    g = dict(P=P, t0=T0, secosw=0.0, sesinw=0.0, cosi=np.cos(INC), rsum=R1 + R2, k=R2 / R1,
             K1=80.0, K2=82.0, gamma=0.0, J_TESS=0.9)
    g.update(kw)
    return g


def _fit(frames, opts, start=None, **kw):
    f = pipeline.make_fitter(frames, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": opts}, **kw)
    th = f.optimise(f.initial_vector(pipeline.fill_guess(f, start or _guess())), verbose=False)
    p = f.unpack(th)
    _, _, _, r1, r2 = f.orbit(p)
    return f, p, r1, r2


FIXED_LD = dict(ld_law="power2", ld1=LD[0], ld2=LD[1])


def test_per_set_j_recovers_sector_to_sector_spot_changes():
    """J differs between sectors (spot evolution). With one J for all sectors
    (as before) the odd sector is left with ppt-level eclipse residuals (and,
    with free LD or l3, biased radii); with J per set the fit is clean."""
    raw = _sectors()
    per = pipeline.split_sectors(raw)
    f, p, r1, r2 = _fit(per, dict(FIXED_LD, j_per_set=True))
    assert [n for n in f.names if n.startswith("J_")] == ["J_tess_s10", "J_tess_s11", "J_tess_s12"]
    for s, J in zip(("tess_s10", "tess_s11", "tess_s12"), (0.92, 0.86, 0.92)):
        assert p[f"J_{s}"] == pytest.approx(J, abs=0.003)
    assert r1 / R1 - 1 == pytest.approx(0, abs=2e-3) and r2 / R2 - 1 == pytest.approx(0, abs=2e-3)
    rms = {n: d["rms_ppt"] for n, d in pipeline.photometry_summary(f, p).items()}
    assert max(rms.values()) < 0.55                       # white noise: 0.5 ppt
    f1, p1, _, _ = _fit(per, dict(FIXED_LD, j_per_set=False))
    assert "J_TESS" in p1 and "J_tess_s11" not in p1
    rms1 = {n: d["rms_ppt"] for n, d in pipeline.photometry_summary(f1, p1).items()}
    assert rms1["tess_s11"] > 3 * rms["tess_s11"]


def test_per_set_third_light_with_prior_around_band_value():
    raw = _sectors(Js=(0.9, 0.9, 0.9), l3s=(0.0, 0.03, -0.01))
    f, p, r1, r2 = _fit(pipeline.split_sectors(raw), dict(FIXED_LD, l3_per_set=True, l3_set_sigma=0.02))
    assert p["l3_tess_s11"] - p["l3_tess_s10"] == pytest.approx(0.03, abs=0.004)
    assert p["l3_tess_s12"] - p["l3_tess_s10"] == pytest.approx(-0.01, abs=0.004)
    # the prior: Gaussian of width l3_set_sigma around the band's l3 (fixed 0, or l3_<band>)
    q = dict(p)
    lp0 = f.log_prior(q)
    q["l3_tess_s11"] += 0.02
    assert f.log_prior(q) - lp0 == pytest.approx(-0.5 * ((p["l3_tess_s11"] + 0.02) ** 2
                                                         - p["l3_tess_s11"] ** 2) / 0.02**2)
    fh = pipeline.make_fitter(pipeline.split_sectors(raw), None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                              fit_l3=("TESS",), band_options={"TESS": dict(l3_per_set=True)})
    g = pipeline.fill_guess(fh, {**_guess(), "l3_TESS": 0.01})
    res = dict((n, r) for r, n in fh.prior_terms(g))
    assert res["l3_tess_s10"] == pytest.approx((g["l3_tess_s10"] - 0.01) / fit.L3_SET_PRIOR_SIGMA)


def test_baseline_is_weighted_least_squares_per_window():
    raw = _sectors(spot=0.02)
    g = _guess()
    sets, _ = pipeline.eclipse_window_sets(raw, g, verbose=False)
    f = pipeline.make_fitter(sets, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(FIXED_LD, baseline_deg=2)})
    p = pipeline.fill_guess(f, g)
    p["lnjit_tess_s11"] = np.log(3e-4)
    s = f.phot[1]
    m0 = f.eclipse_model(p, s)
    base, var, _ = f._baseline(p, s, m0)
    w = 1 / np.sqrt(var)
    for k in np.unique(s.win[s.win >= 0])[:5]:
        m = s.win == k
        A = np.vander(s.xwin[m], 3, increasing=True) * m0[m, None]
        c = np.linalg.lstsq(A * w[m, None], s.flux[m] * w[m], rcond=None)[0]
        assert np.allclose(base[m] * m0[m], A @ c, rtol=0, atol=1e-12)
    assert np.all(s.win >= 0)       # out-of-window points are no longer kept
    # exact marginalisation over the coefficients adds -1/2 log det of the normal matrices
    fm = pipeline.make_fitter(sets, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                              band_options={"TESS": dict(FIXED_LD)}, marginalise_baselines=True)
    assert fm.set_log_likelihood(p, s) < f.set_log_likelihood(p, s)


def test_eclipse_windows_on_raw_spotted_flux_recover_radii():
    """Raw (undetrended) flux with 2% spot modulation: per-eclipse quadratic
    baselines fitted inside the likelihood recover the radii; the windows
    before t0 are used too, and eclipses cut by a gap are dropped and reported."""
    raw = _sectors(Js=(0.9, 0.9, 0.9), spot=0.02, gap=(3.0, 3.6))
    g = _guess(rsum=1.02 * (R1 + R2))
    sets, dropped = pipeline.eclipse_window_sets(raw, g, verbose=False)
    t_first = min(s.time_btjd[s.win >= 0].min() for s in sets.values())
    assert t_first < T0                                       # windows before t0 kept
    assert all(s.win[s.win >= 0].min() == 0 for s in sets.values())
    assert dropped and all(min(d[3], d[4]) < 10 for d in dropped)
    gap_t = [d[2] for d in dropped]
    for s in sets.values():   # no point of a dropped event survives
        for tc in gap_t:
            assert not np.any((np.abs(s.time_btjd - tc) < 0.1) & (s.win >= 0))
    f, p, r1, r2 = _fit(sets, dict(FIXED_LD, baseline_deg=2), start=_guess(rsum=1.02 * (R1 + R2), k=1.0))
    assert abs(r1 / R1 - 1) < 2e-3 and abs(r2 / R2 - 1) < 2e-3
    assert all(not n.startswith("norm_tess") for n in f.names)     # normalisation profiled
    for s in f.phot:   # in the windows (outside, this test's flux is not detrended)
        w = s.win >= 0
        assert 1e3 * np.std((s.flux - f.model_flux(p, s))[w]) < 0.53   # white noise: 0.5 ppt


def test_ld_priors_per_star_power2():
    raw = _sectors(Js=(0.9, 0.9, 0.9), noise=1e-3, days=5.0)
    opts = dict(ld_law="power2", ld1=LD[0], ld2=LD[1], fit_ld="per_star", ld_prior_sigma=(0.02, 0.05))
    f, p, r1, r2 = _fit(pipeline.split_sectors(raw), opts)
    assert {"h1a_TESS", "h2a_TESS", "h1b_TESS", "h2b_TESS"} <= set(f.names)
    ld1, ld2 = f.ld_coeffs(p, "TESS")
    assert ld1 == pytest.approx(LD[0], abs=0.05) and ld2 == pytest.approx(LD[1], abs=0.1)
    q = pipeline.fill_guess(f, _guess())                 # starts at the prior centre
    assert all(abs(r) < 1e-12 for r, n in f.prior_terms(q) if n.startswith("h"))
    q["h1a_TESS"] += 0.02
    assert dict((n, r) for r, n in f.prior_terms(q))["h1a_TESS"] == pytest.approx(1.0)
    assert abs(r1 / R1 - 1) < 3e-3 and abs(r2 / R2 - 1) < 3e-3


def test_lsq_optimiser_beats_powell_and_matches_log_prob():
    raw = _sectors(Js=(0.92, 0.86, 0.92), days=5.0)
    f = pipeline.make_fitter(pipeline.split_sectors(raw), None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(FIXED_LD, j_per_set=True)})
    th0 = f.initial_vector(pipeline.fill_guess(f, _guess(rsum=1.01 * (R1 + R2), k=1.0, cosi=0.03)))
    a = f.optimise(th0, verbose=False)
    b = f.optimise(th0, verbose=False, method="powell", max_rounds=1)
    assert f.log_prob(a) >= f.log_prob(b) - 0.1
    # sum of squared residuals = -2 log posterior + const at fixed jitters
    pa = f.unpack(a)
    d = 1e-4
    a2 = a.copy()
    a2[f.idx["rsum"]] += d
    r1, r2 = f.residual_vector(a), f.residual_vector(a2)
    assert -0.5 * (r2 @ r2 - r1 @ r1) == pytest.approx(f.log_prob(a2) - f.log_prob(a), rel=1e-6)
    assert pa["J_tess_s11"] == pytest.approx(0.86, abs=0.005)


def test_rv_pseudo_residuals_square_to_log_likelihood():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 30, 25))
    v1, v2 = model.radial_velocities(t, P, T0, 0.0, np.pi / 2, 80.0, 82.0, 5.0)
    rv1, rv2 = v1 + rng.normal(0, 2, t.size), v2 + rng.normal(0, 2, t.size)
    rv1[3], rv2[5] = 400.0, np.nan
    rv1[7], rv2[7] = rv2[7], rv1[7]                          # swapped labels
    rvf = pd.DataFrame(dict(time_btjd=t, rv1=rv1, rv1_err=2.0, rv2=rv2, rv2_err=2.0))
    phot = {"tess": _sectors(Js=(0.9,), days=3.0)}
    f = pipeline.make_fitter(phot, rvf, config)
    p = pipeline.fill_guess(f, {**_guess(), "lnjit_rv": 0.0, "f_out_rv": 0.05})
    q = {**p, "K1": 78.0, "gamma": 6.0}
    ra, rb = f.rv_pseudo_residuals(p), f.rv_pseudo_residuals(q)
    assert np.all(ra >= 0)
    assert -0.5 * (rb @ rb - ra @ ra) == pytest.approx(f.rv_log_likelihood(q) - f.rv_log_likelihood(p))


def test_guess_fill_and_pickling_drop_cache():
    raw = _sectors(days=3.0)
    f = pipeline.make_fitter(pipeline.split_sectors(raw), None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(j_per_set=True)})
    g = pipeline.fill_guess(f, {**_guess(), "J_TESS": 0.77})
    assert g["J_tess_s10"] == g["J_tess_s12"] == 0.77
    f.log_prob(f.initial_vector(g))
    assert f._cache
    assert pickle.loads(pickle.dumps(f))._cache == {}


def test_plots_with_many_sets(tmp_path):
    """25 sectors (like CM Dra): one combined column/row per band."""
    raw = _sectors(Js=tuple(np.linspace(0.85, 0.95, 25)), l3s=(0.0,) * 25, days=2.5, noise=1e-3)
    g = _guess()
    sets, _ = pipeline.eclipse_window_sets(raw, g, verbose=False)
    assert len(sets) == 25
    f = pipeline.make_fitter(sets, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(FIXED_LD, j_per_set=True)})
    p = pipeline.fill_guess(f, g)
    t, y, r, k, ref, ss = plots.band_view(f, p, "TESS")
    assert len(ss) == 25 and t.size == sum(len(s.t) for s in f.phot)
    assert np.allclose(r, np.concatenate([s.flux / f.components(p, s)[1] - f.components(p, s)[0]
                                          for s in f.phot]))
    plots.light_curves(f, p, tmp_path / "lc.png", "test")
    plots.eclipse_zoom(f, p, tmp_path / "zoom.png", "test")
    assert (tmp_path / "lc.png").stat().st_size > 1000 and (tmp_path / "zoom.png").stat().st_size > 1000
    rows = pipeline.photometry_summary(f, p)
    assert len(rows) == 25 and all(v["n_windows"] > 0 for v in rows.values())
