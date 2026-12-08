import numpy as np
import pandas as pd
import pytest

import config
from ebfit import model, pipeline


def _rv_fitter(rv1, rv2, t, allow):
    rv = pd.DataFrame(dict(time_btjd=t, rv1=rv1, rv1_err=1.0, rv2=rv2, rv2_err=1.0))
    tt = np.linspace(0, 10, 50)
    phot = {"g": pd.DataFrame(dict(time_btjd=tt, flux=1.0, flux_err=1e-3, band="G"))}
    f = pipeline.make_fitter(phot, rv, config)
    f.rv_allow_swaps = allow
    return f


def test_swapped_labels_do_not_change_swap_tolerant_likelihood():
    t = np.linspace(0, 10, 30)
    p = dict(P=2.0, t0=0.3, secosw=0.0, sesinw=0.0, K1=80.0, K2=100.0, gamma=5.0, lnjit_rv=-5.0,
             cosi=0.0, rsum=0.1, k=1.0)
    v1, v2 = model.radial_velocities(t, 2.0, 0.3, 0.0, 0.0, 80, 100, 5)
    sw = np.arange(len(t)) % 4 == 0
    a, b = np.where(sw, v2, v1), np.where(sw, v1, v2)
    good = _rv_fitter(v1, v2, t, True).rv_log_likelihood(p)
    assert _rv_fitter(a, b, t, True).rv_log_likelihood(p) == pytest.approx(good, abs=1e-6)
    assert _rv_fitter(a, b, t, False).rv_log_likelihood(p) < good - 1000
    assert np.array_equal(_rv_fitter(a, b, t, True).rv_swap_probability(p) > 0.5, sw)


def test_missing_secondary_rv_is_ignored():
    t = np.linspace(0, 10, 10)
    p = dict(P=2.0, t0=0.3, secosw=0.0, sesinw=0.0, K1=80.0, K2=100.0, gamma=5.0, lnjit_rv=-5.0,
             cosi=0.0, rsum=0.1, k=1.0)
    v1, v2 = model.radial_velocities(t, 2.0, 0.3, 0.0, 0.0, 80, 100, 5)
    v2 = v2.copy()
    v2[3] = np.nan
    assert np.isfinite(_rv_fitter(v1, v2, t, True).rv_log_likelihood(p))


def test_refine_period_recovers_true_period():
    P_true, t0 = 1.5, 0.2
    rng = np.random.default_rng(0)
    early = np.sort(rng.uniform(-1500, 300, 150))           # sparse, "Gaia"
    late = np.arange(1500, 1527, 2 / 1440)                     # dense, "TESS"
    frames = {}
    for name, t in (("gaia", early), ("tess", late)):
        f = model.light_curve(t, P_true, t0, 0.0, np.pi / 2, np.radians(89), 0.1, 0.08, 0.7)
        frames[name] = pd.DataFrame(dict(time_btjd=t, flux=f + 1e-3 * rng.standard_normal(t.size)))
    P_off = P_true + 4e-5                                      # ~2 sigma of a 2e-5 Gaia error
    best, *_ = pipeline.refine_period(frames, P_off, 2e-5)
    assert abs(best - P_true) < 5e-6


def test_refine_period_long_period_sparse_gaia():
    """Long period, narrow eclipses, only ~100 Gaia-like points. (The binned PDM
    this replaced failed on real data like this, Gaia 3205743218707306112, by
    19 sigma; that failure did not reproduce in synthetic data, so this is a
    sanity check rather than a strict regression test.)"""
    P_true, t0 = 7.7, 0.3
    rng = np.random.default_rng(1)
    early = np.sort(rng.uniform(-1500, 300, 100))
    late = np.concatenate([np.arange(s, s + 27, 2 / 1440) for s in (1500, 2240)])
    frames = {}
    for name, t in (("gaia", early), ("tess", late)):
        f = model.light_curve(t, P_true, t0, 0.0, np.pi / 2, np.radians(89.5), 0.03, 0.025, 0.8)
        frames[name] = pd.DataFrame(dict(time_btjd=t, flux=f + 1e-3 * rng.standard_normal(t.size)))
    best, *_ = pipeline.refine_period(frames, P_true, 2.3e-4)
    assert abs(best - P_true) < 2e-4


def test_kipping_mapping_covers_physical_region_and_round_trips():
    """Kipping (2013): q1 = (u1 + u2)^2, q2 = u1 / (2 (u1 + u2)). The unit
    square must map into the physical region (u1 + u2 < 1, u1 > 0,
    u1 + 2 u2 > 0) and back, and every physical (u1, u2) must come from it."""
    from ebfit.fit import kipping_to_quadratic
    rng = np.random.default_rng(0)
    q1, q2 = rng.uniform(1e-6, 1, (2, 2000))
    u1, u2 = kipping_to_quadratic(q1, q2)
    assert np.all(u1 + u2 < 1) and np.all(u1 > 0) and np.all(u1 + 2 * u2 > 0)
    assert np.allclose((u1 + u2) ** 2, q1) and np.allclose(u1 / (2 * (u1 + u2)), q2)
    # forward: physical (u1, u2), drawn independently, -> unit square -> back
    v1, v2 = rng.uniform(0, 1, 20000), rng.uniform(-1, 1, 20000)
    ok = (v1 + v2 < 1) & (v1 + 2 * v2 > 0) & (v1 + v2 > 0)
    v1, v2 = v1[ok], v2[ok]
    p1, p2 = (v1 + v2) ** 2, v1 / (2 * (v1 + v2))
    assert np.all((p1 > 0) & (p1 < 1) & (p2 > 0) & (p2 < 1))
    assert np.allclose(kipping_to_quadratic(p1, p2), (v1, v2))
    assert np.allclose(kipping_to_quadratic(1.0, 0.0), (0.0, 1.0))     # corners
    assert np.allclose(kipping_to_quadratic(1.0, 0.5), (1.0, 0.0))


def test_sampler_runs_with_worker_pool():
    """Multiprocessing pool (spawn on Windows, fork elsewhere) gives finite chains."""
    t = np.linspace(0, 10, 300)
    P, t0 = 2.0, 0.3
    f = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88), 0.1, 0.09, 0.8)
    phot = {"g": pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=1e-3, band="G"))}
    tr = np.linspace(0, 10, 12)
    v1, v2 = model.radial_velocities(tr, P, t0, 0.0, np.pi / 2, 80, 90, 5)
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1, rv1_err=1.0, rv2=v2, rv2_err=1.0))
    fitter = pipeline.make_fitter(phot, rv, config)
    guess = dict(P=P, t0=t0, secosw=0.0, sesinw=0.0, cosi=np.cos(np.radians(88)), rsum=0.19,
                 k=0.9, J_G=0.8, norm_g=1.0, lnjit_g=-8.0, K1=80.0, K2=90.0, gamma=5.0,
                 lnjit_rv=-3.0)
    theta0 = fitter.initial_vector({k: v for k, v in guess.items() if k in fitter.names})
    s = fitter.sample(theta0, nwalkers=2 * len(theta0) + 2, nsteps=5, progress=False,
                      processes=2)
    assert np.all(np.isfinite(s.get_log_prob()))


def _gaia_tess_frames(seed, P_true=4.3, t0=0.2, gap_start=2000.0, noise=2e-3):
    """~90 Gaia-like epochs over 2014-2019 (BTJD -1200..600) and one TESS
    sector starting `gap_start` (~5 yr after Gaia ends)."""
    rng = np.random.default_rng(seed)
    early = np.sort(rng.uniform(-1200, 600, 90))
    late = np.arange(gap_start, gap_start + 27, 2 / 1440)
    frames = {}
    for name, t in (("gaia", early), ("tess", late)):
        f = model.light_curve(t, P_true, t0, 0.0, np.pi / 2, np.radians(89.5), 0.04, 0.035, 0.8)
        frames[name] = pd.DataFrame(dict(time_btjd=t, flux=f + noise * rng.standard_normal(t.size)))
    return frames


@pytest.mark.parametrize("seed", range(6))
def test_refine_period_links_gaia_and_tess_phases(seed):
    """String lengths per set never compare Gaia with TESS, so with one TESS
    sector the old search returned the Gaia-only period (errors up to 17 sigma
    in these simulations). The cross-term must put the TESS eclipses within a
    small fraction of the eclipse duration of where the Gaia ones predict."""
    P_true, P_err = 4.3, 3e-5
    frames = _gaia_tess_frames(seed, P_true)
    best, *_ = pipeline.refine_period(frames, P_true + 2 * P_err, P_err)
    n_cycles = (2013 - (-300)) / P_true                    # Gaia mid -> TESS mid
    duration = 0.075 / np.pi * P_true                     # (r1 + r2) P / pi
    assert abs(best - P_true) * n_cycles < 0.1 * duration
    assert abs(best - P_true) < P_err


def test_refine_period_handles_missing_period_error():
    frames = _gaia_tess_frames(0)
    best, grid, _ = pipeline.refine_period(frames, 4.3 + 2e-5, float("nan"))
    assert grid.size > 10 and abs(best - 4.3) < 2e-5
    best, *_ = pipeline.refine_period(frames, 4.3 + 2e-5, None)
    assert abs(best - 4.3) < 2e-5


def test_refine_period_guard_without_phase_link(capsys):
    """Gaia alone cannot confirm a period far from the Gaia one: warn and stay
    within 5 sigma."""
    frames = _gaia_tess_frames(3)
    P0, P_err = 4.3 + 2 * 3e-5, 3e-5
    best, *_ = pipeline.refine_period({"gaia": frames["gaia"]}, P0, P_err)
    assert abs(best - P0) <= 5 * P_err + 1e-12
    assert "WARNING" in capsys.readouterr().out


def _gaia_tess_multi(seed, P_true=4.3, sectors=(1300.0, 2000.0), n_gaia=40, gaia_noise=0.04,
                     tess_flat=False):
    """Few, noisy Gaia epochs and TESS sectors starting at `sectors` (BTJD)."""
    rng = np.random.default_rng(seed)
    early = np.sort(rng.uniform(-1200, 600, n_gaia))
    late = np.concatenate([np.arange(s, s + 27, 2 / 1440) for s in sectors])
    frames = {}
    for name, t, nz in (("gaia", early, gaia_noise), ("tess", late, 2e-3)):
        f = model.light_curve(t, P_true, 0.2, 0.0, np.pi / 2, np.radians(89.5), 0.04, 0.035, 0.8)
        if name == "tess" and tess_flat:
            f = np.ones_like(t)
        frames[name] = pd.DataFrame(dict(time_btjd=t, flux=f + nz * rng.standard_normal(t.size)))
    return frames


@pytest.mark.parametrize("seed", range(4))
def test_refine_period_guard_keeps_period_pinned_by_tess_alone(seed, capsys):
    """Two TESS sectors 700 d apart pin P far better than Gaia does. The guard
    used to look only at the Gaia-TESS cross-term, so with noisy Gaia eclipses
    a correct period 8 sigma from the Gaia one was replaced by the best period
    within 5 sigma (P_true + 3 sigma, in 3 of these 4 seeds)."""
    P_true, sig = 4.3, 3e-5
    P0 = P_true + 8 * sig
    best, *_ = pipeline.refine_period(_gaia_tess_multi(seed), P0, sig)
    assert abs(best - P0) > 5 * sig                    # not reverted by the guard
    assert abs(best - P_true) < 2.5 * sig
    assert "kept" in capsys.readouterr().out


@pytest.mark.parametrize("sectors,seed", [((2000.0,), 2), ((2000.0,), 3),
                                          ((1300.0, 2000.0), 5), ((1300.0, 2000.0), 7)])
def test_refine_period_guard_rejects_spurious_far_minimum(sectors, seed, capsys):
    """TESS sectors with no eclipses (pure noise) carry no period information,
    however many there are: a minimum > 5 sigma from the Gaia period (these
    seeds have one) must still be replaced by the best one within 5 sigma."""
    P_true, sig = 4.3, 3e-5
    frames = _gaia_tess_multi(seed, sectors=sectors, n_gaia=90, gaia_noise=0.03, tess_flat=True)
    best, *_ = pipeline.refine_period(frames, P_true, sig)
    out = capsys.readouterr().out
    assert "WARNING" in out and "instead" in out
    assert abs(best - P_true) <= 5 * sig + 1e-12


def _ecc_lc(P, ecosw, esinw, seed=1, r1=0.03, r2=0.027, inc=89.3, J=0.9):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 27, 2 / 1440)
    t = t[(t < 13) | (t > 14)]
    e, w = np.hypot(ecosw, esinw), np.arctan2(esinw, ecosw)
    ecl = model.light_curve(t, P, 0.3, e, w, np.radians(inc), r1, r2, J)
    f = ecl * (1 + 0.02 * np.sin(2 * np.pi * t / P + 0.7)) + 1e-3 * rng.standard_normal(t.size)
    return t, ecl, pd.DataFrame(dict(time_btjd=t, flux=f, sector=1))


@pytest.mark.parametrize("ecosw_true,esinw", [(0.0, 0.0), (0.03, 0.02), (-0.05, 0.01)])
@pytest.mark.parametrize("err", [0.04, -0.04])
def test_secondary_phase_sets_ecosw_and_masks_cover_eclipses(ecosw_true, esinw, err):
    """An e cos(omega) error of 0.04 from the RV pre-fit put the P = 8 d
    secondary outside both masks (~100 ppt detrending errors). Measured from the
    TESS secondary phase, it must be good to << the mask margin."""
    P = 8.0
    t, ecl, df = _ecc_lc(P, ecosw_true, esinw)
    sq = pipeline._sqrt_e_params(ecosw_true + err, esinw)
    g = dict(P=P, t0=0.302, secosw=sq[0], sesinw=sq[1], rsum=0.057, k=0.9, cosi=np.cos(np.radians(89.3)))
    truth = dict(g, t0=0.3, k=0.9, rsum=0.057)
    truth["secosw"], truth["sesinw"] = pipeline._sqrt_e_params(ecosw_true, esinw)
    assert pipeline.eclipse_mask_check(t, truth, g, 2.5) > 0        # the RV guess misses
    m = pipeline.measure_eclipse_phases(df, g)
    assert abs(m["t0"] - 0.3) < 2e-3
    ec = pipeline.ecosw_from_secondary_phase(m["phase_sec"], esinw)
    assert abs(ec - ecosw_true) < 2e-3
    g["t0"], (g["secosw"], g["sesinw"]) = m["t0"], pipeline._sqrt_e_params(ec, esinw)
    assert pipeline.eclipse_mask_check(t, truth, g, 2.0) == 0
    assert pipeline.eclipse_mask_check(t, truth, g, 2.5) == 0


def test_secondary_phase_round_trip_and_first_order():
    for ec, es in [(0.0, 0.0), (0.02, -0.1), (-0.3, 0.2), (0.5, 0.4)]:
        ph = pipeline.secondary_phase(ec, es)
        assert pipeline.ecosw_from_secondary_phase(ph, es) == pytest.approx(ec, abs=1e-8)
    assert pipeline.secondary_phase(0.01, 0.0) - 0.5 == pytest.approx(2 / np.pi * 0.01, rel=1e-3)


def test_no_secondary_detected_when_there_is_none():
    P = 8.0
    t, ecl, df = _ecc_lc(P, 0.0, 0.0)
    e, w = 0.0, np.pi / 2
    f = model.light_curve(t, P, 0.3, e, w, np.radians(89.3), 0.03, 0.027, 1e-4)
    df = df.assign(flux=f * (1 + 0.02 * np.sin(2 * np.pi * t / P + 0.7))
                   + 1e-3 * np.random.default_rng(2).standard_normal(t.size))
    g = dict(P=P, t0=0.3, secosw=0.0, sesinw=0.0, rsum=0.057)
    m = pipeline.measure_eclipse_phases(df, g)
    assert m["phase_sec"] is None


@pytest.mark.parametrize("P,r1,r2,inc,shrink", [(8.0, 0.03, 0.027, 89.3, 4.5), (8.0, 0.03, 0.027, 89.3, 5),
                                                (3.0, 0.1, 0.09, 88.0, 5), (3.0, 0.1, 0.09, 88.0, 6)])
@pytest.mark.parametrize("J", [1e-4, 0.9])
def test_underestimated_rsum_does_not_find_secondary_in_primary_wing(P, r1, r2, inc, shrink, J):
    """With rsum ~5x too small the high-pass median filter was shorter than the
    eclipse and left a shoulder on the primary, which was taken for the
    secondary (phase 0.992-0.998, e cos(omega) ~ 0.78)."""
    t, ecl, df = _ecc_lc(P, 0.0, 0.0, r1=r1, r2=r2, inc=inc, J=J)
    g = dict(P=P, t0=0.302, secosw=0.0, sesinw=0.0, rsum=(r1 + r2) / shrink)
    m = pipeline.measure_eclipse_phases(df, g)
    assert abs(m["t0"] - 0.3) < 2e-3
    if J < 0.01:   # no secondary; nothing near the primary (the P = 3 d curve has a
                   # shallow spot residual near phase 0.54, found at the right rsum too)
        assert m["phase_sec"] is None or 0.1 < m["phase_sec"] < 0.9
    else:
        assert abs(pipeline.ecosw_from_secondary_phase(m["phase_sec"], 0.0)) < 2e-3


def test_no_primary_without_a_significant_dip(capsys):
    t = np.arange(0, 27, 2 / 1440)
    df = pd.DataFrame(dict(time_btjd=t, flux=1 + 1e-3 * np.random.default_rng(0).standard_normal(t.size),
                           sector=1))
    assert pipeline.measure_eclipse_phases(df, dict(P=8.0, t0=0.3, rsum=0.057)) is None
    assert "not significant" in capsys.readouterr().out


def test_secondary_deeper_than_primary_still_measures_ecosw(capsys):
    """t0 on the shallower eclipse (J > 1): the eclipse spacing still gives
    e cos(omega) in the t0 convention, so it is used, with a note."""
    P = 8.0
    t, ecl, df = _ecc_lc(P, 0.02, 0.0, J=2.0)
    sq = pipeline._sqrt_e_params(0.01, 0.0)
    g = dict(P=P, t0=0.301, secosw=sq[0], sesinw=sq[1], rsum=0.057)
    m = pipeline.measure_eclipse_phases(df, g)
    assert m["phase_sec"] is not None and not m["issues"] and "deeper" in m["notes"][0]
    g2, ec = pipeline.apply_eclipse_phases(g, m)
    assert ec is not None and abs(ec - 0.02) < 1e-3
    assert abs(g2["t0"] - 0.3) < 2e-3
    assert "NOTE" in capsys.readouterr().out


def test_apply_eclipse_phases_checks_ecosw_against_rv(capsys):
    sq = pipeline._sqrt_e_params(0.0, 0.05)
    g = dict(P=8.0, t0=0.3, secosw=sq[0], sesinw=sq[1], rsum=0.057)
    meas = dict(t0=0.301, phase_sec=pipeline.secondary_phase(0.2, 0.05), depth_pri=0.5,
                depth_sec=0.3, noise=1e-3, issues=[])
    g2, ec = pipeline.apply_eclipse_phases({**g, "ecosw_err": 0.01}, meas)   # 0.2 off: > 0.05
    assert ec is None and g2["secosw"] == g["secosw"] and g2["t0"] == 0.301
    assert "implausible" in capsys.readouterr().out
    g2, ec = pipeline.apply_eclipse_phases({**g, "ecosw_err": 0.05}, meas)   # < 5 sigma_RV
    assert ec == pytest.approx(0.2, abs=1e-6)
    e = g2["secosw"] ** 2 + g2["sesinw"] ** 2
    assert np.sqrt(e) * g2["secosw"] == pytest.approx(0.2, abs=1e-6)
    assert np.sqrt(e) * g2["sesinw"] == pytest.approx(0.05, abs=1e-6)
    _, ec = pipeline.apply_eclipse_phases(g, meas)           # no RV error: no comparison
    assert ec == pytest.approx(0.2, abs=1e-6)
    _, ec = pipeline.apply_eclipse_phases(g, dict(meas, phase_sec=pipeline.secondary_phase(0.03, 0.05)))
    assert ec == pytest.approx(0.03, abs=1e-6)


def test_initial_guess_t0_ignores_single_deep_outlier():
    t = np.arange(0, 6, 2 / 1440)
    P, t0 = 2.0, 0.3
    f = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(89.0), 0.08, 0.072, 0.8)
    f = f + 3e-4 * np.random.default_rng(0).standard_normal(t.size)
    f[np.argmin(np.abs(t - 1.0))] = 0.0          # one bad point, far from any eclipse
    phot = {"tess": pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=3e-4, band="TESS"))}
    fitter = pipeline.make_fitter(phot, None, config, priors=dict(K1=(80, 1), K2=(90, 1)))
    g = pipeline.initial_guess(fitter, P, n_random=5)
    dph = (g["t0"] - t0) / P
    assert abs(dph - np.round(dph)) < 0.003


def test_initial_guess_holds_measured_ecosw():
    t = np.linspace(0, 10, 300)
    P, t0, ecw, esw = 2.0, 0.3, 0.03, 0.05
    e, w = np.hypot(ecw, esw), np.arctan2(esw, ecw)
    f = model.light_curve(t, P, t0, e, w, np.radians(88), 0.1, 0.09, 0.8)
    phot = {"g": pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=1e-3, band="G"))}
    tr = np.linspace(0, 10, 12)
    v1, v2 = model.radial_velocities(tr, P, t0, e, w, 80, 90, 5)
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1 + 15 * np.sin(tr), rv1_err=1.0, rv2=v2, rv2_err=1.0))
    fitter = pipeline.make_fitter(phot, rv, config)
    g = pipeline.initial_guess(fitter, P, t0=t0, ecosw=ecw, n_random=10)
    ee = g["secosw"] ** 2 + g["sesinw"] ** 2
    assert np.sqrt(ee) * g["secosw"] == pytest.approx(ecw, abs=1e-9)
    assert "ecosw_err" not in g

    # e sin(omega) comes from the RVs: recovered from clean ones (1 km/s noise),
    # with e cos(omega) held or free (then with an error estimate)
    rng = np.random.default_rng(3)
    rv = pd.DataFrame(dict(time_btjd=tr, rv1=v1 + rng.standard_normal(tr.size), rv1_err=1.0,
                           rv2=v2 + rng.standard_normal(tr.size), rv2_err=1.0))
    fitter = pipeline.make_fitter(phot, rv, config)
    for held in (ecw, None):
        g = pipeline.initial_guess(fitter, P, t0=t0, ecosw=held, n_random=10)
        se = np.sqrt(g["secosw"] ** 2 + g["sesinw"] ** 2)
        assert se * g["sesinw"] == pytest.approx(esw, abs=0.01)
        assert se * g["secosw"] == pytest.approx(ecw, abs=1e-9 if held else 0.01)
        assert g["K1"] == pytest.approx(80, abs=2) and g["K2"] == pytest.approx(90, abs=2)
    assert 0 < g["ecosw_err"] < 0.01

    # no RVs: e sin(omega) from the given e, omega; e cos(omega) held if given
    fitter = pipeline.make_fitter(phot, None, config, priors=dict(K1=(80, 1), K2=(90, 1)))
    for held in (ecw, None):
        g = pipeline.initial_guess(fitter, P, t0=t0, e=0.1, omega_deg=30.0, ecosw=held,
                                   K1=80.0, K2=90.0, n_random=10)
        se = np.sqrt(g["secosw"] ** 2 + g["sesinw"] ** 2)
        assert se * g["sesinw"] == pytest.approx(0.1 * np.sin(np.radians(30)), abs=1e-9)
        assert se * g["secosw"] == pytest.approx(held if held else 0.1 * np.cos(np.radians(30)),
                                                 abs=1e-9)
        assert "lnjit_rv" not in g and "ecosw_err" not in g


def test_negative_third_light_allowed_and_recovered():
    """PDCSAP is crowding-corrected, so l3 ~ 0 and may be slightly negative; a
    prior truncated at 0 biases it high."""
    from ebfit import fit
    t = np.arange(0, 6, 2 / 1440)
    P, t0, l3 = 2.0, 0.3, -0.05
    f = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(89.0), 0.08, 0.072, 0.8,
                          (0.4, 0.25), (0.45, 0.22), l3)
    assert np.all(np.isfinite(f)) and np.median(f) == pytest.approx(1.0)
    f = f + 3e-4 * np.random.default_rng(0).standard_normal(t.size)
    phot = {"tess": pd.DataFrame(dict(time_btjd=t, flux=f, flux_err=3e-4, band="TESS"))}
    fitter = pipeline.make_fitter(phot, None, config, priors=dict(K1=(80, 1), K2=(90, 1)),
                                  fit_l3=("TESS",))
    p = dict(P=P, t0=t0, secosw=0.0, sesinw=0.0, cosi=np.cos(np.radians(89.0)), rsum=0.152,
             k=0.9, J_TESS=0.8, l3_TESS=0.0, norm_tess=1.0, lnjit_tess=-12.0, K1=80.0,
             K2=90.0, gamma=0.0)
    assert np.isfinite(fitter.log_prior({**p, "l3_TESS": -0.08}))
    assert not np.isfinite(fitter.log_prior({**p, "l3_TESS": -0.12}))
    assert fit.L3_RANGE[0] < 0
    theta = fitter.optimise(fitter.initial_vector(p), verbose=False)
    assert fitter.unpack(theta)["l3_TESS"] == pytest.approx(l3, abs=0.02)


def test_third_light_gaussian_prior():
    """l3 has a Gaussian prior (mean THIRD_LIGHT[band] = 0, sigma
    THIRD_LIGHT_PRIOR_SIGMA) inside hard bounds; a flat prior over (-0.3, 0.9)
    let it trade freely against the radii."""
    import types
    from ebfit import fit
    t = np.linspace(0, 4, 400)
    phot = {"tess": pd.DataFrame(dict(time_btjd=t, flux=1.0, flux_err=1e-3, band="TESS"))}
    p = dict(P=2.0, t0=0.3, secosw=0.0, sesinw=0.0, cosi=0.02, rsum=0.15, k=0.9, J_TESS=0.8,
             l3_TESS=0.0, norm_tess=1.0, lnjit_tess=-8.0, K1=80.0, K2=90.0, gamma=0.0)
    priors = dict(K1=(80, 1), K2=(90, 1))
    for sigma, cfg in ((0.05, config),
                       (0.1, types.SimpleNamespace(LIMB_DARKENING=config.LIMB_DARKENING,
                                                   THIRD_LIGHT=config.THIRD_LIGHT,
                                                   THIRD_LIGHT_PRIOR_SIGMA=0.1))):
        fitter = pipeline.make_fitter(phot, None, cfg, priors=priors, fit_l3=("TESS",))
        lp0 = fitter.log_prior(p)
        for l3 in (-0.08, -0.03, 0.04, 0.3):
            assert fitter.log_prior({**p, "l3_TESS": l3}) - lp0 == pytest.approx(
                -0.5 * (l3 / sigma) ** 2)
        for l3 in (-0.1, -0.2, 0.9, 1.5):
            assert not np.isfinite(fitter.log_prior({**p, "l3_TESS": l3}))
    assert config.THIRD_LIGHT_PRIOR_SIGMA == pytest.approx(0.05)
    # not fitted: fixed at THIRD_LIGHT (0), no l3 parameter, no prior term
    fitter = pipeline.make_fitter(phot, None, config, priors=priors)
    assert "l3_TESS" not in fitter.names and fitter.bands["TESS"].l3 == 0.0
    # the random search in initial_guess draws l3 from the prior, inside the bounds
    fitter = pipeline.make_fitter(phot, None, config, priors=priors, fit_l3=("TESS",))
    draws = [pipeline.initial_guess(fitter, 2.0, t0=0.3, n_random=1, seed=s)["l3_TESS"]
             for s in range(200)]
    assert all(fit.L3_RANGE[0] < d < fit.L3_RANGE[1] for d in draws)
    assert np.std(draws) == pytest.approx(0.05, rel=0.2) and abs(np.mean(draws)) < 0.015


def test_map_fit_with_mask_check_redoes_masks_once(capsys):
    """Driver logic: MAP fit; if the MAP eclipses fall outside the masks,
    rebuild the masks around the MAP solution and refit, once."""
    class Fitter:
        names = ["a"]

        def __init__(self, tag):
            self.tag = tag

        def initial_vector(self, g):
            return np.array([g["a"]], float)

        def optimise(self, theta):
            return theta + 1.0

        def unpack(self, theta):
            return {"a": float(theta[0])}

    def run(misses):
        calls, seq = [], iter(misses)

        def build(g_mask, g_start):
            calls.append((dict(g_mask), dict(g_start)))
            return Fitter(len(calls)), {"a": g_start["a"]}
        out = pipeline.map_fit_with_mask_check(build, {"a": 0.0, "m": 1}, {"a": 10.0},
                                               lambda p, g: next(seq))
        return calls, out, capsys.readouterr().out

    calls, (fitter, guess, theta, miss), out = run([(0, 0)])
    assert len(calls) == 1 and calls[0] == ({"a": 0.0, "m": 1}, {"a": 10.0})
    assert theta[0] == 11.0 and miss == (0, 0) and fitter.tag == 1 and "WARNING" not in out

    calls, (fitter, guess, theta, miss), out = run([(3, 0), (0, 0)])
    assert len(calls) == 2 and calls[1] == ({"a": 11.0}, {"a": 11.0})   # masks from the MAP
    assert theta[0] == 12.0 and guess == {"a": 11.0} and fitter.tag == 2 and miss == (0, 0)
    assert "Redoing" in out and "Do not trust" not in out

    calls, (*_, miss), out = run([(0, 2), (1, 1)])
    assert len(calls) == 2 and miss == (1, 1) and "Do not trust" in out


def test_swap_summary_only_when_swaps_allowed():
    t = np.linspace(0, 10, 30)
    p = dict(P=2.0, t0=0.3, secosw=0.0, sesinw=0.0, K1=80.0, K2=100.0, gamma=5.0, lnjit_rv=-5.0,
             cosi=0.0, rsum=0.1, k=1.0)
    v1, v2 = model.radial_velocities(t, 2.0, 0.3, 0.0, 0.0, 80, 100, 5)
    sw = np.arange(len(t)) % 4 == 0
    a, b = np.where(sw, v2, v1), np.where(sw, v1, v2)
    assert pipeline.rv_swap_summary(_rv_fitter(a, b, t, True), p)["rv_epochs_swapped"] == sw.sum()
    assert pipeline.rv_swap_summary(_rv_fitter(a, b, t, False), p) == {}
