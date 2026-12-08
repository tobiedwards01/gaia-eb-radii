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


def test_kipping_mapping_round_trip():
    from ebfit.fit import kipping_to_quadratic
    u1, u2 = 0.4, 0.25
    q1 = (u1 + u2) ** 2
    q2 = u1 / (2 * (u1 + u2))
    assert np.allclose(kipping_to_quadratic(q1, q2), (u1, u2))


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
