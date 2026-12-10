"""Red-noise beta (ebfit/rednoise.py): white vs correlated synthetic noise, and the
error inflation with the jitter frozen."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import model, pipeline, rednoise  # noqa: E402

P, T0 = 2.3725, 100.0
R1, R2, INC = 0.085, 0.0823, np.radians(88.83)
LD = ((0.70, 0.78), (0.69, 0.77))
FIXED_LD = dict(ld_law="power2", ld1=LD[0], ld2=LD[1])
GUESS = dict(P=P, t0=T0, secosw=0.0, sesinw=0.0, cosi=np.cos(INC), rsum=R1 + R2, k=R2 / R1,
             K1=80.0, K2=82.0, gamma=0.0, J_TESS=0.9)


def _ar1(n, dt, tau, sigma, rng):
    """Stationary AR(1) (exponential-kernel Gaussian process) noise."""
    phi = np.exp(-dt / tau)
    x = np.empty(n)
    x[0] = sigma * rng.standard_normal()
    e = sigma * np.sqrt(1 - phi**2) * rng.standard_normal(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _fitter(white=1e-3, red=0.0, tau_red_min=60.0, days=12.0, nsec=2, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(nsec):
        t = np.arange(95.0 + 400 * i, 95.0 + 400 * i + days, 2 / 1440)
        f = model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2, 0.9, *LD, law="power2")
        noise = white * rng.standard_normal(t.size)
        if red:
            noise += _ar1(t.size, 2.0, tau_red_min, red, rng)
        out.append(pd.DataFrame(dict(time_btjd=t, flux=f * (1 + noise), flux_err=white, band="TESS",
                                     sector=10 + i)))
    sets, _ = pipeline.eclipse_window_sets(pd.concat(out, ignore_index=True), GUESS, verbose=False)
    f = pipeline.make_fitter(sets, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(FIXED_LD, j_per_set=True)})
    p = pipeline.fill_guess(f, GUESS)
    for s in f.phot:
        p[f"lnjit_{s.name}"] = np.log(1e-6)
    return f, p


def test_ingress_duration_partial_eclipse():
    f, p = _fitter(days=3.0, nsec=1)
    tau = rednoise.ingress_duration(f, p)
    rs, b = R1 + R2, np.cos(INC)          # circular orbit: first contact to mid-eclipse
    expect = P / (2 * np.pi) * (np.arcsin(np.sqrt(rs**2 - b**2) / np.sin(INC)))
    assert tau == pytest.approx(expect, rel=0.01)


def test_beta_is_one_for_white_noise_and_unbiased():
    """White noise through the per-window quadratic baselines: the exact
    expectation keeps the binned-rms ratio unbiased (the textbook sigma/sqrt(n)
    would be biased low, since the baselines absorb power on window scales)."""
    meds, naive = [], []
    for seed in range(6):
        f, p = _fitter(seed=seed)
        tau = rednoise.ingress_duration(f, p)
        for s in f.phot:
            d = rednoise.beta_for_set(f, p, s, tau)
            assert 0.75 < d["beta_median"] < 1.3
            assert d["beta"] >= 1.0
            meds.append(d["beta_median"])
            # the naive expectation sigma_1 / sqrt(n) for comparison, at the median width
            wid, X, r, t = rednoise._design(f, p, s)
            dt = np.median([x["width_min"] for x in d["ratios"]]) / 1440
            obs, exp = [], []
            for w in np.unique(wid):
                g = wid == w
                b = np.floor((t[g] - t[g].min()) / dt).astype(int)
                for k in np.unique(b):
                    m = b == k
                    if m.sum() >= 2:
                        obs.append(r[g][m].mean() ** 2)
                        exp.append(np.std(r) ** 2 / m.sum())
            naive.append(np.sqrt(np.sum(obs) / np.sum(exp)))
    assert np.mean(meds) == pytest.approx(1.0, abs=0.06)
    assert np.mean(naive) < np.mean(meds) - 0.05          # the naive form is biased low here


def test_beta_detects_red_noise():
    """Correlated noise on the ingress timescale (AR(1), 60 min) as strong as the
    white noise: the binned rms falls more slowly, beta well above 1, and close to
    the value expected for bins much longer than the correlation time is not
    required, only a clear detection."""
    for seed in range(3):
        f, p = _fitter(red=1e-3, seed=seed)
        tau = rednoise.ingress_duration(f, p)
        for s in f.phot:
            d = rednoise.beta_for_set(f, p, s, tau)
            assert d["beta"] > 1.5, d
            assert d["beta_max"] >= d["beta_median"]


def test_inflation_freezes_jitter_and_scales_total_sigma():
    f, p = _fitter(days=3.0, nsec=2)
    p["lnjit_tess_s10"] = np.log(5e-4)
    p["lnjit_tess_s11"] = np.log(2e-4)
    th = f.initial_vector(p)
    f2, start, sw = rednoise.inflate(f, th, {"tess_s10": 1.5})
    assert "lnjit_tess_s10" not in f2.names and "lnjit_tess_s11" in f2.names
    s_old, s_new = f.phot[0], f2.phot[0]
    assert np.allclose(s_new.err, 1.5 * np.sqrt(s_old.err**2 + 5e-4**2))
    assert not s_new.fit_jitter and s_new.beta == 1.5 and s_new.jitter_frozen == pytest.approx(5e-4)
    # beta = 1 reproduces the original likelihood exactly (the jitter is counted once)
    f1, start1, _ = rednoise.inflate(f, th, {"tess_s10": 1.0})
    assert f1.set_log_likelihood(start1, f1.phot[0]) == pytest.approx(f.set_log_likelihood(p, s_old), rel=1e-12)
    # beta: residual chi^2 down by beta^2
    r_old = f.phot_residuals(p, s_old)
    r_new = f2.phot_residuals(start, s_new)
    assert np.sum(r_new**2) == pytest.approx(np.sum(r_old**2) / 1.5**2, rel=1e-6)
    # a second inflation is relative to the stored white sigma, not compounded
    f3, _, _ = rednoise.inflate(f2, f2.initial_vector(start), {"tess_s10": 1.2}, sw)
    assert np.allclose(f3.phot[0].err, 1.2 * np.sqrt(s_old.err**2 + 5e-4**2))
    with pytest.raises(ValueError):
        rednoise.inflate(f2, f2.initial_vector(start), {"tess_s10": 1.2})


def test_red_noise_refit_end_to_end():
    f, p = _fitter(red=1e-3, days=5.0, seed=4)
    th = f.optimise(f.initial_vector(p), verbose=False)
    f2, th2, info = rednoise.red_noise_refit(f, th, iterations=2, verbose=False)
    assert len(info["iterations"]) == 2
    for n, d in info["sets"].items():
        assert len(d["beta_iter"]) == 2 and d["beta"] > 1.2
        assert d["beta_iter"][1] == pytest.approx(d["beta_iter"][0], rel=0.15)   # stable on iterating
    assert not any(n.startswith("lnjit_tess") for n in f2.names)
    summ = pipeline.photometry_summary(f2, f2.unpack(th2))
    assert summ["tess_s10"]["red_noise_beta"] == pytest.approx(info["sets"]["tess_s10"]["beta"])
