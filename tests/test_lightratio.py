"""Light-ratio prediction (ebfit/lightratio.py) and the light-ratio prior in the fitter."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import lightratio as lr  # noqa: E402
from ebfit import model, physics, pipeline  # noqa: E402

# Mann et al. (2019) Table 7 (no [Fe/H] term): M_Ks, posterior-median mass, its 1-sigma [%]
MANN19_TABLE7 = [(4.0, 0.754, 3.7), (4.5, 0.6739, 2.4), (5.0, 0.6020, 2.4), (5.5, 0.5255, 2.3),
                 (6.0, 0.4440, 2.2), (6.5, 0.3630, 2.2), (7.0, 0.2890, 2.2), (8.0, 0.1776, 2.2),
                 (8.5, 0.1411, 2.2), (9.0, 0.1153, 2.3), (9.5, 0.0977, 2.4), (10.0, 0.0863, 2.6),
                 (10.5, 0.0791, 2.6), (11.0, 0.0742, 3.2)]


def test_mann_coefficients_reproduce_table7():
    """Table 6's best-fit n = 5 coefficients against Table 7's posterior-median
    masses: the paper says the best fit sits slightly off the median (below it at
    0.2-0.3 Msun), so agreement is to within the tabulated 1-sigma, < 2%."""
    assert lr.MANN19_A == (-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4)
    for mks, m, pct in MANN19_TABLE7:
        dev = lr.mann_mass(mks) / m - 1
        assert abs(dev) < min(0.02, pct / 100), (mks, dev)
    # a few values reproduced closely (where best fit and median coincide)
    assert lr.mann_mass(7.0) == pytest.approx(0.2890, abs=0.0005)
    assert lr.mann_mass(10.5) == pytest.approx(0.0791, abs=0.0003)
    assert lr.mann_mass(5.5) == pytest.approx(0.5255, rel=0.01)


def test_mass_inversion_and_range():
    for mks in (4.2, 5.0, 7.3, 9.9, 10.9):
        assert lr.mks_from_mass(lr.mann_mass(mks)) == pytest.approx(mks, abs=2e-3)
    lo, hi = lr.mass_range()
    assert lo == pytest.approx(0.0742, abs=0.001) and hi == pytest.approx(0.744, abs=0.01)
    assert np.isnan(lr.mks_from_mass(0.8)) and np.isnan(lr.mks_from_mass(0.05))


def test_delta_tmag_is_differential_and_routes_agree():
    for m in (0.15, 0.3, 0.5, 0.68):
        assert lr.delta_tmag(m, m) == pytest.approx(0.0, abs=1e-12)
        d = lr.delta_tmag(m, 0.97 * m)
        assert d > 0                                          # less massive: fainter
        assert lr.delta_tmag(0.97 * m, m) == pytest.approx(-d, rel=0.05)
        # the two conversions' slopes agree to better than 20% over the M-dwarf range
        assert lr.delta_tmag(m, 0.97 * m, "tic8") == pytest.approx(d, rel=0.2)
    # dM_T / d ln M is steeper than dM_Ks / d ln M (T is bluer than Ks) and negative
    for m in (0.2, 0.4, 0.6):
        x = lr.mks_from_mass(m)
        dks = 1 / (np.log(10) * (lr.mann_log_mass(x + 1e-3) - lr.mann_log_mass(x - 1e-3)) / 2e-3)
        assert lr.dtmag_dlnm(m) < dks < 0
    # near-twin derivative form: Dm ~ (dM_T/d ln M) d ln M
    m1, m2 = 0.40, 0.396
    assert lr.delta_tmag(m1, m2) == pytest.approx(lr.dtmag_dlnm(0.398) * np.log(m2 / m1), rel=0.02)


def test_prediction_budget():
    p = lr.prediction(0.688, 0.685)
    assert p["in_range"] and p["L_pred"] == pytest.approx(10 ** (-0.4 * p["dm_pred"]))
    # independent scatter of two stars: sqrt(2) x sigma_e x |dM_T/d ln M|
    s = abs(lr.dtmag_dlnm(0.6865))
    assert p["sigma_int"] == pytest.approx(np.sqrt(2) * 0.02 * s, rel=0.02)
    assert p["sigma"] >= p["sigma_floor"]
    assert p["sigma"] == pytest.approx(np.sqrt(p["sigma_int"] ** 2 + p["sigma_conv"] ** 2
                                               + p["sigma_slope"] ** 2), rel=1e-9)
    # fully correlated scatter: only the difference of the slopes is left -> the floor
    q = lr.prediction(0.688, 0.685, rho=1.0)
    assert q["sigma_int"] < 0.01 * p["sigma_int"] + 1e-4 and q["floor_applied"]
    assert not lr.prediction(0.80, 0.77)["in_range"]


def test_prior_interpolation_matches_relation():
    pr = lr.LightRatioPrior(sigma=0.1)
    for m1, m2 in ((0.688, 0.685), (0.23, 0.215), (0.6, 0.45)):
        assert pr.predict(m1, m2) == pytest.approx(lr.delta_tmag(m1, m2), abs=2e-4)


def test_eclipse_geometry_partial_vs_total():
    p = dict(secosw=0.0, sesinw=0.0, cosi=0.02, rsum=0.167, k=0.97)
    assert lr.eclipse_geometry(p)["partial"]
    p["k"], p["cosi"] = 0.7, 0.005
    g = lr.eclipse_geometry(p)
    assert not g["partial"] and g["primary"]["kind"] == "total/annular"


# --------------------------------------------------------------- in the fitter
P, T0 = 2.3725, 100.0
R1, R2, INC = 0.085, 0.0823, np.radians(88.83)
LD = ((0.70, 0.78), (0.69, 0.77))
FIXED_LD = dict(ld_law="power2", ld1=LD[0], ld2=LD[1])


def _windowed(J=0.9, days=3.0, noise=5e-4, nsec=2, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(nsec):
        t = np.arange(95.0 + 400 * i, 95.0 + 400 * i + days, 2 / 1440)
        f = model.light_curve(t, P, T0, 0.0, np.pi / 2, INC, R1, R2, J, *LD, law="power2")
        out.append(pd.DataFrame(dict(time_btjd=t, flux=f * (1 + noise * rng.standard_normal(t.size)),
                                     flux_err=noise, band="TESS", sector=10 + i)))
    raw = pd.concat(out, ignore_index=True)
    g = dict(P=P, t0=T0, secosw=0.0, sesinw=0.0, cosi=np.cos(INC), rsum=R1 + R2, k=R2 / R1,
             K1=80.0, K2=82.0, gamma=0.0, J_TESS=J)
    sets, _ = pipeline.eclipse_window_sets(raw, g, verbose=False)
    return sets, g


def _fitter(sets, prior=None):
    f = pipeline.make_fitter(sets, None, config, priors=dict(K1=(80, 1), K2=(82, 1)),
                             band_options={"TESS": dict(FIXED_LD, j_per_set=True)})
    if prior is not None:
        import dataclasses
        f = dataclasses.replace(f, light_ratio_prior=prior)
    return f


def test_light_ratio_prior_term():
    sets, g = _windowed()
    pr = lr.LightRatioPrior(sigma=0.05)
    f = _fitter(sets, pr)
    p = pipeline.fill_guess(f, g)
    m1, m2 = physics.masses(P, 0.0, INC, p["K1"], p["K2"])
    dm_pred = pr.predict(m1, m2)
    # set the per-sector J so that their mean magnitude difference is the prediction
    for n, off in (("J_tess_s10", 0.02), ("J_tess_s11", -0.02)):
        p[n] = 10 ** (-0.4 * (dm_pred + off)) / p["k"] ** 2
    assert f.light_ratio_residual(p) == pytest.approx(0.0, abs=1e-10)
    base = _fitter(sets)
    lp_with, lp_without = f.log_prior(p), base.log_prior(p)
    assert lp_with == pytest.approx(lp_without)
    p["k"] *= 1.05                                  # brighter secondary by 5 log10(1.05) mag
    r = f.light_ratio_residual(p)
    assert r == pytest.approx(-5 * np.log10(1.05) / 0.05, rel=1e-9)
    assert f.log_prior(p) - base.log_prior(p) == pytest.approx(-0.5 * r * r)
    # the prediction follows the current K1, K2 (masses): a larger K1 = more massive secondary
    p2 = dict(p)
    p2["K1"] += 2.0
    assert f.light_ratio_residual(p2) > r
    # the per-sector J enter a prior shared between sets: stepped one by one in the Jacobian
    assert f._shared_prior_params() == {"J_tess_s10", "J_tess_s11"}
    assert len(f.residual_vector(f.initial_vector(p))) == len(base.residual_vector(base.initial_vector(p))) + 1


def test_map_with_light_ratio_prior_is_a_stationary_point():
    """With the shared-prior columns stepped one at a time, the least-squares MAP
    is the true maximum: the gradient of the log posterior in every J_<set> (and
    k) is ~0 there, and the prior pulls k towards the prediction."""
    sets, g = _windowed(days=2.5)
    pr = lr.LightRatioPrior(sigma=0.02)              # deliberately tight, so the pull is visible
    f0, f = _fitter(sets), _fitter(sets, pr)
    th0 = f0.optimise(f0.initial_vector(pipeline.fill_guess(f0, g)), verbose=False)
    th = f.optimise(th0, verbose=False)
    p0, p = f0.unpack(th0), f.unpack(th)
    for n in ("J_tess_s10", "J_tess_s11", "k"):
        i, h = f.idx[n], 1e-5
        a, b = th.copy(), th.copy()
        a[i] += h
        b[i] -= h
        grad = (f.log_prob(a) - f.log_prob(b)) / (2 * h)
        curv = (f.log_prob(a) - 2 * f.log_prob(th) + f.log_prob(b)) / h**2
        assert abs(grad / np.sqrt(-curv)) < 0.05, (n, grad, curv)     # < 0.05 sigma from the peak
    r0 = f.light_ratio_residual(p0)
    assert abs(f.light_ratio_residual(p)) < abs(r0)
