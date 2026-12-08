import numpy as np
import pytest

from ebfit import model, tess_io


def test_detrend_preserves_eclipse_shape_under_spot_modulation():
    """Spots rotating with a 1.5 d orbit (2% amplitude) must not distort the
    eclipse: that shape is what sets the radii."""
    P, t0 = 1.5, 0.3
    t = np.arange(0, 27, 2 / 1440)
    ecl = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88), 0.07, 0.065, 0.9)
    spots = 1 + 0.02 * np.sin(2 * np.pi * t / P + 0.7) + 0.005 * np.sin(4 * np.pi * t / P)
    f = ecl * spots
    oot = ecl > 1 - 1e-6
    # mask a bit wider than the eclipse, as the pipeline does
    oot &= ~np.convolve(~oot, np.ones(31), "same").astype(bool)
    out = tess_io.detrend(t, f, oot, window=0.3 * P)
    near = ~oot
    assert np.max(np.abs(out[near] - ecl[near])) < 1.5e-3
    assert np.std(out[oot] - 1) < 1e-3


def test_detrend_ignores_flare_next_to_eclipse():
    P, t0 = 1.5, 0.3
    t = np.arange(0, 6, 2 / 1440)
    ecl = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88), 0.07, 0.065, 0.9)
    f = ecl.copy()
    dt = t - (t0 + P + 0.09)                       # flare just after an eclipse
    f += np.where(dt > 0, 0.05 * np.exp(-dt / 0.005), 0)
    oot = ecl > 1 - 1e-6
    oot &= ~np.convolve(~oot, np.ones(31), "same").astype(bool)
    out = tess_io.detrend(t, f, oot, window=0.45)
    near = ~oot
    assert np.max(np.abs(out[near] - ecl[near])) < 1e-3


def _fitted_radius_bias(P, r1, r2, amp=0.03, noise=1e-3, seed=3):
    """Pipeline regime: detrend mask 2.5 x (r1 + r2), fit window 2 x (r1 + r2),
    spots co-rotating with the orbit, one 27-d sector with a 1-d gap. Returns
    fractional r1, r2 errors of a light-curve fit to the detrended data and
    the largest distortion (ppt) of the fitted in-eclipse points."""
    from scipy.optimize import least_squares
    from ebfit import pipeline
    ld = ((0.4, 0.25), (0.45, 0.22))
    rng = np.random.default_rng(seed)
    t0, inc = 0.3, np.radians(88.5)
    t = np.arange(0, 27, 2 / 1440)
    t = t[(t < 13.0) | (t > 14.0)]
    ecl = model.light_curve(t, P, t0, 0.0, np.pi / 2, inc, r1, r2, 0.9, *ld)
    spots = 1 + amp * np.sin(2 * np.pi * t / P + 0.7) + 0.25 * amp * np.sin(4 * np.pi * t / P + 0.3)
    f = ecl * spots + noise * rng.standard_normal(t.size)
    g = dict(P=P, t0=t0, secosw=0.0, sesinw=0.0, rsum=r1 + r2)
    oot = ~pipeline.near_eclipse(t, g, 2.5)
    out = tess_io.detrend(t, f, oot, window=min(1.0, 0.3 * P), period=P, t0=t0)
    keep = pipeline.near_eclipse(t, g, 2.0)
    distortion = 1e3 * np.max(np.abs(out - f / spots)[keep & (ecl < 1)])
    tt, ff = t[keep], out[keep]

    def res(x):
        rs, k, ci, J, n = x
        return n * model.light_curve(tt, P, t0, 0, np.pi / 2, np.arccos(ci), rs / (1 + k),
                                     rs * k / (1 + k), J, *ld) - ff
    s = least_squares(res, [r1 + r2, r2 / r1, np.cos(inc), 0.9, 1.0],
                      x_scale=[0.01, 0.01, 0.01, 0.01, 0.001])
    rs, k = s.x[:2]
    return rs / (1 + k) / r1 - 1, rs * k / (1 + k) / r2 - 1, distortion


@pytest.mark.parametrize("P,r1,r2", [(1.0, 0.125, 0.115), (1.5, 0.095, 0.085)])
def test_detrend_bridges_do_not_bias_radii_with_synchronised_spots(P, r1, r2):
    """3% spots co-rotating with a short-period orbit, with the pipeline's mask
    width: a quadratic bridge over the ~0.15-0.2 P gap biased r1, r2 by up to
    +1.2% / -1.0% (10 ppt distortion); harmonic bridges must stay < 0.25%."""
    d1, d2, dist = _fitted_radius_bias(P, r1, r2)
    assert abs(d1) < 2.5e-3 and abs(d2) < 2.5e-3, (d1, d2)
    assert dist < 2.0, dist


def test_detrend_falls_back_when_spots_not_synchronised():
    """Rotation period != orbital period: the harmonic bridge doesn't fit the
    out-of-eclipse light, so the local polynomial bridge must be used (the
    harmonic one would bias r1, r2 by several percent at P = 3 d)."""
    from ebfit import pipeline
    P, t0, r1, r2 = 3.0, 0.3, 0.06, 0.054
    rng = np.random.default_rng(3)
    t = np.arange(0, 27, 2 / 1440)
    ecl = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88.5), r1, r2, 0.9)
    spots = 1 + 0.01 * np.sin(2 * np.pi * t / (0.7 * P) + 0.7)
    f = ecl * spots + 1e-3 * rng.standard_normal(t.size)
    oot = ~pipeline.near_eclipse(t, dict(P=P, t0=t0, secosw=0.0, sesinw=0.0, rsum=r1 + r2), 2.5)
    new = tess_io.detrend(t, f, oot, window=0.9, period=P, t0=t0)
    poly = tess_io.detrend(t, f, oot, window=0.9)
    inn = ecl < 1
    assert np.max(np.abs(new - poly)[inn]) < 1e-3
    assert np.max(np.abs(new - f / spots)[inn]) < 2e-3


@pytest.mark.parametrize("period", [1.0, None])
def test_detrend_eclipses_cut_by_data_gaps(period):
    """Eclipses cut by the start and end of the data and by a mid-sector gap,
    with 3% synchronised spots. A local quadratic fitted to the few
    out-of-eclipse points on one side and extrapolated across ~0.2 d of eclipse
    gave a trend near zero or negative on real data (detrended flux -30..+35)
    and 180 ppt distortion here. One-sided eclipses must be bridged by the
    orbital harmonics (no free curvature in time) or set to NaN."""
    from ebfit import pipeline
    P, t0, r1, r2 = 1.0, 0.3, 0.125, 0.115
    ld = ((0.4, 0.25), (0.45, 0.22))
    rng = np.random.default_rng(5)
    t = np.arange(0.22, 26.38, 2 / 1440)            # starts / ends inside an eclipse
    t = t[(t < 13.38) | (t > 14.72)]                # gap starts / ends inside one
    ecl = model.light_curve(t, P, t0, 0.0, np.pi / 2, np.radians(88.5), r1, r2, 0.9, *ld)
    spots = 1 + 0.03 * np.sin(2 * np.pi * t / P + 0.7) + 0.0075 * np.sin(4 * np.pi * t / P + 0.3)
    f = ecl * spots + 1e-3 * rng.standard_normal(t.size)
    g = dict(P=P, t0=t0, secosw=0.0, sesinw=0.0, rsum=r1 + r2)
    oot = ~pipeline.near_eclipse(t, g, 2.5)
    out = tess_io.detrend(t, f, oot, window=0.3 * P, period=period, t0=t0)
    cut = ~oot & ((t < 0.5) | ((t > 13.1) & (t < 15.0)) | (t > 26.1))
    assert cut.sum() > 400
    fin = np.isfinite(out)
    assert fin[oot].all()                           # only eclipses are ever flagged
    assert np.all((out[fin] > 0.45) & (out[fin] < 1.02))
    dist = np.abs(out - f / spots)
    assert np.all(dist[cut & fin] < 2e-3), 1e3 * np.nanmax(dist[cut])
    if period:      # the harmonics can bridge these: nothing should be lost
        assert fin.all()
        assert np.max(dist[~oot]) < 1e-3
    else:           # a polynomial can't: flagged, not extrapolated
        assert not fin[cut].any() and fin[~oot & ~cut].all()
