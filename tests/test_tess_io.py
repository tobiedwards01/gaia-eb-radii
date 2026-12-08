import numpy as np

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
