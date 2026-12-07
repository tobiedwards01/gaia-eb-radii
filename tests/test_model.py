import numpy as np
import pytest

from ebfit import model, physics


def uniform_overlap_fraction(z, p):
    """Exact area of overlap of a unit circle and a circle radius p, / pi."""
    if z >= 1 + p:
        return 0.0
    if z <= abs(1 - p):
        return min(1.0, p**2)
    k0 = np.arccos((p**2 + z**2 - 1) / (2 * p * z))
    k1 = np.arccos((1 - p**2 + z**2) / (2 * z))
    area = p**2 * k0 + k1 - 0.5 * np.sqrt(4 * z**2 - (1 + z**2 - p**2) ** 2)
    return area / np.pi


@pytest.mark.parametrize("p", [0.3, 0.8, 1.0, 1.5])
@pytest.mark.parametrize("z", [0.0, 0.2, 0.7, 1.0, 1.3, 2.0])
def test_uniform_disk_matches_geometry(z, p):
    got = model.occulted_fraction(z, p, 0.0, 0.0, n=4000)[0]
    assert got == pytest.approx(uniform_overlap_fraction(z, p), abs=2e-3)


def test_kepler_solver():
    M = np.linspace(0, 2 * np.pi, 1000)
    for e in (0.0, 0.3, 0.85):
        E = model.solve_kepler(M, e)
        assert np.allclose(E - e * np.sin(E), np.mod(M, 2 * np.pi), atol=1e-10)


def test_primary_eclipse_at_t0_is_deepest():
    P, t0, e, w = 3.0, 100.0, 0.2, np.radians(60)
    t = np.linspace(t0 - 0.2 * P, t0 + 0.2 * P, 4001)
    f = model.light_curve(t, P, t0, e, w, np.radians(89.5), 0.06, 0.05, 0.5)
    assert abs(t[np.argmin(f)] - t0) < 0.01


def test_primary_approaches_after_primary_eclipse():
    # At primary eclipse (circular orbit) v1 = gamma; a quarter period later the
    # primary, having been furthest from us, is moving towards us (v1 < gamma).
    P, t0 = 2.0, 0.0
    v1, v2 = model.radial_velocities(np.array([0.0, 0.5]), P, t0, 0.0, np.pi / 2, 50, 80, 10)
    assert v1[0] == pytest.approx(10) and v2[0] == pytest.approx(10)
    assert v1[1] < 10 < v2[1]   # quarter phase later primary approaches


def test_mass_round_trip():
    P, M1, M2, inc, e = 4.2, 0.7, 0.45, np.radians(87.0), 0.1
    K1, K2 = physics.semi_amplitudes(P, M1, M2, inc, e)
    out = physics.absolute_parameters(P, e, inc, K1, K2, 0.05, 0.04)
    assert out["M1"] == pytest.approx(M1, rel=1e-10)
    assert out["M2"] == pytest.approx(M2, rel=1e-10)
    a = physics.semi_major_axis(P, M1 + M2)
    assert out["R1"] == pytest.approx(0.05 * a, rel=1e-10)


def test_sun_like_logg():
    # 1 Msun, 1 Rsun -> log g = 4.438
    P = 10.0
    inc = np.pi / 2
    K1, K2 = physics.semi_amplitudes(P, 1.0, 1.0, inc)
    a = physics.semi_major_axis(P, 2.0)
    out = physics.absolute_parameters(P, 0.0, inc, K1, K2, 1 / a, 1 / a)
    assert out["logg1"] == pytest.approx(4.438, abs=0.002)


@pytest.mark.parametrize("z,p", [(0.3, 0.5), (0.9, 0.75), (0.5, 1.2), (1.4, 0.6)])
def test_limb_darkened_occultation_vs_pixel_grid(z, p):
    """Brute force: sum intensity over a fine pixel grid of the stellar disk."""
    u1, u2 = 0.55, 0.2
    x = np.linspace(-1, 1, 3001)
    X, Y = np.meshgrid(x, x)
    r2 = X**2 + Y**2
    on = r2 < 1
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    I = np.where(on, 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2, 0)
    hidden = (X - z) ** 2 + Y**2 < p**2
    ref = I[hidden].sum() / I.sum()
    assert model.occulted_fraction(z, p, u1, u2)[0] == pytest.approx(ref, abs=1e-3)
