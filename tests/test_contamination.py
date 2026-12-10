"""The Gaia-based TESS third-light prior: aperture integration, TIC-8 T mags,
the l3 inversion, proper-motion propagation, a synthetic light-curve file end
to end, and (network) the Gaia query."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import dblquad
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ebfit import contamination as cm  # noqa: E402
from ebfit import pipeline  # noqa: E402

CMDRA = 1431176943768690816


def test_aperture_fraction_single_pixel_and_full_stamp():
    s = 0.7
    one = np.zeros((5, 5), bool)
    one[2, 2] = True
    assert cm.aperture_fractions(2.0, 2.0, s, one)[0] == pytest.approx(erf(0.5 / (s * 2**0.5)) ** 2)
    big = np.ones((41, 41), bool)
    assert cm.aperture_fractions(20.3, 19.6, s, big)[0] == pytest.approx(1.0, abs=1e-12)
    # vectorised over stars, and a star far outside contributes nothing
    f = cm.aperture_fractions([2.0, 30.0], [2.0, 30.0], s, one)
    assert f.shape == (2,) and f[1] == pytest.approx(0.0, abs=1e-15)


def test_aperture_fraction_matches_numerical_integral_for_an_l_shaped_aperture():
    mask = np.zeros((6, 7), bool)
    mask[2, 2:5] = True
    mask[3, 2] = mask[4, 2] = True          # an L of 5 pixels
    x0, y0, s = 2.7, 2.35, 0.9              # off-centre star (x = column, y = row)

    def psf(y, x):
        return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)
    num = sum(dblquad(psf, c - 0.5, c + 0.5, r - 0.5, r + 0.5, epsabs=1e-11)[0]
              for r, c in zip(*np.nonzero(mask)))
    assert cm.aperture_fractions(x0, y0, s, mask)[0] == pytest.approx(num, rel=1e-7)


def test_match_psf_sigma_round_trip():
    mask = np.zeros((11, 11), bool)
    mask[4:8, 3:8] = True
    frac = cm.aperture_fractions(5.2, 5.6, 0.95, mask)[0]
    assert cm.match_psf_sigma(5.2, 5.6, mask, frac) == pytest.approx(0.95, abs=1e-3)
    assert cm.match_psf_sigma(5.2, 5.6, mask, float("nan")) is None
    assert cm.match_psf_sigma(5.2, 5.6, mask, 1.5) is None
    # star on the aperture's edge: even the narrowest PSF leaves > 1e-8 outside
    assert cm.match_psf_sigma(3.0, 5.6, mask, 1 - 1e-8) is None


def test_contamination_two_stars():
    mask = np.ones((3, 3), bool)
    # second star 2.5 mag fainter (flux 0.1), both well inside a huge-in-sigma aperture
    C, ft, fin = cm.contamination([10.0, 12.5], np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                                  [True, False], 0.05, mask)
    assert ft == pytest.approx(1.0) and C == pytest.approx(0.1 / 1.1)
    assert fin[1] == pytest.approx(0.1)
    # a NaN magnitude is left out
    C2, *_ = cm.contamination([10.0, np.nan], np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                              [True, False], 0.05, mask)
    assert C2 == 0.0


def test_tic8_tess_magnitude_relation():
    # Stassun et al. (2019) eq. 1 at BP-RP = 0 and 1 (coefficients as published)
    T, s, m = cm.tess_mag([12.0, 12.0], [0.0, 1.0])
    assert T[0] == pytest.approx(12.0 + 0.0324473)
    assert T[1] == pytest.approx(12.0 - 0.00522555 + 0.0891337 - 0.633923 + 0.0324473)
    assert list(m) == ["tic8", "tic8"] and list(s) == [0.10, 0.10]
    # red (BP-RP > 2): degraded; outside -0.2..3.5: extrapolated, +0.1 in quadrature
    T, s, m = cm.tess_mag([12.0, 12.0], [2.92, 4.0])
    assert list(m) == ["tic8", "tic8_extrapolated"] and np.allclose(s, cm.TMAG_SIGMA_RED)
    # CM Dra-like: T close to RP for an M4 dwarf
    T, *_ = cm.tess_mag(11.4907, 2.9244)
    assert T[0] == pytest.approx(10.3009, abs=1e-3)
    # no colour: eq. 2, T = G - 0.430 +- 0.6; no G: T = RP
    T, s, m = cm.tess_mag([14.0, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, 13.0, np.nan])
    assert T[0] == pytest.approx(13.57) and s[0] == 0.6 and m[0] == "g_offset"
    assert T[1] == 13.0 and m[1] == "rp" and np.isnan(T[2]) and m[2] == "none"


def test_l3_inversion_matches_spoc_subtraction():
    """PDCSAP = aperture flux - (1 - CROWDSAP) x its median, normalised:
    exactly (f + l3) / (1 + l3) with l3 = CROWDSAP / (1 - C) - 1."""
    f = np.r_[np.ones(500), np.linspace(1, 0.4, 50), np.linspace(0.4, 1, 50)]   # binary flux
    for c, C in ((0.97, 0.02), (0.97, 0.03), (0.6, 0.45), (0.99, 0.0)):
        A = (1 - C) * f + C                          # target + contaminants, median 1
        pdc = A - (1 - c) * np.median(A)
        pdc = pdc / np.median(pdc)
        l3 = cm.l3_from_contamination(c, C)
        assert np.allclose(pdc, (f + l3) / (1 + l3), atol=1e-12)
        assert pipeline.contamination_fraction(c, l3) == pytest.approx(C)
    assert cm.l3_from_contamination(0.97, 0.03) == pytest.approx(0.0)       # SPOC exactly right
    assert cm.l3_from_contamination(0.97, 0.0) == pytest.approx(-0.03)      # nothing there: c - 1
    assert cm.l3_from_contamination(0.97, 0.02) < 0                         # over-subtracted
    assert pipeline.l3_from_contamination is cm.l3_from_contamination


def test_propagate_proper_motion():
    ra, dec = cm.propagate(100.0, 60.0, 3600.0, -7200.0, 2016.0, 2018.0)   # mas/yr, 2 yr
    assert dec == pytest.approx(60.0 - 14.4 / 3600, abs=1e-12)
    assert ra == pytest.approx(100.0 + 7.2 / 3600 / np.cos(np.radians(60.0)), abs=1e-12)
    ra, dec = cm.propagate(100.0, 60.0, np.nan, np.nan, 2016.0, 2018.0)     # 2-parameter source
    assert (ra, dec) == (100.0, 60.0)
    assert cm.btjd_to_jyear(1545.0) == pytest.approx(2000.0 + (2457000 + 1545.0 - 2451545) / 365.25)


def _write_lc(path, ra0, dec0, mask, crowdsap, flfrcsap, tstart=1738.65, tstop=1763.32, sector=16,
              tessmag=None):
    """Minimal SPOC-like light-curve file: PRIMARY, LIGHTCURVE (header only)
    and APERTURE with a TAN WCS of 21"/px centred on (ra0, dec0) at pixel 5, 5.
    crowdsap None: no CROWDSAP keyword; tessmag: TESSMAG in the primary header."""
    from astropy.io import fits
    h0 = fits.PrimaryHDU()
    h0.header["SECTOR"] = sector
    if tessmag is not None:
        h0.header["TESSMAG"] = tessmag
    lc = fits.BinTableHDU.from_columns([fits.Column(name="TIME", format="D", array=np.zeros(1))],
                                       name="LIGHTCURVE")
    lc.header.update(TSTART=tstart, TSTOP=tstop, FLFRCSAP=flfrcsap, TIMEDEL=2 / 1440)
    if crowdsap is not None:
        lc.header["CROWDSAP"] = crowdsap
    img = np.where(mask, 1 | 2, 1).astype(np.int32)
    ap = fits.ImageHDU(img, name="APERTURE")
    ap.header.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=ra0, CRVAL2=dec0, CRPIX1=6.0,
                     CRPIX2=6.0, CDELT1=-21 / 3600, CDELT2=21 / 3600, CUNIT1="deg", CUNIT2="deg")
    fits.HDUList([h0, lc, ap]).writeto(path)


def _neighbours(ra0, dec0):
    """Target at (ra0, dec0) in 2016 moving 1"/yr north, a star 1.5 px east,
    2.5 mag fainter (no proper motion), and a far, bright one."""
    d = 21 / 3600
    return pd.DataFrame(dict(
        source_id=[1, 2, 3], ra=[ra0, ra0 + 1.5 * d / np.cos(np.radians(dec0)), ra0 + 40 * d],
        dec=[dec0 - 3.7 / 3600, dec0, dec0], pmra=[0.0, np.nan, 0.0], pmdec=[1000.0, np.nan, 0.0],
        ref_epoch=2016.0, phot_g_mean_mag=[12.0, 14.5, 8.0], bp_rp=[1.0, 1.0, 1.0],
        phot_rp_mean_mag=[11.5, 14.0, 7.5]))


def test_sector_contamination_on_a_synthetic_light_curve_file(tmp_path):
    ra0, dec0 = 120.0, 30.0
    mask = np.zeros((11, 11), bool)
    mask[4:7, 4:7] = True                          # 3x3 aperture on the target (pixel 5, 5)
    nb = _neighbours(ra0, dec0)
    s_true = 0.8
    ft = cm.aperture_fractions(5.0, 5.0, s_true, mask)[0]
    path = tmp_path / "s16_lc.fits"
    _write_lc(path, ra0, dec0, mask, crowdsap=0.97, flfrcsap=ft)
    rows, info = cm.sector_contamination([path], 1, neighbours=nb, n_draws=50)
    r = rows.iloc[0]
    assert r.sector == 16 and r.psf_matched and r.psf_sigma_px == pytest.approx(s_true, abs=2e-3)
    # target propagated onto pixel (5, 5) (moved 3.7" in ~3.7 yr); star 2 1.5 px east: x = 3.5
    # (RA grows to the left, CDELT1 < 0)
    fo = cm.aperture_fractions(3.5, 5.0, s_true, mask)[0]
    flux2 = 10 ** (-0.4 * 2.5)
    C = flux2 * fo / (ft + flux2 * fo)
    assert r.C_true == pytest.approx(C, rel=2e-3)
    assert r.l3_implied == pytest.approx(0.97 / (1 - C) - 1, rel=5e-3)
    assert 0 < r.C_sigma < r.C_true and r.l3_sigma > 0
    assert list(r.top_contaminants) == ["2"]          # star 3 is 40 px away: no flux
    # one file: common loading and independent rest add up to the total
    assert r.ok and np.hypot(r.l3_sigma_common, r.l3_sigma_indep) == pytest.approx(r.l3_sigma, rel=1e-6)
    assert info["l3_sigma_common"] == pytest.approx(abs(r.l3_sigma_common))
    assert info["target"]["T_method"] == "tic8"           # no TESSMAG in the header


def test_gaia_l3_prior_attaches_columns_and_falls_back(tmp_path):
    import config
    ra0, dec0 = 120.0, 30.0
    mask = np.zeros((11, 11), bool)
    mask[4:7, 4:7] = True
    ft = cm.aperture_fractions(5.0, 5.0, 0.8, mask)[0]
    for sec in (16, 17):
        (tmp_path / f"s{sec}").mkdir()
        _write_lc(tmp_path / f"s{sec}" / f"s{sec}_lc.fits", ra0, dec0, mask, 0.97, ft, sector=sec)
    df = pd.DataFrame(dict(time_btjd=np.arange(6.0), flux=1.0, flux_err=1e-3, band="TESS",
                           sector=[16, 16, 17, 17, 18, 18], crowdsap=0.97))
    out, info = pipeline.gaia_l3_prior(df, tmp_path, 1, config, neighbours=_neighbours(ra0, dec0),
                                       verbose=False)
    assert set(info["per_sector"]) == {16, 17}
    assert np.isfinite(out.l3_gaia[:4]).all() and np.isnan(out.l3_gaia[4:]).all()   # no file: NaN
    assert (out.l3_gaia_sigma[:4] >= config.L3_GAIA_SET_SIGMA_FLOOR).all()
    assert (out.l3_gaia_sigma_common[:4] >= config.L3_GAIA_SIGMA_FLOOR).all()
    v = info["per_sector"][16]
    assert v["l3_implied"] == pytest.approx(out.l3_gaia[0])
    assert v["prior_sigma_total"] == pytest.approx(np.hypot(
        out.l3_gaia_sigma[0], out.l3_gaia_weight[0] * out.l3_gaia_sigma_common[0]))
    assert (out.l3_gaia_sigma[:4] >= 0.01).all()             # B5: per-sector floor 0.01
    # failures fall back (None) without raising: no files; a lookup error
    assert pipeline.gaia_l3_prior(df, None, 1, config, verbose=False)[1] is None
    bad = _neighbours(ra0, dec0).assign(source_id=[7, 8, 9])
    same, none = pipeline.gaia_l3_prior(df, tmp_path, 1, config, neighbours=bad, verbose=False)
    assert none is None and "l3_gaia" not in same


@pytest.fixture(scope="module")
def online():
    import urllib.request
    try:
        urllib.request.urlopen(cm.GAIA_TAP_SYNC.rsplit("/", 1)[0] + "/availability", timeout=10)
    except Exception as err:   # offline, or the archive is down
        pytest.skip(f"Gaia archive not reachable: {err}")


def test_gaia_query_cm_dra_neighbours(online, tmp_path):
    nb = cm.query_neighbours(CMDRA, radius_arcmin=0.6, cache_dir=tmp_path)
    t = nb[nb.is_target].iloc[0]
    assert t.phot_rp_mean_mag == pytest.approx(10.24, abs=0.01)
    assert t.pmra == pytest.approx(-1113.8, abs=0.5) and t.pmdec == pytest.approx(1181.0, abs=0.5)
    sep = 3600 * np.hypot((nb.ra - t.ra) * np.cos(np.radians(t.dec)), nb.dec - t.dec)
    # the background star at 4.7" (RP 15.9) and the white-dwarf companion at 26.7" (RP 14.4)
    assert ((abs(sep - 4.7) < 0.5) & (abs(nb.phot_rp_mean_mag - 15.93) < 0.1)).any()
    assert ((abs(sep - 26.7) < 0.5) & (abs(nb.phot_rp_mean_mag - 14.42) < 0.1)).any()
    cached = list(tmp_path.glob("gaia_neighbours_*_cache.csv"))
    assert len(cached) == 1 and len(pd.read_csv(cached[0])) == len(nb)


def _two_sector_files(tmp_path, crowd17=0.97, tessmag=None, corrupt18=False):
    ra0, dec0 = 120.0, 30.0
    mask = np.zeros((11, 11), bool)
    mask[4:7, 4:7] = True
    ft = cm.aperture_fractions(5.0, 5.0, 0.8, mask)[0]
    files = []
    for sec, c in ((16, 0.97), (17, crowd17)):
        f = tmp_path / f"s{sec}_lc.fits"
        _write_lc(f, ra0, dec0, mask, c, ft, sector=sec, tessmag=tessmag)
        files.append(f)
    if corrupt18:
        f = tmp_path / "s18_lc.fits"
        f.write_bytes(b"not a fits file")
        files.append(f)
    return files, _neighbours(ra0, dec0)


def test_one_file_without_crowdsap_does_not_break_the_others(tmp_path):
    """B3/B4: a file missing CROWDSAP (and an unreadable one) is reported and
    left out of the covariance; the other sector is unaffected."""
    import config
    files, nb = _two_sector_files(tmp_path, crowd17=None, corrupt18=True)
    good, _ = cm.sector_contamination(files[:1], 1, neighbours=nb, n_draws=40)
    rows, info = cm.sector_contamination(files, 1, neighbours=nb, n_draws=40)
    r16, r17 = rows.set_index("sector").loc[16], rows.set_index("sector").loc[17]
    assert r16.ok and not r17.ok and "CROWDSAP" in r17.problem
    assert np.isfinite(r16.l3_implied) and np.isnan(r17.l3_implied)
    assert r16.l3_implied == pytest.approx(good.l3_implied.iloc[0])
    assert np.isfinite(info["l3_sigma_common"]) and info["n_used"] == 1
    assert len(info["failed_files"]) == 2                        # no CROWDSAP; not FITS
    df = pd.DataFrame(dict(time_btjd=np.arange(4.0), flux=1.0, flux_err=1e-3, band="TESS",
                           sector=[16, 16, 17, 17], crowdsap=[0.97, 0.97, np.nan, np.nan]))
    out, g = pipeline.gaia_l3_prior(df, tmp_path, 1, config, neighbours=nb, verbose=False)
    assert set(g["per_sector"]) == {16} and g["missing_sectors"] == [17]
    assert np.isfinite(out.l3_gaia[:2]).all() and np.isnan(out.l3_gaia[2:]).all()
    with pytest.raises(pipeline.GaiaL3Error):                    # --require-gaia-l3
        pipeline.gaia_l3_prior(df, tmp_path, 1, config, neighbours=nb, verbose=False, require=True)


def test_header_tessmag_is_used_for_the_target(tmp_path):
    """B6: TESSMAG from the header for the target (TIC-8 eq. 1 for the neighbours)."""
    files, nb = _two_sector_files(tmp_path)
    base, i0 = cm.sector_contamination(files, 1, neighbours=nb, n_draws=20)
    (tmp_path / "h").mkdir()
    files2, _ = _two_sector_files(tmp_path / "h", tessmag=12.0)
    hdr, i1 = cm.sector_contamination(files2, 1, neighbours=nb, n_draws=20)
    assert i0["target"]["T_method"] == "tic8" and i1["target"]["T_method"] == "header_tessmag"
    assert i1["target"]["T"] == 12.0 and i0["target"]["T"] != 12.0
    # target 0.4 mag fainter than the TIC-8 value -> more contamination
    assert i0["target"]["T"] < 12.0 and (hdr.C_true > base.C_true).all()


def test_common_loading_per_sector():
    """B5: one common factor, each sector with its own loading."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal(4000)
    e = rng.standard_normal((4000, 3)) * [0.001, 0.002, 0.001]
    common = np.outer(z, [0.002, 0.004, 0.006])
    load, indep = cm._common_loadings(common, common + e)
    assert load == pytest.approx([0.002, 0.004, 0.006], rel=0.05)
    assert indep == pytest.approx([0.001, 0.002, 0.001], rel=0.1)


def test_gaia_l3_tension_summary():
    per = {s: dict(l3_implied=0.0, prior_sigma_set=0.01, common_weight=w,
                   prior_sigma_total=float(np.hypot(0.01, w * 0.005)))
           for s, w in ((1, 1.0), (2, 2.0), (3, 1.0))}
    fit3 = {1: 0.003, 2: 0.006, 3: 0.003}        # exactly a common offset of 0.003
    t = pipeline.gaia_l3_tension(per, fit3, 0.005)
    assert t["common_offset"] == pytest.approx(0.003) and t["chi2_scatter"] == pytest.approx(0.0)
    assert t["dof"] == 3 and t["max_pull_sector"] == 2
    line = pipeline.gaia_l3_tension_line(t, False, "default: off")
    assert "common offset" in line and "not used" in line and "\n" not in line
    assert pipeline.gaia_l3_tension(per, {}, 0.005) is None


def test_cache_atomic_target_check_retry_and_overflow(tmp_path, monkeypatch, capsys):
    """B4: a cache without the target is re-queried; queries are retried once;
    a row-limit overflow is detected and warned about; the cache is written
    atomically (no temp file left)."""
    nb = _neighbours(120.0, 30.0)
    calls = []

    def fake(adql, timeout=60.0, **kw):
        calls.append(adql)
        if "source_id = 1" in adql and "CONTAINS" not in adql:
            return nb.iloc[:1].copy()
        if "COUNT(*)" in adql:
            return pd.DataFrame(dict(n=[50]))           # more than returned: overflow
        return nb.copy()
    monkeypatch.setattr(cm, "tap_query", fake)
    cache = tmp_path / "gaia_neighbours_1_r2.5_cache.csv"
    nb.iloc[1:].to_csv(cache, index=False)              # stale cache without the target
    out = cm.query_neighbours(1, 2.5, cache_dir=tmp_path)
    assert out.is_target.sum() == 1 and len(calls) == 3
    assert "TAP row limit" in capsys.readouterr().out and out.attrs["overflow"] == (3, 50)
    assert (pd.read_csv(cache).source_id == 1).sum() == 1
    assert not list(tmp_path.glob("*.tmp"))
    assert "ORDER BY phot_g_mean_mag" in calls[1]
    # retry: the first urlopen fails, the second succeeds
    monkeypatch.undo()
    import urllib.request

    class R:
        def __init__(self, t):
            self.t = t

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.t
    n = []

    def urlopen(req, timeout=None):
        n.append(1)
        if len(n) == 1:
            raise OSError("transient")
        return R(b"a,b\n1,2\n")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cm.time, "sleep", lambda s: None)
    assert list(cm.tap_query("SELECT 1").columns) == ["a", "b"] and len(n) == 2
    n.clear()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(OSError):
        cm.tap_query("SELECT 1")
