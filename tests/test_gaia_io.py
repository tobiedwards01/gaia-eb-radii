import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from ebfit import gaia_io

ZERO = 2455197.5


def test_long_format_photometry_drops_rejected():
    t = Table(dict(source_id=[1] * 4, band=["G", "G", "BP", "RP"],
                   time=[2000.0, 2001.0, 2000.0, 2000.0], flux=[100.0, 90.0, 50.0, 60.0],
                   flux_error=[1.0, 1.0, 2.0, 2.0],
                   rejected_by_photometry=[False, True, False, False],
                   rejected_by_variability=[False, False, False, False]))
    df = gaia_io.normalise_photometry(t, ZERO)
    assert len(df) == 3
    assert set(df.band) == {"G", "BP", "RP"}
    g = df[df.band == "G"]
    assert g.time_btjd.iloc[0] == pytest.approx(2000.0 + ZERO - 2457000.0)


def test_wide_format_photometry():
    t = Table(dict(source_id=[1, 1], g_transit_time=[2000.0, 2001.0],
                   g_transit_flux=[100.0, 99.0], g_transit_flux_error=[1.0, 1.0],
                   bp_obs_time=[2000.0, 2001.0], bp_flux=[1.0, 1.0]))
    df = gaia_io.normalise_photometry(t, ZERO)
    assert list(df.band.unique()) == ["G"]
    assert len(df) == 2


@pytest.mark.parametrize("names", [
    ("obs_time", "radial_velocity_1", "radial_velocity_error_1",
     "radial_velocity_2", "radial_velocity_error_2"),
    ("obs_time", "radial_velocity_primary", "radial_velocity_primary_error",
     "radial_velocity_secondary", "radial_velocity_secondary_error"),
    ("time", "rv_comp1", "rv_comp1_error", "rv_comp2", "rv_comp2_error"),
])
def test_rv_column_guessing(names):
    tc, r1, e1, r2, e2 = names
    t = Table({"source_id": [1, 1], tc: [2000.0, 2010.0], r1: [10.0, -5.0], e1: [2.0, 2.0],
               r2: [-20.0, 15.0], e2: [3.0, 3.0]})
    df = gaia_io.normalise_rv_double(t, ZERO)
    assert np.allclose(df.rv1, [10, -5]) and np.allclose(df.rv2_err, [3, 3])


def test_rv_unrecognised_columns_raise_with_list():
    t = Table(dict(source_id=[1], obs_time=[2000.0], weird_a=[1.0], weird_b=[2.0]))
    with pytest.raises(KeyError, match="weird_a"):
        gaia_io.normalise_rv_double(t, ZERO)


def test_rv_overrides():
    t = Table(dict(t=[2000.0], a=[1.0], ae=[0.5], b=[2.0], be=[0.6]))
    df = gaia_io.normalise_rv_double(t, ZERO, dict(time="t", rv1="a", rv1_err="ae",
                                                    rv2="b", rv2_err="be"))
    assert df.rv2.iloc[0] == 2.0


def test_query_mentions_tables():
    import config
    q = gaia_io.orbit_query(config)
    assert config.TABLE_ORBIT in q and "semi_amplitude_secondary IS NOT NULL" in q
    assert "IN (1, 2)" in gaia_io.source_query(config, [1, 2])
    assert "IN (3)" in gaia_io.eb_query(config, [3])
