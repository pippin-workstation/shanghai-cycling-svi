import numpy as np
import pytest

from svipipe import geo

LON = np.array([121.4737, 121.20, 121.80, 121.0])
LAT = np.array([31.2304, 31.05, 31.35, 30.9])


@pytest.mark.parametrize("datum", ["wgs84", "gcj02", "bd09"])
def test_round_trip(datum):
    lon, lat = geo.to_wgs84(*geo.from_wgs84(LON, LAT, datum), datum)
    assert np.abs(lon - LON).max() < 2e-6   # about 0.2 m
    assert np.abs(lat - LAT).max() < 2e-6


def test_offsets_in_shanghai_have_the_expected_size():
    _, _, d_gcj = geo.GEOD.inv(LON, LAT, *geo.from_wgs84(LON, LAT, "gcj02"))
    _, _, d_bd = geo.GEOD.inv(LON, LAT, *geo.from_wgs84(LON, LAT, "bd09"))
    assert np.all((d_gcj > 300) & (d_gcj < 700))
    assert np.all((d_bd > 900) & (d_bd < 1400))


def test_unknown_datum():
    with pytest.raises(ValueError):
        geo.to_wgs84(LON, LAT, "cgcs2000")


def test_azimuth():
    assert geo.azimuth_deg(121.47, 31.23, 121.48, 31.23) == pytest.approx(90, abs=0.1)
    assert geo.azimuth_deg(121.47, 31.23, 121.47, 31.22) == pytest.approx(180, abs=0.1)
    assert geo.azimuth_deg(121.47, 31.23, 121.46, 31.23) == pytest.approx(270, abs=0.1)
