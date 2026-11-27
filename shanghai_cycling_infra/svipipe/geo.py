"""Coordinate helpers: Chinese map datums and road bearings.

Baidu uses BD-09, Amap and most Chinese apps GCJ-02, OSM WGS84. The GCJ-02
formulas below are the widely used public approximation of the official
offset (good to about 1 m); `gcj02_to_wgs84` inverts them iteratively.
All functions take scalars or numpy arrays.
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod, Transformer

SUPPORTED = ("wgs84", "gcj02", "bd09")

_A = 6378245.0
_EE = 0.00669342162296594323
_X_PI = np.pi * 3000.0 / 180.0
GEOD = Geod(ellps="WGS84")


def _arr(v) -> np.ndarray:
    return np.asarray(v, dtype=np.float64)


def _gcj_offset(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = lon - 105.0, lat - 35.0
    dlat = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
            + (20.0 * np.sin(y * np.pi) + 40.0 * np.sin(y / 3.0 * np.pi)) * 2.0 / 3.0
            + (160.0 * np.sin(y / 12.0 * np.pi) + 320.0 * np.sin(y * np.pi / 30.0)) * 2.0 / 3.0)
    dlon = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
            + (20.0 * np.sin(x * np.pi) + 40.0 * np.sin(x / 3.0 * np.pi)) * 2.0 / 3.0
            + (150.0 * np.sin(x / 12.0 * np.pi) + 300.0 * np.sin(x / 30.0 * np.pi)) * 2.0 / 3.0)
    radlat = lat / 180.0 * np.pi
    magic = 1.0 - _EE * np.sin(radlat) ** 2
    sqrtmagic = np.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1.0 - _EE)) / (magic * sqrtmagic) * np.pi)
    dlon = (dlon * 180.0) / (_A / sqrtmagic * np.cos(radlat) * np.pi)
    return dlon, dlat


def wgs84_to_gcj02(lon, lat):
    lon, lat = _arr(lon), _arr(lat)
    dlon, dlat = _gcj_offset(lon, lat)
    return lon + dlon, lat + dlat


def gcj02_to_wgs84(lon, lat, iterations: int = 6):
    lon, lat = _arr(lon), _arr(lat)
    wlon, wlat = lon.copy(), lat.copy()
    for _ in range(iterations):
        glon, glat = wgs84_to_gcj02(wlon, wlat)
        wlon = wlon - (glon - lon)
        wlat = wlat - (glat - lat)
    return wlon, wlat


def gcj02_to_bd09(lon, lat):
    lon, lat = _arr(lon), _arr(lat)
    z = np.sqrt(lon * lon + lat * lat) + 0.00002 * np.sin(lat * _X_PI)
    theta = np.arctan2(lat, lon) + 0.000003 * np.cos(lon * _X_PI)
    return z * np.cos(theta) + 0.0065, z * np.sin(theta) + 0.006


def bd09_to_gcj02(lon, lat):
    x, y = _arr(lon) - 0.0065, _arr(lat) - 0.006
    z = np.sqrt(x * x + y * y) - 0.00002 * np.sin(y * _X_PI)
    theta = np.arctan2(y, x) - 0.000003 * np.cos(x * _X_PI)
    return z * np.cos(theta), z * np.sin(theta)


def to_wgs84(lon, lat, crs: str):
    crs = crs.lower()
    if crs == "wgs84":
        return _arr(lon).copy(), _arr(lat).copy()
    if crs == "gcj02":
        return gcj02_to_wgs84(lon, lat)
    if crs == "bd09":
        return gcj02_to_wgs84(*bd09_to_gcj02(lon, lat))
    raise ValueError(f"unknown datum {crs!r}; expected one of {SUPPORTED}")


def from_wgs84(lon, lat, crs: str):
    crs = crs.lower()
    if crs == "wgs84":
        return _arr(lon).copy(), _arr(lat).copy()
    if crs == "gcj02":
        return wgs84_to_gcj02(lon, lat)
    if crs == "bd09":
        return gcj02_to_bd09(*wgs84_to_gcj02(lon, lat))
    raise ValueError(f"unknown datum {crs!r}; expected one of {SUPPORTED}")


def metric_transformer(epsg: int) -> Transformer:
    """WGS84 lon/lat -> projected metres."""
    return Transformer.from_crs(4326, epsg, always_xy=True)


def wgs84_transformer(epsg: int) -> Transformer:
    """Projected metres -> WGS84 lon/lat."""
    return Transformer.from_crs(epsg, 4326, always_xy=True)


def azimuth_deg(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Forward azimuth from point 1 to point 2, degrees clockwise from true north in [0, 360)."""
    az, _, _ = GEOD.inv(_arr(lon1), _arr(lat1), _arr(lon2), _arr(lat2))
    return np.mod(_arr(az), 360.0)
