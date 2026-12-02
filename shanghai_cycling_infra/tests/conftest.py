"""Shared fixtures: a toy road network near People's Square and coded panoramas."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svipipe import geo, imageio, synthetic  # noqa: E402
from svipipe.config import Config  # noqa: E402

EPSG = 32651
X0, Y0 = geo.metric_transformer(EPSG).transform(121.47, 31.23)

# osm_id: (highway, bridge or "tunnel", coordinates relative to (X0, Y0) in metres)
TOY_ROADS = {
    1: ("residential", None, [(-500, 0), (900, 0)]),         # west -> east
    2: ("secondary", None, [(300, 50), (300, 600)]),          # south -> north
    3: ("motorway", "yes", [(-500, 200), (900, 200)]),        # elevated expressway
    5: ("primary", None, [(-500, 205), (500, 205)]),          # street under the viaduct
    6: ("residential", None, [(2000, 0), (2500, 0)]),         # outside the study area
    7: ("footway", None, [(-500, -100), (500, -100)]),        # excluded class
    8: ("primary", "tunnel", [(-400, 0.5), (200, 0.5)]),      # tunnel under road 1: never matched
}
AREA = box(X0 - 600, Y0 - 300, X0 + 1000, Y0 + 700)

# name: (x offset, y offset, expected road, expectation)
TOY_POINTS = {
    "p1": (-200, 1.0, 1, "surface"),
    "p2": (100, -1.5, 1, "surface"),
    "p3": (301, 300, 2, "surface"),
    "p4": (0, 204, 5, "under_viaduct"),
    "p5": (700, 201, 3, "elevated_only"),
    "p6": (2200, 1.0, 6, "outside_area"),
}
PANO_W, PANO_H = 512, 256


@pytest.fixture(scope="session")
def toy_inputs(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("inputs")
    rows = []
    for osm_id, (hw, bridge, coords) in TOY_ROADS.items():
        line = LineString([(X0 + dx, Y0 + dy) for dx, dy in coords])
        rows.append({"osm_id": osm_id, "highway": hw, "name": f"road {osm_id}", "oneway": None,
                     "bridge": bridge if bridge != "tunnel" else None,
                     "tunnel": "yes" if bridge == "tunnel" else None,
                     "layer": {"yes": "1", "tunnel": "-1"}.get(bridge), "bicycle": None,
                     "geometry": line})
    roads = gpd.GeoDataFrame(rows, crs=EPSG).to_crs(4326)
    roads_path = d / "roads.parquet"
    roads.to_parquet(roads_path)
    area = gpd.GeoDataFrame({"layer": ["study_area", "buffer"]},
                            geometry=[AREA, AREA.buffer(500)], crs=EPSG).to_crs(4326)
    area_path = d / "area.gpkg"
    area.to_file(area_path, driver="GPKG")
    return {"roads": roads_path, "area": area_path}


def pano_name(dx: float, dy: float, datum: str = "bd09") -> str:
    lon, lat = geo.wgs84_transformer(EPSG).transform(X0 + dx, Y0 + dy)
    flon, flat = geo.from_wgs84(lon, lat, datum)
    return f"{float(flon):.6f}_{float(flat):.8f}.jpg"


@pytest.fixture()
def toy_panos(tmp_path) -> dict:
    """Coded panoramas at TOY_POINTS (BD-09 names) plus broken extras."""
    pano_dir = tmp_path / "panos"
    pano_dir.mkdir()
    img = synthetic.coded_panorama(PANO_W, PANO_H)
    names = {}
    for k, (key, (dx, dy, _, _)) in enumerate(TOY_POINTS.items()):
        names[key] = pano_name(dx, dy)
        imageio.write_jpeg(pano_dir / names[key], synthetic._unique(img, k), 95)
    names["blank"] = pano_name(-400, 0.5)
    imageio.write_jpeg(pano_dir / names["blank"], np.full((PANO_H, PANO_W, 3), 90, np.uint8), 95)
    names["corrupt"] = pano_name(400, 0.5)
    imageio.write_jpeg(pano_dir / names["corrupt"], synthetic._unique(img, 98), 95)
    raw = (pano_dir / names["corrupt"]).read_bytes()
    (pano_dir / names["corrupt"]).write_bytes(raw[: len(raw) // 3])
    names["unparsable"] = "IMG_0001.jpg"
    imageio.write_jpeg(pano_dir / names["unparsable"], synthetic._unique(img, 99), 95)
    # a byte-identical copy of p2 under a different (nearby) coordinate
    names["same_image"] = pano_name(150, -1.0)
    (pano_dir / names["same_image"]).write_bytes((pano_dir / names["p2"]).read_bytes())
    (pano_dir / "dup").mkdir()
    (pano_dir / "dup" / names["p1"]).write_bytes((pano_dir / names["p1"]).read_bytes())
    names["dup"] = "dup/" + names["p1"]
    return {"dir": pano_dir, "names": names}


@pytest.fixture()
def make_cfg(tmp_path, toy_inputs):
    def _make(pano_dir, **overrides) -> Config:
        data = {
            "run_name": "test",
            "paths": {"pano_dir": str(pano_dir), "work_dir": str(tmp_path / "work"),
                      "roads": str(toy_inputs["roads"]), "area": str(toy_inputs["area"])},
            "area": {"filter": {"layer": "study_area"}},
            "crs": {"filename_crs": "auto", "metric_epsg": EPSG},
            "audit": {"probe": True, "workers": 1, "expected_size": [PANO_W, PANO_H],
                      "min_bytes": 100, "blank_std": 4.0, "dark_mean": 15.0, "crs_sample": 1000},
            "snap": {"max_dist_m": 25, "elevated_search_m": 30, "bearing_window_m": 5,
                     "spacing_m": None,
                     "highway_include": ["motorway", "primary", "secondary", "residential"]},
            "views": {"orientation": "pano_relative", "select": "in_area",
                      "exclude_match_types": ["elevated"],
                      "views": [{"name": "y000", "yaw": 0, "pitch": 0, "fov": 90, "width": 128, "height": 64},
                                {"name": "y180", "yaw": 180, "pitch": 0, "fov": 90, "width": 128, "height": 64}],
                      "jpeg_quality": 95, "interpolation": "linear", "shard_chars": 2, "workers": 1},
            "orient_check": {"n": 4, "seed": 1},
            "mllm": {"base_url": "http://mock/v1", "model": "qwen-vl", "api_key": "EMPTY",
                     "timeout_s": 5, "max_retries": 2},
        }
        return Config(data).with_overrides(overrides)
    return _make
