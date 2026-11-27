"""Synthetic panoramas for tests and the smoke test.

`coded_panorama` stores each pixel's direction in its colour: red encodes
longitude (theta, -180..180 deg from left to right), green encodes latitude
(phi, +90 at the top to -90 at the bottom). A rendered view can then be
checked numerically. `make_dataset` writes such panoramas under file names
that mimic the real data (`<lon>_<lat>.jpg` in a chosen datum) at points on
real road centrelines, plus a few deliberately broken files.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from svipipe import geo, imageio


def coded_panorama(width: int = 4096, height: int = 2048, markers: bool = False) -> np.ndarray:
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    red = np.tile(np.round(x * 255.0), (height, 1))
    green = np.tile(np.round((1.0 - y) * 255.0)[:, None], (1, width))
    blue = np.full((height, width), 128.0)
    img = np.dstack([blue, green, red]).astype(np.uint8)
    if markers:  # visual aids for the orientation sheets; tests use markers=False
        for deg in range(-180, 180, 45):
            cx = int((deg + 180) / 360 * width)
            img[:, max(cx - 2, 0):cx + 2] = (255, 255, 255)
        img[height // 2 - 2:height // 2 + 2, :] = (0, 0, 0)
        s = width / 4096
        for deg, label in ((0, "FRONT"), (90, "RIGHT"), (-90, "LEFT"), (-178, "BACK"), (178, "BACK")):
            cx = int((deg + 180) / 360 * width)
            cv2.putText(img, label, (cx - int(150 * s), int(height * 0.35)), cv2.FONT_HERSHEY_SIMPLEX,
                        3.0 * s, (255, 255, 255), max(1, int(8 * s)), cv2.LINE_AA)
    return img


def decode_direction(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(theta, phi) in degrees encoded by `coded_panorama`."""
    theta = bgr[..., 2].astype(np.float64) / 255.0 * 360.0 - 180.0
    phi = bgr[..., 1].astype(np.float64) / 255.0 * 180.0 - 90.0
    return theta, phi


def _unique(img: np.ndarray, k: int) -> np.ndarray:
    """Copy with an index-dependent patch at the nadir, so files differ byte-wise."""
    out = img.copy()
    h, w = out.shape[:2]
    s = max(4, w // 128)
    rng = np.random.default_rng(1000 + k)
    out[h - 2 * s:h - s, s:5 * s] = rng.integers(0, 256, size=(s, 4 * s, 3), dtype=np.uint8)
    return out


def _name(lon: float, lat: float, datum: str) -> str:
    flon, flat = geo.from_wgs84(lon, lat, datum)
    return f"{float(flon):.6f}_{float(flat):.8f}.jpg"


def make_dataset(out_dir: Path, roads_metric, area_metric, n: int, epsg: int,
                 filename_datum: str = "bd09", width: int = 4096, height: int = 2048,
                 seed: int = 0, extras: bool = True, quality: int = 85) -> pd.DataFrame:
    """Write `n` good panoramas on roads inside the area, plus broken extras.

    Each good panorama gets its own brightness factor (`truth`, 0.35-1.0), the
    quantity the mock MLLM server ranks by. Extras: one blank image, one
    truncated (corrupt) file, one unparsable name and one copy of the first
    panorama in a subfolder (duplicate). Returns the ground truth per file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cand = roads_metric
    if "elevated" in cand.columns:
        cand = cand[~cand["elevated"]]
    cand = cand[cand.geometry.length > 80]
    if area_metric is not None:
        cand = cand[cand.geometry.within(area_metric)]
    if cand.empty:
        raise ValueError("no roads longer than 80 m inside the area")
    picks = rng.choice(len(cand), size=n + 2, replace=len(cand) < n + 2)
    to_wgs = geo.wgs84_transformer(epsg)
    base = coded_panorama(width, height, markers=True)
    rows, positions = [], []
    for j in picks:
        line = cand.geometry.iloc[j]
        p = line.interpolate(rng.uniform(0.25, 0.75) * line.length)
        lon, lat = to_wgs.transform(p.x + rng.normal(0, 1.5), p.y + rng.normal(0, 1.5))
        positions.append((float(lon), float(lat), int(cand["osm_id"].iloc[j])))
    for k, (lon, lat, osm_id) in enumerate(positions[:n]):
        name = _name(lon, lat, filename_datum)
        truth = float(rng.uniform(0.35, 1.0))
        img = np.clip(_unique(base, k).astype(np.float32) * truth, 0, 255).astype(np.uint8)
        imageio.write_jpeg(out_dir / name, img, quality)
        rows.append({"relpath": name, "kind": "good", "lon": lon, "lat": lat, "road_osm_id": osm_id,
                     "truth": truth})
    if extras:
        lon, lat, osm_id = positions[n]
        name = _name(lon, lat, filename_datum)
        imageio.write_jpeg(out_dir / name, np.full((height, width, 3), 128, np.uint8), quality)
        rows.append({"relpath": name, "kind": "blank", "lon": lon, "lat": lat, "road_osm_id": osm_id})

        lon, lat, osm_id = positions[n + 1]
        name = _name(lon, lat, filename_datum)
        imageio.write_jpeg(out_dir / name, _unique(base, n + 1), quality)
        data = (out_dir / name).read_bytes()
        (out_dir / name).write_bytes(data[: len(data) * 2 // 5])
        rows.append({"relpath": name, "kind": "corrupt", "lon": lon, "lat": lat, "road_osm_id": osm_id})

        imageio.write_jpeg(out_dir / "IMG_0001.jpg", _unique(base, n + 2), quality)
        rows.append({"relpath": "IMG_0001.jpg", "kind": "unparsable", "lon": np.nan, "lat": np.nan,
                     "road_osm_id": -1})

        first = rows[0]["relpath"]
        (out_dir / "dup").mkdir(exist_ok=True)
        (out_dir / "dup" / first).write_bytes((out_dir / first).read_bytes())
        rows.append({"relpath": f"dup/{first}", "kind": "duplicate", "lon": rows[0]["lon"],
                     "lat": rows[0]["lat"], "road_osm_id": rows[0]["road_osm_id"]})
    return pd.DataFrame(rows)
