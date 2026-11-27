"""Register ready-made view images (e.g. the EPB anchors) as pipeline items.

Each image becomes one view: view_id = pano_id = file stem, coordinates from
the leading `<lon>_<lat>`, view name from a trailing heading suffix (EPB:
`_0` = front, `_180` = back). Images are copied into 02_views/registered/
(re-encoded to JPEG when the file is not one), and minimal 01_snap points are
written so that context (POI), mllm and qa can run on them.
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

from svipipe import geo, imageio
from svipipe.config import Config, resolve_path
from svipipe.manifest import write_manifest

log = logging.getLogger(__name__)
COORD = re.compile(r"^(?P<lon>\d{2,3}\.\d+)_(?P<lat>\d{1,2}\.\d+)")


def run(cfg: Config, images: str | None = None, view_map: dict | None = None) -> pd.DataFrame:
    r = cfg.section("register")
    src = resolve_path(images or r.get("images") or "")
    if not src.is_dir():
        raise SystemExit(f"[register] image folder not found: {src}")
    view_map = {str(k): v for k, v in (view_map or r.get("view_map") or {"0": "front", "180": "back"}).items()}
    datum = str(r.get("datum", "wgs84"))
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out = cfg.stage_dir("02_views")
    dst_dir = out / "registered"
    dst_dir.mkdir(parents=True, exist_ok=True)
    views, points = [], []
    to_m = geo.metric_transformer(cfg.metric_epsg)
    for f in files:
        stem = f.stem
        m = COORD.match(stem)
        lon_raw, lat_raw = (float(m["lon"]), float(m["lat"])) if m else (float("nan"), float("nan"))
        view = view_map.get(stem.rsplit("_", 1)[-1], "front")
        dst = dst_dir / f"{stem}.jpg"
        with Image.open(f) as im:
            fmt, (w, h) = im.format, im.size
        if fmt == "JPEG":
            shutil.copyfile(f, dst)
        else:
            imageio.write_jpeg(dst, imageio.read_bgr(f), 95)
        lon, lat = geo.to_wgs84(lon_raw, lat_raw, datum)
        x, y = to_m.transform(lon, lat)
        views.append({"view_id": stem, "pano_id": stem, "view": view, "yaw_view": float("nan"),
                      "yaw_from_centre": float("nan"), "pitch": 0.0, "fov": float("nan"),
                      "width": w, "height": h, "relpath": f"registered/{stem}.jpg", "status": "registered"})
        points.append({"pano_id": stem, "relpath": str(f), "lon": float(lon), "lat": float(lat),
                       "x": float(x), "y": float(y), "matched": False, "match_type": "none",
                       "road_osm_id": -1, "in_area": True, "keep": True})
    vdf = pd.DataFrame(views)
    vdf.to_parquet(out / "views.parquet", index=False)
    snap = cfg.stage_dir("01_snap")
    pd.DataFrame(points).to_parquet(snap / "points.parquet", index=False)
    write_manifest(out, "02_views", "complete", settings={"register": {"images": str(src), "view_map": view_map}},
                   counts={"registered": len(vdf)})
    log.info("registered %d images from %s (%s)", len(vdf), src, vdf["view"].value_counts().to_dict())
    return vdf
