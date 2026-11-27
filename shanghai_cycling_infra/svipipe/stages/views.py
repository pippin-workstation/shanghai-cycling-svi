"""Stage 2: render perspective views from the equirectangular panoramas.

EPB image unit (from the EPB anchors): 512x512, 90 deg FOV, pitch 0, looking
along the capture vehicle's heading ("_0", hood visible) or behind it ("_180").
In the 2022 Baidu panoramas the vehicle heading sits about +90 deg from the
panorama centre column, so views are measured from `forward_yaw_offset`.

Orientation modes (yaw 0 of a view spec means ...):
- `fixed_offset`: the panorama centre + `forward_yaw_offset` (vehicle heading;
  calibrate the offset with the `orient` stage);
- `road_axis`: the end of the road axis estimated per panorama by `orient`
  that lies nearest `forward_yaw_offset` (falls back to the offset when the
  road is not clear);
- `pano_relative`: the panorama centre column;
- `road_relative` / `absolute`: OSM bearing / compass north (both need a
  `pano_heading_deg` column from panorama metadata).

Output (`02_views/`): <view>/<shard>/<pano_id>.jpg, views.parquet,
_orient_check/page_*.jpg. Reruns skip views that already exist.
"""
from __future__ import annotations

import hashlib
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from svipipe import imageio, projection
from svipipe.config import Config, stable_hash
from svipipe.manifest import ensure_compatible, write_manifest

log = logging.getLogger(__name__)

STAGE = "02_views"
CHUNK = 32
_MAPS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def settings_of(cfg: Config) -> dict:
    v = cfg.section("views")
    keys = ("orientation", "forward_yaw_offset", "orient_min_strength", "views", "jpeg_quality",
            "interpolation", "shard_chars", "select", "exclude_match_types")
    return {k: v.get(k) for k in keys}


def shard_of(pano_id: str, n: int) -> str:
    return hashlib.md5(pano_id.encode("utf-8")).hexdigest()[:n] if n else ""


def view_relpath(view: str, pano_id: str, shard_chars: int) -> str:
    shard = shard_of(pano_id, shard_chars)
    return f"{view}/{shard}/{pano_id}.jpg" if shard else f"{view}/{pano_id}.jpg"


def selected_points(cfg: Config) -> pd.DataFrame:
    """Panoramas to render: matched, kept by thinning, inside the area (by default)."""
    v = cfg.section("views")
    pts = pd.read_parquet(cfg.work_dir / "01_snap" / "points.parquet")
    mask = pts["matched"] & pts["keep"]
    if (v.get("select") or "in_area") == "in_area":
        mask &= pts["in_area"]
    exclude = v.get("exclude_match_types") or []
    if exclude:
        mask &= ~pts["match_type"].isin(exclude)
    return pts[mask].reset_index(drop=True)


def _wrap180(d: np.ndarray) -> np.ndarray:
    return (np.asarray(d, dtype=float) + 180.0) % 360.0 - 180.0


def forward_from_axis(axis_yaw: np.ndarray, strength: np.ndarray, prior: float,
                      min_strength: float) -> np.ndarray:
    """Pick the end of each road axis nearest the prior forward yaw; prior if the axis is weak."""
    axis_yaw = np.asarray(axis_yaw, dtype=float)
    ends = np.stack([_wrap180(axis_yaw), _wrap180(axis_yaw + 180.0)], axis=1)
    dist = np.abs(_wrap180(ends - prior))
    best = ends[np.arange(len(ends)), np.argmin(dist, axis=1)]
    ok = np.isfinite(axis_yaw) & (np.nan_to_num(strength, nan=-1.0) >= min_strength)
    return np.where(ok, best, prior)


def yaw_offsets(cfg: Config, pts: pd.DataFrame) -> np.ndarray:
    """Yaw to add to each view's yaw so that it is measured from the panorama centre."""
    v = cfg.section("views")
    orientation = v.get("orientation") or "pano_relative"
    prior = float(v.get("forward_yaw_offset") or 0.0)
    if orientation == "pano_relative":
        return np.zeros(len(pts))
    if orientation == "fixed_offset":
        return np.full(len(pts), prior)
    if orientation == "road_axis":
        f = cfg.work_dir / "02a_orient" / "orientation.parquet"
        if not f.exists():
            raise SystemExit("[views] orientation 'road_axis' needs `svipipe orient` first "
                             "(02a_orient/orientation.parquet)")
        o = pts[["pano_id"]].merge(pd.read_parquet(f), on="pano_id", how="left")
        return forward_from_axis(o["axis_yaw"].to_numpy(), o["axis_strength"].to_numpy(), prior,
                                 float(v.get("orient_min_strength") or 0.1))
    if orientation not in ("road_relative", "absolute"):
        raise SystemExit(f"[views] unknown orientation {orientation!r}")
    if "pano_heading_deg" not in pts.columns or pts["pano_heading_deg"].isna().any():
        raise SystemExit(f"[views] orientation '{orientation}' needs panorama headings "
                         "(pano_heading_deg) from metadata")
    heading = pts["pano_heading_deg"].to_numpy(dtype=float)
    if orientation == "absolute":
        return -heading
    return pts["bearing_deg"].to_numpy(dtype=float) - heading


def _maps(pano_w: int, pano_h: int, spec: dict):
    key = (pano_w, pano_h, int(spec["width"]), int(spec["height"]), float(spec["fov"]),
           float(spec.get("pitch", 0.0)))
    if key not in _MAPS:
        _MAPS[key] = projection.view_maps(*key)
    return _MAPS[key]


def _render_chunk(tasks: list[tuple[str, str, float]], out_root: str, specs: list[dict],
                  settings: dict, overwrite: bool) -> list[dict]:
    out_root = Path(out_root)
    shard_chars = int(settings.get("shard_chars") or 0)
    quality = int(settings.get("jpeg_quality") or 95)
    interp = settings.get("interpolation") or "linear"
    rows = []
    for pano_id, src, yaw_offset in tasks:
        targets = [(spec, view_relpath(spec["name"], pano_id, shard_chars)) for spec in specs]
        todo = [(spec, rel) for spec, rel in targets if overwrite or not (out_root / rel).exists()]
        status = "exists"
        if todo:
            try:
                pano = imageio.read_bgr(src)
                h, w = pano.shape[:2]
                for spec, rel in todo:
                    mx, my = _maps(w, h, spec)
                    yaw = (float(spec["yaw"]) + yaw_offset) % 360.0
                    img = projection.render(pano, projection.shift_yaw(mx, w, yaw), my, interp)
                    imageio.write_jpeg(out_root / rel, img, quality)
                status = "rendered"
            except Exception as e:
                status = f"error: {type(e).__name__}: {e}"[:300]
        for spec, rel in targets:
            rows.append({
                "view_id": f"{pano_id}__{spec['name']}", "pano_id": pano_id, "view": spec["name"],
                "yaw_view": float(spec["yaw"]),
                "yaw_from_centre": (float(spec["yaw"]) + yaw_offset) % 360.0,
                "pitch": float(spec.get("pitch", 0.0)), "fov": float(spec["fov"]),
                "width": int(spec["width"]), "height": int(spec["height"]),
                "relpath": rel, "status": status,
            })
    return rows


def run(cfg: Config, limit: int | None = None, workers: int | None = None,
        force: bool = False) -> pd.DataFrame:
    v = cfg.section("views")
    specs = v.get("views") or []
    if not specs:
        raise SystemExit("[views] views.views is empty")
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise SystemExit("[views] view names must be unique")
    pano_dir = cfg.path("pano_dir", must_exist=True)
    settings = settings_of(cfg)
    h = stable_hash(settings)
    st = cfg.stage_dir(STAGE)
    same = ensure_compatible(st, STAGE, h, force)
    overwrite = force or not same
    write_manifest(st, STAGE, "running", settings=settings, settings_hash=h)

    pts = selected_points(cfg)
    if limit:
        pts = pts.head(limit)
    offsets = yaw_offsets(cfg, pts)
    tasks = [(pid, str(pano_dir / rel), float(off))
             for pid, rel, off in zip(pts["pano_id"], pts["relpath"], offsets)]
    chunks = [tasks[i:i + CHUNK] for i in range(0, len(tasks), CHUNK)]
    n_workers = int(workers or v.get("workers", 4))
    log.info("rendering %d views for %d panoramas with %d workers",
             len(tasks) * len(specs), len(tasks), n_workers)

    rows: list[dict] = []
    if n_workers <= 1 or len(chunks) <= 1:
        for ch in tqdm(chunks, desc="views", unit="chunk"):
            rows += _render_chunk(ch, str(st), specs, settings, overwrite)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_render_chunk, ch, str(st), specs, settings, overwrite) for ch in chunks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="views", unit="chunk"):
                rows += fut.result()

    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["pano_id", "view"], ignore_index=True)
    df.to_parquet(st / "views.parquet", index=False)
    status = df["status"].str.split(":").str[0].value_counts().to_dict() if len(df) else {}
    counts = {"panoramas": len(tasks), "views": len(df), **{f"status_{k}": int(c) for k, c in status.items()}}
    write_manifest(st, STAGE, "complete", settings=settings, settings_hash=h, counts=counts)
    n_err = int(df["status"].str.startswith("error").sum()) if len(df) else 0
    if n_err:
        log.warning("%d views failed; see the status column of views.parquet", n_err)
    log.info("views done: %s", counts)
    return df


# ---------------------------------------------------------------- orientation check
def _label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.6) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _tile(pano: np.ndarray, row, specs: list[dict], yaw_offset: float, width: int = 1200) -> np.ndarray:
    small = cv2.resize(pano, (width, width // 2), interpolation=cv2.INTER_AREA)
    for k, lab in enumerate(["-180", "-90", "0 = centre", "+90"]):
        x = int(round(k * width / 4))
        cv2.line(small, (x, 0), (x, width // 2 - 1), (0, 255, 255), 2)
        _label(small, lab, (x + 6, 24))
    header = np.full((44, width, 3), 255, np.uint8)
    bearing = "nan" if not np.isfinite(row.bearing_deg) else f"{row.bearing_deg:.0f}"
    text = (f"{row.pano_id} | OSM way bearing {bearing} deg | {row.highway} | oneway={row.oneway}"
            f" | snap {row.snap_dist_m:.1f} m | near_elevated={bool(row.near_elevated)}")
    cv2.putText(header, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    tw = width // len(specs)
    views = []
    for spec in specs:
        img = projection.render_view(pano, (float(spec["yaw"]) + yaw_offset) % 360.0, float(spec["fov"]),
                                     int(spec["width"]), int(spec["height"]), float(spec.get("pitch", 0.0)))
        th = int(round(tw * int(spec["height"]) / int(spec["width"])))
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        _label(img, f"{spec['name']} (yaw {float(spec['yaw']):g})", (6, 20), 0.5)
        views.append(img)
    th = max(v.shape[0] for v in views)
    views = [np.pad(v, ((0, th - v.shape[0]), (0, 0), (0, 0)), constant_values=255) for v in views]
    strip = np.hstack(views)
    strip = np.pad(strip, ((0, 0), (0, width - strip.shape[1]), (0, 0)), constant_values=255)
    sep = np.full((16, width, 3), 255, np.uint8)
    return np.vstack([header, small, strip, sep])


def orient_check(cfg: Config, n: int | None = None, per_page: int = 3) -> list[Path]:
    """Contact sheets: panorama with yaw guides plus the configured views.

    Look whether yaw 0 (centre) runs along the road and whether that matches
    the OSM bearing; this decides whether pano_relative views can stand in
    for the EPB headings.
    """
    o = cfg.section("orient_check")
    n = int(n or o.get("n", 24))
    pano_dir = cfg.path("pano_dir", must_exist=True)
    specs = cfg.section("views").get("views") or []
    pts = selected_points(cfg)
    if pts.empty:
        raise SystemExit("[orient-check] no panoramas selected; run audit and snap first")
    sample = pts.sample(min(n, len(pts)), random_state=int(o.get("seed", 42))).reset_index(drop=True)
    offsets = yaw_offsets(cfg, sample)
    out = cfg.stage_dir(STAGE) / "_orient_check"
    out.mkdir(parents=True, exist_ok=True)
    tiles, pages = [], []
    for row, off in zip(sample.itertuples(), offsets):
        try:
            pano = imageio.read_bgr(pano_dir / row.relpath)
        except Exception as e:
            log.warning("skip %s: %s", row.pano_id, e)
            continue
        tiles.append(_tile(pano, row, specs, float(off)))
    for i in range(0, len(tiles), per_page):
        page = out / f"page_{i // per_page + 1:02d}.jpg"
        imageio.write_jpeg(page, np.vstack(tiles[i:i + per_page]), 85)
        pages.append(page)
    log.info("orientation check: %d panoramas on %d pages in %s", len(tiles), len(pages), out)
    return pages
