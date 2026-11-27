"""Stage 2a: estimate where the road runs in each panorama.

Segments a reduced equirectangular panorama and finds the road axis (see
`svipipe.cv.orient`). Two uses:
- calibration (`--sample N`): the axial mean over a sample tells the constant
  offset between the panorama centre and the capture vehicle's heading, i.e.
  `views.forward_yaw_offset`;
- per-panorama orientation (no `--sample`): `views.orientation: road_axis`
  then aligns views with each panorama's own road axis.

Output (`02a_orient/`): orientation.parquet, calibration.md, axis_hist.png.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from svipipe.config import Config
from svipipe.cv.orient import axial_mean, road_axis
from svipipe.cv.segment import build_segmenter
from svipipe.manifest import now, write_manifest
from svipipe.stages.views import selected_points

log = logging.getLogger(__name__)
STAGE = "02a_orient"


def _read_reduced(path: str, width: int) -> np.ndarray | None:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_4)   # JPEG decoded at 1/4 scale: fast
    if img is None:
        return None
    if img.shape[1] != width:
        img = cv2.resize(img, (width, width // 2), interpolation=cv2.INTER_AREA)
    return img


def run(cfg: Config, sample: int | None = None, limit: int | None = None) -> pd.DataFrame:
    o = cfg.section("orient")
    c = cfg.section("cv")
    width = int(o.get("pano_width", 1024))
    batch = int(o.get("batch_size", 8))
    pano_dir = cfg.path("pano_dir", must_exist=True)
    pts = selected_points(cfg)
    if sample:
        pts = pts.sample(min(sample, len(pts)), random_state=int(o.get("seed", 0)))
    if limit:
        pts = pts.head(limit)
    pts = pts.reset_index(drop=True)
    seg = build_segmenter(c.get("segmentation") or {}, device=str(c.get("device", "cuda")),
                          models_dir=cfg.path("models_dir"))
    band = tuple(o.get("band_deg", [-15.0, -1.0]))
    rows = []
    paths = [str(pano_dir / r) for r in pts["relpath"]]
    with ThreadPoolExecutor(max_workers=int(o.get("io_threads", 8))) as pool:
        for start in tqdm(range(0, len(paths), batch), desc="orient", unit="batch"):
            ids = pts["pano_id"].iloc[start:start + batch].tolist()
            imgs = list(pool.map(lambda p: _read_reduced(p, width), paths[start:start + batch]))
            good = [(i, im) for i, im in zip(ids, imgs) if im is not None]
            masks = seg.predict([im for _, im in good]) if good else []
            for (pid, _), m in zip(good, masks):
                yaw, strength = road_axis(m, band_deg=band)
                rows.append({"pano_id": pid, "axis_yaw": yaw, "axis_strength": strength})
            rows += [{"pano_id": i, "axis_yaw": np.nan, "axis_strength": 0.0}
                     for i, im in zip(ids, imgs) if im is None]
    df = pd.DataFrame(rows)
    st = cfg.stage_dir(STAGE)
    name = "calibration_sample.parquet" if sample else "orientation.parquet"
    df.to_parquet(st / name, index=False)
    summary = _calibrate(cfg, df, st)
    write_manifest(st, STAGE, "complete", settings={"orient": o, "segmentation": c.get("segmentation")},
                   counts={"panoramas": len(df)}, extra={"calibration": summary})
    return df


def _calibrate(cfg: Config, df: pd.DataFrame, st) -> dict:
    v = cfg.section("views")
    prior = float(v.get("forward_yaw_offset") or 90.0)
    min_strength = float(v.get("orient_min_strength") or 0.1)
    strong = df[df["axis_strength"] >= min_strength]
    mean, R = axial_mean(strong["axis_yaw"].to_numpy())
    ends = np.array([mean, mean + 180.0])
    ends = (ends + 180.0) % 360.0 - 180.0
    forward = float(ends[np.argmin(np.abs((ends - prior + 180.0) % 360.0 - 180.0))]) if np.isfinite(mean) else np.nan
    dev = np.abs(((strong["axis_yaw"] - mean) + 90.0) % 180.0 - 90.0) if np.isfinite(mean) else pd.Series(dtype=float)
    summary = {"n": int(len(df)), "n_strong": int(len(strong)), "axial_mean_deg": mean,
               "resultant_length": R, "suggested_forward_yaw_offset": forward,
               "share_within_15deg": float((dev <= 15).mean()) if len(dev) else np.nan}
    lines = [
        "# Panorama orientation", "",
        f"- written {now()}; {len(df)} panoramas, {len(strong)} with a clear road "
        f"(strength >= {min_strength})",
        f"- road axis relative to the panorama centre: axial mean {mean:.1f} deg, "
        f"resultant length R = {R:.2f} (1 = every panorama the same)",
        f"- share within 15 deg of the mean: {summary['share_within_15deg']:.1%}",
        f"- suggested `views.forward_yaw_offset`: **{forward:.0f}** (end of the axis nearest the "
        f"current prior {prior:g}; the prior picks front over back)", "",
        "A high R means one fixed offset fits the data (`orientation: fixed_offset`). A low R or "
        "several clusters means the offset varies; then run `orient` without `--sample` and use "
        "`orientation: road_axis`.",
    ]
    (st / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
        ax.hist(strong["axis_yaw"], bins=36, range=(-90, 90), color="#4a6fa5")
        ax.set_xlabel("road axis yaw from panorama centre (deg, mod 180)")
        ax.set_ylabel("panoramas")
        fig.tight_layout()
        fig.savefig(st / "axis_hist.png")
        plt.close(fig)
    except Exception as e:  # plotting is optional
        log.warning("histogram not written: %s", e)
    log.info("orientation: axial mean %.1f deg, R=%.2f, suggested forward_yaw_offset %.0f",
             mean, R, forward)
    return summary
