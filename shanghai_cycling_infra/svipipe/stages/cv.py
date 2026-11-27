"""Stage 3: segmentation metrics per view and lane separation per panorama.

Output (`03_cv/`):
- segmentation.parquet: view_id, pano_id, view, shares of the 19 Cityscapes
  classes (`s_<class>`), gvi, svf, enclosure, openness;
- separation.parquet: pano_id, sep_class, sep_conf, p_<class>, backend.
Work is saved in chunks, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from svipipe import imageio
from svipipe.config import Config, stable_hash
from svipipe.cv.segment import CITYSCAPES, build_segmenter, class_shares, metrics
from svipipe.cv.separation import EPB_CLASSES, build_separator, make_strip
from svipipe.manifest import write_manifest

log = logging.getLogger(__name__)
STAGE = "03_cv"


def load_views(cfg: Config) -> pd.DataFrame:
    f = cfg.work_dir / "02_views" / "views.parquet"
    if not f.exists():
        raise SystemExit("[cv] no views yet: run `views` (or `register`) first")
    v = pd.read_parquet(f)
    return v[v["status"].isin(["rendered", "exists", "registered"])].reset_index(drop=True)


def view_path(cfg: Config, relpath: str) -> Path:
    p = Path(relpath)
    return p if p.is_absolute() else cfg.work_dir / "02_views" / relpath


def _chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield i // n, items[i:i + n]


def _run_parts(parts_dir: Path, key: dict, items: list, chunk: int, process) -> pd.DataFrame:
    """Process `items` in chunks, caching each chunk's DataFrame as a parquet part."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    chunks = list(_chunks(items, chunk))
    for i, ch in tqdm(chunks, desc=parts_dir.name, unit="chunk"):
        f = parts_dir / f"part_{i:05d}_{stable_hash({'key': key, 'items': ch}, 10)}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
            continue
        df = process(ch)
        df.to_parquet(f, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(cfg: Config, limit: int | None = None) -> dict:
    c = cfg.section("cv")
    device = str(c.get("device", "cuda"))
    views = load_views(cfg)
    if limit:
        keep = views["pano_id"].drop_duplicates().head(limit)
        views = views[views["pano_id"].isin(keep)].reset_index(drop=True)
    st = cfg.stage_dir(STAGE)
    threads = int(c.get("io_threads", 8))
    out = {}

    # ---- segmentation per view
    seg_cfg = c.get("segmentation") or {}
    seg_views = seg_cfg.get("views")
    sv = views if not seg_views else views[views["view"].isin(seg_views)]
    if (seg_cfg.get("backend") or "segformer") != "none" and len(sv):
        seg = build_segmenter(seg_cfg, device=device, models_dir=cfg.path("models_dir"))
        batch = int(seg_cfg.get("batch_size", 16))
        rec = sv[["view_id", "pano_id", "view", "relpath"]].to_dict("records")

        def process(ch):
            rows = []
            with ThreadPoolExecutor(max_workers=threads) as pool:
                imgs = list(pool.map(lambda r: _safe_read(view_path(cfg, r["relpath"])), ch))
            for b in range(0, len(ch), batch):
                part = [(r, im) for r, im in zip(ch[b:b + batch], imgs[b:b + batch]) if im is not None]
                if not part:
                    continue
                masks = seg.predict([im for _, im in part])
                for (r, _), m in zip(part, masks):
                    sh = class_shares(m)
                    rows.append({"view_id": r["view_id"], "pano_id": r["pano_id"], "view": r["view"],
                                 **{f"s_{k}": float(v) for k, v in zip(CITYSCAPES, sh)}, **metrics(sh)})
            return pd.DataFrame(rows)

        key = {"backend": seg.name, "model": seg_cfg.get("model"), "fp16": seg_cfg.get("fp16", True)}
        df = _run_parts(st / "_seg_parts", key, rec, int(c.get("chunk", 512)), process)
        df.to_parquet(st / "segmentation.parquet", index=False)
        out["segmentation"] = len(df)
        log.info("segmentation: %d views", len(df))

    # ---- lane separation per panorama (strip of its views, EPB style)
    sep_cfg = c.get("separation") or {}
    sep = build_separator(sep_cfg, device=device, mllm_cfg=cfg.section("mllm"),
                          models_dir=cfg.path("models_dir"))
    if sep is not None:
        order = sep_cfg.get("strip_views") or ["front", "right", "back", "left"]
        have = views[views["view"].isin(order)]
        groups = [(pid, g.set_index("view")["relpath"].to_dict()) for pid, g in have.groupby("pano_id")]
        groups = [(pid, rel) for pid, rel in groups if all(v in rel for v in order)]
        batch = int(sep_cfg.get("batch_size", 16))

        def process_sep(ch):
            rows = []
            with ThreadPoolExecutor(max_workers=threads) as pool:
                strips = list(pool.map(lambda g: _strip(cfg, g[1], order), ch))
            for b in range(0, len(ch), batch):
                part = [(g, s) for g, s in zip(ch[b:b + batch], strips[b:b + batch]) if s is not None]
                if not part:
                    continue
                for (g, _), r in zip(part, sep.predict([s for _, s in part])):
                    probs = r.get("probs") or {}
                    rows.append({"pano_id": g[0], "sep_class": r.get("label"),
                                 "sep_conf": float(max(probs.values())) if probs else np.nan,
                                 **{f"p_{k}": float(probs.get(k, 0.0)) for k in EPB_CLASSES},
                                 "backend": sep.name})
            return pd.DataFrame(rows)

        key = {"backend": sep.name, "weights": sep_cfg.get("weights"), "order": order}
        df = _run_parts(st / "_sep_parts", key, groups, int(c.get("chunk", 512)), process_sep)
        df.to_parquet(st / "separation.parquet", index=False)
        out["separation"] = len(df)
        if len(df):
            log.info("separation: %d panoramas, classes %s", len(df),
                     df["sep_class"].value_counts(dropna=False).to_dict())
    write_manifest(st, STAGE, "complete", settings={"cv": c}, counts=out)
    return out


def _safe_read(path: Path):
    try:
        return imageio.read_bgr(path)
    except Exception as e:
        log.warning("cannot read %s: %s", path, e)
        return None


def _strip(cfg: Config, rel: dict, order: list[str]):
    imgs = [_safe_read(view_path(cfg, rel[v])) for v in order]
    if any(i is None for i in imgs):
        return None
    return make_strip(imgs)
