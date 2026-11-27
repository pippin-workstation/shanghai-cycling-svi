"""Stage 4: Geographical Context Database, in the EPB prompt format.

Per view: the semantic shares, separation type and (optionally) POI counts
around the panorama, plus the exact text lines the EPB prompt engine would
insert (`PromptEngineService.formatSemanticData` / `formatSafetyData`).

POI: EPB's Java prompts carry no POI, but the EPB paper (and its Fig S2) use
500 m POI counts for Accessibility. `context.poi.enabled` adds them; the POI
line is a reconstruction, not EPB code.

Output (`04_context/context.parquet`).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from svipipe import geo
from svipipe.config import Config, resolve_path
from svipipe.cv.separation import SAFETY_TAG, ZH_LABEL
from svipipe.manifest import write_manifest
from svipipe.stages.cv import load_views

log = logging.getLogger(__name__)
STAGE = "04_context"
POI_ZH = {"business": "公司企业", "transportation": "交通设施", "government": "政府机构",
          "residence": "住宅区", "shopping": "购物", "education": "教育", "office": "写字楼",
          "medical": "医疗", "tourism": "旅游景点", "culture": "文化", "sports": "体育"}


def _pct(v) -> str:
    """Java String.format("%.1f%%", value * 100); missing -> 0%."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "0%"
    return "0%" if not np.isfinite(f) else f"{f * 100:.1f}%"


def semantic_text(row) -> str:
    """EPB formatSemanticData (shares of road, building, vegetation, sky, sidewalk, car + tags)."""
    s = (f"道路占比: {_pct(row.get('s_road'))}, 建筑占比: {_pct(row.get('s_building'))}, "
         f"绿化占比: {_pct(row.get('s_vegetation'))}, 天空占比: {_pct(row.get('s_sky'))}, "
         f"人行道占比: {_pct(row.get('s_sidewalk'))}, 车辆占比: {_pct(row.get('s_car'))}")
    veg = float(row.get("s_vegetation") or 0.0)
    s += " [高绿化率]" if veg > 0.3 else (" [中等绿化率]" if veg > 0.15 else " [低绿化率]")
    bld = float(row.get("s_building") or 0.0)
    sky = float(row.get("s_sky") or 0.0)
    if bld > 0.4 and sky < 0.3:
        s += " [紧密围合]"
    elif bld > 0.2 and sky < 0.5:
        s += " [适度围合]"
    else:
        s += " [开放空间]"
    return s


def safety_text(sep_class) -> str | None:
    """EPB formatSafetyData for the classifier label (width and quality are not measured)."""
    if not isinstance(sep_class, str) or sep_class not in ZH_LABEL:
        return None
    zh = ZH_LABEL[sep_class]
    return f"分隔类型: {zh} {SAFETY_TAG[zh]}"


def poi_text(counts: dict, radius_m: float) -> str:
    total = int(sum(counts.values()))
    parts = "、".join(f"{POI_ZH.get(k, k)}{int(v)}" for k, v in counts.items() if v)
    return f"周边{radius_m:g}米内POI共{total}个" + (f"（{parts}）" if parts else "")


def poi_counts(points: pd.DataFrame, poi_cfg: dict, epsg: int) -> pd.DataFrame:
    path = resolve_path(poi_cfg["path"])
    poi = pd.read_csv(path, encoding="utf-8-sig")
    lon_col = poi_cfg.get("lon_col", "wgs84_lng")
    lat_col = poi_cfg.get("lat_col", "wgs84_lat")
    cat_col = poi_cfg.get("category_col", "poi_category")
    cats = poi_cfg.get("categories") or sorted(poi[cat_col].dropna().unique())
    poi = poi[poi[cat_col].isin(cats)].dropna(subset=[lon_col, lat_col])
    datum = str(poi_cfg.get("datum", "wgs84"))
    lon, lat = geo.to_wgs84(poi[lon_col].to_numpy(float), poi[lat_col].to_numpy(float), datum)
    px, py = geo.metric_transformer(epsg).transform(lon, lat)
    radius = float(poi_cfg.get("radius_m", 500))
    out = pd.DataFrame({"pano_id": points["pano_id"].to_numpy()})
    q = np.c_[points["x"].to_numpy(float), points["y"].to_numpy(float)]
    for cat in cats:
        sel = (poi[cat_col] == cat).to_numpy()
        if not sel.any():
            out[f"poi_{cat}"] = 0
            continue
        tree = cKDTree(np.c_[px[sel], py[sel]])
        out[f"poi_{cat}"] = [len(ix) for ix in tree.query_ball_point(q, r=radius)]
    out["poi_total"] = out[[f"poi_{c}" for c in cats]].sum(axis=1)
    return out


def run(cfg: Config) -> pd.DataFrame:
    ctx = cfg.section("context")
    views = load_views(cfg)
    st = cfg.stage_dir(STAGE)
    df = views[["view_id", "pano_id", "view"]].copy()
    seg_f = cfg.work_dir / "03_cv" / "segmentation.parquet"
    if seg_f.exists():
        seg = pd.read_parquet(seg_f).drop(columns=["pano_id", "view"], errors="ignore")
        df = df.merge(seg, on="view_id", how="left")
        df["semantic_text"] = [semantic_text(r) if pd.notna(r.get("s_road")) else None
                               for r in df.to_dict("records")]
    else:
        log.warning("no 03_cv/segmentation.parquet: semantic context left empty")
        df["semantic_text"] = None
    sep_f = cfg.work_dir / "03_cv" / "separation.parquet"
    if sep_f.exists():
        sep = pd.read_parquet(sep_f)[["pano_id", "sep_class", "sep_conf"]]
        df = df.merge(sep, on="pano_id", how="left")
        df["safety_text"] = [safety_text(c) for c in df["sep_class"]]
    else:
        log.warning("no 03_cv/separation.parquet: separation context left empty")
        df["sep_class"] = None
        df["safety_text"] = None
    poi_cfg = ctx.get("poi") or {}
    if poi_cfg.get("enabled"):
        pts = pd.read_parquet(cfg.work_dir / "01_snap" / "points.parquet")[["pano_id", "x", "y"]]
        pts = pts[pts["pano_id"].isin(df["pano_id"])].drop_duplicates("pano_id")
        counts = poi_counts(pts, poi_cfg, cfg.metric_epsg)
        df = df.merge(counts, on="pano_id", how="left")
        cats = [c for c in counts.columns if c.startswith("poi_") and c != "poi_total"]
        radius = float(poi_cfg.get("radius_m", 500))
        df["poi_text"] = [poi_text({c[4:]: r[c] for c in cats}, radius) if pd.notna(r["poi_total"]) else None
                          for r in df.to_dict("records")]
    else:
        df["poi_text"] = None
    df.to_parquet(st / "context.parquet", index=False)
    counts = {"views": len(df), "with_semantic": int(df["semantic_text"].notna().sum()),
              "with_safety": int(df["safety_text"].notna().sum()),
              "with_poi": int(df["poi_text"].notna().sum())}
    write_manifest(st, STAGE, "complete", settings={"context": ctx}, counts=counts)
    log.info("context: %s", counts)
    return df
