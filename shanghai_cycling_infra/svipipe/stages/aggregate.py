"""Stage 6: views -> sampling points -> OSM ways.

Point level: mean Elo (and Bradley-Terry) per dimension and version over the
scored views of a panorama; mean GVI, SVF, enclosure, openness over all its
views; its separation class. Way level: the same averaged over the points on
each OSM way, with point counts and separation-class shares.

Output (`06_aggregate/`): points.parquet, ways.parquet, ways.gpkg (WGS84).
"""
from __future__ import annotations

import logging

import geopandas as gpd
import pandas as pd

from svipipe.config import Config
from svipipe.cv.separation import EPB_CLASSES
from svipipe.manifest import write_manifest
from svipipe.roads import load_roads

log = logging.getLogger(__name__)
STAGE = "06_aggregate"
CV_COLS = ["gvi", "svf", "enclosure", "openness"]


def run(cfg: Config) -> dict:
    w = cfg.work_dir
    pts = pd.read_parquet(w / "01_snap" / "points.parquet")
    keep = [c for c in ["pano_id", "lon", "lat", "road_osm_id", "highway", "road_name", "in_area",
                        "near_elevated", "match_type", "bearing_deg"] if c in pts.columns]
    P = pts[keep].drop_duplicates("pano_id").set_index("pano_id")
    score_cols: list[str] = []
    f = w / "05_mllm" / "scores.parquet"
    if f.exists():
        s = pd.read_parquet(f)
        s["key"] = s["dimension"] + "__" + s["version"]
        g = s.groupby(["pano_id", "key"]).agg(elo=("elo", "mean"), bt=("bt", "mean"), games=("games", "sum"))
        wide = g.unstack("key")
        wide.columns = [k if stat == "elo" else f"{k}__{stat}" for stat, k in wide.columns]
        score_cols = [c for c in wide.columns if not c.endswith("__games")]
        P = P.join(wide, how="left")
    f = w / "03_cv" / "segmentation.parquet"
    if f.exists():
        seg = pd.read_parquet(f).groupby("pano_id")[CV_COLS].mean().add_prefix("cv_")
        P = P.join(seg, how="left")
    f = w / "03_cv" / "separation.parquet"
    if f.exists():
        sep = pd.read_parquet(f).drop_duplicates("pano_id").set_index("pano_id")[["sep_class", "sep_conf"]]
        P = P.join(sep, how="left")
    P = P.reset_index()
    st = cfg.stage_dir(STAGE)
    P.to_parquet(st / "points.parquet", index=False)

    counts = {"points": len(P)}
    if "road_osm_id" in P.columns and (P["road_osm_id"] >= 0).any():
        on = P[P["road_osm_id"] >= 0]
        num = [c for c in score_cols + [f"cv_{c}" for c in CV_COLS] if c in on.columns]
        agg = on.groupby("road_osm_id")[num].mean() if num else pd.DataFrame(index=on["road_osm_id"].unique())
        agg["n_points"] = on.groupby("road_osm_id").size()
        if "sep_class" in on.columns:
            shares = pd.crosstab(on["road_osm_id"], on["sep_class"], normalize="index")
            for c in EPB_CLASSES:
                agg[f"sep_share_{c}"] = shares[c] if c in shares.columns else 0.0
            agg["sep_modal"] = on.groupby("road_osm_id")["sep_class"].agg(
                lambda x: x.mode().iloc[0] if x.notna().any() else None)
        agg = agg.reset_index()
        agg.to_parquet(st / "ways.parquet", index=False)
        roads = load_roads(cfg.path("roads", must_exist=True), cfg.metric_epsg)
        roads = roads[roads["osm_id"].isin(agg["road_osm_id"])][["osm_id", "highway", "name", "geometry"]]
        gdf = gpd.GeoDataFrame(agg.merge(roads, left_on="road_osm_id", right_on="osm_id", how="inner"),
                               geometry="geometry", crs=cfg.metric_epsg).to_crs(4326)
        gdf.to_file(st / "ways.gpkg", driver="GPKG", engine="pyogrio")
        counts["ways"] = len(agg)
    write_manifest(st, STAGE, "complete", counts=counts)
    log.info("aggregate: %s", counts)
    return counts
