"""Stage 1: match panoramas to OSM roads, clip to the study area, thin them.

For each usable panorama:
- nearest surface road within `max_dist_m` (fallback: nearest elevated
  expressway; tunnels are never matched), its OSM id, class, name, the snap distance and the road's
  compass bearing at that point (direction in which the way is digitised);
- distance to the nearest elevated motorway/trunk: a small distance means the
  panorama may sit on the deck or under it, which 2-D matching cannot tell;
- whether it lies inside the study area;
- `keep`: optional thinning to one panorama per `spacing_m` along each OSM way
  (EPB sampled every 50 m).

Output (`01_snap/`): points.parquet, points_in_area.gpkg, report.md.
"""
from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from svipipe import geo
from svipipe.config import Config
from svipipe.manifest import git_commit, now, write_manifest
from svipipe.roads import load_area, load_roads

log = logging.getLogger(__name__)

STAGE = "01_snap"
_ATTRS = ["highway", "name", "oneway", "bicycle", "bridge", "layer"]


def nearest(geoms: np.ndarray, pts: np.ndarray, max_dist: float) -> tuple[np.ndarray, np.ndarray]:
    """Index of and distance to the nearest geometry within max_dist (-1 / NaN if none)."""
    idx = np.full(len(pts), -1, dtype=np.int64)
    dist = np.full(len(pts), np.nan)
    if len(geoms) == 0 or len(pts) == 0:
        return idx, dist
    tree = shapely.STRtree(geoms)
    (pi, ti), d = tree.query_nearest(pts, max_distance=max_dist, return_distance=True,
                                     all_matches=False)
    idx[pi] = ti
    dist[pi] = d
    return idx, dist


def road_bearing(lines: np.ndarray, pts: np.ndarray, window_m: float, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    """Position along each line and its compass bearing there (degrees from true north)."""
    along = shapely.line_locate_point(lines, pts)
    length = shapely.length(lines)
    p1 = shapely.line_interpolate_point(lines, np.clip(along - window_m, 0, length))
    p2 = shapely.line_interpolate_point(lines, np.clip(along + window_m, 0, length))
    x1, y1 = shapely.get_x(p1), shapely.get_y(p1)
    x2, y2 = shapely.get_x(p2), shapely.get_y(p2)
    bearing = np.full(len(pts), np.nan)
    good = np.isfinite(x1) & np.isfinite(x2) & (np.hypot(x2 - x1, y2 - y1) >= 0.5)
    if good.any():
        to_wgs = geo.wgs84_transformer(epsg)
        lon1, lat1 = to_wgs.transform(x1[good], y1[good])
        lon2, lat2 = to_wgs.transform(x2[good], y2[good])
        bearing[good] = geo.azimuth_deg(lon1, lat1, lon2, lat2)
    return along, bearing


def thin_along(road_ids: np.ndarray, along: np.ndarray, spacing: float) -> np.ndarray:
    """Keep the first point of each road, then every point >= spacing beyond the last kept one."""
    keep = np.zeros(len(road_ids), dtype=bool)
    valid = (road_ids >= 0) & np.isfinite(along)
    last_road, last_a = None, -np.inf
    for i in np.lexsort((along, road_ids)):
        if not valid[i]:
            continue
        if road_ids[i] != last_road or along[i] - last_a >= spacing:
            keep[i] = True
            last_road, last_a = road_ids[i], along[i]
    return keep


def run(cfg: Config, limit: int | None = None) -> pd.DataFrame:
    s = cfg.section("snap")
    epsg = cfg.metric_epsg
    index = pd.read_parquet(cfg.work_dir / "00_audit" / "index.parquet")
    pts = index.loc[index["ok"], ["pano_id", "relpath", "lon", "lat", "x", "y"]].reset_index(drop=True)
    if limit:
        pts = pts.head(limit)
    n = len(pts)
    log.info("snapping %d panoramas", n)

    max_dist = float(s.get("max_dist_m", 25))
    elev_r = float(s.get("elevated_search_m", 30))
    roads = load_roads(cfg.path("roads", must_exist=True), epsg, include=s.get("highway_include"))
    area = load_area(cfg.path("area", must_exist=True), epsg, cfg.section("area").get("filter"))
    P = shapely.points(pts["x"].to_numpy(), pts["y"].to_numpy())

    surf = roads[~roads["elevated"] & ~roads["underground"]].reset_index(drop=True)
    elev = roads[roads["elevated"]].reset_index(drop=True)
    i_s, d_s = nearest(surf.geometry.to_numpy(), P, max_dist)
    i_e, d_e = nearest(elev.geometry.to_numpy(), P, max(elev_r, max_dist))
    use_s = i_s >= 0
    use_e = ~use_s & (i_e >= 0) & (d_e <= max_dist)

    lines = np.full(n, None, dtype=object)
    lines[use_s] = surf.geometry.to_numpy()[i_s[use_s]]
    lines[use_e] = elev.geometry.to_numpy()[i_e[use_e]]
    road_id = np.full(n, -1, dtype=np.int64)
    road_id[use_s] = surf["osm_id"].to_numpy(dtype=np.int64)[i_s[use_s]]
    road_id[use_e] = elev["osm_id"].to_numpy(dtype=np.int64)[i_e[use_e]]

    out = pts.copy()
    out["matched"] = use_s | use_e
    out["match_type"] = np.select([use_s, use_e], ["surface", "elevated"], default="none")
    out["road_osm_id"] = road_id
    for col in _ATTRS:
        vals = np.full(n, None, dtype=object)
        if col in roads.columns:
            vals[use_s] = surf[col].to_numpy(dtype=object)[i_s[use_s]]
            vals[use_e] = elev[col].to_numpy(dtype=object)[i_e[use_e]]
        out[f"road_{col}" if col == "name" else col] = vals
    out["snap_dist_m"] = np.where(use_s, d_s, np.where(use_e, d_e, np.nan))
    out["elev_dist_m"] = d_e
    out["near_elevated"] = np.isfinite(d_e) & (d_e <= elev_r)
    along, bearing = road_bearing(lines, P, float(s.get("bearing_window_m", 5)), epsg)
    out["along_m"] = along
    out["bearing_deg"] = bearing
    out["in_area"] = shapely.contains_xy(area, out["x"].to_numpy(), out["y"].to_numpy())
    spacing = s.get("spacing_m")
    out["keep"] = thin_along(road_id, along, float(spacing)) if spacing else out["matched"].to_numpy()

    st = cfg.stage_dir(STAGE)
    out.to_parquet(st / "points.parquet", index=False)
    sub = out[out["in_area"]]
    if len(sub):
        gdf = gpd.GeoDataFrame(sub.drop(columns=["x", "y"]),
                               geometry=gpd.points_from_xy(sub["lon"], sub["lat"]), crs=4326)
        gdf.to_file(st / "points_in_area.gpkg", driver="GPKG", engine="pyogrio")
    counts = _report(cfg, out, st / "report.md", max_dist, elev_r, spacing)
    write_manifest(st, STAGE, "complete", settings={"snap": s, "area": cfg.section("area")},
                   counts=counts)
    log.info("snap done: %d matched, %d in area, %d kept in area", counts["matched"],
             counts["in_area"], counts["in_area_kept"])
    return out


def _report(cfg, out: pd.DataFrame, path, max_dist, elev_r, spacing) -> dict:
    inside = out[out["in_area"] & out["matched"]]
    kept = inside[inside["keep"]]
    counts = {
        "panoramas": int(len(out)),
        "matched": int(out["matched"].sum()),
        "matched_surface": int((out["match_type"] == "surface").sum()),
        "matched_elevated_only": int((out["match_type"] == "elevated").sum()),
        "unmatched": int((~out["matched"]).sum()),
        "in_area": int(out["in_area"].sum()),
        "in_area_kept": int(len(kept)),
        "in_area_near_elevated": int(inside["near_elevated"].sum()),
    }
    q = out.loc[out["matched"], "snap_dist_m"].quantile([0.5, 0.9, 0.99])
    lines = [
        "# Road matching", "",
        f"- run: `{cfg.run_name}`; written {now()}; pipeline commit `{git_commit()}`",
        f"- max snap distance {max_dist:g} m; elevated search radius {elev_r:g} m; "
        f"thinning: {'every %g m along each way' % float(spacing) if spacing else 'off'}", "",
        "| | n |", "|---|---|",
    ]
    lines += [f"| {k} | {v:,} |" for k, v in counts.items()]
    if len(q.dropna()):
        lines += ["", f"Snap distance: median {q[0.5]:.1f} m, p90 {q[0.9]:.1f} m, p99 {q[0.99]:.1f} m."]
    if len(kept):
        lines += ["", "## Road classes (in area, kept)", "", "| highway | n |", "|---|---|"]
        lines += [f"| {k} | {v:,} |" for k, v in kept["highway"].value_counts().items()]
    lines += ["", "`near_elevated` marks panoramas within the elevated radius of a motorway/trunk "
              "viaduct: they may be on the deck or under it. Resolve with image content in stage 3."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts
