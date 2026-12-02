"""Road network and study-area loading."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

# Grade-separated expressways: a panorama near one of these may have been
# taken on the deck or on the street underneath, which 2-D snapping cannot tell.
ELEVATED_HIGHWAYS = {"motorway", "motorway_link", "trunk", "trunk_link"}
_COLUMNS = ["osm_id", "highway", "name", "oneway", "bridge", "tunnel", "layer", "bicycle",
            "geometry"]


def load_roads(path: str | Path, metric_epsg: int, include: list[str] | None = None) -> gpd.GeoDataFrame:
    """OSM ways (LineStrings) in metres, with an `elevated` flag."""
    path = Path(path)
    g = gpd.read_parquet(path) if path.suffix.lower() == ".parquet" else gpd.read_file(path)
    g = g[[c for c in _COLUMNS if c in g.columns]]
    if include:
        g = g[g["highway"].isin(include)]
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g = g.to_crs(metric_epsg).reset_index(drop=True)
    g["elevated"] = is_elevated(g)
    g["underground"] = is_underground(g)
    return g


def is_elevated(g: pd.DataFrame) -> pd.Series:
    highway = g["highway"].astype(str)
    bridge = g["bridge"].astype(str) if "bridge" in g.columns else pd.Series("", index=g.index)
    return highway.isin(ELEVATED_HIGHWAYS) & bridge.isin(["yes", "viaduct"])


def is_underground(g: pd.DataFrame) -> pd.Series:
    """Tunnels and their ramps: a panorama taken on the street above must not
    snap to them. OSM tags them inconsistently in Shanghai (about 100 ways named
    "...隧道" carry no tunnel tag), so any of: tunnel=yes/culvert, a negative
    layer, or "隧道" in the name."""
    idx = g.index
    tunnel = g["tunnel"].astype(str) if "tunnel" in g.columns else pd.Series("", index=idx)
    layer = pd.to_numeric(g["layer"], errors="coerce") if "layer" in g.columns else pd.Series(float("nan"), index=idx)
    name = g["name"].fillna("").astype(str) if "name" in g.columns else pd.Series("", index=idx)
    return tunnel.isin(["yes", "culvert"]) | (layer < 0) | name.str.contains("隧道", regex=False)


def load_area(path: str | Path, metric_epsg: int, row_filter: dict | None = None):
    """Union of the selected polygons in metres, prepared for fast point tests."""
    g = gpd.read_file(path)
    for col, value in (row_filter or {}).items():
        g = g[g[col] == value]
    if g.empty:
        raise ValueError(f"no polygons left in {path} after filter {row_filter}")
    geom = shapely.union_all(g.to_crs(metric_epsg).geometry.values)
    shapely.prepare(geom)
    return geom
