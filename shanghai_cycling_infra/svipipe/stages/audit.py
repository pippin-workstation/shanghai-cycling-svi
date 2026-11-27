"""Stage 0: inventory and quality audit of the raw panoramas.

- Lists every `<lon>_<lat>.jpg` (or reads a file list exported on another machine).
- Decodes a 1/8-scale thumbnail of each image to catch corrupt, blank and
  duplicate files. Results are cached per chunk, so an interrupted audit resumes.
- Decides which datum the file-name coordinates use (WGS84, GCJ-02 or BD-09)
  by checking which reading puts the points closest to OSM road centrelines.

Output (`00_audit/`): index.parquet, crs_check.csv, report.md, coverage.png.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from tqdm import tqdm

from svipipe import geo, imageio
from svipipe.config import Config, resolve_path, stable_hash
from svipipe.manifest import git_commit, now, write_manifest
from svipipe.roads import load_roads

log = logging.getLogger(__name__)

STAGE = "00_audit"
CHUNK = 2000
NAME_RE = re.compile(r"^(?P<a>-?\d{1,3}(?:\.\d+)?)_(?P<b>-?\d{1,3}(?:\.\d+)?)(?:_(?P<rest>.*))?$")
LON_RANGE = (120.5, 122.5)  # generous box around Shanghai
LAT_RANGE = (30.4, 32.2)
# Flags that remove a panorama from further processing; others are informational.
EXCLUDING = ("unparsable", "out_of_range", "too_small", "corrupt", "blank", "size_mismatch",
             "dup_id", "dup_coord", "dup_image")


# ---------------------------------------------------------------- inventory
def list_files(pano_dir: Path) -> pd.DataFrame:
    rows = []
    stack = [Path(pano_dir)]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif e.is_file() and e.name.lower().endswith((".jpg", ".jpeg")):
                    rows.append((Path(e.path).relative_to(pano_dir).as_posix(), e.stat().st_size))
    return pd.DataFrame(rows, columns=["relpath", "bytes"]).sort_values("relpath", ignore_index=True)


def read_filelist(path: Path) -> pd.DataFrame:
    """CSV with `relpath` (and optionally `bytes`), e.g. from list_panoramas.ps1."""
    df = pd.read_csv(path, dtype={"relpath": str}, encoding="utf-8-sig")
    if "relpath" not in df.columns:
        raise ValueError(f"{path} needs a 'relpath' column")
    df["relpath"] = df["relpath"].str.replace("\\", "/", regex=False)
    if "bytes" not in df.columns:
        df["bytes"] = np.nan
    return df[["relpath", "bytes"]].sort_values("relpath", ignore_index=True)


def _in(v: float, rng: tuple[float, float]) -> bool:
    return rng[0] <= v <= rng[1]


def parse_names(relpaths) -> pd.DataFrame:
    ids, lons, lats, status = [], [], [], []
    for rel in relpaths:
        stem = PurePosixPath(rel).stem
        ids.append(stem)
        m = NAME_RE.match(stem)
        if not m:
            lons.append(np.nan); lats.append(np.nan); status.append("unparsable")
            continue
        a, b = float(m["a"]), float(m["b"])
        if _in(a, LON_RANGE) and _in(b, LAT_RANGE):
            lons.append(a); lats.append(b); status.append("ok")
        elif _in(b, LON_RANGE) and _in(a, LAT_RANGE):
            lons.append(b); lats.append(a); status.append("swapped")
        else:
            lons.append(np.nan); lats.append(np.nan); status.append("out_of_range")
    return pd.DataFrame({"pano_id": ids, "lon_raw": lons, "lat_raw": lats, "parse_status": status})


# ---------------------------------------------------------------- image probe
def _probe_chunk(paths: list[str], scale: int) -> list[dict]:
    return [imageio.probe(p, scale) for p in paths]


def probe_files(pano_dir: Path, relpaths: list[str], workers: int, parts_dir: Path,
                scale: int = 8) -> pd.DataFrame:
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = [relpaths[i:i + CHUNK] for i in range(0, len(relpaths), CHUNK)]
    done: dict[int, pd.DataFrame] = {}
    todo = []
    for i, ch in enumerate(chunks):
        part = parts_dir / f"part_{i:05d}_{stable_hash({'files': ch, 'scale': scale}, 10)}.parquet"
        if part.exists():
            done[i] = pd.read_parquet(part)
        else:
            todo.append((i, ch, part))

    def finish(i, ch, part, results):
        df = pd.DataFrame(results)
        df.insert(0, "relpath", ch)
        df.to_parquet(part, index=False)
        done[i] = df

    if todo:
        log.info("probing %d files in %d chunks (%d chunks already cached)",
                 sum(len(t[1]) for t in todo), len(todo), len(done))
        if workers <= 1 or len(todo) == 1:
            for i, ch, part in tqdm(todo, desc="probe", unit="chunk"):
                finish(i, ch, part, _probe_chunk([str(pano_dir / r) for r in ch], scale))
        else:
            ctx = mp.get_context("spawn")  # same behaviour on Windows, macOS and Linux
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = {ex.submit(_probe_chunk, [str(pano_dir / r) for r in ch], scale): (i, ch, part)
                        for i, ch, part in todo}
                for fut in tqdm(as_completed(futs), total=len(futs), desc="probe", unit="chunk"):
                    i, ch, part = futs[fut]
                    finish(i, ch, part, fut.result())
    return pd.concat([done[i] for i in sorted(done)], ignore_index=True)


# ---------------------------------------------------------------- datum detection
def detect_crs(lon_raw: np.ndarray, lat_raw: np.ndarray, roads_metric, epsg: int,
               n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Distance to the nearest OSM road under each datum reading; best first."""
    idx = np.flatnonzero(np.isfinite(lon_raw) & np.isfinite(lat_raw))
    if len(idx) == 0:
        return pd.DataFrame(columns=["crs", "n_points", "median_m", "p90_m", "share_within_10m"])
    if len(idx) > n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))
    tree = shapely.STRtree(roads_metric.geometry.values)
    to_m = geo.metric_transformer(epsg)
    rows = []
    for crs in geo.SUPPORTED:
        lon, lat = geo.to_wgs84(lon_raw[idx], lat_raw[idx], crs)
        x, y = to_m.transform(lon, lat)
        (pi, _), d = tree.query_nearest(shapely.points(x, y), return_distance=True, all_matches=False)
        dist = np.full(len(idx), np.nan)
        dist[pi] = d
        rows.append({"crs": crs, "n_points": len(idx),
                     "median_m": float(np.nanmedian(dist)),
                     "p90_m": float(np.nanpercentile(dist, 90)),
                     "share_within_10m": float(np.mean(dist <= 10.0))})
    return pd.DataFrame(rows).sort_values("median_m", ignore_index=True)


# ---------------------------------------------------------------- flags
def flag_rows(df: pd.DataFrame, a: dict, probed: bool) -> pd.Series:
    flags = [[] for _ in range(len(df))]

    def add(mask, name):
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            flags[i].append(name)

    status = df["parse_status"].to_numpy()
    add(status == "unparsable", "unparsable")
    add(status == "out_of_range", "out_of_range")
    add(status == "swapped", "swapped")  # informational: lat/lon order reversed but usable
    min_bytes = a.get("min_bytes")
    if min_bytes:
        add(df["bytes"].to_numpy(dtype=float) < float(min_bytes), "too_small")
    if probed:
        add(df["error"].notna(), "corrupt")
        std = df["std"].to_numpy(dtype=float)
        add(std < float(a.get("blank_std", 4.0)), "blank")
        add(df["mean"].to_numpy(dtype=float) < float(a.get("dark_mean", 15.0)), "dark")  # informational
        exp = a.get("expected_size")
        if exp:
            w = df["width"].to_numpy(dtype=float)
            h = df["height"].to_numpy(dtype=float)
            add(df["error"].isna() & ((w != exp[0]) | (h != exp[1])), "size_mismatch")

    def still_ok():
        return np.array([not any(f in EXCLUDING for f in fl) for fl in flags])

    # Duplicates are judged only among rows that are otherwise fine, so a good
    # copy survives when the first copy is corrupt.
    cand = still_ok()
    add(cand & df["pano_id"].duplicated(keep="first").to_numpy(), "dup_id")
    cand = still_ok()
    key = df["lon_raw"].round(6).astype(str) + "_" + df["lat_raw"].round(6).astype(str)
    dup = pd.Series(False, index=df.index)
    dup[cand] = key[cand].duplicated(keep="first")
    add(dup.to_numpy(), "dup_coord")
    if probed:
        cand = still_ok() & df["md5"].notna().to_numpy()
        dup = pd.Series(False, index=df.index)
        dup[cand] = df.loc[cand, "md5"].duplicated(keep="first")
        add(dup.to_numpy(), "dup_image")
    return pd.Series([";".join(f) for f in flags], index=df.index)


# ---------------------------------------------------------------- run
def run(cfg: Config, limit: int | None = None, workers: int | None = None) -> pd.DataFrame:
    a = cfg.section("audit")
    out = cfg.stage_dir(STAGE)
    filelist = a.get("filelist")
    pano_dir = None
    if filelist:
        files = read_filelist(resolve_path(filelist))
        source = f"file list {filelist}"
        try:
            pano_dir = cfg.path("pano_dir")
        except ValueError:
            pano_dir = None
    else:
        pano_dir = cfg.path("pano_dir", must_exist=True)
        log.info("listing %s", pano_dir)
        files = list_files(pano_dir)
        source = str(pano_dir)
    if limit:
        files = files.head(limit)
    if files.empty:
        raise SystemExit(f"[audit] no .jpg files found in {source}")
    log.info("%d image files from %s", len(files), source)
    df = pd.concat([files.reset_index(drop=True), parse_names(files["relpath"])], axis=1)

    probed = bool(a.get("probe", True))
    if probed:
        if pano_dir is None or not pano_dir.exists():
            raise SystemExit("[audit] audit.probe needs paths.pano_dir; "
                             "use --set audit.probe=false for a file-name-only audit")
        pr = probe_files(pano_dir, df["relpath"].tolist(),
                         int(workers or a.get("workers", 4)), out / "_probe_parts",
                         int(a.get("thumb_scale", 8)))
        df = df.merge(pr, on="relpath", how="left")
    else:
        for c in ("width", "height", "mean", "std"):
            df[c] = np.nan
        for c in ("fmt", "md5", "dhash", "error"):
            df[c] = None

    # Which datum do the file names use?
    epsg = cfg.metric_epsg
    roads = load_roads(cfg.path("roads", must_exist=True), epsg)
    lon_raw = df["lon_raw"].to_numpy(dtype=float)
    lat_raw = df["lat_raw"].to_numpy(dtype=float)
    table = detect_crs(lon_raw, lat_raw, roads, epsg, int(a.get("crs_sample", 3000)))
    table.to_csv(out / "crs_check.csv", index=False)
    detected = str(table["crs"].iloc[0]) if len(table) else None
    if len(table) > 1:
        margin = table["median_m"].iloc[1] / max(table["median_m"].iloc[0], 0.1)
        if margin < 2.0:
            log.warning("datum detection is ambiguous (second-best median only %.1fx the best); "
                        "check crs_check.csv and set crs.filename_crs explicitly", margin)
    configured = str(cfg.section("crs").get("filename_crs", "auto")).lower()
    chosen = detected if configured == "auto" else configured
    if chosen is None:
        raise SystemExit("[audit] no parsable coordinates, cannot determine the datum")
    if detected and detected != chosen:
        log.warning("filename_crs=%s is configured but %s fits OSM better; see crs_check.csv",
                    configured, detected)
    log.info("file-name datum: %s (detected %s)", chosen, detected)

    lon, lat = geo.to_wgs84(lon_raw, lat_raw, chosen)
    x, y = geo.metric_transformer(epsg).transform(lon, lat)
    bad = ~np.isfinite(lon) | ~np.isfinite(lat)
    x, y = np.where(bad, np.nan, x), np.where(bad, np.nan, y)
    df["lon"], df["lat"], df["x"], df["y"] = lon, lat, x, y

    df["flags"] = flag_rows(df, a, probed)
    df["ok"] = [not any(f in EXCLUDING for f in s.split(";") if f) for s in df["flags"]]

    nn = np.full(len(df), np.nan)
    ok = df["ok"].to_numpy()
    if ok.sum() >= 2:
        xy = np.c_[x[ok], y[ok]]
        d, _ = cKDTree(xy).query(xy, k=2)
        nn[ok] = d[:, 1]
    df["nn_dist_m"] = nn

    df.to_parquet(out / "index.parquet", index=False)
    _plot_coverage(df, out / "coverage.png")
    counts = _write_report(cfg, df, table, chosen, configured, source, probed, out / "report.md")
    write_manifest(out, STAGE, "complete", settings={"audit": a, "crs": cfg.section("crs")},
                   counts=counts, extra={"filename_crs": chosen, "source": source})
    log.info("audit done: %d of %d panoramas usable; report: %s", counts["ok"], counts["files"],
             out / "report.md")
    return df


def _flag_counts(df: pd.DataFrame) -> dict[str, int]:
    s = df["flags"].str.split(";").explode()
    s = s[s.astype(bool)]
    return s.value_counts().to_dict()


def _write_report(cfg, df, table, chosen, configured, source, probed, path: Path) -> dict:
    ok = df["ok"]
    counts = {"files": int(len(df)), "ok": int(ok.sum()), **{f"flag_{k}": int(v) for k, v in _flag_counts(df).items()}}
    lines = [
        "# Panorama audit", "",
        f"- run: `{cfg.run_name}`; written {now()}; pipeline commit `{git_commit()}`",
        f"- source: {source}",
        f"- files: {len(df):,}; usable: {int(ok.sum()):,} ({ok.mean():.1%})",
        f"- thumbnails decoded: {'yes' if probed else 'no (file-name-only audit)'}", "",
        "## Flags", "",
        "Excluding: " + ", ".join(EXCLUDING) + ". Informational: swapped, dark.", "",
        "| flag | n |", "|---|---|",
    ]
    lines += [f"| {k} | {v:,} |" for k, v in _flag_counts(df).items()] or ["| (none) | 0 |"]
    lines += ["", "## File-name datum", "",
              f"Chosen: **{chosen}** (configured: `{configured}`). Distance from the points to the "
              "nearest OSM road under each reading; the right datum puts them a few metres away.", "",
              "| datum | median (m) | p90 (m) | share within 10 m |", "|---|---|---|---|"]
    lines += [f"| {r.crs} | {r.median_m:.1f} | {r.p90_m:.1f} | {r.share_within_10m:.1%} |"
              for r in table.itertuples()]
    if probed:
        sizes = (df["width"].astype("Int64").astype(str) + "x" + df["height"].astype("Int64").astype(str))
        lines += ["", "## Image size", "", "| size | n |", "|---|---|"]
        lines += [f"| {k} | {v:,} |" for k, v in sizes.value_counts().head(5).items()]
        near = df.loc[ok & df["dhash"].notna(), "dhash"]
        n_near = int(near.duplicated(keep=False).sum())
        lines += ["", f"Usable images sharing a perceptual hash with another usable image "
                      f"(near-duplicates, not excluded): {n_near:,}."]
    nn = df.loc[ok, "nn_dist_m"].dropna()
    if len(nn):
        q = nn.quantile([0.1, 0.5, 0.9])
        lines += ["", "## Spacing of usable panoramas", "",
                  f"Nearest-neighbour distance: p10 {q[0.1]:.1f} m, median {q[0.5]:.1f} m, "
                  f"p90 {q[0.9]:.1f} m."]
    if ok.any():
        sub = df[ok]
        lines += ["", "## Extent (WGS84)", "",
                  f"lon {sub.lon.min():.4f}–{sub.lon.max():.4f}, lat {sub.lat.min():.4f}–{sub.lat.max():.4f}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def _plot_coverage(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    good = df[df["ok"]]
    bad = df[~df["ok"] & df["lon"].notna()]
    ax.scatter(good["lon"], good["lat"], s=0.05, c="#555555", linewidths=0, label=f"usable ({len(good):,})")
    if len(bad):
        ax.scatter(bad["lon"], bad["lat"], s=2, c="#d62728", linewidths=0, label=f"flagged ({len(bad):,})")
    if len(good):
        ax.set_aspect(1.0 / np.cos(np.radians(good["lat"].mean())))
    ax.set_xlabel("longitude (WGS84)")
    ax.set_ylabel("latitude (WGS84)")
    ax.legend(loc="upper right", markerscale=6, frameon=False)
    ax.set_title("Panorama coverage")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
