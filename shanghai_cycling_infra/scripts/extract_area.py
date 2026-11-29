"""Extract the panoramas inside a study area (plus its buffer) from the
citywide Baidu zip, without unpacking the whole archive.

Selection uses only the coordinates in the file names (`<lon>_<lat>.jpg`,
WGS84), so it is fast; image quality is checked later by `svipipe audit`.

Output layout:
    <out>/inner_ring/<cell>/<lon>_<lat>.jpg     inside the study area
    <out>/buffer_3km/<cell>/<lon>_<lat>.jpg     in the buffer ring only
    <out>/index.csv                             one row per panorama
    <out>/study_area.gpkg                       the polygons used
<cell> is the panorama's lon_lat rounded to 0.01 degree (about 1 km), so
no folder holds more than a few thousand files.

Resumable: a file that already exists with the right size is skipped.

Usage:
    python scripts/extract_area.py --zip /Volumes/TOSHIBA/shanghai_svi/shanghai.zip \
        --area ../bikeability_tale_of_two_cities/code/outputs/study_area/study_area_shanghai.gpkg \
        --out /Volumes/TOSHIBA/tongji_data/00_svi_raw/baidu_pano_innerring_3km
    add --dry-run to count only.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

NAME_RE = re.compile(r"(?:^|/)(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)\.jpe?g$", re.IGNORECASE)
METRIC_EPSG = 32651  # UTM 51N


def list_zip(zf: zipfile.ZipFile) -> pd.DataFrame:
    rows = []
    for i in zf.infolist():
        m = NAME_RE.search(i.filename)
        if m and not os.path.basename(i.filename).startswith("._"):
            rows.append((i.filename, float(m[1]), float(m[2]), i.file_size, i.header_offset))
    return pd.DataFrame(rows, columns=["member", "lon", "lat", "bytes", "offset"])


def classify(df: pd.DataFrame, area_path: Path, buffer_label: str) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    a = gpd.read_file(area_path).to_crs(METRIC_EPSG)
    inner = a.loc[a["layer"] == "study_area"].union_all()
    buf = a.loc[a["layer"] == "buffer"].union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs=4326).to_crs(METRIC_EPSG)
    out = df.copy()
    out["in_inner_ring"] = pts.within(inner).to_numpy()
    out["in_buffer"] = pts.within(buf).to_numpy()
    out["dist_to_inner_ring_m"] = pts.distance(inner).round(1).to_numpy()
    out = out[out.in_buffer | out.in_inner_ring].copy()
    out["zone"] = out.in_inner_ring.map({True: "inner_ring", False: buffer_label})
    out["cell"] = out.lon.round(2).map("{:.2f}".format) + "_" + out.lat.round(2).map("{:.2f}".format)
    out["relpath"] = out.zone + "/" + out.cell + "/" + out.member.map(os.path.basename)
    return out, a


def write_zip_parts(zf: zipfile.ZipFile, sel: pd.DataFrame, out: Path, n: int, limit: int = 0) -> None:
    """Pack the selection into stored (uncompressed) zip parts, one large
    sequential file per part. Members keep their relpath inside the zone
    (`<cell>/<name>.jpg`), so unzipping every part of a zone into one folder
    rebuilds the loose-file layout. A part is written to `.tmp` and renamed
    when complete; finished parts are skipped on rerun."""
    t0, nbytes, written = time.time(), 0, 0
    index = []
    for zone, g in sel.groupby("zone", sort=False):
        g = g.sort_values("offset")  # source order: sequential reads
        (out / zone).mkdir(parents=True, exist_ok=True)
        for p, start in enumerate(range(0, len(g), n), 1):
            chunk = g.iloc[start:start + n]
            part = out / zone / f"part_{p:03d}.zip"
            index.append(chunk.assign(part=part.relative_to(out).as_posix()))
            if part.exists():
                continue
            if limit and written >= limit:
                continue
            tmp = part.with_suffix(".zip.tmp")
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as dst:
                for r in chunk.itertuples(index=False):
                    arc = r.relpath.split("/", 1)[1]  # drop the zone prefix
                    with zf.open(r.member) as src, dst.open(arc, "w", force_zip64=True) as f:
                        shutil.copyfileobj(src, f, 1 << 20)
                    nbytes += r.bytes
            os.replace(tmp, part)
            written += 1
            el = time.time() - t0
            print(f"{part.relative_to(out)}  {len(chunk):,} files  {nbytes / el / 1e6:.0f} MB/s overall", flush=True)
    pd.concat(index)[["relpath", "part", "zone", "lon", "lat", "dist_to_inner_ring_m", "bytes"]] \
        .sort_values("relpath").to_csv(out / "index.csv", index=False, encoding="utf-8")
    print("finished" if not limit else f"stopped after {written} part(s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--area", required=True, type=Path, help="GeoPackage with layer column: study_area / buffer")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--buffer-label", default="buffer_3km")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--zip-parts", type=int, default=0, metavar="N",
                    help="write <zone>/part_###.zip archives of N files each instead of loose files "
                         "(much faster on drives where creating files is slow, e.g. NTFS on macOS)")
    ap.add_argument("--limit-parts", type=int, default=0, help="stop after this many parts (speed test)")
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    sel, area = classify(list_zip(zf), args.area, args.buffer_label)
    sel = sel.sort_values("offset")  # read the archive front to back (fast on a hard disk)
    summary = sel.groupby("zone").agg(n=("member", "size"), gb=("bytes", lambda s: s.sum() / 1e9))
    print(summary.round(1).to_string())
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    area.to_crs(4326).to_file(args.out / "study_area.gpkg")
    cols = ["relpath", "zone", "lon", "lat", "dist_to_inner_ring_m", "bytes", "member"]
    sel[cols].sort_values("relpath").to_csv(args.out / "index.csv", index=False, encoding="utf-8")

    if args.zip_parts:
        write_zip_parts(zf, sel, args.out, args.zip_parts, args.limit_parts)
        return

    t0, done, skipped, nbytes = time.time(), 0, 0, 0
    for k, r in enumerate(sel.itertuples(index=False), 1):
        dst = args.out / r.relpath
        if dst.exists() and dst.stat().st_size == r.bytes:
            skipped += 1
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            with zf.open(r.member) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            os.replace(tmp, dst)
            done += 1
            nbytes += r.bytes
        if k % 2000 == 0 or k == len(sel):
            el = time.time() - t0
            rate = nbytes / el / 1e6 if el else 0
            eta = (len(sel) - k) * (el / max(k, 1)) / 60
            print(f"{k:,}/{len(sel):,}  written {done:,}  skipped {skipped:,}  {rate:.0f} MB/s  ETA {eta:.0f} min", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
