"""Export a small, reproducible panorama sample for side-specific lane-separation work.

Needs stage 1 (`snap`) to have run. Selects, from 01_snap/points.parquet:

- runs: for each class in RUN_CLASSES, N_WAYS OSM ways with at least MIN_PANOS
  panoramas (in the study area, surface road, not near an elevated road, snap
  distance <= MAX_SNAP_M), plus N_WAYS one-way primary/secondary ways. From
  each way, at most MAX_PER_WAY consecutive panoramas (ordered along the way,
  window centred on the middle of the way);
- random: N_RANDOM other in-area panoramas, whatever their snap result (to
  estimate how many panoramas are off-street).

Writes, under <work_dir>/exports/side_sample/:
  runs/<file>.jpg, random/<file>.jpg   panoramas resized to 2048x1024 (JPEG 90)
  side_sample.csv                       one row per exported panorama
  summary.md                            counts and picked ways (paste into the issue)
and <work_dir>/exports/side_sample.zip.

Usage (from shanghai_cycling_infra/):
  python scripts/export_side_sample.py -c configs/inner_ring.yaml
  python scripts/export_side_sample.py -c configs/inner_ring.yaml --dry-run   # select only

Re-running is safe: existing resized images are kept. Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svipipe.config import Config  # noqa: E402
from svipipe.imageio import read_bgr, write_jpeg  # noqa: E402

RUN_CLASSES = ["primary", "secondary", "tertiary", "residential"]
ONEWAY_CLASSES = ["primary", "secondary"]
N_WAYS = 2
MIN_PANOS = 30
MAX_PER_WAY = 60
MAX_SNAP_M = 15.0
N_RANDOM = 200
OUT_SIZE = (2048, 1024)


def eligible_for_runs(p: pd.DataFrame) -> pd.Series:
    return (p["in_area"] & p["matched"] & (p["match_type"] == "surface")
            & ~p["near_elevated"].astype(bool) & (p["snap_dist_m"] <= MAX_SNAP_M))


def pick_ways(p: pd.DataFrame, classes: list[str], oneway: bool | None, exclude: set,
              rng: np.random.Generator) -> tuple[list[int], int]:
    """Up to N_WAYS way ids of the given classes with >= MIN_PANOS panoramas."""
    q = p[p["highway"].isin(classes)]
    if oneway is True:
        q = q[q["oneway"].astype(str).str.lower().isin(["yes", "true", "1"])]
    counts = q.groupby("road_osm_id").size()
    cand = sorted(int(w) for w in counts[counts >= MIN_PANOS].index if int(w) not in exclude)
    if not cand:
        return [], 0
    chosen = rng.choice(cand, size=min(N_WAYS, len(cand)), replace=False)
    return [int(w) for w in chosen], len(cand)


def window(g: pd.DataFrame) -> pd.DataFrame:
    """At most MAX_PER_WAY consecutive panoramas around the middle of the way."""
    g = g.sort_values("along_m")
    if len(g) <= MAX_PER_WAY:
        return g
    start = (len(g) - MAX_PER_WAY) // 2
    return g.iloc[start:start + MAX_PER_WAY]


def select(points: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    p = points[eligible_for_runs(points)]
    picked, notes, taken = [], [], set()
    groups = [(c, [c], None) for c in RUN_CLASSES] + [("oneway primary/secondary", ONEWAY_CLASSES, True)]
    for label, classes, oneway in groups:
        ways, n_cand = pick_ways(p, classes, oneway, taken, rng)
        if len(ways) < N_WAYS:
            notes.append(f"WARNING: {label}: only {n_cand} candidate ways with >= {MIN_PANOS} panoramas")
        for w in ways:
            taken.add(w)
            g = window(p[p["road_osm_id"] == w]).copy()
            g["set"] = "runs"
            g["run_group"] = label
            g["run_order"] = np.arange(len(g))
            picked.append(g)
            notes.append(f"{label}: way {w} ({g['road_name'].iloc[0]}), {len(g)} panoramas, "
                         f"oneway={g['oneway'].iloc[0]}")
    runs = pd.concat(picked) if picked else points.iloc[:0].assign(set=[], run_group=[], run_order=[])
    pool = points[points["in_area"] & ~points["pano_id"].isin(runs["pano_id"])]
    rand = pool.sample(n=min(N_RANDOM, len(pool)), random_state=seed).copy()
    rand["set"] = "random"
    rand["run_group"] = ""
    rand["run_order"] = -1
    return pd.concat([runs, rand], ignore_index=True), notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="select and write the CSV only")
    a = ap.parse_args()

    cfg = Config.load(a.config)
    pts_path = cfg.work_dir / "01_snap" / "points.parquet"
    if not pts_path.exists():
        print(f"ERROR: {pts_path} not found. Run `python -m svipipe snap -c {a.config}` first.")
        return 1
    points = pd.read_parquet(pts_path)
    pano_dir = cfg.path("pano_dir", must_exist=True)
    out = cfg.work_dir / "exports" / "side_sample"
    out.mkdir(parents=True, exist_ok=True)

    sel, notes = select(points, a.seed)
    sel["file"] = sel["relpath"].map(lambda r: Path(r).name)
    cols = ["set", "run_group", "run_order", "file", "pano_id", "relpath", "lon", "lat", "matched",
            "match_type", "road_osm_id", "highway", "road_name", "oneway", "snap_dist_m",
            "near_elevated", "along_m", "bearing_deg"]
    sel[cols].to_csv(out / "side_sample.csv", index=False, encoding="utf-8-sig")

    failed = []
    if not a.dry_run:
        for i, r in enumerate(sel.itertuples(index=False), 1):
            dst = out / r.set / r.file
            if dst.exists() and dst.stat().st_size > 0:
                continue
            try:
                img = read_bgr(pano_dir / r.relpath)
                write_jpeg(dst, cv2.resize(img, OUT_SIZE, interpolation=cv2.INTER_AREA), quality=90)
            except Exception as e:  # report and carry on
                failed.append(f"{r.relpath}: {e}")
            if i % 50 == 0:
                print(f"  {i} / {len(sel)} images")
        zpath = cfg.work_dir / "exports" / "side_sample.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(out.parent))

    n_runs, n_rand = int((sel["set"] == "runs").sum()), int((sel["set"] == "random").sum())
    on_disk = sum(1 for _ in out.rglob("*.jpg"))
    lines = ["# side_sample export", "",
             f"- seed: {a.seed}",
             f"- runs: {n_runs} panoramas from {sel.loc[sel['set'] == 'runs', 'road_osm_id'].nunique()} ways",
             f"- random: {n_rand} panoramas",
             f"- images on disk: {on_disk}",
             f"- failed reads: {len(failed)}"]
    if not a.dry_run:
        zsize = (cfg.work_dir / "exports" / "side_sample.zip").stat().st_size / 1e6
        lines.append(f"- zip: {cfg.work_dir / 'exports' / 'side_sample.zip'} ({zsize:.0f} MB)")
    lines += ["", "## Ways picked", ""] + [f"- {n}" for n in notes]
    if failed:
        lines += ["", "## Failed reads", ""] + [f"- {f}" for f in failed[:50]]
    checks = {
        "at least 8 run ways": sel.loc[sel["set"] == "runs", "road_osm_id"].nunique() >= 8,
        f"{N_RANDOM} random panoramas": n_rand == N_RANDOM,
        "no failed reads": not failed,
        "every selected image on disk": a.dry_run or on_disk == len(sel),
    }
    lines += ["", "## Checks", ""] + [f"- [{'x' if ok else ' '}] {k}" for k, ok in checks.items()]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print("RESULT:", "OK" if all(checks.values()) else "CHECK FAILED (see above)")
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
