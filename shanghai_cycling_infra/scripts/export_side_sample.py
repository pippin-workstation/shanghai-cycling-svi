"""Export a small, reproducible panorama sample for side-specific lane-separation work.

Needs stage 1 (`snap`) to have run. Selects, from 01_snap/points.parquet:

- runs: for each class in RUN_CLASSES, N_RUNS stretches of different named
  roads, plus N_RUNS stretches of one-way primary/secondary roads (dual
  carriageways). A stretch = up to MAX_PER_RUN panoramas with the same road
  name within RADIUS_M of a random seed panorama (in the study area, surface
  road, not near an elevated road, snap distance <= MAX_SNAP_M), at least
  MIN_RUN of them, ordered along the road;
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
N_RUNS = 2          # stretches per group
MIN_RUN = 20        # panoramas a stretch needs
MAX_PER_RUN = 60
RADIUS_M = 300.0    # stretch = same road name within this distance of a seed panorama
MAX_SNAP_M = 15.0
N_RANDOM = 200
OUT_SIZE = (2048, 1024)


def eligible_for_runs(p: pd.DataFrame) -> pd.Series:
    return (p["in_area"] & p["matched"] & (p["match_type"] == "surface")
            & ~p["near_elevated"].astype(bool) & (p["snap_dist_m"] <= MAX_SNAP_M))


def _oneway(q: pd.DataFrame) -> pd.Series:
    return q["oneway"].astype(str).str.lower().isin(["yes", "true", "1"])


def stretch(g: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Up to MAX_PER_RUN panoramas of one road name within RADIUS_M of a random
    seed panorama, ordered along the road (first principal axis). OSM splits
    big roads into short ways (per block, per carriageway), so a stretch is
    built from the road name, not from one way."""
    s = g.iloc[int(rng.integers(len(g)))]
    d = np.hypot(g["x"] - s["x"], g["y"] - s["y"])
    h = g[d <= RADIUS_M].assign(_d=d[d <= RADIUS_M]).nsmallest(MAX_PER_RUN, "_d")
    xy = h[["x", "y"]].to_numpy() - h[["x", "y"]].to_numpy().mean(axis=0)
    axis = np.linalg.svd(xy, full_matrices=False)[2][0] if len(h) > 1 else np.array([1.0, 0.0])
    return h.assign(_t=xy @ axis).sort_values("_t").drop(columns=["_d", "_t"])


def pick_runs(p: pd.DataFrame, classes: list[str], oneway: bool | None, taken: set,
              rng: np.random.Generator) -> tuple[list[pd.DataFrame], int]:
    """Up to N_RUNS stretches of different named roads of the given classes."""
    q = p[p["highway"].isin(classes) & p["road_name"].notna()]
    if oneway is True:
        q = q[_oneway(q)]
    counts = q.groupby("road_name").size()
    cand = sorted(n for n in counts[counts >= MIN_RUN].index if n not in taken)
    order = rng.permutation(len(cand)) if cand else []
    out = []
    for k in order:
        h = stretch(q[q["road_name"] == cand[k]], rng)
        if len(h) >= MIN_RUN:
            out.append(h)
            taken.add(cand[k])
        if len(out) == N_RUNS:
            break
    return out, len(cand)


def select(points: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    p = points[eligible_for_runs(points)]
    picked, notes, taken = [], [], set()
    groups = [(c, [c], None) for c in RUN_CLASSES] + [("oneway primary/secondary", ONEWAY_CLASSES, True)]
    for label, classes, oneway in groups:
        runs, n_cand = pick_runs(p, classes, oneway, taken, rng)
        if len(runs) < N_RUNS:
            notes.append(f"WARNING: {label}: only {len(runs)} stretch(es) of >= {MIN_RUN} panoramas "
                         f"({n_cand} candidate road names)")
        for g in runs:
            g = g.copy()
            g["set"] = "runs"
            g["run_group"] = label
            g["run_id"] = f"{label}: {g['road_name'].iloc[0]}"
            g["run_order"] = np.arange(len(g))
            picked.append(g)
            span = float(np.hypot(g["x"].iloc[-1] - g["x"].iloc[0], g["y"].iloc[-1] - g["y"].iloc[0]))
            ow = g["oneway"].astype(str).value_counts().to_dict()
            notes.append(f"{label}: {g['road_name'].iloc[0]}, {len(g)} panoramas over {span:.0f} m, "
                         f"{g['road_osm_id'].nunique()} OSM ways, oneway {ow}")
    runs = pd.concat(picked) if picked else points.iloc[:0].assign(set=[], run_group=[], run_id=[], run_order=[])
    pool = points[points["in_area"] & ~points["pano_id"].isin(runs["pano_id"])]
    rand = pool.sample(n=min(N_RANDOM, len(pool)), random_state=seed).copy()
    rand["set"] = "random"
    rand["run_group"] = ""
    rand["run_id"] = ""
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
    cols = ["set", "run_group", "run_id", "run_order", "file", "pano_id", "relpath", "lon", "lat", "matched",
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
             f"- runs: {n_runs} panoramas in {sel.loc[sel['set'] == 'runs', 'run_id'].nunique()} stretches",
             f"- random: {n_rand} panoramas",
             f"- images on disk: {on_disk}",
             f"- failed reads: {len(failed)}"]
    if not a.dry_run:
        zsize = (cfg.work_dir / "exports" / "side_sample.zip").stat().st_size / 1e6
        lines.append(f"- zip: {cfg.work_dir / 'exports' / 'side_sample.zip'} ({zsize:.0f} MB)")
    lines += ["", "## Stretches picked", ""] + [f"- {n}" for n in notes]
    if failed:
        lines += ["", "## Failed reads", ""] + [f"- {f}" for f in failed[:50]]
    checks = {
        "at least 8 stretches": sel.loc[sel["set"] == "runs", "run_id"].nunique() >= 8,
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
