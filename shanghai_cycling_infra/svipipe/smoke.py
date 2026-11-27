"""End-to-end smoke test on synthetic panoramas placed on real Shanghai roads.

Default: audit -> snap -> views -> orient-check. With `--full` also cv and
context (fake CV backends, real POI file when present), mllm against a local
mock server that ranks images by brightness, aggregate and qa; the ratings
must then follow the hidden brightness. Everything happens in
`<work_dir>/_smoke`; the real panoramas and any paid API are never touched.
"""
from __future__ import annotations

import logging
import shutil

import numpy as np
import pandas as pd

from svipipe import synthetic
from svipipe.config import Config
from svipipe.roads import load_area, load_roads

log = logging.getLogger(__name__)


def run(cfg: Config, n: int = 24, with_mllm: bool = False, keep: bool = False, full: bool = False) -> bool:
    from svipipe.stages import audit, snap, views

    root = cfg.work_dir / "_smoke"
    if root.exists():
        shutil.rmtree(root)
    pano_dir, work = root / "panos", root / "work"
    epsg = cfg.metric_epsg
    roads = load_roads(cfg.path("roads", must_exist=True), epsg,
                       include=cfg.section("snap").get("highway_include"))
    area = load_area(cfg.path("area", must_exist=True), epsg, cfg.section("area").get("filter"))
    w, h = cfg.section("audit").get("expected_size") or [4096, 2048]
    log.info("writing %d synthetic %dx%d panoramas (BD-09 file names) to %s", n, w, h, pano_dir)
    truth = synthetic.make_dataset(pano_dir, roads, area, n=n, epsg=epsg, filename_datum="bd09",
                                   width=int(w), height=int(h))
    scfg = cfg.with_overrides({
        "paths.pano_dir": str(pano_dir), "paths.work_dir": str(work),
        "audit.filelist": None, "audit.probe": True, "audit.workers": 2,
        "crs.filename_crs": "auto", "snap.spacing_m": None, "views.workers": 2,
    })
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    idx = audit.run(scfg)
    datum = pd.read_csv(work / "00_audit" / "crs_check.csv")["crs"].iloc[0]
    check("audit detects BD-09 file names", datum == "bd09", f"detected {datum}")
    kinds = dict(zip(truth["relpath"], truth["kind"]))
    flags = dict(zip(idx["relpath"], idx["flags"]))
    for kind, flag in (("blank", "blank"), ("corrupt", "corrupt"), ("unparsable", "unparsable"),
                       ("duplicate", "dup")):
        rel = [r for r, k in kinds.items() if k == kind]
        check(f"audit flags the {kind} file", rel and flag in flags.get(rel[0], ""),
              flags.get(rel[0], "") if rel else "missing")
    check("audit keeps every good panorama", int(idx["ok"].sum()) == n, f"{int(idx['ok'].sum())} of {n}")
    good = idx[idx["ok"]].merge(truth, on="relpath", suffixes=("", "_true"))
    err = np.hypot((good["lon"] - good["lon_true"]) * 95000, (good["lat"] - good["lat_true"]) * 111000)
    check("decoded positions within 1 m", bool((err < 1.0).all()), f"max {err.max():.2f} m")

    pts = snap.run(scfg)
    check("snap matches every panorama", bool(pts["matched"].all()), f"{int(pts['matched'].sum())} of {len(pts)}")
    med = float(pts["snap_dist_m"].median())
    check("median snap distance below 5 m", med < 5.0, f"{med:.1f} m")
    check("all points inside the study area", bool(pts["in_area"].all()), f"{int(pts['in_area'].sum())}")
    check("road bearing available", bool(pts["bearing_deg"].notna().all()))

    vdf = views.run(scfg)
    specs = scfg.section("views")["views"]
    check("views rendered", len(vdf) == n * len(specs) and
          bool(vdf["status"].isin(["rendered", "exists"]).all()), f"{len(vdf)} views")
    pages = views.orient_check(scfg, n=6)
    check("orientation sheets written", len(pages) > 0, f"{len(pages)} pages")

    if full:
        _full(scfg, truth, check)

    if with_mllm:
        from svipipe.stages import bench
        try:
            res = bench.run(scfg.with_overrides({"bench.n_pairs": 6, "bench.concurrency": [2]}))
            lvl = res["levels"][0]
            check("MLLM server answers", lvl["ok"] == lvl["pairs"], f"{lvl['ok']}/{lvl['pairs']} ok")
        except SystemExit as e:
            check("MLLM server answers", False, str(e).splitlines()[0])

    width = max(len(c[0]) for c in checks)
    print("\nSmoke test")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")
    passed = all(ok for _, ok, _ in checks)
    print(f"\n{'ALL PASSED' if passed else 'SOME CHECKS FAILED'}; outputs in {root}")
    if passed and not keep:
        shutil.rmtree(pano_dir, ignore_errors=True)  # keep work/ for inspection, drop the big images
    return passed


def _full(scfg: Config, truth: pd.DataFrame, check) -> None:
    from svipipe import mock_server
    from svipipe.mllm.elo import spearman
    from svipipe.stages import aggregate, context, cv, mllm, orient, qa

    poi_path = scfg.section("context").get("poi", {}).get("path")
    poi_ok = False
    if poi_path:
        try:
            from svipipe.config import resolve_path
            poi_ok = resolve_path(poi_path).exists()
        except ValueError:
            poi_ok = False
    server, url = mock_server.serve(noise_every=7)
    try:
        fcfg = scfg.with_overrides({
            "cv.device": "cpu", "cv.segmentation.backend": "fake", "cv.separation.backend": "fake",
            "context.poi.enabled": poi_ok,
            "mllm.base_url": url, "mllm.model": "qwen-vl", "mllm.api_key_env": None,
            "mllm.concurrency": 8, "mllm.params": {"temperature": 0.0, "max_tokens": 300},
            "mllm.dimensions": ["safety", "comfort"], "mllm.versions": ["image_only", "geo_context"],
            "mllm.score_views": ["front"], "mllm.stop": {"games_per_image": 12, "max_rounds": 30},
            "qa.human_elo": [], "qa.epb_scores_dir": None, "qa.epb_separation": None, "qa.epb_gvi": None,
        })
        orient.run(fcfg, sample=8)
        check("orient calibration runs", (fcfg.work_dir / "02a_orient" / "calibration.md").exists())
        out = cv.run(fcfg)
        n_views = len(pd.read_parquet(fcfg.work_dir / "02_views" / "views.parquet"))
        check("cv segments every view", out.get("segmentation") == n_views, f"{out.get('segmentation')}")
        check("cv classifies separation", out.get("separation", 0) > 0, f"{out.get('separation')}")
        ctx = context.run(fcfg)
        check("context has EPB text", bool(ctx["semantic_text"].notna().all() and ctx["safety_text"].notna().all()),
              f"POI {'on' if poi_ok else 'off (file not found)'}")
        res = mllm.run(fcfg)
        check("mllm runs finish", all(s == "done" for s in res["status"].values()), str(res["status"]))
        sc = pd.read_parquet(fcfg.work_dir / "05_mllm" / "scores.parquet")
        t = truth.assign(pano_id=truth["relpath"].str.rsplit(".", n=1).str[0])[["pano_id", "truth"]]
        j = sc[(sc["dimension"] == "safety") & (sc["version"] == "image_only")].merge(t, on="pano_id")
        rho_bt, rho_elo = spearman(j["bt"], j["truth"]), spearman(j["elo"], j["truth"])
        check("ratings follow the hidden truth", rho_bt > 0.7,
              f"Spearman BT {rho_bt:.2f}, Elo {rho_elo:.2f}")
        agg = aggregate.run(fcfg)
        check("aggregate to OSM ways", agg.get("ways", 0) > 0, f"{agg.get('ways')} ways")
        qa.run(fcfg)
        check("qa report written", (fcfg.work_dir / "07_qa" / "report.md").exists())
    finally:
        server.shutdown()
