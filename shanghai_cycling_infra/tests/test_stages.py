"""Stages 0-2 on toy roads with coded panoramas (BD-09 file names)."""
import numpy as np
import pandas as pd
import pytest

from conftest import TOY_POINTS
from svipipe.stages import audit, snap, views


def _flags(df, relpath):
    return df.set_index("relpath").loc[relpath, "flags"]


def test_audit_flags_and_datum(toy_panos, make_cfg):
    cfg = make_cfg(toy_panos["dir"])
    df = audit.run(cfg)
    n = toy_panos["names"]
    assert pd.read_csv(cfg.work_dir / "00_audit" / "crs_check.csv")["crs"].iloc[0] == "bd09"
    assert "blank" in _flags(df, n["blank"])
    assert "corrupt" in _flags(df, n["corrupt"])
    assert "unparsable" in _flags(df, n["unparsable"])
    assert "dup_id" in _flags(df, n["dup"])
    # same bytes as p2 under another coordinate; whichever sorts second is flagged
    pair = sorted([n["p2"], n["same_image"]])
    assert "dup_image" in _flags(df, pair[1]) and _flags(df, pair[0]) == ""
    assert df["ok"].sum() == len(TOY_POINTS)
    assert (cfg.work_dir / "00_audit" / "report.md").exists()
    # cached probe parts make a rerun cheap and identical
    again = audit.run(cfg)
    assert again["flags"].tolist() == df["flags"].tolist()


def test_audit_from_file_list_without_images(toy_panos, make_cfg, tmp_path):
    files = audit.list_files(toy_panos["dir"])
    lst = tmp_path / "list.csv"
    files.to_csv(lst, index=False)
    cfg = make_cfg(tmp_path / "missing", **{"audit.filelist": str(lst), "audit.probe": False})
    df = audit.run(cfg)
    # blank, corrupt and the byte-identical copy can only be seen in the images
    assert df["ok"].sum() == len(TOY_POINTS) + 3
    assert "dup_id" in _flags(df, toy_panos["names"]["dup"])


def test_snap_matches_roads_and_flags_viaducts(toy_panos, make_cfg):
    cfg = make_cfg(toy_panos["dir"])
    audit.run(cfg)
    pts = snap.run(cfg)
    names = toy_panos["names"]
    by_key = {k: pts.set_index("relpath").loc[names[k]] for k in TOY_POINTS}
    for key, (_, _, road, kind) in TOY_POINTS.items():
        row = by_key[key]
        assert row["road_osm_id"] == road, key
        assert row["snap_dist_m"] < 3, key
    assert by_key["p4"]["match_type"] == "surface" and by_key["p4"]["near_elevated"]
    assert by_key["p5"]["match_type"] == "elevated"
    assert not by_key["p1"]["near_elevated"]
    assert not by_key["p6"]["in_area"] and by_key["p1"]["in_area"]
    assert by_key["p1"]["bearing_deg"] == pytest.approx(90, abs=1.5)   # road 1 runs west -> east
    assert by_key["p3"]["bearing_deg"] == pytest.approx(0, abs=1.5) or \
        by_key["p3"]["bearing_deg"] == pytest.approx(360, abs=1.5)


def test_thin_along():
    road = np.array([1, 1, 1, 1, 1, 2, 2, -1])
    along = np.array([0, 10, 49, 51, 120, 5, 70, 3.0])
    keep = snap.thin_along(road, along, 50)
    assert keep.tolist() == [True, False, False, True, True, True, True, False]


def test_views_render_resume_and_settings_guard(toy_panos, make_cfg):
    cfg = make_cfg(toy_panos["dir"])
    audit.run(cfg)
    snap.run(cfg)
    df = views.run(cfg)
    # in area and not elevated-only: p1, p2, p3, p4
    assert set(df["pano_id"]) == {toy_panos["names"][k][:-4] for k in ("p1", "p2", "p3", "p4")}
    assert (df["status"] == "rendered").all()
    first = cfg.work_dir / "02_views" / df["relpath"].iloc[0]
    assert first.exists()
    again = views.run(cfg)
    assert (again["status"] == "exists").all()
    changed = make_cfg(toy_panos["dir"], **{"views.jpeg_quality": 80})
    with pytest.raises(SystemExit):
        views.run(changed)
    redo = views.run(changed, force=True)
    assert (redo["status"] == "rendered").all()


def test_orient_check_pages(toy_panos, make_cfg):
    cfg = make_cfg(toy_panos["dir"])
    audit.run(cfg)
    snap.run(cfg)
    pages = views.orient_check(cfg, n=4)
    assert pages and all(p.exists() for p in pages)


def test_is_underground_catches_untagged_tunnels():
    import pandas as pd
    from svipipe.roads import is_underground
    g = pd.DataFrame({
        "tunnel": ["yes", None, None, None, "building_passage"],
        "layer": [None, "-1", None, "1", None],
        "name": ["a", "b", "长江路隧道", "c", "d"],
    })
    assert is_underground(g).tolist() == [True, True, True, False, False]
