import numpy as np
import pandas as pd
import pytest

from svipipe.cv.orient import axial_mean, road_axis
from svipipe.cv.segment import IDX, class_shares, metrics
from svipipe.cv.separation import EPB_CLASSES, canonical, make_strip
from svipipe.stages import audit, context, cv, snap, views
from svipipe.stages.context import poi_counts, safety_text, semantic_text
from svipipe.stages.views import forward_from_axis


def _pano_mask(axis_yaw: float, w: int = 720, h: int = 360) -> np.ndarray:
    """Road reaching the horizon along `axis_yaw` and its opposite, buildings elsewhere."""
    m = np.full((h, w), IDX["building"], np.uint8)
    lat = 90 - (np.arange(h) + 0.5) / h * 180
    yaw = (np.arange(w) + 0.5) / w * 360 - 180
    m[lat < -30, :] = IDX["road"]                                  # near the car: road everywhere
    for end in (axis_yaw, axis_yaw + 180):
        d = np.abs((yaw - end + 180) % 360 - 180)
        m[np.ix_(lat < 0, d < 12)] = IDX["road"]
    return m


@pytest.mark.parametrize("axis", [90.0, -60.0, 10.0])
def test_road_axis_found(axis):
    yaw, strength = road_axis(_pano_mask(axis))
    assert abs(((yaw - axis) + 90) % 180 - 90) < 2
    assert strength > 0.2


def test_axial_mean_and_forward_choice():
    mean, R = axial_mean(np.array([88, -89, 92, 85]))           # all ~ the same axis
    assert abs(((mean - 90) + 90) % 180 - 90) < 3 and R > 0.95
    fwd = forward_from_axis(np.array([-85.0, 80.0, np.nan]), np.array([0.5, 0.5, 0.5]), 90.0, 0.1)
    assert fwd.tolist() == pytest.approx([95.0, 80.0, 90.0])


def test_metrics_and_epb_text():
    m = np.zeros((10, 10), np.uint8)
    m[:3] = IDX["sky"]
    m[3:6] = IDX["building"]
    m[6:8] = IDX["vegetation"]
    shares = class_shares(m)
    met = metrics(shares)
    assert met["gvi"] == pytest.approx(0.2) and met["svf"] == pytest.approx(0.3)
    assert met["enclosure"] == pytest.approx((0.3 + 0.2) / 0.2)
    row = {"s_road": 0.31, "s_building": 0.082, "s_vegetation": 0.10, "s_sky": 0.34,
           "s_sidewalk": 0.067, "s_car": 0.049}
    assert semantic_text(row) == ("道路占比: 31.0%, 建筑占比: 8.2%, 绿化占比: 10.0%, 天空占比: 34.0%, "
                                  "人行道占比: 6.7%, 车辆占比: 4.9% [低绿化率] [开放空间]")
    assert semantic_text({**row, "s_vegetation": 0.35, "s_building": 0.45, "s_sky": 0.2}).endswith("[高绿化率] [紧密围合]")
    assert safety_text("segregation_green_belt") == "分隔类型: 绿化带 [最高安全等级]"
    assert safety_text("mixed_traffic") == "分隔类型: 混合 [安全风险较高]"
    assert safety_text(None) is None


def test_separation_labels_and_strip():
    assert canonical("分隔标线") == "segregation_paint_line"
    assert canonical("Green_Belt") == "segregation_green_belt"
    assert canonical("护栏") == "segregation_fence" and canonical("other") is None
    strip = make_strip([np.zeros((512, 512, 3), np.uint8)] * 4)
    assert strip.shape == (512, 2048, 3)


def test_poi_counts(tmp_path):
    from svipipe import geo
    x0, y0 = geo.metric_transformer(32651).transform(121.47, 31.23)
    to_wgs = geo.wgs84_transformer(32651)
    rows = []
    for dx, cat in [(100, "shopping"), (300, "shopping"), (450, "office"), (700, "office")]:
        lon, lat = to_wgs.transform(x0 + dx, y0)
        rows.append({"name": "p", "wgs84_lng": lon, "wgs84_lat": lat, "poi_category": cat})
    f = tmp_path / "poi.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    pts = pd.DataFrame({"pano_id": ["a"], "x": [x0], "y": [y0]})
    c = poi_counts(pts, {"path": str(f), "radius_m": 500, "categories": ["shopping", "office"]}, 32651)
    assert c.loc[0, "poi_shopping"] == 2 and c.loc[0, "poi_office"] == 1 and c.loc[0, "poi_total"] == 3


def test_cv_and_context_stages(toy_panos, make_cfg):
    cfg = make_cfg(toy_panos["dir"], **{
        "views.views": [{"name": n, "yaw": y, "pitch": 0, "fov": 90, "width": 64, "height": 64}
                        for n, y in [("front", 0), ("right", 90), ("back", 180), ("left", 270)]],
        "cv": {"device": "cpu", "chunk": 3, "segmentation": {"backend": "fake", "batch_size": 2},
               "separation": {"backend": "fake", "batch_size": 2}},
        "context": {"poi": {"enabled": False}}})
    audit.run(cfg)
    snap.run(cfg)
    views.run(cfg)
    out = cv.run(cfg)
    assert out["segmentation"] == 16 and out["separation"] == 4      # 4 panoramas x 4 views
    again = cv.run(cfg)                                                # cached parts
    assert again == out
    seg = pd.read_parquet(cfg.work_dir / "03_cv" / "segmentation.parquet")
    assert {"s_road", "gvi", "svf", "enclosure"} <= set(seg.columns)
    sep = pd.read_parquet(cfg.work_dir / "03_cv" / "separation.parquet")
    assert set(sep["sep_class"]) <= set(EPB_CLASSES)
    ctx = context.run(cfg)
    assert ctx["semantic_text"].str.startswith("道路占比: ").all()
    assert ctx["safety_text"].str.startswith("分隔类型: ").all()
