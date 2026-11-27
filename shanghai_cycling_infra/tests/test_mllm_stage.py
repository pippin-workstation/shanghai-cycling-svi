"""MLLM stage against the in-process mock server (ranks images by brightness)."""
import numpy as np
import pandas as pd
import pytest

from svipipe import imageio, mock_server
from svipipe.config import Config
from svipipe.mllm.elo import spearman
from svipipe.stages import mllm, qa, register


@pytest.fixture(scope="module")
def server():
    srv, url = mock_server.serve(noise_every=6)
    yield url
    srv.shutdown()


def _cfg(tmp_path, url, images, **over) -> Config:
    data = {
        "run_name": "mllm-test",
        "paths": {"work_dir": str(tmp_path / "work")},
        "register": {"images": str(images)},
        "crs": {"metric_epsg": 32651},
        "mllm": {"base_url": url, "model": "qwen-vl", "concurrency": 6, "max_retries": 1, "timeout_s": 10,
                 "params": {"temperature": 0.0, "max_tokens": 300}, "dimensions": ["safety", "comfort"],
                 "versions": ["image_only"], "score_views": "all", "elo": {"initial": 1000, "k": 60},
                 "pairing": "epb_code", "seed": 7, "parse_retries": 0,
                 "stop": {"games_per_image": 24, "max_rounds": 40}},
        "qa": {},
    }
    return Config(data).with_overrides(over)


@pytest.fixture()
def images(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    truth = {}
    for k in range(16):
        v = 30 + 13 * k
        name = f"121.4{k:05d}_31.2{k:06d}_121.4{k:05d}_31.2{k:06d}_{0 if k % 3 else 180}"
        img = np.full((48, 48, 3), v, np.uint8)
        img[0, 0] = k                                  # unique bytes
        imageio.write_jpeg(d / f"{name}.jpg", img, 95)
        truth[name] = v
    return d, truth


def test_register(tmp_path, server, images):
    d, truth = images
    cfg = _cfg(tmp_path, server, d)
    v = register.run(cfg)
    assert len(v) == 16 and set(v["view"]) == {"front", "back"}
    assert (cfg.work_dir / "02_views" / v["relpath"].iloc[0]).exists()


def test_scores_follow_truth_and_resume_is_exact(tmp_path, server, images):
    d, truth = images
    a = _cfg(tmp_path / "a", server, d)
    register.run(a)
    res = mllm.run(a)
    assert set(res["status"].values()) == {"done"}
    sa = pd.read_parquet(a.work_dir / "05_mllm" / "scores.parquet")
    s = sa[sa["dimension"] == "safety"].set_index("view_id")
    t = pd.Series(truth)[s.index]
    # ~17% of mock answers are flipped; K = 60 Elo stays noisier than Bradley-Terry on the same log
    assert spearman(s["bt"], t) > 0.85
    assert spearman(s["elo"], t) > 0.7
    assert (s["games"] >= 23).mean() > 0.9

    # same run, interrupted by the call budget twice, then finished
    b = _cfg(tmp_path / "b", server, d)
    register.run(b)
    assert set(mllm.run(b, max_calls=17)["status"].values()) == {"paused"}
    mllm.run(b, max_calls=200)
    mllm.run(b)
    sb = pd.read_parquet(b.work_dir / "05_mllm" / "scores.parquet")
    merged = sa.merge(sb, on=["view_id", "dimension", "version"], suffixes=("_a", "_b"))
    # answers to a given pair are deterministic, so ratings must match exactly
    assert np.allclose(merged["elo_a"], merged["elo_b"])


def test_settings_guard_and_dry_run(tmp_path, server, images):
    d, _ = images
    cfg = _cfg(tmp_path, server, d, **{"mllm.stop": {"games_per_image": 2, "max_rounds": 3}})
    register.run(cfg)
    mllm.run(cfg)
    changed = _cfg(tmp_path, server, d, **{"mllm.elo": {"initial": 1000, "k": 32}})
    with pytest.raises(SystemExit):
        mllm.run(changed)
    plan = mllm.run(changed, dry=True)
    assert plan["items"] == 16 and plan["calls_total"] > 0
    assert (changed.work_dir / "05_mllm" / "prompt_samples" / "safety__image_only.txt").exists()
    mllm.run(changed, force=True)                       # archives the old log
    assert list((changed.work_dir / "05_mllm").glob("comparisons.*.bak"))


def test_qa_report(tmp_path, server, images):
    d, _ = images
    cfg = _cfg(tmp_path, server, d)
    register.run(cfg)
    mllm.run(cfg)
    res = qa.run(cfg)
    diag = {r["run"]: r for r in res["diagnostics"]}
    assert diag["safety|image_only"]["valid_share"] == 1.0
    assert 0.0 <= diag["safety|image_only"]["first_shown_wins"] <= 1.0
    assert res["split_half"]["safety|image_only"]["spearman_halves"] > 0.3
    assert (cfg.work_dir / "07_qa" / "report.md").exists()
