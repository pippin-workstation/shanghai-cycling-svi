"""Throughput test of the MLLM server (Gate 2), with a projection of run time.

Sends random image pairs with a generic comparison prompt at several
concurrency levels and reports pairs per second. The prompt only exercises
the server; it is not the EPB prompt, so judge speed here, not answers.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from svipipe import imageio, projection
from svipipe.config import Config
from svipipe.manifest import now
from svipipe.mllm.client import MLLMClient, MLLMError, extract_json, image_data_url, pair_messages

log = logging.getLogger(__name__)

STAGE = "05_mllm"
SYSTEM = "You compare two street-view images from the point of view of a cyclist."
PROMPT = ('Which street looks better for cycling? Reply only with JSON: '
          '{"winner": "A" or "B", "reason": "<one short sentence>"}')


def _images(cfg: Config, image_dir: str | None, need: int) -> list[Path]:
    if image_dir:
        files = sorted(Path(image_dir).rglob("*.jpg"))
        if not files:
            raise SystemExit(f"[bench] no .jpg files in {image_dir}")
        return files[:max(need, 2)]
    views = cfg.work_dir / "02_views" / "views.parquet"
    if views.exists():
        df = pd.read_parquet(views)
        df = df[df["status"].isin(["rendered", "exists"])]
        if len(df) >= 2:
            return [cfg.work_dir / "02_views" / r for r in df["relpath"].head(max(need, 2))]
    from svipipe import synthetic  # no rendered views yet: synthetic stand-ins
    d = cfg.stage_dir(STAGE) / "bench" / "_synthetic"
    pano = synthetic.coded_panorama(2048, 1024, markers=True)
    files = []
    for k in range(8):
        f = d / f"synthetic_{k}.jpg"
        if not f.exists():
            imageio.write_jpeg(f, projection.render_view(pano, k * 45, 90, 1024, 512), 90)
        files.append(f)
    log.warning("no rendered views found; benchmarking with synthetic images (token counts may differ)")
    return files


async def _level(cfg: Config, urls: list[str], pairs: list[tuple[int, int]], concurrency: int,
                 max_tokens: int, temperature: float) -> dict:
    async with MLLMClient.from_config(cfg.section("mllm"), concurrency=concurrency) as client:
        async def one(a: int, b: int):
            return await client.chat(pair_messages(PROMPT, urls[a], urls[b], SYSTEM),
                                     max_tokens=max_tokens, temperature=temperature)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[one(a, b) for a, b in pairs], return_exceptions=True)
        elapsed = time.perf_counter() - t0
    ok = [r for r in res if not isinstance(r, Exception)]
    errors = [str(r) for r in res if isinstance(r, Exception)]
    parsed = sum(1 for r in ok if (extract_json(r.text) or {}).get("winner") in ("A", "B"))
    lat = sorted(r.latency_s for r in ok)
    tok_in = [r.prompt_tokens for r in ok if r.prompt_tokens]
    tok_out = [r.completion_tokens for r in ok if r.completion_tokens]
    return {
        "concurrency": concurrency, "pairs": len(pairs), "ok": len(ok), "errors": len(errors),
        "first_error": errors[0][:300] if errors else None,
        "elapsed_s": round(elapsed, 2), "pairs_per_s": round(len(ok) / elapsed, 3) if elapsed else 0.0,
        "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None,
        "prompt_tokens_mean": round(float(np.mean(tok_in)), 1) if tok_in else None,
        "completion_tokens_mean": round(float(np.mean(tok_out)), 1) if tok_out else None,
        "parsed_share": round(parsed / len(ok), 3) if ok else 0.0,
    }


async def _check_server(cfg: Config) -> list[str]:
    async with MLLMClient.from_config(cfg.section("mllm"), concurrency=1, timeout_s=10) as client:
        return await client.list_models()


def run(cfg: Config, n_pairs: int | None = None, concurrency: list[int] | None = None,
        image_dir: str | None = None) -> dict:
    b = cfg.section("bench")
    m = cfg.section("mllm")
    n_pairs = int(n_pairs or b.get("n_pairs", 200))
    levels = [int(c) for c in (concurrency or b.get("concurrency", [8, 16, 32]))]
    try:
        models = asyncio.run(_check_server(cfg))
    except Exception as e:
        raise SystemExit(f"[bench] cannot reach the MLLM server at {m.get('base_url')}: {e}\n"
                         "Start it first (docker compose up -d in docker/) and wait until "
                         "'docker compose logs vllm' shows the server is ready.")
    if m.get("model") not in models:
        raise SystemExit(f"[bench] model {m.get('model')!r} not served; server offers {models}. "
                         "Set mllm.model to the served-model-name.")
    files = _images(cfg, image_dir, 2 * n_pairs)
    urls = [image_data_url(f) for f in files]
    rng = random.Random(int(b.get("seed", 0)))
    pairs = []
    while len(pairs) < n_pairs:
        a, c = rng.sample(range(len(urls)), 2)
        pairs.append((a, c))
    log.info("benchmarking %s with %d pairs at concurrency %s", m.get("model"), n_pairs, levels)
    results = []
    for c in levels:
        r = asyncio.run(_level(cfg, urls, pairs, c, int(b.get("max_tokens", 200)),
                               float(b.get("temperature", 0.0))))
        log.info("concurrency %3d: %.2f pairs/s, p50 latency %ss, %d errors, parsed %.0f%%",
                 c, r["pairs_per_s"], r["latency_p50_s"], r["errors"], 100 * r["parsed_share"])
        results.append(r)
    best = max(results, key=lambda r: r["pairs_per_s"])
    n_img = int(b.get("n_images", 20000))
    matches = float(b.get("matches_per_image", 20))
    dims = int(b.get("dimensions", 3))
    versions = int(b.get("versions", 2))
    total = n_img * matches / 2.0 * dims * versions
    days = total / best["pairs_per_s"] / 86400.0 if best["pairs_per_s"] else float("inf")
    summary = {
        "written_at": now(), "model": m.get("model"), "base_url": m.get("base_url"),
        "images_used": len(files), "levels": results, "best_concurrency": best["concurrency"],
        "projection": {"images": n_img, "matches_per_image": matches, "dimensions": dims,
                       "versions": versions, "pair_calls": total, "days_at_best_rate": round(days, 2)},
    }
    out = cfg.stage_dir(STAGE) / "bench"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"bench_{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("best: %.2f pairs/s at concurrency %d -> %s pair calls take about %.1f days (%s)",
             best["pairs_per_s"], best["concurrency"], f"{total:,.0f}", days, f)
    return summary
