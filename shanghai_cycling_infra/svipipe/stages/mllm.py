"""Stage 5: MLLM pairwise comparisons and Elo ratings (EPB replication).

One Elo run per (dimension, version). `image_only` sends the two images and
the EPB dimension prompt; `geo_context` adds the 04_context text blocks.

Each round: plan the pairs (stored first, so a crash never changes them),
ask the model for every pair concurrently, then update Elo in pair order.
Stopping: every image (98th percentile) has `games_per_image` valid games,
or optional rank-stability / mean-change criteria, or `max_rounds`.

Output (`05_mllm/`): comparisons.sqlite (full log, incl. raw answers),
scores.parquet (long), scores_wide.parquet, comparisons.parquet, prompt_samples/.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from svipipe.config import Config, stable_hash
from svipipe.manifest import now, write_manifest
from svipipe.mllm import prompts_epb
from svipipe.mllm.client import MLLMClient, MLLMError, image_data_url
from svipipe.mllm.elo import EloState, bradley_terry, pair_key, pairs_epb_code, pairs_swiss, spearman
from svipipe.mllm.parse import parse_epb
from svipipe.mllm.store import Store
from svipipe.stages.cv import load_views, view_path

log = logging.getLogger(__name__)
STAGE = "05_mllm"
VERSIONS = ("image_only", "geo_context")


@dataclass
class Run:
    dimension: str
    version: str

    @property
    def name(self) -> str:
        return f"{self.dimension}|{self.version}"


def runs_of(m: dict) -> list[Run]:
    dims = m.get("dimensions") or ["accessibility", "safety", "comfort"]
    versions = m.get("versions") or list(VERSIONS)
    for d in dims:
        if d not in prompts_epb.DIMENSIONS:
            raise SystemExit(f"[mllm] unknown dimension {d!r}; choose from {prompts_epb.DIMENSIONS}")
    for v in versions:
        if v not in VERSIONS:
            raise SystemExit(f"[mllm] unknown version {v!r}; choose from {VERSIONS}")
    return [Run(d, v) for d in dims for v in versions]


def load_items(cfg: Config) -> pd.DataFrame:
    m = cfg.section("mllm")
    views = load_views(cfg)
    sv = m.get("score_views") or ["front"]
    if sv != "all":
        views = views[views["view"].isin(sv)]
    ctx_f = cfg.work_dir / "04_context" / "context.parquet"
    cols = ["semantic_text", "safety_text", "poi_text"]
    if ctx_f.exists():
        ctx = pd.read_parquet(ctx_f)[["view_id", *cols]]
        views = views.merge(ctx, on="view_id", how="left")
    else:
        for c in cols:
            views[c] = None
    return views.sort_values("view_id").reset_index(drop=True)


def result_settings(cfg: Config) -> dict:
    """Settings that change answers or pairings (a changed hash needs a new log)."""
    m = cfg.section("mllm")
    keys = ("base_url", "model", "params", "prompt_set", "elo", "pairing", "randomise_order", "seed",
            "score_views", "parse_retries")
    return {"mllm": {k: m.get(k) for k in keys}, "context": cfg.section("context")}


def _seed(base: int, run: str, rnd: int, idx: int) -> int:
    return (int(base) * 1_000_003 + zlib.crc32(run.encode()) + rnd * 100_003 + idx) % (2 ** 31 - 1)


class Budget:
    def __init__(self, max_calls: int | None):
        self.max = max_calls
        self.used = 0

    def take(self) -> bool:
        if self.max is not None and self.used >= self.max:
            return False
        self.used += 1
        return True


class Runner:
    def __init__(self, cfg: Config, items: pd.DataFrame, store: Store, budget: Budget):
        self.cfg = cfg
        self.m = cfg.section("mllm")
        self.items = items.set_index("view_id")
        self.store = store
        self.budget = budget
        elo = self.m.get("elo") or {}
        self.initial = float(elo.get("initial", 1000.0))
        self.k = float(elo.get("k", 60.0))
        self.scale = float(elo.get("scale", 400.0))
        self.params = dict(self.m.get("params") or {"temperature": 0.7, "max_tokens": 2048})
        self.stop = self.m.get("stop") or {}
        self.calls = 0
        self.valid = 0
        self.t0 = time.time()

    # ---- one comparison
    def _ctx(self, item: str, version: str) -> dict | None:
        if version != "geo_context":
            return None
        row = self.items.loc[item]
        return {k: (row[k] if isinstance(row[k], str) else None)
                for k in ("semantic_text", "safety_text", "poi_text")}

    def _url(self, item: str) -> str:
        return image_data_url(view_path(self.cfg, self.items.loc[item, "relpath"]))

    async def compare(self, client: MLLMClient, run: Run, rnd: int, pair: tuple) -> None:
        idx, a, b, shown_first, seed = pair
        first, second = (a, b) if shown_first == "a" else (b, a)
        prompt = prompts_epb.render(run.dimension, self._ctx(first, run.version),
                                    self._ctx(second, run.version))
        msgs = prompts_epb.messages(prompt, self._url(first), self._url(second))
        params = dict(self.params)
        max_tokens = int(params.pop("max_tokens", 2048))
        temperature = float(params.pop("temperature", 0.7))
        tries = 1 + int(self.m.get("parse_retries", 1))
        rec = {"valid": False, "attempts": 0}
        for attempt in range(tries):
            if not self.budget.take():
                return                                   # budget spent: leave the pair open
            rec["attempts"] = attempt + 1
            try:
                res = await client.chat(msgs, max_tokens=max_tokens, temperature=temperature,
                                        seed=seed + attempt, **params)
            except MLLMError as e:
                rec.update(error=f"api: {e}"[:500])
                break
            j = parse_epb(res.text)
            rec.update(raw=res.text, latency_s=res.latency_s, prompt_tokens=res.prompt_tokens,
                       completion_tokens=res.completion_tokens, error=j.error,
                       shown_winner=j.winner, confidence=j.confidence, reasoning=j.reasoning)
            if j.valid:
                a_first = shown_first == "a"
                if j.winner == "DRAW":
                    outcome = 0.5
                elif j.winner == "A":
                    outcome = 1.0 if a_first else 0.0
                else:
                    outcome = 0.0 if a_first else 1.0
                rec.update(valid=True, outcome_a=outcome,
                           score_a=j.score_a if a_first else j.score_b,
                           score_b=j.score_b if a_first else j.score_a, error=None)
                break
        self.calls += rec["attempts"]
        self.valid += int(rec["valid"])
        self.store.add_result(run.name, rnd, idx, rec)

    # ---- one run
    def _plan(self, run: Run, state: EloState, rnd: int, seen: set) -> list[tuple]:
        seed = int(self.m.get("seed", 2022))
        rng = np.random.default_rng([seed, zlib.crc32(run.name.encode()), rnd])
        strategy = self.m.get("pairing", "epb_code")
        if strategy == "swiss":
            pairs = pairs_swiss(state, rng, seen)
        elif strategy == "epb_code":
            pairs = pairs_epb_code(state, rng, seen)
        else:
            raise SystemExit(f"[mllm] unknown pairing {strategy!r} (epb_code | swiss)")
        rand = bool(self.m.get("randomise_order", True))
        rows = [(i, a, b, ("a" if (not rand or rng.random() < 0.5) else "b"), _seed(seed, run.name, rnd, i))
                for i, (a, b) in enumerate(pairs)]
        self.store.add_pairs(run.name, rnd, rows)
        return self.store.pairs(run.name, rnd)

    def _apply(self, state: EloState, planned: list[tuple], results: dict, seen: set) -> tuple[float, int]:
        change = np.zeros(len(state.items))
        n_valid = 0
        for idx, a, b, _, _ in planned:
            seen.add(pair_key(a, b))
            valid, outcome = results.get(idx, (0, None))
            if valid and outcome is not None:
                da, db = state.update(a, b, float(outcome))
                change[state.index[a]] += da
                change[state.index[b]] += db
                n_valid += 1
        played = change > 0
        return (float(change[played].mean()) if played.any() else 0.0), n_valid

    def _should_stop(self, state: EloState, history: list, changes: list, rnd: int) -> bool:
        s = self.stop
        if rnd >= int(s.get("max_rounds", 60)):
            return True
        q_games = float(np.quantile(state.games, float(s.get("games_quantile", 0.02)))) if len(state.games) else 0
        target = s.get("games_per_image", 20)
        if target and q_games >= float(target):
            return True
        min_games = float(s.get("min_games", 10))
        lag = int(s.get("stability_lag", 2))
        thr = s.get("rank_stability")
        if thr and len(history) > lag and q_games >= min_games:
            if spearman(history[-1], history[-1 - lag]) >= float(thr):
                return True
        tol = s.get("mean_abs_change")
        if tol and len(changes) >= 2 and q_games >= min_games and max(changes[-2:]) < float(tol):
            return True
        return False

    async def run_one(self, client: MLLMClient, run: Run) -> str:
        state = EloState(list(self.items.index), self.initial, self.k, self.scale)
        seen: set = set()
        history, changes = [], []
        finished = set(self.store.finished_rounds(run.name))
        lag = int(self.stop.get("stability_lag", 2))
        rnd = 0
        while True:
            planned = self.store.pairs(run.name, rnd)
            if rnd in finished:                          # replay a finished round
                ch, _ = self._apply(state, planned, self.store.results(run.name, rnd), seen)
                history.append(state.r.copy())
                changes.append(ch)
                rnd += 1
                continue
            if not planned:
                if self._should_stop(state, history, changes, rnd):
                    return "done"
                planned = self._plan(run, state, rnd, seen)
            done = self.store.results(run.name, rnd)
            todo = [p for p in planned if p[0] not in done]
            await asyncio.gather(*[self.compare(client, run, rnd, p) for p in todo])
            results = self.store.results(run.name, rnd)
            if len(results) < len(planned):
                return "paused"                           # budget reached mid-round
            ch, n_valid = self._apply(state, planned, results, seen)
            history.append(state.r.copy())
            changes.append(ch)
            stab = spearman(history[-1], history[-1 - lag]) if len(history) > lag else float("nan")
            self.store.finish_round(run.name, rnd, len(planned), n_valid, ch, stab, int(state.games.min()))
            log.info("%s round %d: %d/%d valid, mean |dElo| %.1f, rank stability %.3f, games p2 %d",
                     run.name, rnd, n_valid, len(planned), ch, stab,
                     int(np.quantile(state.games, 0.02)))
            rnd += 1

    async def run_all(self, runs: list[Run]) -> dict:
        async with MLLMClient.from_config(self.m) as client:
            reporter = asyncio.create_task(self._report())
            try:
                status = await asyncio.gather(*[self.run_one(client, r) for r in runs])
            finally:
                reporter.cancel()
        return {r.name: s for r, s in zip(runs, status)}

    async def _report(self, every: float = 60.0) -> None:
        while True:
            await asyncio.sleep(every)
            el = time.time() - self.t0
            log.info("progress: %d calls (%.2f/s), %d valid", self.calls, self.calls / max(el, 1e-9),
                     self.valid)


# ---------------------------------------------------------------- scores
def replay_scores(store: Store, items: list[str], run: str, initial: float, k: float,
                  scale: float) -> pd.DataFrame:
    state = EloState(items, initial, k, scale)
    comps = []
    for row in store.comparisons(run):
        _, rnd, idx, a, b, _, valid, outcome = row[:8]
        if valid and outcome is not None and a in state.index and b in state.index:
            state.update(a, b, float(outcome))
            comps.append((a, b, float(outcome)))
    bt = bradley_terry(items, comps) if comps else np.full(len(items), np.nan)
    d, v = run.split("|")
    return pd.DataFrame({"view_id": items, "dimension": d, "version": v, "elo": state.r,
                         "bt": bt, "games": state.games, "wins": state.wins, "draws": state.draws})


def export(cfg: Config, store: Store, items: pd.DataFrame, runs: list[Run]) -> pd.DataFrame:
    m = cfg.section("mllm")
    elo = m.get("elo") or {}
    st = cfg.stage_dir(STAGE)
    ids = list(items["view_id"])
    long = pd.concat([replay_scores(store, ids, r.name, float(elo.get("initial", 1000)),
                                    float(elo.get("k", 60)), float(elo.get("scale", 400))) for r in runs],
                     ignore_index=True)
    long = long.merge(items[["view_id", "pano_id", "view"]], on="view_id", how="left")
    long.to_parquet(st / "scores.parquet", index=False)
    wide = long.pivot_table(index=["view_id", "pano_id", "view"], columns=["dimension", "version"],
                            values=["elo", "bt", "games"])
    wide.columns = [f"{d}__{v}__{s}" for s, d, v in wide.columns]
    wide.reset_index().to_parquet(st / "scores_wide.parquet", index=False)
    comp = pd.DataFrame(store.comparisons(), columns=[
        "run", "round", "idx", "item_a", "item_b", "shown_first", "valid", "outcome_a", "shown_winner",
        "error", "confidence", "score_a", "score_b", "latency_s", "prompt_tokens", "completion_tokens",
        "attempts"])
    comp.to_parquet(st / "comparisons.parquet", index=False)
    return long


# ---------------------------------------------------------------- dry run
def dry_run(cfg: Config, items: pd.DataFrame, runs: list[Run]) -> dict:
    m = cfg.section("mllm")
    st = cfg.stage_dir(STAGE)
    out = st / "prompt_samples"
    out.mkdir(parents=True, exist_ok=True)
    n = len(items)
    games = float((m.get("stop") or {}).get("games_per_image", 20))
    calls_per_run = n / 2.0 * games * (1.0 + 0.05)       # ~5% extra for invalid answers
    total = calls_per_run * len(runs)
    price = m.get("price_per_1k_tokens") or {}
    tok_in, tok_out = float(m.get("est_prompt_tokens", 2600)), float(m.get("est_completion_tokens", 600))
    cost = None
    if price:
        cost = total * (tok_in / 1000 * float(price.get("input", 0)) + tok_out / 1000 * float(price.get("output", 0)))
    if n >= 2:
        sample = items.head(2).set_index("view_id")
        a, b = sample.index[0], sample.index[1]

        def ctx(item: str, version: str) -> dict | None:
            if version == "image_only":
                return None
            row = sample.loc[item]
            return {k: (row[k] if isinstance(row[k], str) else None)
                    for k in ("semantic_text", "safety_text", "poi_text")}

        for r in runs:
            p = prompts_epb.render(r.dimension, ctx(a, r.version), ctx(b, r.version))
            msgs = prompts_epb.messages(p, f"<image {a}>", f"<image {b}>")
            (out / f"{r.dimension}__{r.version}.txt").write_text(p, encoding="utf-8")
            (out / f"{r.dimension}__{r.version}.messages.json").write_text(
                json.dumps(msgs, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"items": n, "runs": [r.name for r in runs], "games_per_image": games,
               "calls_per_run": round(calls_per_run), "calls_total": round(total),
               "est_tokens_per_call": [tok_in, tok_out], "est_cost": cost, "model": m.get("model"),
               "base_url": m.get("base_url"), "prompt_samples": str(out)}
    log.info("dry run: %d items, %d runs, about %s calls%s; prompt samples in %s", n, len(runs),
             f"{total:,.0f}", f", est. cost {cost:,.0f}" if cost is not None else "", out)
    return summary


# ---------------------------------------------------------------- entry
def run(cfg: Config, dry: bool = False, max_calls: int | None = None, force: bool = False,
        limit: int | None = None) -> dict:
    m = cfg.section("mllm")
    runs = runs_of(m)
    items = load_items(cfg)
    if limit:
        items = items.head(limit)
    if len(items) < 2:
        raise SystemExit("[mllm] fewer than two images to compare")
    if any(r.version == "geo_context" for r in runs) and not (cfg.work_dir / "04_context" / "context.parquet").exists():
        raise SystemExit("[mllm] the geo_context version needs `svipipe context` first")
    if dry:
        return dry_run(cfg, items, runs)
    st = cfg.stage_dir(STAGE)
    db = st / "comparisons.sqlite"
    settings = result_settings(cfg)
    h = stable_hash(settings)
    items_hash = stable_hash(sorted(items["view_id"]))
    if db.exists():
        old = Store(db)
        old_h, old_items = old.get_meta("settings_hash"), old.get_meta("items_hash")
        old.close()
        if (old_h and old_h != h) or (old_items and old_items != items_hash):
            if not force:
                raise SystemExit(f"[mllm] {db} was built with other settings or another image set. "
                                 "Use --force to archive it and start a new log.")
            shutil.move(str(db), str(db.with_suffix(f".{time.strftime('%Y%m%d-%H%M%S')}.bak")))
    store = Store(db)
    store.set_meta("settings_hash", h)
    store.set_meta("settings", settings)
    store.set_meta("items_hash", items_hash)
    store.set_meta("started_or_resumed_at", now())
    budget = Budget(max_calls if max_calls is not None else m.get("max_calls"))
    log.info("mllm: %d images, runs %s, model %s at %s", len(items), [r.name for r in runs],
             m.get("model"), m.get("base_url"))
    runner = Runner(cfg, items, store, budget)
    status = asyncio.run(runner.run_all(runs))
    long = export(cfg, store, items, runs)
    counts = {"items": len(items), "calls_this_session": runner.calls, "valid_this_session": runner.valid,
              "calls_total": store.n_calls(), **{f"status_{k}": v for k, v in status.items()}}
    write_manifest(st, STAGE, "complete" if all(s == "done" for s in status.values()) else "paused",
                   settings=settings, settings_hash=h, counts=counts)
    store.close()
    log.info("mllm: %s", status)
    return {"status": status, "scores": len(long), **counts}
