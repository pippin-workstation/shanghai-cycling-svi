"""SQLite log of every planned pair and every MLLM answer.

The log is the primary record: Elo ratings can always be rebuilt by replaying
it, and an interrupted run resumes from the pairs that have no answer yet.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS pairs(
    run TEXT, round INTEGER, idx INTEGER, item_a TEXT, item_b TEXT,
    shown_first TEXT, seed INTEGER, PRIMARY KEY(run, round, idx));
CREATE TABLE IF NOT EXISTS results(
    run TEXT, round INTEGER, idx INTEGER,
    valid INTEGER, outcome_a REAL, shown_winner TEXT, error TEXT,
    confidence REAL, score_a REAL, score_b REAL, reasoning TEXT, raw TEXT,
    latency_s REAL, prompt_tokens INTEGER, completion_tokens INTEGER, attempts INTEGER,
    created_at TEXT, PRIMARY KEY(run, round, idx));
CREATE TABLE IF NOT EXISTS rounds(
    run TEXT, round INTEGER, n_pairs INTEGER, n_valid INTEGER, mean_abs_change REAL,
    rank_stability REAL, min_games INTEGER, finished_at TEXT, PRIMARY KEY(run, round));
"""


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---- meta
    def get_meta(self, key: str):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?, ?)",
                        (key, json.dumps(value, ensure_ascii=False, default=str)))
        self.db.commit()

    # ---- pairs and results
    def add_pairs(self, run: str, rnd: int, rows: list[tuple[int, str, str, str, int]]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO pairs VALUES(?,?,?,?,?,?,?)",
                            [(run, rnd, *r) for r in rows])
        self.db.commit()

    def pairs(self, run: str, rnd: int) -> list[tuple]:
        return self.db.execute(
            "SELECT idx, item_a, item_b, shown_first, seed FROM pairs WHERE run=? AND round=? ORDER BY idx",
            (run, rnd)).fetchall()

    def add_result(self, run: str, rnd: int, idx: int, r: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run, rnd, idx, int(r["valid"]), r.get("outcome_a"), r.get("shown_winner"), r.get("error"),
             r.get("confidence"), r.get("score_a"), r.get("score_b"), r.get("reasoning"), r.get("raw"),
             r.get("latency_s"), r.get("prompt_tokens"), r.get("completion_tokens"), r.get("attempts"),
             _now()))
        self.db.commit()

    def results(self, run: str, rnd: int) -> dict[int, tuple]:
        rows = self.db.execute("SELECT idx, valid, outcome_a FROM results WHERE run=? AND round=?",
                               (run, rnd)).fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}

    def finish_round(self, run: str, rnd: int, n_pairs: int, n_valid: int, mean_abs_change: float,
                     rank_stability: float, min_games: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO rounds VALUES(?,?,?,?,?,?,?,?)",
                        (run, rnd, n_pairs, n_valid, mean_abs_change, rank_stability, min_games, _now()))
        self.db.commit()

    def finished_rounds(self, run: str) -> list[int]:
        return [r[0] for r in self.db.execute(
            "SELECT round FROM rounds WHERE run=? ORDER BY round", (run,)).fetchall()]

    def n_calls(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM results").fetchone()[0]

    def comparisons(self, run: str | None = None):
        """All answered pairs (valid or not) joined with their plan."""
        q = ("SELECT p.run, p.round, p.idx, p.item_a, p.item_b, p.shown_first, r.valid, r.outcome_a, "
             "r.shown_winner, r.error, r.confidence, r.score_a, r.score_b, r.latency_s, "
             "r.prompt_tokens, r.completion_tokens, r.attempts "
             "FROM pairs p JOIN results r ON p.run=r.run AND p.round=r.round AND p.idx=r.idx")
        args: tuple = ()
        if run:
            q += " WHERE p.run=?"
            args = (run,)
        return self.db.execute(q + " ORDER BY p.run, p.round, p.idx", args).fetchall()

    def round_table(self):
        return self.db.execute("SELECT * FROM rounds ORDER BY run, round").fetchall()
