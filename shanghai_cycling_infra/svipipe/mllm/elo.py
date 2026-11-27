"""Elo ratings, pairing strategies and a Bradley-Terry check.

EPB code (EloRatingService): initial 1000, K = 60, scale 400, draw = 0.5 each.
Pairing strategies, both played in rounds where every image plays once:
- `epb_code`: the EPB app's rule (least-compared image first, random
  partner, no recent repeats), batched so that games stay balanced;
- `swiss`: the EPB paper's description (partners with similar ratings).
"""
from __future__ import annotations

import numpy as np


def expected(ra: float, rb: float, scale: float = 400.0) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / scale))


class EloState:
    def __init__(self, items: list[str], initial: float = 1000.0, k: float = 60.0, scale: float = 400.0):
        self.items = list(items)
        self.index = {it: i for i, it in enumerate(self.items)}
        n = len(self.items)
        self.r = np.full(n, float(initial))
        self.games = np.zeros(n, dtype=np.int64)
        self.wins = np.zeros(n, dtype=np.int64)
        self.draws = np.zeros(n, dtype=np.int64)
        self.k = float(k)
        self.scale = float(scale)

    def update(self, a: str, b: str, outcome_a: float) -> tuple[float, float]:
        """outcome_a: 1 win, 0.5 draw, 0 loss. Returns the absolute rating changes."""
        i, j = self.index[a], self.index[b]
        ea = expected(self.r[i], self.r[j], self.scale)
        da = self.k * (outcome_a - ea)
        db = self.k * ((1.0 - outcome_a) - (1.0 - ea))
        self.r[i] += da
        self.r[j] += db
        self.games[i] += 1
        self.games[j] += 1
        if outcome_a == 0.5:
            self.draws[i] += 1
            self.draws[j] += 1
        elif outcome_a == 1.0:
            self.wins[i] += 1
        else:
            self.wins[j] += 1
        return abs(da), abs(db)


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _drop_extra(order: list[int], games: np.ndarray) -> list[int]:
    """With an odd count, the image with most games sits the round out."""
    if len(order) % 2:
        order = sorted(order, key=lambda i: games[i])[:-1]
    return order


def pairs_epb_code(state: EloState, rng: np.random.Generator, seen: set) -> list[tuple[str, str]]:
    idx = list(rng.permutation(len(state.items)))
    idx = _drop_extra(sorted(idx, key=lambda i: state.games[i]), state.games)
    idx = list(rng.permutation(idx))
    pairs = [[idx[k], idx[k + 1]] for k in range(0, len(idx), 2)]
    for p in range(len(pairs)):                       # break repeats by swapping partners
        for _ in range(10):
            a, b = state.items[pairs[p][0]], state.items[pairs[p][1]]
            if pair_key(a, b) not in seen or len(pairs) < 2:
                break
            q = int(rng.integers(len(pairs)))
            if q != p:
                pairs[p][1], pairs[q][1] = pairs[q][1], pairs[p][1]
    return [(state.items[a], state.items[b]) for a, b in pairs]


def pairs_swiss(state: EloState, rng: np.random.Generator, seen: set, window: int = 8) -> list[tuple[str, str]]:
    if state.games.sum() == 0:                         # first round: random
        return pairs_epb_code(state, rng, seen)
    jitter = rng.uniform(-1e-6, 1e-6, len(state.items))
    order = [int(i) for i in np.argsort(-(state.r + jitter))]
    order = _drop_extra(order, state.games)
    order = sorted(order, key=lambda i: -(state.r[i] + jitter[i]))
    free = list(order)
    pairs = []
    while len(free) >= 2:
        a = free.pop(0)
        pick = 0
        for k in range(min(window, len(free))):
            if pair_key(state.items[a], state.items[free[k]]) not in seen:
                pick = k
                break
        b = free.pop(pick)
        pairs.append((state.items[a], state.items[b]))
    return pairs


def bradley_terry(items: list[str], comparisons: list[tuple[str, str, float]], iters: int = 500,
                  prior: float = 0.5, tol: float = 1e-9) -> np.ndarray:
    """Bradley-Terry strengths by the MM algorithm, returned on an Elo-like scale
    (1000 + 400 * log10 strength, centred). A virtual draw of weight `prior`
    against an average opponent keeps undefeated images finite."""
    idx = {it: i for i, it in enumerate(items)}
    n = len(items)
    w = np.full(n, prior)                              # (fractional) wins incl. the prior draw
    pairs: dict[tuple[int, int], float] = {}
    for a, b, oa in comparisons:
        i, j = idx[a], idx[b]
        w[i] += oa
        w[j] += 1.0 - oa
        key = (i, j) if i < j else (j, i)
        pairs[key] = pairs.get(key, 0.0) + 1.0
    pi_idx = np.array([k[0] for k in pairs], dtype=np.int64)
    pj_idx = np.array([k[1] for k in pairs], dtype=np.int64)
    nij = np.array(list(pairs.values()), dtype=float)
    p = np.ones(n)
    for _ in range(iters):
        denom = 2.0 * prior / (p + 1.0)                # prior games against a strength-1 opponent
        t = nij / (p[pi_idx] + p[pj_idx])
        np.add.at(denom, pi_idx, t)
        np.add.at(denom, pj_idx, t)
        new = w / denom
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    return 1000.0 + 400.0 * np.log10(p)


def spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])
