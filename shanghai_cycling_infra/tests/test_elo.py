import numpy as np
import pytest

from svipipe.mllm.elo import (EloState, bradley_terry, expected, pair_key, pairs_epb_code,
                              pairs_swiss, spearman)


def test_epb_update_rule():
    s = EloState(["a", "b"], initial=1000, k=60)
    s.update("a", "b", 1.0)
    assert s.r.tolist() == pytest.approx([1030.0, 970.0])      # K * (1 - 0.5)
    s.update("a", "b", 0.5)                                     # draw moves the higher one down
    assert s.r[0] < 1030.0 and s.r[1] > 970.0
    assert s.games.tolist() == [2, 2] and s.draws.tolist() == [1, 1]
    assert expected(1000, 1000) == 0.5


@pytest.mark.parametrize("strategy", [pairs_epb_code, pairs_swiss])
def test_each_image_plays_at_most_once_per_round(strategy):
    rng = np.random.default_rng(0)
    s = EloState([f"i{k}" for k in range(41)])
    seen: set = set()
    for _ in range(5):
        pairs = strategy(s, rng, seen)
        flat = [x for p in pairs for x in p]
        assert len(flat) == len(set(flat)) == 40              # odd count: one sits out
        assert all(a != b for a, b in pairs)
        for a, b in pairs:
            s.update(a, b, 1.0 if a < b else 0.0)
            seen.add(pair_key(a, b))
    assert s.games.max() - s.games.min() <= 2


def test_swiss_pairs_neighbours_after_first_round():
    rng = np.random.default_rng(1)
    s = EloState([f"i{k:02d}" for k in range(20)])
    s.r = np.arange(20, dtype=float) * 50
    s.games[:] = 3
    pairs = pairs_swiss(s, rng, set())
    gaps = [abs(s.r[s.index[a]] - s.r[s.index[b]]) for a, b in pairs]
    assert max(gaps) == 50


def test_epb_code_avoids_repeats_when_possible():
    rng = np.random.default_rng(2)
    s = EloState([f"i{k}" for k in range(30)])
    seen: set = set()
    repeats = 0
    for _ in range(6):
        for a, b in pairs_epb_code(s, rng, seen):
            repeats += pair_key(a, b) in seen
            seen.add(pair_key(a, b))
            s.update(a, b, 1.0)
    assert repeats <= 3


def test_bradley_terry_recovers_order():
    rng = np.random.default_rng(3)
    items = [f"i{k}" for k in range(30)]
    true = np.linspace(-2, 2, 30)
    comps = []
    for _ in range(3000):
        i, j = rng.choice(30, 2, replace=False)
        p = 1 / (1 + np.exp(-(true[i] - true[j])))
        comps.append((items[i], items[j], float(rng.random() < p)))
    bt = bradley_terry(items, comps)
    assert spearman(bt, true) > 0.95
    assert np.isfinite(bt).all()
