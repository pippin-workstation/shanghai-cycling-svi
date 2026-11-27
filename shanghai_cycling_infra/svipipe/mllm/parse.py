"""Parse and validate MLLM answers with the EPB rules.

Mirrors QwenVLApiService.extractJsonContent (first "{" to last "}") and
isValidAiResponse: winner exactly "A", "B" or "DRAW"; reasoning at least 10
characters; both scene analyses present; both scores within 1.0-5.0. Invalid
answers do not update the Elo ratings (as in EPB).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from svipipe.mllm.client import extract_json


@dataclass
class Judgement:
    valid: bool
    winner: str | None = None          # "A", "B" or "DRAW" as shown to the model
    error: str | None = None
    confidence: float | None = None
    score_a: float | None = None
    score_b: float | None = None
    reasoning: str | None = None
    scene_a: str | None = None
    scene_b: str | None = None
    key_differences: list = field(default_factory=list)
    dimension_analysis: str | None = None


def _json(text: str) -> dict | None:
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(text[i:j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return extract_json(text)


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_epb(text: str) -> Judgement:
    obj = _json(text or "")
    if obj is None:
        return Judgement(False, error="no JSON in reply")
    winner = obj.get("winner")
    winner = str(winner).strip() if winner is not None else None
    reasoning = obj.get("reasoning")
    reasoning = str(reasoning) if reasoning is not None else None
    j = Judgement(
        valid=False, winner=winner, confidence=_num(obj.get("confidence")),
        score_a=_num(obj.get("sceneA_score")), score_b=_num(obj.get("sceneB_score")),
        reasoning=reasoning, scene_a=obj.get("sceneA_analysis"), scene_b=obj.get("sceneB_analysis"),
        key_differences=obj.get("key_differences") if isinstance(obj.get("key_differences"), list) else [],
        dimension_analysis=obj.get("dimension_analysis"),
    )
    if winner is None or not reasoning or not reasoning.strip():
        j.error = "missing winner or reasoning"
    elif winner not in ("A", "B", "DRAW"):
        j.error = f"invalid winner {winner!r}"
    elif j.score_a is None or j.score_b is None:
        j.error = "missing scores"
    elif not (1.0 <= j.score_a <= 5.0 and 1.0 <= j.score_b <= 5.0):
        j.error = "scores out of range"
    elif not (str(j.scene_a or "").strip() and str(j.scene_b or "").strip()):
        j.error = "missing scene analyses"
    elif len(reasoning) < 10:
        j.error = "reasoning too short"
    else:
        j.valid = True
    return j
