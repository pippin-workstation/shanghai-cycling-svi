"""Async client for OpenAI-compatible chat endpoints (vLLM, DashScope, ...).

Images travel as base64 data URLs inside the request, as in the EPB code, so
the model server never needs access to the image folders (useful when vLLM
runs inside Docker/WSL2 and the images sit on a Windows drive).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class MLLMError(RuntimeError):
    """Request failed for good (bad request, or retries exhausted)."""


class _Retryable(Exception):
    pass


@dataclass
class ChatResult:
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    attempts: int
    raw: dict


def image_data_url(source: str | Path | bytes, mime: str = "image/jpeg") -> str:
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def pair_messages(prompt: str, url_a: str, url_b: str, system: str | None = None,
                  label_a: str = "Image A", label_b: str = "Image B") -> list[dict]:
    """One user turn with two labelled images followed by the instruction."""
    content = [
        {"type": "text", "text": f"{label_a}:"},
        {"type": "image_url", "image_url": {"url": url_a}},
        {"type": "text", "text": f"{label_b}:"},
        {"type": "image_url", "image_url": {"url": url_b}},
        {"type": "text", "text": prompt},
    ]
    msgs: list[dict] = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": content})
    return msgs


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_BRACES = re.compile(r"\{.*\}", re.S)


def extract_json(text: str) -> dict | None:
    """First JSON object in a model reply (bare, fenced, or embedded in prose)."""
    if not text:
        return None
    candidates = [text.strip()]
    candidates += [m.group(1) for m in _FENCE.finditer(text)]
    m = _BRACES.search(text)
    if m:
        candidates.append(m.group(0))
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # last resort: shortest balanced {...} spans
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    return None


class MLLMClient:
    """Use as `async with MLLMClient(...) as client:`; one instance per event loop."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout_s: float = 120.0,
                 max_retries: int = 3, concurrency: int = 16,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.concurrency = int(concurrency)
        self.transport = transport
        self._http: httpx.AsyncClient | None = None
        self._sem: asyncio.Semaphore | None = None

    @classmethod
    def from_config(cls, m: dict, **kw) -> "MLLMClient":
        """Build from the `mllm` config section. The API key is read from the
        environment variable named in `api_key_env` (never stored in configs)."""
        key = m.get("api_key") or "EMPTY"
        env = m.get("api_key_env")
        if env:
            key = os.environ.get(env, "")
            if not key:
                raise SystemExit(f"[mllm] set the environment variable {env} to the API key "
                                 f"(PowerShell: $env:{env} = \"...\")")
        args = dict(base_url=m.get("base_url", "http://localhost:8000/v1"),
                    model=m.get("model", "qwen-vl"), api_key=key,
                    timeout_s=m.get("timeout_s", 120), max_retries=m.get("max_retries", 3),
                    concurrency=m.get("concurrency", 16))
        args.update(kw)
        return cls(**args)

    async def __aenter__(self) -> "MLLMClient":
        limits = httpx.Limits(max_connections=self.concurrency + 4,
                              max_keepalive_connections=self.concurrency + 4)
        self._http = httpx.AsyncClient(base_url=self.base_url + "/", timeout=self.timeout_s,
                                       headers={"Authorization": f"Bearer {self.api_key}"},
                                       limits=limits, transport=self.transport)
        self._sem = asyncio.Semaphore(self.concurrency)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._http is not None:
            await self._http.aclose()

    async def list_models(self) -> list[str]:
        r = await self._http.get("models")
        r.raise_for_status()
        return [m.get("id") for m in r.json().get("data", [])]

    async def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0,
                   seed: int | None = None, **extra: Any) -> ChatResult:
        payload: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "max_tokens": int(max_tokens), "temperature": float(temperature)}
        if seed is not None:
            payload["seed"] = int(seed)
        payload.update(extra)
        attempt = 0
        async with self._sem:
            while True:
                attempt += 1
                t0 = time.perf_counter()
                try:
                    r = await self._http.post("chat/completions", json=payload)
                    if r.status_code in RETRY_STATUS:
                        raise _Retryable(f"HTTP {r.status_code}: {r.text[:200]}")
                    if r.status_code >= 400:
                        raise MLLMError(f"HTTP {r.status_code}: {r.text[:500]}")
                    body = r.json()
                    text = body["choices"][0]["message"].get("content") or ""
                    usage = body.get("usage") or {}
                    return ChatResult(text, time.perf_counter() - t0, usage.get("prompt_tokens"),
                                      usage.get("completion_tokens"), attempt, body)
                except (httpx.TransportError, _Retryable) as e:
                    if attempt > self.max_retries:
                        raise MLLMError(f"gave up after {attempt} attempts: {e}") from e
                    await asyncio.sleep(min(30.0, 2.0 ** attempt) * (0.5 + random.random()))
