"""Pipeline configuration.

A run is described by one YAML file. Relative paths in its `paths` section
resolve against the pipeline root (the folder that holds `configs/`), so the
same file works on any machine with a clone of the repository. `${VAR}` and
`~` are expanded. Values can be overridden on the command line with
`--set section.key=value`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PIPELINE_ROOT / "configs" / "inner_ring.yaml"
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def stable_hash(obj: Any, n: int = 12) -> str:
    """Short, key-order-independent hash of a JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:n]


def resolve_path(raw: str | os.PathLike) -> Path:
    """Expand `${VAR}` and `~`; resolve relative paths against the pipeline root."""
    s = os.path.expanduser(os.path.expandvars(str(raw)))
    if re.search(r"\$\{?\w", s):
        raise ValueError(f"unresolved environment variable in path: {raw}")
    if _WINDOWS_DRIVE.match(s) and not sys.platform.startswith("win"):
        raise ValueError(
            f"{raw} is a Windows path but this machine is not Windows; "
            "override it, e.g. --set paths.work_dir=/some/local/folder"
        )
    p = Path(s)
    return p if p.is_absolute() else (PIPELINE_ROOT / p).resolve()


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """Turn ['a.b=1', 'c=x'] into {'a.b': 1, 'c': 'x'} (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(value) if value.strip() else None
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


class Config:
    """Thin wrapper around the parsed YAML with path helpers."""

    def __init__(self, data: dict, source: Path | None = None):
        self.data = data
        self.source = source

    @classmethod
    def load(cls, path: str | os.PathLike | None = None,
             overrides: dict[str, Any] | None = None) -> "Config":
        path = Path(path) if path else DEFAULT_CONFIG
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(data, source=path.resolve()).with_overrides(overrides or {})

    def with_overrides(self, overrides: dict[str, Any]) -> "Config":
        data = copy.deepcopy(self.data)
        for key, value in overrides.items():
            _set_dotted(data, key, value)
        return Config(data, self.source)

    def section(self, name: str) -> dict:
        return self.data.get(name) or {}

    def path(self, key: str, must_exist: bool = False) -> Path | None:
        raw = self.section("paths").get(key)
        if raw in (None, ""):
            if must_exist:
                raise ValueError(f"paths.{key} is not set in {self.source}")
            return None
        p = resolve_path(raw)
        if must_exist and not p.exists():
            raise FileNotFoundError(f"paths.{key} does not exist: {p}")
        return p

    @property
    def work_dir(self) -> Path:
        p = self.path("work_dir")
        if p is None:
            raise ValueError(f"paths.work_dir is not set in {self.source}")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def stage_dir(self, name: str) -> Path:
        d = self.work_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def metric_epsg(self) -> int:
        return int(self.section("crs").get("metric_epsg", 32651))

    @property
    def run_name(self) -> str:
        return str(self.data.get("run_name", "unnamed"))
