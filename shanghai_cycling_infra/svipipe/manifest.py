"""Stage manifests: a `_manifest.json` in each output folder records how it was made."""
from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from svipipe import __version__
from svipipe.config import PIPELINE_ROOT

MANIFEST = "_manifest.json"
_DISTS = ["numpy", "pandas", "pyarrow", "geopandas", "shapely", "pyproj", "scipy",
          "opencv-python-headless", "opencv-python", "pillow", "httpx", "pyyaml",
          "torch", "torchvision", "ultralytics"]


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def git_commit() -> str:
    """Short commit of the pipeline code, with '+dirty' when it has local edits."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=PIPELINE_ROOT,
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=PIPELINE_ROOT,
                               capture_output=True, text=True, timeout=30).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def package_versions() -> dict[str, str]:
    out = {}
    for dist in _DISTS:
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return out


def read_manifest(stage_dir: Path) -> dict | None:
    f = Path(stage_dir) / MANIFEST
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def write_manifest(stage_dir: Path, stage: str, status: str, settings: Any = None,
                   settings_hash: str | None = None, counts: dict | None = None,
                   extra: dict | None = None) -> Path:
    data = {
        "stage": stage,
        "status": status,
        "settings_hash": settings_hash,
        "settings": settings,
        "counts": counts or {},
        "svipipe_version": __version__,
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "written_at": now(),
    }
    if extra:
        data.update(extra)
    f = Path(stage_dir) / MANIFEST
    f.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return f


def ensure_compatible(stage_dir: Path, stage: str, settings_hash: str, force: bool) -> bool:
    """True if existing outputs were made with the same settings (or none exist).

    False if settings changed and `force` is set (caller rebuilds); otherwise
    stops, so a changed config never silently mixes old and new outputs.
    """
    m = read_manifest(stage_dir)
    if not m or m.get("settings_hash") == settings_hash:
        return True
    if force:
        return False
    raise SystemExit(
        f"[{stage}] {stage_dir} holds outputs built with other settings "
        f"(hash {m.get('settings_hash')} vs {settings_hash}). "
        "Rerun with --force to rebuild them, or set another paths.work_dir."
    )
