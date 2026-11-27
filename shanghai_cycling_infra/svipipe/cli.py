"""Command line: `python -m svipipe <command> -c configs/<run>.yaml [--set key=value ...]`."""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import platform
import shutil
import sys
from pathlib import Path

from svipipe import __version__
from svipipe.config import DEFAULT_CONFIG, Config, parse_overrides


def _setup_logging(cfg: Config, cmd: str, verbose: bool) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if cmd != "info":
        try:
            log_dir = cfg.work_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            handlers.append(logging.FileHandler(log_dir / f"{cmd}_{stamp}.log", encoding="utf-8"))
        except Exception as e:  # e.g. a Windows path on a Mac
            print(f"(log file disabled: {e})", file=sys.stderr)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", handlers=handlers, force=True)
    for noisy in ("httpx", "httpcore", "pyogrio"):  # one line per request would flood the logs
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="svipipe", description="Baidu street-view pipeline (Shanghai).")
    p.add_argument("--version", action="version", version=f"svipipe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("-c", "--config", default=str(DEFAULT_CONFIG), help="run config (YAML)")
        sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set audit.workers=8 (repeatable)")
        sp.add_argument("-v", "--verbose", action="store_true")
        return sp

    add("info", "environment, paths, disk space and MLLM server status")
    sp = add("audit", "stage 0: list, check and geolocate the raw panoramas")
    sp.add_argument("--limit", type=int, help="only the first N files (for trials)")
    sp.add_argument("--workers", type=int)
    sp = add("snap", "stage 1: match to OSM roads, clip to the area, thin")
    sp.add_argument("--limit", type=int)
    sp = add("views", "stage 2: render perspective views")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--workers", type=int)
    sp.add_argument("--force", action="store_true", help="re-render existing views")
    sp = add("orient-check", "stage 2b: contact sheets to check panorama orientation")
    sp.add_argument("-n", type=int, help="number of panoramas")
    sp = add("orient", "stage 2a: road axis per panorama; --sample N calibrates forward_yaw_offset")
    sp.add_argument("--sample", type=int, help="calibrate on N random panoramas only")
    sp.add_argument("--limit", type=int)
    sp = add("register", "add ready-made view images (e.g. the EPB anchors) as items")
    sp.add_argument("--images", help="folder of images named <lon>_<lat>..._<heading>.jpg")
    sp = add("cv", "stage 3: segmentation metrics and lane separation")
    sp.add_argument("--limit", type=int, help="only the first N panoramas")
    add("context", "stage 4: Geographical Context Database in the EPB prompt format")
    sp = add("mllm", "stage 5: MLLM pairwise comparisons and Elo")
    sp.add_argument("--dry-run", action="store_true", help="plan, estimate calls and cost, write prompt samples")
    sp.add_argument("--max-calls", type=int, help="stop after this many API calls (resume later)")
    sp.add_argument("--force", action="store_true", help="archive an incompatible log and start anew")
    sp.add_argument("--limit", type=int, help="only the first N images")
    add("aggregate", "stage 6: views -> points -> OSM ways")
    add("qa", "stage 7: reliability and replication report")
    sp = add("bench", "MLLM server throughput and projected run time")
    sp.add_argument("--pairs", type=int)
    sp.add_argument("--concurrency", type=int, nargs="+")
    sp.add_argument("--image-dir", help="benchmark with these .jpg files instead of rendered views")
    sp = add("smoke-test", "end-to-end test on synthetic panoramas")
    sp.add_argument("-n", type=int, default=24)
    sp.add_argument("--full", action="store_true",
                    help="also run cv, context, mllm (local mock server), aggregate and qa")
    sp.add_argument("--with-mllm", action="store_true", help="also query the configured MLLM server")
    sp.add_argument("--keep", action="store_true", help="keep the synthetic panoramas")
    return p


def cmd_info(cfg: Config) -> int:
    from svipipe.manifest import git_commit, package_versions

    print(f"svipipe {__version__}  commit {git_commit()}  config {cfg.source}")
    print(f"python {sys.version.split()[0]}  {platform.platform()}")
    for k, v in package_versions().items():
        print(f"  {k:24s} {v}")
    try:
        import torch  # optional until stage 3
        cuda = torch.cuda.is_available()
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
        print(f"torch CUDA available: {cuda} {gpus}")
    except ImportError:
        print("torch: not installed (needed from stage 3 on)")
    print("paths:")
    for key, raw in cfg.section("paths").items():
        try:
            p = cfg.path(key)
            state = "ok" if p and p.exists() else "MISSING"
            print(f"  {key:12s} {state:8s} {p}")
        except Exception as e:
            print(f"  {key:12s} ERROR    {raw}: {e}")
    try:
        wd = cfg.path("work_dir")
        anchor = next((a for a in [wd, *wd.parents] if a.exists()), None)
        if anchor is not None:
            free = shutil.disk_usage(anchor).free / 1e9
            print(f"free disk at {anchor}: {free:,.0f} GB")
    except Exception:
        pass
    import asyncio
    from svipipe.mllm.client import MLLMClient
    m = cfg.section("mllm")

    async def probe():
        async with MLLMClient.from_config(m, concurrency=1, timeout_s=5) as c:
            return await c.list_models()
    try:
        print(f"MLLM server {m.get('base_url')}: serving {asyncio.run(probe())}")
    except Exception as e:
        print(f"MLLM server {m.get('base_url')}: not reachable ({type(e).__name__})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config, parse_overrides(args.set))
    _setup_logging(cfg, args.cmd, args.verbose)
    log = logging.getLogger("svipipe")
    log.info("svipipe %s: %s (config %s)", __version__, args.cmd, Path(args.config).name)
    try:
        return _dispatch(args, cfg)
    except (ValueError, FileNotFoundError) as e:  # config and path problems: one clear line
        if args.verbose:
            raise
        log.error("%s", e)
        return 2


def _dispatch(args: argparse.Namespace, cfg: Config) -> int:
    if args.cmd == "info":
        return cmd_info(cfg)
    if args.cmd == "audit":
        from svipipe.stages import audit
        audit.run(cfg, limit=args.limit, workers=args.workers)
    elif args.cmd == "snap":
        from svipipe.stages import snap
        snap.run(cfg, limit=args.limit)
    elif args.cmd == "views":
        from svipipe.stages import views
        views.run(cfg, limit=args.limit, workers=args.workers, force=args.force)
    elif args.cmd == "orient-check":
        from svipipe.stages import views
        pages = views.orient_check(cfg, n=args.n)
        print("\n".join(str(p) for p in pages))
    elif args.cmd == "orient":
        from svipipe.stages import orient
        orient.run(cfg, sample=args.sample, limit=args.limit)
    elif args.cmd == "register":
        from svipipe.stages import register
        register.run(cfg, images=args.images)
    elif args.cmd == "cv":
        from svipipe.stages import cv
        cv.run(cfg, limit=args.limit)
    elif args.cmd == "context":
        from svipipe.stages import context
        context.run(cfg)
    elif args.cmd == "mllm":
        from svipipe.stages import mllm
        out = mllm.run(cfg, dry=args.dry_run, max_calls=args.max_calls, force=args.force, limit=args.limit)
        if args.dry_run:
            import json
            print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "aggregate":
        from svipipe.stages import aggregate
        aggregate.run(cfg)
    elif args.cmd == "qa":
        from svipipe.stages import qa
        qa.run(cfg)
    elif args.cmd == "bench":
        from svipipe.stages import bench
        bench.run(cfg, n_pairs=args.pairs, concurrency=args.concurrency, image_dir=args.image_dir)
    elif args.cmd == "smoke-test":
        from svipipe import smoke
        return 0 if smoke.run(cfg, n=args.n, with_mllm=args.with_mllm, keep=args.keep, full=args.full) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
