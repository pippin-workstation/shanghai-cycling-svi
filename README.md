# Shanghai Cycling SVI

Baidu street-view panoramas × cycling behaviour in Shanghai's Inner Ring:
extracting perceived cycling-environment indicators from street-view imagery
and reproducing the EPB paper's MLLM pairwise-Elo scoring pipeline.

This repository holds **code, configuration and small reports only**. The 143 GB
of raw panoramas, the Python virtual environment and the intermediate outputs
under `work/` are not version-controlled — see "Data and environment" below.

## Repository layout

```
.
├── shanghai_cycling_infra/          # main pipeline (the svipipe package)
│   ├── svipipe/                     # stage implementations: audit / snap / views / cv / mllm ...
│   ├── tests/                       # pytest suite (75 tests)
│   ├── configs/                     # inner_ring.yaml, epb_anchors.yaml
│   ├── scripts/windows/             # Windows environment setup scripts
│   ├── epb_original/                # excerpts of the EPB paper's code (no weights/data)
│   ├── docker/                      # optional local vLLM backend
│   ├── environment.yml
│   └── README.md                    # full stage-by-stage pipeline documentation
├── bikeability_tale_of_two_cities/  # reference data: study-area gpkg + OSM road-network parquet
└── reports/inner_ring/              # published audit report (runbook step 5)
    ├── report.md
    ├── crs_check.csv
    └── coverage.png
```

`shanghai_cycling_infra/README.md` is the authoritative pipeline document:
stage descriptions, run order, parameter overrides and troubleshooting all live
there. This file only covers repository collaboration and current progress.

## Current progress (2026-11-27)

Following the workstation runbook:

| Step | Status | Key result |
|---|---|---|
| 0 Environment check | Done | RTX 3070, ample space on drive D: |
| 1 Extract street-view imagery | Done | 143,421 panoramas (Inner Ring + 3 km buffer) |
| 2 Verification | Done | `RESULT: OK`, 0 missing / 0 wrong size |
| 3 Install pipeline | Done | CUDA available, pytest 75 passed |
| 4 Self-test | Done | `smoke-test --full` ALL PASSED (21 checks) |
| 5 Quality audit | Done | 102,843 / 143,421 usable (71.7%) |

**Audit summary**: 37,451 duplicate images, 3,127 duplicate coordinates,
39 dark images; the file-name coordinate reference system was identified as
**WGS84** (median offset 6.6 m, 55.1% within 10 m — clearly better than
GCJ-02 at 22.1 m and BD-09 at 23.9 m). See `reports/inner_ring/report.md`.

**Not yet run**: `snap`, `orient`, `views`, `cv`, `context`, `mllm`,
`aggregate`, `qa`. The runbook requires stopping before these stages pending
further instructions.

## Data and environment (important)

The following are **not in this repository** and must be prepared separately
on each machine:

- **Raw street-view imagery**: ~143 GB, on the workstation at
  `D:\baidu_svi\baidu_pano_innerring_3km\`. A remote machine that only reads
  code and reports does not need it; running the pipeline requires a local copy.
- **Python environment**: the venv contains absolute paths and cannot be copied
  between machines. Rebuild it from `shanghai_cycling_infra/environment.yml`
  or `requirements-gpu.txt`. On the workstation it lives at
  `D:\xzp\conda_envs\svipipe_final` (Python 3.11.11).
- **`work/` intermediates**: per-stage outputs; recomputable, not tracked by git.
- **Secrets**: `DASHSCOPE_API_KEY` and similar are supplied via environment
  variables only and are never written to files.

## Two-machine collaboration (different sites)

This is a public repository, synced over SSH without passwords:

```bash
# First-time clone (second machine)
git clone git@github.com:pippin-workstation/shanghai-cycling-svi.git

# Daily
git pull          # second machine fetches the latest code and reports
git add . && git commit -m "message" && git push   # push changes from either side
```

Conventions:

- The second machine only browses/modifies code and reports; heavy computation
  stays on the workstation.
- Always `git pull` before editing to avoid diverging branches.
- Do not `git add` large files (images, parquet, model weights) — they are
  already excluded by `.gitignore`.

## Quick verification (on a machine with the environment)

```bash
cd shanghai_cycling_infra
python -m pytest -q
python -m svipipe smoke-test --full -c configs/inner_ring.yaml
```
