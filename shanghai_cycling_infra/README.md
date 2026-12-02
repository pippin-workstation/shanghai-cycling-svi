# svipipe: Baidu street-view pipeline for Shanghai

Processes the Baidu 2022 panoramas (269,667 files, 4096×2048 equirectangular,
named `<lon>_<lat>.jpg`) for the bikeability × cycling-behaviour project, and
re-runs the MLLM-perceived bikeability of the EPB paper on them. Why each part
exists: `../bikeability_cycling_frequency/CLAUDE.md` (decisions of 2026-11-24).
What was taken from the EPB code, and what the EPB code does differently from
the EPB paper: `epb_original/README.md`.

## Stages

| # | Command | What it does | Output in `work_dir` |
|---|---|---|---|
| 0 | `audit` | list files, parse coordinates, decode 1/8 thumbnails (corrupt, blank, duplicate), detect the file-name datum against OSM roads | `00_audit/` index, report, datum check, coverage map |
| 1 | `snap` | nearest OSM road, road bearing, elevated-road flag, study-area clip, optional thinning | `01_snap/points.parquet`, `points_in_area.gpkg` |
| 2a | `orient` | road axis per panorama from segmentation; `--sample N` calibrates `views.forward_yaw_offset` | `02a_orient/` |
| 2 | `views` | EPB image unit: 512×512, 90° FOV, front / right / back / left of the vehicle | `02_views/<view>/<shard>/<pano_id>.jpg`, `views.parquet` |
| 2b | `orient-check` | contact sheets: panorama with yaw guides plus its views | `02_views/_orient_check/` |
| – | `register` | use ready-made view images (e.g. the EPB anchors) instead of stages 0–2 | `02_views/registered/` |
| 3 | `cv` | Cityscapes segmentation (GVI, SVF, enclosure, openness) per view; lane separation per panorama | `03_cv/` |
| 4 | `context` | Geographical Context Database as the EPB prompt text (optional 500 m POI) | `04_context/context.parquet` |
| 5 | `mllm` | EPB prompts, pairwise comparisons and Elo, image-only and geo-context | `05_mllm/` SQLite log, scores |
| 6 | `aggregate` | views → sampling points → OSM ways | `06_aggregate/` points, ways (+ GeoPackage) |
| 7 | `qa` | validity, position bias, split-half reliability, Elo vs Bradley–Terry, EPB replication checks | `07_qa/report.md` |
| – | `bench` | MLLM server throughput and projected run time | `05_mllm/bench/` |
| – | `smoke-test [--full]` | the whole chain on synthetic panoramas with a local mock MLLM (no API cost) | `_smoke/` |

Every stage writes a `_manifest.json` (settings, package versions, pipeline
commit). Interrupted stages resume: thumbnails, views, CV chunks and every MLLM
answer are stored as they are produced. A stage whose settings changed refuses
to mix old and new outputs unless run with `--force`.

## Set up the Windows workstation

Needs Git, Miniconda (or Miniforge) and a current NVIDIA driver; Docker
Desktop (WSL2 backend) only if the MLLM runs locally.

```powershell
git clone git@github.com:pippin-workstation/shanghai-cycling-svi.git
cd shanghai-cycling-svi\shanghai_cycling_infra
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1 -Cuda cu124
conda activate svipipe
```

`-Cuda` picks the PyTorch wheel (cu118 / cu121 / cu124 / cu128; RTX 50-series
needs cu128). Copy `epb_original/data` and `epb_original/anchors` from the Mac
or the TOSHIBA drive (they are not in git). Set `paths.pano_dir` and
`paths.work_dir` in `configs/inner_ring.yaml` (forward slashes), then:

```powershell
python -m svipipe info -c configs\inner_ring.yaml
python -m svipipe smoke-test --full -c configs\inner_ring.yaml
```

Segmentation weights (SegFormer-B5, Cityscapes) come from Hugging Face on
first use; in mainland China set `$env:HF_ENDPOINT = "https://hf-mirror.com"`,
or download once into `models_dir`:

```powershell
huggingface-cli download nvidia/segformer-b5-finetuned-cityscapes-1024-1024 --local-dir D:/models/nvidia/segformer-b5-finetuned-cityscapes-1024-1024
```

### MLLM backend

The default is `qwen-vl-plus` on DashScope (Alibaba Cloud) with the prompts and
sampling of the EPB Java app. The published EPB scores came from a different
tool (Python/Flask, `qwen-vl-max`, binary answers, ±60 Elo pairing); see
`epb_original/README.md` before calling a run a replication.
The key is read from an environment variable and never written to a file:

```powershell
$env:DASHSCOPE_API_KEY = "sk-..."      # or set it once in Windows "Environment Variables"
```

To run a local model instead, start vLLM with `docker/docker-compose.yml`
(see `docker/.env.example`), then set `mllm.base_url: http://localhost:8000/v1`,
`mllm.model` to the served name, remove `api_key_env`, and raise
`mllm.concurrency`. A local model is not the EPB model: treat its scores as a
new measurement, not a replication.

## Run order

```powershell
$c = "configs\inner_ring.yaml"
python -m svipipe audit -c $c
python -m svipipe snap -c $c
python -m svipipe orient -c $c --sample 300      # check 02a_orient/calibration.md, set forward_yaw_offset
python -m svipipe views -c $c
python -m svipipe orient-check -c $c             # "front" must look along the road, hood at the bottom
python -m svipipe cv -c $c
python -m svipipe context -c $c
python -m svipipe mllm -c $c --dry-run           # calls, cost, prompt samples in 05_mllm/prompt_samples
python -m svipipe mllm -c $c --max-calls 2000    # a first slice; rerun the same command to continue
python -m svipipe aggregate -c $c
python -m svipipe qa -c $c
```

Gate 1 before the big run: score the 100 EPB anchor images and compare them
with their human Elo (`configs/epb_anchors.yaml`, commands at its top).

Override any setting with `--set`, e.g. `--set mllm.dimensions=[safety]`.
Logs go to `work_dir/logs/`. To audit only file names on another machine:
`--set audit.filelist=baidu_streetview/pano_filelist.csv --set audit.probe=false`.

## Main outputs

- `05_mllm/scores.parquet`: per view, dimension and version: `elo` (EPB rule:
  K 60, start 1000), `bt` (Bradley–Terry from the same comparisons, less
  order-dependent), `games`, `wins`, `draws`. `comparisons.sqlite` keeps every
  prompt's answer, including the raw text.
- `06_aggregate/points.parquet`, `ways.parquet`, `ways.gpkg`: scores and CV
  metrics per sampling point and per OSM way, ready to join to the Hellobike
  network.
- `07_qa/report.md`: what to check before using the scores.

## Assumptions to check on the real data

- **Datum** of the file names: WGS84, confirmed by the workstation audit of
  143,421 panoramas (median offset 6.6 m vs 22 m for GCJ-02; 102,843 usable).
- **Vehicle heading** in the 2022 panoramas sits about +90° from the centre
  column (3 of 3 road samples). `orient --sample 300` measures it; if the
  spread is large, run `orient` on all panoramas and use `orientation: road_axis`.
- **Elevated roads**: panoramas on or under a viaduct snap to the street
  below; `near_elevated` flags them.
- **Lane separation**: the EPB classifier (YOLOv8s-cls, 4 classes, 3,399
  labelled crops) is on the workstation under
  `D:/yhx/PycharmProjects/road_separator_detector/`. Which weight file made the
  EPB labels, and how strips were built (EPB: 1916×512 from four Baidu
  direction images; here: four 512×512 views), is still open. Check against
  the EPB labels with `qa` before use. DeepLabV3+ weights were not found, so
  segmentation stays SegFormer.

## Troubleshooting

- `module 'numpy' has no attribute 'ndarray'` when importing torch: the
  environment is broken (it happened to `svipipe` on the workstation). Use a
  fresh one; `svipipe_final` (torch 2.6 cu124, ultralytics) works there.
- `OMP: Error #15 ... libiomp5md.dll already initialized`: two OpenMP
  runtimes (conda MKL + PyTorch). Install numpy from conda-forge (as
  `environment.yml` does); as a stopgap set `$env:KMP_DUPLICATE_LIB_OK = "TRUE"`
  and `$env:OMP_NUM_THREADS = "1"`.
- `cv.device is cuda but torch sees no GPU`: the CPU build of PyTorch is
  installed; rerun the setup script with `-Cuda`.
- DashScope `429` errors: lower `mllm.concurrency`; the client already backs off and retries.

## Tests

```powershell
python -m pytest -q
```
