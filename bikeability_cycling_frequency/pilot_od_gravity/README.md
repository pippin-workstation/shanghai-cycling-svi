# Pilot: OD spatial interaction model on the EPB-era data (task for the workstation)

## Why

Draft v3 (`../writing/draft_v3_OD-only_tracked.docx`) tests whether bike-share trips are more frequent between 500 m cells linked by safer-looking streets. It uses a doubly constrained Poisson spatial interaction model, which is PPML with origin and destination fixed effects. Before re-scoring 2022 imagery, we run the same design on data we already have, which is Yang Chenying's EPB inputs:

- Mobike OD records, weekends of 1–2 and 8–9 September 2018;
- EPB MLLM scores, 7,105 images (`final_image_scores_safety.csv`, `_comfort.csv`);
- EPB lane-separation labels (`street_analysis_results.csv`, 23,767 points);
- the OSM cyclable network and the Inner Ring polygon already in this repository.

**This is a dress rehearsal of the design, not a result for the paper.** The EPB scores come from geo-context prompts (Safety partly restates lane separation). They cover only about 19% of the network, and the images do not match 2018 or 2022. Read the outputs for three things:

1. **Identifying variation**: how much variance in path safety remains after origin and destination fixed effects and the controls (`precheck_variation.csv`). If it is small (under about 5%), the OD design cannot detect street effects in the Inner Ring, whatever the scores.
2. **Mechanics**: the model runs, the nested models and inference behave sensibly, and run time is acceptable for the full study.
3. **A first look** at the size and sign of the path-safety and path-comfort coefficients, with two-way clustered SEs and a permutation test.

## What the code does

`run_pilot.py`, with settings in `pilot_config.yaml`:

1. Builds a vertex-level graph of the cyclable network inside the Inner Ring (largest component) and flags ways that cross the Huangpu.
2. Snaps EPB image scores and lane-separation labels to ways within 25 m. The datum (WGS84 / GCJ-02 / BD-09) is detected from distance to the network. Scores are standardised across scored ways.
3. Reads the Mobike trips and detects their datum. It keeps trips of 100 m–3 km and 1–30 min with both ends inside the Inner Ring, assigns ends to 500 m cells and counts OD flows by day type.
4. Builds OD pairs between cells with at least 20 trip ends and 300 m–3 km apart. For each pair it takes the shortest network path and computes:
   - log path length;
   - circuity;
   - way changes per km, as a proxy for turns;
   - share on main roads;
   - Huangpu crossing;
   - length-weighted path safety and comfort over scored ways, and their coverage;
   - share of scored length with physical separation.
5. Pre-check: the share of each exposure's variance left after the fixed effects and controls.
6. PPML, M0 controls → M1 + objective separation → M2 + perceived safety and comfort, with origin, destination and two-way clustered SEs (`ppml.py`, checked against statsmodels in `test_ppml.py`).
7. Permutation test: way-level scores are shuffled within road groups 200 times. Path summaries are rebuilt and M2 is refitted. The p-value says how often a shuffled network gives a coefficient as large as the real one.
8. Spatially blocked 5-fold cross-validation: OD pairs are held out by the 1 km block of their midpoint. Out-of-sample deviance is compared for M0, M1 and M2.

## How to run (Windows workstation)

```powershell
git fetch origin; git checkout task/od-gravity-pilot; git pull
conda activate svipipe            # or any env with the packages below
pip install python-igraph pyyaml scipy pyarrow geopandas
```

1. Copy the EPB files from the TOSHIBA drive (`tongji_data/`) to the paths in `pilot_config.yaml` (create the folders), or edit those paths:
   - `04_mllm_scoring/final_image_scores/final_image_scores_safety.csv` and `_comfort.csv` → `shanghai_cycling_infra/epb_original/data/mllm_scores/`
   - `02_cv/street_analysis_results.csv` → `shanghai_cycling_infra/epb_original/data/context/`
2. Open one Mobike file and edit the `trips` block of `pilot_config.yaml`: `glob` (file location), `columns` (real column names) and `encoding`.
3. Run from the repository root:

```powershell
python bikeability_cycling_frequency/pilot_od_gravity/test_ppml.py
python bikeability_cycling_frequency/pilot_od_gravity/run_pilot.py --config bikeability_cycling_frequency/pilot_od_gravity/pilot_config.yaml
```

The synthetic recovery test needs no Mobike data beyond what step 3 builds:

```powershell
python bikeability_cycling_frequency/pilot_od_gravity/run_pilot.py --config ... --simulate-beta 0.15
```

It replaces the observed flows with Poisson draws in which path safety has a coefficient of 0.15. The estimate should come back close to 0.15.

## What to send back

Commit only the small outputs, never trip data (the Mobike data are under copyright):
- `outputs/run_log.txt`
- `outputs/precheck_variation.csv`
- `outputs/models_*.csv`
- `outputs/summary.json`

Do **not** commit `outputs/od_pairs.parquet`. It is derived from the trip records. `outputs/` is git-ignored except for those files; add them with `git add -f`.

## Known limits of the pilot

- The shortest path stands in for the actual route, which biases street effects towards zero.
- EPB scores are geo-context scores with low network coverage. Coverage enters as a control, but sparse coverage still adds noise.
- There is a single 2018 weekend period, so the weekday comparison is impossible unless the files contain weekdays.
- OD-pair controls are proxies: way changes stand in for turns, and there is no signal count or land-use complementarity yet.
