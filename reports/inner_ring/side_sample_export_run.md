# Side-sample export run (issue #4) — FAILED at Step 4

- Run date: 2026-12-02
- Branch: `task/side-sample`, HEAD `8509f62 Add side-sample export, stop snapping to tunnels, sync docs`
- Env: `D:/xzp/conda_envs/svipipe_final`
- Config: `configs/inner_ring.yaml`
- Worktree: `D:/d/xzp/shanghai_cycling_svi__side`, used so the pre-existing uncommitted `pilot_config.yaml` in the primary worktree was left untouched. The config writes `work/` to the primary repo path, so runtime outputs are under `D:/xzp/shanghai_cycling_svi/work/`.

## Outcome

FAILED at Step 4. `scripts/export_side_sample.py --dry-run` returned `RESULT: CHECK FAILED`: only 6 run ways were selected while the check requires at least 8 (`primary` has 0 candidate ways with >= 30 panoramas, and `oneway primary/secondary` also has 0). Per the task rules no `.py`/`.yaml` file was edited, Step 5 (real export) was not run, and no zip was produced.

## Step 1 — branch

```
8509f62 Add side-sample export, stop snapping to tunnels, sync docs
```

## Step 2 — pytest

```
75 passed in 22.06s
```

## Step 3 — snap report

Full content of `work/01_snap/report.md`:

# Road matching

- run: `inner_ring_2022`; written 2026-12-02T15:30:19+08:00; pipeline commit `8509f62587c0`
- max snap distance 25 m; elevated search radius 30 m; thinning: off

| | n |
|---|---|
| panoramas | 102,843 |
| matched | 70,631 |
| matched_surface | 70,378 |
| matched_elevated_only | 253 |
| unmatched | 32,212 |
| in_area | 50,923 |
| in_area_kept | 38,019 |
| in_area_near_elevated | 3,750 |

Snap distance: median 3.5 m, p90 17.2 m, p99 24.2 m.

## Road classes (in area, kept)

| highway | n |
|---|---|
| residential | 11,559 |
| service | 8,172 |
| secondary | 5,706 |
| primary | 5,402 |
| tertiary | 5,161 |
| pedestrian | 733 |
| unclassified | 409 |
| trunk | 317 |
| living_street | 192 |
| trunk_link | 153 |
| primary_link | 105 |
| tertiary_link | 62 |
| secondary_link | 45 |
| track | 3 |

`near_elevated` marks panoramas within the elevated radius of a motorway/trunk viaduct: they may be on the deck or under it. Resolve with image content in stage 3.

## Step 4 — dry-run selection summary

Full content of `work/exports/side_sample/summary.md` (selection only; no images were read or written):

# side_sample export

- seed: 42
- runs: 225 panoramas from 6 ways
- random: 200 panoramas
- images on disk: 0
- failed reads: 0

## Ways picked

- WARNING: primary: only 0 candidate ways with >= 30 panoramas
- secondary: way 47280266 (昌邑路), 45 panoramas, oneway=nan
- secondary: way 70662723 (愚园路), 34 panoramas, oneway=nan
- tertiary: way 131675494 (中华新路), 31 panoramas, oneway=nan
- tertiary: way 48835982 (蒙自路), 31 panoramas, oneway=nan
- residential: way 177768112 (昆明路), 45 panoramas, oneway=nan
- residential: way 13909444 (巨鹿路), 39 panoramas, oneway=yes
- WARNING: oneway primary/secondary: only 0 candidate ways with >= 30 panoramas

## Checks

- [ ] at least 8 run ways
- [x] 200 random panoramas
- [x] no failed reads
- [x] every selected image on disk

`RESULT: CHECK FAILED (see above)`

## Step 5 — real export

Not run. `work/exports/side_sample.zip` does not exist; no zip size is reported.

## Error

Command that failed (Step 4):

```
python scripts/export_side_sample.py -c configs/inner_ring.yaml --dry-run
```

Full output (24 lines):

```
# side_sample export

- seed: 42
- runs: 225 panoramas from 6 ways
- random: 200 panoramas
- images on disk: 0
- failed reads: 0

## Ways picked

- WARNING: primary: only 0 candidate ways with >= 30 panoramas
- secondary: way 47280266 (昌邑路), 45 panoramas, oneway=nan
- secondary: way 70662723 (愚园路), 34 panoramas, oneway=nan
- tertiary: way 131675494 (中华新路), 31 panoramas, oneway=nan
- tertiary: way 48835982 (蒙自路), 31 panoramas, oneway=nan
- residential: way 177768112 (昆明路), 45 panoramas, oneway=nan
- residential: way 13909444 (巨鹿路), 39 panoramas, oneway=yes
- WARNING: oneway primary/secondary: only 0 candidate ways with >= 30 panoramas

## Checks

- [ ] at least 8 run ways
- [x] 200 random panoramas
- [x] no failed reads
- [x] every selected image on disk

RESULT: CHECK FAILED (see above)
```

## Suggested follow-up (not performed)

The `at least 8 run ways` check is a selection criterion in `scripts/export_side_sample.py`. It needs either a lower min-panoramas-per-way threshold or an extra candidate way from another road class. Changing that is a code edit and was explicitly out of scope for this task, so it was left to the issue owner.
