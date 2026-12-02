# Side-sample export run (issue #4, round 2) — OK

- Run date: 2026-12-02
- Branch: `task/side-sample`, HEAD `b3f56d1 Select side-sample runs by road name; catch untagged tunnels`
- Env: `D:/xzp/conda_envs/svipipe_final`
- Config: `configs/inner_ring.yaml`
- Worktree: `D:/d/xzp/shanghai_cycling_svi__side`. The config writes `work/` to the primary repo path, so runtime outputs are under `D:/xzp/shanghai_cycling_svi/work/`.

## Outcome

OK. Re-run after the script was changed to select stretches by road name and the tunnel rule was widened. Tests passed, snap was re-run, dry-run returned `RESULT: OK` with 10 stretches, and the real export produced 430 images in a 188.83 MB zip (under the 400 MB limit). No code was edited and no installs were made.

## Step 1 — branch

```
b3f56d1 Select side-sample runs by road name; catch untagged tunnels
```

## Step 2 — pytest

```
76 passed in 23.84s
```

## Step 3 — snap report

Full content of `work/01_snap/report.md`:

# Road matching

- run: `inner_ring_2022`; written 2026-12-02T16:36:01+08:00; pipeline commit `unknown`
- max snap distance 25 m; elevated search radius 30 m; thinning: off

| | n |
|---|---|
| panoramas | 102,843 |
| matched | 70,501 |
| matched_surface | 70,240 |
| matched_elevated_only | 261 |
| unmatched | 32,342 |
| in_area | 50,923 |
| in_area_kept | 37,907 |
| in_area_near_elevated | 3,749 |

Snap distance: median 3.5 m, p90 17.3 m, p99 24.2 m.

## Road classes (in area, kept)

| highway | n |
|---|---|
| residential | 11,536 |
| service | 8,165 |
| secondary | 5,705 |
| primary | 5,379 |
| tertiary | 5,115 |
| pedestrian | 728 |
| unclassified | 407 |
| trunk | 319 |
| living_street | 173 |
| trunk_link | 164 |
| primary_link | 105 |
| tertiary_link | 63 |
| secondary_link | 45 |
| track | 3 |

`near_elevated` marks panoramas within the elevated radius of a motorway/trunk viaduct: they may be on the deck or under it. Resolve with image content in stage 3.

## Step 4 — dry-run selection summary

`RESULT: OK` with 10 stretches. Full content of the dry-run output:

```
# side_sample export

- seed: 42
- runs: 230 panoramas in 10 stretches
- random: 200 panoramas
- images on disk: 0
- failed reads: 0

## Stretches picked

- primary: 漕溪北路, 20 panoramas over 363 m, 5 OSM ways, oneway {'yes': 20}
- primary: 曲阳路, 22 panoramas over 541 m, 5 OSM ways, oneway {'yes': 22}
- secondary: 西藏南路, 23 panoramas over 524 m, 5 OSM ways, oneway {'yes': 23}
- secondary: 东方路, 28 panoramas over 479 m, 9 OSM ways, oneway {'yes': 28}
- tertiary: 制造局路, 21 panoramas over 585 m, 1 OSM ways, oneway {'yes': 21}
- tertiary: 蒙自路, 24 panoramas over 580 m, 2 OSM ways, oneway {}
- residential: 世纪大道, 23 panoramas over 313 m, 3 OSM ways, oneway {'yes': 23}
- residential: 富城路, 21 panoramas over 572 m, 2 OSM ways, oneway {}
- oneway primary/secondary: 曹杨路, 23 panoramas over 439 m, 4 OSM ways, oneway {'yes': 23}
- oneway primary/secondary: 江苏路, 25 panoramas over 575 m, 5 OSM ways, oneway {'yes': 25}

## Checks

- [x] at least 8 stretches
- [x] 200 random panoramas
- [x] no failed reads
- [x] every selected image on disk

RESULT: OK
```

## Step 5 — real export summary

`RESULT: OK`. Full content of `work/exports/side_sample/summary.md`:

# side_sample export

- seed: 42
- runs: 230 panoramas in 10 stretches
- random: 200 panoramas
- images on disk: 430
- failed reads: 0
- zip: D:\xzp\shanghai_cycling_svi\work\exports\side_sample.zip (198 MB)

## Stretches picked

- primary: 漕溪北路, 20 panoramas over 363 m, 5 OSM ways, oneway {'yes': 20}
- primary: 曲阳路, 22 panoramas over 541 m, 5 OSM ways, oneway {'yes': 22}
- secondary: 西藏南路, 23 panoramas over 524 m, 5 OSM ways, oneway {'yes': 23}
- secondary: 东方路, 28 panoramas over 479 m, 9 OSM ways, oneway {'yes': 28}
- tertiary: 制造局路, 21 panoramas over 585 m, 1 OSM ways, oneway {'yes': 21}
- tertiary: 蒙自路, 24 panoramas over 580 m, 2 OSM ways, oneway {}
- residential: 世纪大道, 23 panoramas over 313 m, 3 OSM ways, oneway {'yes': 23}
- residential: 富城路, 21 panoramas over 572 m, 2 OSM ways, oneway {}
- oneway primary/secondary: 曹杨路, 23 panoramas over 439 m, 4 OSM ways, oneway {'yes': 23}
- oneway primary/secondary: 江苏路, 25 panoramas over 575 m, 5 OSM ways, oneway {'yes': 25}

## Checks

- [x] at least 8 stretches
- [x] 200 random panoramas
- [x] no failed reads
- [x] every selected image on disk

Zip size (MB): 188.83 (198,005,812 bytes)

Zip path (local): `D:/xzp/shanghai_cycling_svi/work/exports/side_sample.zip` — not committed, to be copied to the Mac by the user.

## Errors

None. All five steps exited 0.
