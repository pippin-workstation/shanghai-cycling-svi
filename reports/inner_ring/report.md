# Panorama audit

- run: `inner_ring_2022`; written 2026-11-27T15:28:54+08:00; pipeline commit `unknown`
- source: D:\baidu_svi\baidu_pano_innerring_3km
- files: 143,421; usable: 102,843 (71.7%)
- thumbnails decoded: yes

## Flags

Excluding: unparsable, out_of_range, too_small, corrupt, blank, size_mismatch, dup_id, dup_coord, dup_image. Informational: swapped, dark.

| flag | n |
|---|---|
| dup_image | 37,451 |
| dup_coord | 3,127 |
| dark | 39 |

## File-name datum

Chosen: **wgs84** (configured: `auto`). Distance from the points to the nearest OSM road under each reading; the right datum puts them a few metres away.

| datum | median (m) | p90 (m) | share within 10 m |
|---|---|---|---|
| wgs84 | 6.6 | 56.9 | 55.1% |
| gcj02 | 22.1 | 85.3 | 29.1% |
| bd09 | 23.9 | 84.2 | 28.7% |

## Image size

| size | n |
|---|---|
| 4096x2048 | 143,421 |

Usable images sharing a perceptual hash with another usable image (near-duplicates, not excluded): 1,177.

## Spacing of usable panoramas

Nearest-neighbour distance: p10 9.9 m, median 23.2 m, p90 44.0 m.

## Extent (WGS84)

lon 121.3741–121.6016, lat 31.1529–31.3164
