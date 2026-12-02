# EPB original materials

Copied on 2026-11-24 from the TOSHIBA drive, `tongji_data/` (Yang Chenying's EPB
working files; reorganised by pipeline stage on 2026-11-25, paths below are the new ones). Only `code/` and this file are in git;
`data/` and `anchors/` are git-ignored and must be copied to the workstation
by hand.

| Here | Source on the drive | What |
|---|---|---|
| `code/elo-rating-app-3dimensions/*.java` | `04_mllm_scoring/java_elo_apps/elo-rating-app-3dimensions/src/.../service/` | prompt engine, Qwen-VL call, Elo, AI loop, context coupling (no keys) |
| `data/human_elo/elo_rankings_full_6_7.csv`, `_6_11.csv` | `05_human_validation/dataraw/` | human Elo of the 100 anchors, 5 dimensions, 6 games each, two sessions |
| `data/mllm_scores/final_image_scores_*.csv` | `04_mllm_scoring/final_image_scores/` | EPB MLLM scores, 7,105 images (one per point), 5 dimensions |
| `data/context/street_analysis_results.csv` | `02_cv/` | EPB lane-separation labels and class probabilities, 23,767 points |
| `data/context/shanghai_gvi.csv` | `02_cv/` | EPB segmentation shares, 45,202 points × up to 4 directions |
| `data/poi/poi_for_html_tool.csv` | `03_context/` | 259,846 Amap POIs, WGS84, 11 categories |
| `anchors/` | `05_human_validation/dataraw/sampled_100_images_unique_coords/` | the 100 anchor images, 512×512 |

Not copied: `application.properties`, `MainController.java`,
`AI_EVALUATION_SYSTEM_GUIDE.md` and `README (2).md` hold API keys or the admin
password. The Gemini key in `AI_EVALUATION_SYSTEM_GUIDE.md` should be revoked.

## What the pipeline takes from the EPB code

**Outdated (2026-11-25):** this section describes the Java app, which did not
produce the published scores. The Python tool (last section) did; the
pipeline's prompts, model and context must be switched to it.

- Prompts: `PromptEngineService` (five dimensions, Chinese, optional semantic
  and separation blocks) + `QwenVLApiService.buildEnhancedPrompt` (JSON
  answer) + its content order (prompt, image A, "以上是场景A", image B, closing).
  Ported verbatim in `svipipe/mllm/prompts_epb.py`.
- Model and sampling: `qwen-vl-plus` on DashScope; temperature 0.7, top_p 0.9,
  top_k 50, repetition_penalty 1.1, max_tokens 2048.
- Answer validity: winner A / B / DRAW, reasoning ≥ 10 characters, both scene
  analyses, both scores within 1–5; invalid answers leave Elo unchanged.
- Elo: start 1000, K 60, scale 400, draw 0.5 each.
- Pairing: least-compared image first, random partner, no recent repeats
  (`getRandomImagePairWithoutDimension`, used by the AI endpoints).
- Image unit (anchors): 512×512, about 90° FOV, looking along the capture
  vehicle's heading (`_0`, hood visible) or behind it (`_180`).
- Context text: `formatSemanticData` (road, building, vegetation, sky,
  sidewalk, car shares + greenery and enclosure tags) and `formatSafetyData`
  (separation type + safety tag).

## Where the EPB code and the EPB paper disagree

1. **Pairing**: the paper pairs images with similar ratings; the AI endpoints
   pair at random (the similar-rating function exists but is not called).
   Both are available (`mllm.pairing: epb_code | swiss`).
2. **Stopping**: the paper stops when the mean rating change falls below a
   tolerance; the app runs until a target count set by hand.
3. **Geo-context never reached the prompts in this app**: uploaded images are
   renamed to UUIDs, so no coordinates can be read from the file name; the
   context CSVs use other column names than the parser expects (`X_coordinate`,
   `经度`); `standardizeForAI` produces keys (`enclosure`, `greenery`) that
   `formatSemanticData` does not read (`road`, `vegetation`), so shares would
   print as 0%; and the classifier labels (`segregation_green_belt`) are not the
   labels `formatSafetyData` knows (`green_belt`). The pipeline uses the
   intended format (fixed in `svipipe/stages/context.py`).
4. **No POI** in the app's prompts, but the paper (Fig S2) quotes POI counts,
   GVI and an "enclosure ratio" (2.32 vs 1.41). Those results must come from
   another tool, probably the one `poi_for_html_tool.csv` was prepared for,
   which is not on the drive. `context.poi.enabled` reconstructs a POI line.
5. **Feasibility and Accessibility scores** in `final_image_scores_*.csv` are
   multiples of 30 around 1000 (69–71 distinct values, 24.5% exactly 1000):
   wins minus losses × 30, not sequential Elo. Safety, Comfort and
   Pleasantness are proper Elo.
6. **CV weights** (DeepLabV3+, YOLOv8 lane separation) are not on the drive.
   Update 2026-12-02: the lane-separation classifier (YOLOv8s-cls, four weight
   files, 3,399 labelled crops, 23,901 stitched 1916×512 strips) is on the
   workstation in `D:/yhx/PycharmProjects/road_separator_detector/`
   (workstation repo issues #2, #3). DeepLabV3+ weights are still missing.
   The exported lane-separation results are 4-class probabilities per point,
   computed on a strip of its four views (2048×512): image classification,
   whereas the paper describes object detection.
7. `shanghai_gvi.csv`: the columns `lsl` (GVI), `traffic sign` and `terrain`
   hold identical values, a column bug in the export.

## The Python tool is what produced the scores (checked 2026-11-25)

`tongji_data/04_mllm_scoring/streetevaluation-qwen-elo/` (Flask app
`street_evaluation_app.py`, last edited 2026-01-07; `process_raw_data.py`
builds `geocontext_db.json`). Evidence: Elo replayed from its August 2025
evaluation histories equals `final_image_scores_*.csv` exactly (r = 1.000,
max difference 0) for all five dimensions. **The Java app is not the source
of the published scores, and points 3–5 above describe the Java app only.**

What the Python tool does (the version on the drive):

- Model `qwen-vl-max` (not plus), DashScope compatible mode, **no sampling
  parameters** (provider defaults), images sent as OSS signed URLs. Images:
  `<lon>_<lat>_<lon>_<lat>_0.jpg`, 512×512, the `_0` view only (7,105 images).
- One prompt per dimension (`build_elo_comparison_prompt`): role, both
  images' "地理数据" line, definitions of all five dimensions, JSON answer
  `{"胜者": "图片A"|"图片B", "原因": ...}`. **No draws, no 1–5 scores**;
  invalid answers are skipped.
- Context per dimension (`format_context_for_dimension`), from coordinates in
  the file name:
  feasibility = bike lane yes/no (not mixed_traffic);
  accessibility = POI count within **200 m** (not 500 m) + category list;
  safety = in the latest version **no data** ("不提供具体的隔离类型数据…");
  in August 2025 the separation type + safety tag;
  comfort = `building / road` as "建筑围合度" (low < 0.4, high > 1.5) + GVI
  (= `lsl` + `terrain` from `segmentation_data.csv`);
  pleasantness = GVI.
- Pairing: least-compared image first, partner within **60 Elo points**,
  least-compared partner, no repeat among the last 50 pairs. With K = 60 and
  every image at 1000, early games are between equal ratings, so each update
  is ±30: this is why Feasibility and Accessibility scores sit on multiples of
  30 (point 5 above is therefore sequential Elo after all).
- Stopping: a target mean number of comparisons per image, set by hand (about
  10: 35,525 comparisons / 7,105 images). A per-image convergence flag
  (standard deviation of the last 10 ratings < 25) is shown but does not stop
  the run.

Evaluation runs on the drive (each one dimension, `image_a_context` stored):

| Run | Dimension | Images | Comparisons | Context | In `final_image_scores` |
|---|---|---|---|---|---|
| 2025-07-25/27 | each of 5 | 100 anchors | ~800 each | none in effect ("无…数据" / "未处理") except comfort, pleasantness | no |
| 2025-08-12…09-01 | each of 5 | 7,105 | ~35,600 each | yes (safety: separation type) | **yes** |
| 2025-11-28…12-01 | safety | 7,105 | 35,525 | "no separation data" instruction | no |
| 2026-01-07…10 | accessibility | 7,105 | 35,525 | POI | no |
| 2026-01-09…12 | comfort | 7,105 | 35,525 | enclosure + GVI, "辅助参考" | no |

The 2025-12 / 2026-01 reruns cover exactly the paper's three dimensions and
match the prompt in the current code, so they are probably the paper's
"with context" scores; their final ratings are not exported but can be
replayed from the histories. Rerun vs August: r = 0.44 (safety), 0.85
(accessibility), 0.21 (comfort).

Not on the drive: an **image-only run on the 7,105 images** (the paper's
"without context" condition exists only for the 100 anchors, in July), the
400-anchor human data, the code version used in August 2025, and the CV
weights.

`prompt_templates.json` is **not read by this app**. It belongs to another
tool (five-dimension prompts with "MCP" data blocks, an overall prompt, and a
`reflection_prompt` that shows the model the **human ranks** of both images
and asks it to re-judge). If that reflection step was used for any published
score, the human validation is not independent: ask the authors.

## Paper tables vs the files on the drive (checked 2026-11-25)

- **Table 1 (human split-half) equals the 100-anchor files to three decimals**:
  `elo_rankings_full_6_7.csv` vs `_6_11.csv` gives Accessibility 0.621,
  Safety 0.513, Comfort 0.466. These two files hold 100 images and about
  300 comparisons per dimension per session (1,800 over the paper's three
  dimensions), whereas the paper describes 400 images, 46 raters and about
  24,000 comparisons.
- **Table 2 is not reproduced by any run on the drive** (Pearson r with the
  mean of the two human sessions):

  | | Paper without → with context | Anchor run, July 2025 (n = 100) | August 2025 run (n = 42 anchors in the 7,105) | Rerun Dec 2025 / Jan 2026 (n = 42) |
  |---|---|---|---|---|
  | Accessibility | 0.542 → 0.664 | 0.396 (no context in effect) | 0.545 | 0.550 |
  | Safety | 0.385 → 0.427 | 0.582 (no context in effect) | 0.420 | 0.518 (no separation data) |
  | Comfort | 0.301 → 0.449 | 0.231 (enclosure in prompt) | 0.214 | 0.106 |

  n = 42 gives wide intervals (r = 0.42: 95% CI 0.13–0.64; r = 0.21:
  −0.10–0.49). The July anchor run mixes `_0` and `_180` images.
- No image-only Comfort run exists: the July anchor run already had the
  enclosure line in 761 of 803 prompts.
- Human Comfort (mean of both sessions, 99 anchors, Spearman) vs the context
  metrics in `geocontext_db.json`: enclosure (building/road) +0.23,
  building +0.29, sky −0.35, GVI −0.06. The prompt describes enclosure > 1.5
  as oppressive and GVI as raising comfort, i.e. it pushes the model against
  what the raters preferred. Context lowering Comfort agreement is plausible.
