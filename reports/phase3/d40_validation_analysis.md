# Phase 3 — baseline pothole validation analysis

This is an analysis of the already-selected Phase 2 YOLO26n checkpoint on the fixed 1,156-image India validation split. There are 306 D40 instances. No test inference was performed. The 640 result is a fresh validation-only pass with batch 8 and an image-level capture, so tiny differences from the Phase 2 final validation pass are expected. All comparisons below share the same checkpoint, validation images, confidence floor 0.001, NMS IoU 0.7, and maximum 300 predictions per image. The 800/960 experiments change inference image size only.

## Bootstrap uncertainty and image resolution

| Input size | Four-class mAP50 | Four-class mAP50-95 | Three-class mAP50 [cluster CI; image CI] | Three-class mAP50-95 [cluster CI; image CI] |
|---|---:|---:|---:|---:|
| 640 | 0.2349 | 0.0925 | 0.3110 [0.2803, 0.3577]; [0.2821, 0.3484] | 0.1228 [0.1079, 0.1508]; [0.1099, 0.1412] |
| 800 | 0.2270 | 0.0888 | 0.3011 [0.2679, 0.3456]; [0.2728, 0.3419] | 0.1178 [0.1036, 0.1412]; [0.1056, 0.1357] |
| 960 | 0.2140 | 0.0811 | 0.2822 [0.2497, 0.3256]; [0.2557, 0.3200] | 0.1073 [0.0951, 0.1268]; [0.0964, 0.1248] |

Primary intervals use 1,000 seeded draws of the 465 complete validation similarity groups, including negative images. Image-level intervals are retained alongside. Both methods recompute AP from the pooled match records; the four-class and three-class point estimates match Ultralytics to within 1e-6. D10 has eight validation instances: insufficient data, do not compare models on it.

- 800 minus 640 three-class mAP50-95: -0.0050, cluster CI [-0.0153, 0.0023], image CI [-0.0131, 0.0025].
- 960 minus 640 three-class mAP50-95: -0.0155, cluster CI [-0.0315, -0.0055], image CI [-0.0257, -0.0051].

The marginal intervals overlap and neither larger size establishes a useful improvement with the existing 640-trained model. This is inference-size analysis; a separate 960-trained run is now planned to test whether higher-resolution training helps.

## D40 confidence trade-off

Use confidence-ranked, one-to-one same-class matching at IoU 0.50. This threshold-specific analysis has a clearly defined matching rule and is separate from the detector's official mixed-class F1-derived precision/recall summaries.

| Input | Confidence | TP | FP | FN | Precision | Recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640 | 0.05 | 169 | 771 | 137 | 0.180 | 0.552 | 0.667 |
| 640 | 0.10 | 131 | 342 | 175 | 0.277 | 0.428 | 0.296 |
| 640 | 0.25 | 76 | 96 | 230 | 0.442 | 0.248 | 0.083 |
| 800 | 0.05 | 160 | 734 | 146 | 0.179 | 0.523 | 0.635 |
| 800 | 0.10 | 120 | 319 | 186 | 0.273 | 0.392 | 0.276 |
| 800 | 0.25 | 68 | 86 | 238 | 0.442 | 0.222 | 0.074 |
| 960 | 0.05 | 149 | 622 | 157 | 0.193 | 0.487 | 0.538 |
| 960 | 0.10 | 103 | 277 | 203 | 0.271 | 0.337 | 0.240 |
| 960 | 0.25 | 61 | 64 | 245 | 0.488 | 0.199 | 0.055 |

At 640 px, the grid's highest validation F2 (recall-weighted harmonic mean of precision/recall) occurs at confidence 0.0515, giving recall 55.2%, precision 18.7% and 737 false positives, or 0.638 false positives per input. At 0.10 the review burden drops substantially, but recall drops to 42.8%. A human-review queue could expose a recall-favouring threshold near 0.05 for this baseline, provided reviewers can handle the false-positive load. Re-estimate the operating point on validation for the final selected checkpoint before deployment; never use test performance to choose it. Even this point misses 137 of 306 potholes, too many for dependable road inspection.

![D40 validation precision-recall curves](d40_validation_pr.png)

## Box-size recall and error categories

Area fractions are in original image coordinates. The following uses 640 at the validation F2 grid optimum (0.0515).

| Ground-truth box area / image | Instances | Matched | Recall |
|---|---:|---:|---:|
| Below 1% | 169 | 96 | 56.8% |
| 1–5% | 93 | 48 | 51.6% |
| At least 5% | 44 | 25 | 56.8% |

Of 137 missed potholes, 73 are small boxes (53.3%). This majority triggers the requested 960-pixel training experiment. The mid-size bin has lower observed recall, but the larger bin has only 44 instances, and the recall spread is modest. The data do not establish a strong size-only explanation for missed potholes.

| False-negative reason | Count | False-positive reason | Count |
|---|---:|---|---:|
| No overlapping detection | 74 | Background or insufficient overlap | 331 |
| Poor localization (IoU 0.1–0.5) | 56 | Poor localization | 254 |
| Confused with D20 | 5 | Confused with D00 | 22 |
| Confused with D00 | 2 | Confused with D20 | 14 |
| | | Duplicate/unmatched overlapping prediction | 116 |
| Total | 137 | Total | 737 |

These categories describe agreement with dataset annotations and the specified operating point. A background-classified false positive may still show visible pavement damage that is unlabeled or belongs to an excluded class.

Inspecting 20 sampled false negatives and 20 sampled false positives confirms that some distant targets are missed, broad boxes often cover multiple adjacent damaged areas, and road texture or patches can be predicted as potholes. The sampled errors are instances (some images contain more than one), selected with seed 42. Green boxes are ground-truth potholes, red predictions exceed the F2 threshold, and yellow highlights the error instance.

Local contact sheets (excluded from Git):

- [20 false-negative instances](../previews/phase3_d40/d40_fn.jpg)
- [20 false-positive instances](../previews/phase3_d40/d40_fp.jpg)

The [machine-readable analysis](baseline_validation_analysis.json) records all fixed threshold points, full PR curves, error counts, selected sample IDs, per-class metrics, bootstrap intervals and paired resolution deltas.

## Existing baseline test intervals

Phase 2 already inferred the frozen test split exactly once, but saved aggregate AP rather than per-image match records. Those aggregate values cannot be correctly resampled into an image-level bootstrap interval. They stay recorded without a CI; no repeat test inference is permitted. The new comparison evaluator retains image-level matches in the same single final test pass and calculates intervals afterward. Differences inside the intervals or observed seed spread do not establish meaningful improvement.
