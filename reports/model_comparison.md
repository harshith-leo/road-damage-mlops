# Phase 3 — model and data-scope comparison

Validation-only selection: **scope-combined-s43**. Highest raw validation three-class mAP50-95: scope-combined-s43.
The original rule preferred India-only when individual intervals overlapped, even when paired differences supported combined training. The revised rule uses paired cluster differences and observed seed spread across validation family means, plus a 0.01 gain for a higher CPU cost. It was reapplied to the six original runs without new test inference; the seventh run was evaluated on test once after selection. Test scores are descriptive.

## Aggregate detection results

Three-class mAP columns include percentile 95% similarity-group cluster bootstrap intervals, alongside image-level intervals. Four-class metrics retain D10.

- nano-india-640: mean validation three-class mAP50-95 0.1263.
- small-india-640: mean validation three-class mAP50-95 0.1318.
- nano-combined-640: mean validation three-class mAP50-95 0.1549.
- nano-india-960: mean validation three-class mAP50-95 0.1071.
- small-combined-640: mean validation three-class mAP50-95 0.1533.
- nano-combined-640 vs nano-india-640: delta +0.0286, paired cluster CI [0.0104, 0.0440], image CI [0.0166, 0.0402], individual CIs overlap, passes the rule.
- nano-india-960 vs nano-combined-640: delta -0.0478, paired cluster CI [-0.0653, -0.0277], image CI [-0.0619, -0.0363], individual CIs disjoint, does not pass the rule.
- small-combined-640 vs nano-combined-640: delta -0.0016, paired cluster CI [-0.0128, 0.0079], image CI [-0.0091, 0.0074], individual CIs overlap, does not pass the rule.
- small-india-640 vs nano-combined-640: delta -0.0230, paired cluster CI [-0.0399, -0.0028], image CI [-0.0376, -0.0087], individual CIs overlap, does not pass the rule.
- Maximum observed seed spread: 0.0071. Small has one seed; its own seed variation is unknown. CPU cost ordering is based on measured nano/small latencies.

### Val

| Run | Epochs / stop | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |
|---|---:|---:|---:|---:|---:|
| scope-india-s42 | 54 / early stopping | 0.2398 | 0.0941 | 0.3187 [0.2778, 0.3588]; [0.2901, 0.3550] | 0.1253 [0.1101, 0.1482]; [0.1122, 0.1443] |
| size-small-s42 | 80 / epoch cap | 0.2522 | 0.0991 | 0.3353 [0.3019, 0.3825]; [0.3055, 0.3749] | 0.1318 [0.1164, 0.1595]; [0.1172, 0.1514] |
| scope-combined-s42 | 54 / early stopping | 0.2775 | 0.1156 | 0.3602 [0.3157, 0.4029]; [0.3316, 0.4022] | 0.1513 [0.1325, 0.1770]; [0.1372, 0.1734] |
| scope-india-s43 | 57 / early stopping | 0.2417 | 0.0955 | 0.3214 [0.2904, 0.3664]; [0.2889, 0.3594] | 0.1273 [0.1111, 0.1534]; [0.1137, 0.1474] |
| scope-combined-s43 | 71 / early stopping | 0.2858 | 0.1198 | 0.3740 [0.3340, 0.4147]; [0.3463, 0.4140] | 0.1584 [0.1411, 0.1837]; [0.1426, 0.1796] |
| resolution-nano-india-960-s42 | 34 / early stopping | 0.2076 | 0.0805 | 0.2754 [0.2417, 0.3128]; [0.2512, 0.3092] | 0.1071 [0.0923, 0.1321]; [0.0957, 0.1229] |
| size-small-combined-s42 | 47 / early stopping | 0.2675 | 0.1183 | 0.3475 [0.2949, 0.3934]; [0.3197, 0.3871] | 0.1533 [0.1303, 0.1798]; [0.1387, 0.1751] |

| Run | Class | Instances | Precision | Recall | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|
| scope-india-s42 | D00 | 228 | 0.5101 | 0.1272 | 0.2018 | 0.0851 |
| scope-india-s42 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0032 | 0.0005 |
| scope-india-s42 | D20 | 262 | 0.4832 | 0.5496 | 0.4785 | 0.1834 |
| scope-india-s42 | D40 | 306 | 0.3811 | 0.3019 | 0.2758 | 0.1074 |
| size-small-s42 | D00 | 228 | 0.3037 | 0.2368 | 0.1916 | 0.0835 |
| size-small-s42 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0029 | 0.0007 |
| size-small-s42 | D20 | 262 | 0.4754 | 0.6145 | 0.5349 | 0.2029 |
| size-small-s42 | D40 | 306 | 0.3737 | 0.3137 | 0.2795 | 0.1091 |
| scope-combined-s42 | D00 | 228 | 0.3942 | 0.2569 | 0.2347 | 0.0988 |
| scope-combined-s42 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0292 | 0.0083 |
| scope-combined-s42 | D20 | 262 | 0.4682 | 0.5458 | 0.4844 | 0.2138 |
| scope-combined-s42 | D40 | 306 | 0.4318 | 0.3627 | 0.3616 | 0.1413 |
| scope-india-s43 | D00 | 228 | 0.3411 | 0.2149 | 0.2034 | 0.0801 |
| scope-india-s43 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0027 | 0.0003 |
| scope-india-s43 | D20 | 262 | 0.4576 | 0.5458 | 0.4818 | 0.1917 |
| scope-india-s43 | D40 | 306 | 0.3659 | 0.3244 | 0.2790 | 0.1100 |
| scope-combined-s43 | D00 | 228 | 0.3526 | 0.2500 | 0.2406 | 0.1041 |
| scope-combined-s43 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0211 | 0.0040 |
| scope-combined-s43 | D20 | 262 | 0.5345 | 0.6135 | 0.5426 | 0.2331 |
| scope-combined-s43 | D40 | 306 | 0.4279 | 0.3764 | 0.3388 | 0.1380 |
| resolution-nano-india-960-s42 | D00 | 228 | 0.2671 | 0.2456 | 0.1859 | 0.0681 |
| resolution-nano-india-960-s42 | D10 (insufficient data, do not compare models on it) | 8 | 1.0000 | 0.0000 | 0.0044 | 0.0007 |
| resolution-nano-india-960-s42 | D20 | 262 | 0.4656 | 0.3931 | 0.4051 | 0.1550 |
| resolution-nano-india-960-s42 | D40 | 306 | 0.3865 | 0.2614 | 0.2350 | 0.0982 |
| size-small-combined-s42 | D00 | 228 | 0.3457 | 0.2544 | 0.2014 | 0.0832 |
| size-small-combined-s42 | D10 (insufficient data, do not compare models on it) | 8 | 0.0000 | 0.0000 | 0.0273 | 0.0133 |
| size-small-combined-s42 | D20 | 262 | 0.4633 | 0.5668 | 0.5021 | 0.2337 |
| size-small-combined-s42 | D40 | 306 | 0.3932 | 0.3497 | 0.3391 | 0.1430 |

### Test

| Run | Epochs / stop | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |
|---|---:|---:|---:|---:|---:|
| scope-india-s42 | 54 / early stopping | 0.2912 | 0.1275 | 0.3748 [0.3270, 0.4109]; [0.3448, 0.4119] | 0.1662 [0.1368, 0.1878]; [0.1516, 0.1865] |
| size-small-s42 | 80 / epoch cap | 0.3228 | 0.1419 | 0.4279 [0.3842, 0.4710]; [0.3953, 0.4674] | 0.1890 [0.1650, 0.2118]; [0.1718, 0.2106] |
| scope-combined-s42 | 54 / early stopping | 0.3251 | 0.1492 | 0.4241 [0.3882, 0.4678]; [0.3908, 0.4628] | 0.1953 [0.1739, 0.2174]; [0.1782, 0.2178] |
| scope-india-s43 | 57 / early stopping | 0.2969 | 0.1344 | 0.3901 [0.3223, 0.4387]; [0.3545, 0.4286] | 0.1784 [0.1425, 0.2034]; [0.1609, 0.2002] |
| scope-combined-s43 | 71 / early stopping | 0.3305 | 0.1527 | 0.4277 [0.3822, 0.4700]; [0.3914, 0.4683] | 0.1999 [0.1718, 0.2255]; [0.1829, 0.2234] |
| resolution-nano-india-960-s42 | 34 / early stopping | 0.2606 | 0.1071 | 0.3468 [0.2903, 0.3845]; [0.3177, 0.3791] | 0.1427 [0.1196, 0.1615]; [0.1294, 0.1602] |
| size-small-combined-s42 | 47 / early stopping | 0.3164 | 0.1465 | 0.4081 [0.3653, 0.4546]; [0.3716, 0.4488] | 0.1923 [0.1689, 0.2177]; [0.1738, 0.2154] |

| Run | Class | Instances | Precision | Recall | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|
| scope-india-s42 | D00 | 173 | 0.3515 | 0.2254 | 0.2001 | 0.0806 |
| scope-india-s42 | D10 (insufficient data, do not compare models on it) | 9 | 0.1990 | 0.1111 | 0.0404 | 0.0114 |
| scope-india-s42 | D20 | 275 | 0.5198 | 0.7345 | 0.6436 | 0.3051 |
| scope-india-s42 | D40 | 239 | 0.3408 | 0.3347 | 0.2806 | 0.1129 |
| size-small-s42 | D00 | 173 | 0.4408 | 0.2717 | 0.2542 | 0.0976 |
| size-small-s42 | D10 (insufficient data, do not compare models on it) | 9 | 0.0000 | 0.0000 | 0.0076 | 0.0009 |
| size-small-s42 | D20 | 275 | 0.6936 | 0.6109 | 0.6828 | 0.3354 |
| size-small-s42 | D40 | 239 | 0.5201 | 0.3038 | 0.3466 | 0.1339 |
| scope-combined-s42 | D00 | 173 | 0.4065 | 0.2890 | 0.2571 | 0.1188 |
| scope-combined-s42 | D10 (insufficient data, do not compare models on it) | 9 | 0.0000 | 0.0000 | 0.0278 | 0.0108 |
| scope-combined-s42 | D20 | 275 | 0.5980 | 0.6691 | 0.6747 | 0.3318 |
| scope-combined-s42 | D40 | 239 | 0.4251 | 0.3473 | 0.3406 | 0.1352 |
| scope-india-s43 | D00 | 173 | 0.3527 | 0.2197 | 0.2217 | 0.0980 |
| scope-india-s43 | D10 (insufficient data, do not compare models on it) | 9 | 0.0000 | 0.0000 | 0.0175 | 0.0024 |
| scope-india-s43 | D20 | 275 | 0.6156 | 0.6073 | 0.6112 | 0.3110 |
| scope-india-s43 | D40 | 239 | 0.5170 | 0.3138 | 0.3374 | 0.1263 |
| scope-combined-s43 | D00 | 173 | 0.3699 | 0.2601 | 0.2452 | 0.1138 |
| scope-combined-s43 | D10 (insufficient data, do not compare models on it) | 9 | 0.0000 | 0.0000 | 0.0390 | 0.0111 |
| scope-combined-s43 | D20 | 275 | 0.6180 | 0.6800 | 0.6791 | 0.3411 |
| scope-combined-s43 | D40 | 239 | 0.4538 | 0.3640 | 0.3589 | 0.1447 |
| resolution-nano-india-960-s42 | D00 | 173 | 0.2034 | 0.2312 | 0.1805 | 0.0651 |
| resolution-nano-india-960-s42 | D10 (insufficient data, do not compare models on it) | 9 | 1.0000 | 0.0000 | 0.0019 | 0.0004 |
| resolution-nano-india-960-s42 | D20 | 275 | 0.5743 | 0.5455 | 0.5803 | 0.2547 |
| resolution-nano-india-960-s42 | D40 | 239 | 0.3585 | 0.3264 | 0.2795 | 0.1084 |
| size-small-combined-s42 | D00 | 173 | 0.3639 | 0.2832 | 0.2416 | 0.1075 |
| size-small-combined-s42 | D10 (insufficient data, do not compare models on it) | 9 | 0.0000 | 0.0000 | 0.0414 | 0.0091 |
| size-small-combined-s42 | D20 | 275 | 0.5551 | 0.6364 | 0.6281 | 0.3188 |
| size-small-combined-s42 | D40 | 239 | 0.3965 | 0.3766 | 0.3546 | 0.1507 |

## Matched-seed scope experiment

Each seed pairs India-only and combined training at the same epoch cap, seed and image size. Equal epochs yield more minibatches and gradient steps for combined data; this experiment does not isolate data diversity at matched optimizer steps. Paired cluster intervals and seed spread determine meaningful differences. Individual CI overlap is informational. Two seeds are limited evidence.

- val, map50_3: India mean 0.3201, combined mean 0.3671, delta +0.0471, largest observed seed spread 0.0138.
  - Paired seed difference +0.0415, cluster 95% CI [0.0059, 0.0741], image 95% CI [0.0181, 0.0672].
  - Paired seed difference +0.0526, cluster 95% CI [0.0094, 0.0860], image 95% CI [0.0260, 0.0810].
  - Individual model CIs overlap (informational).
  - The measured direction exceeds these observed uncertainty checks; only two seeds were run.
- val, map50_95_3: India mean 0.1263, combined mean 0.1549, delta +0.0286, largest observed seed spread 0.0071.
  - Paired seed difference +0.0261, cluster 95% CI [0.0086, 0.0405], image 95% CI [0.0138, 0.0390].
  - Paired seed difference +0.0311, cluster 95% CI [0.0100, 0.0504], image 95% CI [0.0163, 0.0441].
  - Individual model CIs overlap (informational).
  - The measured direction exceeds these observed uncertainty checks; only two seeds were run.
- test, map50_3: India mean 0.3824, combined mean 0.4259, delta +0.0435, largest observed seed spread 0.0153.
  - Paired seed difference +0.0494, cluster 95% CI [0.0230, 0.0869], image 95% CI [0.0221, 0.0784].
  - Paired seed difference +0.0377, cluster 95% CI [0.0122, 0.0803], image 95% CI [0.0142, 0.0627].
  - Individual model CIs overlap (informational).
  - The measured direction exceeds these observed uncertainty checks; only two seeds were run.
- test, map50_95_3: India mean 0.1723, combined mean 0.1976, delta +0.0252, largest observed seed spread 0.0122.
  - Paired seed difference +0.0290, cluster 95% CI [0.0158, 0.0513], image 95% CI [0.0163, 0.0440].
  - Paired seed difference +0.0215, cluster 95% CI [0.0124, 0.0388], image 95% CI [0.0087, 0.0353].
  - Individual model CIs overlap (informational).
  - The measured direction exceeds these observed uncertainty checks; only two seeds were run.

## Matched model-size comparison

Nano and small use India-only training at seed 42 and the same maximum epoch budget. The single seed limits conclusions about training variance.

- val, map50_3: small minus nano +0.0166, paired cluster 95% CI [-0.0089, 0.0522], image 95% CI [-0.0102, 0.0446], India nano observed seed spread 0.0027.
  - Individual model CIs overlap (informational).
  - No meaningful difference is established.
- val, map50_95_3: small minus nano +0.0066, paired cluster 95% CI [-0.0056, 0.0225], image 95% CI [-0.0061, 0.0194], India nano observed seed spread 0.0020.
  - Individual model CIs overlap (informational).
  - No meaningful difference is established.
- test, map50_3: small minus nano +0.0531, paired cluster 95% CI [0.0282, 0.0873], image 95% CI [0.0274, 0.0808], India nano observed seed spread 0.0153.
  - Individual model CIs overlap (informational).
  - The measured difference exceeds these uncertainty checks; size comparison used one seed.
- test, map50_95_3: small minus nano +0.0227, paired cluster 95% CI [0.0121, 0.0425], image 95% CI [0.0102, 0.0348], India nano observed seed spread 0.0122.
  - Individual model CIs overlap (informational).
  - The measured difference exceeds these uncertainty checks; size comparison used one seed.

## Combined model-size experiment

Small has one seed. The family selection above compares its single score to the two-seed nano mean; the matched-seed contrast below is supplementary. Equal epochs across scopes imply unequal gradient steps. Test is descriptive.

- val, map50_3: matched seed 42 small minus nano -0.0127, paired cluster CI [-0.0375, 0.0077], image CI [-0.0305, 0.0072].
- val, map50_95_3: matched seed 42 small minus nano +0.0020, paired cluster CI [-0.0094, 0.0114], image CI [-0.0067, 0.0109].
- test, map50_3: matched seed 42 small minus nano -0.0161, paired cluster CI [-0.0386, 0.0064], image CI [-0.0391, 0.0040].
- test, map50_95_3: matched seed 42 small minus nano -0.0029, paired cluster CI [-0.0155, 0.0111], image CI [-0.0155, 0.0099].

## Matched training-resolution comparison

Nano India seed 42 at 640 and 960 uses the same epoch cap and batch; this is a single-seed comparison.

- val, map50_3: 960 minus 640 -0.0434, cluster 95% CI [-0.0684, -0.0162], image 95% CI [-0.0708, -0.0195].
- val, map50_95_3: 960 minus 640 -0.0182, cluster 95% CI [-0.0321, -0.0023], image 95% CI [-0.0315, -0.0074].
- val D40 recall: 640 0.3019, 960 0.2614.
- test, map50_3: 960 minus 640 -0.0280, cluster 95% CI [-0.0607, -0.0059], image 95% CI [-0.0576, -0.0011].
- test, map50_95_3: 960 minus 640 -0.0235, cluster 95% CI [-0.0330, -0.0088], image 95% CI [-0.0362, -0.0108].
- test D40 recall: 640 0.3347, 960 0.3264.

## Training country support

| Run | Country | D00 | D10 | D20 | D40 |
|---|---|---:|---:|---:|---:|
| scope-india-s42 | India | 1154 | 51 | 1484 | 2642 |
| size-small-s42 | India | 1154 | 51 | 1484 | 2642 |
| scope-combined-s42 | India | 1154 | 51 | 1484 | 2642 |
| scope-combined-s42 | Japan | 4048 | 3979 | 6196 | 2243 |
| scope-combined-s42 | Czech | 988 | 399 | 161 | 197 |
| scope-india-s43 | India | 1154 | 51 | 1484 | 2642 |
| scope-combined-s43 | India | 1154 | 51 | 1484 | 2642 |
| scope-combined-s43 | Japan | 4048 | 3979 | 6196 | 2243 |
| scope-combined-s43 | Czech | 988 | 399 | 161 | 197 |
| resolution-nano-india-960-s42 | India | 1154 | 51 | 1484 | 2642 |
| size-small-combined-s42 | India | 1154 | 51 | 1484 | 2642 |
| size-small-combined-s42 | Japan | 4048 | 3979 | 6196 | 2243 |
| size-small-combined-s42 | Czech | 988 | 399 | 161 | 197 |

## CPU benchmark

| Run | Input | Parameters (fused) | GFLOPs | Model p50 ms | Model p95 ms | End-to-end p50 ms | End-to-end p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| scope-india-s42 | 640 | 2,390,464 | 5.38 | 15.40 | 19.34 | 19.01 | 22.43 |
| size-small-s42 | 640 | 9,466,728 | 20.77 | 57.23 | 65.16 | 60.73 | 68.89 |
| scope-combined-s42 | 640 | 2,390,464 | 5.38 | 16.62 | 20.62 | 22.15 | 25.54 |
| scope-india-s43 | 640 | 2,390,464 | 5.38 | 17.14 | 20.53 | 18.89 | 23.90 |
| scope-combined-s43 | 640 | 2,390,464 | 5.38 | 15.94 | 20.09 | 22.63 | 24.42 |
| resolution-nano-india-960-s42 | 960 | 2,390,464 | 12.45 | 35.31 | 40.65 | 50.82 | 54.04 |
| size-small-combined-s42 | 640 | 9,466,728 | 20.77 | 76.25 | 93.57 | 70.04 | 87.59 |

CPU: Intel(R) Core(TM) i7-14650HX; fixed 4 intra-op threads, 10 warmups, 100 measured runs per model at its configured input size. Model-only times ORT with preloaded tensors. End-to-end includes letterbox, ONNX Runtime inference, decoding, external NMS and rescaling; excludes image disk reads.

Country evaluation is India-only by design. Japan and Czech labeled images are included only in combined training; there is no independent labeled evaluation for those countries. Per-country training counts are logged in each run.

The D10 India counts are 8 validation and 9 test: insufficient data, do not compare models on it. Cluster bootstrap is primary; it resamples complete similarity groups. Image-level intervals are supplied for comparison and may underrepresent route correlation. Model selection used only validation. See the saved JSON artifacts for full precision.

## Final recommendation

The combined nano family is supported by the validation mean paired cluster interval and the seed-spread check. Combined small does not pass the improvement or CPU-cost gate. Select `scope-combined-s43`, the highest validation checkpoint in the winning family. The new small run used one seed and early stopping at epoch 47. The saved test results are descriptive. See [new run provenance](phase3/small_combined_verification.json), [timing](phase3/small_combined_timing.json), and [ONNX evaluation](phase4/onnx_comparison.md).

The serving configuration has separately fitted [balanced and review operating points](phase3/operating_points.md) with validation-only [PR/F1 curves](phase3/validation_operating_curves.png).
