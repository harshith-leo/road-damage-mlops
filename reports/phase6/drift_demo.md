# Calibrated drift assessment (Phase 7 follow-up)

The operational detector measures distance from the selected India-conditioned stratum of the combined TRAIN reference. Pooled combined PSI remains a composition diagnostic. Simple image statistics cannot reliably detect semantic shifts. Confidence drift is only a proxy without labels.

## Diagnosis of the previous alert behavior

Train groups were shuffled with seed 42. Reference groups: 1716 (4783 images). Held-out groups: 430 (611 images). The large similarity component remains intact, so 20% of groups corresponds to about 11% of images. Training held-out groups were used by the trained detector; only their histogram-reference membership is held out.

200 random windows without replacement within each window were drawn per size and population. Draws overlap across windows. Old thresholds (brightness 0.2686, others 0.25) are used only for diagnosing the superseded rule. The same 80% train-group reference is used for all three populations in this diagnostic.

| Images/window | Population | Width median / p95 | Height median / p95 | Brightness median / p95 | Contrast median / p95 | Blur median / p95 | Old any alert | Old 2+ alerts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | train_holdout | 0.037 / 0.037 | 0.037 / 0.037 | 0.292 / 0.483 | 0.262 / 0.461 | 0.357 / 0.571 | 92.5% | 71.0% |
| 100 | validation | 0.037 / 0.037 | 0.037 / 0.037 | 0.250 / 0.393 | 0.147 / 0.273 | 0.192 / 0.346 | 63.0% | 12.5% |
| 100 | test | 0.037 / 0.037 | 0.037 / 0.037 | 0.146 / 0.265 | 0.299 / 0.501 | 0.120 / 0.216 | 73.0% | 4.0% |
| 250 | train_holdout | 0.011 / 0.011 | 0.011 / 0.011 | 0.242 / 0.329 | 0.209 / 0.287 | 0.311 / 0.428 | 90.0% | 35.5% |
| 250 | validation | 0.011 / 0.011 | 0.011 / 0.011 | 0.197 / 0.276 | 0.083 / 0.145 | 0.132 / 0.198 | 8.0% | 0.0% |
| 250 | test | 0.011 / 0.011 | 0.011 / 0.011 | 0.074 / 0.125 | 0.238 / 0.339 | 0.055 / 0.098 | 42.5% | 0.0% |
| 500 | train_holdout | 0.004 / 0.004 | 0.004 / 0.004 | 0.220 / 0.247 | 0.191 / 0.226 | 0.292 / 0.329 | 99.0% | 1.0% |
| 500 | validation | 0.004 / 0.004 | 0.004 / 0.004 | 0.171 / 0.219 | 0.065 / 0.096 | 0.113 / 0.149 | 0.0% | 0.0% |
| 500 | test | 0.004 / 0.004 | 0.004 / 0.004 | 0.056 / 0.082 | 0.220 / 0.276 | 0.030 / 0.047 | 18.5% | 0.0% |

The train-holdout shift persists as windows grow, showing group composition differences even inside India training. Validation and test any-alert rates fall strongly as windows grow, showing finite-window PSI variability as another factor. The any-feature rule adds multiple opportunities to alert. Requiring agreement reduces this effect. These comparisons are observational, so the exact contributions of sampling, scene composition and the alert rule cannot be causally separated.

Confidence diagnostic (old PSI 0.25, any-feature rule, separate validation reference groups):

| Window | Population | Balanced confidence median / p95 | Balanced count median / p95 | Balanced any | Review confidence median / p95 | Review count median / p95 | Review any |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | train_holdout | 0.180 / 0.414 | 0.052 / 0.129 | 19.5% | 0.089 / 0.173 | 0.035 / 0.091 | 1.0% |
| 100 | validation | 0.183 / 0.345 | 0.119 / 0.235 | 26.0% | 0.113 / 0.200 | 0.080 / 0.157 | 1.5% |
| 100 | test | 0.197 / 0.403 | 0.044 / 0.110 | 31.0% | 0.108 / 0.234 | 0.046 / 0.125 | 3.5% |
| 250 | train_holdout | 0.099 / 0.165 | 0.028 / 0.058 | 0.0% | 0.040 / 0.076 | 0.010 / 0.027 | 0.0% |
| 250 | validation | 0.109 / 0.185 | 0.116 / 0.166 | 0.5% | 0.071 / 0.105 | 0.067 / 0.107 | 0.0% |
| 250 | test | 0.098 / 0.199 | 0.026 / 0.055 | 0.5% | 0.064 / 0.118 | 0.025 / 0.057 | 0.0% |
| 500 | train_holdout | 0.073 / 0.095 | 0.023 / 0.032 | 0.0% | 0.029 / 0.039 | 0.003 / 0.007 | 0.0% |
| 500 | validation | 0.089 / 0.096 | 0.110 / 0.113 | 0.0% | 0.056 / 0.059 | 0.060 / 0.064 | 0.0% |
| 500 | test | 0.070 / 0.116 | 0.017 / 0.033 | 0.0% | 0.051 / 0.079 | 0.020 / 0.038 | 0.0% |

## Frozen calibration

Chosen window: 250 images, a compromise between sampling variability and monitoring delay relative to 100 and 500. Input thresholds are the per-feature 99th percentile of 200 clean validation windows against the full India training stratum. Confidence reference uses 651 images from one validation group partition and calibrates on 505 images from the disjoint partition. Require strict exceedance and at least two input features, or one of the two complementary confidence features. Width and height are correlated, so their joint alert is not independent evidence. For confidence, an OR rule preserves a count-only or confidence-only warning and two calibrated 99th-percentile features limit opportunities for false alarms. Calibration windows overlap and do not establish a guaranteed 1% population false-alarm rate.

| Statistic | Input threshold | Balanced confidence threshold | Review confidence threshold |
|---|---:|---:|---:|
| width | 0.011637 | - | - |
| height | 0.011637 | - | - |
| brightness | 0.275531 | - | - |
| contrast | 0.180815 | - | - |
| blur | 0.192236 | - | - |
| confidence | - | 0.226276 | 0.120500 |
| detections_per_image | - | 0.199362 | 0.123065 |

## Separate held-out test windows

| Alert | Clean full test (200 windows) | Clean matched corruption sample (200 windows) |
|---|---:|---:|
| input | 0/200 (0.0%) | 0/200 (0.0%) |
| confidence_balanced | 4/200 (2.0%) | 1/200 (0.5%) |
| confidence_review | 10/200 (5.0%) | 3/200 (1.5%) |

Corruption sensitivity uses the same 750 randomly selected test images and 200 overlapping windows of 250 for every strength. Original predictions come from saved FP32 test records; only synthetically corrupted images undergo new CPU inference. No labels, AP computations, training or test-based tuning are used. The test dataset was previously used for the historical audit, so these results are not independent external evidence.

| Corruption | Strength | Input detection rate | Balanced confidence | Review confidence |
|---|---:|---:|---:|---:|
| darkening | 0.9 | 100.0% | 0.5% | 2.0% |
| darkening | 0.55 | 100.0% | 0.5% | 0.0% |
| darkening | 0.25 | 100.0% | 27.0% | 1.5% |
| blur | 0.5 | 82.5% | 0.0% | 1.5% |
| blur | 2.0 | 96.5% | 100.0% | 100.0% |
| blur | 5.0 | 98.5% | 100.0% | 100.0% |
| noise | 5.0 | 63.5% | 2.0% | 8.0% |
| noise | 18.0 | 43.0% | 100.0% | 100.0% |
| noise | 40.0 | 69.5% | 100.0% | 100.0% |
| downscaling | 0.9 | 100.0% | 0.0% | 0.5% |
| downscaling | 0.5 | 100.0% | 1.5% | 1.0% |
| downscaling | 0.25 | 100.0% | 100.0% | 100.0% |

Weakest tested strength reliably detected (at least 90% of sampled windows):

| Corruption | Input | Balanced confidence | Review confidence |
|---|---|---|---|
| darkening | 0.9 | none tested | none tested |
| blur | 2.0 | 2.0 | 2.0 |
| noise | none tested | 18.0 | 18.0 |
| downscaling | 0.9 | 0.25 | 0.25 |

Strength is a brightness/dimension multiplier for darkening/downscaling, Gaussian sigma (pixels) for blur, and noise standard deviation in intensity units. The finite tested grid does not determine a continuous minimum shift. Confidence missed mild darkening and downscaling despite input alerts; the noise corruption illustrates the reverse relationship. No guarantee follows for semantic changes, other countries, different capture devices or real-world performance. Alert thresholds are fixed for exactly 250-image windows. Smaller windows report insufficient data.

Artifacts: [calibration](drift_calibration.json), [frozen reference](drift_reference.json), [test outcomes](drift_demo.json).
