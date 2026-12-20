# Drift report

Reference phase6-v1, model yolo26n-combined-s43-fp32-v1, minimum window 100 images.

The target input alert compares with the India stratum of the combined training reference. Pooled combined PSI is a composition diagnostic, independent of the target alert. Confidence drift without labels is only a proxy signal. Confidence comparisons use matching frozen operating thresholds.

| Window | Images | Target input alert | Pooled composition diagnostic | Confidence proxy |
|---|---:|---|---|---|
| normal India test | 256 | normal | difference | normal |
| darkening 0.55 | 256 | shifted | difference | normal |
| darkening 0.25 | 256 | shifted | difference | normal |
| blur 2.0 | 256 | shifted | difference | shifted |
| blur 5.0 | 256 | shifted | difference | shifted |
| noise 18.0 | 256 | shifted | difference | shifted |
| noise 40.0 | 256 | shifted | difference | shifted |
| downscaling 0.5 | 256 | shifted | difference | normal |
| downscaling 0.25 | 256 | shifted | difference | shifted |
| short window | 20 | insufficient data | insufficient data | insufficient data |

## normal India test

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 0.047 | 0.269 | no |
| input_target | contrast | 0.156 | 0.250 | no |
| input_target | blur | 0.040 | 0.250 | no |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 0.753 | 0.250 | yes |
| input_combined | contrast | 0.311 | 0.250 | yes |
| input_combined | blur | 2.596 | 0.250 | yes |
| confidence_proxy | confidence | 0.029 | 0.250 | no |
| confidence_proxy | detections_per_image | 0.004 | 0.250 | no |

## darkening 0.55

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 5.506 | 0.269 | yes |
| input_target | contrast | 6.163 | 0.250 | yes |
| input_target | blur | 2.522 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 5.383 | 0.250 | yes |
| input_combined | contrast | 5.672 | 0.250 | yes |
| input_combined | blur | 4.470 | 0.250 | yes |
| confidence_proxy | confidence | 0.055 | 0.250 | no |
| confidence_proxy | detections_per_image | 0.015 | 0.250 | no |

## darkening 0.25

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 9.323 | 0.269 | yes |
| input_target | contrast | 12.955 | 0.250 | yes |
| input_target | blur | 5.511 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 10.104 | 0.250 | yes |
| input_combined | contrast | 13.459 | 0.250 | yes |
| input_combined | blur | 5.524 | 0.250 | yes |
| confidence_proxy | confidence | 0.122 | 0.250 | no |
| confidence_proxy | detections_per_image | 0.077 | 0.250 | no |

## blur 2.0

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 0.047 | 0.269 | no |
| input_target | contrast | 0.206 | 0.250 | no |
| input_target | blur | 8.185 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 0.753 | 0.250 | yes |
| input_combined | contrast | 0.394 | 0.250 | yes |
| input_combined | blur | 8.776 | 0.250 | yes |
| confidence_proxy | confidence | 0.306 | 0.250 | yes |
| confidence_proxy | detections_per_image | 0.569 | 0.250 | yes |

## blur 5.0

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 0.047 | 0.269 | no |
| input_target | contrast | 0.265 | 0.250 | yes |
| input_target | blur | 12.955 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 0.753 | 0.250 | yes |
| input_combined | contrast | 0.457 | 0.250 | yes |
| input_combined | blur | 14.178 | 0.250 | yes |
| confidence_proxy | confidence | - | - | insufficient data |
| confidence_proxy | detections_per_image | 1.919 | 0.250 | yes |

## noise 18.0

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 0.035 | 0.269 | no |
| input_target | contrast | 0.139 | 0.250 | no |
| input_target | blur | 8.743 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 0.662 | 0.250 | yes |
| input_combined | contrast | 0.350 | 0.250 | yes |
| input_combined | blur | 3.273 | 0.250 | yes |
| confidence_proxy | confidence | 1.596 | 0.250 | yes |
| confidence_proxy | detections_per_image | 0.150 | 0.250 | no |

## noise 40.0

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 0.011 | 0.250 | no |
| input_target | height | 0.011 | 0.250 | no |
| input_target | brightness | 0.041 | 0.269 | no |
| input_target | contrast | 0.210 | 0.250 | no |
| input_target | blur | 11.881 | 0.250 | yes |
| input_combined | width | 4.934 | 0.250 | yes |
| input_combined | height | 4.934 | 0.250 | yes |
| input_combined | brightness | 0.649 | 0.250 | yes |
| input_combined | contrast | 0.372 | 0.250 | yes |
| input_combined | blur | 5.514 | 0.250 | yes |
| confidence_proxy | confidence | 0.876 | 0.250 | yes |
| confidence_proxy | detections_per_image | 0.017 | 0.250 | no |

## downscaling 0.5

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 15.482 | 0.250 | yes |
| input_target | height | 15.482 | 0.250 | yes |
| input_target | brightness | 0.049 | 0.269 | no |
| input_target | contrast | 0.175 | 0.250 | no |
| input_target | blur | 0.202 | 0.250 | no |
| input_combined | width | 16.003 | 0.250 | yes |
| input_combined | height | 16.003 | 0.250 | yes |
| input_combined | brightness | 0.757 | 0.250 | yes |
| input_combined | contrast | 0.333 | 0.250 | yes |
| input_combined | blur | 2.314 | 0.250 | yes |
| confidence_proxy | confidence | 0.062 | 0.250 | no |
| confidence_proxy | detections_per_image | 0.013 | 0.250 | no |

## downscaling 0.25

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|
| input_target | width | 15.482 | 0.250 | yes |
| input_target | height | 15.482 | 0.250 | yes |
| input_target | brightness | 0.047 | 0.269 | no |
| input_target | contrast | 0.206 | 0.250 | no |
| input_target | blur | 0.592 | 0.250 | yes |
| input_combined | width | 16.003 | 0.250 | yes |
| input_combined | height | 16.003 | 0.250 | yes |
| input_combined | brightness | 0.753 | 0.250 | yes |
| input_combined | contrast | 0.353 | 0.250 | yes |
| input_combined | blur | 2.253 | 0.250 | yes |
| confidence_proxy | confidence | 0.196 | 0.250 | no |
| confidence_proxy | detections_per_image | 0.474 | 0.250 | yes |

## short window

| Comparison | Feature | PSI | Threshold | Flag |
|---|---|---:|---:|---|

## Follow-up: sensitivity and false alarms

Ten seeded random partitions of the 1,156 unmodified India test images yielded 110 complete 100-image windows (56 omitted per partition). Windows are disjoint within a partition and overlap across repetitions. Input alerts flagged 82/110 (74.5%) and the confidence proxy flagged 41/110 (37.3%). Contrast triggered 79 windows, brightness 3 and blur 1 (overlap possible). This is an empirical false-alarm rate under the uncorrupted-window assumption, not independent route-level evidence. The original 256-image window passed, but the minimum-size window rule is overly sensitive. Do not treat these thresholds as production-ready or tune them using the test results.

| Corruption | Weakest tested flagged strength | Input alert threshold |
|---|---|---|
| Darkening | brightness multiplier 0.95 | PSI 0.269 for brightness, 0.25 other features |
| Gaussian blur | sigma 0.5 px | same |
| Gaussian noise | standard deviation 5 intensity units | same |
| Downscaling | dimension multiplier 0.95 | same |

These are the weakest flagged values on the finite grid, using the same 256 images as the earlier experiment. No label or inference was needed for this input-statistic sweep. The false-alarm result means flagged mild shifts must be interpreted cautiously. The confidence proxy threshold is PSI 0.25. On the original eight corrupted windows, confidence alerts flagged both blur and noise strengths and downscaling 0.25. Both darkening strengths and downscaling 0.5 remained normal by confidence while input drift flagged them. Saved records and all tested strengths are in [follow-up JSON](drift_followup.json).
