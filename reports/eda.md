# RDD2022 exploratory data analysis

Measurements are from [eda.json](eda.json). Official test images have no labels.

## Source audit

| Country | Train images | XMLs | Official test | Valid empty XML | No target labels | Missing pairs | Audit errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| India | 7706 | 7706 | 1959 | 3921 | 4483 | 0 | 0 |
| Japan | 10506 | 10506 | 2627 | 794 | 2606 | 0 | 1 |
| Czech | 2829 | 2829 | 709 | 1757 | 1757 | 0 | 0 |

| Country | D00 | D10 | D20 | D40 | Extra label codes |
|---|---:|---:|---:|---:|---|
| India | 1555 | 68 | 2021 | 3187 | D01 (179), D0w0 (1), D11 (45), D43 (57), D44 (1062), D50 (28) |
| Japan | 4048 | 3979 | 6196 | 2243 | D43 (736), D44 (3995), D50 (3553) |
| Czech | 988 | 399 | 161 | 197 | None |

Non-target codes are dropped from labels. Images are retained if valid, including those with only excluded labels.

### Resolutions

- India train: {'720x720': 7706}; official test: {'720x720': 1959}.

- Japan train: {'600x600': 10186, '1080x1080': 48, '1024x1024': 147, '540x540': 124}; official test: {'600x600': 2543, '1024x1024': 44, '540x540': 28, '1080x1080': 12}.

- Czech train: {'600x600': 2829}; official test: {'600x600': 709}.

## Split and leakage audit

Byte-identical duplicates removed: 0. Conflicting labels among those duplicates: 0. India takes priority over the other countries.
Suspected visually similar adjacent India pairs: 4. These include 0 across split boundaries. A suspicion is a pair within 5 filename indices and 5 differing bits of a 64-bit difference hash.
This historical adjacent-file heuristic is insufficient because filenames do not encode collection order. See [leakage_check.md](leakage_check.md).
Content grouping found 11662 perceptual/color-similarity pairs, 2985 additional geometrically verified pairs, and 13 manually reviewed links.
The 3077 connected components were split together; 0 detected links cross splits. The largest component contains 2293 images, so the class mix differs across splits.
Unknown route IDs and imperfect visual matching leave residual geographic overlap possible.

| Split | Images | Share | No target | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 5394 | 70.0% | 3020 | 1154 | 51 | 1484 | 2642 |
| val | 1156 | 15.0% | 713 | 228 | 8 | 262 | 306 |
| test | 1156 | 15.0% | 750 | 173 | 9 | 275 | 239 |

The combined manifest adds the unique Japan and Czech samples to India training only.

### Rare classes
val/D10, test/D10
Per-class AP and recall for these classes are unreliable with low annotation support. Preserve the held-out set across model comparisons.
India D10 total: 68 instances. D10 status: insufficient data, do not compare models on it. All future model-result tables report four-class and D00/D20/D40 macro-average mAP50 and mAP50-95.
Excluded annotation or image: Japan_001265: Invalid bounding box D20: (198.0, 474.0, 198.0, 475.0).
Extracted counts agree with the published file list; see [metadata_counts.csv](metadata_counts.csv).

## Box sizes

Percentiles of box area and shorter side as fractions of image area and corresponding dimension. Small values indicate difficult small or thin targets.

| Country | Class | Area p10 / p50 / p90 | Short side p10 / p50 / p90 |
|---|---|---|---|
| India | D00 | 0.50% / 1.74% / 6.65% | 4.44% / 10.28% / 21.89% |
| India | D10 | 0.58% / 1.78% / 6.16% | 3.43% / 6.32% / 10.46% |
| India | D20 | 2.49% / 9.56% / 22.30% | 12.08% / 22.36% / 30.97% |
| India | D40 | 0.21% / 0.87% / 5.79% | 3.47% / 6.81% / 18.11% |
| Japan | D00 | 0.30% / 1.42% / 5.78% | 4.00% / 8.83% / 19.83% |
| Japan | D10 | 0.31% / 0.89% / 2.90% | 2.50% / 4.17% / 7.67% |
| Japan | D20 | 1.56% / 8.73% / 30.16% | 9.33% / 24.00% / 41.33% |
| Japan | D40 | 0.15% / 0.47% / 1.83% | 2.83% / 5.18% / 11.00% |
| Czech | D00 | 0.46% / 1.12% / 3.03% | 4.67% / 8.33% / 14.83% |
| Czech | D10 | 0.39% / 1.01% / 2.60% | 2.67% / 4.33% / 7.00% |
| Czech | D20 | 1.11% / 3.27% / 8.06% | 8.67% / 14.17% / 20.33% |
| Czech | D40 | 0.16% / 0.40% / 1.23% | 2.83% / 4.67% / 8.90% |

## Domain gap and licence

India images come from Delhi, Gurugram and Haryana, outside Mumbai. Vehicle-mounted smartphone imagery can differ from pedestrian phone images in viewpoint, distance, motion and lighting.

The [authors' repository](https://github.com/sekilab/RoadDamageDetector) states CC BY-SA 4.0 for images. The [Figshare record](https://doi.org/10.6084/m9.figshare.21431547.v1) could not be opened using the available browser tool, so its license field remains unverified. CC BY-SA requires attribution and share-alike terms for shared adaptations; keep all source and derived image previews local.

Arya et al. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. Geoscience Data Journal, 11(4), 846–862. [DOI](https://doi.org/10.1002/gdj3.260).
