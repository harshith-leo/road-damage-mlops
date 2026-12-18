# Phase 1 follow-up — empirical leakage check

## Conclusion

**The original filename-block split was unsafe.** Visual inspection confirmed nearly identical road frames in different splits, often with widely separated filename indices. The split has been rebuilt before any training, using connected components of image-content similarity. All detected links are now contained within a split. Route-level independence remains unverified because collection route IDs and trustworthy original capture timestamps are unavailable.

Measurements are saved in [before](leakage_check_before.json), [after](leakage_check.json), and the updated [EDA](eda.json).

## Method

All labeled India images were compared. A 64-bit perceptual hash (pHash) uses the low-frequency coefficients of a discrete cosine transform of a 32 × 32 grayscale image. A 64-bit difference hash (dHash) compares adjacent grayscale pixels in a 9 × 8 thumbnail. Hamming distance counts differing bits, with smaller values indicating greater similarity. Neither hash alone proves identical scenes.

For each test and validation image, calculate its minimum pHash and dHash distance against every train image independently. Use a seeded sample of training queries of the same size as the test set as a control. Exclude reference images in the same or adjacent original 100-index filename blocks. After regrouping, also compare training queries against other content components.

For filename order, compare exact numerical gaps and a seeded sample of distant pairs. A valid consecutive pair requires both filenames to be present in the labeled data. Random distant pairs must be separated by at least two filename blocks.

## Are consecutive filenames visually consecutive?

| Index gap | Pairs | pHash mean | pHash median | dHash mean | dHash median |
|---|---:|---:|---:|---:|---:|
| 1 | 6,011 | 29.29 | 30 | 26.39 | 26 |
| 2 | 6,020 | 29.29 | 30 | 26.30 | 26 |
| 5 | 6,013 | 29.37 | 30 | 26.41 | 26 |
| 10 | 5,992 | 29.31 | 30 | 26.35 | 26 |
| 100 | 5,952 | 29.41 | 30 | 26.34 | 26 |
| Random distant | 19,349 | 29.32 | 30 | 26.35 | 26 |

Consecutive numeric filenames exhibit essentially the same hash distance as distant random pairs. Filename blocks therefore provide little evidence of capturing collection sequences. A small EXIF inspection found either missing metadata or Windows Photo Viewer modification timestamps, rather than dependable capture timestamps.

Visual examples from the original test-to-train comparisons:

- India_000443 and India_000144 show the same roadside tree, wall and street geometry with slight traffic movement (pHash 4, dHash 2, thumbnail mean absolute error 3.55/255).
- India_009488 and India_001097 show the same road, tower and buildings with minor movement (pHash 6, dHash 4, error about 4.0/255). Their indices differ by 8,391.
- India_000406 and India_007996 show the same truck, road and skyline from nearby viewpoints (pHash 2, dHash 1, error about 4.5/255).

These examples directly establish cross-split near-duplicate leakage. Contact sheets were inspected locally and are ignored by Git.

## Nearest-neighbour comparison

Distances below are in bits. p05 captures the closest tail of query images; the minimum for each hash may come from different reference images.

| Split version | Query → reference | Queries | pHash p05 | pHash median | pHash ≤ 6 | dHash p05 | dHash median | dHash ≤ 6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | Test → train | 1,190 | 6 | 12 | 61 | 3 | 9 | 321 |
| Original | Val → train | 1,146 | 6 | 12 | 77 | 3 | 9 | 318 |
| Original | Train → distant train | 1,190 | 6 | 12 | 73 | 3 | 8 | 350 |
| Revised | Test → train | 1,156 | 10 | 14 | 8 | 6 | 10 | 84 |
| Revised | Val → train | 1,156 | 9.5 | 14 | 6 | 6 | 10 | 102 |
| Revised | Train → distant train | 1,156 | 6 | 12 | 85 | 3 | 8 | 375 |
| Revised | Train → other content components | 1,156 | 10 | 14 | 7 | 6 | 10 | 116 |

The original test's nearest distance distribution closely resembles distant train-to-train comparisons. That control also contains similar scenes, because filename distance does not indicate physical distance. After content grouping, the test nearest-neighbour pHash median increases from 12 to 14, and the share at distance ≤ 6 falls from 61/1,190 (5.1%) to 8/1,156 (0.7%). The revised train-to-other-component control has a comparable distribution. Small hash distances alone may arise from similar road composition; they are candidates for visual review.

## Correction

Use a conservative graph rule over all India image pairs. Edges join images, and every connected component is placed wholly in one split, including transitive links (A similar to B and B similar to C keeps all three together). The rules and seed are in configs/data.yaml.

1. A hash candidate satisfies (pHash ≤ 10 and dHash ≤ 12), or either hash ≤ 6. Link it if average absolute RGB thumbnail error (32 × 32, intensity scale 0–255) is ≤ 20. Also link pairs with thumbnail RMSE ≤ 22 and mean absolute error ≤ 13 even when their hashes differ.
2. For distinct initial components, broaden candidate retrieval to pHash ≤ 12, dHash ≤ 10 or thumbnail RMSE ≤ 28. Use ORB local image features (up to 600 keypoints at 512 × 512), a 0.75 descriptor ratio test, and RANSAC homography (4-pixel threshold). Link when at least 10 matches are spatial inliers and at least 45% of good descriptor matches are inliers. This detects shifts in position that whole-image hashes miss.
3. Review the closest residual pairs visually and conservatively link 13 suspected same-road pairs listed in the config. These are additional manual links, not claimed exact duplicates.
4. Shuffle components with seed 42, then allocate large groups first toward 70/15/15 using remaining split capacity. This uses image membership and component size without using class labels or model performance.

Thresholds were chosen during visual inspection before training. The graph intentionally permits false-positive grouping because accidentally grouping unrelated images is generally less damaging than leaking nearly identical scenes.

| Measured cross-split links | Original | Revised |
|---|---:|---:|
| Perceptual/color rule (all 11,662 matching pairs) | 5,264 | 0 |
| Additional ORB-verified pairs (2,985 of 125,089 geometry candidates) | 1,424 | 0 |
| Manually reviewed links | — | 0 of 13 |
| Broad hash candidates with thumbnail MAE ≤ 10 | 550 | 0 |
| Broad hash candidates with thumbnail MAE ≤ 15 | 1,317 | 0 |

The broad hash-candidate filter for the last two rows is the hash condition in step 1. The revised closest residual hash candidates have thumbnail errors above 20 on all three split pairings. Some residual images still share general scene or road appearance. Zero matching links is a property of the grouping rule; the independent nearest-neighbour summaries and visual inspection show the additional improvement. These checks cannot establish physical route independence or exclude matches missed by hashes and keypoints.

There are 3,077 components; 5,207 images belong to non-singleton components. The largest component contains 2,293 images (29.8% of India), reflecting transitive links, potentially including distinct scenes. It is retained in training. The trade-off is a different class mix and reduced effective independence within splits. The revised evaluation measures performance on the actual content-grouped holdout, with residual geographic limitations. Do not optimize the split based on labels or test performance.

## Revised India split

| Split | Images | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|
| Train | 5,394 | 1,154 | 51 | 1,484 | 2,642 |
| Validation | 1,156 | 228 | 8 | 262 | 306 |
| Test | 1,156 | 173 | 9 | 275 | 239 |

D10 (68 total) is **insufficient data, do not compare models on it**. The validation/test instance counts are 8 and 9. Every future model-result table must show mAP50 and mAP50-95 both across all four classes and separately across D00/D20/D40. The rare class remains in the official four-class metric.

India remains the evaluation domain; Japan and Czech are training-only for the country-scope experiment. Cross-country perceptual matching was outside this India split audit; the source audit found no byte-identical copies across the three labeled countries.

## Reproducibility and versioning

The source data audit and VOC-to-YOLO conversion were rerun in a temporary output folder using the original extracted archive. The same content_split routine then regenerated the manifests with the final audited thresholds and reviewed links. Features from the regenerated images were compared with the original prepared images and were exactly equal. Only changed manifests and the new group evidence were applied to the existing prepared dataset before DVC add, preserving the original image and label objects.

To regenerate from scratch, set output_root in a copy of configs/data.yaml to a fresh directory and run:

```powershell
.\.venv\Scripts\python.exe -m src.data.prepare --config configs/data.yaml
.\.venv\Scripts\python.exe -m scripts.leakage_check
.\.venv\Scripts\python.exe scripts/render_eda.py
.\.venv\Scripts\python.exe -m pytest -q
```

The preparation command requires an unused output root; the audit reads the current data/prepared manifests. To audit a regenerated snapshot, place it at that path first. The leakage audit recomputes hash features by default; --reuse-features uses an existing local feature cache only when paths match. The saved group evidence contains the geometric and reviewed links, so the cross-split checks can be reproduced without rerunning ORB.

The updated [DVC pointer](../data/prepared.dvc) is 5b4e500eb9090b06485eae772b570d81.dir. The default local remote resolves to C:\Projects\road-damage-mlops\.dvc-store\remote. DVC reported both the workspace and remote current. Git tracks only data/prepared.dvc under data/; image, label, preview and DVC cache files are ignored. The original phase-1 Git tag retains its historical dataset pointer. Use the revised snapshot for subsequent phases.

## Verification checklist completed

- `git ls-files data` lists only data/prepared.dvc. The history of paths under data/ also contains only the DVC pointer.
- DVC status reports "Data and pipelines are up to date." Remote status reports "Cache and remote 'local' are in sync."
- Pytest: **15 passed**. Tests cover all four class IDs, normalized coordinates including image boundaries, excluded codes, dimension mismatches, invalid boxes, empty annotations, split disjointness, deterministic connected-component allocation, the similarity rule, actual persisted group membership, and a shared India validation/test holdout for both training variants.
