# Phase 1 — Dataset preparation

> **Superseded split.** The original filename-block results below are historical. The current source of truth is the revised [leakage audit](../../reports/leakage_check.md) and [EDA](../../reports/eda.md). See the follow-up section at the end.

## Plan

Audit extracted RDD2022 images and Pascal VOC XML annotations before training. Keep the class order D00, D10, D20, D40 and record excluded classes. Decode every image, validate its dimensions and boxes, and hash image bytes to identify exact duplicates.

Use seeded numeric filename blocks for India (roughly 70/15/15). Random image splitting risks nearby frames appearing in both training and evaluation. True route identifiers are preferable but the inspected filenames show only country and numeric index. Grouping is a proxy and cannot establish geographic independence. Japan and Czech are training-only additions for the later experiment.

Write normalized YOLO labels and image manifests, with empty labels for images without target objects. Generate aggregate EDA and local visual verification samples. DVC will version the prepared data and use a local remote. Avoid uploading dataset imagery or weights to Git.

Pitfalls include non-target classes, malformed or out-of-bounds boxes, duplicate images, ambiguous VOC coordinate conventions, and Windows filesystem overhead. Never silently turn missing annotations into negatives.

## Concepts and interview preparation

- **Bounding boxes.** Pascal VOC gives corners in pixels. YOLO uses a zero-based class ID and normalized center, width and height. For a 100 × 200 image with corners (10, 20) and (30, 60), the normalized coordinates are (0.2, 0.2, 0.2, 0.2). Normalizing makes label coordinates independent of image resolution. We interpret source coordinates as continuous pixel edges, consistent with numeric box corners in the dataset article, and reject invalid boxes.
- **Negative images.** An empty label file means there are zero target boxes. It teaches a detector that normal road textures should yield no detections. A missing XML could instead be a lost annotation and is excluded.
- **Leakage.** If camera frames 101 and 102 show the same pothole, training on one and testing on the other may exaggerate performance. Grouping numerical ranges reduces that risk. Unknown route boundaries still limit the strength of the evaluation.
- **DVC.** A pointer records a content hash and path in Git. The cache stores the actual content by hash. A remote is a separate store for cache objects, and dvc push/pull transfers them. For example, changing a YOLO label changes its hash and the enclosing directory hash. The previous snapshot can be restored with its Git revision and DVC data. A dvc.yaml stage can describe commands, inputs and outputs, and dvc repro reruns stages whose dependencies changed. This phase uses an explicit preparation command and dvc add for a snapshot.

### Interview questions

1. Why group files before splitting? Nearby frames may share visual content. Grouping makes evaluation more realistic, although filename order is only a proxy for collection sequences.
2. Why use normalized YOLO labels? Each box can be represented consistently as a fraction of its image dimensions. Resizing an image preserves the relative coordinates.
3. Why preserve images with no target boxes? They help the detector learn background and reduce false positives.
4. Why keep India-only evaluation? The intended domain is India, so holding its test set fixed lets us compare training-country choices.
5. How does DVC complement Git? Git versions code and content pointers, while DVC versions large datasets in a cache and remote.
6. What cannot this split prove? It cannot guarantee route or city independence or generalization to Mumbai phone images.

## Verification and results

Commands run from the project root using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts/check_env.py
git status --short --branch
git log -5 --oneline
.\.venv\Scripts\python.exe -m src.data.prepare
.\.venv\Scripts\python.exe scripts/render_eda.py
.\.venv\Scripts\python.exe -m pytest -q
```

- [Environment output](../../reports/environment.txt) confirms CUDA on RTX 4060 with 8 GB VRAM and five YOLO detections in the smoke test.
- [EDA](../../reports/eda.md) and [machine-readable measurements](../../reports/eda.json) contain the full source audit, split counts and box statistics.
- [Metadata count cross-check](../../reports/metadata_counts.csv) agrees with extracted train and official test counts.
- India: 7,706 valid labeled images. Train 5,370, validation 1,146, test 1,190. All images are 720 × 720.
- Japan: one malformed target annotation (Japan_001265, zero-width D20 box) caused exclusion of that image. Czech: all 2,829 labeled images are valid.
- Four adjacent India image pairs met the visual similarity heuristic; none crossed splits. No byte-identical duplicate was found in the valid labeled images across the three countries. True sequence and route boundaries remain unknown.
- D10 has 45 training, 15 validation, and 8 test boxes. AP and recall for D10 are too unstable for strong claims. A single missed ground-truth D10 instance changes test recall by 12.5 percentage points. Preserve the evaluation split and consider the combined training experiment as planned.
- Three pytest tests passed, including an integration check of actual manifests and labels. Ultralytics check_det_dataset resolved the India YAML and manifests successfully. Six local training previews were inspected and their boxes align with plausible annotated road damage. They are excluded from Git.
- A broad existing Git ignore pattern also matched src/data; it was scoped to dataset directories. The existing tracked smoke-test model and bus image were removed from the index and remain locally available.
- DVC attempted to write a shared cache to ProgramData and failed with access denied. Setting DVC_SITE_CACHE_DIR and core.site_cache_dir to an ignored workspace folder resolved the problem.
- The Figshare record page could not be accessed through the web research tool. The authors' GitHub README declares CC BY-SA 4.0, and we preserve attribution and avoid redistributing dataset images.

For future training, use the absolute path to data/prepared/india.yaml. The combined YAML uses the identical India validation and test manifests. Run preparation against a fresh output_root to regenerate safely.

### DVC snapshot

```powershell
$env:DVC_SITE_CACHE_DIR = "$PWD\.dvc-store\site-cache"
.\.venv\Scripts\dvc.exe add data/prepared
.\.venv\Scripts\dvc.exe push -j 8
.\.venv\Scripts\dvc.exe status
```

The [DVC pointer](../../data/prepared.dvc) records directory hash f176655e311ea998949c5564b5e52e58.dir, 42,088 files, and 1,578,948,197 bytes. The local remote is ignored under .dvc-store/remote. This is a separate local store for transfer practice, but loss of the drive could destroy both cache and remote. Use the same local remote to pull the snapshot when available.

DVC add completed, push transferred 33,242 unique cache objects, and the explicit pointer checks returned:

```text
Data and pipelines are up to date.
Cache and remote 'local' are in sync.
```

DVC stores repeated content once (including identical empty label files), which accounts for the difference between snapshot file count and cache object count.

## Pre-Phase-2 leakage follow-up

The empirical [leakage report](../../reports/leakage_check.md) supersedes the earlier filename-block split. Consecutive filenames were no more similar than distant ones and visually matching frames crossed the original splits. Content-based connected components now combine hash and thumbnail similarity, ORB geometric verification, and reviewed residual links before assigning groups to train, validation and test. No detected graph link crosses the revised splits.

The new India split is 5,394 / 1,156 / 1,156 images. D10 has 51 / 8 / 9 annotations, respectively, and is flagged "insufficient data, do not compare models on it". The largest component has 2,293 images; grouping changes the class mix and cannot guarantee geographical independence.

The original phase-1 tag remains historical. The revised DVC pointer is 5b4e500eb9090b06485eae772b570d81.dir and was pushed to the local remote. DVC reports the data and cache/remote in sync. The Git-tracked data directory contains only the pointer. See the report for prior metrics, the reproducible commands and the reasoning for the new split. Phase 2 awaits explicit approval.

Verification after the corrected snapshot: 15 pytest tests passed, including deterministic assignment of the actual persisted groups, all four class IDs, invalid and empty boxes, and disjoint India-only evaluation manifests for both variants.
