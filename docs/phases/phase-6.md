# Phase 6 - Logging, review loop and monitoring

## Plan

Use SQLite transactions for prediction and detection metadata, with UUIDs and review state. Hash original upload bytes and retain only opt-in, orientation-corrected lossless images under a private ignored path. The public demo uses a separate resettable database, forces retention off, and rejects review writes. Export only retained reviewed labels in YOLO format and count skipped detections. A partial set of reviewed boxes cannot establish complete image annotations.

Reference input statistics use the entire combined training manifest and are tied to the DVC hash. Report pooled reference drift and India-conditional drift (India is the deployment target and the India train subset belongs to the combined reference). Alert on target-domain input drift using a prespecified PSI effect threshold, calibrated against India validation if necessary before viewing test batches. Confidence and detections per image use the final model's saved India validation predictions with the frozen balanced/review thresholds, with a minimum image window. Confidence drift is a proxy for distribution shift, including shifts in damage prevalence. Synthetic corruptions use only image pixels from a seeded held-out India test sample and never labels or AP, with increasing darkening, blur, noise and downscaling. The unmodified batch uses the existing saved final ONNX test predictions. No model tuning or new training.

Alternatives: a database BLOB would couple image storage to metadata retention. Use content-addressed private files instead. Pooled training statistics alone can confound country composition with corruption, so report the pooled comparison alongside India-conditioned alerts. No accounts, new countries, relabeling of the frozen dataset or automatic retraining.

## Implementation and results

- SQLite stores prediction UUID, UTC timestamp, pinned model version, SHA-256 of original upload bytes, width, height, grayscale brightness/contrast, variance of Laplacian blur, detection count, operating thresholds, and retention status. Detection records contain class, confidence, pixel/normalized boxes, heuristic severity, optional coordinates, review status, optional corrected class and review time. A prediction and its detections commit in one transaction. `GET /detections` supports geographic `bbox=west,south,east,north`, `severity`, `status`, limit and offset. `PATCH /detections/{id}/review` accepts confirmed, rejected, relabelled or pending. Relabelled requires a class code.
- `retain_images: false` is the default. Local opt-in stores an EXIF-oriented lossless PNG under `runs/service/retained_images/<original-upload-SHA256>.png`. Its pixels align with returned boxes, and re-encoding strips EXIF. Retention is recorded per prediction, so an unretained prediction is excluded even when another request later retains the same bytes. The public demo forces retention off and review writes off, and uses a separate `runs/demo/demo.db`. `/model-info` reports effective settings. `scripts/reset_demo.ps1` clears only the demo database and its dependent detections.
- Export uses accepted confirmed/relabelled boxes, preserving fixed class IDs and normalizing center/width/height. Rejected-only images are excluded. For identical image-hash/box pairs, the latest reviewed status wins. Missing files, unretained records, rejected detections, duplicates and invalid boxes have explicit skip counts. Partial review does not certify that all damage in an image has been labeled, so the output is a candidate dataset for later human verification. No auto-retraining occurs.
- The real FP32 API smoke used a private scratch database and one local validation image with synthetic GPS. Four detections were logged and one confirmed. With retention off, export reported one reviewed, zero exported, one skipped for lack of retention. No image folder was created. A synthetic contract test also verifies opt-in retention, one exported relabelled box and two skipped reviewed records (one unretained, one rejected), plus rejection of public review writes and isolation of demo reset. See [service smoke](../../reports/phase6/service_smoke.json).
- EXIF tests cover orientation 6 (landscape pixel array rotated to portrait), expected colored-pixel placement, GPS parsing, and normalized box coordinates using the oriented image dimensions.

### Drift reference and demo

[Versioned reference](../../reports/phase6/drift_reference.json) uses every combined train image: 18,728 in total (India 5,394, Japan 10,505, Czech 2,829). It includes input histograms for the entire mixture and its country strata, plus confidence and detections-per-image histograms from the final FP32 India validation records for balanced and review. The dataset tag, DVC hash, model hash, manifest hashes, validation-record hash and fixed threshold settings are recorded. For monitoring, compare recent input statistics to both the pooled training reference (composition diagnostic) and the India training stratum (target-domain alert). The latter avoids treating the expected India-only deployment composition as a corruption alert. Confidence comparisons only use predictions with the matching frozen operating thresholds and no explicit confidence override.

PSI compares distributions using fixed reference quantile bins and 0.5 pseudocount smoothing. The initial thresholds and any-feature rule were superseded after the 100-image window audit. Current calibration and separate test results are documented in the [calibrated drift report](../../reports/phase6/drift_demo.md). Use exactly 250 images, with per-feature validation 99th-percentile thresholds and at least two input features agreeing. Confidence has separate validation reference/calibration groups and mode-specific thresholds. The pooled reference remains a composition diagnostic. No labels or new training are used. Confidence drift is a proxy, and pixel statistics cannot establish accuracy or semantic shift.

## Commands

```powershell
.\.venv\Scripts\python.exe -m src.monitoring.recalibrate calibrate
.\.venv\Scripts\python.exe -m src.monitoring.recalibrate evaluate
.\.venv\Scripts\python.exe -m src.monitoring.report --window 250 --mode balanced
.\.venv\Scripts\python.exe -m src.storage.export_reviewed --output runs/reviewed-export
.\scripts\reset_demo.ps1
.\.venv\Scripts\python.exe -m pytest -q
```

The reset command is for the demo database only. Use a new or empty output directory for an export. The drift report command reads recent prediction metadata and does not need access to uploaded images.

## Interview questions

1. Why use a transaction for prediction and detection rows? A failed insert should not leave a partially logged prediction. Foreign keys connect detections to their parent prediction and cascade demo resets.
2. Why retain oriented PNGs when the key hashes original bytes? The hash identifies the uploaded content and lossless oriented pixels match the box coordinates. Stripping EXIF minimizes retained metadata.
3. Why skip reviewed detections with no retained image? YOLO training requires the corresponding pixels and labels. Recreating the missing image from metadata is impossible.
4. Why compare both pooled combined and India-stratified reference distributions? Training used multiple countries, but our target deployment is India. Separating known composition from target drift reduces false alarms while retaining the full training reference.
5. What does PSI tell us? It quantifies how much proportions change across reference bins. The threshold is an operational heuristic, sensitive to binning and sample size, so short windows are reported as insufficient data.
6. Why is confidence drift a proxy? A change in confidence or detection count may reflect input quality or damage prevalence. Only independently labeled outcomes establish whether precision or recall changed.

Final verification: 45 pytest tests passed. The existing Starlette HTTPX test-client deprecation warning remains. The real CPU service smoke imported no PyTorch. Dataset images, model weights, retained uploads and database files remain ignored by Git.

## Phase 7 preparation follow-up

The historical random-window audit found 82/110 unmodified India windows flagged by input PSI and 41/110 by confidence PSI at window size 100. These claims were superseded by the development-only calibration and 250-image test results in the updated [drift report](../../reports/phase6/drift_demo.md). Original audit artifacts are retained for reproducibility. The old rule is no longer used operationally.

Public demo privacy has changed: previously public predictions wrote metadata including supplied or EXIF GPS to the separate shared demo database, visible through the list endpoint. Now public `/predict` writes no rows, hashes, statistics, boxes, GPS or images to any database. GPS is returned only to the requesting browser. The shared map lists only `is_demo` synthetic rows, and public review writes are restricted to those rows. Existing non-seed rows are excluded from public reads and writes. The seed script creates 12 fictional rows, with a 100-row cap and idempotent seed IDs. `scripts/reset_demo.ps1` clears the separate sandbox and the seed script repopulates it. Public uploads and reviews have per-client and global fixed-window limits (6/60 predictions and 30/180 reviews per minute), enforced per API process. Local mode continues normal metadata and optional retention. Synthetic rows are excluded from reviewed-label export.

The application does not persist any public prediction fields. Normal server access logs may contain the request path, status and client address, and the in-memory limiter counts clients. Multipart GPS values and image bytes are not included in application logs. A public prediction response is only returned to the caller.
