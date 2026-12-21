# AI-powered road damage detection

An MLOps portfolio project for detecting longitudinal cracks, transverse cracks, alligator cracks and potholes from road photographs. Civic road surveys and citizen complaints can be slow to aggregate. This prototype combines object detection with a human review map, reproducible experiments, deployment checks and drift monitoring.

**Demo:** the local CPU container is available; public hosting is pending account setup and artifact publication.

## Architecture

```mermaid
flowchart LR
    A[RDD2022 XML and images] --> B[YOLO conversion and similarity-group split]
    B --> C[DVC versioned data]
    C --> D[Local CUDA YOLO training]
    D --> E[MLflow runs and validation selection]
    E --> F[FP32 ONNX and frozen evaluation]
    F --> G[Promotion gate and CI]
    G --> H[CPU FastAPI and ONNX Runtime]
    I[React and Leaflet dashboard] --> H
    H --> I
    H -->|Local metadata only| J[SQLite and human review]
    J --> K[Reviewed labels with retained images]
    J --> L[Input and confidence drift report]
    K -. future manual retraining .-> D
    H -->|Public demo| M[Synthetic-only review sandbox]
```

The held-out test split is used for frozen evaluation only. Checkpoint selection, operating points and promotion decisions use India validation. CI checks committed metrics and a dummy model while the deployment downloads the independently versioned real graph.

## Dataset and evaluation

RDD2022 India is the primary target domain. The labeled source images are partitioned into local training, validation and test sets by connected groups of visually similar images and geometrically verified matches. The official competition test images lack labels, so our eventual metrics are not comparable to the CRDDC leaderboard. Japan and Czech can augment training while retaining the same India validation and test sets.

The India data originates from Delhi, Gurugram and Haryana. Mumbai is outside the observed data domain. Vehicle-mounted camera images also differ from pedestrian smartphone photos. The initial filename-block split leaked visually similar road frames. The revised content-grouped split keeps detected similarities together; route identifiers are unavailable, so residual geographic overlap remains possible. See the [leakage audit](reports/leakage_check.md). D10 has insufficient India data for model comparisons.

Dataset citation: Arya et al. (2024), *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal, 11(4), 846–862. [Paper](https://doi.org/10.1002/gdj3.260) and [dataset](https://doi.org/10.6084/m9.figshare.21431547.v1).

The authors' repository identifies the images as CC BY-SA 4.0. The Figshare record's license could not be independently verified during this audit. Dataset images and annotation previews remain local.

## Baseline results (YOLO26n)

| Split | mAP50 (all 4) | mAP50-95 (all 4) | mAP50 (D00/D20/D40) | mAP50-95 (D00/D20/D40) |
|---|---:|---:|---:|---:|
| Validation | 0.2345 | 0.0922 | 0.3105 | 0.1224 |
| Held-out test | 0.3246 | 0.1463 | 0.4257 | 0.1920 |

The checkpoint was selected using validation three-class mAP50-95; epoch 29 was best in a 30-epoch run. Test was evaluated once. These are weak baseline metrics, especially test pothole recall (0.3054), and further controlled comparison is needed before a demo can be described as dependable. Source artifacts: [validation](reports/phase2/baseline_val_metrics.json), [test](reports/phase2/baseline_test_metrics.json), [run verification](reports/phase2/baseline_verification.json).

D10: 8 validation and 9 test instances, **insufficient data, do not compare models on it**.

See [Phase 2 notes](docs/phases/phase-2.md) for training, metrics and interview preparation.

## Selected serving model (Phase 4)

The validation-selected model is YOLO26n trained on India, Japan and Czech, seed 43, exported to fixed-input FP32 ONNX. Validation and test remain India-only. The combined nano mean improved over India-only by 0.0286 on validation three-class mAP50-95; paired cluster CI [0.0104, 0.0440]. The combined small run did not pass the selection rule. [Phase 3 comparison](reports/model_comparison.md).

| Split | mAP50 (all 4) | mAP50-95 (all 4) | mAP50 (D00/D20/D40) | mAP50-95 (D00/D20/D40) |
|---|---:|---:|---:|---:|
| Validation, FP32 ONNX | 0.2703 | 0.1098 | 0.3535 | 0.1454 |
| Held-out test, FP32 ONNX | 0.3262 | 0.1461 | 0.4205 | 0.1909 |

FP32 end-to-end CPU latency p50/p95 is 28.00/36.19 ms on Intel Core i7-14650HX with four ORT threads. INT8 reduced size from 9.81 MB to 3.01 MB but worsened validation accuracy and latency. The review operating point reaches 57.5% validation pothole recall and 0.4775 false alarms per image; test recall is 56.5% descriptively. D10 validation/test counts are 8/9: insufficient data, do not compare models on it. The fixed 640 deployment protocol differs from PyTorch rectangular batch validation; CPU parity confirms close results under identical input shape. [Phase 4 report](reports/phase4/onnx_comparison.md) and [operating points](reports/phase3/operating_points.md).

## Local prediction API

From the repository root with the local `models/road_damage.onnx` present:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Interactive API docs at `http://127.0.0.1:8000/docs`. Upload JPEG/PNG as multipart field `file`, optionally `lat`, `lon`, `mode` (`balanced` or `review`) and `confidence`. Query-mode and confidence overrides are also supported. The response includes pixel/normalized boxes, actual per-class thresholds, optional location and model version. `/model-info` provides graph hash and training provenance. Severity is a class-and-box-area heuristic with no trained or validated severity supervision. Uploaded images are discarded by default. Runtime requirements contain no PyTorch.

## Review loop and drift monitoring

`GET /detections?status=pending` lists logged detections, with optional `bbox=west,south,east,north`, severity and pagination. `PATCH /detections/{id}/review` accepts JSON `{"status":"confirmed"}`, `{"status":"rejected"}` or `{"status":"relabelled","reviewed_class":"D20"}`. The local SQLite store retains detection metadata, image hash and input statistics. `configs/api.yaml` defaults to `retain_images: false`. Local opt-in writes EXIF-oriented PNG copies keyed by upload SHA-256 to a git-ignored folder. Setting `public_demo: true` (or `ROAD_DAMAGE_PUBLIC_DEMO=1`) forces retention off. Public predictions remain request-local, including GPS. The separate shared map database contains only visible synthetic seed rows, and review writes are limited to these rows with rate limits. `/model-info` shows effective flags. Reset only the demo database using `.\scripts\reset_demo.ps1`.

Export reviewed labels to an ignored directory with `.\.venv\Scripts\python.exe -m src.storage.export_reviewed --output runs/reviewed-export`. Only confirmed/relabelled detections with retained images are exported, and the summary counts skipped reviews. The exported partial labels require human verification before retraining.

Input reference statistics are versioned from the full India+Japan+Czech training manifest, with India-conditioned target alerts and pooled composition diagnostics. The recalibrated detector uses 250-image windows, per-statistic validation 99th-percentile thresholds, and input agreement of at least two statistics. On 200 overlapping uncorrupted India test windows the input false-alarm rate was 0%, with confidence proxy rates of 2% balanced and 5% review. At least 90% of corrupted windows were flagged by input at the weakest tested brightness multiplier 0.9, Gaussian blur sigma 2 px and downscaling multiplier 0.9. No tested noise strength met that input reliability criterion. Confidence caught noise at standard deviation 18, blur at sigma 2 and downscaling 0.25, but no tested darkening met the confidence reliability criterion. These are finite-grid results on the held-out India dataset, with overlapping windows, and are not guarantees for future data. See [calibrated drift report](reports/phase6/drift_demo.md) and [versioned reference](reports/phase6/drift_reference.json).

Run drift analysis on recent logged metadata using `.\.venv\Scripts\python.exe -m src.monitoring.report --window 250 --mode balanced`.

## Dashboard

Seed the isolated synthetic demo and run FastAPI in a first PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m src.storage.seed_demo
$env:ROAD_DAMAGE_PUBLIC_DEMO = '1'
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
npm --prefix dashboard ci
npm --prefix dashboard run dev
```

Open `http://127.0.0.1:5173`. The map uses Leaflet and OpenStreetMap attribution, and public markers are fictional **DEMO DATA**. Review seed rows or inspect your own photo privately with balanced/review mode, original-file EXIF GPS or a map location picker, and box overlays. The public prediction does not enter the shared database. Local mode supports metadata logging and opt-in retention.

Regenerate typed API contracts with `.\scripts\generate_api_types.ps1`. `npm --prefix dashboard run build` generates static files in `dashboard/dist`. The default API base is same-origin, with optional `VITE_API_BASE_URL`. See [Phase 7 notes](docs/phases/phase-7.md).

## CI and container

The secret-free GitHub Actions workflow runs Ruff, data-free pytest, generated OpenAPI contract verification, frontend typecheck/tests/build, Docker build and the promotion gate. The CI Docker build uses a generated dummy graph with no trained weights. Local real-model and real-data tests are marked separately.

The committed promotion candidate and production baseline are compared by validation three-class mAP50-95, review operating-point D40 recall, and stored CPU p50 latency. The budget is 50 ms end-to-end on the pinned laptop benchmark protocol. Run locally with:

```powershell
.\.venv\Scripts\python.exe -m src.promotion.gate
```

Build the production artifact locally with `docker build -t road-damage:local .` while the ignored hash-pinned `models/road_damage.onnx` is present, then `docker run --rm -p 7860:7860 road-damage:local`. The non-root CPU container serves the dashboard at `http://localhost:7860/` and health at `/health`, with the public seed sandbox enabled by default. Only the graph and matching provenance are copied into the runtime, with no dataset or PyTorch. The real model is delivered separately from the GitHub source repository. A local Compose deployment uses the existing ignored graph. See [Phase 8 notes](docs/phases/phase-8.md).

## Run the complete service locally

With Docker Desktop running and the hash-pinned `models/road_damage.onnx` present:

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:7860/health
Invoke-RestMethod http://127.0.0.1:7860/model-info
```

Open `http://127.0.0.1:7860/`. Stop it with `docker compose down`. Compose mirrors the Render Free compute cap (512 MiB, 0.1 CPU), so inference can be slower than laptop benchmarks. The public mode permits one active upload at a time, with JPEG/PNG limited to 10 MiB and 12 megapixels, no shared upload persistence and only synthetic review rows. The separate local Python service keeps its existing upload limit.

Hosting instructions and model artifact publication are in [Phase 9 notes](docs/phases/phase-9.md).

## Limitations

- The original filename-block split had 5,264 cross-split perceptual/color links and 1,424 additional geometrically verified links. Content-based grouping reduced both detected cross-split counts to zero. The fixed holdout still has eight low-pHash test candidates (0.7% of 1,156); visual and secondary-similarity checks did not establish near-identical frames. All eight are retained. Unknown route IDs leave possible geographic overlap.
- The largest connected similarity group contains 2,293 images. Keeping it together changes the train, validation and test class mixes and reduces effective independent sample counts. The split deliberately preserves groups before class balance; all comparisons use the same held-out split.
- D10 is insufficient data, do not compare models on it. India has 68 D10 annotations, of which 51 are training, 8 validation and 9 test. Model tables show both all-four-class and D00/D20/D40 mAP50 and mAP50-95.
- India images originate from Delhi, Gurugram and Haryana. Mumbai is outside the observed geography; real smartphone photographs also differ in viewpoint and capture conditions. No real phone photos were evaluated. Thin cracks and small objects remain difficult.

- A limited validation audit inspected 37 high-confidence unmatched detections. Approximately five looked like possible unannotated road damage in a non-authoritative visual estimate. Localization differences and existing-box overlap were also common. The sample is confidence-selected, so it cannot establish a dataset-wide missing-label rate. No labels were changed. [Audit summary](reports/phase3/label_audit_summary.md).

- Drift is measured against a chosen reference: India-conditioned within the combined training distribution. Simple pixel statistics cannot reliably detect semantic shifts, and confidence drift is only a proxy. Single-feature shifts may be missed by the agreement rule. Japan supplies 56% of combined training images and India supplies 29%.

- Severity is an unvalidated class-and-box-area heuristic. GPS coordinates can be missing, inaccurate or manually selected. FP32 test pothole review recall is 56.5% at 22.0% precision, so many damages are missed and false alarms require human verification. INT8 degraded both validation accuracy and CPU latency. This prototype is unsuitable for safety-critical inspection or autonomous maintenance decisions.
- Public synthetic markers represent fictional locations and review states. The demo deliberately keeps visitor predictions private and does not collect public feedback for retraining. Free hosting may sleep, reset its seed database or run slowly.

Evidence: [leakage audit](reports/leakage_check.md), [residual pair review](reports/residual_test_pairs.md), and [EDA](reports/eda.md).

See [Phase 1 notes](docs/phases/phase-1.md) for implementation and learning notes.

## License

Project-authored source is available under [GNU AGPL-3.0 only](LICENSE). The project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), for which [Ultralytics' licensing guidance](https://www.ultralytics.com/license) describes the AGPL-3.0 open-source route. The corresponding training, backend, frontend and build source lives in this repository. The selected model weights will be made available with corresponding source when public deployment is approved. RDD2022 images have separate licensing considerations and are excluded from the repository and image.
