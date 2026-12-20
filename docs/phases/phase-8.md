# Phase 8 - CI/CD, promotion gate and CPU container

## Plan

Use secret-free GitHub Actions to lint Python, run data-free contract tests, regenerate/check OpenAPI types, typecheck/test/build the dashboard and build a CPU-only non-root Docker image using a generated tiny ONNX fixture. Real model checks are marked for local execution. Build the dashboard in a Node stage and serve its static files from FastAPI in the Python slim runtime. The Docker build takes an explicitly supplied model artifact and matching provenance. No dataset, CUDA, PyTorch or training tooling is included in the image.

Promotion compares committed validation metrics and stored CPU benchmark provenance. Allow at most 0.01 three-class mAP50-95 regression, at most 0.03 review-mode D40 recall regression, and an end-to-end CPU p50 budget of 50 ms on the existing laptop protocol. CI reads measurements instead of timing on unrelated hardware. The production baseline remains fixed until a separately reviewed promotion. Verify the model version, DVC provenance and matching benchmark protocol. The author approved AGPL-3.0, with corresponding source and model weights published once deployment is approved. No remote deployment in this phase.

## Drift follow-up before promotion work

The previous 100-image audit flagged 74.5% of clean windows. Diagnostics with ~80% training groups in the temporary histogram reference show that train holdout groups still differ from reference even at 500 images. The old any-feature test alert rates decrease from 73.0% at 100 to 42.5% at 250 and 18.5% at 500. Group composition, sample size and multiple opportunities to trigger an alert all contribute. Frozen calibration uses 250 images, validation 99th-percentile strict thresholds and at least two input statistics. Confidence reference/calibration uses disjoint validation similarity groups. With only two proxy signals, one calibrated confidence statistic suffices. The frozen rule gave 0/200 input, 4/200 balanced confidence and 10/200 review confidence alerts on uncorrupted test windows. Windows overlap, so they are not independent trials. Input noise detection remained unreliable at the tested strengths, while confidence detected noise at standard deviation 18 or higher. The full sensitivity table and numeric thresholds are in [calibrated drift results](../../reports/phase6/drift_demo.md). No training or clean test inference was repeated.

## CI and promotion implementation

The data-free test suite uses a constant-output tiny ONNX graph generated at fixture time, so contract tests exercise the real ORT preprocessing, NMS and API. Tests for real prepared data, real model, and optional upstream Ultralytics parity have explicit markers. The isolated local CI copy had no `data/` or `models/` directories and passed 50 tests with four deselected, without importing torch. The complete local suite passed 54 tests. Ruff, all five Vitest tests, typecheck, production build and generated schema verification passed. The Linux runtime-generated OpenAPI text matched Windows. Existing HTTPX TestClient deprecation warning is recorded. Pytest initially discovered duplicate tests under the scratch `runs/` folder; limiting collection to `tests/` fixed it. Runtime uses pinned headless OpenCV. The workflow is configured on main push, pull requests and manual dispatch, with read-only repo permissions and no secrets.

[Production baseline](../../reports/promotion/production.json) and [candidate](../../reports/promotion/candidate.json) initially point to the same approved FP32 artifacts. Validation 3-class mAP50-95 is 0.145403 and D40 review recall is 0.575163. The stored median end-to-end p50 is 28.2682 ms against the chosen 50 ms budget. The gate checks frozen data identity, protocol and benchmark hash/model identity, compares stored metrics and exits nonzero for violations. The initial hosted CI gate caught CRLF conversion of the benchmark JSON in the Windows checkout. Hashing LF-normalized bytes and testing both line endings fixes the cross-platform mismatch. Fixtures cover passing, boundary and each failing condition, malformed provenance and the CLI failure path. The gate is a promotion prerequisite, not a proof of practical real-world accuracy. Review-only recall can change with false-alarm workload; Phase 5 operating-point reports retain precision and false positives for context.

## Docker verification and delivery

Built both the CI fixture image in a data-free scratch context (218.71 kB) and the local real FP32 image. The two-stage build uses Node 22 and Python 3.11 slim, headless OpenCV, ONNX Runtime CPU and user UID 1000. Both served `/`, `/health` and the 12 synthetic seed rows. Real image prediction on a validation photo returned ten review boxes and left the shared map at 12 rows. No PyTorch or dataset files were present in either container. Reported image sizes are about 716 MB for the dummy and 735 MB for the real model. Initial Docker context unexpectedly included local frontend files; explicit node_modules/dist and other local exclusions corrected it. [Verification artifact](../../reports/phase8/verification.json). Temporary smoke containers were removed; local images remain available.

The production Docker build accepts `MODEL_ARTIFACT` and `MODEL_METADATA` paths (default ignored `models/road_damage.onnx` and pinned `configs/model.yaml`). CI generates its own graph and provenance, never downloads real model weights or datasets. When deployment is approved, publish the graph and matching source to a separate Hugging Face model repository (pinned revision and SHA-256, then stage the downloaded file in the build context). The 9,809,280-byte FP32 graph fits the published 10 MB ordinary-file recommendation for Spaces; larger files use Hub large-file storage. Hugging Face currently requires a paid plan to create Docker compute Spaces despite CPU Basic free hourly pricing. No paid account or deployment has been created. Phase 9 must select a viable free host or obtain author approval for another arrangement. See [Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview) and [file-size guidance](https://huggingface.co/docs/hub/en/spaces-github-actions).

## Licence

Harshith explicitly approved AGPL-3.0 for this repository. Added the full `LICENSE`, source notices and README attribution. The current [Ultralytics licensing guidance](https://www.ultralytics.com/license) and [open-source contribution guidance](https://docs.ultralytics.com/help/contributing) describe corresponding source and applicable modified model availability for the open-source route. Publish corresponding backend, frontend, training/build code and applicable model weights when public deployment is approved. Training data has separate licence considerations and is excluded. No Enterprise licence or paid plan has been purchased.

## Exact local commands

```powershell
.\.venv\Scripts\python.exe -m src.monitoring.recalibrate calibrate
.\.venv\Scripts\python.exe -m src.monitoring.recalibrate evaluate
.\.venv\Scripts\python.exe -m src.monitoring.recalibration_report
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -m "not real_model and not real_data and not training_dependency" -q
.\.venv\Scripts\python.exe -m src.promotion.gate
.\scripts\generate_api_types.ps1
npm --prefix dashboard run typecheck
npm --prefix dashboard run test
npm --prefix dashboard run build
.\.venv\Scripts\python.exe -m src.inference.dummy --output models/ci_dummy.onnx --metadata models/ci_dummy.yaml
docker build --build-arg MODEL_ARTIFACT=models/ci_dummy.onnx --build-arg MODEL_METADATA=models/ci_dummy.yaml -t road-damage-ci:local .
docker build -t road-damage:local .
docker run --rm -p 7860:7860 road-damage:local
```

The dummy command requires new output paths. The two local test images are already built. The real graph is ignored by Git and must be present before the production build. The root URL is the dashboard once static files are built.

## Interview questions

1. Why avoid data and model weights in CI? A generated ONNX graph exercises the inference contract deterministically while keeping dataset and large artifacts private from the test workflow.
2. What does promotion gating measure? Regression in validation detection AP, pothole review recall and measured latency under explicit tolerances. It compares a candidate to a recorded production baseline.
3. Why read stored latency instead of benchmarking in CI? CPU architecture, load and clocks differ. Matching hash and benchmark protocol keeps the budget meaningful relative to the measured laptop.
4. Why a multi-stage Docker build? Compile React with Node in a build stage, then copy only the generated static assets to a slim CPU Python runtime. This reduces dependencies and avoids shipping training packages.
5. Why calibrate drift on validation and test separately? Selecting an alert threshold using test windows would bias its apparent false-alarm and sensitivity rates. The reference, calibration, rule and evaluation must be traceable.
6. What does AGPL change for deployment? The open-source route requires corresponding source availability for the networked application and applicable trained model artifacts. Exporting ONNX retains those model provenance obligations. Dataset redistribution still depends on its own terms.
