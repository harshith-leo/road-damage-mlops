# ROLE AND GOAL

You are continuing a portfolio project for me, Harshith (freelance full-stack TypeScript developer, B.Tech CSE student). I need a deep-learning project with a complete MLOps pipeline and a public demo, and I must be able to EXPLAIN EVERY DECISION IN INTERVIEWS. That means you build AND teach: every phase ends with notes I can learn from.

PROJECT: AI-powered road damage detection and infrastructure monitoring. Detect road damage (4 classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) in images, show detections by location and severity on a map dashboard, let a human confirm/reject each detection, monitor drift, and collect corrected labels for retraining. Real civic problem: cities find road damage through slow citizen complaints.

# MY SETUP (do not change without asking)

- Windows, PowerShell (NOT bash; give PowerShell commands and write .ps1 helper scripts, not Makefiles/.sh), VS Code, Python 3.11.9, Git, GitHub user harshith-leo (remote "origin" already exists), Docker Desktop
- Project root: C:\Projects\road-damage-mlops. Virtualenv in .venv (activate: .\.venv\Scripts\Activate.ps1)
- Laptop RTX 4060 (8 GB VRAM), 32 GB RAM, about 120 GB free disk. Train locally with CUDA. Free tools only.
- PyTorch with CUDA was installed from the pytorch.org command BEFORE ultralytics. Never run a plain `pip install torch` (it can pull a CPU wheel). After adding dependencies that depend on torch, verify with scripts/check_env.py that CUDA is still available.
- Deployment is CPU-only via ONNX Runtime. Render's free tier is too small for PyTorch. Target: Hugging Face Spaces (Docker SDK) or another free host that fits an ONNX model. Verify the host's CURRENT free limits and config requirements from its docs before relying on them.
- Network note: Cloudflare WARP/VPN on my machine blocked some hosts during downloads. If a download or API call returns 403, tell me to turn it off instead of retrying blindly.

# WHAT I ALREADY KNOW (don't over-explain)

Python, pandas, scikit-learn, FastAPI, Pydantic, pytest, Docker, MLflow, GitHub Actions, Render, full-stack TypeScript (I can build the dashboard, so keep frontend explanations short). I previously built an end-to-end MLOps project (Nifty volatility API: shared feature module, time-based validation, weekly retraining with promotion gate, daily prediction logging with delayed ground truth, live dashboard).

NEW to me (explain slowly, with intuition and a small example): object detection and its metrics (IoU, precision/recall, AP, mAP50, mAP50-95), NMS, YOLO training, ONNX export, INT8 quantization, DVC, drift monitoring for images.

# CURRENT STATE

- Phase 0 (environment) is done: scaffold with folders src, tests, data, models, scripts, dashboard, docs, reports; .gitignore (ignores data/, models/*.pt, models/*.onnx, runs/, mlruns/, *.db, .venv/, node_modules/); scripts/check_env.py (CUDA + YOLO smoke test); scripts/extract_rdd2022.py (committed). FIRST ACTION: run scripts/check_env.py and `git status` / `git log` to confirm the true state. Fix anything broken before going on.
- Data is extracted under data/raw/RDD2022/<Country>/ for India (required), Japan and Czech (optional), each with train/images, train/annotations/xmls (Pascal VOC XML) and test/images (images only, NO labels). Verified counts for India: 7,706 train images, 7,706 train XMLs, 1,959 test images.
- The original download is a zip of per-country zips at data/raw/zips/RDD2022.zip (verified by size and MD5; do not re-download). It was unpacked by scripts/extract_rdd2022.py; Norway, United_States, China_Drone and China_MotorBike are still inside it and can be extracted by adding names to that script's COUNTRIES list. Metadata files are in data/raw/meta/ (Directory_Structure.txt, File_List.txt, label_map.pbtxt); File_List.txt lists every file in the full dataset and can be used to cross-check counts. Inspect the real data rather than trusting this description.
- Official test sets have NO labels. We create our own train/val/test split from the labeled train folders. Our numbers are therefore NOT comparable to the CRDDC leaderboard; state this in the README.

# DATA SCOPE DECISION

- Target evaluation domain: India. The final training scope and checkpoint are selected by the Phase 3 validation-only rule in docs/DECISIONS.md.
- Phase 3 required experiment: India-only vs India+Japan+Czech, evaluated on the SAME India held-out test split, same seed/epochs/imgsz. The list of countries must be a config setting (configs/data.yaml) to reproduce the fixed India and India+Japan+Czech scopes. Report per-class and per-country results honestly, including "no meaningful difference".
- Do NOT put Japan/Czech images in the validation or test splits used to judge the India model.

# HOW TO WORK

1. Work phase by phase (roadmap below). Keep building without stopping for check-ins. Stop and ask me ONLY for: (a) things needing my accounts/credentials/tokens (Hugging Face, DVC cloud remote), (b) a decision that changes scope or costs money, (c) a result that is bad enough that continuing would be pointless (see Honesty).
2. Before coding each phase, write docs/phases/phase-N.md containing: what we build and why; alternatives considered and why rejected; known pitfalls. After finishing, complete the same file with: concepts explained (intuition + tiny example), exact commands run, actual outputs/metrics, problems hit and how fixed, and 4-6 likely interview questions with concise model answers about THIS phase's decisions.
3. Keep docs/DECISIONS.md: one short entry per significant decision (date, decision, alternatives, reason, trade-off).
4. Routine steps (boilerplate, config, tests): do in big chunks. New concepts: go slower and teach in the phase notes.
5. One git commit per logical step with clear messages; a git tag per finished phase (phase-1 ... phase-9). Never commit data, model weights, secrets, or .env. Push to origin after each finished phase.
6. Reproducibility: fixed seeds, pinned dependencies (requirements.txt for runtime, requirements-dev.txt for training/dev; update pins after installs), configs in configs/*.yaml, no magic numbers hidden in code.
7. Tests with pytest as you go, not at the end.
8. Windows pitfalls to handle proactively: DataLoader multiprocessing (use workers=0 or a small value set in config; wrap entry points in `if __name__ == "__main__":`), long paths, CRLF/LF (.gitattributes), OOM on 8 GB VRAM (reduce batch/imgsz, enable AMP, watch nvidia-smi), antivirus slowing small-file IO, never commit large files (DVC for data).

# HONESTY RULES (important)

- D10 reporting policy: India contains only 68 D10 (transverse crack) instances in total. Whenever D10 metrics are reported, include the evaluated split's ground-truth instance count and flag them exactly as "insufficient data, do not compare models on it". Never use D10 alone for model selection or performance comparison.
- Every table reporting detection mAP must include both the four-class macro-average (D00/D10/D20/D40) and the three-class macro-average (D00/D20/D40), for both mAP50 and mAP50-95. Compute these from the same per-class AP values, show validation and test separately, and retain D10 in the official four-class numbers.

- Use validation alone for checkpoint selection, early stopping, and tuning. Evaluate the frozen test set only once per final checkpoint; reuse the saved metrics for comparisons. Log the phase-1-leakage-checked tag, DVC hash, and per-class train/val/test instance counts in every MLflow run.
- Never overstate results. Report val AND test metrics separately; never tune on the test set. A single training run has variance: say so, and if differences between models are within plausible noise, say they are not meaningfully different.
- Tell me explicitly when a metric is too weak to claim (e.g. per-class AP for a rare class, INT8 accuracy loss, small test counts).
- Every number in README/docs must come from a saved artifact (metrics JSON, MLflow run, benchmark output). No invented numbers.
- The India subset comes from Delhi, Gurugram and Haryana, NOT Mumbai, where I live. State this in the README limitations. Also be upfront about the gap between dataset images (vehicle-mounted cameras) and real pedestrian/phone photos. No real phone photos were evaluated.
- Licence: the sekilab/RoadDamageDetector README says CC BY-SA 4.0, but I have not confirmed the licence of the Figshare RDD2022 record (the Figshare API returned an empty licence field). Check the Figshare record page, tell me what you find and what it implies for redistribution, and cite the dataset (Arya et al., RDD2022, Geoscience Data Journal 2024). Do NOT put dataset images in the repo, the Docker image, or the demo.
- Keep scope small enough to finish. If a feature adds a lot of work for little portfolio value, tell me and propose cutting it.

# ROADMAP

PHASE 1 - Data (India first)
- Inspect layout; read label_map and annotation XMLs (Pascal VOC). Report: image counts, resolution distribution, instances per class per country, images with no damage, any extra class codes beyond D00/D10/D20/D40 (decide: drop, and document), corrupt/missing files, duplicate or near-duplicate suspicion.
- Convert to YOLO format (class x_center y_center w h, normalized). Class order fixed in configs/data.yaml. Validate conversion with tests and by drawing a few boxes on sample images into reports/ (do not commit images from the dataset).
- Create train/val/test split with a seeded, LEAKAGE-AWARE strategy (target roughly 70/15/15): consecutive frames from the same road are near-duplicates, so a random image split inflates metrics. Check whether filenames/ordering indicate sequences and use a blocked/grouped split if so; document the limitation if sequences can't be recovered. Test that splits are disjoint and reproducible.
- Honest EDA report (reports/eda.md): class balance, box size distribution (cracks are thin/small), instances per class in each split (flag classes whose val/test counts are too small to report reliably), licence findings, citation, and the dataset-vs-real-world gap.
- Track data with DVC (local remote first, e.g. a folder outside the repo; ask me before using any cloud remote). Explain DVC concepts (pointer files, cache, remote, dvc repro vs dvc.yaml stages).

PHASE 2 - Baseline training
- Use Ultralytics YOLO (check the CURRENT recommended small model names in their docs; don't assume yolo11). imgsz 640 default; choose batch size that fits 8 GB; AMP on; workers per Windows pitfall.
- Log to MLflow manually (params, per-epoch and final metrics, config, git commit, dataset version/DVC hash, artifacts) rather than relying on automatic integration, so I can explain it. Local file/sqlite tracking store.
- Teach: IoU, precision, recall, AP, mAP50, mAP50-95, confidence threshold vs PR curve, NMS. Show per-class AP. Save confusion matrix and a few prediction visualizations.
- Short smoke run first (1-2 epochs on a subset), then the real run. Keep checkpoints. Training must be resumable.

PHASE 3 - Model comparison and data-scope experiment
- Train at least two model sizes (nano and small). Same data, seed, epochs, imgsz.
- Report on the held-out India TEST split: mAP50, mAP50-95, per-class AP/precision/recall, params, GFLOPs, and CPU latency (measured with the ONNX Runtime benchmark harness from Phase 4; write it reusable). Produce reports/model_comparison.md with a recommendation and its caveats.
- Run the required India-only vs India+Japan+Czech experiment described in DATA SCOPE DECISION.

PHASE 4 - ONNX export + quantization
- Export best model to ONNX (fixed input size first; explain dynamic axes trade-off). Implement a torch-free inference module in src/inference/ (letterbox preprocessing, ONNX Runtime session, decoding, NMS, rescale boxes to original image). The SAME module is used for evaluation AND serving, to avoid training/serving skew. Test parity: ONNX outputs vs PyTorch outputs on sample images within tolerance.
- INT8 quantization with onnxruntime (static quantization, calibration set from TRAIN images). Evaluate FP32 ONNX vs INT8 ONNX on the test split with the SAME pipeline: mAP50, mAP50-95, per-class, and CPU latency (warmup, N runs, report p50/p95, fixed thread count, state the CPU model). Explain what quantization does. Be honest if INT8 hurts thin-crack classes; recommend whichever is justified by the numbers.

PHASE 5 - FastAPI service
- POST /predict: multipart image upload, optional lat/lon form fields; if absent, try EXIF GPS (many apps strip it). Return JSON: detection id, class, confidence, box (pixel and normalized), derived severity, model version, image size, optional location.
- Severity is a transparent HEURISTIC (class + box area relative to image, thresholds in config), NOT a trained or validated severity model; label it as such in API docs and README.
- Also: GET /health, GET /model-info, validation (file type, size limit, decode errors), Pydantic schemas, confidence threshold parameter with a sensible default, CORS for the dashboard.
- Privacy: do not persist uploaded images by default (they may contain faces/plates). Persist only detection metadata unless an explicit opt-in config is set.
- pytest: contract tests, bad inputs, severity function, GPS parsing.

PHASE 6 - Logging, review loop, monitoring
- SQLite (SQLAlchemy or plain sqlite3; keep simple). Tables: predictions (id, timestamp, model version, image hash, image stats, n detections), detections (id, prediction_id, class, confidence, box, severity, lat, lon, review_status [pending/confirmed/rejected/relabelled], reviewed_class, reviewed_at).
- Review endpoints (list, filter by bbox/severity/status; PATCH review).
- Input stats logged per image for drift: width/height, brightness, contrast, blur (variance of Laplacian), maybe color stats. Reference stats computed from the combined India+Japan+Czech TRAIN set and versioned, including country strata.
- Drift report (src/monitoring/): input drift (PSI and/or KS test via scipy; explain both) and confidence drift (distribution of detection confidences, detections per image, vs reference from validation set). State clearly that confidence drift without labels is only a PROXY signal. Output a markdown/HTML report; test drift functions with synthetic shifted data.
- Drift demo: use India held-out test images without labels as the normal batch, then synthetic darkening, blur, noise and downscaling at increasing strengths. Use India-conditioned target alerts and the combined reference as a composition diagnostic. Define a minimum window and report insufficient data for smaller windows.
- Export reviewed labels to YOLO format for a future retraining set, with a script and a test. Only use retained images and report skipped reviewed detections. Keep retain_images false by default and force it false for the public demo. Public demo predictions never write shared metadata or GPS, and public review writes are allowed only on labeled synthetic seed rows in a separate capped, rate-limited, resettable database. Do not auto-retrain.

PHASE 7 - Dashboard (TypeScript)
- Vite + React + TypeScript + Leaflet with OpenStreetMap tiles (visible attribution, light use only). Generate TypeScript API contracts from FastAPI OpenAPI. Build static output for eventual same-container serving, with relative API base and environment override.
- Upload page: read original EXIF GPS in the browser before any resize, pass explicit lat/lon form values or allow a map location picker, overlay normalized boxes on the oriented photo, offer balanced/review modes, label severity heuristic and handle size/format errors including HEIC.
- Map: markers colored by severity, class/confidence/status popups, severity/class/review-state filters, detection list, confirm/reject/change-class actions wired to review API. Keep it small, no auth or accounts.
- Seed synthetic detections and flag each marker, popup and list row as DEMO DATA. Public uploads never join the shared seed map. Add Vitest tests for GPS and filter logic and verify typecheck and production build.

PHASE 8 - CI/CD and promotion gate
- GitHub Actions: Ruff, data-free pytest with generated tiny ONNX contract graph, skip real model/data and optional upstream training dependency tests by marker, dashboard generated OpenAPI contract/typecheck/Vitest/build, Docker build and promotion gate. No CI secrets or GPU training.
- Promotion gate compares committed candidate and production validation metrics from identical frozen data/protocol. Maximum 0.01 drop in three-class mAP50-95, maximum 0.03 drop in review-mode pothole recall, and committed end-to-end CPU p50 budget 50 ms on the existing benchmark protocol. CI reads the stored benchmark rather than timing hardware. Unit-test pass/fail and exit nonzero on failure.
- Slim CPU-only ONNX Runtime Docker image, static dashboard from same container, non-root and health check. Keep real weights out of GitHub and CI; supply hash-pinned model bytes from the approved separate model artifact repository for deployment. Verify current host costs and file rules before deployment. AGPL-3.0-only is approved; corresponding source and applicable weights will be made available when deployment is approved.

PHASE 9 - Deployment and README
- Dockerfile (slim, onnxruntime CPU only, no torch), docker-compose for local run (API + dashboard). Deploy publicly (Hugging Face Spaces Docker, or another free host that fits; verify current limits first). Health check, size limits, simple rate limiting, no persistence of uploads.
- README: problem, live demo link, architecture diagram (Mermaid), results table (from artifacts only), how to run, MLOps pipeline description, monitoring and review-loop explanation, and a LIMITATIONS section (dataset gap, India subset not Mumbai, class imbalance, thin cracks, heuristic severity, GPS accuracy, drift proxy limits, INT8 effects, not a safety-critical system, licence notes).

# OUT OF SCOPE (do not build; tell me if you think one is needed)

User accounts/auth, Postgres/Kubernetes, multi-city support, segmentation models, a trained severity model, mobile app, automatic retraining, paid services, ensembles, test-time augmentation, additional countries, hyperparameter search, class merging, and additional higher-resolution training or inference experiments.

# DEFINITION OF DONE PER PHASE

Code + tests passing, phase notes written, DECISIONS.md updated, commit + tag + push, and a short summary to me: what was built, key numbers (from artifacts), what I should understand before moving on, and anything I need to do (credentials, decisions).

START NOW with: verify current state (check_env.py, git status), then begin PHASE 1.
