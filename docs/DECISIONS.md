# Decisions

## 2026-12-18 — Phase 1

- **Target classes.** Keep the four competition classes in fixed order. Drop other categories while keeping images, so the model learns the requested task. Unlabelled target damage can still become a false negative.
- **Holdout.** Group numeric filename ranges and shuffle groups with a fixed seed. A random image split would scatter nearby frames. Route-level grouping would be preferable if route IDs were available. Block boundaries and unknown route ordering leave residual leakage risk.
- **Country scope.** India supplies validation and test. Additional countries only enter the combined training manifest. This isolates the effect of extra training data on India performance.
- **Duplicate policy.** Keep the first byte-identical image, prioritizing India, and record any label conflicts. This prevents exact duplicates across evaluation and training but cannot catch all visually similar scenes.
- **DVC.** Track a prepared-data snapshot using a local filesystem remote in an ignored workspace directory. A remote on a separate disk would improve disaster recovery. The workspace-local choice avoids external-directory permissions and keeps dataset images private.

## 2026-12-18 — Phase 1 leakage follow-up

- **Superseded filename blocks.** Empirical nearest-neighbour and image-pair audits showed that indices do not reflect visual chronology. Use connected content-similarity groups combining hashes, color thumbnails, local feature geometry and inspected residual links. The groups reduce near-duplicate leakage; transitive grouping changes the class distribution and cannot prove physical route independence. See reports/leakage_check.md.
- **D10 metrics.** Include its ground-truth instance count and the explicit insufficient-data flag. Show the official four-class and three-class macro-averages for both mAP50 and mAP50-95. Keep the holdout fixed and avoid model comparisons on D10 alone.

## 2026-12-18 — Phase 2 baseline

- **Model family and head.** YOLO26n pretrained weights, traditional NMS-compatible head. This matches the eventual ONNX preprocessing/decoding plan and permits an apples-to-apples small-model comparison. The official documentation recommends YOLO26 for current projects.
- **Checkpoint selection.** Validation three-class mAP50-95, fixed seed 42, 30-epoch budget, patience 8. Four-class and three-class results are both reported. Final test evaluation is guarded by checkpoint SHA-256 and DVC hash. D10 scarcity motivates the selection metric.
- **Training views and logging.** Copy source images and labels into ignored run-local views, with a separate test manifest created only after training. Use SQLite-backed local MLflow with manual callback logging; preserve configuration, data provenance and visual artifacts. The trade-off is extra local disk space, but the DVC snapshot remains clean.

## 2026-12-18 — Phase 3 preparation

- **Measured schedule.** The baseline validation curve improved late. Full one-epoch timing probes at 640 px, batch 16 and two Windows workers support an 80-epoch cap, patience 12, five runs at an estimated 11.33 GPU-hours. Use the same nano India seed 42 run as the size and country experiment anchor. Waiting for pre-launch plan review avoids spending the requested budget before the plan is seen.
- **Uncertainty.** Compute 1,000 image-level bootstrap draws from saved prediction-matching records, including empty images and all objects for each resampled image. Use paired draws for matched comparisons and treat overlap, paired intervals containing zero, and differences within observed two-seed spread as inconclusive. One run per size and route correlation remain limitations.
- **Selection isolation.** Defer every comparison test evaluation until a validation-only selection is recorded. A common checkpoint/data-hash ledger prevents repeat test inference; saving per-image matches in the same pass enables test bootstrap later without model inference.
- **D40 operating point.** Lower confidence can improve pothole recall at increased false-positive workload. The existing 640-trained model did not improve when inferred at 800 or 960, so retain 640 training and compare confidence points on validation. Human reviewers still face substantial false positives and missed objects.
- **Raw ONNX contract.** Preserve the Phase 2 traditional one-to-many head with nms=None raw ONNX export. CPU decoder uses class-wise NMS and inverse letterbox scaling. Confirmed 1×8×8400 output for the four-class 640 baseline; full FP32/INT8 parity belongs to Phase 4.

## 2026-12-19 — Phase 3 approved queue

- **Uncertainty and extra resolution experiment.** Primary intervals now resample similarity groups; retain image-level values. Small boxes account for 73 of 137 missed baseline D40 annotations at the F2 operating point, triggering the requested 960-pixel run after the timing probe. Same 80-epoch cap and patience; comparison remains validation-selected. The extra run increases estimated training to about 13.88 GPU-hours.
- **Detached execution.** Start a hidden PowerShell queue with separate log files and exclusive lock; checkpoint resume and completed-run skipping permit continuation after session interruption. Combined evaluation remains identical India-only; equal epoch budgets imply more combined minibatches and optimizer exposure. Measure CPU model-only and end-to-end latency separately.

## 2026-12-19 — Phase 3 final selection rule

- **Supersedes the overlap-based rule.** Choose by mean validation 3-class mAP50-95 across seeds. A model is meaningfully better only if (a) the paired cluster-bootstrap 95% CI of the difference excludes zero AND (b) the difference exceeds the observed seed spread. Overlapping individual CIs are reported for information but are not a criterion. When a more expensive model (more CPU time) is better, it must also win by at least 0.01 on validation 3-class mAP50-95. The prior preference for India-only on overlapping individual intervals selected scope-india-s43 even though both combined seeds improved. Use aligned resample draws averaged across each family, the largest observed within-family seed range as the spread, and the highest validation checkpoint from the winning family. For single-seed sizes the spread is a proxy from the replicated nano runs, and the conclusion remains provisional. CPU cost ordering uses the existing benchmark.

- **Operating thresholds.** Use fixed-input FP32 serving validation predictions, all classes individually. Balanced maximizes F1; review maximizes F2 with a threshold no higher than balanced. F2 emphasizes recall for human verification. Apply the thresholds to saved test predictions once for descriptive reporting. D10 remains insufficient data, do not compare models on it.

- **Scope close-out.** Remove the optional phone-photo evaluation. Freeze the evaluated India target domain and existing country scopes. Additional countries, ensembles, test-time augmentation, hyperparameter search, class merging and further higher-resolution experiments are excluded. Retain the geography and smartphone domain-gap limitations.

## 2026-12-19 — Phase 4 deployment precision

- **Fixed raw ONNX and CPU parity.** Export 640 by 640, batch one, traditional raw graph; use the same torch-free OpenCV/ORT preprocessing, class-aware NMS and rescale for evaluation and serving. CPU PyTorch fixed-shape validation verifies the input-protocol effect. Raw parity on 12 images checks coordinates and scores. Dynamic input shapes would complicate calibration.
- **Static INT8.** Calibrate 128 seeded India train images using Conv QDQ, per-channel weights. Choose INT8 only if validation three-class mAP50-95 loss <=0.01, D40 AP50 loss <=0.03, and p50 end-to-end speedup >=1.1. The measured INT8 loss 0.0168 and speedup 0.52x fail the gate. Select FP32. The smaller INT8 file is retained locally for reproducibility; test values are descriptive.

## 2026-12-20 - Phase 5

- **CPU serving.** Load hash-pinned FP32 ONNX once using the shared torch-free detector. A request selects balanced/review or overrides class thresholds without mutating shared settings. Include provenance and actual thresholds in responses.
- **Input and privacy.** Bounded multipart, actual JPEG/PNG verification, decoded pixel limit, EXIF orientation/GPS fallback and explicit CORS origins. Uploads are discarded after the request. Persistent metadata and review state belong to Phase 6.
- **Severity.** Configurable class-specific normalized box area cutoffs are a transparent heuristic, with no physical-depth or severity supervision.

## 2026-12-20 - Phase 6

- **Retention and review.** SQLite logs metadata by default. Explicit local retention saves oriented PNGs under the original SHA-256 key, and export requires per-prediction retention plus a present file. The public demo forces retention and review writes off with a separate resettable SQLite store. Export skip counts preserve the review audit trail.
- **Drift.** Version the whole combined training distribution and country strata. The target alert uses the India stratum with a prespecified PSI threshold calibrated only on India validation. Pooled PSI is a composition diagnostic. Confidence reference uses frozen FP32 validation predictions by operating point. Require 100 images and report confidence drift as a proxy. The seeded synthetic test corruption demo exercises four corruption types at two strengths without accuracy inference or model tuning.

- **Public sandbox follow-up.** Public predictions are response-only, including coordinates. Shared reads and review writes are restricted to seeded synthetic rows, bounded by a seed cap and single-process rate limits. This avoids exposing visitor GPS in the unauthenticated map. Keep local metadata logging and opt-in retention. The 100-image drift false-alarm result is documented without tuning thresholds on test.

## 2026-12-20 - Phase 7

- **Dashboard contract.** Vite, React, TypeScript and Leaflet with generated FastAPI OpenAPI types. Relative API routes and local proxy permit a same-origin static deployment. Use original-file EXIF GPS extraction and normalized boxes to preserve orientation and coordinate alignment.
- **Public map.** Synthetic-only map markers show explicit DEMO DATA labels. Unauthenticated visitors can review seed rows under capped, rate-limited sandbox rules, while their own uploads remain request-local. The frontend shows effective review and retention policy from model-info.

## 2026-12-20 - Phase 8 preparation

- **LICENSE decision: Harshith approved AGPL-3.0 on 2026-12-20.** Ultralytics' current [licensing guidance](https://www.ultralytics.com/license) and [contributing guide](https://docs.ultralytics.com/help/contributing) state that the AGPL-3.0 route requires publishing the corresponding project source, including frontend, backend, scripts, configuration and applicable modified/fine-tuned models. A closed-source route requires their Enterprise agreement. The recommended free portfolio route is AGPL-3.0 with an explicit LICENSE, notices and corresponding source/weights availability, subject to dataset redistribution rights. ONNX export does not remove the model licensing issue. Approval received. Add the full AGPL-3.0 text, SPDX notices and README attribution. Publish corresponding source and applicable weights at the separately approved deployment stage. Dataset images remain excluded.
- **Model delivery.** Keep weights ignored in the main GitHub repository and supply the hash-pinned FP32 graph directly as a file in the deployment build context, from a separately published Hugging Face model/Space repository after license and redistribution approval. The selected 9,809,280-byte graph is under the 10 MB threshold documented for ordinary Space Git files ([Space sync](https://huggingface.co/docs/hub/en/spaces-github-actions)); larger uploads use Hub large-file storage. This avoids DVC cloud credentials and shipping the dataset. CI creates only a synthetic ONNX fixture locally. Hugging Face's [current Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview) says creating Docker compute Spaces requires a paid plan despite free CPU Basic hourly pricing. Deployment remains host-neutral and no paid hosting will be purchased.

- **Recalibrated drift alerts.** Choose 250-image windows, per-statistic validation 99th-percentile PSI thresholds, strict exceedance and two input statistics agreeing. Confidence uses one of two calibrated signals, with disjoint validation groups for confidence reference/calibration. Frozen before test evaluation. Clean test input alert rate is 0/200 and confidence rates are 4/200 balanced and 10/200 review. Noise sensitivity is limited for input statistics. Maintain both reference types and avoid accuracy claims from drift alone.

## 2026-12-21 - Phase 9 preparation

- **Free host and immutable model artifact.** Render Free has 512 MB RAM and 0.1 CPU, with cold starts and ephemeral disks. Docker accepts a public revision-pinned model URL and validates the SHA-256 during build/startup. Stage the corresponding selected checkpoint and ONNX graph separately from GitHub; publish with the AGPL model card and source link once account access is available. The Render Blueprint selects free Docker, manual deployments and `/health`.
- **Public resource limits.** A 20 MP upload nearly exhausted the simulated 512 MiB cap. Limit public uploads to 12 MP and one concurrent prediction before buffering; reduce public ORT threads to one. The constrained final smoke peaked at 319.73 MiB. Preserve local Python serving limits and the frozen evaluation protocol. Hosted latency remains unmeasured.
