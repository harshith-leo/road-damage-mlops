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
