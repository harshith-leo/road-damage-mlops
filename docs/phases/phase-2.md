# Phase 2 — Baseline training

## Plan

Fine-tune the currently recommended Ultralytics YOLO26 nano detection model on the fixed India dataset. The official model guide recommends yolo26n.pt as the starting point for new detection work ([docs](https://docs.ultralytics.com/models/yolo26)). Nano is appropriate for limited GPU memory and eventual CPU deployment; small is reserved for the controlled comparison in Phase 3.

Use seed 42, 640 px images, mixed precision and a conservative fixed batch size. Run a short smoke training job on a seeded subset of training and validation only. The full run uses every India training image and the India validation set to select the best checkpoint and stop early. Test labels are accessed only for the fixed final evaluation, after training and checkpoint selection. Pre-training class counts are provenance, not performance feedback.

Manually log parameters, per-epoch validation metrics, final split-specific and per-class metrics, code commit, dataset tag and DVC hash, dataset class counts, and artifacts to local MLflow. Save resumable checkpoints locally. Log the explicit four-class and three-class mAP averages, and flag D10 as insufficient data, do not compare models on it.

Alternatives: training from scratch costs more compute and loses transferable visual features; a larger model could exceed laptop VRAM and increases CPU inference cost; random train/val/test reshuffling would invalidate the carefully audited holdout. Keep the same model family and recipe for subsequent comparisons.

Pitfalls: rare D10 support, imbalanced splits, thin boxes, Windows DataLoader spawn, GPU memory pressure, nondeterminism, accidental test-set use, model download failures, and confusing aggregate precision/recall with AP. YOLO26 supports end-to-end prediction and a traditional NMS-capable head; decide which output to evaluate and export consistently before training.

- **Baseline model.** Use Ultralytics YOLO26n (currently recommended for new detection projects), with the non-end-to-end detection head configured at model construction. This provides traditional NMS-compatible outputs for the eventual ONNX pipeline. Use the same head for validation and test.
- **Model selection.** Use validation three-class mAP50-95 as fitness for checkpoint selection and early stopping, because D10 support is too low. Record both aggregate metrics and every per-class value. The test set is evaluated once only after the checkpoint is fixed.
- **Dataset views.** Copy selected images/labels into ignored run-local views before training, avoiding Ultralytics cache files or repairs in the immutable DVC snapshot. Smoke uses train and validation subsets only. The test manifest is created only after final checkpoint selection.
