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

## Concepts to understand

### Object detection and transfer learning

An image classifier emits one label for an image; a detector must identify individual objects and their locations. YOLO processes the image features once and predicts bounding boxes and class scores across feature-map locations. A backbone extracts visual patterns, a neck combines different spatial resolutions, and a detection head predicts class scores and box coordinates. Fine-tuning COCO-pretrained weights transfers low-level edges, textures and object features while adapting the head to four road-damage classes. The head is configured for traditional NMS-compatible outputs, as required by our future ONNX decoder.

During training, the optimizer adjusts weights to lower box localization and classification losses. The YOLO26 run reports box, classification and L1 regression losses. Loss is useful for diagnosing optimization, while validation AP measures detection performance on held-out examples. AMP performs suitable computations at lower precision, saving GPU memory and often improving throughput; sensitive operations retain higher precision.

### Intersection over Union (IoU)

IoU measures the area of overlap divided by the area covered by either box. Example: a 10 × 10 predicted box shifted 2 pixels horizontally from an equally sized true box has intersection 80 and union 120, so IoU is 0.667. That detection meets a 0.50 localization threshold but misses 0.75. Thin cracks can suffer a large IoU drop after a small pixel shift.

### Precision, recall and confidence

Match each predicted box to at most one same-class ground-truth box using the IoU requirement. Suppose 10 potholes are present and the detector produces 8 pothole predictions, of which 6 are correct. There are 6 true positives, 2 false positives, and 4 false negatives. Precision = 6/8 = 0.75; recall = 6/10 = 0.60. Raising the confidence threshold usually removes weak predictions, potentially improving precision but losing recall.

Ultralytics reports precision/recall at the confidence level maximizing smoothed mean F1 on the evaluated split, with IoU 0.50 matching. The low validation confidence floor (0.001) preserves the precision-recall curve; it is not a deployment confidence threshold. The test precision/recall operating point is a descriptive metric, never used to tune the deployed confidence. Future operating thresholds must be chosen using validation only.

### AP, mAP50 and mAP50-95

Average precision summarizes the precision-recall curve as the confidence threshold varies. Ranking correct detections ahead of incorrect ones generally raises AP. AP50 uses a 0.50 IoU requirement and AP50-95 averages AP across ten localization thresholds, 0.50 through 0.95 in increments of 0.05. mAP averages AP across classes. A detector can have strong mAP50 and much lower mAP50-95 if it recognizes damage but its boxes fit poorly.

For illustration, if AP50 for D00/D10/D20/D40 is 0.4/0.0/0.6/0.8, four-class mAP50 is 0.45 and the three-class mean is 0.60. We report both because D10 has too few India examples for reliable comparisons. Precision and recall are also reported per class at the defined operating point. The D10 flag always accompanies its ground-truth count.

### Non-maximum suppression (NMS)

A detector may emit overlapping predictions for the same pothole. Sort same-class boxes by confidence, keep the highest-confidence box, then suppress lower-confidence boxes whose overlap with it exceeds the NMS IoU threshold. Example: two predictions for one pothole have confidences 0.9 and 0.7 and mutual IoU 0.8. With NMS IoU 0.7, keep the 0.9 detection. This NMS setting controls overlaps between predictions; the IoU used to score against ground truth is a separate quantity.

### Checkpoints, test isolation and MLflow

The validation three-class mAP50-95 controls best.pt and early stopping; the custom trainer records the best fitness and passes it to Ultralytics' existing checkpoint and stopping machinery. We selected the metric before any learning. Test data is omitted from the training YAML and copied into an evaluation view only after the best checkpoint is fixed. A ledger keyed by checkpoint SHA-256 and dataset hash prevents accidental repeat test evaluation. The evaluation does not change weights.

MLflow is the experiment record, not the training engine. Parameters and immutable data provenance identify a run; a per-epoch callback writes validation metrics and training losses; final metrics are logged separately. Artifacts contain configs, curves, confusion matrices, prediction visualizations and local weights. The actual DVC directory remains untouched by Ultralytics because caches are in an ignored run-local view.

Further reading: [Ultralytics detection metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics), [validation settings](https://docs.ultralytics.com/modes/val), [custom trainer](https://docs.ultralytics.com/guides/custom-trainer).

## Smoke run

```powershell
.\.venv\Scripts\python.exe -m src.training.train --mode smoke --name smoke
.\.venv\Scripts\python.exe -m src.training.train --mode smoke --name smoke-retry
```

The first smoke run failed during Ultralytics dataset scanning because the sandbox denied creation of a Windows named pipe used by its thread pool. The second ran outside that sandbox with the same recipe, CUDA and AMP. No package installation or torch change was necessary. A restricted-network attempt to fetch the pretrained checkpoint hit the sandbox proxy; the official download succeeded using an authorized network call.

Smoke run 11d675f310794d64b21506c2bd159067 completed two epochs on 128 train and 64 validation images, batch 16, 640 px. The log reports 2.78 GB GPU memory in epoch 2. The metrics were tiny (see [smoke validation metrics](../../reports/phase2/smoke_val_metrics.json)), as expected with very few optimizer steps and a freshly adapted detection head. The smoke is a correctness check, not model-quality evidence. Test was not evaluated. The MLflow metric history contains both epochs. [Smoke provenance](../../reports/phase2/smoke_provenance.json) and [epoch metrics](../../reports/phase2/smoke_epochs.csv) are saved.

For the eight residual pHash candidates reviewed before training, see [residual pair review](../../reports/residual_test_pairs.md). All remain in the frozen test set, with no model output or test labels used to decide.

## Interview questions

1. Why fine-tune the nano variant? It initializes useful visual features from large-scale pretraining and is small enough for local training and future CPU serving. A controlled comparison with small will measure whether added compute improves accuracy on the same holdout.
2. How are correct detections counted? Each prediction can match one ground-truth box of the same class at a given IoU threshold. Unmatched predictions are false positives and unmatched ground truths are false negatives.
3. Why report mAP50 and mAP50-95? The first tests reasonably loose localization and the second measures precision across increasingly demanding box-overlap thresholds. Their difference tells us about box fitting difficulty.
4. Why use validation three-class mAP50-95 for stopping? It tracks meaningful localization quality on held-out examples without allowing the extremely sparse D10 AP to dominate selection. The official all-class mean remains reported.
5. Why is the test set evaluated once? Repeatedly selecting settings based on test scores turns it into another validation set and biases measured performance. We freeze the checkpoint before creating the test manifest, and preserve the result for comparison.
6. How can the experiment be reproduced? The local MLflow run records the Git commit, DVC dataset hash and tag, frozen and actual class counts, training parameters, per-epoch metrics and saved checkpoint. The same config and dataset view can reproduce the procedure, subject to numerical and runtime variation.

## Full baseline results

The full run completed the planned 30 epochs with 640 × 640 input, batch size 16, seed 42, AdamW, AMP, and workers=0. Ultralytics reported 0.940 hours of training, roughly 56 minutes. Checkpoint selection was entirely validation-based. Epoch 29 achieved the highest three-class validation mAP50-95 (0.122392) and its best.pt was selected; the final validation pass on the saved checkpoint gave 0.122440, a small numerical difference. The final test pass ran once after selection.

```powershell
.\.venv\Scripts\python.exe -m src.training.train --mode full --name baseline
# Resume an interrupted training run using its last.pt, preserving its MLflow run.
.\.venv\Scripts\python.exe -m src.training.train --mode full --name baseline --resume
# Optional local MLflow UI
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

| Split | mAP50 (4) | mAP50-95 (4) | mAP50 (3) | mAP50-95 (3) | Precision (4) | Recall (4) |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.2345 | 0.0922 | 0.3105 | 0.1224 | 0.2661 | 0.2786 |
| Test | 0.3246 | 0.1463 | 0.4257 | 0.1920 | 0.4142 | 0.3038 |

Four-class includes D00/D10/D20/D40. Three-class averages D00/D20/D40 AP values from the same evaluation. The exact per-class metrics are below.

| Class | Val instances | Val P | Val R | Val AP50 | Val AP50-95 | Test instances | Test P | Test R | Test AP50 | Test AP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D00 | 228 | 0.2948 | 0.2193 | 0.1924 | 0.0715 | 173 | 0.4221 | 0.2370 | 0.2335 | 0.1016 |
| D10 | 8 | 0.0000 | 0.0000 | 0.0065 | 0.0015 | 9 | 0.0000 | 0.0000 | 0.0212 | 0.0092 |
| D20 | 262 | 0.4197 | 0.5649 | 0.4611 | 0.1892 | 275 | 0.6822 | 0.6727 | 0.6915 | 0.3432 |
| D40 | 306 | 0.3500 | 0.3301 | 0.2781 | 0.1066 | 239 | 0.5524 | 0.3054 | 0.3522 | 0.1310 |

D10 (68 India instances in total; 8 val, 9 test): **insufficient data, do not compare models on it**. At the reported mean-F1 operating point, D10 recall is zero. AP integrates performance over confidence levels, so its small nonzero AP is compatible with zero recall at that operating point.

The baseline is weak for operational road inspection: test pothole recall is only 0.3054 and the stricter localization AP is low. D20 is comparatively easier to detect; the gap between mAP50 and mAP50-95 indicates imprecise localization. The grouped validation and test sets have different scenes and class mixes, so the higher test numbers do not establish broad generalization. One run cannot establish the variance of model performance. Phase 3 can use this measured baseline for controlled model/data comparisons. It should not be presented as reliable infrastructure inspection or as comparable to the competition leaderboard.

The confusion matrices and prediction visualizations were inspected locally. Some validation images show overlapping pothole predictions on cracks and broad D20 predictions on textured road areas. Both validation and test confusion matrices include a background row (missed ground truths) and column (unmatched detections). These are computed under the validation confidence/NMS settings and differ from the table's F1-selected precision and recall. No additional test inference was performed.

## Artifacts and verification

- [Epoch history](../../reports/phase2/baseline_epochs.csv)
- [Final validation metrics](../../reports/phase2/baseline_val_metrics.json)
- [Final test metrics](../../reports/phase2/baseline_test_metrics.json)
- [Provenance and counts](../../reports/phase2/baseline_provenance.json)
- [Run verification](../../reports/phase2/baseline_verification.json) confirms MLflow run a3b6658e9a164a82a6ec17b9c646bb27 FINISHED, 30 epoch entries, selected epoch 29 and exactly one final test metric entry.
- Local checkpoint: runs/phase2/baseline/weights/best.pt, SHA-256 3f084a12a430e61c87fd481190bdffa15ee36d97f28c61739c69932f87d85ede. Periodic epoch25.pt was inspected and retains an optimizer state. During an interrupted run, last.pt retains training state. Completed best.pt and last.pt have their optimizer stripped by Ultralytics.
- The fused detector summary reports 2,390,464 parameters and 5.4 GFLOPs.
- Confusion matrices, PR/F1 curves and prediction batches are saved locally in runs/phase2/baseline and its test subfolder; separate directories were logged to MLflow. Dataset images, model weights, and MLflow storage are excluded from Git.
- The source DVC pointer remains 5b4e500eb9090b06485eae772b570d81.dir at tag phase-1-leakage-checked. Both smoke and full MLflow runs include all frozen train/validation/test per-class counts, actual train/validation counts, data version and code commit. The pretrained checksum and dependency versions were logged.
- During verification, configuration and dataset YAML filenames were found to collide in MLflow's artifact root. Original config artifacts were backfilled under config/ and dataset manifests under dataset/. Validation and test visualizations were backfilled under separate artifact directories. The logger was corrected for future runs, without changing the completed training recipe or re-running the test.
- Pytest passed with 18 tests, including a test that the training view does not require or read test files.

The baseline was trained using implementation commit 4d1137043c3ec0deab31f156c0b12b05ae7dd80e. Follow-up logging changes preserve original artifacts and improve future runs; they do not alter this run's metrics.
