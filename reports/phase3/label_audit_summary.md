# Limited validation label audit

Chosen `scope-combined-s43` FP32 ONNX, India validation only. Random seed 42 sampled unmatched predictions at confidence >= 0.5 and IoU 0.50. Where fewer than the requested detections were available, all were included. Red is the sampled prediction, green the existing annotations. The local contact sheets and sample coordinates are in `reports/label_audit/`, ignored by Git.

| Class | Requested | Available | Reviewed | Plausibly unlabeled (rough estimate) |
|---|---:|---:|---:|---:|
| D40 | 40 | 12 | 12 | 2 |
| D00 | 20 | 5 | 5 | 2 |
| D20 | 20 | 23 | 20 | 1 |

**Non-authoritative visual estimate:** about 5 out of 37 reviewed detections plausibly show unannotated damage. D40 #5 and #6 appear to cover damaged or patched pavement; their pothole classification is uncertain, and #9 is ambiguous. D00 #1 and #2 appear to show visible longitudinal cracking outside existing boxes, while #5 could be a seam. D20 #15 appears to show a network of cracks outside annotations; #13 is too dark to assess confidently. Several pothole boxes (#1, #2, #3, #4, #7, #10, #11, #12) overlap existing annotation boxes; many D20 samples also overlap or span multiple annotated regions. Such detections may be false positives because of localization, duplicate matching, or class ambiguity rather than missing annotations. D40 #8 covers roadside vegetation.

The audit is a small, confidence-selected sample of model errors. The estimates are subjective and do not establish label correctness or a dataset-wide missing-label rate. No labels, split membership or metrics were changed. The requested counts for D40 and D00 could not be reached at the specified threshold.
