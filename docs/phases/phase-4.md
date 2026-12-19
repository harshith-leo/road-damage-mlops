# Phase 4 ? CPU ONNX export and static INT8

## Plan

Export the validation-selected checkpoint to a fixed 1?3?640?640 raw ONNX graph (opset 17). The existing YOLO26 training used the traditional one-to-many head. The optional one-to-one head enables NMS-free exports; our raw graph requires confidence filtering, class-aware NMS and inverse letterbox scaling. Fixed shapes simplify CPU runtime memory planning and calibration. Dynamic axes would support varying resolution and batch sizes at additional complexity.

Reuse the existing NumPy/OpenCV/ONNX Runtime detector for parity, evaluation and serving. Verify raw numerical outputs and decoded detections against the PyTorch checkpoint on CPU validation examples. Use static QDQ INT8 (signed weights and activations), per-channel Conv weights and a deterministic sample of India TRAIN images for calibration. Calibration estimates activation ranges; an INT8 value represents an approximate real value via a scale and zero point. Some operators remain floating point. Thin cracks and tiny objects may suffer when rounding perturbs low confidence scores or coordinates.

Use validation to decide whether quantization is worthwhile. Evaluate each distinct final graph on the frozen India test set once and save per-image matches for offline analysis. Defer all latency measurements until the GPU training queue exits. Benchmark model-only and end-to-end inference with four fixed ORT threads, 10 warmups and 100 validation images. Keep graphs and dataset images local.

References: [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx), [head behavior](https://docs.ultralytics.com/guides/end2end-detection), [ORT quantization](https://onnxruntime.ai/docs/performance/quantization.html).

## CPU development during combined-small training

The interim `scope-combined-s43` checkpoint passed CPU FP32 parity on 12 validation images. Maximum raw score error was 4.08e-06; maximum box error above the parity threshold was 0.0011 pixels. 16 decoded detections matched. Static QDQ calibration used 128 India training images. FP32 graph size was 9809280 bytes and INT8 graph size was 3014076 bytes. See [saved preparation](../../reports/phase4/nano_development.json). No latency measurements were performed.

## Final export and evaluation

Final selected checkpoint: `scope-combined-s43`. FP32 CPU parity passed 12 validation images with maximum score error 4.08e-06 and maximum above-threshold raw box error 0.0011 px. Calibration used 128 India train images.

Recommended deployment precision: **fp32**. The validation-based decision is recorded in [variant selection](../../reports/phase4/variant_selection.json). See [FP32/INT8 results](../../reports/phase4/onnx_comparison.md) for per-class AP, both macro averages, both bootstrap intervals, paired differences and model-only/end-to-end latency.

## Commands

```powershell
.\.venv\Scripts\python.exe -m src.inference.export --checkpoint runs/phase3/scope-combined-s43/weights/best.pt --output runs/phase4/nano-development
.\scripts\finalize_phase4.ps1 -QueuePid 30940
.\.venv\Scripts\python.exe -m pytest -q
```

## Interview questions

1. Why ONNX? It serializes the computation graph so ONNX Runtime can execute portable CPU inference without importing PyTorch.
2. Why letterbox? Scaling a 600×300 image to 640×320 and padding vertically preserves its aspect ratio. Undo padding and divide by the gain to recover original-pixel boxes.
3. Why external NMS? The chosen one-to-many head emits overlapping candidate boxes and class scores. Class-aware NMS suppresses lower-scoring duplicates with high IoU.
4. How does static INT8 work? Calibration estimates activation ranges on training images. Scale and zero point map floats to an 8-bit integer range; QDQ nodes represent the conversion and ORT can use quantized kernels for supported operations.
5. Why use validation for the precision choice? It protects the frozen test estimate from precision and threshold tuning. Test records can be summarized afterward without new inference.
6. Why measure both latency types? Graph timing measures numerical execution, while end-to-end timing captures resizing, normalization, decoding and NMS that a deployed service also performs.

### Fixed-input diagnostic

The Phase 3 PyTorch standalone validator uses rectangular batching and half-stride padding. The chosen model scored 0.1584 validation three-class mAP50-95 under that protocol; fixed 640 ONNX FP32 scored 0.1454. Run `.\.venv\Scripts\python.exe -m src.evaluation.torch_fixed_validation` on CPU validation with `rect=False` to isolate the difference. Its score is 0.1452, within 0.0002 of ORT. Raw CPU parity also passed 12 images. The first CPU validation attempt encountered a Windows sandbox pipe-access denial while refreshing the label cache; the same CPU-only command succeeded with approved pipe access. Test records were untouched by this diagnostic.

Static INT8 lost 0.0168 on validation three-class mAP50-95 (paired cluster CI for INT8 minus FP32 [-0.0292, -0.0070]), and lowered both crack classes' AP50. The smaller graph (3.01 MB versus 9.81 MB) was slower on this CPU, with end-to-end p50 54.36 ms versus 28.00 ms. Quantization can save memory without improving latency on every runtime/hardware combination; the measured CPU result supports FP32. The exact kernel-level cause was not profiled. Deployment graph: `models/road_damage.onnx` (local, ignored).

Final verification: 28 pytest tests passed. A separate CPU process loaded the selected ONNX graph, checked its SHA-256 against the preparation artifact, and exercised both configured operating points without importing torch. Both GPU training and CPU finalization processes have exited. No dataset images or model weights are tracked by Git.

## Pre-Phase 5 follow-up (2026-12-20)

1. **Accuracy gap.** Phase 3 uses Ultralytics standalone validation (`rect=True`, half-stride padding), so nominal 640 square India images actually enter a 672-square batch tensor. Serving uses fixed 640 letterbox. The saved CPU `rect=False` validation gives 0.1452 three-class mAP50-95, within 0.0002 of ONNX 0.1454, versus 0.1584 with the Phase 3 validator. This explains nearly all of the validation gap. The test gap (0.1909 versus 0.1999) is consistent with the same protocol difference; no repeat test inference was performed. Both use confidence floor 0.001, IoU 0.7, max 300 detections and multi-label class-aware NMS. Ultralytics uses its NMS implementation with a 30,000-candidate pre-cap; serving uses OpenCV per-class NMS and a global score cap after suppression. Saved records reach 300 detections on 0/1 images (PyTorch val/test) and 2/2 (ONNX val/test), so cap saturation is uncommon. Tie ordering, floating-point rounding, suppression and rescaling can account for residual differences; their separate effects were not isolated.
2. **Five serial CPU repeats.** No Python training/service processes were running and the GPU was idle before the repeats. The same local FP32 graph, fixed 640 input, four ORT threads, ten warmups and 100 validation images were used each time. Median of run p50/p95 with min-max spread (ms): model-only p50 23.34 [22.98, 24.03], p95 32.43 [29.63, 37.43]; end-to-end p50 28.27 [27.66, 30.89], p95 39.45 [36.10, 44.22]. See [repeat measurements](../../reports/phase4/fp32_repeat_benchmark.json). The earlier Phase 3 p50 15.94 ms and Phase 4 21.18 ms are slower/faster observations from separate sessions. Both use the same raw architecture, shape and thread count; the Phase 3 benchmark confidence 0.10 versus Phase 4 0.001 affects end-to-end NMS workload, but model-only timing excludes that processing. Laptop clock, thermal state and OS scheduling can vary across sessions; these were not controlled or profiled historically, so the exact source of the model-only timing difference is unknown. The current local graph and current checkpoint-side export have identical SHA-256; the historical export hash was not recorded.
3. **Parity tolerance.** Absolute tolerance 1e-4 for all raw class scores and decoded confidence/class columns, 0.05 input pixels for raw box coordinates at confidence >=0.1, and 0.05 original-image pixels for decoded boxes; decoded arrays must have equal shape and use relative tolerance zero. The observed maximum raw score and relevant box errors were 4.08e-6 and 0.00110 pixels across 12 validation images; 16 decoded detections matched.
