# Phase 4 ? CPU ONNX export and static INT8

## Plan

Export the validation-selected checkpoint to a fixed 1?3?640?640 raw ONNX graph (opset 17). The existing YOLO26 training used the traditional one-to-many head. The optional one-to-one head enables NMS-free exports; our raw graph requires confidence filtering, class-aware NMS and inverse letterbox scaling. Fixed shapes simplify CPU runtime memory planning and calibration. Dynamic axes would support varying resolution and batch sizes at additional complexity.

Reuse the existing NumPy/OpenCV/ONNX Runtime detector for parity, evaluation and serving. Verify raw numerical outputs and decoded detections against the PyTorch checkpoint on CPU validation examples. Use static QDQ INT8 (signed weights and activations), per-channel Conv weights and a deterministic sample of India TRAIN images for calibration. Calibration estimates activation ranges; an INT8 value represents an approximate real value via a scale and zero point. Some operators remain floating point. Thin cracks and tiny objects may suffer when rounding perturbs low confidence scores or coordinates.

Use validation to decide whether quantization is worthwhile. Evaluate each distinct final graph on the frozen India test set once and save per-image matches for offline analysis. Defer all latency measurements until the GPU training queue exits. Benchmark model-only and end-to-end inference with four fixed ORT threads, 10 warmups and 100 validation images. Keep graphs and dataset images local.

References: [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx), [head behavior](https://docs.ultralytics.com/guides/end2end-detection), [ORT quantization](https://onnxruntime.ai/docs/performance/quantization.html).

## CPU development during combined-small training

The interim `scope-combined-s43` checkpoint passed CPU FP32 parity on 12 validation images. Maximum raw score error was 4.08e-06; maximum box error above the parity threshold was 0.0011 pixels. 16 decoded detections matched. Static QDQ calibration used 128 India training images. FP32 graph size was 9809280 bytes and INT8 graph size was 3014076 bytes. See [saved preparation](../../reports/phase4/nano_development.json). No latency measurements were performed.
