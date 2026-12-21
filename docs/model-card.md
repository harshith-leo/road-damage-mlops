---
license: agpl-3.0
pipeline_tag: object-detection
tags:
- yolo
- onnx
- road-damage
---
# Road damage detection — YOLO26n combined FP32

This research and portfolio model detects D00 longitudinal cracks, D10 transverse cracks, D20 alligator cracks and D40 potholes. It was trained on RDD2022 India, Japan and Czech (seed 43), selected using India validation and evaluated on a frozen India holdout. Source, training and build instructions: https://github.com/harshith-leo/road-damage-mlops (AGPL-3.0-only).

The ONNX graph takes a fixed float32 RGB batch of shape `[1,3,640,640]`. It emits raw one-to-many predictions; the repository's `src/inference/onnx_detector.py` implements letterbox, decoding, class-aware NMS and coordinate rescaling. `best.pt` is the matching Ultralytics checkpoint. See `model.yaml` for artifact hashes and dataset/MLflow identity. The model repository contains no dataset images.

| Split | mAP50 (4) | mAP50-95 (4) | mAP50 (3) | mAP50-95 (3) |
|---|---:|---:|---:|---:|
| India validation | 0.2703 | 0.1098 | 0.3535 | 0.1454 |
| India held-out test | 0.3262 | 0.1461 | 0.4205 | 0.1909 |

D10 has 8 validation and 9 test instances: insufficient data, do not compare models on it. The three-class average covers D00/D20/D40. Source: [FP32 evaluation](https://github.com/harshith-leo/road-damage-mlops/blob/main/reports/phase4/metrics.json). The model can miss damaged areas and produce false alarms. India data comes from Delhi, Gurugram and Haryana; real phone photos were not evaluated. Severity is a heuristic and the model is unsuitable for safety-critical inspection.

Dataset citation: Arya et al. (2024), *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal, [doi:10.1002/gdj3.260](https://doi.org/10.1002/gdj3.260). Dataset distribution has separate licensing considerations.
