# Phase 4 — FP32 versus static INT8 ONNX

Selected checkpoint: scope-combined-s43. Recommended serving precision: **fp32**.
The precision decision uses India validation and CPU latency. The frozen India test metrics are descriptive and each graph was evaluated once.
Prefer INT8 when validation 3-class mAP50-95 loss <= 0.01, D40 AP50 loss <= 0.03, and end-to-end p50 speedup >= 1.1; otherwise FP32.

## Validation and test metrics

### val

| Precision | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |
|---|---:|---:|---:|---:|
| fp32 | 0.2703 | 0.1098 | 0.3535 [0.3119, 0.3920]; [0.3251, 0.3954] | 0.1454 [0.1287, 0.1695]; [0.1321, 0.1672] |
| int8 | 0.2350 | 0.0971 | 0.3110 [0.2718, 0.3488]; [0.2829, 0.3510] | 0.1286 [0.1094, 0.1492]; [0.1148, 0.1500] |

| Precision | Class | Instances | AP50 | AP50-95 |
|---|---|---:|---:|---:|
| fp32 | D00 | 228 | 0.2209 | 0.0804 |
| fp32 | D10 (insufficient data, do not compare models on it) | 8 | 0.0205 | 0.0028 |
| fp32 | D20 | 262 | 0.4994 | 0.2193 |
| fp32 | D40 | 306 | 0.3403 | 0.1365 |
| int8 | D00 | 228 | 0.1734 | 0.0671 |
| int8 | D10 (insufficient data, do not compare models on it) | 8 | 0.0071 | 0.0027 |
| int8 | D20 | 262 | 0.4409 | 0.1924 |
| int8 | D40 | 306 | 0.3187 | 0.1263 |

- INT8 minus FP32 map50_3: -0.0425, paired cluster 95% CI [-0.0590, -0.0238], image CI [-0.0601, -0.0249].
- INT8 minus FP32 map50_95_3: -0.0168, paired cluster 95% CI [-0.0292, -0.0070], image CI [-0.0247, -0.0099].

### test

| Precision | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |
|---|---:|---:|---:|---:|
| fp32 | 0.3262 | 0.1461 | 0.4205 [0.3713, 0.4637]; [0.3838, 0.4594] | 0.1909 [0.1584, 0.2170]; [0.1724, 0.2127] |
| int8 | 0.2973 | 0.1327 | 0.3816 [0.3203, 0.4288]; [0.3464, 0.4226] | 0.1728 [0.1351, 0.2017]; [0.1550, 0.1940] |

| Precision | Class | Instances | AP50 | AP50-95 |
|---|---|---:|---:|---:|
| fp32 | D00 | 173 | 0.2557 | 0.1169 |
| fp32 | D10 (insufficient data, do not compare models on it) | 9 | 0.0430 | 0.0118 |
| fp32 | D20 | 275 | 0.6456 | 0.3120 |
| fp32 | D40 | 239 | 0.3602 | 0.1437 |
| int8 | D00 | 173 | 0.2231 | 0.1011 |
| int8 | D10 (insufficient data, do not compare models on it) | 9 | 0.0442 | 0.0124 |
| int8 | D20 | 275 | 0.6021 | 0.2924 |
| int8 | D40 | 239 | 0.3196 | 0.1251 |

- INT8 minus FP32 map50_3: -0.0389, paired cluster 95% CI [-0.0637, -0.0231], image CI [-0.0541, -0.0233].
- INT8 minus FP32 map50_95_3: -0.0180, paired cluster 95% CI [-0.0304, -0.0095], image CI [-0.0264, -0.0102].

## CPU latency and size

| Precision | Bytes | Model p50 ms | Model p95 ms | End-to-end p50 ms | End-to-end p95 ms |
|---|---:|---:|---:|---:|---:|
| fp32 | 9,809,280 | 21.18 | 31.37 | 28.00 | 36.19 |
| int8 | 3,014,076 | 49.31 | 61.63 | 54.36 | 64.75 |

CPU Intel(R) Core(TM) i7-14650HX; 4 ORT intra-op threads, 10 warmups, 100 measured validation images, confidence floor 0.001. Model-only uses preloaded tensors. End-to-end includes preprocessing, inference, NMS and rescaling and excludes disk reads.

Validation INT8 three-class mAP50-95 loss +0.0168; D40 AP50 loss +0.0216; end-to-end p50 speedup 0.52x.

The same torch-free detector decodes both graphs. Static QDQ quantizes Conv weights and activations using training calibration; other operations can remain floating point. Similarity-group intervals are primary; image-level intervals are retained for context.

## Fixed-input parity diagnostic

The Phase 3 standalone Ultralytics validator used its default rectangular batching (`rect=True`) with stride padding. All India validation images are 720 by 720, and the validator adds a half-stride before rounding its batch shape (672 by 672 for nominal 640). Deployment uses fixed 640 by 640 letterboxing. A validation-only CPU PyTorch pass with `rect=False` isolates the input/protocol change. The same-shape PyTorch and ORT metrics are very close; the original Phase 3 validation metric is higher because the evaluation input and postprocessing differ. The deployment scores are the serving metrics. No additional test inference was performed for the PyTorch diagnostic.

| Validation protocol | mAP50 (4) | mAP50-95 (4) | mAP50 (3) | mAP50-95 (3) |
|---|---:|---:|---:|---:|
| Phase 3 PyTorch validator | 0.2858 | 0.1198 | 0.3740 | 0.1584 |
| CPU PyTorch fixed 640 | 0.2699 | 0.1096 | 0.3530 | 0.1452 |
| ORT FP32 fixed 640 | 0.2703 | 0.1098 | 0.3535 | 0.1454 |

Source: [fixed CPU validation](torch_fixed640_validation.json), [Phase 3 records](../phase3/model_results.json), [ONNX metrics](metrics.json).
