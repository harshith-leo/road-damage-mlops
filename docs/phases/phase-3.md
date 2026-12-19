# Phase 3 — Model-size and country-scope comparison

## Plan before training

Compare YOLO26 nano with small on the fixed India holdout, and compare India-only with India+Japan+Czech using nano for two matched seeds. The India validation split controls model/checkpoint selection, early stopping and operating-point analysis. The final test inference for each checkpoint is executed once and recorded. The previous baseline test record is reused; its per-image predictions were not saved, so its bootstrap intervals cannot be recovered without prohibited repeat inference.

Baseline improvement continued late in the 30-epoch run (see reports/phase2/baseline_epochs.csv). A longer schedule is desirable, but combined training includes substantially more images. First measure full one-epoch throughput with the same input size and batch where possible, using a dedicated timing-only run with validation and no test inference. Compare against the previous baseline timing. Show the proposed schedule and budget before starting comparison training.

Use image-level bootstrap intervals by sampling complete images, including negatives, with replacement and recomputing class AP from pooled detections. Use identical draws across models on the same split so paired differences can be estimated. This quantifies image sampling variation conditional on trained weights; two matched seeds give a separate check on training variation. Correlated road scenes mean image-level intervals can be optimistic.

Analyze D40 errors using validation only. Save per-image detections and matched ground truth, area-stratified recall, false positives/negatives, confusion and PR curves. Assess inference at 640, 800 and 960 pixels, and confidence operating points using validation; preserve the comparison training resolution and test procedure. Examples and dataset imagery remain local.

Alternatives: a medium model would increase runtime, so keep nano/small. A random holdout would break the audited split. Test-set-driven model or threshold selection is invalid. A conventional detection head is retained from Phase 2 for consistent comparison and external NMS in the torch-free ONNX pipeline. The installed exporter and graph layout will be verified before assuming the output contract.

Pitfalls: Windows data loader multiprocessing, GPU RAM, timing overhead, differing country sample counts, rare D10, bootstrap computational cost, dataset domain gaps and duplicated test evaluation. Record actual per-country training and India validation/test counts in MLflow. Save artifacts locally, commit only aggregate evidence and code.

## Measured plan (pre-launch)

The one-epoch probes included the full validation split, with two DataLoader workers at batch 16 and 640 pixels. The measured timing and exact configs are saved in [timing.json](../../reports/phase3/timing.json). No test evaluation occurred. The draft training code was uncommitted during these measurement runs, which is explicitly recorded separately from the final comparison provenance.

| Setup | Seconds per epoch | Seeds/runs | 80-epoch maximum GPU-hours |
|---|---:|---|---:|
| Nano, India | 63.577 | 42, 43 | 2.826 |
| Small, India | 94.187 | 42 | 2.093 |
| Nano, combined | 144.284 | 42, 43 | 6.413 |
| Total | | 5 | 11.331 |

The measured training budget is about 11.33 GPU-hours plus 0.084 hours for the probes, and the final validation/test passes and resolution checks. The cap is 80 epochs with patience 12 and the same optimizer, input size and batch as Phase 2, using two workers for throughput. Early stopping may reduce runtime. Timing is an estimate sensitive to laptop thermals and competing activity. Matching the same budget allows the India nano seed 42 run to serve both comparisons. The [plan](../../configs/phase3_plan.yaml) and per-run configs are ready. Full training is awaiting the announced plan review.

## Validation-only error analysis and bootstrap proof

The [baseline validation analysis](../../reports/phase3/d40_validation_analysis.md) was completed at 640, 800 and 960 inputs. It confirms that increasing inference size with the same trained checkpoint does not improve D40 recall. At 640, lowering confidence from 0.25 to 0.05 raises recall from 24.8% to 55.2% while adding substantial review workload. The validation F2 grid optimum is about 0.0515 (169 true positives, 737 false positives, 137 false negatives). This is a recall-favouring example, not a final deployment threshold. The final model must be calibrated on validation alone.

The image-level bootstrap resamples whole images because multiple boxes and background predictions within an image are related. For example, resampling a pothole image twice repeats all its predictions and labels twice; sampling an empty road also carries its false positives. The AP calculation is repeated on each resampled pool. At 640 the original Phase 2 model's three-class validation mAP50-95 is 0.1228, with percentile 95% CI [0.1099, 0.1412], using 1,000 draws. Pairwise bootstrap differences use the same seeded image draws. These intervals do not capture training seed variance or guarantee road-route independence; the two-seed data experiment gives an additional noise check. The original Phase 2 test CI is unavailable because per-image match data was not saved and the test must not be evaluated again.

## YOLO26 head and ONNX benchmark

The trained Phase 2 checkpoint has end2end=False, a traditional one-to-many detection head. It is not the YOLO26 optional NMS-free one-to-one head. The installed Ultralytics 8.4.228 exporter uses nms=None for raw predictions; a boolean False can request the NMS-free head in current YOLO26 documentation and is therefore avoided for this checkpoint. The exported FP32 graph was tested at fixed 1 × 3 × 640 × 640 input with output shape 1 × 8 × 8400. The eight channels encode four center-format box coordinates followed by four class scores. Phase 4 can reuse the CPU-only letterbox, decoding, class-wise NMS and inverse scaling in src/inference/onnx_detector.py. No torch is imported in that inference module. Export and training still use PyTorch.

The [baseline CPU benchmark](../../reports/phase3/baseline_cpu_benchmark.json) used an Intel Core i7-14650HX, four ORT intra-op threads, 10 warmup and 100 measured validation images at confidence 0.10. End-to-end p50 was 19.31 ms and p95 22.77 ms (excluding disk read, including pre/postprocess). This verifies the raw ONNX contract; detailed parity and quantization are Phase 4 tasks. The benchmark's original CPU identification returned an empty string because CIM access was denied in the sandbox; the CPU name was verified with the Windows hardware registry and the helper now uses that registry. See [official export documentation](https://docs.ultralytics.com/integrations/onnx) and [YOLO26 head behavior](https://docs.ultralytics.com/guides/end2end-detection).

## Commands used for preparation

```powershell
.\.venv\Scripts\python.exe scripts/check_env.py
git status --short --branch
git log -5 --oneline --decorate
.\.venv\Scripts\python.exe -m src.training.train --config runs/phase3/probe_configs/nano-india.yaml --mode probe --name probe-nano-india
.\.venv\Scripts\python.exe -m src.training.train --config runs/phase3/probe_configs/small-india.yaml --mode probe --name probe-small-india
.\.venv\Scripts\python.exe -m src.training.train --config runs/phase3/probe_configs/nano-combined.yaml --mode probe --name probe-nano-combined
.\.venv\Scripts\python.exe -m src.evaluation.validation_analysis
.\.venv\Scripts\python.exe -m src.inference.benchmark --checkpoint runs/phase2/baseline/weights/best.pt --report reports/phase3/baseline_cpu_benchmark.json
.\.venv\Scripts\python.exe -m pytest -q
```

After approval the sequential queue can be run from the project root with `.\scripts\run_phase3.ps1`. It runs training/validation for all five experiments, then records a validation-only selection, then performs one test pass per final checkpoint (guarded by a shared ledger by data and checkpoint hashes), then the CPU benchmark and comparison report. The Phase 3 tag will only be created when all results are complete.

## Approved detached queue update

2026-12-19: User approved training and requested the detached, resume-capable queue, similarity-group cluster bootstrap, and a conditional 960-pixel run. At the baseline validation F2 point, 73 of 137 missed potholes have box area below 1% of the image (53.3%), meeting the condition. The full 960 timing probe took 114.551 seconds per epoch with batch 16, approximately 2.55 GPU-hours for 80 epochs. With this additional run last, the six-run training cap is approximately 13.88 GPU-hours, plus evaluation overhead; the estimate was sent before launch. Early stopping can reduce this.

Cluster bootstrap now samples complete similarity groups with replacement (465 groups in validation), retaining image-level intervals alongside. At 640, three-class validation mAP50-95 is 0.1228, cluster 95% CI [0.1079, 0.1508], image CI [0.1099, 0.1412]. All new validation/test intervals and paired differences use cluster bootstrap as primary. The historical Phase 2 test CI remains unavailable.

[Split verification](../../reports/phase3/split_verification.json) confirms both combined evaluation manifests are identical to the India-only manifests (1,156 images each, all India), and disjoint from combined train. Checkpoint selection uses India validation three-class mAP50-95; full runs defer test evaluation until validation-only selection is frozen.

Equal epochs mean 338 India minibatches versus 1,171 combined minibatches at batch 16, so the combined runs have more gradient steps (with the same gradient accumulation recipe) and training exposure. The scope comparison measures the combined effect of added data and added training steps, not data diversity alone. The final report and phase notes will record actual epochs and whether each run reached its cap or early stopping.

The detached PowerShell queue skips completed validation results, resumes from last.pt, restarts an interrupted pre-checkpoint run with its original run metadata, and takes an exclusive lock to avoid duplicate queue processes. Test evaluation has a separate checkpoint/data ledger. CPU benchmark now times both preloaded-tensor ORT inference and end-to-end letterbox/inference/NMS at the configured model input size.

The updated repeat CPU benchmark measured model-only p50/p95 of 23.29/32.67 ms and end-to-end p50/p95 of 28.52/42.99 ms. The earlier end-to-end measurement was 19.31/22.77 ms (saved in commit 0adfb25); laptop load and thermal state can change timing, so the final queue benchmarks each checkpoint serially under the same protocol.
## Completed queue - training termination

| Run | Actual epochs | Termination |
|---|---:|---|
| scope-india-s42 | 54 | early stopping |
| size-small-s42 | 80 | epoch cap |
| scope-combined-s42 | 54 | early stopping |
| scope-india-s43 | 57 | early stopping |
| scope-combined-s43 | 71 | early stopping |
| resolution-nano-india-960-s42 | 34 | early stopping |
| size-small-combined-s42 | 47 | early stopping |

Equal epochs expose the combined runs to more minibatches and gradient steps. The matched epoch comparison includes both data diversity and increased optimization exposure.

Full metrics, both bootstrap intervals, validation selection, seed spread and CPU timings are in [model comparison](../../reports/model_comparison.md).

## Close-out addendum (2026-12-19)

The original overlapping-individual-CI rule selected `scope-india-s43` because it explicitly preferred nano and India-only when single-model CIs overlapped. Individual CIs can overlap while paired differences on the same images clearly exclude zero. The corrected rule is in [DECISIONS](../DECISIONS.md) and was committed as `fa9c02f` before the new experiment. Averaging the two seeds' aligned cluster draws gives a combined-nano gain of 0.0286 (95% CI [0.0104, 0.0440]), exceeding the largest observed seed spread 0.0071. The single-seed India small gain of 0.0066 over matched India nano has a CI crossing zero and misses the 0.01 CPU-cost gate. Two seeds remain weak evidence about optimization variance. The scope effect also includes increased optimizer steps.

The combined-small seed-42 probe took 246.861 seconds/epoch, 4.49 GB peak reported GPU memory, and an estimated 5.49 GPU-hours at 80 epochs. Retained batch 16, workers 2, 640 input, patience 12 and the 80-epoch cap. The full run stopped at 47 epochs (best training epoch 35), approximately 10,400.5 seconds in the training history. Captured validation three-class mAP50-95 was 0.1533, versus 0.1549 for the two-seed combined nano mean (paired difference -0.0016, CI [-0.0128, 0.0079]). The small model's own seed spread is unknown. CPU end-to-end p50 was 70.04 ms for combined small versus 22.63 ms for combined nano under the original benchmark protocol; sessions and laptop thermal state differ. The final checkpoint is `scope-combined-s43`. Validation was selected before opening the new test split. All six previous test evaluations were reused from stored records.

MLflow run `583249cbf051468eb7b19f4d5b5bf121` finished with DVC hash `5b4e500eb9090b06485eae772b570d81.dir`, dataset tag `phase-1-leakage-checked`, and frozen validation/test India counts and per-country training counts. See [verification](../../reports/phase3/small_combined_verification.json), [timing probe](../../reports/phase3/small_combined_timing.json), and [full report](../../reports/model_comparison.md).

Commands (from project root):

```powershell
.\.venv\Scripts\python.exe -m src.training.train --config runs/phase3/probe_configs/small-combined.yaml --mode probe --name probe-small-combined
.\scripts\run_phase3.ps1 -DeferBenchmark
.\scripts\finalize_phase4.ps1 -QueuePid 30940
```

### Interview questions

1. Why compare paired bootstrap draws? Both models see the same images. Resampling the same similarity groups removes some shared variation from their difference and retains correlated frames.
2. Why can individual intervals overlap while a paired difference excludes zero? A difficult road group depresses both models' scores; the paired difference cancels shared difficulty.
3. Why average across seeds? Weight initialization and shuffling create training variance. The two-seed means and observed ranges are useful but limited evidence.
4. Why does equal epoch count include more optimization for combined data? Each epoch traverses 1,171 combined versus 338 India minibatches; with equal accumulation, combined training has more optimizer exposure.
5. Why use the 0.01 cost gate? A larger, slower CPU model needs a practically meaningful accuracy gain as well as uncertainty evidence.
6. Why use F2 for human review? F2 emphasizes missed detections more strongly than false positives. Reviewers can reject false alarms, but missed damage never reaches them.

### Operating points

Serving thresholds were fitted on the selected fixed-input FP32 ONNX validation records. Balanced maximizes each class F1; review maximizes F2 at confidence no higher than balanced. For D40 the balanced confidence 0.1814 yields recall 0.3856 and 0.1107 false alarms/image. Review confidence 0.0589 yields recall 0.5752 and 0.4775 false alarms/image. The frozen test record gives review recall 0.5649 and 0.4135 false alarms/image descriptively. The reviewer workload increases markedly. See [operating point results](../../reports/phase3/operating_points.md), [validation curves](../../reports/phase3/validation_operating_curves.png), and [serving thresholds](../../configs/inference.yaml). D10 has 8 validation and 9 test instances: insufficient data, do not compare models on it.

### Label audit

At confidence >= 0.5 the chosen serving graph produced only 12 unmatched D40 and five D00 boxes on validation, so all were reviewed; 20 of 23 D20 were sampled with seed 42. The local contact sheets are ignored by Git. The non-authoritative visual estimate is about five plausible unannotated damage detections out of 37 reviewed (D40 two, D00 two, D20 one). Many other unmatched detections overlap existing annotations. No relabeling or metric revision was performed. [Summary](../../reports/phase3/label_audit_summary.md).
