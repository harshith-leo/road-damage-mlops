# SPDX-License-Identifier: AGPL-3.0-only
"""Render final ONNX precision comparisons from completed artifacts."""
import json
from pathlib import Path


def render():
    root = Path("reports/phase4")
    metrics = json.loads((root / "metrics.json").read_text())
    selection = json.loads((root / "variant_selection.json").read_text())
    paired = json.loads((root / "paired_cluster_differences.json").read_text())
    preparation = json.loads((root / "preparation.json").read_text())
    lines = ["# Phase 4 — FP32 versus static INT8 ONNX", "",
             f"Selected checkpoint: {selection['checkpoint']}. Recommended serving precision: **{selection['recommended']}**.",
             "The precision decision uses India validation and CPU latency. The frozen India test metrics are descriptive and each graph was evaluated once.",
             selection["rule"], "", "## Validation and test metrics", ""]
    for split in ("val", "test"):
        lines.extend([f"### {split}", "", "| Precision | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |",
                      "|---|---:|---:|---:|---:|"])
        for variant in ("fp32", "int8"):
            row = metrics[variant][split]
            def show(key):
                c, i = row["cluster"]["metrics"][key], row["image"]["metrics"][key]
                return f"{row[key]:.4f} [{c['lower']:.4f}, {c['upper']:.4f}]; [{i['lower']:.4f}, {i['upper']:.4f}]"
            lines.append(f"| {variant} | {row['map50_4']:.4f} | {row['map50_95_4']:.4f} | {show('map50_3')} | {show('map50_95_3')} |")
        lines.extend(["", "| Precision | Class | Instances | AP50 | AP50-95 |", "|---|---|---:|---:|---:|"])
        for variant in ("fp32", "int8"):
            for code, row in metrics[variant][split]["classes"].items():
                flag = " (insufficient data, do not compare models on it)" if code == "D10" else ""
                lines.append(f"| {variant} | {code}{flag} | {row['instances']} | {row['ap50']:.4f} | {row['ap50_95']:.4f} |")
        lines.append("")
        for metric in ("map50_3", "map50_95_3"):
            low, high = paired[split]["cluster"][metric]
            ilow, ihigh = paired[split]["image"][metric]
            delta = metrics["int8"][split][metric] - metrics["fp32"][split][metric]
            lines.append(f"- INT8 minus FP32 {metric}: {delta:+.4f}, paired cluster 95% CI [{low:.4f}, {high:.4f}], image CI [{ilow:.4f}, {ihigh:.4f}].")
        lines.append("")
    lines.extend(["## CPU latency and size", "", "| Precision | Bytes | Model p50 ms | Model p95 ms | End-to-end p50 ms | End-to-end p95 ms |",
                  "|---|---:|---:|---:|---:|---:|"])
    for variant in ("fp32", "int8"):
        data = json.loads((root / f"{variant}_benchmark.json").read_text())
        lines.append(f"| {variant} | {preparation['graphs'][variant]['bytes']:,} | {data['model_only_p50_ms']:.2f} | {data['model_only_p95_ms']:.2f} | {data['latency_p50_ms']:.2f} | {data['latency_p95_ms']:.2f} |")
    lines.extend(["", f"CPU {data['cpu']}; {data['threads']} ORT intra-op threads, {data['warmup']} warmups, {data['runs']} measured validation images, confidence floor {data['confidence']}. Model-only uses preloaded tensors. End-to-end includes preprocessing, inference, NMS and rescaling and excludes disk reads.", "",
                  f"Validation INT8 three-class mAP50-95 loss {selection['val_map50_95_3_loss']:+.4f}; D40 AP50 loss {selection['val_d40_ap50_loss']:+.4f}; end-to-end p50 speedup {selection['p50_speedup']:.2f}x.", "",
                  "The same torch-free detector decodes both graphs. Static QDQ quantizes Conv weights and activations using training calibration; other operations can remain floating point. Similarity-group intervals are primary; image-level intervals are retained for context.", ""])
    comparison_path = root / "onnx_comparison.md"
    diagnostic_marker = "\n## Fixed-input parity diagnostic"
    existing_report = comparison_path.read_text(encoding="utf-8-sig") if comparison_path.exists() else ""
    diagnostic = diagnostic_marker + existing_report.split(diagnostic_marker, 1)[1] if diagnostic_marker in existing_report else ""
    comparison_path.write_text("\n".join(lines)+diagnostic, encoding="utf-8")
    p = Path("docs/phases/phase-4.md")
    marker = "\n## Final export and evaluation"
    existing_notes = p.read_text(encoding="utf-8-sig")
    text = existing_notes.split(marker)[0]
    diagnostic_notes_marker = "\n### Fixed-input diagnostic"
    diagnostic_notes = diagnostic_notes_marker + existing_notes.split(diagnostic_notes_marker, 1)[1] if diagnostic_notes_marker in existing_notes else ""
    max_score = max(row["score_max_abs_error"] for row in preparation["parity"])
    max_box = max(row["box_max_abs_error"] for row in preparation["parity"])
    notes = [marker, "", f"Final selected checkpoint: `{selection['checkpoint']}`. FP32 CPU parity passed {len(preparation['parity'])} validation images with maximum score error {max_score:.3g} and maximum above-threshold raw box error {max_box:.3g} px. Calibration used {len(preparation['calibration'])} India train images.",
             "", f"Recommended deployment precision: **{selection['recommended']}**. The validation-based decision is recorded in [variant selection](../../reports/phase4/variant_selection.json). See [FP32/INT8 results](../../reports/phase4/onnx_comparison.md) for per-class AP, both macro averages, both bootstrap intervals, paired differences and model-only/end-to-end latency.",
             "", "## Commands", "", "```powershell", ".\\.venv\\Scripts\\python.exe -m src.inference.export --checkpoint runs/phase3/scope-combined-s43/weights/best.pt --output runs/phase4/nano-development", ".\\scripts\\finalize_phase4.ps1 -QueuePid 30940", ".\\.venv\\Scripts\\python.exe -m pytest -q", "```", "", "## Interview questions", "",
             "1. Why ONNX? It serializes the computation graph so ONNX Runtime can execute portable CPU inference without importing PyTorch.",
             "2. Why letterbox? Scaling a 600×300 image to 640×320 and padding vertically preserves its aspect ratio. Undo padding and divide by the gain to recover original-pixel boxes.",
             "3. Why external NMS? The chosen one-to-many head emits overlapping candidate boxes and class scores. Class-aware NMS suppresses lower-scoring duplicates with high IoU.",
             "4. How does static INT8 work? Calibration estimates activation ranges on training images. Scale and zero point map floats to an 8-bit integer range; QDQ nodes represent the conversion and ORT can use quantized kernels for supported operations.",
             "5. Why use validation for the precision choice? It protects the frozen test estimate from precision and threshold tuning. Test records can be summarized afterward without new inference.",
             "6. Why measure both latency types? Graph timing measures numerical execution, while end-to-end timing captures resizing, normalization, decoding and NMS that a deployed service also performs.", ""]
    p.write_text(text.rstrip()+"\n"+"\n".join(notes)+diagnostic_notes, encoding="utf-8")


if __name__ == "__main__":
    render()
