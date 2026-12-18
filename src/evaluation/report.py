"""Render the experiment results without performing any additional inference."""
from pathlib import Path
import json
from statistics import mean
import numpy as np


def render():
    root=Path("reports/phase3")
    results=json.loads((root/"model_results.json").read_text())
    selection=json.loads((root/"selection.json").read_text())
    lines=["# Phase 3 — model and data-scope comparison","",
           f"Validation-only selection: **{selection['selected']}**. Highest raw validation three-class mAP50-95: {selection['highest_validation_map50_95_3']}.",
           "The selection was written before test inference. Test scores are descriptive.",
           "", "## Aggregate detection results", "",
           "Three-class mAP columns include percentile 95% image bootstrap confidence intervals. Four-class metrics retain D10.", ""]
    for split in ("val","test"):
        lines.extend([f"### {split.capitalize()}",
                      "", "| Run | Epochs | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [95% CI] | mAP50-95 (3) [95% CI] |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in results:
            metrics=row[split]; ci=row[f"{split}_ci"]["metrics"]
            def show(key):
                return f"{metrics[key]:.4f} [{ci[key]['lower']:.4f}, {ci[key]['upper']:.4f}]"
            lines.append(f"| {row['name']} | {row['actual_epochs']} | {metrics['map50_4']:.4f} | {metrics['map50_95_4']:.4f} | {show('map50_3')} | {show('map50_95_3')} |")
        lines.extend(["","| Run | Class | Instances | Precision | Recall | AP50 | AP50-95 |","|---|---|---:|---:|---:|---:|---:|"])
        for row in results:
            for code, values in row[split]["classes"].items():
                flag=" (insufficient data, do not compare models on it)" if code=="D10" else ""
                lines.append(f"| {row['name']} | {code}{flag} | {values['instances']} | {values['precision']:.4f} | {values['recall']:.4f} | {values['ap50']:.4f} | {values['ap50_95']:.4f} |")
        lines.append("")
    lines.extend(["## Matched-seed scope experiment","",
                  "Each seed pairs India-only and combined training at the same epoch cap, seed and image size. A paired bootstrap interval including zero, overlapping individual confidence intervals, or a difference within observed seed spread cannot support a meaningful difference. Two seeds are limited evidence.",""])
    scoped=[row for row in results if row["name"].startswith("scope-")]
    for split in ("val","test"):
        for metric in ("map50_3","map50_95_3"):
            groups={scope:[r[split][metric] for r in scoped if r["scope"]==scope] for scope in ("india","combined")}
            seed_spread=max(max(v)-min(v) for v in groups.values())
            delta=mean(groups["combined"])-mean(groups["india"])
            pair_intervals=[r["scope_differences"][split][metric] for r in scoped if "scope_differences" in r]
            lines.append(f"- {split}, {metric}: India mean {mean(groups['india']):.4f}, combined mean {mean(groups['combined']):.4f}, delta {delta:+.4f}, largest observed seed spread {seed_spread:.4f}.")
            for interval in pair_intervals:
                lines.append(f"  - Paired seed difference {interval['difference']:+.4f}, 95% CI [{interval['lower']:.4f}, {interval['upper']:.4f}].")
            overlap=any(
                a[f"{split}_ci"]["metrics"][metric]["lower"] <= b[f"{split}_ci"]["metrics"][metric]["upper"] and
                b[f"{split}_ci"]["metrics"][metric]["lower"] <= a[f"{split}_ci"]["metrics"][metric]["upper"]
                for a in scoped if a["scope"]=="india" for b in scoped if b["scope"]=="combined" and a["seed"]==b["seed"])
            if abs(delta)<=seed_spread or overlap or any(v["lower"]<=0<=v["upper"] for v in pair_intervals):
                lines.append("  - No meaningful difference is established.")
            else:
                lines.append("  - The measured direction exceeds these observed uncertainty checks; only two seeds were run.")
    lines.extend(["", "## Matched model-size comparison", "",
                  "Nano and small use India-only training at seed 42 and the same maximum epoch budget. The single seed limits conclusions about training variance.", ""])
    nano=next(r for r in results if r["name"]=="scope-india-s42")
    small=next(r for r in results if r["name"]=="size-small-s42")
    for split in ("val","test"):
        dirname="val_capture" if split=="val" else "test"
        a=np.load(Path("runs/phase3")/nano["name"]/dirname/"bootstrap_draws.npy")
        b=np.load(Path("runs/phase3")/small["name"]/dirname/"bootstrap_draws.npy")
        for metric,index in (("map50_3",2),("map50_95_3",3)):
            delta=small[split][metric]-nano[split][metric]
            low,high=np.percentile((b-a)[:,index],[2.5,97.5])
            ci_a,ci_b=nano[f"{split}_ci"]["metrics"][metric],small[f"{split}_ci"]["metrics"][metric]
            overlap=ci_a["lower"]<=ci_b["upper"] and ci_b["lower"]<=ci_a["upper"]
            india_values=[r[split][metric] for r in scoped if r["scope"]=="india"]
            spread=max(india_values)-min(india_values)
            lines.append(f"- {split}, {metric}: small minus nano {delta:+.4f}, paired 95% CI [{low:.4f}, {high:.4f}], India nano observed seed spread {spread:.4f}.")
            if low<=0<=high or overlap or abs(delta)<=spread:
                lines.append("  - No meaningful difference is established.")
            else:
                lines.append("  - The measured difference exceeds these uncertainty checks; size comparison used one seed.")
    lines.extend(["", "## Training country support", "", "| Run | Country | D00 | D10 | D20 | D40 |", "|---|---|---:|---:|---:|---:|"])
    for row in results:
        for country,counts in row["country_train_counts"].items():
            lines.append(f"| {row['name']} | {country} | {counts.get('D00',0)} | {counts.get('D10',0)} | {counts.get('D20',0)} | {counts.get('D40',0)} |")
    lines.extend(["","## CPU benchmark","",
                  "| Run | Parameters (fused) | GFLOPs | p50 ms | p95 ms |","|---|---:|---:|---:|---:|"])
    for row in results:
        data=json.loads((root/f"{row['name']}_benchmark.json").read_text())
        lines.append(f"| {row['name']} | {data['params']:,} | {data['gflops']:.2f} | {data['latency_p50_ms']:.2f} | {data['latency_p95_ms']:.2f} |")
    lines.extend(["",f"CPU: {data['cpu']}; fixed {data['threads']} intra-op threads, {data['warmup']} warmups, {data['runs']} measured runs, {data['imgsz']}px. Includes letterbox, ONNX Runtime inference, decoding, external NMS and rescaling; excludes image disk reads.","",
                  "Country evaluation is India-only by design. Japan and Czech labeled images are included only in combined training; there is no independent labeled evaluation for those countries. Per-country training counts are logged in each run.","",
                  "The D10 India counts are 8 validation and 9 test: insufficient data, do not compare models on it. Image bootstrap assumes independent sampled images, which may underrepresent route correlation. Model selection used only validation. See the saved JSON artifacts for full precision."])
    Path("reports/model_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    render()
