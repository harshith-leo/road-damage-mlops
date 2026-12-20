# SPDX-License-Identifier: AGPL-3.0-only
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
           "The original rule preferred India-only when individual intervals overlapped, even when paired differences supported combined training. The revised rule uses paired cluster differences and observed seed spread across validation family means, plus a 0.01 gain for a higher CPU cost. It was reapplied to the six original runs without new test inference; the seventh run was evaluated on test once after selection. Test scores are descriptive.",
           "", "## Aggregate detection results", "",
           "Three-class mAP columns include percentile 95% similarity-group cluster bootstrap intervals, alongside image-level intervals. Four-class metrics retain D10.", ""]
    for family, value in selection["family_means"].items():
        lines.append(f"- {family}: mean validation three-class mAP50-95 {value:.4f}.")
    for comparison in selection["comparisons"]:
        low, high = comparison["cluster_ci"]
        ilow, ihigh = comparison["image_ci"]
        overlap_info = "overlap" if comparison["individual_cluster_ci_overlap"] else "disjoint"
        conclusion = "passes" if comparison["supported"] else "does not pass"
        lines.append(f"- {comparison['candidate']} vs {comparison['reference']}: delta {comparison['difference']:+.4f}, paired cluster CI [{low:.4f}, {high:.4f}], image CI [{ilow:.4f}, {ihigh:.4f}], individual CIs {overlap_info}, {conclusion} the rule.")
    lines.extend([f"- Maximum observed seed spread: {selection['observed_seed_spread']:.4f}. Small has one seed; its own seed variation is unknown. CPU cost ordering is based on measured nano/small latencies.", ""])
    for split in ("val","test"):
        lines.extend([f"### {split.capitalize()}",
                      "", "| Run | Epochs / stop | mAP50 (4) | mAP50-95 (4) | mAP50 (3) [cluster CI; image CI] | mAP50-95 (3) [cluster CI; image CI] |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in results:
            metrics=row[split]; ci=row[f"{split}_ci"]["metrics"]; image_ci=row[f"{split}_ci"]["image_level"]["metrics"]
            def show(key):
                return f"{metrics[key]:.4f} [{ci[key]['lower']:.4f}, {ci[key]['upper']:.4f}]; [{image_ci[key]['lower']:.4f}, {image_ci[key]['upper']:.4f}]"
            lines.append(f"| {row['name']} | {row['actual_epochs']} / {row['termination']} | {metrics['map50_4']:.4f} | {metrics['map50_95_4']:.4f} | {show('map50_3')} | {show('map50_95_3')} |")
        lines.extend(["","| Run | Class | Instances | Precision | Recall | AP50 | AP50-95 |","|---|---|---:|---:|---:|---:|---:|"])
        for row in results:
            for code, values in row[split]["classes"].items():
                flag=" (insufficient data, do not compare models on it)" if code=="D10" else ""
                lines.append(f"| {row['name']} | {code}{flag} | {values['instances']} | {values['precision']:.4f} | {values['recall']:.4f} | {values['ap50']:.4f} | {values['ap50_95']:.4f} |")
        lines.append("")
    lines.extend(["## Matched-seed scope experiment","",
                  "Each seed pairs India-only and combined training at the same epoch cap, seed and image size. Equal epochs yield more minibatches and gradient steps for combined data; this experiment does not isolate data diversity at matched optimizer steps. Paired cluster intervals and seed spread determine meaningful differences. Individual CI overlap is informational. Two seeds are limited evidence.",""])
    scoped=[row for row in results if row["name"].startswith("scope-")]
    for split in ("val","test"):
        for metric in ("map50_3","map50_95_3"):
            groups={scope:[r[split][metric] for r in scoped if r["scope"]==scope] for scope in ("india","combined")}
            seed_spread=max(max(v)-min(v) for v in groups.values())
            delta=mean(groups["combined"])-mean(groups["india"])
            pair_intervals=[r["scope_differences"][split][metric] for r in scoped if "scope_differences" in r]
            lines.append(f"- {split}, {metric}: India mean {mean(groups['india']):.4f}, combined mean {mean(groups['combined']):.4f}, delta {delta:+.4f}, largest observed seed spread {seed_spread:.4f}.")
            for interval in pair_intervals:
                lines.append(f"  - Paired seed difference {interval['difference']:+.4f}, cluster 95% CI [{interval['lower']:.4f}, {interval['upper']:.4f}], image 95% CI [{interval['image_lower']:.4f}, {interval['image_upper']:.4f}].")
            overlap=any(
                a[f"{split}_ci"]["metrics"][metric]["lower"] <= b[f"{split}_ci"]["metrics"][metric]["upper"] and
                b[f"{split}_ci"]["metrics"][metric]["lower"] <= a[f"{split}_ci"]["metrics"][metric]["upper"]
                for a in scoped if a["scope"]=="india" for b in scoped if b["scope"]=="combined" and a["seed"]==b["seed"])
            if overlap:
                lines.append("  - Individual model CIs overlap (informational).")
            if abs(delta)<=seed_spread or any(v["lower"]<=0<=v["upper"] for v in pair_intervals):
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
        ai=np.load(Path("runs/phase3")/nano["name"]/dirname/"image_bootstrap_draws.npy")
        bi=np.load(Path("runs/phase3")/small["name"]/dirname/"image_bootstrap_draws.npy")
        for metric,index in (("map50_3",2),("map50_95_3",3)):
            delta=small[split][metric]-nano[split][metric]
            low,high=np.percentile((b-a)[:,index],[2.5,97.5])
            ilow,ihigh=np.percentile((bi-ai)[:,index],[2.5,97.5])
            ci_a,ci_b=nano[f"{split}_ci"]["metrics"][metric],small[f"{split}_ci"]["metrics"][metric]
            overlap=ci_a["lower"]<=ci_b["upper"] and ci_b["lower"]<=ci_a["upper"]
            india_values=[r[split][metric] for r in scoped if r["scope"]=="india"]
            spread=max(india_values)-min(india_values)
            lines.append(f"- {split}, {metric}: small minus nano {delta:+.4f}, paired cluster 95% CI [{low:.4f}, {high:.4f}], image 95% CI [{ilow:.4f}, {ihigh:.4f}], India nano observed seed spread {spread:.4f}.")
            if overlap:
                lines.append("  - Individual model CIs overlap (informational).")
            if low<=0<=high or abs(delta)<=spread or (split=="val" and metric=="map50_95_3" and delta<0.01):
                lines.append("  - No meaningful difference is established.")
            else:
                lines.append("  - The measured difference exceeds these uncertainty checks; size comparison used one seed.")
    combined_small = next((row for row in results if row["model"] == "small" and row["scope"] == "combined"), None)
    if combined_small:
        reference = next(row for row in scoped if row["scope"] == "combined" and row["seed"] == combined_small["seed"])
        lines.extend(["", "## Combined model-size experiment", "", "Small has one seed. The family selection above compares its single score to the two-seed nano mean; the matched-seed contrast below is supplementary. Equal epochs across scopes imply unequal gradient steps. Test is descriptive.", ""])
        for split in ("val", "test"):
            directory = "val_capture" if split == "val" else "test"
            for metric, index in (("map50_3", 2), ("map50_95_3", 3)):
                intervals = []
                for filename in ("bootstrap_draws.npy", "image_bootstrap_draws.npy"):
                    a = np.load(Path("runs/phase3") / reference["name"] / directory / filename)
                    b = np.load(Path("runs/phase3") / combined_small["name"] / directory / filename)
                    intervals.append(np.percentile((b-a)[:, index], [2.5, 97.5]))
                (low, high), (ilow, ihigh) = intervals
                delta = combined_small[split][metric] - reference[split][metric]
                lines.append(f"- {split}, {metric}: matched seed {combined_small['seed']} small minus nano {delta:+.4f}, paired cluster CI [{low:.4f}, {high:.4f}], image CI [{ilow:.4f}, {ihigh:.4f}].")
    high_resolution = [r for r in results if r["name"]=="resolution-nano-india-960-s42"]
    if high_resolution:
        high = high_resolution[0]
        lines.extend(["", "## Matched training-resolution comparison", "",
                      "Nano India seed 42 at 640 and 960 uses the same epoch cap and batch; this is a single-seed comparison.", ""])
        for split in ("val","test"):
            directory = "val_capture" if split=="val" else "test"
            for metric,index in (("map50_3",2),("map50_95_3",3)):
                delta = high[split][metric]-nano[split][metric]
                intervals = {}
                for label,filename in (("cluster","bootstrap_draws.npy"),("image","image_bootstrap_draws.npy")):
                    a=np.load(Path("runs/phase3")/nano["name"]/directory/filename)
                    b=np.load(Path("runs/phase3")/high["name"]/directory/filename)
                    intervals[label]=np.percentile((b-a)[:,index],[2.5,97.5])
                low, high_ci = intervals["cluster"]
                ilow, ihigh = intervals["image"]
                spread = max(r[split][metric] for r in scoped if r["scope"]=="india")-min(r[split][metric] for r in scoped if r["scope"]=="india")
                lines.append(f"- {split}, {metric}: 960 minus 640 {delta:+.4f}, cluster 95% CI [{low:.4f}, {high_ci:.4f}], image 95% CI [{ilow:.4f}, {ihigh:.4f}].")
                if low<=0<=high_ci or abs(delta)<=spread:
                    lines.append("  - No meaningful difference is established.")
            lines.append(f"- {split} D40 recall: 640 {nano[split]['classes']['D40']['recall']:.4f}, 960 {high[split]['classes']['D40']['recall']:.4f}.")
    lines.extend(["", "## Training country support", "", "| Run | Country | D00 | D10 | D20 | D40 |", "|---|---|---:|---:|---:|---:|"])
    for row in results:
        for country,counts in row["country_train_counts"].items():
            lines.append(f"| {row['name']} | {country} | {counts.get('D00',0)} | {counts.get('D10',0)} | {counts.get('D20',0)} | {counts.get('D40',0)} |")
    lines.extend(["","## CPU benchmark","",
                  "| Run | Input | Parameters (fused) | GFLOPs | Model p50 ms | Model p95 ms | End-to-end p50 ms | End-to-end p95 ms |","|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in results:
        data=json.loads((root/f"{row['name']}_benchmark.json").read_text())
        lines.append(f"| {row['name']} | {data['imgsz']} | {data['params']:,} | {data['gflops']:.2f} | {data['model_only_p50_ms']:.2f} | {data['model_only_p95_ms']:.2f} | {data['latency_p50_ms']:.2f} | {data['latency_p95_ms']:.2f} |")
    lines.extend(["",f"CPU: {data['cpu']}; fixed {data['threads']} intra-op threads, {data['warmup']} warmups, {data['runs']} measured runs per model at its configured input size. Model-only times ORT with preloaded tensors. End-to-end includes letterbox, ONNX Runtime inference, decoding, external NMS and rescaling; excludes image disk reads.","",
                  "Country evaluation is India-only by design. Japan and Czech labeled images are included only in combined training; there is no independent labeled evaluation for those countries. Per-country training counts are logged in each run.","",
                  "The D10 India counts are 8 validation and 9 test: insufficient data, do not compare models on it. Cluster bootstrap is primary; it resamples complete similarity groups. Image-level intervals are supplied for comparison and may underrepresent route correlation. Model selection used only validation. See the saved JSON artifacts for full precision."])
    if combined_small:
        lines.extend(["", "## Final recommendation", "", f"Choose `{selection['selected']}` under the recorded validation family rule. Combined small used one seed. Test results are descriptive. See [new run provenance](phase3/small_combined_verification.json), [timing](phase3/small_combined_timing.json), and [ONNX evaluation](phase4/onnx_comparison.md)."] )
    Path("reports/model_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    notes = Path("docs/phases/phase-3.md")
    marker = "\n## Completed queue - training termination"
    existing = notes.read_text(encoding="utf-8-sig")
    original = existing.split(marker)[0].rstrip()
    addendum_marker = "\n## Close-out addendum"
    addendum = addendum_marker + existing.split(addendum_marker, 1)[1] if addendum_marker in existing else ""
    termination = [marker, "", "| Run | Actual epochs | Termination |", "|---|---:|---|"]
    for row in results:
        termination.append(f"| {row['name']} | {row['actual_epochs']} | {row['termination']} |")
    termination.extend(["", "Equal epochs expose the combined runs to more minibatches and gradient steps. The matched epoch comparison includes both data diversity and increased optimization exposure.", "",
                        "Full metrics, both bootstrap intervals, validation selection, seed spread and CPU timings are in [model comparison](../../reports/model_comparison.md)."])
    notes.write_text(original+"\n".join(termination)+"\n"+addendum,encoding="utf-8")


if __name__=="__main__":
    render()
