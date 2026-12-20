# SPDX-License-Identifier: AGPL-3.0-only
"""Render calibrated drift results without loading images or running models."""
import json
from pathlib import Path


def render():
    root=Path('reports/phase6'); calibration=json.loads((root/'drift_calibration.json').read_text()); result=json.loads((root/'drift_demo.json').read_text()); cfg=result['config']
    lines=['# Calibrated drift assessment (Phase 7 follow-up)', '', 'The operational detector measures distance from the selected India-conditioned stratum of the combined TRAIN reference. Pooled combined PSI remains a composition diagnostic. Simple image statistics cannot reliably detect semantic shifts. Confidence drift is only a proxy without labels.', '',
           '## Diagnosis of the previous alert behavior','', f"Train groups were shuffled with seed {cfg['seed']}. Reference groups: {calibration['train_partition']['reference_groups']} ({calibration['train_partition']['reference_images']} images). Held-out groups: {calibration['train_partition']['heldout_groups']} ({calibration['train_partition']['heldout_images']} images). The large similarity component remains intact, so 20% of groups corresponds to about 11% of images. Training held-out groups were used by the trained detector; only their histogram-reference membership is held out.", '',
           '200 random windows without replacement within each window were drawn per size and population. Draws overlap across windows. Old thresholds (brightness 0.2686, others 0.25) are used only for diagnosing the superseded rule. The same 80% train-group reference is used for all three populations in this diagnostic.', '',
           '| Images/window | Population | Width median / p95 | Height median / p95 | Brightness median / p95 | Contrast median / p95 | Blur median / p95 | Old any alert | Old 2+ alerts |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for size in cfg['window_sizes']:
        n=str(size)
        rows={**calibration['diagnostics'][n], 'test':result['test_diagnostics'][n]}
        for population,row in rows.items():
            d=row['input']; features=' | '.join(f"{v['median']:.3f} / {v['p95']:.3f}" for v in d['features'].values())
            lines.append(f"| {size} | {population} | {features} | {100*d['any_rate']:.1f}% | {100*d['two_rate']:.1f}% |")
    lines+=['','The train-holdout shift persists as windows grow, showing group composition differences even inside India training. Validation and test any-alert rates fall strongly as windows grow, showing finite-window PSI variability as another factor. The any-feature rule adds multiple opportunities to alert. Requiring agreement reduces this effect. These comparisons are observational, so the exact contributions of sampling, scene composition and the alert rule cannot be causally separated.', '', 'Confidence diagnostic (old PSI 0.25, any-feature rule, separate validation reference groups):','', '| Window | Population | Balanced confidence median / p95 | Balanced count median / p95 | Balanced any | Review confidence median / p95 | Review count median / p95 | Review any |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for size in cfg['window_sizes']:
        n=str(size)
        for population,row in {**calibration['diagnostics'][n],'test':result['test_diagnostics'][n]}.items():
            cells=[]
            for mode in ('balanced','review'):
                d=row[f'confidence_{mode}']; cells.extend(f"{v['median']:.3f} / {v['p95']:.3f}" for v in d['features'].values()); cells.append(f"{100*d['any_rate']:.1f}%")
            lines.append(f"| {size} | {population} | {' | '.join(cells)} |")
    lines+=['','## Frozen calibration','',f"Chosen window: {cfg['window_images']} images, a compromise between sampling variability and monitoring delay relative to 100 and 500. Input thresholds are the per-feature 99th percentile of 200 clean validation windows against the full India training stratum. Confidence reference uses {calibration['confidence_partition']['reference_images']} images from one validation group partition and calibrates on {calibration['confidence_partition']['heldout_images']} images from the disjoint partition. Require strict exceedance and at least two input features, or one of the two complementary confidence features. Width and height are correlated, so their joint alert is not independent evidence. For confidence, an OR rule preserves a count-only or confidence-only warning and two calibrated 99th-percentile features limit opportunities for false alarms. Calibration windows overlap and do not establish a guaranteed 1% population false-alarm rate.", '', '| Statistic | Input threshold | Balanced confidence threshold | Review confidence threshold |','|---|---:|---:|---:|']
    thresholds=calibration['calibration_by_size'][str(cfg['window_images'])]
    for name,value in thresholds['input'].items(): lines.append(f'| {name} | {value:.6f} | - | - |')
    for name,value in thresholds['confidence_balanced'].items(): lines.append(f"| {name} | - | {value:.6f} | {thresholds['confidence_review'][name]:.6f} |")
    lines+=['','## Separate held-out test windows','', '| Alert | Clean full test (200 windows) | Clean matched corruption sample (200 windows) |','|---|---:|---:|']
    for key,metric in result['clean_test'].items():
        other=result['clean_matched_sample'][key]
        lines.append(f"| {key} | {metric['flagged']}/{metric['windows']} ({100*metric['rate']:.1f}%) | {other['flagged']}/{other['windows']} ({100*other['rate']:.1f}%) |")
    lines+=['',f"Corruption sensitivity uses the same {cfg['corruption_sample_images']} randomly selected test images and 200 overlapping windows of {cfg['window_images']} for every strength. Original predictions come from saved FP32 test records; only synthetically corrupted images undergo new CPU inference. No labels, AP computations, training or test-based tuning are used. The test dataset was previously used for the historical audit, so these results are not independent external evidence.",'', '| Corruption | Strength | Input detection rate | Balanced confidence | Review confidence |','|---|---:|---:|---:|---:|']
    for row in result['corruptions'].values():
        lines.append(f"| {row['kind']} | {row['strength']} | {100*row['input']['rate']:.1f}% | {100*row['confidence_balanced']['rate']:.1f}% | {100*row['confidence_review']['rate']:.1f}% |")
    labels=['input','confidence_balanced','confidence_review']; lines+=['',f"Weakest tested strength reliably detected (at least {100*cfg['reliable_detection_rate']:.0f}% of sampled windows):",'', '| Corruption | Input | Balanced confidence | Review confidence |','|---|---|---|---|']
    for kind in cfg['corruptions']:
        rows=[row for row in result['corruptions'].values() if row['kind']==kind]
        values=[next((str(row['strength']) for row in rows if row[key]['rate']>=cfg['reliable_detection_rate']), 'none tested') for key in labels]
        lines.append(f"| {kind} | {' | '.join(values)} |")
    lines+=['','Strength is a brightness/dimension multiplier for darkening/downscaling, Gaussian sigma (pixels) for blur, and noise standard deviation in intensity units. The finite tested grid does not determine a continuous minimum shift. Confidence missed mild darkening and downscaling despite input alerts; the noise corruption illustrates the reverse relationship. No guarantee follows for semantic changes, other countries, different capture devices or real-world performance. Alert thresholds are fixed for exactly 250-image windows. Smaller windows report insufficient data.', '', 'Artifacts: [calibration](drift_calibration.json), [frozen reference](drift_reference.json), [test outcomes](drift_demo.json).']
    (root/'drift_demo.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': render()
