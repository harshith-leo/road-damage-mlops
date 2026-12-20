# SPDX-License-Identifier: AGPL-3.0-only
"""Promotion gate using committed validation metrics and stored CPU benchmark evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import yaml


def fraction(value, name):
    if not isinstance(value, (int,float)) or isinstance(value,bool) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError(f"Invalid {name}: expected a finite fraction in [0,1]")
    return float(value)


def benchmark(metrics, root):
    path=root/metrics['benchmark_report']
    raw=path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest()!=metrics['benchmark_sha256']:
        raise ValueError('Stored benchmark file hash mismatch')
    data=json.loads(raw)
    if data['graph_sha256']!=metrics['onnx_sha256']:
        raise ValueError('Benchmark model hash mismatch')
    latency=data['summary']['latency_p50_ms']['median']
    if not isinstance(latency,(int,float)) or isinstance(latency,bool) or not math.isfinite(latency) or latency<=0:
        raise ValueError('Invalid benchmark latency')
    protocol={'cpu':data['cpu'],**{key:data['config'][key] for key in ('imgsz','threads','confidence','nms_iou','max_det','warmup','runs','seed')}}
    return float(latency),protocol


def evaluate(candidate, production, config, root=Path('.')):
    for key in ('schema_version','dataset_tag','dvc_hash','validation_manifest_sha256','evaluation_protocol'):
        if candidate[key]!=production[key]:
            raise ValueError(f'Incomparable promotion metrics: {key}')
    if candidate['schema_version']!=1 or candidate['evaluation_protocol']['split']!='India validation':
        raise ValueError('Unsupported promotion protocol')
    for metrics in (candidate,production):
        for key in ('map50_4','map50_95_4','map50_3','map50_95_3'):
            fraction(metrics['validation'][key],key)
        fraction(metrics['review_d40_recall'],'review_d40_recall')
    latency,protocol=benchmark(candidate,root)
    _,baseline_protocol=benchmark(production,root)
    if protocol!=baseline_protocol:
        raise ValueError('Candidate and production benchmarks use different CPU protocols')
    delta_map=candidate['validation']['map50_95_3']-production['validation']['map50_95_3']
    delta_recall=candidate['review_d40_recall']-production['review_d40_recall']
    checks={'validation_map50_95_3':delta_map>=-float(config['max_map50_95_3_drop'])-1e-12,
            'review_d40_recall':delta_recall>=-float(config['max_review_d40_recall_drop'])-1e-12,
            'cpu_end_to_end_p50':latency<=float(config['max_end_to_end_p50_ms'])}
    return {'passed':all(checks.values()),'checks':checks,'map50_95_3_delta':delta_map,'review_d40_recall_delta':delta_recall,
            'stored_cpu_p50_ms':latency,'cpu_budget_ms':config['max_end_to_end_p50_ms']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=Path('reports/promotion/candidate.json'))
    parser.add_argument('--production',type=Path,default=Path('reports/promotion/production.json'))
    parser.add_argument('--config',type=Path,default=Path('configs/promotion.yaml'))
    args=parser.parse_args()
    try:
        result=evaluate(json.loads(args.candidate.read_text()),json.loads(args.production.read_text()),yaml.safe_load(args.config.read_text()))
    except (KeyError,TypeError,ValueError,OSError) as error:
        print(f'Promotion blocked: {error}')
        return 1
    print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
