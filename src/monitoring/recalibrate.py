# SPDX-License-Identifier: AGPL-3.0-only
"""Calibrate only on train/validation, then evaluate the frozen drift rule on test."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import yaml

from src.evaluation.records import read_records, verify_manifest_records
from src.inference.onnx_detector import OnnxDetector
from src.monitoring.demo import corrupt
from src.monitoring.drift import calibrated_reference, histogram_reference, psi
from src.monitoring.reference import ROOT, columns, confidence_columns, hash_file
from src.monitoring.statistics import FEATURES, image_statistics

REPORT = Path('reports/phase6')
CACHE = Path('runs/phase8/drift')
SAVED = Path('runs/phase4/final/fp32')
CLASSES = ['D00', 'D10', 'D20', 'D40']


def paths(split):
    return {Path(line).name: ROOT / line for line in (ROOT / f'india_{split}.txt').read_text().splitlines() if line}


def group_partition(names, fraction, seed):
    groups = json.loads((ROOT/'similarity_groups.json').read_text())['groups']
    groups = [g for g in groups if set(g) & names]
    assert all(set(g) <= names for g in groups)
    random.Random(seed).shuffle(groups)
    n = int(len(groups)*fraction)
    a = sorted(name for g in groups[:n] for name in g)
    b = sorted(name for g in groups[n:] for name in g)
    assert set(a).isdisjoint(b) and set(a+b)==names
    return a,b,{'reference_groups':n,'heldout_groups':len(groups)-n,'reference_images':len(a),'heldout_images':len(b)}


def stats_for(split):
    cache=CACHE/f'{split}_stats.json'
    if cache.exists():
        return json.loads(cache.read_text())
    rows={}
    for name,path in paths(split).items():
        image=cv2.imread(str(path))
        if image is None: raise ValueError(path)
        rows[name]=image_statistics(image)
    cache.write_text(json.dumps(rows))
    return rows


def records_for(split):
    p=SAVED/split/'image_records.npz'
    verify_manifest_records(p,ROOT/f'india_{split}.txt')
    return {row['name']:row for row in read_records(p)}


def windows(names,size,count,seed):
    rng=random.Random(seed)
    return [rng.sample(sorted(names),size) for _ in range(count)]


def input_col(rows,names):
    return columns([rows[name] for name in names],FEATURES)


def confidence_col(rows,names,thresholds):
    return confidence_columns([rows[name] for name in names],thresholds,CLASSES)


def histogram(values,bins):
    return {k:histogram_reference(v,bins) for k,v in values.items()}


def scores_for(reference, windows_, get_columns, smoothing):
    samples={k:[] for k in reference}
    for members in windows_:
        values=get_columns(members)
        for key,baseline in reference.items():
            samples[key].append(psi(baseline,values[key],smoothing) if len(values[key]) else float('nan'))
    return samples


def distribution(scores,thresholds):
    matrix=np.array(list(scores.values())).T
    flags=matrix>=np.array([thresholds[k] for k in scores])
    return {'windows':len(matrix),'any_rate':float((flags.sum(1)>=1).mean()),'two_rate':float((flags.sum(1)>=2).mean()),
            'features':{k:{'median':float(np.nanmedian(v)),'p95':float(np.nanpercentile(v,95)),
                            'p99':float(np.nanpercentile(v,99)),'flag_rate':float(flags[:,i].mean())}
                        for i,(k,v) in enumerate(scores.items())}}


def load_detector(ref):
    cfg=yaml.safe_load(Path('configs/inference.yaml').read_text())
    if hash_file(cfg['model_path'])!=ref['model']['onnx_sha256']:
        raise ValueError('Model hash mismatch')
    cfg.pop('operating_point',None)
    return OnnxDetector(cfg['model_path'],cfg)


def prediction_row(pred):
    return {'conf':pred[:,4], 'pred_cls':pred[:,5].astype(int)}


def train_predictions(names,ref):
    cache=CACHE/'train_holdout_confidence.json'
    if cache.exists():
        data=json.loads(cache.read_text())
        if set(data)==set(names): return {k:{a:np.array(v) for a,v in r.items()} for k,r in data.items()}
    detector=load_detector(ref); train=paths('train'); result={}
    for name in names:
        row=prediction_row(detector.predict(cv2.imread(str(train[name]))))
        result[name]={k:v.tolist() for k,v in row.items()}
    cache.write_text(json.dumps(result)); return {k:{a:np.array(v) for a,v in r.items()} for k,r in result.items()}


def calibrate():
    CACHE.mkdir(parents=True,exist_ok=True); cv2.setNumThreads(1)
    cfg=yaml.safe_load(Path('configs/drift_calibration.yaml').read_text())
    source=REPORT/'drift_reference_v1.json'
    if not source.exists(): source.write_bytes((REPORT/'drift_reference.json').read_bytes())
    ref=json.loads(source.read_text()); bins=ref['config']['psi_bins']; smoothing=ref['config']['psi_smoothing']; seed=cfg['seed']; count=cfg['windows_per_size']
    train=stats_for('train'); val=stats_for('val'); val_pred=records_for('val')
    tr_ref,tr_hold,tr_meta=group_partition(set(train),.8,seed)
    conf_ref,conf_cal,conf_meta=group_partition(set(val),.5,seed)
    diagnostic_ref=histogram(input_col(train,tr_ref),bins)
    old_thresholds={k:v['alert_threshold'] for k,v in ref['input']['India'].items()}
    result={'train_partition':tr_meta,'confidence_partition':conf_meta,'diagnostic_reference':diagnostic_ref,'old_thresholds':old_thresholds,'diagnostics':{},'calibration_by_size':{}}
    train_pred=train_predictions(tr_hold,ref)
    for mode,thresholds in ref['operating_points'].items():
        ref['confidence'][mode]=histogram(confidence_col(val_pred,conf_ref,thresholds),bins)
    for size in cfg['window_sizes']:
        diag={}; calibration={}
        for name,rows,members in [('train_holdout',train,tr_hold),('validation',val,list(val))]:
            w=windows(members,size,count,seed+size)
            scores=scores_for(diagnostic_ref,w,lambda ids:input_col(rows,ids),smoothing)
            diag[name]={'input':distribution(scores,old_thresholds)}
        for name,rows,members in [('train_holdout',train_pred,tr_hold),('validation',val_pred,conf_cal)]:
            w=windows(members,size,count,seed+size)
            for mode,thresholds in ref['operating_points'].items():
                scores=scores_for(ref['confidence'][mode],w,lambda ids:confidence_col(rows,ids,thresholds),smoothing)
                diag[name][f'confidence_{mode}']=distribution(scores,{'confidence':.25,'detections_per_image':.25})
        input_scores=scores_for(ref['input']['India'],windows(val,size,count,seed+size),lambda ids:input_col(val,ids),smoothing)
        calibration['input']=calibrated_reference(ref['input']['India'],input_scores,cfg['percentile'])
        for mode,thresholds in ref['operating_points'].items():
            scores=scores_for(ref['confidence'][mode],windows(conf_cal,size,count,seed+size),lambda ids:confidence_col(val_pred,ids,thresholds),smoothing)
            calibration[f'confidence_{mode}']=calibrated_reference(ref['confidence'][mode],scores,cfg['percentile'])
        result['diagnostics'][str(size)]=diag
        result['calibration_by_size'][str(size)]={k:{a:b['alert_threshold'] for a,b in v.items()} for k,v in calibration.items()}
        if size==cfg['window_images']:
            ref['input']['India']=calibration['input']
            for mode in ref['operating_points']: ref['confidence'][mode]=calibration[f'confidence_{mode}']
    ref['version']='phase8-v2'
    ref['config'].update(min_window_images=cfg['window_images'],window_images=cfg['window_images'],strict_threshold=True,required_flags=cfg['input_required_flags'],confidence_required_flags=cfg['confidence_required_flags'])
    ref['calibration']={'config':cfg,'train_holdout_group_partition':tr_meta,'confidence_validation_partition':conf_meta,'confidence_reference_names_sha256':hashlib.sha256('\n'.join(conf_ref).encode()).hexdigest(),'confidence_calibration_names_sha256':hashlib.sha256('\n'.join(conf_cal).encode()).hexdigest()}
    (REPORT/'drift_reference.json').write_text(json.dumps(ref,indent=2)); (REPORT/'drift_calibration.json').write_text(json.dumps(result,indent=2)); print('Calibration complete; no test stats accessed',flush=True)


def rates(ref,stats,recs,window_members):
    cfg=ref['config']; result={}
    inputs=scores_for(ref['input']['India'],window_members,lambda ids:input_col(stats,ids),cfg['psi_smoothing'])
    for label,scores,baselines,required in [('input',inputs,ref['input']['India'],cfg['required_flags'])]+[(f'confidence_{mode}',scores_for(ref['confidence'][mode],window_members,lambda ids:confidence_col(recs,ids,thresholds),cfg['psi_smoothing']),ref['confidence'][mode],cfg['confidence_required_flags']) for mode,thresholds in ref['operating_points'].items()]:
        thresholds={k:v['alert_threshold'] for k,v in baselines.items()}; matrix=np.array(list(scores.values())).T
        flags=matrix>np.array([thresholds[k] for k in scores]); alerts=(flags.sum(1)>=required);result[label]={'flagged':int(alerts.sum()),'windows':len(alerts),'rate':float(alerts.mean()),'feature_rates':{k:float(flags[:,i].mean()) for i,k in enumerate(scores)}}
    return result


def evaluate():
    CACHE.mkdir(parents=True,exist_ok=True); cv2.setNumThreads(1)
    ref=json.loads((REPORT/'drift_reference.json').read_text()); cfg=yaml.safe_load(Path('configs/drift_calibration.yaml').read_text()); assert ref['version']=='phase8-v2' and ref['calibration']['config']==cfg
    result={'reference_sha256':hash_file(REPORT/'drift_reference.json'),'config':cfg,'test_diagnostics':{},'corruptions':{}}
    diagnostic=json.loads((REPORT/'drift_calibration.json').read_text()); test=stats_for('test'); test_pred=records_for('test'); seed=cfg['seed']; count=cfg['windows_per_size']; size=cfg['window_images']; smoothing=ref['config']['psi_smoothing']
    for n in cfg['window_sizes']:
        w=windows(test,n,count,seed+n); scores=scores_for(diagnostic['diagnostic_reference'],w,lambda ids:input_col(test,ids),smoothing)
        result['test_diagnostics'][str(n)]={'input':distribution(scores,diagnostic['old_thresholds'])}
        for mode,thresholds in ref['operating_points'].items():
            scores=scores_for(ref['confidence'][mode],w,lambda ids:confidence_col(test_pred,ids,thresholds),smoothing)
            result['test_diagnostics'][str(n)][f'confidence_{mode}']=distribution(scores,{'confidence':.25,'detections_per_image':.25})
    members=windows(test,size,count,seed+size); result['clean_test']=rates(ref,test,test_pred,members)
    sample=random.Random(seed).sample(sorted(test),cfg['corruption_sample_images']); members=windows(sample,size,count,seed+size)
    result['clean_matched_sample']=rates(ref,test,test_pred,members); detector=load_detector(ref); files=paths('test')
    images={name:cv2.imread(str(files[name])) for name in sample}
    for kind,strengths in cfg['corruptions'].items():
        for strength in strengths:
            name=f'{kind}_{strength}'; cache=CACHE/f'{name}.json'
            if cache.exists():
                saved=json.loads(cache.read_text()); stats=saved['stats']; recs={k:{a:np.array(v) for a,v in row.items()} for k,row in saved['records'].items()}
            else:
                stats={}; recs={}; rng=np.random.default_rng(seed)
                for image_name,image in images.items():
                    changed=corrupt(image,kind,strength,rng); stats[image_name]=image_statistics(changed); recs[image_name]=prediction_row(detector.predict(changed))
                cache.write_text(json.dumps({'stats':stats,'records':{k:{a:v.tolist() for a,v in row.items()} for k,row in recs.items()}}))
            result['corruptions'][name]={'kind':kind,'strength':strength,**rates(ref,stats,recs,members)}
            print(name,{k:v['rate'] for k,v in result['corruptions'][name].items() if isinstance(v,dict)},flush=True)
            (REPORT/'drift_demo.json').write_text(json.dumps(result,indent=2))
    provenance={'reference_sha256':result['reference_sha256'],'test_manifest_sha256':hash_file(ROOT/'india_test.txt'),
                'original_records_sha256':hash_file(SAVED/'test/image_records.npz'),
                'sample_sha256':hashlib.sha256('\n'.join(sample).encode()).hexdigest(),'config':cfg}
    (REPORT/'drift_demo_provenance.json').write_text(json.dumps(provenance,indent=2))
    print('Clean test',result['clean_test'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['calibrate','evaluate']); args=parser.parse_args(); globals()[args.stage]()
