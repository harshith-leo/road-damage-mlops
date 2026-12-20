# SPDX-License-Identifier: AGPL-3.0-only
"""Test frozen alerts across randomized windows and a finite corruption-strength grid."""
import json
from pathlib import Path
import random
import cv2
import numpy as np
from src.monitoring.demo import corrupt
from src.monitoring.reference import ROOT, columns, confidence_columns
from src.monitoring.statistics import FEATURES, image_statistics
from src.monitoring.drift import compare
from src.evaluation.records import read_records


def run():
    root = Path('reports/phase6')
    ref = json.loads((root/'drift_reference_v1.json').read_text())
    cfg = ref['config']
    paths = [ROOT/line for line in (ROOT/'india_test.txt').read_text().splitlines() if line]
    saved = {row['name']:row for row in read_records('runs/phase4/final/fp32/test/image_records.npz')}
    cv2.setNumThreads(1)
    stats = {p.name:image_statistics(cv2.imread(str(p))) for p in paths}
    windows = []
    rng = random.Random(cfg['seed'])
    for repeat in range(10):
        shuffled = paths.copy(); rng.shuffle(shuffled)
        for start in range(0,len(shuffled)-99,100):
            sample = shuffled[start:start+100]
            inputs=columns([stats[p.name] for p in sample],FEATURES)
            confidence=confidence_columns([saved[p.name] for p in sample],ref['operating_points']['balanced'],['D00','D10','D20','D40'])
            windows.append({'input':compare(ref['input']['India'],inputs,cfg,100),'confidence_proxy':compare(ref['confidence']['balanced'],confidence,cfg,100)})
    sample=random.Random(cfg['seed']).sample(paths,cfg['demo_images'])
    images=[cv2.imread(str(p)) for p in sample]
    grid={'darkening':[.95,.90,.8,.7,.55], 'blur':[.25,.5,1,1.5,2], 'noise':[2,5,10,15,18], 'downscaling':[.95,.9,.8,.65,.5]}
    results={}
    for kind, strengths in grid.items():
        results[kind]=[]
        for strength in strengths:
            noise_rng=np.random.default_rng(cfg['seed'])
            observations=columns([image_statistics(corrupt(image,kind,strength,noise_rng)) for image in images],FEATURES)
            result=compare(ref['input']['India'],observations,cfg,len(images)); results[kind].append({'strength':strength,**result})
            print(kind,strength,result['status'],flush=True)
    out={'windows':len(windows),'window_size':100,'repeats':10,'images':len(paths),'input_flagged':sum(w['input']['status']=='shifted' for w in windows),'confidence_flagged':sum(w['confidence_proxy']['status']=='shifted' for w in windows),'thresholds':{k:v['alert_threshold'] for k,v in ref['input']['India'].items()},'confidence_threshold':cfg['psi_threshold'],'strength_grid':results,'weakest_flagged':{k:next((r['strength'] for r in rows if r['status']=='shifted'),None) for k,rows in results.items()},'normal_windows':windows}
    (root/'drift_followup.json').write_text(json.dumps(out,indent=2)); print({k:v for k,v in out.items() if k not in ('normal_windows','strength_grid')},flush=True)

if __name__=='__main__': run()
