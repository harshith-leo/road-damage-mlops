# SPDX-License-Identifier: AGPL-3.0-only
import copy
import hashlib
import json
from pathlib import Path
import pytest
from src.promotion.gate import evaluate


@pytest.fixture
def gate_inputs(tmp_path):
    def model(name, latency):
        graph_hash=name*64
        data={'graph_sha256':graph_hash,'cpu':'fixture CPU','config':{'imgsz':640,'threads':4,'confidence':.001,'nms_iou':.7,'max_det':300,'warmup':10,'runs':100,'seed':42},'summary':{'latency_p50_ms':{'median':latency}}}
        path=tmp_path/f'{name}.json'; path.write_text(json.dumps(data))
        return {'schema_version':1,'dataset_tag':'tag','dvc_hash':'data','validation_manifest_sha256':'manifest',
                'evaluation_protocol':{'split':'India validation'},'onnx_sha256':graph_hash,
                'validation':{'map50_4':.27,'map50_95_4':.11,'map50_3':.35,'map50_95_3':.145},
                'review_d40_recall':.575,'benchmark_report':str(path),'benchmark_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    return model('a',28), model('b',29), {'max_map50_95_3_drop':.01,'max_review_d40_recall_drop':.03,'max_end_to_end_p50_ms':50}


def test_pass_and_boundary(gate_inputs):
    candidate,production,config=gate_inputs
    assert evaluate(candidate,production,config)['passed']
    candidate['validation']['map50_95_3']=.135
    candidate['review_d40_recall']=.545
    assert evaluate(candidate,production,config)['passed']


@pytest.mark.parametrize('reason',['map','recall','latency'])
def test_fails_each_gate(gate_inputs,reason):
    candidate,production,config=copy.deepcopy(gate_inputs)
    if reason=='map': candidate['validation']['map50_95_3']=.134
    if reason=='recall': candidate['review_d40_recall']=.544
    if reason=='latency':
        path=Path(candidate['benchmark_report']); data=json.loads(path.read_text()); data['summary']['latency_p50_ms']['median']=51; path.write_text(json.dumps(data)); candidate['benchmark_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    assert not evaluate(candidate,production,config)['passed']


def test_rejects_mismatched_data_and_bad_benchmark(gate_inputs):
    candidate,production,config=gate_inputs
    candidate['dvc_hash']='different'
    with pytest.raises(ValueError,match='Incomparable'): evaluate(candidate,production,config)
    candidate['dvc_hash']=production['dvc_hash']; candidate['benchmark_sha256']='wrong'
    with pytest.raises(ValueError,match='hash mismatch'): evaluate(candidate,production,config)


def test_cli_returns_failure(gate_inputs,tmp_path,monkeypatch):
    from src.promotion.gate import main
    import yaml
    candidate,production,config=gate_inputs
    candidate['review_d40_recall']=.1
    paths=[tmp_path/'candidate.json',tmp_path/'production.json',tmp_path/'gate.yaml']
    paths[0].write_text(json.dumps(candidate)); paths[1].write_text(json.dumps(production)); paths[2].write_text(yaml.safe_dump(config))
    monkeypatch.setattr('sys.argv',['gate','--candidate',str(paths[0]),'--production',str(paths[1]),'--config',str(paths[2])])
    assert main()==1


def test_benchmark_hash_is_line_ending_independent(gate_inputs):
    candidate, production, config = gate_inputs
    path = Path(candidate['benchmark_report'])
    lf = path.read_bytes() + b"\n"
    candidate['benchmark_sha256'] = hashlib.sha256(lf).hexdigest()
    for raw in (lf, lf.replace(b"\n", b"\r\n")):
        path.write_bytes(raw)
        assert evaluate(candidate, production, config)['passed']
