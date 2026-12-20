# SPDX-License-Identifier: AGPL-3.0-only
"""Generate a deterministic tiny ONNX constant graph for contract smoke tests only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import yaml


def make_dummy(path, metadata_path=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Two boxes and scores, matching the fixed 640 raw YOLO contract.
    raw = np.array([[[128,32],[192,96],[128,38.4],[128,38.4],
                     [0,0],[0,0],[0,0],[.7,.1]]], dtype=np.float32)
    graph = helper.make_graph([helper.make_node('Constant', [], ['output'], value=numpy_helper.from_array(raw))],
                              'ci_dummy_not_trained', [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1,3,640,640])],
                              [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1,8,2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('',17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    if metadata_path is not None:
        metadata = {'model_version':'ci-dummy-not-production','onnx_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'dataset_tag':'synthetic-ci','dvc_hash':'synthetic-ci','mlflow_run_id':'synthetic-ci',
                    'checkpoint_sha256':'synthetic-ci','training_scope':'synthetic-ci'}
        Path(metadata_path).write_text(yaml.safe_dump(metadata), encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--metadata',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.metadata.exists():
        parser.error('Dummy graph and metadata paths must be new')
    make_dummy(args.output,args.metadata)
