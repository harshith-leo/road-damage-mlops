# SPDX-License-Identifier: AGPL-3.0-only
import numpy as np

from src.inference.onnx_detector import decode, letterbox


def test_letterbox_and_decode_classwise_nms():
    image = np.zeros((100,200,3),np.uint8)
    blob,gain,pad=letterbox(image,640)
    assert blob.shape==(1,3,640,640)
    assert gain==3.2 and pad==(0,160)
    raw=np.array([[[320,320,320],[320,320,320],[64,64,64],[64,64,64],
                   [.9,.8,0],[0,0,0],[0,0,0],[0,0,.7]]],dtype=np.float32)
    boxes=decode(raw,(100,200),gain,pad,.1,.7,300)
    assert len(boxes)==2
    assert np.allclose(boxes[:,:4],[[90,40,110,60],[90,40,110,60]])
    assert boxes[:,5].tolist()==[0,3]


def test_ranked_matching_prevents_duplicate_true_positives():
    from src.evaluation.onnx_eval import match_detections
    gt = np.array([[0, 0, 10, 10]], dtype=np.float32)
    pred = np.array([[0, 0, 10, 10, .9, 3], [0, 0, 10, 10, .8, 3],
                     [0, 0, 10, 10, .7, 0]], dtype=np.float32)
    matches = match_detections(gt, np.array([3]), pred)
    assert matches[0].all()
    assert not matches[1:].any()
    assert not match_detections(gt[:0], np.array([]), pred).any()


def test_operating_points_include_tied_confidences():
    from src.evaluation.operating_points import curve, metrics_at
    data = {"names": np.array(["a", "b"]), "gt_cls": np.array([3, 3]), "pred_cls": np.array([3, 3, 3]),
            "conf": np.array([.8, .5, .5]), "tp": np.array([[1], [0], [1]])}
    c = curve(data, 3)
    assert c["threshold"].tolist() == [1., .8, .5]
    assert c["tp"].tolist() == [0, 1, 2]
    result = metrics_at(data, 3, .5)
    assert result["recall"] == 1
    assert result["fp_per_image"] == .5
