import numpy as np
import pytest

from src.evaluation.bootstrap import ap_weighted


def test_ap_with_image_multiplicity():
    assert ap_weighted(np.array([1, 0]), np.array([2, 1]), 2) == 1.0
    assert ap_weighted(np.array([0, 1]), np.array([1, 2]), 2) == pytest.approx(2/3)
    assert ap_weighted(np.array([1]), np.array([0]), 2) == 0.0
    assert np.isnan(ap_weighted(np.array([0]), np.array([1]), 0))


def test_weighted_ap_matches_expanded_detections():
    from ultralytics.utils.metrics import compute_ap

    tp = np.array([0, 1, 1, 0, 1])
    weights = np.array([2, 3, 0, 1, 2])
    expanded = np.repeat(tp, weights)
    true = expanded.cumsum()
    expected = compute_ap(true / 7, true / np.arange(1, len(expanded) + 1))[0]
    assert ap_weighted(tp, weights, 7) == pytest.approx(expected)

def test_bootstrap_keeps_negatives_and_same_image_groups(tmp_path):
    from src.evaluation.capture import save_records
    from src.evaluation.bootstrap import bootstrap

    records = []
    for code in (0, 1, 2, 3):
        records.append({"name":str(code),"shape":(100,100),
                        "gt_boxes":np.array([[0,0,20,20]],dtype=float),"gt_cls":np.array([code]),
                        "pred_boxes":np.array([[0,0,20,20]],dtype=float),"pred_cls":np.array([code]),
                        "conf":np.array([.8]),"tp":np.ones((1,10),dtype=np.int8)})
    records.append({"name":"negative","shape":(100,100),"gt_boxes":np.empty((0,4)),
                    "gt_cls":np.empty(0,dtype=int),"pred_boxes":np.array([[0,0,20,20]]),
                    "pred_cls":np.array([3]),"conf":np.array([.9]),"tp":np.zeros((1,10),dtype=np.int8)})
    path=tmp_path/"records.npz"
    save_records(path,records)
    result,draws=bootstrap(path,draws=100,seed=42)
    assert result["images"]==5
    assert result["metrics"]["map50_3"]["point"]==pytest.approx((1+1+.5)/3)
    _,again=bootstrap(path,draws=100,seed=42)
    assert np.array_equal(draws,again,equal_nan=True)

def test_record_manifest_includes_empty_images(tmp_path):
    from src.evaluation.capture import verify_manifest_records
    records=tmp_path/"records.npz"
    manifest=tmp_path/"manifest.txt"
    np.savez(records,names=np.array(["a.jpg","b.jpg"]))
    manifest.write_text("images/India/b.jpg\nimages/India/a.jpg\n")
    verify_manifest_records(records,manifest)
    manifest.write_text("images/India/a.jpg\nimages/India/c.jpg\n")
    with pytest.raises(RuntimeError):
        verify_manifest_records(records,manifest)

def test_cluster_bootstrap_group_membership(tmp_path):
    import json
    from src.evaluation.bootstrap import cluster_membership
    path=tmp_path/"groups.json"
    path.write_text(json.dumps({"groups":[["a.jpg","c.jpg"],["b.jpg"],["d.jpg"]]}))
    membership,units=cluster_membership(["a.jpg","b.jpg","c.jpg"],path)
    assert units==2
    assert membership.tolist()==[0,1,0]
    with pytest.raises(ValueError,match="crosses"):
        cluster_membership(["a.jpg","b.jpg"],path)
