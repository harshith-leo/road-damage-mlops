# SPDX-License-Identifier: AGPL-3.0-only
import numpy as np
from src.evaluation.potholes import counts_at


def test_pothole_matching_one_to_one_and_threshold():
    r={"gt_boxes":np.array([[0,0,20,20]]),"gt_cls":np.array([3]),
       "pred_boxes":np.array([[0,0,20,20],[0,0,20,20],[50,50,60,60]]),
       "pred_cls":np.array([3,3,0]),"conf":np.array([.2,.1,.9])}
    assert counts_at([r],.05,.5)["tp"]==1
    assert counts_at([r],.05,.5)["fp"]==1
    assert counts_at([r],.25,.5)["fn"]==1
