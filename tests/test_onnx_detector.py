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
