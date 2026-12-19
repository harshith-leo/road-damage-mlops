import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import pytest
import yaml

from src.api.app import create_app
from src.api.images import exif_location, severity_for
from src.inference.onnx_detector import OnnxDetector


class FakeDetector(OnnxDetector):
    def __init__(self, path, config):
        self.config = config

    def predict(self, image, *, mode=None, confidence=None):
        threshold = self.thresholds(mode, confidence)["D40"]
        rows = [[10, 10, 30, 30, .7, 3], [2, 2, 8, 8, .1, 3]]
        return np.array([row for row in rows if row[4] >= threshold], dtype=np.float32).reshape(-1, 6)


def jpeg():
    stream = BytesIO()
    Image.new("RGB", (100, 80), "gray").save(stream, format="JPEG")
    return stream.getvalue()


@pytest.fixture
def client(tmp_path):
    for file in Path("configs").glob("*.yaml"):
        if file.name in {"api.yaml", "model.yaml", "inference.yaml"}:
            (tmp_path / file.name).write_bytes(file.read_bytes())
    model = tmp_path / "fixture.onnx"
    model.write_bytes(b"test fixture only")
    inference = yaml.safe_load((tmp_path / "inference.yaml").read_text())
    inference["model_path"] = str(model)
    (tmp_path / "inference.yaml").write_text(yaml.safe_dump(inference))
    metadata = yaml.safe_load((tmp_path / "model.yaml").read_text())
    metadata["onnx_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(metadata))
    api = yaml.safe_load((tmp_path / "api.yaml").read_text())
    api["max_upload_bytes"] = 10000
    api["max_multipart_overhead_bytes"] = 1000
    api["max_image_pixels"] = 10000
    (tmp_path / "api.yaml").write_text(yaml.safe_dump(api))
    with TestClient(create_app(tmp_path, FakeDetector)) as client:
        yield client


def upload(client, path="/predict", data=None, payload=None, content_type="image/jpeg"):
    return client.post(path, files={"file": ("sample.jpg", jpeg() if payload is None else payload, content_type)}, data=data)


def test_contract_and_modes(client):
    info = client.get("/model-info").json()
    assert info["precision"] == "FP32" and len(info["onnx_sha256"]) == 64
    assert info["dataset_tag"] and info["dvc_hash"] and info["mlflow_run_id"]
    assert client.get("/health").json()["status"] == "ok"
    result = upload(client, data={"lat": "19.1", "lon": "72.9"})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["mode"] == "balanced" and body["thresholds"] == info["operating_points"]["balanced"]
    assert body["image_size"] == {"width": 100, "height": 80}
    assert body["location"] == {"latitude": 19.1, "longitude": 72.9, "source": "form"}
    assert len(body["detections"]) == 1
    d = body["detections"][0]
    assert d["class_code"] == "D40" and d["severity_method"] == "heuristic" and d["id"]
    assert d["box_normalized"]["x1"] == pytest.approx(.1)
    for url, data in (("/predict?mode=review", None), ("/predict", {"mode": "review"})):
        review = upload(client, url, data).json()
        assert review["mode"] == "review" and len(review["detections"]) == 2
        assert review["thresholds"] == info["operating_points"]["review"]
    for url, data in (("/predict?confidence=.8", None), ("/predict", {"confidence": ".8"})):
        overridden = upload(client, url, data).json()
        assert overridden["confidence_override"] == .8 and not overridden["detections"]
        assert set(overridden["thresholds"].values()) == {.8}
    assert upload(client).json()["mode"] == "balanced"


@pytest.mark.parametrize("path,data", [("/predict?mode=bad", None), ("/predict?confidence=2", None),
                                          ("/predict?confidence=0", None), ("/predict", {"lat":"1"}),
                                          ("/predict", {"lat":"91", "lon":"0"}),
                                          ("/predict?mode=review", {"mode":"balanced"}),
                                          ("/predict?confidence=.5", {"confidence":".6"})])
def test_invalid_parameters(client, path, data):
    assert upload(client, path, data).status_code == 422


def test_invalid_uploads(client):
    assert client.post("/predict").status_code == 422
    assert upload(client, content_type="text/plain").status_code == 415
    assert upload(client, payload=b"broken").status_code == 422
    assert upload(client, content_type="image/png").status_code == 422
    assert upload(client, payload=b"x" * 10001).status_code == 413
    assert upload(client, payload=b"x" * 20000).status_code == 413
    stream = BytesIO()
    Image.new("RGB", (200, 100)).save(stream, format="JPEG")
    assert upload(client, payload=stream.getvalue()).status_code == 422


def test_gps_and_severity():
    assert exif_location({1:"S", 2:(19, 30, 0), 3:"E", 4:(72, 45, 0)}) == {"latitude":-19.5,"longitude":72.75,"source":"exif"}
    assert exif_location({1:"N", 2:(91, 0, 0), 3:"E", 4:(72, 0, 0)}) is None
    assert exif_location({}) is None
    rules = {"D40":{"medium":.005,"high":.03}}
    assert [severity_for("D40", x, rules) for x in (.001,.005,.03)] == ["low","medium","high"]


def test_cors(client):
    response = client.options("/predict", headers={"Origin":"http://localhost:5173", "Access-Control-Request-Method":"POST"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_exif_fallback_and_form_precedence(client):
    from PIL.TiffImagePlugin import IFDRational
    exif = Image.Exif()
    exif[274] = 6
    exif[34853] = {1: "N", 2: tuple(IFDRational(n) for n in (19, 30, 0)),
                   3: "E", 4: tuple(IFDRational(n) for n in (72, 45, 0))}
    stream = BytesIO()
    Image.new("RGB", (100, 80)).save(stream, format="JPEG", exif=exif)
    payload = stream.getvalue()
    response = upload(client, payload=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image_size"] == {"width": 80, "height": 100}
    assert body["location"] == {"latitude":19.5, "longitude":72.75, "source":"exif"}
    assert upload(client, payload=payload, data={"lat":"0", "lon":"0"}).json()["location"]["source"] == "form"
    assert upload(client).json()["location"] is None
