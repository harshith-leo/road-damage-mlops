# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image
from fastapi.testclient import TestClient
import pytest
import yaml

from src.api.app import create_app
from src.api.images import exif_location, severity_for
from src.inference.dummy import make_dummy



def jpeg():
    stream = BytesIO()
    Image.new("RGB", (100, 80), "gray").save(stream, format="JPEG")
    return stream.getvalue()


@pytest.fixture
def service_config(tmp_path):
    for file in Path("configs").glob("*.yaml"):
        if file.name in {"api.yaml", "model.yaml", "inference.yaml"}:
            (tmp_path / file.name).write_bytes(file.read_bytes())
    model = tmp_path / "fixture.onnx"
    make_dummy(model, tmp_path / "model.yaml")
    inference = yaml.safe_load((tmp_path / "inference.yaml").read_text())
    inference["model_path"] = str(model)
    (tmp_path / "inference.yaml").write_text(yaml.safe_dump(inference))
    api = yaml.safe_load((tmp_path / "api.yaml").read_text())
    api["database_path"] = str(tmp_path / "predictions.db")
    api["demo_database_path"] = str(tmp_path / "demo.db")
    api["retained_images_path"] = str(tmp_path / "retained")
    api["max_upload_bytes"] = 10000
    api["max_multipart_overhead_bytes"] = 1000
    api["max_image_pixels"] = 10000
    (tmp_path / "api.yaml").write_text(yaml.safe_dump(api))
    return tmp_path


@pytest.fixture
def client(service_config):
    with TestClient(create_app(service_config)) as client:
        yield client


def upload(client, path="/predict", data=None, payload=None, content_type="image/jpeg"):
    return client.post(path, files={"file": ("sample.jpg", jpeg() if payload is None else payload, content_type)}, data=data)


def test_contract_and_modes(client):
    info = client.get("/model-info").json()
    assert info["precision"] == "FP32" and len(info["onnx_sha256"]) == 64
    assert info["dataset_tag"] and info["dvc_hash"] and info["mlflow_run_id"]
    assert not info["retain_images"] and info["review_writes_enabled"]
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
    assert body["detections"][0]["box_normalized"]["x1"] == pytest.approx(0 / 80, abs=1e-6)
    assert body["detections"][0]["box_normalized"]["y1"] == pytest.approx(20 / 100)
    assert body["location"] == {"latitude":19.5, "longitude":72.75, "source":"exif"}
    assert upload(client, payload=payload, data={"lat":"0", "lon":"0"}).json()["location"]["source"] == "form"
    assert upload(client).json()["location"] is None


def test_review_metadata_and_filters(client, service_config):
    from src.storage.store import Store
    response = upload(client, data={"lat":"19.1", "lon":"72.9"}).json()
    detection = response["detections"][0]
    path = f"/detections/{detection['id']}/review"
    listed = client.get("/detections", params={"bbox":"72,19,73,20", "severity":"high", "status":"pending"}).json()
    assert listed["total"] == 1 and listed["items"][0]["prediction_id"] == response["id"]
    assert client.get("/detections", params={"bbox":"0,0,1,1"}).json()["total"] == 0
    assert client.get("/detections?bbox=oops").status_code == 422
    assert client.patch(path, json={"status":"relabelled"}).status_code == 422
    assert client.patch(path, json={"status":"confirmed", "reviewed_class":"D20"}).status_code == 422
    updated = client.patch(path, json={"status":"relabelled", "reviewed_class":"D20"}).json()
    assert updated["review_status"] == "relabelled" and updated["reviewed_class"] == "D20" and updated["reviewed_at"]
    assert not updated["image_retained"]
    assert client.get("/detections?status=relabelled").json()["total"] == 1
    assert client.patch("/detections/unknown/review", json={"status":"confirmed"}).status_code == 404
    assert client.patch(path, json={"status":"pending"}).json()["reviewed_at"] is None
    store = Store(service_config / "predictions.db")
    with store.connect() as db:
        row = db.execute("SELECT * FROM predictions").fetchone()
        assert row["image_hash"] == hashlib.sha256(jpeg()).hexdigest()
        assert row["width"] == 100 and row["height"] == 80 and row["n_detections"] == 1
        assert row["brightness"] > 0 and row["contrast"] == 0 and row["blur"] == 0
    assert not (service_config / "retained").exists()


def test_opt_in_review_export_and_public_demo(service_config):
    from src.storage.store import Store
    from src.storage.export_reviewed import export_reviewed
    from src.storage.reset_demo import reset_demo
    path = service_config / "api.yaml"
    config = yaml.safe_load(path.read_text())
    with TestClient(create_app(service_config)) as client:
        first = upload(client).json()["detections"][0]["id"]
        assert client.patch(f"/detections/{first}/review", json={"status":"confirmed"}).status_code == 200
    config["retain_images"] = True
    path.write_text(yaml.safe_dump(config))
    with TestClient(create_app(service_config)) as client:
        rows = upload(client, "/predict?mode=review").json()["detections"]
        assert client.patch(f"/detections/{rows[0]['id']}/review", json={"status":"relabelled", "reviewed_class":"D20"}).status_code == 200
        assert client.patch(f"/detections/{rows[1]['id']}/review", json={"status":"rejected"}).status_code == 200
    store = Store(config["database_path"], config["retained_images_path"])
    output = service_config / "export"
    summary = export_reviewed(store, output)
    assert summary["reviewed"] == 3 and summary["exported"] == 1
    assert summary["skipped_not_retained"] == 1 and summary["skipped_rejected"] == 1
    image_hash = hashlib.sha256(jpeg()).hexdigest()
    assert (output / "images" / f"{image_hash}.png").exists()
    assert (output / "labels" / f"{image_hash}.txt").read_text().split()[0] == "2"
    assert list(map(float, (output / "labels" / f"{image_hash}.txt").read_text().split()[1:])) == pytest.approx([.2,.25,.2,.25])
    with pytest.raises(ValueError):
        export_reviewed(store, output)
    config["public_demo"] = True
    path.write_text(yaml.safe_dump(config))
    from src.storage.seed_demo import seed
    demo_store = Store(config["demo_database_path"])
    assert seed(demo_store, config["demo_max_rows"]) == 12
    assert seed(demo_store, config["demo_max_rows"]) == 12
    with pytest.raises(ValueError):
        seed(demo_store, 5)
    with TestClient(create_app(service_config)) as client:
        result = upload(client, data={"lat":"19.1", "lon":"72.9"}).json()
        assert result["location"]["latitude"] == 19.1
        detection = result["detections"][0]["id"]
        info = client.get("/model-info").json()
        assert info["public_demo"] and not info["retain_images"] and info["review_writes_enabled"]
        listing = client.get("/detections").json()
        assert listing["total"] == 12 and all(row["is_demo"] for row in listing["items"])
        assert client.patch(f"/detections/{detection}/review", json={"status":"confirmed"}).status_code == 404
        assert client.patch("/detections/demo-detection-0/review", json={"status":"confirmed"}).status_code == 200
        with demo_store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 12
        assert reset_demo(config) == 12
        assert client.get("/detections").json()["total"] == 0
    assert store.list_detections()["total"] == 3


def test_portrait_pixel_orientation():
    from src.api.images import decode_upload
    source = Image.new("RGB", (100, 80), "black")
    source.paste((255, 0, 0), (0, 0, 20, 20))
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    source.save(buffer, format="JPEG", exif=exif, quality=100)
    pixels, _ = decode_upload(buffer.getvalue(), "image/jpeg", 10000)
    assert pixels.shape == (100, 80, 3)
    assert pixels[10, 70, 2] > 240 and pixels[10, 10, 2] < 10


def test_demo_rate_limit_and_legacy_rows(service_config):
    from src.storage.store import Store
    from src.storage.seed_demo import seed
    path = service_config / "api.yaml"
    config = yaml.safe_load(path.read_text())
    config["database_path"], original = config["demo_database_path"], config["database_path"]
    path.write_text(yaml.safe_dump(config))
    with TestClient(create_app(service_config)) as client:
        legacy_id = upload(client, data={"lat":"19.1","lon":"72.9"}).json()["detections"][0]["id"]
    config["database_path"] = original
    config["public_demo"] = True
    config["demo_rate_limits"]["predict"]["per_client"] = 1
    config["demo_rate_limits"]["review"]["per_client"] = 2
    path.write_text(yaml.safe_dump(config))
    seed(Store(config["demo_database_path"]), 100)
    with TestClient(create_app(service_config)) as client:
        assert client.get("/detections").json()["total"] == 12
        assert upload(client).status_code == 200
        assert upload(client).status_code == 429
        assert client.patch(f"/detections/{legacy_id}/review",json={"status":"confirmed"}).status_code == 404
        assert client.patch("/detections/demo-detection-1/review",json={"status":"confirmed"}).status_code == 200
        assert client.patch("/detections/demo-detection-1/review",json={"status":"rejected"}).status_code == 429


@pytest.mark.real_model
@pytest.mark.skipif(not Path("models/road_damage.onnx").exists(), reason="local real model absent")
def test_real_model_cpu_contract(service_config):
    for name in ("model.yaml", "inference.yaml"):
        (service_config/name).write_bytes((Path("configs")/name).read_bytes())
    with TestClient(create_app(service_config)) as client:
        response=upload(client)
        assert response.status_code==200
        assert response.json()["model_version"]==client.get("/model-info").json()["model_version"]


def test_demo_concurrency_limit():
    import asyncio
    from src.api.rate_limit import DemoRateLimit

    async def check():
        entered = asyncio.Event()
        release = asyncio.Event()
        messages = []

        async def endpoint(scope, receive, send):
            entered.set()
            await release.wait()

        async def receive():
            raise AssertionError("Busy request must be rejected before reading its body")

        async def send(message):
            messages.append(message)

        limits = {"window_seconds": 60, "max_inflight_predictions": 1,
                  "predict": {"global": 60, "per_client": 6}}
        app = DemoRateLimit(endpoint, limits)
        scope = {"type": "http", "method": "POST", "path": "/predict", "client": ("test", 0)}
        first = asyncio.create_task(app(scope, receive, send))
        await entered.wait()
        await app(scope, receive, send)
        assert messages[0]["status"] == 429
        release.set()
        await first
        assert app.active_predictions == 0
        await app(scope, receive, send)
        assert app.active_predictions == 0

    asyncio.run(check())
