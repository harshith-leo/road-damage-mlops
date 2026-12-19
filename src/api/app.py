"""CPU-only prediction service. Start from the repository root with uvicorn."""
from contextlib import asynccontextmanager
import hashlib
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import yaml

from src.api.images import InvalidImage, decode_upload, severity_for, valid_coordinates
from src.api.schemas import Detection, Health, Mode, ModelInfo, Prediction
from src.inference.onnx_detector import OnnxDetector

ROOT = Path(__file__).resolve().parents[2]


class UploadLimit:
    """Bound multipart bytes before parsing, including chunked requests."""
    def __init__(self, app, max_bytes):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/predict":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await JSONResponse({"detail": "Multipart request too large"}, status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def combine(query_value, form_value, name, default=None):
    if query_value is not None and form_value is not None and query_value != form_value:
        raise HTTPException(422, f"Conflicting query and form values for {name}")
    return query_value if query_value is not None else form_value if form_value is not None else default


def create_app(config_root=ROOT / "configs", detector_factory=OnnxDetector):
    inference = yaml.safe_load((config_root / "inference.yaml").read_text(encoding="utf-8-sig"))
    config = yaml.safe_load((config_root / "api.yaml").read_text(encoding="utf-8-sig"))
    provenance = yaml.safe_load((config_root / "model.yaml").read_text(encoding="utf-8-sig"))
    model_path = ROOT / inference["model_path"]

    @asynccontextmanager
    async def lifespan(app):
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != provenance["onnx_sha256"]:
            raise RuntimeError("ONNX file hash differs from pinned model provenance")
        app.state.detector = detector_factory(model_path, inference)
        app.state.model_info = ModelInfo(**provenance, classes=inference["classes"], imgsz=inference["imgsz"],
                                         default_mode=inference["operating_point"], operating_points=inference["operating_points"],
                                         confidence_floor=inference["confidence"], severity_thresholds=config["severity"])
        yield

    app = FastAPI(title="Road damage detection", version="1.0.0", lifespan=lifespan,
                  description="CPU road damage detections. Severity is a class-and-box-area heuristic.")
    app.add_middleware(UploadLimit, max_bytes=config["max_upload_bytes"] + config["max_multipart_overhead_bytes"])
    app.add_middleware(CORSMiddleware, allow_origins=config["allowed_origins"], allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.get("/health", response_model=Health)
    def health(request: Request):
        return Health(status="ok", model_version=request.app.state.model_info.model_version)

    @app.get("/model-info", response_model=ModelInfo)
    def model_info(request: Request):
        return request.app.state.model_info

    @app.post("/predict", response_model=Prediction)
    async def predict(request: Request, file: Annotated[UploadFile, File()],
                      lat: Annotated[float | None, Form()] = None, lon: Annotated[float | None, Form()] = None,
                      mode: Annotated[Mode | None, Query()] = None,
                      form_mode: Annotated[Mode | None, Form(alias="mode")] = None,
                      confidence: Annotated[float | None, Query(ge=inference["confidence"], le=1)] = None,
                      form_confidence: Annotated[float | None, Form(alias="confidence", ge=inference["confidence"], le=1)] = None):
        selected_mode = combine(mode, form_mode, "mode", inference["operating_point"])
        override = combine(confidence, form_confidence, "confidence")
        if (lat is None) != (lon is None) or (lat is not None and not valid_coordinates(lat, lon)):
            raise HTTPException(422, "Supply both valid lat and lon or neither")
        if file.content_type not in ("image/jpeg", "image/png"):
            raise HTTPException(415, "Only JPEG and PNG images are supported")
        try:
            payload = await file.read(config["max_upload_bytes"] + 1)
        finally:
            await file.close()
        if len(payload) > config["max_upload_bytes"]:
            raise HTTPException(413, "Image exceeds byte limit")
        try:
            image, gps = await run_in_threadpool(decode_upload, payload, file.content_type, config["max_image_pixels"])
        except InvalidImage as error:
            raise HTTPException(422, str(error)) from error
        location = {"latitude": lat, "longitude": lon, "source": "form"} if lat is not None else gps
        detector = request.app.state.detector
        thresholds = detector.thresholds(selected_mode, override)
        rows = await run_in_threadpool(detector.predict, image, mode=selected_mode, confidence=override)
        height, width = image.shape[:2]
        detections = []
        for x1, y1, x2, y2, score, class_id in rows:
            code = inference["classes"][int(class_id)]
            pixels = dict(zip(("x1", "y1", "x2", "y2"), map(float, (x1, y1, x2, y2))))
            normalized = dict(zip(pixels, (float(x1 / width), float(y1 / height), float(x2 / width), float(y2 / height))))
            area = max(0, normalized["x2"] - normalized["x1"]) * max(0, normalized["y2"] - normalized["y1"])
            detections.append(Detection(id=str(uuid4()), class_code=code, confidence=float(score), box_pixels=pixels,
                                        box_normalized=normalized, severity=severity_for(code, area, config["severity"])))
        return Prediction(model_version=provenance["model_version"], mode=selected_mode, confidence_override=override,
                          thresholds=thresholds, image_size={"width": width, "height": height}, location=location,
                          detections=detections)

    return app


app = create_app()
