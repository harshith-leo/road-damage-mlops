# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only prediction service. Start from the repository root with uvicorn."""
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import yaml

from src.api.rate_limit import DemoRateLimit
from src.api.images import InvalidImage, decode_upload, severity_for, valid_coordinates
from src.api.schemas import Detection, DetectionList, Health, Mode, ModelInfo, Prediction, ReviewStatus, ReviewUpdate, Severity, StoredDetection
from src.monitoring.statistics import image_statistics
from src.storage.store import Store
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
    if os.environ.get("ROAD_DAMAGE_PUBLIC_DEMO") == "1":
        config["public_demo"] = True
    if config["public_demo"]:
        config["max_image_pixels"] = min(config["max_image_pixels"], config["demo_max_image_pixels"])
        inference["threads"] = config["demo_inference_threads"]
    provenance = yaml.safe_load((config_root / "model.yaml").read_text(encoding="utf-8-sig"))
    model_path = ROOT / inference["model_path"]

    @asynccontextmanager
    async def lifespan(app):
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != provenance["onnx_sha256"]:
            raise RuntimeError("ONNX file hash differs from pinned model provenance")
        app.state.detector = detector_factory(model_path, inference)
        public = config["public_demo"]
        if public and (ROOT / config["demo_database_path"]).resolve() == (ROOT / config["database_path"]).resolve():
            raise RuntimeError("Public demo database must be separate from local database")
        app.state.store = Store(ROOT / config["demo_database_path" if public else "database_path"],
                                ROOT / config["retained_images_path"] if config["retain_images"] and not public else None)
        app.state.review_writes = config["review_writes_enabled"]
        app.state.model_info = ModelInfo(**provenance, classes=inference["classes"], imgsz=inference["imgsz"],
                                         default_mode=inference["operating_point"], operating_points=inference["operating_points"],
                                         confidence_floor=inference["confidence"], severity_thresholds=config["severity"],
                                         public_demo=public, retain_images=app.state.store.retained_images is not None,
                                         review_writes_enabled=app.state.review_writes)
        yield

    app = FastAPI(title="Road damage detection", version="1.0.0", lifespan=lifespan,
                  description="CPU road damage detections. Severity is a class-and-box-area heuristic.")
    app.add_middleware(UploadLimit, max_bytes=config["max_upload_bytes"] + config["max_multipart_overhead_bytes"])
    if config["public_demo"]:
        app.add_middleware(DemoRateLimit, limits=config["demo_rate_limits"])
    app.add_middleware(CORSMiddleware, allow_origins=config["allowed_origins"], allow_methods=["GET", "POST", "PATCH"],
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
        prediction = Prediction(id=str(uuid4()), model_version=provenance["model_version"], mode=selected_mode,
                                confidence_override=override, thresholds=thresholds,
                                image_size={"width": width, "height": height}, location=location, detections=detections)
        # Public predictions are request-local, including GPS, hash, stats and boxes.
        if not config["public_demo"]:
            stats = await run_in_threadpool(image_statistics, image)
            await run_in_threadpool(request.app.state.store.log, prediction, hashlib.sha256(payload).hexdigest(), stats, image)
        return prediction

    @app.get("/detections", response_model=DetectionList)
    def list_detections(request: Request, bbox: str | None = None, severity: Severity | None = None,
                        status: ReviewStatus | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                        offset: Annotated[int, Query(ge=0)] = 0):
        bounds = None
        if bbox is not None:
            try:
                west, south, east, north = map(float, bbox.split(","))
                if not valid_coordinates(south, west) or not valid_coordinates(north, east) or west > east or south > north:
                    raise ValueError
                bounds = (west, south, east, north)
            except ValueError as error:
                raise HTTPException(422, "bbox must be west,south,east,north with valid ordered coordinates") from error
        return request.app.state.store.list_detections(bounds, severity, status, limit, offset, demo_only=config["public_demo"])

    @app.patch("/detections/{detection_id}/review", response_model=StoredDetection)
    def review_detection(request: Request, detection_id: str, update: ReviewUpdate):
        if not request.app.state.review_writes:
            raise HTTPException(403, "Review writes are disabled")
        result = request.app.state.store.review(detection_id, update.status, update.reviewed_class, demo_only=config["public_demo"])
        if result is None:
            raise HTTPException(404, "Detection not found")
        return result

    static = ROOT / "dashboard/dist"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="dashboard")
    return app


app = create_app()
