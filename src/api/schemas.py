# SPDX-License-Identifier: AGPL-3.0-only
"""Typed service response contracts."""
from typing import Literal
from pydantic import BaseModel, model_validator

Mode = Literal["balanced", "review"]


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class ImageSize(BaseModel):
    width: int
    height: int


class Location(BaseModel):
    latitude: float
    longitude: float
    source: Literal["form", "exif"]


class Detection(BaseModel):
    id: str
    class_code: str
    confidence: float
    box_pixels: Box
    box_normalized: Box
    severity: Literal["low", "medium", "high"]
    severity_method: Literal["heuristic"] = "heuristic"


class Prediction(BaseModel):
    id: str
    model_version: str
    mode: Mode
    confidence_override: float | None
    thresholds: dict[str, float]
    image_size: ImageSize
    location: Location | None
    detections: list[Detection]


class ModelInfo(BaseModel):
    model_version: str
    onnx_sha256: str
    dataset_tag: str
    dvc_hash: str
    mlflow_run_id: str
    checkpoint_sha256: str
    training_scope: str
    precision: Literal["FP32"] = "FP32"
    classes: list[str]
    imgsz: int
    default_mode: Mode
    operating_points: dict[str, dict[str, float]]
    confidence_floor: float
    severity_method: Literal["heuristic"] = "heuristic"
    severity_thresholds: dict[str, dict[str, float]]
    public_demo: bool
    retain_images: bool
    review_writes_enabled: bool


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str


ReviewStatus = Literal["pending", "confirmed", "rejected", "relabelled"]
Severity = Literal["low", "medium", "high"]
DamageClass = Literal["D00", "D10", "D20", "D40"]


class ReviewUpdate(BaseModel):
    status: ReviewStatus
    reviewed_class: DamageClass | None = None

    @model_validator(mode="after")
    def check_class(self):
        if (self.status == "relabelled") != (self.reviewed_class is not None):
            raise ValueError("reviewed_class is required only for relabelled status")
        return self


class StoredDetection(Detection):
    is_demo: bool
    prediction_id: str
    timestamp: str
    model_version: str
    lat: float | None
    lon: float | None
    review_status: ReviewStatus
    reviewed_class: DamageClass | None
    reviewed_at: str | None
    image_retained: bool


class DetectionList(BaseModel):
    total: int
    items: list[StoredDetection]
