"""Typed service response contracts."""
from typing import Literal
from pydantic import BaseModel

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


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
