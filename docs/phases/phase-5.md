# Phase 5 - FastAPI service

## Plan

Load the selected FP32 ONNX graph once at application startup, verify its hash against the model provenance, and share the CPU-only detector across requests. Use typed response schemas and an explicit request-level mode or confidence override. Keep per-request configuration independent to avoid concurrent requests changing each other's operating point. Decode only bounded JPEG/PNG uploads, apply EXIF orientation, and use supplied coordinates or optional EXIF GPS. Severity is a configurable heuristic based on class and normalized box area. No permanent image or detection storage is added in this phase; metadata persistence belongs to Phase 6.

Alternatives considered: PyTorch serving is heavier and conflicts with CPU-only deployment; loading the graph per request adds avoidable latency. Treat client filenames and MIME types as untrusted, verify actual image format and dimensions, reject invalid/mismatched coordinate pairs, and limit multipart size. Return the exact thresholds and provenance for reproducibility. CORS uses an explicit origin allowlist.

## Implementation and commands

The API accepts JPEG and PNG uploads up to 10 MiB and 20 million pixels. A bounded multipart body protects against oversized uploads before parsing. Pillow checks the actual format and decodes the image, applies EXIF orientation, and extracts optional GPS. Explicit coordinates must be supplied as a valid pair and take precedence over EXIF. The decoded RGB image is converted to BGR for the shared detector. Uploads are closed after reading and no image or prediction is permanently stored. The multipart parser may use short-lived OS temporary files for large uploads.

The default `balanced` mode is configured in `configs/inference.yaml`. `review` lowers the applicable per-class thresholds. `confidence` overrides all four thresholds within [0.001, 1]. Values may be provided in query or form fields. Conflicting values are rejected. All requests preserve the original 0.001 NMS confidence floor and use post-NMS per-class filtering, consistent with Phase 4 metrics. `/model-info` exposes the verified ONNX SHA-256, version, DVC hash, dataset tag, MLflow run and operating thresholds. Startup fails on a graph hash mismatch.

Severity is a heuristic. An example D40 box taking 1% of the image area is medium severity under the configured 0.5% medium and 3% high limits. Pixel boxes and normalized boxes describe the EXIF-oriented image. Detection UUIDs identify individual returned detections. Metadata persistence and review are Phase 6 tasks.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/model-info
curl.exe -F "file=@data/prepared/images/India/India_004600.jpg" -F "mode=review" http://127.0.0.1:8000/predict
curl.exe -F "file=@data/prepared/images/India/India_004600.jpg" "http://127.0.0.1:8000/predict?confidence=0.25"
.\.venv\Scripts\python.exe -m pytest -q
```

Actual ASGI smoke test on the local selected FP32 graph returned HTTP 200 for both modes, four balanced and ten review detections on one 720-square validation image. PyTorch was absent from the service process. See [smoke artifact](../../reports/phase5/smoke.json). No new model training or test inference was performed.

## Interview questions

1. Why load ONNX once? Session construction performs graph optimization and allocates runtime resources. A long-lived CPU session avoids this per-request cost.
2. Why include model hash and DVC/MLflow identifiers? They identify the exact executable graph, training dataset and experiment that produced a detection.
3. How are mode overrides concurrency-safe? Each call resolves an independent threshold mapping and never changes the shared configuration.
4. Why check MIME, actual format, byte size and pixel count? A compressed upload can claim a false type or expand into a large decoded array. Checking all limits protects the service.
5. Why normalize boxes? A box [10, 20, 50, 60] in a 100 by 100 image becomes [0.1, 0.2, 0.5, 0.6], allowing proportional rendering after image resizing.
6. Why call severity a heuristic? Class and image-relative area are transparent proxy signals. Distance, physical depth and camera perspective are unknown, and severity was never trained or validated against physical measurements.

Final verification: 40 pytest tests passed. Starlette emitted one deprecation warning about the installed HTTPX test client backend. Runtime dependencies were already installed and pinned without changing the CUDA environment. The graph and all dataset images remain local and ignored by Git.
