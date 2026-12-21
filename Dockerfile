# SPDX-License-Identifier: AGPL-3.0-only
# Build only the static dashboard with Node.
FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 ROAD_DAMAGE_PUBLIC_DEMO=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/runs /app/models /app/dashboard /app/configs \
    && chown -R appuser:appuser /app
COPY requirements.txt LICENSE ./
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser src/api/ ./src/api/
COPY --chown=appuser:appuser src/inference/onnx_detector.py ./src/inference/onnx_detector.py
COPY --chown=appuser:appuser src/monitoring/statistics.py ./src/monitoring/statistics.py
COPY --chown=appuser:appuser src/storage/store.py src/storage/seed_demo.py ./src/storage/
COPY --from=frontend --chown=appuser:appuser /build/dist ./dashboard/dist
ARG MODEL_ARTIFACT=models/road_damage.onnx
ARG MODEL_METADATA=configs/model.yaml
ADD --chown=appuser:appuser ${MODEL_ARTIFACT} ./models/road_damage.onnx
COPY --chown=appuser:appuser ${MODEL_METADATA} ./configs/model.yaml
RUN python -c "import hashlib, pathlib, yaml; assert hashlib.sha256(pathlib.Path('models/road_damage.onnx').read_bytes()).hexdigest() == yaml.safe_load(pathlib.Path('configs/model.yaml').read_text())['onnx_sha256'], 'Model hash mismatch'"
USER 1000
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/health', timeout=3).close()"
CMD ["python", "-m", "src.api.container"]
