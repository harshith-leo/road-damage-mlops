# Phase 9 — deployment and portfolio README

## Plan

Package the selected FP32 graph and the existing FastAPI/React application as a single CPU web service. Provide a local Compose command, a hash-verifying public artifact delivery path, an architecture diagram and a final evidence-based README. Preserve the isolated synthetic demo database, request-local GPS and uploads, and the promotion gate. Verify deployment with the real graph, health, model provenance, static dashboard and demo privacy behavior.

Render Free is the first candidate because it supports Docker, offers a public HTTPS endpoint, and does not require a paid compute subscription. Its 512 MB RAM and 0.1 CPU require a constrained container test, including large uploads. Free-tier sleep and ephemeral storage are compatible with a resettable synthetic demo. Hugging Face Docker Spaces currently require a paid plan; the Hub can still host the separate public model artifact. Koyeb has similar RAM/CPU limits. No paid services will be created.

Pitfalls: concurrent decoded images and ONNX workspaces can exceed memory, cold starts can delay requests, and image hashes must match provenance at startup. The public demo must never persist visitor uploads or locations. Avoid uploading dataset images, private runs, secrets or local databases. Public hosting and the model repository require the owner's account access.

Sources: [Render free services](https://render.com/docs/free), [Render compute plans](https://render.com/docs/compute-plans), [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview).

## Local deployment result

The existing real graph passed startup with a 512 MiB memory limit and 0.1 CPU. The initial 20-megapixel synthetic JPEG reached 534,704,128 bytes (509.93 MiB) peak cgroup memory. The public configuration now limits decoded images to 12 megapixels, runs the ORT session with one intra-op thread and rejects concurrent inference with 429 before reading the next multipart body. This preserves model weights, input shape and thresholds. Local non-demo API settings stay unchanged. The final Compose smoke accepted a 640-by-640 JPEG (0.86 s) and a 4000-by-3000 JPEG (2.56 s), rejected 20 megapixels with 422, and peaked at 335,257,600 bytes (319.73 MiB). These are individual synthetic request times under a CPU quota, not Phase 4 benchmark results or hosted latency measurements. Health and dashboard returned 200, seed review succeeded, and visitor GPS did not alter the 12 seed rows. [Saved evidence](../../reports/phase9/local_smoke.json).

## Model publication and Render setup

The graph and checkpoint SHA-256 values match `configs/model.yaml`. `scripts/stage_model.ps1` stages only the two selected weight artifacts, model card, metadata and AGPL license under the ignored `runs/phase9/model-publication` directory. The source repository is the corresponding implementation. Publish this directory to a public Hugging Face model repository with owner account access, record the immutable commit SHA, and use `https://huggingface.co/<owner>/<model>/resolve/<revision>/road_damage.onnx` as the public `MODEL_ARTIFACT` build argument. Docker supports a local path or HTTPS URL through ADD, and verifies exact bytes against the pinned metadata during build and startup. No build secret is required. The local HF CLI currently fails due to its existing Typer incompatibility; the web upload interface avoids modifying the environment.

Render Free supports public HTTPS, 512 MB RAM, 0.1 CPU and 750 free instance-hours per workspace monthly. It sleeps after inactivity and its disk is ephemeral. Use a free Docker web service linked to the GitHub repository, `/health` as the health check, `MODEL_ARTIFACT` set to the revision-pinned public URL, `ROAD_DAMAGE_PUBLIC_DEMO=1`, and manual deploys following successful CI. `render.yaml` is the Blueprint equivalent. Render injects the named environment variable as the Docker build argument. See [Docker builds](https://render.com/docs/docker), [free limits](https://render.com/docs/free) and [health checks](https://render.com/docs/health-checks). The demo has no persistent disk. Real upload data stays request-local, and the UI shows only synthetic map rows. No billable plan has been created.

Hosted verification remains pending owner account access. Verify the public root, `/health`, `/model-info`, explicitly public/retention-off flags and one synthetic JPEG request with GPS. Compare seed row counts before/after, test a seed review, and record URL and outputs before completing Phase 9. Do not claim hosting is live until verified.

## Commands

```powershell
.\scripts\stage_model.ps1
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:7860/health
Invoke-RestMethod http://127.0.0.1:7860/model-info
docker compose exec -T road-damage cat /sys/fs/cgroup/memory.peak
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\python.exe -m src.promotion.gate
npm --prefix dashboard run typecheck
npm --prefix dashboard run test
npm --prefix dashboard run build
```

## Interview questions

1. How do you deploy without shipping training dependencies? Export a fixed ONNX graph, use CPU ORT, and build the React frontend into static files served by FastAPI.
2. Why use an immutable model revision and hash? A host rebuild can reproduce exactly the evaluated bytes. The app refuses a mismatched file.
3. Why limit concurrent predictions? Even one 20 MP decoded image plus ORT allocations nearly exhausted the free memory quota. Admission control bounds simultaneous large allocations before buffering.
4. Why is hosted latency different from a local benchmark? The free CPU quota and cold-start behavior differ from the laptop, so the gate uses the previously recorded fixed hardware protocol.
5. How is the review loop compatible with visitor privacy? Public predictions never create database rows. Reviews modify labeled synthetic seed data. Local opt-in retention supports partial YOLO label export for human verification.
6. Can the model be used to dispatch road repair automatically? Its measured recall and false positives, limited geographic coverage and unvalidated severity require human verification. The portfolio illustrates the pipeline.
Local verification at preparation close: 56 pytest tests passed (one existing Starlette TestClient dependency deprecation warning), Ruff and the promotion gate passed, and dashboard typecheck, five Vitest tests and production build passed. The dashboard includes a link to corresponding AGPL source.
