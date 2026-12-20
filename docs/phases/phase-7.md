# Phase 7 - Road damage review dashboard

## Plan

Build a small Vite/React/TypeScript application with a map and upload page. Generate API types directly from FastAPI OpenAPI instead of maintaining parallel interfaces. Use Leaflet with standard OpenStreetMap attribution and lazy map mounting. Default to relative API URLs, with a local Vite proxy and optional environment base URL. The static build can later share a container with FastAPI.

Browser EXIF GPS extraction happens on the original JPEG/PNG before any transformation. Preserve original file bytes for the API, provide a map location picker when GPS is absent, and align overlays with the EXIF-oriented preview and normalized API boxes. Display heuristic severity and both operating modes. Unsupported HEIC and size/decode errors receive explicit messages. Show only clearly labeled synthetic rows in public mode and restrict reviews to the seeded sandbox. Local users can review their own stored metadata. Use Vitest for filter and GPS utility tests, and verify typecheck, production build and API integration.

Alternatives considered: manually duplicating the contract risks schema drift. A full GIS platform would add unnecessary complexity for a small map. Original uploads avoid browser re-encoding and associated EXIF loss. No user accounts, additional model experiments or persistence of public uploads.

## Implementation and verification

- The map page displays severity-colored Leaflet markers, popups and a synchronized list. Filters combine severity, current reviewed class and review state. Confirm/reject/relabel calls use the actual review endpoint. All synthetic rows carry an `is_demo` contract field and visible DEMO DATA labels on the markers, popups and list. Review controls follow effective `/model-info` flags.
- Upload uses exifr on the original file in the browser, passes a valid GPS pair explicitly, and opens the location picker on request when GPS is absent. The unchanged JPEG/PNG file reaches the API. Normalized SVG boxes are aligned to the EXIF-oriented image preview. Balanced/review mode is explicit. HEIC/HEIF conversion instructions, upload limit messages and API failures are shown to the user. The browser does not re-encode images. Severity is always labeled heuristic.
- OpenAPI JSON and generated TypeScript contracts are checked in. The generator imports the FastAPI application but does not need model weights because startup is deferred to lifespan. Vite uses a relative same-origin API base by default and proxies API paths to localhost during development and preview. `VITE_API_BASE_URL` can override the base when explicitly needed. `dashboard/dist` is a static build suitable for the future same-container setup.
- OSM uses the standard HTTPS raster tile URL and visible contributor attribution. Tiles load only for the active viewport, with no tile prefetch or offline download. The location picker mounts only on request. Browser caching and referer defaults apply. The optional `VITE_TILE_URL` is configurable. See [OSM tile usage policy](https://operations.osmfoundation.org/policies/tiles/).
- `python -m src.storage.seed_demo` created 12 synthetic detections in the separate demo sandbox. The Chrome production-preview smoke confirmed an actual review PATCH and restored the seed review to pending afterward. A validation photo upload in review mode produced ten boxes, returned the manually selected coordinates to the browser, and the shared map still contained exactly 12 seed rows. The final browser run reported zero JavaScript errors. Desktop and mobile layouts were inspected. OSM requests were intercepted with blank test tiles during automated smoke, so external tile availability was not verified by that test. No screenshots or dataset images were committed. [Browser smoke artifact](../../reports/phase7/browser_smoke.json).

The newest TypeScript 7 package was incompatible with openapi-typescript 7.13.0. Pinning TypeScript 5.9.3 fixed generation. The default Vitest fork pool encountered Windows sandbox EPERM, so the test command uses the threads pool. A Leaflet animation cleanup error during page navigation was fixed by disabling animated pan/zoom and stopping the map before unmount. The final browser smoke passed after the fix.

## Commands

From the repository root:

```powershell
npm --prefix dashboard ci
.\scripts\generate_api_types.ps1
.\.venv\Scripts\python.exe -m src.storage.seed_demo
$env:ROAD_DAMAGE_PUBLIC_DEMO = '1'
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal:

```powershell
npm --prefix dashboard run dev
npm --prefix dashboard run typecheck
npm --prefix dashboard run test
npm --prefix dashboard run build
```

Open `http://127.0.0.1:5173`. To run a local private review workflow, leave `ROAD_DAMAGE_PUBLIC_DEMO` unset and ensure `public_demo: false`. `python -m src.storage.seed_demo --local` can optionally seed labeled examples into the local map. Production preview can be run with `npm --prefix dashboard run preview` and the same local API, without deployment. Reset the public sandbox with `.\scripts\reset_demo.ps1` and rerun the seed command.

## Interview questions

1. Why generate TypeScript API types? The backend OpenAPI schema defines the request and response contract. Regeneration reduces drift between the server and dashboard.
2. Why read EXIF before resizing? Re-encoding with canvas strips metadata, so coordinates must first be extracted and transmitted explicitly. Original-file upload also preserves orientation for the server.
3. Why normalized boxes? Their coordinates represent fractions of the oriented image dimensions, allowing the overlay to scale with the preview without recomputing detections.
4. Why separate public uploads and shared map data? Unauthenticated map browsing must not reveal visitor GPS or metadata. A request-local prediction can be inspected while shared synthetic seed rows support safe review interactions.
5. Why relative API URLs? The same static bundle can call FastAPI in a common-origin deployment, while the development proxy keeps local requests consistent.
6. Why label severity and demo data? Severity is a class/area heuristic and synthetic points are fictional. These labels prevent interpreting the map as an actual infrastructure survey.

Final verification: 46 Python tests passed (the existing HTTPX backend deprecation warning remains), five Vitest tests passed, and TypeScript typecheck and the Vite production build passed. The API and preview smoke processes were stopped. No new training or uncorrupted test inference was performed.
