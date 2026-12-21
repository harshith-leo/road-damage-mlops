# SPDX-License-Identifier: AGPL-3.0-only
"""Small single-process fixed-window limits for unauthenticated demo writes/inference."""
from threading import Lock
from time import monotonic
from fastapi.responses import JSONResponse


class DemoRateLimit:
    def __init__(self, app, limits):
        self.app, self.limits = app, limits
        self.lock = Lock()
        self.window = -1
        self.global_counts = {}
        self.client_counts = {}
        self.active_predictions = 0

    async def __call__(self, scope, receive, send):
        kind = None
        if scope["type"] == "http":
            path = scope["path"]
            if scope["method"] == "POST" and path == "/predict":
                kind = "predict"
            elif scope["method"] == "PATCH" and path.startswith("/detections/") and path.endswith("/review"):
                kind = "review"
        if kind:
            window = int(monotonic() // self.limits["window_seconds"])
            client = (scope.get("client") or ("unknown", 0))[0]
            key = (kind, client)
            with self.lock:
                if window != self.window:
                    self.window = window
                    self.global_counts.clear()
                    self.client_counts.clear()
                global_count = self.global_counts.get(kind, 0)
                client_count = self.client_counts.get(key, 0)
                rule = self.limits[kind]
                allowed = global_count < rule["global"] and client_count < rule["per_client"]
                busy = kind == "predict" and self.active_predictions >= self.limits["max_inflight_predictions"]
                if allowed and not busy:
                    if kind == "predict":
                        self.active_predictions += 1
                    self.global_counts[kind] = global_count + 1
                    self.client_counts[key] = client_count + 1
            if busy:
                await JSONResponse({"detail": "Demo busy. Try again shortly."}, status_code=429,
                                   headers={"Retry-After": "2"})(scope, receive, send)
                return
            if not allowed:
                await JSONResponse({"detail": "Demo rate limit reached. Try again shortly."}, status_code=429,
                                   headers={"Retry-After": str(self.limits["window_seconds"])})(scope, receive, send)
                return
        try:
            await self.app(scope, receive, send)
        finally:
            if kind == "predict":
                with self.lock:
                    self.active_predictions -= 1
