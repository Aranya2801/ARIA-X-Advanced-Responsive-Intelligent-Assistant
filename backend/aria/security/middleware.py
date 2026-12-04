from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


class TokenBucket:
    """In-memory token bucket per key. Good for a single process; if you run
    several workers behind a load balancer you'd want Redis instead."""

    def __init__(self, per_minute: int, burst: int | None = None):
        self.rate = per_minute / 60.0
        self.capacity = float(burst or max(per_minute // 4, 5))
        self.buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        now = time.monotonic() if now is None else now
        tokens, last = self.buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens >= 1:
            self.buckets[key] = (tokens - 1, now)
            return True, 0.0
        self.buckets[key] = (tokens, now)
        if len(self.buckets) > 10_000:  # don't grow forever
            self.buckets.clear()
        return False, (1 - tokens) / self.rate


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, per_minute: int):
        super().__init__(app)
        self.bucket = TokenBucket(per_minute)

    async def dispatch(self, request: Request, call_next):
        if not request.url.path.startswith("/api/") or request.url.path == "/api/health":
            return await call_next(request)
        ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
            request.client.host if request.client else "unknown")
        ok, wait = self.bucket.allow(ip)
        if not ok:
            return JSONResponse({"detail": "Too many requests, slow down."}, status_code=429,
                                headers={"Retry-After": str(int(wait) + 1)})
        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # microphone/camera are needed by the UI, so only allow them for our own origin
        resp.headers.setdefault("Permissions-Policy", "microphone=(self), camera=(self), geolocation=()")
        return resp
