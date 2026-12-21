"""Bound POST work before FastAPI buffers or parses the request."""

import asyncio
from collections import deque
from secrets import compare_digest
from threading import BoundedSemaphore
from time import monotonic

from starlette.datastructures import Headers
from starlette.responses import JSONResponse


MAX_BODY = 16 * 1024


class RequestLimits:
    def __init__(self, app):
        self.app = app
        self.slots = BoundedSemaphore(8)
        # One bounded minute of admissions per ASGI worker, including failed auth.
        self.recent = deque(maxlen=300)

    def _admit(self, host, principal, optimize):
        now = monotonic()
        while self.recent and self.recent[0][0] <= now - 60:
            self.recent.popleft()
        if len(self.recent) >= self.recent.maxlen:
            return False
        if sum(row[1] == host for row in self.recent) >= 60:
            return False
        if principal:
            own = [row for row in self.recent if row[2] == principal]
            if len(own) >= 30 or (optimize and sum(row[3] for row in own) >= 5):
                return False
        self.recent.append((now, host, principal, optimize))
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"].rstrip("/")
        if scope["method"] != "POST" and not path.endswith("/metrics"):
            return await self.app(scope, receive, send)

        async def reject(status, reason):
            await JSONResponse({"detail": reason}, status_code=status)(scope, receive, send)

        headers = Headers(scope=scope)
        length = headers.get("content-length")
        if length is not None:
            if len(length) > 10 or not length.isascii() or not length.isdecimal():
                return await reject(400, "Invalid body length")
            if int(length) > MAX_BODY:
                return await reject(413, "Request body too large")

        auth = headers.get("authorization")
        principal = None
        if auth and auth.startswith("Bearer ") and auth.isascii() and len(auth) <= 263:
            for name, secret in scope["app"].state.settings.trusted_clients.items():
                if compare_digest(secret.get_secret_value(), auth[7:]):
                    principal = name
                    break
        host = (scope.get("client") or ("unknown",))[0]
        if not self._admit(host, principal, path.endswith("/optimize")):
            return await reject(429, "Request limit reached")
        if principal is None and (auth is not None or path.endswith(("/optimize", "/feedback"))):
            return await reject(401, "Trusted client required")
        scope.setdefault("state", {})["principal"] = principal
        if not self.slots.acquire(blocking=False):
            return await reject(429, "Busy")

        async def read_body():
            data = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                chunk = message.get("body", b"")
                if len(data) + len(chunk) > MAX_BODY:
                    raise OverflowError
                data.extend(chunk)
                if not message.get("more_body"):
                    return bytes(data)

        try:
            try:
                body = await asyncio.wait_for(read_body(), timeout=5)
            except OverflowError:
                return await reject(413, "Request body too large")
            except asyncio.TimeoutError:
                return await reject(408, "Body read timeout")
            if body is None:
                return

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                chunk, body = body, None
                return {"type": "http.request", "body": chunk, "more_body": False}

            await self.app(scope, replay, send)
        finally:
            self.slots.release()
