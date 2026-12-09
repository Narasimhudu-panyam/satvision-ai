"""ASGI request-body bound to protect multipart parsing from oversized bodies."""

from __future__ import annotations

from typing import Any

_TOO_LARGE_BODY = b'{"detail":"request body exceeds the configured limit"}'


class RequestBodyLimitMiddleware:
    """Reject oversized bodies before FastAPI/Starlette parses uploaded files."""

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        length = headers.get(b"content-length")
        if length is not None:
            try:
                if int(length) > self.max_bytes:
                    await self._send_rejection(send)
                    return
            except ValueError:
                await self._send_rejection(send)
                return

        total = 0
        too_large = False
        response_started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal total, too_large
            message = await receive()
            if message.get("type") == "http.request":
                total += len(message.get("body", b""))
                if total > self.max_bytes:
                    too_large = True
                    return {"type": "http.disconnect"}
            return message

        async def limited_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if too_large:
                if message.get("type") == "http.response.start" and not response_started:
                    response_started = True
                    await self._send_rejection(send)
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except Exception:
            if not too_large:
                raise
            if not response_started:
                await self._send_rejection(send)

    @staticmethod
    async def _send_rejection(send: Any) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_TOO_LARGE_BODY)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": _TOO_LARGE_BODY})
