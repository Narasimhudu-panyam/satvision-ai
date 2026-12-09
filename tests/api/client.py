"""Synchronous bridge to HTTPX ASGITransport without Starlette TestClient."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from threading import Event, Thread
from types import TracebackType
from typing import Any, Self

import httpx
from fastapi import FastAPI


class LocalAPIClient:
    """Run an ASGI app and its lifespan on a private asyncio thread."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self._run, name="satvision-test-api", daemon=True)
        self.ready = Event()
        self.startup_error: Exception | None = None
        self.client: httpx.AsyncClient | None = None
        self.lifespan: Any = None

    def __enter__(self) -> Self:
        self.thread.start()
        if not self.ready.wait(20):
            raise TimeoutError("test API lifespan did not start")
        if self.startup_error is not None:
            raise self.startup_error
        return self

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._startup())
        except Exception as exc:  # noqa: BLE001 - relay startup failure to the test thread
            self.startup_error = exc
            self.ready.set()
            self.loop.close()
            return
        self.ready.set()
        self.loop.run_forever()
        self.loop.close()

    async def _startup(self) -> None:
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
            timeout=60.0,
        )

    async def _shutdown(self) -> None:
        assert self.client is not None
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        if self.client is None:
            raise RuntimeError("test client is not running")
        future: Future[httpx.Response] = asyncio.run_coroutine_threadsafe(
            self.client.request(method, url, **kwargs), self.loop
        )
        return future.result(timeout=70)

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("DELETE", url, **kwargs)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        future = asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop)
        future.result(timeout=70)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=10)
