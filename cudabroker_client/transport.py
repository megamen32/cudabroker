from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ClientConfig

log = logging.getLogger(__name__)


@dataclass
class TransportResponse:
    ok: bool
    data: dict[str, Any]
    local_mode: bool = False


class BrokerTransport:
    """Small synchronous HTTP transport used by the sync client API."""

    def __init__(self, config: ClientConfig | None = None):
        self.config = config or ClientConfig()
        self.local_mode = False
        self._last_warning = 0.0

    def _warn(self, exc: Exception) -> None:
        now = time.time()
        if now - self._last_warning > 60:
            if self.config.unix_socket:
                log.warning("scoped cudabroker socket unavailable; refusing fallback: %s", exc)
            else:
                log.warning("cudabroker unavailable, switching to local_mode: %s", exc)
            self._last_warning = now

    def post(self, path: str, payload: dict[str, Any]) -> TransportResponse:
        try:
            options = {}
            url = self.config.url
            if self.config.unix_socket:
                # HTTP is framed over this exact Unix socket; never use a TCP
                # URL, inherited proxy or retry route in this transport mode.
                options = {"transport": httpx.HTTPTransport(uds=self.config.unix_socket),
                           "trust_env": False}
                url = "http://localhost"
            with httpx.Client(timeout=self.config.timeout, **options) as client:
                r = client.post(url.rstrip("/") + path, json=payload)
                r.raise_for_status()
                self.local_mode = False
                return TransportResponse(True, r.json(), False)
        except Exception as e:
            self.local_mode = True
            self._warn(e)
            return TransportResponse(False, {}, True)


class AsyncBrokerTransport:
    """Small asynchronous HTTP transport used by the async client API."""

    def __init__(self, config: ClientConfig | None = None):
        self.config = config or ClientConfig()
        self.local_mode = False
        self._last_warning = 0.0

    def _warn(self, exc: Exception) -> None:
        now = time.time()
        if now - self._last_warning > 60:
            if self.config.unix_socket:
                log.warning("scoped cudabroker socket unavailable; refusing fallback: %s", exc)
            else:
                log.warning("cudabroker unavailable, switching to local_mode: %s", exc)
            self._last_warning = now

    async def post(self, path: str, payload: dict[str, Any]) -> TransportResponse:
        try:
            options = {}
            url = self.config.url
            if self.config.unix_socket:
                options = {"transport": httpx.AsyncHTTPTransport(uds=self.config.unix_socket),
                           "trust_env": False}
                url = "http://localhost"
            async with httpx.AsyncClient(timeout=self.config.timeout, **options) as client:
                r = await client.post(url.rstrip("/") + path, json=payload)
                r.raise_for_status()
                self.local_mode = False
                return TransportResponse(True, r.json(), False)
        except Exception as e:
            self.local_mode = True
            self._warn(e)
            return TransportResponse(False, {}, True)
