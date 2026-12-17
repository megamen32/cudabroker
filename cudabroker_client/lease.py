from __future__ import annotations

import asyncio
import time
import uuid
from threading import Event, Lock
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Iterator, Literal

from .config import ClientConfig
from .transport import AsyncBrokerTransport, BrokerTransport


@dataclass
class LeaseHandle:
    lease_id: str
    transport: BrokerTransport
    local_mode: bool = False
    evicted: bool = False

    def touch(self, active: bool = True, vram_sample_mb: float | None = None, state: str | None = None) -> str:
        if self.local_mode:
            return "active"
        resp = self.transport.post("/v1/heartbeat", {
            "lease_id": self.lease_id,
            "active": active,
            "state": state,
            "vram_sample_mb": vram_sample_mb,
        })
        if resp.local_mode:
            # A lease that was granted by the broker must retain its identity
            # across a short broker restart. Converting it permanently to local
            # mode would stop heartbeats and strand an unmanaged GPU model.
            return "unavailable"
        status = resp.data.get("status", "unknown")
        if status == "evicted":
            self.evicted = True
        return status

    def release(self) -> None:
        if not self.local_mode:
            self.transport.post("/v1/release", {"lease_id": self.lease_id})

    def evict_ack(self) -> None:
        if not self.local_mode:
            self.transport.post("/v1/evict_ack", {"lease_id": self.lease_id})
@dataclass
class AcquisitionOutcome:
    status: Literal["cancelled", "granted", "running", "unknown"]
    lease: LeaseHandle | None = None

class CancellableAcquisition:
    def __init__(self, model_id: str, vram_mb: float | None = None, gpu_priority: int = 0,
                 cpu_capable: bool = False, ttl_seconds: float = 600,
                 client_id: str | None = None, wait_seconds: float = 15,
                 worker_id: str | None = None, request_id: str | None = None,
                 transport: BrokerTransport | None = None):
        cfg = ClientConfig()
        self.transport = transport or BrokerTransport(cfg)
        self.payload = _acquire_payload(cfg, model_id, vram_mb, gpu_priority, cpu_capable,
                                        ttl_seconds, client_id, wait_seconds, worker_id, request_id)
        self.payload["wait_seconds"] = 0
        self.retry_interval = min(2.0, max(0.25, wait_seconds / 5))
        self.cancelled = Event()
        self._done = Event()
        self._lock = Lock()
        self._outcome = AcquisitionOutcome("unknown")
        self._lease = None
        self._claimed = False

    @staticmethod
    def _release_confirmed(lease: LeaseHandle) -> bool:
        try:
            response = lease.transport.post("/v1/release", {"lease_id": lease.lease_id})
            return response.ok and not response.local_mode and response.data.get("ok") is True
        except Exception:
            return False

    def cancel(self) -> AcquisitionOutcome:
        with self._lock:
            if self.cancelled.is_set():
                first = False
            else:
                self.cancelled.set()
                first = True
            claimed = self._claimed
        if first:
            try:
                if claimed:
                    self._outcome = AcquisitionOutcome("running")
                else:
                    identity = {key: self.payload[key] for key in ("model_id", "client_id", "worker_id", "request_id")}
                    response = self.transport.post("/v1/cancel", identity)
                    status = response.data.get("status") if response.ok and not response.local_mode else None
                    self._outcome = AcquisitionOutcome("cancelled" if status in {"cancelled", "not_found"} else "running" if status == "running" else "unknown")
            except Exception:
                self._outcome = AcquisitionOutcome("unknown")
            finally:
                with self._lock:
                    lease = self._lease if not self._claimed else None
                    self._lease = None
                if lease is not None:
                    self._outcome = AcquisitionOutcome("cancelled" if self._release_confirmed(lease) else "unknown", lease)
                self._done.set()
        else:
            self._done.wait()
        return self._outcome

    def acquire(self) -> AcquisitionOutcome:
        while not self.cancelled.is_set():
            response = self.transport.post("/v1/acquire", self.payload)
            if response.ok and not response.local_mode and response.data.get("status") == "granted":
                lease = LeaseHandle(response.data["lease_id"], self.transport)
                with self._lock:
                    cancelled = self.cancelled.is_set()
                    if not cancelled:
                        self._lease = lease
                if cancelled:
                    self._done.wait()
                    return AcquisitionOutcome("cancelled" if self._release_confirmed(lease) else "unknown", lease)
                return AcquisitionOutcome("granted", lease)
            if self.cancelled.is_set():
                break
            if not response.ok or response.local_mode:
                return AcquisitionOutcome("unknown")
            status = response.data.get("status")
            if status == "cancelled":
                return AcquisitionOutcome("unknown")
            if status != "queued":
                return AcquisitionOutcome("unknown")
            self.cancelled.wait(self.retry_interval)
        self._done.wait()
        return self._outcome

    def claim(self) -> bool:
        """Transfer the grant to the model before loading starts."""
        with self._lock:
            if self.cancelled.is_set() or self._lease is None:
                return False
            self._claimed = True
            return True


@dataclass
class AsyncLeaseHandle:
    lease_id: str
    transport: AsyncBrokerTransport
    local_mode: bool = False
    evicted: bool = False

    async def touch(self, active: bool = True, vram_sample_mb: float | None = None, state: str | None = None) -> str:
        if self.local_mode:
            return "active"
        resp = await self.transport.post("/v1/heartbeat", {
            "lease_id": self.lease_id,
            "active": active,
            "state": state,
            "vram_sample_mb": vram_sample_mb,
        })
        if resp.local_mode:
            return "unavailable"
        status = resp.data.get("status", "unknown")
        if status == "evicted":
            self.evicted = True
        return status

    async def release(self) -> None:
        if not self.local_mode:
            await self.transport.post("/v1/release", {"lease_id": self.lease_id})

    async def evict_ack(self) -> None:
        if not self.local_mode:
            await self.transport.post("/v1/evict_ack", {"lease_id": self.lease_id})


def _acquire_payload(
    cfg: ClientConfig,
    model_id: str,
    vram_mb: float | None,
    gpu_priority: int,
    cpu_capable: bool,
    ttl_seconds: float,
    client_id: str | None,
    wait_seconds: float,
    worker_id: str | None,
    request_id: str | None,
) -> dict:
    return {
        "model_id": model_id,
        "client_id": client_id or cfg.client_id,
        "worker_id": worker_id or cfg.worker_id,
        "request_id": request_id or str(uuid.uuid4()),
        "vram_mb": vram_mb,
        "gpu_priority": gpu_priority,
        "cpu_capable": cpu_capable,
        "ttl_seconds": ttl_seconds,
        "wait_seconds": wait_seconds,
    }


@contextmanager
def gpu_lease(model_id: str, vram_mb: float | None = None, gpu_priority: int = 0,
              cpu_capable: bool = False, ttl_seconds: float = 600,
              client_id: str | None = None, wait_seconds: float = 15,
              worker_id: str | None = None, request_id: str | None = None) -> Iterator[LeaseHandle]:
    cfg = ClientConfig()
    transport = BrokerTransport(cfg)
    payload = _acquire_payload(
        cfg, model_id, vram_mb, gpu_priority, cpu_capable, ttl_seconds,
        client_id, wait_seconds, worker_id, request_id,
    )
    resp = transport.post("/v1/acquire", payload)
    if resp.local_mode:
        if cfg.required:
            raise RuntimeError("cudabroker is required but unavailable")
        handle = LeaseHandle("local-" + str(uuid.uuid4()), transport, local_mode=True)
    else:
        while resp.data.get("status") != "granted":
            time.sleep(min(2.0, max(0.25, wait_seconds / 5)))
            resp = transport.post("/v1/acquire", payload)
            if resp.local_mode:
                if cfg.required:
                    raise RuntimeError("cudabroker is required but unavailable")
                handle = LeaseHandle("local-" + str(uuid.uuid4()), transport, local_mode=True)
                break
        else:
            handle = LeaseHandle(resp.data["lease_id"], transport, local_mode=False)
    try:
        yield handle
    finally:
        handle.release()


@asynccontextmanager
async def gpu_lease_async(model_id: str, vram_mb: float | None = None, gpu_priority: int = 0,
                          cpu_capable: bool = False, ttl_seconds: float = 600,
                          client_id: str | None = None, wait_seconds: float = 15,
                          worker_id: str | None = None, request_id: str | None = None) -> AsyncIterator[AsyncLeaseHandle]:
    cfg = ClientConfig()
    transport = AsyncBrokerTransport(cfg)
    payload = _acquire_payload(
        cfg, model_id, vram_mb, gpu_priority, cpu_capable, ttl_seconds,
        client_id, wait_seconds, worker_id, request_id,
    )
    resp = await transport.post("/v1/acquire", payload)
    if resp.local_mode:
        if cfg.required:
            raise RuntimeError("cudabroker is required but unavailable")
        handle = AsyncLeaseHandle("local-" + str(uuid.uuid4()), transport, local_mode=True)
    else:
        while resp.data.get("status") != "granted":
            await asyncio.sleep(min(2.0, max(0.25, wait_seconds / 5)))
            resp = await transport.post("/v1/acquire", payload)
            if resp.local_mode:
                if cfg.required:
                    raise RuntimeError("cudabroker is required but unavailable")
                handle = AsyncLeaseHandle("local-" + str(uuid.uuid4()), transport, local_mode=True)
                break
        else:
            handle = AsyncLeaseHandle(resp.data["lease_id"], transport, local_mode=False)
    try:
        yield handle
    finally:
        await handle.release()
