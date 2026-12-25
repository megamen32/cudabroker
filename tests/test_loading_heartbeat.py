"""A slow model load must not cost the client its lease."""
import asyncio
import threading
import time

import pytest

from cudabroker.store import BrokerStore
from cudabroker_client import managed as sync_module
from cudabroker_client import async_managed as async_module

TIMEOUT = 0.3
LOAD = 1.2


class Broker:
    """The real lease store with a short timeout, no HTTP."""

    def __init__(self):
        self.store = BrokerStore()
        self.lease = self.store.new_lease("m", "c", "active")
        self.states = []
        self.local_mode = False

    def beat(self, state):
        self.store.cleanup_dead(TIMEOUT)
        self.states.append(state)
        if self.lease.status == "active":
            self.lease.last_heartbeat = time.time()
        return self.lease.status

    def drop(self):
        self.store.release(self.lease.lease_id)


class Lease(Broker):
    def touch(self, active=True, vram_sample_mb=None, state=None):
        return self.beat(state)

    release = evict_ack = Broker.drop


class AsyncLease(Broker):
    async def touch(self, active=True, vram_sample_mb=None, state=None):
        return self.beat(state)

    async def release(self):
        self.drop()

    evict_ack = release


class Grant:
    def __init__(self, lease):
        self.lease = lease

    def __enter__(self):
        return self.lease

    def __exit__(self, *_):
        self.lease.release()

    async def __aenter__(self):
        return self.lease

    async def __aexit__(self, *_):
        await self.lease.release()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(sync_module, "LOADING_HEARTBEAT_FLOOR", 0.05)
    monkeypatch.setattr(async_module, "LOADING_HEARTBEAT_FLOOR", 0.05)
    monkeypatch.setenv("CUDABROKER_HEARTBEAT_INTERVAL", "0.05")


def test_lease_survives_a_load_longer_than_the_broker_timeout(monkeypatch):
    lease = Lease()
    monkeypatch.setattr(sync_module, "gpu_lease", lambda *a, **k: Grant(lease))
    entry = sync_module.ManagedModel("m", lambda: time.sleep(LOAD) or "model", vram_mb=1)
    assert entry.acquire() == "model"
    assert lease.lease.status == "active"
    assert lease.states.count("loading") > 3
    # The loader's heartbeat is over before the model is reported as busy.
    last = max(i for i, s in enumerate(lease.states) if s == "loading")
    assert last < lease.states.index("inference_active")
    entry.release()


def test_lease_survives_a_slow_first_memory_sample(monkeypatch):
    lease = Lease()
    monkeypatch.setattr(sync_module, "gpu_lease", lambda *a, **k: Grant(lease))
    monkeypatch.setattr(sync_module, "memory_allocated_mb", lambda: time.sleep(LOAD))
    entry = sync_module.ManagedModel("m", lambda: "model", vram_mb=1)
    assert entry.acquire() == "model"
    entry.release()


def test_failed_load_stops_the_loading_heartbeat(monkeypatch):
    lease = Lease()
    monkeypatch.setattr(sync_module, "gpu_lease", lambda *a, **k: Grant(lease))

    def broken():
        raise ValueError("bad weights")

    entry = sync_module.ManagedModel("m", broken, vram_mb=1)
    with pytest.raises(ValueError):
        entry.acquire()
    assert not [t for t in threading.enumerate() if t.name.startswith("cudabroker-loading")]
    entry.release()


def test_broker_error_during_load_does_not_stop_the_heartbeat(monkeypatch):
    lease = Lease()
    calls = []
    good = lease.beat

    def flaky(state):
        calls.append(state)
        if len(calls) == 2:
            raise OSError("broker restarts")
        return good(state)

    lease.beat = flaky
    monkeypatch.setattr(sync_module, "gpu_lease", lambda *a, **k: Grant(lease))
    entry = sync_module.ManagedModel("m", lambda: time.sleep(LOAD) or "model", vram_mb=1)
    assert entry.acquire() == "model"
    entry.release()


@pytest.mark.asyncio
async def test_async_lease_survives_a_load_longer_than_the_broker_timeout(monkeypatch):
    lease = AsyncLease()
    monkeypatch.setattr(async_module, "gpu_lease_async", lambda *a, **k: Grant(lease))

    async def load():
        await asyncio.sleep(LOAD)
        return "model"

    entry = async_module.AsyncManagedModel("m", load, vram_mb=1)
    assert await entry.acquire() == "model"
    assert lease.lease.status == "active"
    assert lease.states.count("loading") > 3
    await entry.release()


def test_a_model_evicted_while_idle_is_loaded_again(monkeypatch):
    leases = [Lease(), Lease()]
    grants = iter(leases)
    monkeypatch.setattr(sync_module, "gpu_lease", lambda *a, **k: Grant(next(grants)))
    monkeypatch.setattr(sync_module.ManagedModel, "_start_heartbeat", lambda self: None)
    loads = []
    entry = sync_module.ManagedModel("m", lambda: loads.append(1) or f"model {len(loads)}", vram_mb=1)
    assert entry.acquire() == "model 1"
    leases[0].lease.status = "evicted"
    assert entry.acquire() == "model 2"
    assert entry.lease is leases[1]
    entry.release()


@pytest.mark.asyncio
async def test_async_model_evicted_while_idle_is_loaded_again(monkeypatch):
    leases = [AsyncLease(), AsyncLease()]
    grants = iter(leases)
    monkeypatch.setattr(async_module, "gpu_lease_async", lambda *a, **k: Grant(next(grants)))
    monkeypatch.setattr(async_module.AsyncManagedModel, "_start_heartbeat", lambda self: None)
    loads = []
    entry = async_module.AsyncManagedModel("m", lambda: loads.append(1) or f"model {len(loads)}", vram_mb=1)
    assert await entry.acquire() == "model 1"
    leases[0].lease.status = "evicted"
    assert await entry.acquire() == "model 2"
    assert entry.lease is leases[1]
    await entry.release()
