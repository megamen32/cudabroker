from pathlib import Path
import tempfile
from threading import Thread
from uuid import UUID

import httpx
import pytest

from cudabroker.scoped_gigaam import (
    GIGAAM_MODEL_ID, ScopedGigaAM, ScopeError, serve_socket,
)


def acquire(request_id="request-1", **changes):
    return dict(model_id=GIGAAM_MODEL_ID, client_id="untrusted-client",
                worker_id="untrusted-worker", request_id=request_id, vram_mb=2000,
                gpu_priority=10, cpu_capable=False, ttl_seconds=120, wait_seconds=0) | changes


def cancel(request_id="request-1", **changes):
    return dict(model_id=GIGAAM_MODEL_ID, client_id="untrusted-client",
                worker_id="untrusted-worker", request_id=request_id) | changes


class Broker:
    def __init__(self):
        self.calls = []
        self.failed = False

    def __call__(self, route, payload):
        self.calls.append((route, payload))
        if self.failed:
            raise OSError("broker unavailable")
        if route == "/v1/acquire":
            return {"status": "granted", "lease_id": "lease-" + payload["request_id"],
                    "evicted": ["foreign-lease"]}
        if route == "/v1/cancel":
            return {"status": "cancelled"}
        if route == "/v1/heartbeat":
            return {"status": "active"}
        return {"ok": True}


def scope(broker, profile=UUID(int=1)):
    return ScopedGigaAM(profile, broker)


def test_profile_rewrites_all_identity_and_does_not_leak_foreign_eviction():
    broker = Broker()
    scoped = scope(broker)
    result = scoped.dispatch("/v1/acquire", acquire())
    data = broker.calls[0][1]
    assert data["client_id"] != "untrusted-client"
    assert data["worker_id"] != "untrusted-worker"
    assert data["request_id"] != "request-1"
    assert data["model_id"] == "mesh-job-gigaam-v3"
    assert result["evicted"] == []
    assert scoped.dispatch("/v1/acquire", acquire()) == result
    assert broker.calls[1][0] == "/v1/heartbeat"
    assert broker.calls[1][1]["lease_id"] == result["lease_id"]
    another = scope(broker, UUID(int=2))
    another.dispatch("/v1/acquire", acquire())
    assert broker.calls[-1][1]["request_id"] != data["request_id"]
    assert broker.calls[-1][1]["client_id"] != data["client_id"]


@pytest.mark.parametrize("changes", [
    {"model_id": "foreign"}, {"vram_mb": 2001}, {"vram_mb": 0},
    {"gpu_priority": 11}, {"cpu_capable": True}, {"ttl_seconds": 121},
    {"ttl_seconds": 0}, {"ttl_seconds": 119}, {"wait_seconds": 30}, {"vram_mb": float("nan")},
    {"request_id": ""}, {"extra": "value"},
])
def test_rejects_non_gigaam_or_unbounded_acquisition(changes):
    broker = Broker()
    scoped = scope(broker)
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire(**changes))
    assert broker.calls == []


@pytest.mark.parametrize("route", ["/v1/release", "/v1/evict_ack", "/v1/heartbeat"])
def test_foreign_lease_cannot_be_modified(route):
    broker = Broker()
    scoped = scope(broker)
    foreign = scope(broker, UUID(int=2)).dispatch("/v1/acquire", acquire())["lease_id"]
    before = len(broker.calls)
    payload = {"lease_id": foreign}
    if route == "/v1/heartbeat":
        payload |= {"active": False, "state": "loaded_idle", "vram_sample_mb": None}
    with pytest.raises(ScopeError):
        scoped.dispatch(route, payload)
    assert len(broker.calls) == before


def test_owned_lease_lifecycle_and_single_outstanding_request():
    broker = Broker()
    scoped = scope(broker)
    lease = scoped.dispatch("/v1/acquire", acquire())["lease_id"]
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("request-2"))
    assert scoped.dispatch("/v1/heartbeat", {"lease_id": lease, "active": True,
                                            "state": "inference_active", "vram_sample_mb": 1800}) == {"status": "active"}
    assert scoped.dispatch("/v1/release", {"lease_id": lease}) == {"ok": True}
    assert scoped.dispatch("/v1/release", {"lease_id": lease}) == {"ok": True}
    assert scoped.dispatch("/v1/acquire", acquire("request-2"))["status"] == "granted"


def test_cancellation_tombstone_and_identity_binding():
    broker = Broker()
    scoped = scope(broker)
    assert scoped.dispatch("/v1/cancel", cancel("before")) == {"status": "cancelled"}
    assert scoped.dispatch("/v1/acquire", acquire("before"))["status"] == "cancelled"
    assert broker.calls == []
    scoped.dispatch("/v1/acquire", acquire())
    scoped.dispatch("/v1/cancel", cancel(client_id="forged", worker_id="forged"))
    assert broker.calls[0][1]["request_id"] == broker.calls[1][1]["request_id"]
    assert broker.calls[0][1]["client_id"] == broker.calls[1][1]["client_id"]


def test_unknown_acquisition_does_not_allow_new_reservation():
    broker = Broker()
    scoped = scope(broker)
    broker.failed = True
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    broker.failed = False
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("other"))
    assert scoped.dispatch("/v1/cancel", cancel()) == {"status": "cancelled"}
    assert scoped.dispatch("/v1/acquire", acquire("other"))["status"] == "granted"


def test_no_management_routes():
    broker = Broker()
    scoped = scope(broker)
    for route in ["/v1/status", "/v1/register", "/v1/health", "/admin"]:
        with pytest.raises(ScopeError):
            scoped.dispatch(route, {})
    assert broker.calls == []


def test_real_socket_private_mode_and_cleanup():
    broker = Broker()
    with tempfile.TemporaryDirectory(prefix="cb-scope-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        with serve_socket(directory, scope(broker)) as server:
            path = directory / "gigaam.sock"
            assert path.stat().st_mode & 0o777 == 0o600
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)), trust_env=False) as client:
                    result = client.post("http://localhost/v1/acquire", json=acquire())
                    assert result.status_code == 200
                    assert client.get("http://localhost/v1/status").status_code == 404
                    assert client.post("http://localhost/v1/release", json={"lease_id": "foreign"}).status_code == 403
                    assert client.post("http://localhost/v1/release", json={"lease_id": result.json()["lease_id"]}).status_code == 200
            finally:
                server.shutdown()
                thread.join(timeout=3)
        assert not path.exists()


def test_socket_path_must_be_private_and_never_replace_existing_file():
    broker = Broker()
    with tempfile.TemporaryDirectory(prefix="cb-scope-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        directory.chmod(0o755)
        with pytest.raises(ScopeError):
            with serve_socket(directory, scope(broker)):
                pass
        directory.chmod(0o700)
        path = directory / "gigaam.sock"
        path.write_text("must survive")
        with pytest.raises(ScopeError):
            with serve_socket(directory, scope(broker)):
                pass
        assert path.read_text() == "must survive"


def test_actual_cancellable_client_uses_profile_socket(monkeypatch):
    from cudabroker_client.lease import CancellableAcquisition
    broker = Broker()
    with tempfile.TemporaryDirectory(prefix="cb-scope-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        with serve_socket(directory, scope(broker)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", str(directory / "gigaam.sock"))
                monkeypatch.setenv("CUDABROKER_URL", "http://unused.invalid")
                acquisition = CancellableAcquisition(
                    GIGAAM_MODEL_ID, vram_mb=2000, gpu_priority=10,
                    cpu_capable=False, client_id="gigaam-provider",
                    worker_id="container:42", request_id="real-client-fixture",
                )
                outcome = acquisition.acquire()
                assert outcome.status == "granted"
                assert acquisition.claim()
                assert outcome.lease.touch(active=True, vram_sample_mb=1500) == "active"
                outcome.lease.release()
            finally:
                server.shutdown()
                thread.join(timeout=3)
    assert [route for route, _ in broker.calls] == ["/v1/acquire", "/v1/heartbeat", "/v1/release"]
    assert broker.calls[0][1]["request_id"] != "real-client-fixture"
    assert "ttl_seconds" not in broker.calls[0][1]


@pytest.mark.parametrize("status", ["running", "not_found"])
def test_cancel_does_not_free_previously_granted_unknown_work(status):
    broker = Broker()
    scoped = scope(lambda route, data: {"status": status} if route == "/v1/cancel" else broker(route, data))
    scoped.dispatch("/v1/acquire", acquire())
    if status == "running":
        assert scoped.dispatch("/v1/cancel", cancel()) == {"status": "running"}
    else:
        with pytest.raises(ScopeError):
            scoped.dispatch("/v1/cancel", cancel())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("second"))


def test_invalid_upstream_reply_keeps_reservation_quarantined():
    broker = Broker()
    scoped = scope(lambda route, data: {"status": []} if route == "/v1/acquire" else broker(route, data))
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("second"))


def test_invalid_heartbeat_budget_or_state_never_reaches_broker():
    broker = Broker()
    scoped = scope(broker)
    lease = scoped.dispatch("/v1/acquire", acquire())["lease_id"]
    for sample, state in [(2001, "loaded_idle"), (-1, "loaded_idle"), (None, "cpu")]:
        with pytest.raises(ScopeError):
            scoped.dispatch("/v1/heartbeat", {"lease_id": lease, "active": False,
                                               "state": state, "vram_sample_mb": sample})
    assert len(broker.calls) == 1


def test_oversized_or_duplicate_json_rejected_and_close_does_not_release():
    broker = Broker()
    with tempfile.TemporaryDirectory(prefix="cb-scope-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        with serve_socket(directory, scope(broker)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with httpx.Client(transport=httpx.HTTPTransport(uds=str(directory / "gigaam.sock")),
                                  trust_env=False) as client:
                    assert client.post("http://localhost/v1/acquire", json={"large": "x"*5000}).status_code == 413
                    assert client.post("http://localhost/v1/acquire", content='{"request_id":"a","request_id":"b"}',
                                       headers={"Content-Type":"application/json"}).status_code == 400
                    assert client.post("http://localhost/v1/acquire", json=acquire()).status_code == 200
            finally:
                server.shutdown()
                thread.join(timeout=3)
    # Closing a socket is not evidence that its worker or GPU model stopped.
    assert [name for name, _ in broker.calls] == ["/v1/acquire"]


def test_foreground_entrypoint_refuses_unclean_generation_reuse():
    import subprocess
    import sys
    import time

    with tempfile.TemporaryDirectory(prefix="cb-scope-", dir="/tmp") as tmp:
        directory = Path(tmp).resolve()
        # No worker request is sent. An unused port cannot be contacted by
        # startup/teardown of a scoped listener.
        args = [sys.executable, "-m", "cudabroker.scoped_gigaam",
                "--private-dir", str(directory), "--profile-id", str(UUID(int=4)),
                "--broker-port", "1"]
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            socket_path = directory / "gigaam.sock"
            deadline = time.monotonic() + 5
            while not socket_path.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.025)
            assert socket_path.exists(), process.communicate(timeout=1)[1]
            process.terminate()
            assert process.wait(timeout=4) == 0
            assert not socket_path.exists()
            marker = directory / "generation"
            assert marker.read_text().strip() == str(UUID(int=4))
            # Even a graceful close does not prove all worker leases were
            # reconciled. The runtime must allocate a new private generation.
            result = subprocess.run(args, capture_output=True, timeout=4)
            assert result.returncode != 0
            assert b"generation" in result.stderr
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)


def test_unknown_acquire_not_found_cancel_cannot_open_second_reservation():
    broker = Broker()
    def forward(route, payload):
        if route == "/v1/acquire":
            raise OSError("grant response lost")
        if route == "/v1/cancel":
            return {"status": "not_found"}
        return broker(route, payload)
    scoped = scope(forward)
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/cancel", cancel())
    with pytest.raises(ScopeError, match="another acquisition"):
        scoped.dispatch("/v1/acquire", acquire("second"))


def test_unknown_acquire_never_replayed_even_with_same_request():
    calls = []
    def forward(route, payload):
        calls.append(route)
        raise OSError("grant response lost")
    scoped = scope(forward)
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    assert calls == ["/v1/acquire"]


def test_queued_poll_uses_known_lease_not_second_acquire_after_restart():
    calls = []
    def forward(route, payload):
        calls.append((route, payload))
        if route == "/v1/acquire":
            return {"status": "queued", "lease_id": "known-lease"}
        if route == "/v1/heartbeat":
            return {"status": "unknown"}  # broker restarted, in-memory ledger lost
        return {"status": "not_found"}
    scoped = scope(forward)
    assert scoped.dispatch("/v1/acquire", acquire())["status"] == "queued"
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("second"))
    assert [route for route, _ in calls] == ["/v1/acquire", "/v1/heartbeat"]
    assert calls[1][1]["lease_id"] == "known-lease"


def test_queued_poll_promotes_only_existing_lease():
    calls = []
    def forward(route, payload):
        calls.append((route, payload))
        if route == "/v1/acquire":
            return {"status": "queued", "lease_id": "known-lease"}
        return {"status": "active"}
    scoped = scope(forward)
    assert scoped.dispatch("/v1/acquire", acquire())["status"] == "queued"
    assert scoped.dispatch("/v1/acquire", acquire()) == {
        "status": "granted", "lease_id": "known-lease", "evicted": [],
    }
    assert [route for route, _ in calls] == ["/v1/acquire", "/v1/heartbeat"]


def test_lost_known_lease_then_cancel_not_found_keeps_profile_quarantined():
    calls = []
    def forward(route, payload):
        calls.append(route)
        if route == "/v1/acquire":
            return {"status": "granted", "lease_id": "known-lease"}
        if route == "/v1/heartbeat":
            return {"status": "unknown"}
        return {"status": "not_found"}
    scoped = scope(forward)
    result = scoped.dispatch("/v1/acquire", acquire())
    assert scoped.dispatch("/v1/heartbeat", {"lease_id": result["lease_id"],
                                            "active": False, "state": "loaded_idle",
                                            "vram_sample_mb": None}) == {"status": "unknown"}
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/cancel", cancel())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("next"))
    assert calls == ["/v1/acquire", "/v1/heartbeat", "/v1/cancel"]


def test_real_broker_queue_poll_preserves_loading_and_rejects_restart(monkeypatch):
    from fastapi.testclient import TestClient
    from cudabroker import server
    from cudabroker.config import BrokerConfig
    from cudabroker.policy import Policy
    from cudabroker.store import BrokerStore, ModelInfo

    store = BrokerStore()
    policy = Policy(store, BrokerConfig(strict=True))
    monkeypatch.setattr(server, "store", store)
    monkeypatch.setattr(server, "policy", policy)
    store.register(ModelInfo("other", "existing", declared_vram_mb=100))
    prior = policy.acquire("other", "existing", "worker", "busy")
    calls = []
    client = TestClient(server.app)

    def forward(route, payload):
        calls.append(route)
        response = client.post(route, json=payload)
        response.raise_for_status()
        return response.json()

    scoped = scope(forward)
    queued = scoped.dispatch("/v1/acquire", acquire())
    assert queued["status"] == "queued"
    assert store.release(prior.lease.lease_id)
    policy.try_promote_queue()
    granted = scoped.dispatch("/v1/acquire", acquire())
    assert granted["status"] == "granted"
    assert granted["lease_id"] == queued["lease_id"]
    assert store.leases[granted["lease_id"]].state == "loading"
    assert not policy._evictable(store.leases[granted["lease_id"]])
    assert calls == ["/v1/acquire", "/v1/heartbeat"]

    # Restart the *isolated* broker store: the same request identifier is no
    # longer deduped there. The facade must not send another acquire.
    restarted = BrokerStore()
    monkeypatch.setattr(server, "store", restarted)
    monkeypatch.setattr(server, "policy", Policy(restarted, BrokerConfig(strict=True)))
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/cancel", cancel())
    with pytest.raises(ScopeError):
        scoped.dispatch("/v1/acquire", acquire("next"))
    assert calls == ["/v1/acquire", "/v1/heartbeat", "/v1/heartbeat", "/v1/cancel"]
    assert not restarted.leases
