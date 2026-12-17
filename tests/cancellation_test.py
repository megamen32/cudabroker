import time
from threading import Event, Thread
import pytest

from cudabroker.config import BrokerConfig
from cudabroker.policy import Policy
from cudabroker.store import BrokerStore, ModelInfo
from cudabroker_client.lease import CancellableAcquisition
from cudabroker_client.transport import TransportResponse


def setup_policy():
    store = BrokerStore()
    store.register(ModelInfo("model", "client", declared_vram_mb=10))
    policy = Policy(store, BrokerConfig(strict=True))
    return store, policy


def test_cancel_queued_and_repeat():
    store, policy = setup_policy()
    policy.acquire("model", "client", "w", "first")
    queued = policy.acquire("model", "client", "w", "second").lease
    assert policy.cancel("model", "client", "w", "second") == "cancelled"
    assert queued.status == "released"
    assert policy.cancel("model", "client", "w", "second") == "cancelled"
    assert policy.acquire("model", "client", "w", "second").status == "cancelled"


def test_cancel_grant_and_refuse_running():
    store, policy = setup_policy()
    lease = policy.acquire("model", "client", "w", "one").lease
    assert policy.cancel("model", "client", "w", "one") == "cancelled"
    assert lease.status == "released"
    lease = policy.acquire("model", "client", "w", "two").lease
    lease.state = "inference_active"
    assert policy.cancel("model", "client", "w", "two") == "running"
    assert lease.status == "active"
    assert policy.acquire("model", "client", "w", "two").status == "cancelled"


def test_cancel_loaded_idle():
    store, policy = setup_policy()
    lease = policy.acquire("model", "client", "w", "idle").lease
    lease.state = "loaded_idle"
    assert policy.cancel("model", "client", "w", "idle") == "cancelled"
    assert lease.status == "released"


def test_cancel_missing_and_expiry(monkeypatch):
    store, policy = setup_policy()
    now = time.time()
    monkeypatch.setattr("cudabroker.store.time.time", lambda: now)
    assert policy.cancel("model", "client", "w", "missing") == "not_found"
    assert policy.acquire("model", "client", "w", "missing").status == "cancelled"
    monkeypatch.setattr("cudabroker.store.time.time", lambda: now + 601)
    assert policy.acquire("model", "client", "w", "missing").status == "granted"


def test_cancel_capacity_does_not_evict_live_tombstones():
    store = BrokerStore(tombstone_limit=1)
    policy = Policy(store, BrokerConfig(strict=True))
    assert policy.cancel("m", "c", "w", "one") == "not_found"
    assert policy.cancel("m", "c", "w", "two") == "unavailable"
    assert policy.acquire("m", "c", "w", "one").status == "cancelled"


def test_client_cancel_while_queued():
    class Transport:
        def post(self, path, payload):
            if path == "/v1/cancel":
                return TransportResponse(True, {"status": "cancelled"})
            acquisition.cancel()
            return TransportResponse(True, {"status": "queued", "lease_id": "x"})
    acquisition = CancellableAcquisition("model", transport=Transport())
    result = acquisition.acquire()
    assert result.status == "cancelled"
    assert result.lease is None


def test_client_acquire_does_not_long_poll_past_transport_timeout():
    class Transport:
        def post(self, path, payload):
            assert payload["wait_seconds"] == 0
            return TransportResponse(True, {"status": "granted", "lease_id": "x"})
    assert CancellableAcquisition("model", transport=Transport()).acquire().status == "granted"


def test_client_cancel_after_grant():
    class Transport:
        calls = []
        def post(self, path, payload):
            self.calls.append(path)
            if path == '/v1/release':
                return TransportResponse(True, {'ok': True})
            return TransportResponse(True, {"status": "cancelled"} if path == "/v1/cancel" else {"status": "granted", "lease_id": "x"})
    transport = Transport()
    acquisition = CancellableAcquisition("model", transport=transport)
    assert acquisition.acquire().status == "granted"
    assert acquisition.cancel().status == "cancelled"
    assert transport.calls == ["/v1/acquire", "/v1/cancel", "/v1/release"]


def test_client_unknown_cancel_is_not_cancelled():
    class Transport:
        def post(self, path, payload):
            return TransportResponse(False, {}, True)
    acquisition = CancellableAcquisition("model", transport=Transport())
    assert acquisition.cancel().status == "unknown"
    assert acquisition.acquire().status == "unknown"


def test_client_exception_cancel_is_unknown():
    class Transport:
        def post(self, path, payload):
            raise TimeoutError("outcome unknown")
    acquisition = CancellableAcquisition("model", transport=Transport())
    assert acquisition.cancel().status == "unknown"


def test_client_not_found_records_a_tombstone():
    class Transport:
        def post(self, path, payload):
            return TransportResponse(True, {"status": "not_found"})
    assert CancellableAcquisition("model", transport=Transport()).cancel().status == "cancelled"


def test_late_acquire_refusal_does_not_prove_past_work_stopped():
    class Transport:
        def post(self, path, payload):
            return TransportResponse(True, {"status": "cancelled"})
    assert CancellableAcquisition("model", transport=Transport()).acquire().status == "unknown"


def test_client_cancel_during_inflight_grant():
    entered, finish = Event(), Event()
    class Transport:
        def post(self, path, payload):
            if path == "/v1/cancel":
                finish.set()
                return TransportResponse(True, {"status": "cancelled"})
            if path == '/v1/release':
                return TransportResponse(True, {'ok': True})
            entered.set()
            assert finish.wait(2)
            return TransportResponse(True, {"status": "granted", "lease_id": "x"})
    acquisition = CancellableAcquisition("model", transport=Transport())
    outcomes = []
    thread = Thread(target=lambda: outcomes.append(acquisition.acquire()))
    thread.start()
    assert entered.wait(2)
    assert acquisition.cancel().status == "cancelled"
    thread.join(2)
    assert not thread.is_alive()
    assert outcomes[0].status == "cancelled"


def test_http_cancel_and_late_acquire(monkeypatch):
    from fastapi.testclient import TestClient
    import cudabroker.server as server
    store, policy = setup_policy()
    monkeypatch.setattr(server, "store", store)
    monkeypatch.setattr(server, "policy", policy)
    client = TestClient(server.app)
    identity = {"model_id": "model", "client_id": "client", "worker_id": "w", "request_id": "late"}
    assert client.post("/v1/cancel", json=identity).json()["status"] == "not_found"
    result = client.post("/v1/acquire", json={**identity, "wait_seconds": 0})
    assert result.status_code == 200
    assert result.json()["status"] == "cancelled"


def test_active_heartbeat_prevents_cancel_even_with_idle_state(monkeypatch):
    import cudabroker.server as server
    store, policy = setup_policy()
    monkeypatch.setattr(server, "store", store)
    lease = policy.acquire("model", "client", "w", "active").lease
    server.heartbeat(server.HeartbeatRequest(lease_id=lease.lease_id, active=True, state="loaded_idle"))
    assert policy.cancel("model", "client", "w", "active") == "running"
    assert lease.status == "active"


def test_client_cancellation_releases_real_broker_lease(monkeypatch):
    from fastapi.testclient import TestClient
    import cudabroker.server as server
    store, policy = setup_policy()
    monkeypatch.setattr(server, "store", store)
    monkeypatch.setattr(server, "policy", policy)
    client = TestClient(server.app)
    class Transport:
        def post(self, path, payload):
            response = client.post(path, json=payload)
            return TransportResponse(response.is_success, response.json())
    acquisition = CancellableAcquisition("model", client_id="client", worker_id="w", request_id="live", transport=Transport())
    result = acquisition.acquire()
    assert result.status == "granted"
    assert store.leases[result.lease.lease_id].status == "active"
    assert acquisition.cancel().status == "cancelled"
    assert store.leases[result.lease.lease_id].status == "released"


def test_inflight_grant_is_returned_and_released_even_when_cancel_says_running():
    calls = []
    class Transport:
        def post(self, path, payload):
            calls.append(path)
            if path == '/v1/acquire':
                acquisition.cancel()
                return TransportResponse(True, {'status': 'granted', 'lease_id': 'race'})
            if path == '/v1/release':
                return TransportResponse(True, {'ok': True})
            return TransportResponse(True, {'status': 'running'})
    acquisition = CancellableAcquisition('model', transport=Transport())
    result = acquisition.acquire()
    assert result.status == 'cancelled'
    assert result.lease is not None
    assert '/v1/release' in calls


def test_managed_cancel_after_grant_does_not_load(monkeypatch):
    from cudabroker_client.managed import ManagedModel
    from cudabroker_client.lease import AcquisitionOutcome
    cancelled = Event()
    released = []
    class Lease:
        local_mode = False
        def release(self): released.append(True)
    class Acquisition:
        def acquire(self):
            cancelled.set()
            return AcquisitionOutcome('granted', Lease())
        def cancel(self):
            Lease().release()
            return AcquisitionOutcome('cancelled')
    model = ManagedModel('model', loader=lambda: (_ for _ in ()).throw(AssertionError('loaded')))
    import pytest
    with pytest.raises(RuntimeError, match='cancel'):
        model.acquire(cancellation=cancelled, acquisition=Acquisition())
    assert released == [True]


@pytest.mark.parametrize('failure', ['failed', 'timeout', 'server_error'])
def test_unconfirmed_release_retains_lease_and_is_unknown(failure):
    class Transport:
        def post(self, path, payload):
            if path == '/v1/acquire':
                acquisition.cancel()
                return TransportResponse(True, {'status': 'granted', 'lease_id': 'race'})
            if path == '/v1/cancel':
                return TransportResponse(True, {'status': 'running'})
            if failure == 'timeout':
                raise TimeoutError()
            return TransportResponse(failure != 'server_error', {'ok': False})
    acquisition = CancellableAcquisition('model', transport=Transport())
    outcome = acquisition.acquire()
    assert outcome.status == 'unknown'
    assert outcome.lease is not None


def test_managed_unknown_exposes_retained_lease_without_loading():
    from cudabroker_client.managed import ManagedModel, AcquisitionError
    from cudabroker_client.lease import AcquisitionOutcome
    lease = object()
    class Acquisition:
        def acquire(self):
            return AcquisitionOutcome('unknown', lease)
    model = ManagedModel('model', loader=lambda: pytest.fail('must not load'))
    with pytest.raises(AcquisitionError) as error:
        model.acquire(cancellation=Event(), acquisition=Acquisition())
    assert error.value.outcome.status == 'unknown'
    assert error.value.outcome.lease is lease
    assert model.model is None
