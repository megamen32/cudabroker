"""Client-only Unix socket support must not change or bypass broker admission."""
import json
import socket
import socketserver
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from cudabroker_client.config import ClientConfig
from cudabroker_client.lease import CancellableAcquisition, gpu_lease, gpu_lease_async

pytestmark = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix sockets required")


@pytest.fixture
def socket_broker():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, data))
            result = ({"status": "granted", "lease_id": "fixture-lease"}
                      if self.path == "/v1/acquire" else {"ok": True, "status": "active"})
            response = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    # Short paths are required by AF_UNIX on macOS/Linux.
    with tempfile.TemporaryDirectory(prefix="cb-uds-", dir="/tmp") as tmp:
        path = str(Path(tmp) / "broker.sock")
        with Server(path, Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield path, seen
            finally:
                server.shutdown()
                thread.join(timeout=3)


def test_sync_socket_selected_even_with_tcp_url(socket_broker, monkeypatch):
    path, seen = socket_broker
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", path)
    monkeypatch.setenv("CUDABROKER_URL", "http://unreachable.invalid:1")
    # No network fallback, including proxy variables inherited from the host.
    monkeypatch.setenv("HTTP_PROXY", "http://unreachable.invalid:1")
    with gpu_lease("fixture-model", vram_mb=2000) as lease:
        assert not lease.local_mode
        assert lease.lease_id == "fixture-lease"
    assert [name for name, _ in seen] == ["/v1/acquire", "/v1/release"]
    assert seen[0][1]["model_id"] == "fixture-model"
    assert seen[1][1]["lease_id"] == "fixture-lease"


@pytest.mark.asyncio
async def test_async_socket_selected_even_with_tcp_url(socket_broker, monkeypatch):
    path, seen = socket_broker
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", path)
    monkeypatch.setenv("CUDABROKER_URL", "http://unreachable.invalid:1")
    async with gpu_lease_async("fixture-model") as lease:
        assert not lease.local_mode
        assert lease.lease_id == "fixture-lease"
    assert [name for name, _ in seen] == ["/v1/acquire", "/v1/release"]


def test_cancellable_acquisition_socket_preserves_identity(socket_broker, monkeypatch):
    path, seen = socket_broker
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", path)
    monkeypatch.setenv("CUDABROKER_URL", "http://unreachable.invalid:1")
    acquisition = CancellableAcquisition("fixture-model", request_id="request",
                                         client_id="client", worker_id="worker")
    result = acquisition.acquire()
    assert result.status == "granted"
    assert acquisition.claim()
    result.lease.release()
    payload = seen[0][1]
    assert (payload["client_id"], payload["worker_id"], payload["request_id"]) == (
        "client", "worker", "request")
    assert seen[1] == ("/v1/release", {"lease_id": "fixture-lease"})


@pytest.fixture
def tcp_trap():
    hits = []

    class Trap(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.send_response(500)
            self.end_headers()

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Trap) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", hits
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_missing_socket_fails_closed_without_tcp_fallback(tcp_trap, monkeypatch, tmp_path):
    url, hits = tcp_trap
    monkeypatch.setenv("CUDABROKER_URL", url)
    monkeypatch.setenv("CUDABROKER_REQUIRED", "0")
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", str(tmp_path / "missing.sock"))
    with pytest.raises(RuntimeError, match="required but unavailable"):
        with gpu_lease("fixture-model"):
            pytest.fail("unmanaged local lease must not be granted")
    assert CancellableAcquisition("fixture-model").acquire().status == "unknown"
    assert hits == []


@pytest.mark.asyncio
async def test_missing_socket_async_fails_closed_without_tcp_fallback(tcp_trap, monkeypatch, tmp_path):
    url, hits = tcp_trap
    monkeypatch.setenv("CUDABROKER_URL", url)
    monkeypatch.setenv("CUDABROKER_REQUIRED", "0")
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", str(tmp_path / "missing.sock"))
    with pytest.raises(RuntimeError, match="required but unavailable"):
        async with gpu_lease_async("fixture-model"):
            pytest.fail("unmanaged local lease must not be granted")
    assert hits == []


def test_relative_socket_path_rejected(monkeypatch):
    monkeypatch.setenv("CUDABROKER_UNIX_SOCKET", "relative.sock")
    with pytest.raises(ValueError, match="absolute"):
        ClientConfig()


def test_http_transport_is_unchanged_when_socket_unset(tcp_trap, monkeypatch):
    url, hits = tcp_trap
    monkeypatch.delenv("CUDABROKER_UNIX_SOCKET", raising=False)
    monkeypatch.setenv("CUDABROKER_REQUIRED", "0")
    monkeypatch.setenv("CUDABROKER_URL", url)
    config = ClientConfig()
    assert config.required is False
    assert not config.unix_socket
    with gpu_lease("fixture-model") as lease:
        assert lease.local_mode  # unchanged explicit legacy fallback behaviour
    assert hits == ["/v1/acquire"]
