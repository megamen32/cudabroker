"""Opt-in, per-job GigaAM broker facade; no change to the broker listener.

A trusted supervisor allocates each profile and a private directory, mounts
only its socket into the worker, and manages lifecycle/reconciliation. This
module does not provision ACLs, start a public listener, or run by default.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
import json
import math
import os
from pathlib import Path
import re
import signal
import socketserver
import stat
import sys
from threading import Event, RLock
from typing import Callable
from uuid import UUID, uuid5

import httpx


GIGAAM_MODEL_ID = "whisper-gigaam-v3"
# Distinct fixed broker identity avoids inheriting the legacy provider's model
# registration (older provider could enable CPU fallback or a longer TTL).
BROKER_MODEL_ID = "mesh-job-gigaam-v3"
VRAM_MB = 2000
MAX_TTL_SECONDS = 120
GPU_PRIORITY = 10
MAX_RECORDS = 4096
MAX_BODY_BYTES = 4096
IDENTITY_PART = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
ACQUIRE_FIELDS = {
    "model_id", "client_id", "worker_id", "request_id", "vram_mb",
    "gpu_priority", "cpu_capable", "ttl_seconds", "wait_seconds",
}
CANCEL_FIELDS = {"model_id", "client_id", "worker_id", "request_id"}
HEARTBEAT_FIELDS = {"lease_id", "active", "state", "vram_sample_mb"}
STATES = {"queued", "loading", "loaded_idle", "inference_active", "unloading", "released"}
HEARTBEAT_STATUSES = {"active", "queued", "evicted", "released", "dead", "unknown"}


class ScopeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _require(condition: bool, message: str = "request outside GigaAM scope") -> None:
    if not condition:
        raise ScopeError(403, message)


def _number(value, *, minimum: float, maximum: float) -> bool:
    return type(value) in {int, float} and minimum <= value <= maximum and math.isfinite(value)


def _text(value) -> bool:
    return isinstance(value, str) and IDENTITY_PART.fullmatch(value) is not None


@dataclass
class _Request:
    identity: dict
    ttl_seconds: float | None = None
    lease_id: str | None = None
    phase: str = "new"


class ScopedGigaAM:
    """Binding for exactly one supervisor-allocated job profile.

    Caller-provided client and worker IDs are never forwarded. Requested IDs
    are mapped into this profile only. Unknown results retain the reservation;
    they never authorize a second outstanding acquisition.
    """
    def __init__(self, profile_id: UUID, forward: Callable[[str, dict], dict]):
        if not isinstance(profile_id, UUID):
            raise ValueError("an allocated job profile UUID is required")
        self.profile_id = profile_id
        self.forward = forward
        self._requests: dict[str, _Request] = {}
        self._leases: dict[str, str] = {}
        self._active: str | None = None
        self._lock = RLock()

    def _identity(self, payload: dict) -> dict:
        _require(payload.get("model_id") == GIGAAM_MODEL_ID)
        _require(all(_text(payload.get(field)) for field in ("client_id", "worker_id", "request_id")))
        return {
            "model_id": BROKER_MODEL_ID,
            "client_id": f"mesh-gigaam:{self.profile_id.hex}",
            "worker_id": f"mesh-job:{self.profile_id.hex}",
            "request_id": str(uuid5(self.profile_id, payload["request_id"])),
        }

    def _record(self, request_id: str, identity: dict) -> _Request:
        if request_id not in self._requests:
            if len(self._requests) >= MAX_RECORDS:
                raise ScopeError(503, "job request ledger full; reconcile before recycling")
            self._requests[request_id] = _Request(identity)
        return self._requests[request_id]

    def _upstream(self, route: str, payload: dict) -> dict:
        try:
            result = self.forward(route, payload)
        except Exception:
            raise ScopeError(503, "broker outcome unresolved") from None
        if not isinstance(result, dict):
            raise ScopeError(503, "broker outcome unresolved")
        return result

    def _terminal(self, request_id: str, record: _Request, phase: str) -> None:
        record.phase = phase
        if self._active == request_id:
            self._active = None

    def dispatch(self, route: str, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ScopeError(400, "expected JSON object")
        with self._lock:
            if route == "/v1/acquire":
                return self._acquire(payload)
            if route == "/v1/cancel":
                return self._cancel(payload)
            if route == "/v1/heartbeat":
                return self._heartbeat(payload)
            if route in {"/v1/release", "/v1/evict_ack"}:
                return self._release(route, payload)
            raise ScopeError(404, "not found")

    def _acquire(self, payload: dict) -> dict:
        _require(set(payload) == ACQUIRE_FIELDS)
        identity = self._identity(payload)
        _require(type(payload["vram_mb"]) in {int, float} and payload["vram_mb"] == VRAM_MB)
        _require(type(payload["gpu_priority"]) is int and payload["gpu_priority"] == GPU_PRIORITY)
        _require(payload["cpu_capable"] is False)
        _require(_number(payload["ttl_seconds"], minimum=1, maximum=MAX_TTL_SECONDS))
        # Broker model registration is keyed by model ID. Keep the canonical
        # TTL invariant across job profiles, rather than accepting a first
        # caller's different registration for every subsequent job.
        _require(payload["ttl_seconds"] == MAX_TTL_SECONDS)
        _require(type(payload["wait_seconds"]) in {int, float} and payload["wait_seconds"] == 0)
        request_id = payload["request_id"]
        record = self._record(request_id, identity)
        if record.phase in {"cancelled", "released"}:
            return {"status": "cancelled", "lease_id": None, "evicted": []}
        _require(record.ttl_seconds is None or record.ttl_seconds == payload["ttl_seconds"])
        if self._active not in (None, request_id):
            raise ScopeError(409, "another acquisition is unresolved")
        record.ttl_seconds = payload["ttl_seconds"]
        self._active = request_id
        if record.phase == "unknown":
            # A lost response may already have granted a reservation. Broker
            # idempotency is in-memory, so repeating /acquire after a restart
            # could create a second reservation despite the same request ID.
            raise ScopeError(503, "broker outcome unresolved")
        if record.phase in {"queued", "granted"}:
            # Poll a known existing lease only. The broker's maintenance
            # promotes the queue and heartbeat observes that state; it cannot
            # create a new lease if the broker has restarted.
            result = self._heartbeat({
                "lease_id": record.lease_id, "active": record.phase == "granted",
                # If maintenance just promoted the queue, preserve its
                # non-evictable loading state until the worker claims it.
                "state": "inference_active" if record.phase == "granted" else "loading",
                "vram_sample_mb": None,
            })
            status = result["status"]
            if status in {"active", "queued"}:
                return {"status": "granted" if status == "active" else "queued",
                        "lease_id": record.lease_id, "evicted": []}
            if status in {"dead", "released"}:
                return {"status": "cancelled", "lease_id": None, "evicted": []}
            record.phase = "unknown"
            raise ScopeError(503, "broker outcome unresolved")
        record.phase = "unknown"
        response = self._upstream("/v1/acquire", identity | {
            "vram_mb": VRAM_MB, "gpu_priority": GPU_PRIORITY, "cpu_capable": False,
            "ttl_seconds": record.ttl_seconds, "wait_seconds": 0,
        })
        status = response.get("status")
        lease = response.get("lease_id")
        if status == "cancelled" and lease is None:
            self._terminal(request_id, record, "cancelled")
            return {"status": status, "lease_id": None, "evicted": []}
        if (not isinstance(status, str) or status not in {"granted", "queued"} or not _text(lease)
                or (record.lease_id is not None and record.lease_id != lease)
                or self._leases.get(lease, request_id) != request_id):
            raise ScopeError(503, "broker outcome unresolved")
        record.lease_id = lease
        self._leases[lease] = request_id
        record.phase = status
        # The underlying broker may report eviction of other services; never
        # disclose another profile's lease identifiers.
        return {"status": status, "lease_id": lease, "evicted": []}

    def _cancel(self, payload: dict) -> dict:
        _require(set(payload) == CANCEL_FIELDS)
        identity = self._identity(payload)
        request_id = payload["request_id"]
        record = self._record(request_id, identity)
        if record.phase in {"new", "cancelled", "released"}:
            # Cancellation prior to acquire is a local tombstone scoped to
            # this job. A later acquire cannot revive it.
            self._terminal(request_id, record, "cancelled")
            return {"status": "cancelled"}
        result = self._upstream("/v1/cancel", record.identity)
        status = result.get("status")
        if not isinstance(status, str) or status not in {"running", "cancelled", "not_found"}:
            raise ScopeError(503, "broker outcome unresolved")
        if status == "not_found":
            # This record has reached the broker, including an acquisition
            # whose reply was lost. A restarted broker may have lost its
            # in-memory ledger. Absence cannot prove termination of work.
            record.phase = "unknown"
            raise ScopeError(503, "broker outcome unresolved")
        if status == "cancelled":
            self._terminal(request_id, record, "cancelled")
        return {"status": status}

    def _owned(self, payload: dict) -> tuple[str, _Request]:
        lease = payload.get("lease_id")
        _require(_text(lease) and lease in self._leases)
        request_id = self._leases[lease]
        return request_id, self._requests[request_id]

    def _heartbeat(self, payload: dict) -> dict:
        _require(set(payload) == HEARTBEAT_FIELDS)
        request_id, record = self._owned(payload)
        _require(type(payload["active"]) is bool)
        _require(payload["state"] is None or (isinstance(payload["state"], str) and payload["state"] in STATES))
        sample = payload["vram_sample_mb"]
        _require(sample is None or _number(sample, minimum=0, maximum=VRAM_MB))
        if record.phase in {"released", "cancelled"}:
            return {"status": "released"}
        try:
            result = self._upstream("/v1/heartbeat", payload)
        except ScopeError:
            record.phase = "unknown"
            raise
        status = result.get("status")
        if not isinstance(status, str) or status not in HEARTBEAT_STATUSES:
            record.phase = "unknown"
            raise ScopeError(503, "broker outcome unresolved")
        if status in {"released", "dead"}:
            self._terminal(request_id, record, "released")
        elif status == "unknown":
            record.phase = "unknown"
        elif status in {"active", "queued"}:
            record.phase = "granted" if status == "active" else "queued"
        return {"status": status}

    def _release(self, route: str, payload: dict) -> dict:
        _require(set(payload) == {"lease_id"})
        request_id, record = self._owned(payload)
        if record.phase in {"released", "cancelled"}:
            return {"ok": True}
        result = self._upstream(route, payload)
        if type(result.get("ok")) is not bool:
            raise ScopeError(503, "broker outcome unresolved")
        if result["ok"]:
            self._terminal(request_id, record, "released")
        return {"ok": result["ok"]}


class LoopbackBroker:
    """Explicit bounded host-side transport. No proxy, redirect or retry."""
    def __init__(self, port: int):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid local broker port")
        self.url = f"http://127.0.0.1:{port}"

    def __call__(self, route: str, payload: dict) -> dict:
        if route not in {"/v1/acquire", "/v1/cancel", "/v1/heartbeat", "/v1/release", "/v1/evict_ack"}:
            raise ScopeError(404, "not found")
        with httpx.Client(timeout=3.0, trust_env=False, follow_redirects=False) as client:
            response = client.post(self.url + route, json=payload)
            response.raise_for_status()
            return response.json()


def _private_directory(directory: Path) -> Path:
    directory = Path(directory)
    try:
        info = directory.lstat()
        private = (
            directory.is_absolute() and directory.resolve(strict=True) == directory
            and stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o700
        )
    except (OSError, RuntimeError):
        private = False
    if not private:
        raise ScopeError(403, "a preallocated private socket directory is required")
    return directory


@contextmanager
def serve_socket(directory: Path, scoped: ScopedGigaAM):
    """Create only the socket in a preallocated private directory.

    Caller must stop serving before context exit. Closing the socket never
    releases a possibly running GPU job; the supervisor reconciles unknown
    leases with the host broker after confirmed worker shutdown.
    """
    directory = _private_directory(directory)
    path = directory / "gigaam.sock"
    if os.path.lexists(path):
        raise ScopeError(409, "socket path already exists")

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(3.0)
            super().setup()

        def log_message(self, *_):
            pass

        def _reply(self, status, result):
            data = json.dumps(result, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._reply(404, {"detail": "not found"})

        def do_POST(self):
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
                        or self.headers.get("Transfer-Encoding") is not None
                        or self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json"):
                    raise ScopeError(400, "expected bounded JSON body")
                if len(lengths[0]) > 8 or not 0 < int(lengths[0]) <= MAX_BODY_BYTES:
                    raise ScopeError(413, "body exceeds limit")
                data = self.rfile.read(int(lengths[0]))
                if len(data) != int(lengths[0]):
                    raise ScopeError(400, "truncated body")

                def unique(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise ValueError("duplicate key")
                        result[key] = value
                    return result

                try:
                    payload = json.loads(data, object_pairs_hook=unique)
                except (ValueError, UnicodeError, RecursionError):
                    raise ScopeError(400, "invalid JSON") from None
                result = scoped.dispatch(self.path, payload)
            except ScopeError as exc:
                self._reply(exc.status, {"detail": str(exc)})
                return
            self._reply(200, result)

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    server = Server(str(path), Handler)
    created = path.lstat()
    try:
        path.chmod(0o600)
        yield server
    finally:
        server.server_close()
        # Never remove a path replaced by an operator or another instance.
        try:
            actual = path.lstat()
            if stat.S_ISSOCK(actual.st_mode) and (actual.st_dev, actual.st_ino) == (created.st_dev, created.st_ino):
                path.unlink()
        except FileNotFoundError:
            pass


def _mark_generation(directory: Path, profile: UUID) -> None:
    """One-shot supervisor generation. Never remove automatically on exit."""
    marker = directory / "generation"
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise ScopeError(409, "socket generation already used; reconcile and allocate a new directory") from None
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(str(profile) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def main(argv=None) -> int:
    """Explicit host-side foreground process for one allocated job profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--profile-id", type=UUID, required=True)
    parser.add_argument("--broker-port", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        directory = _private_directory(args.private_dir)
        if os.path.lexists(directory / "gigaam.sock"):
            raise ScopeError(409, "socket path already exists")
        broker = LoopbackBroker(args.broker_port)
        _mark_generation(directory, args.profile_id)
        scope = ScopedGigaAM(args.profile_id, broker)
        stop = Event()
        def request_stop(_number, _frame):
            stop.set()
        handlers = {signum: signal.signal(signum, request_stop)
                    for signum in (signal.SIGINT, signal.SIGTERM)}
        try:
            with serve_socket(directory, scope) as server:
                server.timeout = 0.2
                while not stop.is_set():
                    server.handle_request()
        finally:
            for signum, previous in handlers.items():
                signal.signal(signum, previous)
        # The marker remains even on graceful shutdown; no GPU leases are
        # released by closing the listener. A runtime must reconcile first.
        return 0
    except (OSError, ValueError, ScopeError) as exc:
        print(f"Scoped GigaAM broker: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
