from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Callable, Generic, Iterator, TypeVar

from .config import ClientConfig
from .lease import CancellableAcquisition, LeaseHandle, gpu_lease
from .sampler import memory_allocated_mb

T = TypeVar("T")
log = logging.getLogger(__name__)
LOST_LEASE_STATUSES = {"evicted", "unknown", "dead", "released"}
LOADING_HEARTBEAT_FLOOR = 1.0


def loading_heartbeat_interval() -> float:
    try:
        return max(LOADING_HEARTBEAT_FLOOR, float(ClientConfig().heartbeat_interval))
    except Exception:
        return 5.0


class AcquisitionError(RuntimeError):
    def __init__(self, outcome):
        super().__init__(f"acquisition {outcome.status}")
        self.outcome = outcome


class ManagedModel(Generic[T]):
    def __init__(self, model_id: str, loader: Callable[[], T], vram_mb: float | None = None,
                 gpu_priority: int = 0, cpu_capable: bool = False,
                 cpu_fallback: Callable[[], T] | None = None, client_id: str | None = None,
                 worker_id: str | None = None, to_ram: Callable[[T], None] | None = None,
                 to_gpu: Callable[[T], None] | None = None, pinned: bool = False):
        """to_ram and to_gpu keep the weights in RAM between two stays on the GPU:
        to_ram frees the VRAM of a loaded model, to_gpu brings the same object
        back. pinned: once loaded, no other model can push this one out."""
        if (to_ram is None) != (to_gpu is None):
            raise ValueError("to_ram and to_gpu go together")
        self.to_ram = to_ram
        self.to_gpu = to_gpu
        self.pinned = pinned
        self.parked: T | None = None
        self.model_id = model_id
        self.loader = loader
        self.vram_mb = vram_mb
        self.gpu_priority = gpu_priority
        self.cpu_capable = cpu_capable
        self.cpu_fallback = cpu_fallback
        self.client_id = client_id
        self.worker_id = worker_id
        self.current_device = "unloaded"
        self.model: T | None = None
        self.lease: LeaseHandle | None = None
        self._cm = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._active_until = 0.0
        self._held_until = 0.0
        self._active_count = 0

    def __enter__(self) -> T:
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def acquire(self, cancellation=None, acquisition=None) -> T:
        with self._lock:
            if cancellation is not None and cancellation.is_set():
                raise RuntimeError(f"acquisition cancelled for {self.model_id}")
            if self.model is not None and self.current_device == "cuda":
                if self.touch(active=True) not in LOST_LEASE_STATUSES:
                    return self.model
                # The broker had taken the idle model back, and touch() has just
                # unloaded it. That is routine: load it again under a new lease.
            if cancellation is None:
                self._cm = gpu_lease(
                    self.model_id,
                    self.vram_mb,
                    self.gpu_priority,
                    self.cpu_capable,
                    client_id=self.client_id,
                    worker_id=self.worker_id,
                )
                self.lease = self._cm.__enter__()
            else:
                acquisition = acquisition or CancellableAcquisition(
                    self.model_id, self.vram_mb, self.gpu_priority, self.cpu_capable,
                    client_id=self.client_id, worker_id=self.worker_id)
                outcome = acquisition.acquire()
                if outcome.status != "granted" or outcome.lease is None:
                    raise AcquisitionError(outcome)
                if cancellation.is_set():
                    raise AcquisitionError(acquisition.cancel())
                if hasattr(acquisition, 'claim') and not acquisition.claim():
                    raise AcquisitionError(acquisition.cancel())
                @contextmanager
                def granted_lease():
                    try:
                        yield outcome.lease
                    finally:
                        outcome.lease.release()
                self._cm = granted_lease()
                self.lease = self._cm.__enter__()
                if cancellation.is_set():
                    self._cm.__exit__(None, None, None)
                    self._cm = None
                    self.lease = None
                    raise RuntimeError(f"acquisition cancelled for {self.model_id}")
            if self.lease.local_mode:
                cm = self._cm
                self.lease = None
                self._cm = None
                cm.__exit__(None, None, None)
                if self.cpu_fallback is None:
                    raise RuntimeError(
                        f"cudabroker unavailable; unmanaged GPU load refused for {self.model_id}"
                    )
                self.model = self.cpu_fallback()
                self.current_device = "cpu"
                return self.model
            self.lease.touch(active=False, state="loading")
            with self._loading_heartbeat():
                # The first memory sample imports torch, slow from a cold disk.
                before = memory_allocated_mb()
                self.model = self._put_on_gpu()
                after = memory_allocated_mb()
            sample = (after - before) if before is not None and after is not None and after >= before else self.vram_mb
            self.current_device = "cuda"
            # Keep the newly granted lease protected while the caller moves
            # from acquire() into inference(). Otherwise another broker
            # request can evict the just-loaded model in that handoff window.
            status = self.touch(active=True, vram_sample_mb=sample)
            if status in LOST_LEASE_STATUSES:
                raise RuntimeError(f"GPU lease lost while loading {self.model_id}: {status}")
            self._start_heartbeat()
            return self.model

    def _put_on_gpu(self) -> T:
        if self.parked is None:
            return self.loader()
        model = self.parked
        self.to_gpu(model)
        self.parked = None
        return model

    def _take_off_gpu(self) -> None:
        """Free the VRAM; with to_ram the weights stay in RAM for the next load."""
        model, self.model = self.model, None
        if model is not None and self.current_device == "cuda" and self.to_ram is not None:
            try:
                self.to_ram(model)
                self.parked = model
            except Exception:
                log.exception("cannot keep %s in RAM, it will load from disk", self.model_id)

    @contextmanager
    def _loading_heartbeat(self) -> Iterator[None]:
        """Keep the granted lease alive for as long as the loader runs.

        The broker drops a lease after a silent CUDABROKER_LEASE_TIMEOUT, and a
        cold model easily loads longer than that. acquire() holds self._lock,
        so this thread talks to the lease directly. It ends before the caller
        reports the model as active.
        """
        lease = self.lease
        stop = threading.Event()
        interval = loading_heartbeat_interval()

        def beat() -> None:
            while not stop.wait(interval):
                try:
                    if lease.touch(active=False, state="loading") in LOST_LEASE_STATUSES:
                        return
                except Exception as e:
                    log.warning("cudabroker loading heartbeat failed for %s: %s", self.model_id, e)

        thread = threading.Thread(target=beat, name=f"cudabroker-loading-{self.model_id}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def _start_heartbeat(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._heartbeat_loop, name=f"cudabroker-heartbeat-{self.model_id}", daemon=True)
        self._thread.start()

    def _heartbeat_loop(self) -> None:
        try:
            cfg = ClientConfig()
            interval = max(1.0, float(cfg.heartbeat_interval))
        except Exception:
            interval = 5.0
        while not self._stop.wait(interval):
            try:
                with self._lock:
                    if not self.lease:
                        return
                    active = self._active_count > 0 or time.time() < self._active_until or self.held
                    state = "inference_active" if active else "loaded_idle"
                    # A heartbeat reports activity; it must never prolong it.
                    status = self.lease.touch(active=active, state=state)
                    if status in LOST_LEASE_STATUSES:
                        self._evict_to_cpu()
                        return
            except Exception as e:
                log.warning("cudabroker heartbeat failed for %s: %s", self.model_id, e)

    @property
    def held(self) -> bool:
        return self.pinned or time.time() < self._held_until

    @property
    def ready(self) -> bool:
        return self.model is not None and self.current_device == "cuda"

    def reserve(self) -> bool:
        """Protect a loaded model from eviction until the coming inference starts."""
        return self.touch(active=True) not in LOST_LEASE_STATUSES and self.ready

    def hold(self, seconds: float) -> float:
        """Keep the loaded model on the GPU for at least this many seconds.

        Until then the broker sees the lease as in use, so neither the idle TTL
        nor another model's request can unload it. The idle TTL starts to count
        when the hold ends. A shorter hold never cuts a longer one; release()
        ends it. Returns the wall-clock time at which the hold ends.
        """
        with self._lock:
            if self.current_device != "cuda" or not self.lease:
                raise RuntimeError(f"model {self.model_id} is not on the GPU")
            self._held_until = max(self._held_until, time.time() + seconds)
            status = self.lease.touch(active=True, state="inference_active")
            if status in LOST_LEASE_STATUSES:
                self._evict_to_cpu()
                raise RuntimeError(f"GPU lease lost for {self.model_id}: {status}")
            return self._held_until

    def touch(self, active: bool = True, vram_sample_mb: float | None = None, state: str | None = None) -> str:
        with self._lock:
            if not self.lease:
                return "unloaded"
            if active:
                try:
                    self._active_until = max(self._active_until, time.time() + ClientConfig().active_grace_seconds)
                except Exception:
                    self._active_until = max(self._active_until, time.time() + 30.0)
                state = state or "inference_active"
            elif self.held and state in (None, "loaded_idle"):
                active, state = True, "inference_active"
            elif state is None:
                state = "loaded_idle"
            status = self.lease.touch(active=active, vram_sample_mb=vram_sample_mb, state=state)
            if status in LOST_LEASE_STATUSES:
                self._evict_to_cpu()
            return status

    def begin_inference(self) -> T:
        """Atomically mark the lease active and return only a safe model reference."""
        with self._lock:
            if self.model is None:
                raise RuntimeError(f"model {self.model_id} is not loaded")
            if self.current_device == "cpu":
                return self.model
            if self.current_device != "cuda" or not self.lease:
                raise RuntimeError(f"model {self.model_id} has no active GPU lease")
            status = self.lease.touch(active=True, state="inference_active")
            if status in LOST_LEASE_STATUSES:
                self._evict_to_cpu()
                if self.current_device == "cpu" and self.model is not None:
                    return self.model
                raise RuntimeError(f"GPU lease lost for {self.model_id}: {status}")
            self._active_count += 1
            return self.model

    def end_inference(self) -> None:
        with self._lock:
            if self._active_count > 0:
                self._active_count -= 1
            if self._active_count > 0:
                return
            self._active_until = 0.0
            if not self.lease:
                return
            self.touch(active=False)

    @contextmanager
    def inference(self) -> Iterator[T]:
        model = self.begin_inference()
        try:
            yield model
        finally:
            self.end_inference()

    def _evict_to_cpu(self) -> None:
        with self._lock:
            if self.current_device != "cuda":
                return
            self._take_off_gpu()
            self.current_device = "evicted"
            self._active_count = 0
            self._held_until = 0.0
            lease = self.lease
            cm = self._cm
            self.lease = None
            self._cm = None
            # Free the model and allocator cache before acknowledging eviction;
            # the broker must not promote queued work while VRAM is still owned.
            self._empty_cuda_cache()
            if lease:
                lease.evict_ack()
            if cm:
                try:
                    cm.__exit__(None, None, None)
                except Exception:
                    pass
            if self.cpu_fallback:
                self.model = self.cpu_fallback()
                self.current_device = "cpu"

    @staticmethod
    def _empty_cuda_cache() -> None:
        # Native CUDA runtimes such as CTranslate2 release their allocations
        # from object finalizers rather than PyTorch's allocator.  Run GC
        # before acknowledging eviction, then clear any PyTorch-owned cache.
        gc.collect()
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
        except Exception:
            pass

    def release(self) -> None:
        with self._lock:
            self._stop.set()
            if self.lease:
                try:
                    self.lease.touch(active=False, state="unloading")
                except Exception:
                    pass
            self._take_off_gpu()
            self.current_device = "unloaded"
            self._active_count = 0
            self._active_until = 0.0
            self._held_until = 0.0
            self._empty_cuda_cache()
            if self.lease:
                self.lease.release()
            if self._cm:
                self._cm.__exit__(None, None, None)
            self.lease = None
            self._cm = None
