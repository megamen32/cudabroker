"""The models one service hosts, run by their settings.

The pool holds GPU models (ManagedModel) and CPU models (ResidentModel) under
their names. pick() says which one answers a request: the model itself when it
is on the GPU or gets there in time, otherwise its first loaded standby that
can serve the request, while the model keeps loading in the background.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Callable, Generic, Iterator, TypeVar

from .settings import ModelSettings

T = TypeVar("T")
log = logging.getLogger("cudabroker_client.pool")


class ResidentModel(Generic[T]):
    """A CPU model: loaded once, never unloaded, one request at a time."""

    def __init__(self, loader: Callable[[], T]):
        self.loader = loader
        self.model: T | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def acquire(self) -> T:
        with self._lock:
            if self.model is None:
                self.model = self.loader()
            return self.model

    @contextmanager
    def inference(self) -> Iterator[T]:
        model = self.acquire()
        with self._lock:
            yield model

    def release(self) -> None:
        with self._lock:
            self.model = None


class ModelPool:
    def __init__(self, settings: dict[str, ModelSettings]):
        self.settings = settings
        self.entries: dict[str, object] = {}
        self._loading: dict[str, threading.Thread] = {}
        self._loading_since: dict[str, float] = {}
        self._lock = threading.Lock()
        self._standbys_loaded = threading.Event()
        self._standbys_loaded.set()  # until start() has something to load

    def setting(self, name: str) -> ModelSettings:
        return self.settings.get(name) or ModelSettings(unload="on_demand")

    def add(self, name: str, entry) -> None:
        self.entries[name] = entry

    def start(self) -> None:
        """Load at once what must always be ready: CPU models and pinned or RAM-kept GPU ones."""
        cpu = [name for name in self.entries if self.setting(name).device == "cpu"]
        gpu = [name for name in self.entries if name not in cpu
               and (self.setting(name).keep_in_ram or self.setting(name).unload == "never")]

        def run() -> None:
            for name in cpu:  # the standbys first: they cover for the rest
                self.load(name).join()
            self._standbys_loaded.set()
            for name in gpu:
                self.load(name).join()
        self._standbys_loaded.clear()
        threading.Thread(target=run, name="model-pool-start", daemon=True).start()

    def load(self, name: str) -> threading.Thread:
        """Load a model in the background; calls made meanwhile share one load."""
        with self._lock:
            thread = self._loading.get(name)
            if thread is None or not thread.is_alive():
                thread = threading.Thread(target=self._load, args=(name,), name=f"load-{name}", daemon=True)
                self._loading[name], self._loading_since[name] = thread, time.monotonic()
                thread.start()
            return thread

    def _load(self, name: str) -> None:
        entry = self.entries[name]
        try:
            entry.acquire()
            if hasattr(entry, "touch"):
                entry.touch(active=False)
        except Exception:
            log.exception("cannot load %s", name)

    def pick(self, name: str, serves: Callable[[str], bool] = lambda standby: True,
             cancelled: Callable[[], bool] = lambda: False) -> str:
        """Name the model that answers now. serves() tells whether a standby fits the request."""
        settings = self.setting(name)
        if not settings.standby:
            return name
        entry = self.entries[name]

        def usable() -> bool:
            return entry.ready and entry.reserve()

        def standby() -> str | None:
            return next((other for other in settings.standby
                         if other in self.entries and self.entries[other].ready and serves(other)), None)
        if usable():
            return name
        other = standby()
        while other is None and not self._standbys_loaded.is_set() and not cancelled():
            time.sleep(0.05)  # the service has just started: a standby comes long before the model
            if usable():
                return name
            other = standby()
        if other is None:
            return name
        loading = self.load(name)  # only the first request of a load waits for it
        loading.join(max(0.0, self._loading_since[name] + settings.standby_after_ms / 1000 - time.monotonic()))
        if usable():
            return name
        log.info("%s is loading, %s answers", name, other)
        return other

    def release(self) -> None:
        for name, entry in self.entries.items():
            try:
                entry.release()
            except Exception:
                log.exception("cannot release %s", name)
