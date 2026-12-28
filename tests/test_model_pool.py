"""A standby answers while the model loads; weights kept in RAM skip the loader."""
import threading
import time

import pytest

from cudabroker_client.managed import ManagedModel
from cudabroker_client.pool import ModelPool, ResidentModel
from cudabroker_client.settings import parse_model_settings


class Lease:
    status = "active"

    def touch(self, **kwargs):
        return self.status

    def evict_ack(self):
        pass

    def release(self):
        pass


class SlowModel:
    """A GPU model whose load waits for the test."""

    def __init__(self):
        self.gate, self.loads, self.ready = threading.Event(), 0, False

    def acquire(self):
        self.loads += 1
        self.gate.wait(5)
        self.ready = True

    def reserve(self):
        return self.ready

    def touch(self, active=True):
        pass


def pool(big, *standbys, after=20):
    names = [f"small{i}" for i in range(len(standbys))]
    settings = parse_model_settings({"models": {
        "big": {"standby": names, "standby_after_ms": after}, **{name: {"device": "cpu"} for name in names}}})
    result = ModelPool(settings)
    result.add("big", big)
    for name, model in zip(names, standbys):
        result.add(name, model)
    return result


def loaded(value="cpu"):
    model = ResidentModel(lambda: value)
    model.acquire()
    return model


def test_standby_answers_until_the_model_is_loaded_and_the_load_is_shared():
    big = SlowModel()
    models = pool(big, loaded())
    started = time.time()
    assert [models.pick("big") for _ in range(3)] == ["small0"] * 3
    assert time.time() - started < 1
    big.gate.set()
    models._loading["big"].join(5)
    assert models.pick("big") == "big"
    assert big.loads == 1


def test_a_quick_load_needs_no_standby():
    big = SlowModel()
    big.gate.set()
    assert pool(big, loaded(), after=2000).pick("big") == "big"


def test_only_a_loaded_standby_that_fits_the_request_answers():
    big = SlowModel()
    models = pool(big, ResidentModel(lambda: "cold"), loaded("a"), loaded("b"))
    assert models.pick("big") == "small1"
    assert models.pick("big", lambda name: name == "small2") == "small2"
    assert models.pick("big", lambda name: False) == "big"
    big.gate.set()


def test_start_loads_the_standby_before_the_big_model():
    order = []
    settings = parse_model_settings({"models": {
        "big": {"keep_in_ram": True, "standby": ["small"]}, "small": {"device": "cpu"}, "other": {}}})
    models = ModelPool(settings)
    done = threading.Event()

    class Big(SlowModel):
        def acquire(self):
            order.append("big")
            done.set()

    models.add("big", Big())
    models.add("other", ResidentModel(lambda: order.append("other")))
    models.add("small", ResidentModel(lambda: order.append("small") or 1))
    models.start()
    assert done.wait(5)
    assert order == ["small", "big"]


def managed(**options):
    loads = []
    model = ManagedModel("m", lambda: loads.append(1) or ["weights"], **options)
    return model, loads


def on_gpu(model):
    model.model = model._put_on_gpu()
    model.current_device, model.lease = "cuda", Lease()


def test_weights_stay_in_ram_between_two_stays_on_the_gpu():
    moves = []
    model, loads = managed(to_ram=lambda m: moves.append("ram"), to_gpu=lambda m: moves.append("gpu"))
    on_gpu(model)
    first = model.model
    model._evict_to_cpu()
    assert not model.ready and model.parked is first
    on_gpu(model)
    assert model.model is first and model.parked is None
    assert (len(loads), moves) == (1, ["ram", "gpu"])


def test_a_failed_move_to_ram_falls_back_to_the_loader():
    def broken(model):
        raise RuntimeError("no memory")

    model, loads = managed(to_ram=broken, to_gpu=lambda m: None)
    on_gpu(model)
    model._evict_to_cpu()
    assert model.parked is None
    on_gpu(model)
    assert len(loads) == 2


def test_pinned_model_is_always_reported_in_use():
    model, _ = managed(pinned=True)
    on_gpu(model)
    calls = []
    model.lease.touch = lambda **kwargs: calls.append(kwargs) or "active"
    model.begin_inference()
    model.end_inference()
    assert calls[-1]["active"] is True


def test_reserve_reports_a_lost_lease():
    model, _ = managed()
    on_gpu(model)
    assert model.reserve()
    model.lease.status = "evicted"
    assert not model.reserve()
    with pytest.raises(ValueError):
        ManagedModel("m", lambda: 1, to_ram=lambda m: None)


def test_a_request_at_startup_waits_for_the_standby_not_for_the_model():
    big, gate = SlowModel(), threading.Event()
    models = pool(big, ResidentModel(lambda: gate.wait(5) and "cpu"))
    models.start()
    threading.Timer(0.1, gate.set).start()
    assert models.pick("big") == "small0"
    big.gate.set()


def test_a_cancelled_request_does_not_wait_for_the_startup():
    gate = threading.Event()
    models = pool(SlowModel(), ResidentModel(lambda: gate.wait(5) and "cpu"))
    models.start()
    assert models.pick("big", cancelled=lambda: True) == "big"
    gate.set()


def test_only_the_first_request_of_a_load_waits_for_the_model():
    big = SlowModel()
    models = pool(big, loaded(), after=300)
    assert models.pick("big") == "small0"
    started = time.monotonic()
    assert models.pick("big") == "small0"
    assert time.monotonic() - started < 0.2
    big.gate.set()
