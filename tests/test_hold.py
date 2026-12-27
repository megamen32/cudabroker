"""A held model stays on the GPU: the broker must see its lease as in use."""
import pytest
import cudabroker_client.managed as module
from cudabroker_client.managed import ManagedModel


class Lease:
    def __init__(self, status='active'):
        self.calls, self.status = [], status

    def touch(self, **kwargs):
        self.calls.append(kwargs)
        return self.status

    def evict_ack(self):
        self.calls.append({'evict_ack': True})

    def release(self):
        self.calls.append({'released': True})


@pytest.fixture
def now(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(module.time, 'time', lambda: now[0])
    return now


def loaded(lease=None):
    model = ManagedModel('test', lambda: object())
    model.model, model.current_device, model.lease = object(), 'cuda', lease or Lease()
    return model


def test_held_model_stays_active_after_inference_and_heartbeats(now):
    model = loaded()
    assert model.hold(120) == 1120
    model.begin_inference()
    model.end_inference()
    assert model.lease.calls[-1] == {'active': True, 'vram_sample_mb': None, 'state': 'inference_active'}

    class Stop:
        def wait(self, interval):
            now[0] += 10
            return now[0] > 1150
    model._stop = Stop()
    before = len(model.lease.calls)
    model._heartbeat_loop()
    beats = [call['active'] for call in model.lease.calls[before:]]
    assert beats == [True] * 11 + [False] * 4  # up to 1110 held, from 1120 idle


def test_shorter_hold_does_not_cut_a_longer_one(now):
    model = loaded()
    model.hold(600)
    assert model.hold(120) == 1600
    now[0] = 1590
    assert model.hold(120) == 1710


def test_release_ends_the_hold(now):
    model = loaded()
    model.hold(600)
    model.release()
    assert not model.held


def test_hold_needs_a_model_on_the_gpu(now):
    with pytest.raises(RuntimeError):
        ManagedModel('test', lambda: object()).hold(120)
    model = loaded(Lease('evicted'))
    with pytest.raises(RuntimeError, match='lost'):
        model.hold(120)
    assert not model.held
