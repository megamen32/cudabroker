"""The settings file is one format for every model."""
import json

import pytest

from cudabroker_client.settings import load_model_settings, parse_model_settings


def test_defaults_and_file(tmp_path, monkeypatch):
    assert load_model_settings() == {}
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": {
        "big": {"keep_in_ram": True, "standby": ["small"], "standby_after_ms": 500},
        "small": {"device": "cpu", "threads": 4}}}))
    monkeypatch.setenv("MESHCOMPUTE_MODELS", str(path))
    models = load_model_settings()
    assert (models["big"].device, models["big"].unload) == ("cuda", "on_demand")
    assert models["big"].standby == ("small",)
    assert (models["small"].device, models["small"].unload) == ("cpu", "never")


@pytest.mark.parametrize("models", [
    {"a": {"ttl": 5}},
    {"a": {"device": "tpu"}},
    {"a": {"unload": "120"}},
    {"a": {"standby": ["missing"]}},
    {"a": {"standby": ["b"]}, "b": {}},
    {"a": {"device": "cpu", "unload": "on_demand"}},
    {"a": {"standby_after_ms": -1}},
    {"a": {"keep_in_ram": "yes"}},
])
def test_mistakes_are_refused(models):
    with pytest.raises(ValueError):
        parse_model_settings({"models": models})
