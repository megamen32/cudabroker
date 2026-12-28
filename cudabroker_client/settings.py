"""Per-model settings: where a model lives, when it leaves, who stands in for it.

One JSON file describes every model a service hosts, whatever the model is:

    {"models": {
       "big":   {"device": "cuda", "unload": "on_demand", "keep_in_ram": true,
                 "standby": ["small"], "standby_after_ms": 1000},
       "small": {"device": "cpu"}}}
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

SETTINGS_ENV = "MESHCOMPUTE_MODELS"


@dataclass(frozen=True)
class ModelSettings:
    device: str = "cuda"
    # on_demand: the model stays on the GPU until another model needs the room.
    # never: nothing pushes it out. A CPU model is never unloaded.
    unload: str = ""
    # Keep the weights in RAM after the GPU copy is dropped, so that the next
    # load is a copy instead of a read from disk.
    keep_in_ram: bool = False
    # Loaded models that answer while this one is not on the GPU, best first.
    standby: tuple[str, ...] = ()
    # How long a request waits for this model before a standby answers it.
    standby_after_ms: int = 1000
    # CPU threads for a model with device "cpu"; 0 leaves the library default.
    threads: int = 0


def parse_model_settings(data) -> dict[str, ModelSettings]:
    if not isinstance(data, dict) or set(data) != {"models"} or not isinstance(data["models"], dict):
        raise ValueError('model settings must be {"models": {...}}')
    known = {field.name for field in fields(ModelSettings)}
    result = {}
    for name, raw in data["models"].items():
        if not isinstance(raw, dict) or set(raw) - known:
            raise ValueError(f"{name}: unknown settings {sorted(set(raw) - known) if isinstance(raw, dict) else raw}")
        value = dict(raw)
        value["standby"] = tuple(value.get("standby", ()))
        settings = ModelSettings(**value)
        default = "never" if settings.device == "cpu" else "on_demand"
        settings = ModelSettings(**{**value, "unload": settings.unload or default})
        if settings.device not in ("cuda", "cpu"):
            raise ValueError(f"{name}: device must be cuda or cpu")
        if settings.unload not in ("on_demand", "never"):
            raise ValueError(f"{name}: unload must be on_demand or never")
        if settings.device == "cpu" and (settings.unload != "never" or settings.keep_in_ram or settings.standby):
            raise ValueError(f"{name}: a CPU model is always loaded and needs no standby")
        for key in ("standby_after_ms", "threads"):
            number = getattr(settings, key)
            if type(number) is not int or number < 0:
                raise ValueError(f"{name}: {key} must be a whole number, 0 or more")
        if type(settings.keep_in_ram) is not bool:
            raise ValueError(f"{name}: keep_in_ram must be true or false")
        result[name] = settings
    for name, settings in result.items():
        for other in settings.standby:
            if other not in result or result[other].device != "cpu":
                raise ValueError(f"{name}: standby {other!r} must be a CPU model of the same file")
    return result


def load_model_settings(path: str | os.PathLike | None = None) -> dict[str, ModelSettings]:
    """Read the file given or named by MESHCOMPUTE_MODELS; no file means defaults."""
    path = path or os.getenv(SETTINGS_ENV)
    return parse_model_settings(json.loads(Path(path).read_text())) if path else {}
