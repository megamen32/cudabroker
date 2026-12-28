# Model settings

One JSON file sets, for any model a service hosts, where it lives, when it
leaves and who answers while it loads. The service reads the file named by
`MESHCOMPUTE_MODELS`; without a file every model uses the defaults.

```json
{
  "models": {
    "large-v3":      {"keep_in_ram": true, "standby": ["gigaam-v3-cpu", "base-cpu"], "standby_after_ms": 1000},
    "gigaam-v3":     {},
    "gigaam-v3-cpu": {"device": "cpu", "threads": 6},
    "base-cpu":      {"device": "cpu", "threads": 6}
  }
}
```

| Setting | Values | Default | Meaning |
| --- | --- | --- | --- |
| `device` | `cuda`, `cpu` | `cuda` | where the model runs |
| `unload` | `on_demand`, `never` | `on_demand` on the GPU, `never` on the CPU | `on_demand`: the model stays loaded until another one needs the room. `never`: nothing pushes it out. There is no idle timer |
| `keep_in_ram` | `true`, `false` | `false` | when the model leaves the GPU, its weights stay in RAM, so the next load is a copy and not a read from disk |
| `standby` | names of CPU models from the same file, best first | none | who answers while this model is not on the GPU. A standby takes only requests it can serve |
| `standby_after_ms` | 0 or more | `1000` | how long after the start of a load requests still wait for the model itself |
| `threads` | 0 or more | `0` (library default) | CPU threads of a CPU model |

CPU models, and GPU models with `keep_in_ram` or `unload: never`, load when the
service starts, the CPU ones first, in the order of the file: put the smallest
one first, it covers for the others. A mistake in the file stops the service at
start with the name of the model and the setting.

## Use in a service

```python
from cudabroker_client import ManagedModel, ModelPool, ResidentModel, load_model_settings

settings = load_model_settings()
pool = ModelPool(settings)
pool.add("big", ManagedModel("big", load_big, vram_mb=5200, to_ram=park, to_gpu=unpark))
pool.add("small", ResidentModel(load_small))
pool.start()

name = pool.pick("big", serves=lambda standby: can_serve(standby, request))
entry = pool.entries[name]
entry.acquire()
with entry.inference() as model:
    ...
```

`pick()` names the model that answers this request and starts the load of the
other one. Tell the client which model answered.
