# `atomrl.mori_pull`: using MORI weight sync from another framework

`atomrl.mori_pull` moves trainer weights into rollout engines with `mori.pull` (the
transfer itself lives in MORI). Nothing here depends on AtomRL's trainer, so another RL
framework can use it by supplying four things. AtomRL's own wiring
(`atomrl/transfer/mori_pull_sync.py`, `RLTrainer._init_mori_pull_weight_sync`) is the
worked example for each.

## How it fits together

```
offline, once per layout (cached)              every sync
---------------------------------              ----------------------------------
probe trainer ranks  ──┐                       Session.sync(version)
probe rollout ranks  ──┴─> join ─> plan.pt        trainers: prepare_source
                                                  rollouts: receive  (pulls via MORI)
Session.init(): register every rank, check the plan once
```

A *plan* says which bytes of each rollout parameter come from which trainer parameter.
It is built by loading a synthetic checkpoint through each side's own loader (so it
sees exactly the layout the job has) and joining the two results. `plan=auto` builds it
on first use and caches it by checkpoint, layouts and code versions.

## What a framework provides

1. **A `Dispatcher`** (`session.Dispatcher`): two async calls over your RPC layer.
   - `trainers(fn, **kw)`: call `atomrl.mori_pull.runtime.trainer_call(fn, kw, side=...,
     rank=..., world=...)` on every trainer rank; return results in rank order.
   - `rollouts(fn, per_replica)`: on every rank of every rollout replica, call the
     engine's forwarding method with `fn` and `per_replica[i]`.
   AtomRL's is `AtomRLDispatcher` (Ray worker group plus vLLM Ray servers).

2. **A trainer side**: a `Side` (`adapters/protocols.py`) whose `tensors()` yields
   `(name, tensor)` for the weights this rank holds, on the GPU, under the names the
   probe produced. For a Megatron module it is `MegatronChunksSide(chunks)`. The
   `side` callable you pass to `trainer_call` builds it on demand.

3. **The rollout-rank target.** For vLLM, forward your worker extension's
   `weight_sync_call(fn, kw)` to `adapters/rollouts/vllm/runtime.py:rollout_call(self, fn,
   kw)`. It builds a `VllmRuntimeSide` over the worker's model and calls into
   `runtime`. Another engine needs its own `RolloutSide` and equivalent function.

4. **A plan source.** Either pass `plan=<path>` or let `resolve_plan` build one:
   - `trainer=("megatron", engine_config)`: the default Megatron probe runs
     `MegatronNativeEngine`'s own model construction. If your trainer builds models
     differently, pass `trainer=("factory", engine_config)` and
     `trainer_factory="your.module:YourFactory"`, a `TrainerModelFactory`
     (`adapters/protocols.py`): `setup`, `replicas`, `build`, `load_hf`, `tensors`,
     `replica_kind`. The probe instantiates it in every torchrun process with no
     arguments.
   - `rollout=("vllm", engine_kwargs)`: the vLLM engine arguments that affect loaded
     weights (parallel sizes, quantization, ...).
   - `rollout_prepare=("pkg.mod:fn", ...)`: functions that patch the rollout engine
     before it loads (quantization patches). The probe runs the same ones, so the
     plan matches the patched engine. They take no arguments and are applied once per
     process.

Then:

```python
session = Session(dispatcher, n_replicas,
                  plan_path=resolve_plan(plan="auto", model_dir=..., trainer=..., rollout=...,
                                         n_trainer=..., n_vllm=n_replicas,
                                         rollout_prepare=..., trainer_factory=...))
await session.init()            # registers ranks, verifies the plan once
stats = await session.sync(step)   # call after each optimizer step
```

`init` fails with `WeightSyncCheckError` if the plan does not map the trainer's weights
onto the rollout's own load. Run it with the real model at least once.

## Adding an engine

Implement the protocols in `adapters/protocols.py` and give the adapter a folder with
the same file roles as the built-ins:

| File | Contents |
| --- | --- |
| `adapter.py` | `layout_key` and the planner class (`TrainerPlanner` or `RolloutPlanner`): `validate`, `layout_key`, `world_size`, `capture_maps`, `versions`, `code_paths` (files whose contents change the plan; they go into the cache key). |
| `runtime.py` | the live-rank side (`Side` or `RolloutSide`) and any forwarding function. |
| `model.py` | one rank built on CPU with the engine's own loader, which the probe maps. |

Register it with `registry.register("rollouts", "name", Class)` (or a Python entry point
in the group `atomrl.mori_pull.rollouts` / `.trainers`), then pass `"name"` in the
`rollout=` or `trainer=` tuple. `tests/unit/mori_pull/test_protocols.py` shows how the
built-ins are checked against the protocols.

## Requirements and limits

- MORI built with `mori.pull`; `require_weight_sync()` raises a clear error if absent.
- The plan file is read by path on every rank, so for now it must be on a filesystem
  all nodes share (checklist C1 tracks sending it through the dispatcher instead).
- Building a plan runs torchrun probes and needs a node with a visible GPU, even though
  the models are built on CPU.
- Weights move as BF16. vLLM `fp8_per_block` online quantization is supported by
  copying BF16 checkpoint tensors and letting vLLM quantize them; other quantizations
  are rejected by `validate`.
- Tuning and debug switches are `MORI_PULL_*` (MORI side) and `ATOMRL_MORI_PULL_*`
  (orchestration: `STATS`, `PROFILE_LOAD`). A framework that launches rollout engines
  in separate processes must forward both prefixes to them (see
  `_copy_vllm_runtime_env` in `vllm_ray_server.py`).
