# AtomRL Plugin Integration Guide

This document explains the registration principles and usage of AtomRL's
plugin system for injecting ATOM rollout and Lumen FP8 training into external
RL frameworks.

---

## Architecture overview

```
┌──────────────────────────────────────────────────────────┐
│                    Host RL Framework                      │
│    (verl / vime / miles / slime)                          │
│                                                           │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────┐  │
│  │  Training    │    │  Rollout     │    │  Weight     │  │
│  │  Engine      │    │  Engine      │    │  Sync       │  │
│  └──────┬──────┘    └──────┬───────┘    └──────┬──────┘  │
│         │                  │   host export →   │         │
│         │                  │◄── ATOM reload ───┘         │
└─────────┼──────────────────┼─────────────────────────────┘
          │                  │
          ▼                  ▼
┌─────────────────┐  ┌──────────────────┐
│ Lumen FP8       │  │ ATOM Rollout     │
│ (FP8Training-   │  │ (ATOMReplica-    │
│  Manager)       │  │  Manager)        │
│                 │  │                  │
│ atomrl/        │  │ atomrl/engine/  │
│ quantization/   │  │ inference/       │
└─────────────────┘  └──────────────────┘
```

The plugin layer (`atomrl/plugin/`) sits between the host framework and
AtomRL's core modules. Framework files preserve host-defined signatures while
private helpers centralize lifecycle, checkpoint reload, and output conversion.

---

## Registration principles

### 1. Thin wiring only

Plugin files must not implement RL algorithms or duplicate core AtomRL logic.
Framework-neutral adapter behavior belongs in private shared plugin helpers.

### 2. Weight sync uses public ATOM reload APIs

Host frameworks still decide when to sync and produce the weights; the plugin
only routes the result into ATOM through `reload_weights_from_path()`:

| Host | Export | Reload |
|---|---|---|
| verl | naive checkpoint engine streams named tensors on every rank; rank 0 writes 1 GiB safetensors shards into a fresh directory under `$ATOMRL_SHARED_WEIGHT_DIR` | every named ATOM server reloads it; the directory is removed once every reload settles |
| vime, slime | patched `MegatronTrainRayActor.update_weights` runs the host's HF disk export into `--update-weight-disk-dir/weight_vNNNNNN` | rank 0 reloads the ATOM service, all ranks barrier, rank 0 deletes the version |
| miles | patched `update_weights` calls `export_hf` into a fresh directory under `$ATOMRL_PLUGIN_WEIGHT_DIR` | rank 0 reloads the ATOM service, all ranks barrier, rank 0 deletes the version |

When ATOM servers sit on a node other than the writer's, verl requires
`ATOMRL_SHARED_WEIGHT_DIR` and miles requires `ATOMRL_PLUGIN_WEIGHT_DIR`, each
set to storage mounted at the same path on every node; without it the update
fails instead of reloading from a node-local `/dev/shm`.

Delta formats (vime/miles `disk-delta`, miles `export_dir`) are rejected
because they never produce a complete checkpoint.

The Megatron hosts' barrier after the reload runs on a dedicated gloo group
whose timeout is `ATOMRL_PLUGIN_RELOAD_TIMEOUT_S` (default 7200 s), not on the
host's default group: that one times out at `--distributed-timeout-minutes`
(10 minutes by default), and a 30B reload into eight replicas can outlast it.

verl's rollout adapter forwards the trainer's `global_steps` to every ATOM
server after a reload. Each server returns it in `TokenOutput.extra_fields`,
which verl 0.10's agent loop requires to compute `min_global_steps`.

Ray builds an actor's method table when it loads the actor class, before
`__init__`, so the `update_weights` patch cannot be applied from
`custom_megatron_init`: Ray would keep calling the host's original method.
`atomrl.plugin._host_import_hook` patches the class as its module is imported
instead. `python -m atomrl.plugin._host_import_hook` writes a `.pth` file that
arms the hook in every interpreter, Ray workers included; it does nothing
unless `ATOMRL_PLUGIN_ROLLOUT=atom`. `Dockerfile.plugin` runs it, and a bare
environment needs it once.

### 3. Function signatures are frozen by the host framework

The hook signatures are dictated by each framework's loader and must match
exactly. Extending them requires a change in the host framework.

### 4. Entry-points vs CLI paths

| Framework | Mechanism | When loaded |
|---|---|---|
| verl | Python packaging entry-points (`importlib.metadata`) | On `import verl` |
| vime | `importlib.import_module` triggered by CLI args | At training startup |
| miles | `importlib.import_module` triggered by CLI args | At training startup |
| slime | `importlib.import_module` triggered by CLI args | At training startup |

---

## verl integration

### Registration mechanism

verl discovers plugins via `importlib.metadata.entry_points(group="verl.plugins")`
in `verl/__init__.py`. AtomRL declares:

```toml
# pyproject.toml
[project.entry-points."verl.plugins"]
atomrl = "atomrl.plugin.verl.register:register"
```

The `register()` function (in `atomrl/plugin/verl/register.py`) runs once on
`import verl` and mutates two registries:

**1. Rollout registry** — `_ROLLOUT_REGISTRY` is a plain `dict` in
`verl/workers/rollout/base.py`:

```python
_ROLLOUT_REGISTRY[("atom", "async")] = "atomrl.plugin.verl.register.ATOMRolloutAdapter"
```

verl resolves the FQDN string lazily via `importlib.import_module` when the
trainer requests the `"atom"` rollout backend.

**2. Engine registry** — uses `@EngineRegistry.register()` decorator in
`verl/workers/engine/base.py`:

```python
# FSDP2 engine (with Lumen FP8 support)
EngineRegistry.register(
    model_type="language_model",
    backend=["atomrl_fsdp", "atomrl_fsdp2"],
    device=["cuda"],
)(AtomRLFSDP2Engine)

# Megatron engine
EngineRegistry.register(
    model_type="language_model",
    backend="atomrl_megatron",
    device=["cuda"],
)(AtomRLMegatronEngine)
```

### Classes

| Class | Role |
|---|---|
| `ATOMRolloutAdapter` | Implements verl's `BaseRollout` ABC; forwards lifecycle calls and reloads streamed weights through a scoped checkpoint |
| `AtomRLFSDP2Engine` | Wraps `atomrl.engine.training.fsdp_engine.FSDP2EngineWithLMHead`; supports FP8 via `quant_config` |
| `AtomRLMegatronEngine` | Wraps `atomrl.engine.training.megatron_engine.MegatronEngineWithLMHead`; delegates via `__getattr__` |

### Usage

```yaml
# verl hydra config — FSDP2 training + ATOM rollout
actor_rollout_ref:
  rollout:
    name: atom
    mode: async
trainer:
  engine:
    backend: atomrl_fsdp2      # or atomrl_fsdp
```

```yaml
# verl hydra config — Megatron training + ATOM rollout
actor_rollout_ref:
  rollout:
    name: atom
    mode: async
trainer:
  engine:
    backend: atomrl_megatron
```

### Control

```bash
# Load only atomrl (ignore other plugins):
export VERL_USE_EXTERNAL_PLUGINS=atomrl

# Disable all external plugins:
export VERL_USE_EXTERNAL_PLUGINS=none
```

---

## vime integration

### Registration mechanism

vime resolves hook functions at runtime using
`vime.utils.misc.load_function(path)`, which calls
`importlib.import_module(module_path)` and `getattr(module, attr)`. Each hook
must be a top-level function in its module.

### Hook reference

| CLI argument | Dotted path | Signature |
|---|---|---|
| `--custom-megatron-init-path` | `atomrl.plugin.vime.hooks.custom_megatron_init` | `(args: Namespace) -> None` |
| `--custom-model-provider-path` | `atomrl.plugin.vime.hooks.custom_model_provider` | `(pre_process: bool, post_process: bool, vp_stage: int \| None = None) -> GPTModel` |
| `--rollout-function-path` | `atomrl.plugin.vime.hooks.generate_rollout` | `(args, rollout_id: int, data_source, evaluation: bool = False) -> RolloutFnTrainOutput \| RolloutFnEvalOutput` |

Weight sync is not a hook. The plugin patches the train actor's
`update_weights`, so `--custom-update-weight-post-write-path` remains the
host's publish hook and ATOM reloads whether or not it is set.

### Hook sequencing

```
vime startup
  │
  ├─ Megatron distributed init
  │    └─ custom_megatron_init(args)           ← creates FP8TrainingManager
  │         stores in process-local plugin state (host args may be immutable)
  │
  ├─ Model construction
  │    └─ custom_model_provider(...)           ← builds GPTModel, applies FP8
  │         reads the process-local FP8 manager
  │
  └─ Training loop
       └─ generate_rollout(args, ...)          ← drives ATOM rollout
            reads args._atomrl_atom_manager
```

### Prerequisites

Before training starts, use the lifecycle helper:

```python
from atomrl.plugin.vime.lifecycle import setup_atom_manager, teardown_atom_manager

setup_atom_manager(args, my_worker_group)
try:
    train()
finally:
    teardown_atom_manager(args)
```

For FP8 training, set `args.atomrl_fp8_config` before Megatron init:

```python
from atomrl.core.config import QuantizationConfig, TrainingQuantConfig

args.atomrl_fp8_config = QuantizationConfig(
    training=TrainingQuantConfig(fp8="fp8", fp8_recipe="blockwise"),
)
```

---

## miles and slime integration

miles and slime expose the same Megatron, FP8 reset, lifecycle, and checkpoint
reload hooks as vime. Their rollout wrappers import host-native `Sample` and
`RolloutFn*Output` classes only when called.

## ATOM rollout service for Megatron hosts

With `ATOMRL_PLUGIN_ROLLOUT=atom`, `custom_megatron_init` gathers every
trainer rank's node and GPU, and rank 0 starts a named Ray actor
(`atomrl-atom-rollout-<ray job id>` in namespace `atomrl`) that launches one
ATOM replica per trainer GPU. The job id keeps two trainings on one Ray
cluster from sharing a service, and a second `start` with a different model or
GPU layout is rejected. Rank 0 keeps its handle for the life of the trainer: Ray
reclaims a non-detached actor, named or not, once its creator drops the last
handle. The host's own inference engines are disabled by the launcher, and the
launcher exports `RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1` before
`ray start` because the hosts pick their GPU by node-local id.

The rollout function finds the service by name and sends one
`generate_group` request per prompt group, round-robin over the replicas. It
preserves the host sampling parameters, requests rollout log-probabilities,
runs the host reward function, and applies the host dynamic-sampling filter,
oversampling until the batch is full or `ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS`
is exhausted. ATOM stays resident between rollouts unless
`ATOMRL_PLUGIN_ATOM_SLEEP=1`.

`atomrl.plugin.dapo_reward.overlong_reward_post_process` adds DAPO's overlong
penalty before group normalization, matching verl's `dapo` reward manager.

The four DAPO smokes in `examples/plugin/` share this wiring; the Megatron
hosts use the common launcher `megatron_dapo_atom_smoke.sh`.

---

## Injection scope summary

| Component | verl | vime | miles | slime |
|---|---|---|---|---|
| **Lumen FSDP2 training** | `AtomRLFSDP2Engine` | — | — | — |
| **Lumen Megatron training** | `AtomRLMegatronEngine` | hooks | hooks | hooks |
| **ATOM rollout** | rollout replica + adapter | named ATOM service | named ATOM service | named ATOM service |
| **Weight sync** | tensor stream → rank-0 safetensors → all servers reload | HF disk export → rank-0 reload | `export_hf` → rank-0 reload | HF disk export → rank-0 reload |
| **Lifecycle** | replica | `custom_megatron_init` | `custom_megatron_init` | `custom_megatron_init` |

---

## Adding a new framework

To support an additional framework:

1. Create `atomrl/plugin/<framework>/__init__.py` and a hooks module.

2. Identify the framework's hook discovery mechanism:
   - Entry-points? → Add to `pyproject.toml` and write a `register()` function.
   - CLI path? → Write functions matching the exact expected signatures.
   - Hardcoded import? → Create the expected package/module name.

3. Write top-level host-signature wrappers and delegate shared behavior to the
   private helpers in `atomrl.plugin`.

4. Add usage instructions to this document and `atomrl/plugin/README.md`.

---

## Source code reference

| File | What |
|---|---|
| `atomrl/plugin/verl/register.py` | verl entry-point, `ATOMRolloutAdapter`, `AtomRLMegatronEngine` |
| `atomrl/plugin/{vime,miles,slime}/hooks.py` | host-signature wrappers and native rollout types |
| `atomrl/plugin/_lifecycle.py` | public `ATOMReplicaManager` setup/teardown |
| `atomrl/plugin/_megatron_hooks.py` | shared Megatron, FP8 reset, and checkpoint reload logic |
| `atomrl/plugin/_atom_service.py` | named ATOM rollout service started from the trainer |
| `atomrl/plugin/_weight_sync.py` | `update_weights` patches for vime, slime, and miles |
| `atomrl/plugin/_host_import_hook.py` | applies those patches when Ray imports the host actor module |
| `atomrl/plugin/_sglang_host_rollout.py` | group rollout and dynamic sampling for the Megatron hosts |
| `atomrl/plugin/dapo_reward.py` | DAPO overlong penalty reward post-process |
| `atomrl/plugin/verl/atom_replica.py` | verl `RolloutReplica` backed by named ATOM servers |
| `atomrl/quantization/fp8_training.py` | `FP8TrainingManager` (core FP8 logic) |
| `atomrl/engine/inference/atom_ray_server.py` | `ATOMReplicaManager`, `ATOMRayServer` (core ATOM logic) |
| `atomrl/engine/training/megatron_engine.py` | `MegatronEngine`, `MegatronEngineWithLMHead` |

## Isolated compatibility validation

Plugin compatibility is not part of the public AtomRL unit suite and does not
install host frameworks into public images. `examples/plugin/Dockerfile.plugin`
creates four isolated targets on top of the AtomRL DAPO image and pins:

- verl `0.10.0` with `TransferQueue==0.1.12`
- vime `a29de73749b3f3a9da521b4db0789c7b73c5b735`
- miles `54279916cbd05d4e914fc4c2b2adde21eaae8b83`, Megatron-LM `miles-main` at `e82afba`
- slime `8ec3d9edd9d19ac08e989770dad502f9e3d4db89`

Host requirements are installed with uv overrides pinned to the base image's
torch, triton, ray, transformers, and vLLM, so no host replaces the ROCm stack.

Run all targets with `bash atomrl/examples/plugin/test.sh`.
