# Framework Integrations

AtomRL's plugin layer (`atomrl/plugin/`) lets external RL frameworks use ATOM rollout and the AtomRL/Lumen training engines without forking them. The full guide is [`docs/plugin-integration.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/docs/plugin-integration.md).

| Framework | Status on `main` | Mechanism |
|---|---|---|
| [verl](https://github.com/verl-project/verl) | In-tree adapter; call `register()` explicitly on `main`, automatic discovery ships with [ROCm/ATOM#3847](https://github.com/ROCm/ATOM/pull/3847) | Python entry point `verl.plugins` |
| vime | In-tree adapter | Hook functions named on the vime command line |
| [slime](https://github.com/THUDM/slime), [MILES](https://github.com/radixark/miles) | External compatibility targets, no in-tree adapter yet | Adapters in review ([ROCm/ATOM#3847](https://github.com/ROCm/ATOM/pull/3847)) |

## Principles

- **Thin wiring only.** Plugin files import and forward calls; algorithms and state live in the core `atomrl` package.
- **Weight sync stays with the host framework.** AtomRL does not inject weight synchronization. ATOM manages its own weight lifecycle through `sleep` / `wake_up` / `load_weights` on `ATOMRayServer`.
- **Hook signatures are fixed by the host framework.** Extending them needs a change in that framework.

## verl

verl discovers plugins on `import verl` through the `verl.plugins` entry point. `atomrl/pyproject.toml` on `main` does not declare it yet; [ROCm/ATOM#3847](https://github.com/ROCm/ATOM/pull/3847) adds:

```toml
[project.entry-points."verl.plugins"]
atomrl = "atomrl.plugin.verl.register:register"
```

Until it merges, register the plugin yourself before verl builds its engines, as [`examples/plugin/verl/verify_plugin.py`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/plugin/verl/verify_plugin.py) does:

```python
from atomrl.plugin.verl.register import register

register()
```

`register()` registers:

- the `atomrl_fsdp2` (and `atomrl_fsdp`) training engine in verl's `EngineRegistry`, wrapping AtomRL's FSDP2 engine with Lumen FP8 support;
- the `atomrl_megatron` engine, wrapping AtomRL's Megatron engine;
- the `atom` rollout, backed by `ATOMRayServer`.

```yaml
actor_rollout_ref:
  rollout:
    name: atom          # or vllm, verl's native rollout
    mode: async
trainer:
  engine:
    backend: atomrl_fsdp2   # or atomrl_megatron
```

Once the entry point is declared, `VERL_USE_EXTERNAL_PLUGINS=atomrl` loads only AtomRL and `VERL_USE_EXTERNAL_PLUGINS=none` disables all external plugins.

### Example: Qwen3-8B GRPO with verl 0.9.0

3-step GRPO on Qwen3-8B-Base, 8× MI300X ([`examples/plugin/verl`](https://github.com/ROCm/ATOM/tree/main/atomrl/examples/plugin/verl)):

| Rollout | Config | Wall clock |
|---|---|---|
| vLLM BF16 | `qwen3_8b_grpo_fp8.yaml` | 1 min 13 s |
| ATOM BF16 | `qwen3_8b_grpo_atom.yaml` | 2 min 57 s |

With ATOM, step 1 takes about 90 s (kernel JIT) and steps 2–3 about 40 s each.

These runs used the plugin's own image (`examples/plugin/verl/Dockerfile`). The harness entry `verl-plugin-qwen3-8b-vllm` has not been run through `run.sh` yet, and its launcher expects automatic registration, so it needs #3847.

Known issues: installing verl replaces the image's ROCm torch with PyPI's CUDA torch (the test Dockerfile backs it up and restores it); verl's `FSDPEngineConfig` only accepts `fsdp` / `fsdp2` (remove the strategy assertion); Ray needs `amdsmi` to see AMD GPUs; verl's v1 trainer imports `transfer_queue`, which is not on PyPI (`trainer.use_v1: false`).

## vime

vime resolves hook functions at runtime from its command line:

| CLI argument | Dotted path |
|---|---|
| `--custom-megatron-init-path` | `atomrl.plugin.vime.hooks.custom_megatron_init` |
| `--custom-model-provider-path` | `atomrl.plugin.vime.hooks.custom_model_provider` |
| `--rollout-function-path` | `atomrl.plugin.vime.hooks.generate_rollout` |

`custom_megatron_init` creates the FP8 training manager, `custom_model_provider` builds the `GPTModel` with Lumen FP8 applied, and `generate_rollout` drives ATOM rollout through an `ATOMReplicaManager` that the trainer script sets up before training.

## In review

[ROCm/ATOM#3847](https://github.com/ROCm/ATOM/pull/3847) syncs the maintained plugin adapters from Lumen-RL with the current ATOM APIs: lifecycle and adapter integrations for verl, VIME, MILES and slime; shared lifecycle, Megatron hook and SGLang-host rollout helpers; per-sample rollout identity for MILES/slime; and pinned framework revisions in dedicated plugin images. See {doc}`/roadmap`.
