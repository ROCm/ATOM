# vime + AtomRL plugin: Qwen3-30B-A3B DAPO

vime `a29de73749b3f3a9da521b4db0789c7b73c5b735` trains Qwen3-30B-A3B-Base with
AtomRL's Megatron model provider and generates with ATOM, wired in through
vime's `--custom-*-path` hooks without modifying vime. The recipe ports
`examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml`.

## What is plugged in

| Piece | vime argument | AtomRL code |
|---|---|---|
| Actor | `--custom-model-provider-path`, `--custom-megatron-before-{train-step,log-prob}-hook-path` | `atomrl.plugin.vime.hooks` model provider and Lumen FP8 resets |
| ATOM startup | `--custom-megatron-init-path` | rank 0 starts the colocated ATOM service (one TP=1 replica per GPU) |
| Rollout | `--rollout-function-path` | one ATOM request per prompt group, DAPO oversampling |
| Reward | `--custom-reward-post-process-path`, `--dynamic-sampling-filter-path` | `atomrl.plugin.dapo_reward` overlong penalty; vime's `check_reward_nonzero_std` |
| Weight sync | `MegatronTrainRayActor.update_weights`, patched at import by `atomrl.plugin._host_import_hook` | vime's HF disk export, then rank-0 ATOM reload |

vime's own vLLM engines are disabled (`--colocate --rollout-num-gpus 0`).
vime a29de73 still imports vllm-router and `vllm.entrypoints.common.cli_args`;
`Dockerfile.plugin` installs `vllm-router` and aliases the latter to the base
image's `vllm.entrypoints.launchers.cli_args`.

## Run

Needs `$DATA_ROOT/models/Qwen3-30B-A3B-Base` and
`$DATA_ROOT/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet`.

```bash
# From the ATOM repository root
docker build -f atomrl/examples/plugin/Dockerfile.plugin \
  --target vime-test -t atomrl-plugin-test-vime .

docker run --rm --network=host --ipc=host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -v $DATA_ROOT:/data -e DATA_ROOT=/data -e STEPS=3 \
  atomrl-plugin-test-vime \
  bash -c 'cd /workspace/ATOM/atomrl && bash examples/plugin/vime/run.sh'
```

Set `ATOMRL_PLUGIN_TRAIN_FP8=1` for Lumen FP8 training. The launcher is shared with miles and
slime: `examples/plugin/megatron_dapo_atom_smoke.sh`.
