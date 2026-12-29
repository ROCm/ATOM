# slime + AtomRL plugin: Qwen3-30B-A3B DAPO

slime `8ec3d9edd9d19ac08e989770dad502f9e3d4db89` trains Qwen3-30B-A3B-Base with
AtomRL's Megatron model provider and generates with ATOM, wired in through
slime's `--custom-*-path` hooks without modifying slime. The recipe ports
`examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml`.

## What is plugged in

| Piece | slime argument | AtomRL code |
|---|---|---|
| Actor | `--custom-model-provider-path`, `--custom-megatron-before-{train-step,log-prob}-hook-path` | `atomrl.plugin.slime.hooks` model provider and Lumen FP8 resets |
| ATOM startup | `--custom-megatron-init-path` | rank 0 starts the colocated ATOM service (one TP=1 replica per GPU) |
| Rollout | `--rollout-function-path` | one ATOM request per prompt group, DAPO oversampling |
| Reward | `--custom-reward-post-process-path`, `--dynamic-sampling-filter-path` | `atomrl.plugin.dapo_reward` overlong penalty; slime's `check_reward_nonzero_std` |
| Weight sync | `MegatronTrainRayActor.update_weights`, patched at import by `atomrl.plugin._host_import_hook` | slime's HF disk export, then rank-0 ATOM reload |

slime's own SGLang engines are disabled (`--colocate --rollout-num-gpus 0`).

## Run

Needs `$DATA_ROOT/models/Qwen3-30B-A3B-Base` and
`$DATA_ROOT/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet`.

```bash
# From the ATOM repository root
docker build -f atomrl/examples/plugin/Dockerfile.plugin \
  --target slime-test -t atomrl-plugin-test-slime .

docker run --rm --network=host --ipc=host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -v $DATA_ROOT:/data -e DATA_ROOT=/data -e STEPS=3 \
  atomrl-plugin-test-slime \
  bash -c 'cd /workspace/ATOM/atomrl && bash examples/plugin/slime/run.sh'
```

Set `ATOMRL_PLUGIN_TRAIN_FP8=1` for Lumen FP8 training. The launcher is shared with vime and
miles: `examples/plugin/megatron_dapo_atom_smoke.sh`.
