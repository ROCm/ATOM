# miles + AtomRL plugin: Qwen3-30B-A3B DAPO

miles `54279916cbd05d4e914fc4c2b2adde21eaae8b83` (with its Megatron-LM
`miles-main` at `e82afba`) trains Qwen3-30B-A3B-Base with AtomRL's Megatron
model provider and generates with ATOM, wired in through miles'
`--custom-*-path` hooks without modifying miles. The recipe ports
`examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml`.

## What is plugged in

| Piece | miles argument | AtomRL code |
|---|---|---|
| Actor | `--custom-model-provider-path`, `--custom-megatron-before-{train-step,log-prob}-hook-path` | `atomrl.plugin.miles.hooks` model provider and Lumen FP8 resets |
| ATOM startup | `--custom-megatron-init-path` | rank 0 starts the colocated ATOM service (one TP=1 replica per GPU) |
| Rollout | `--rollout-function-path` | one ATOM request per prompt group, DAPO oversampling |
| Reward | `--custom-reward-post-process-path`, `--dynamic-sampling-filter-path` | `atomrl.plugin.dapo_reward` overlong penalty; miles' `check_reward_nonzero_std` |
| Weight sync | `MegatronTrainRayActor.update_weights`, patched at import by `atomrl.plugin._host_import_hook` | miles' `export_hf` into `/dev/shm`, then rank-0 ATOM reload |

miles' SGLang engines are disabled with `--debug-train-only`; `--save-hf`
without a save interval only enables the HF exporter. The miles
engine-weights export (`export_dir`) and `disk-delta` transfer are rejected
because neither produces a complete HF checkpoint.

## Run

Needs `$DATA_ROOT/models/Qwen3-30B-A3B-Base` and
`$DATA_ROOT/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet`.

```bash
# From the ATOM repository root
docker build -f atomrl/examples/plugin/Dockerfile.plugin \
  --target miles-test -t atomrl-plugin-test-miles .

docker run --rm --network=host --ipc=host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -v $DATA_ROOT:/data -e DATA_ROOT=/data -e STEPS=3 \
  atomrl-plugin-test-miles \
  bash -c 'cd /workspace/ATOM/atomrl && bash examples/plugin/miles/run.sh'
```

Set `ATOMRL_PLUGIN_TRAIN_FP8=1` for Lumen FP8 training. The image filters miles' `ray<2.59`
and `transformers` pins so the base ROCm stack is kept.
