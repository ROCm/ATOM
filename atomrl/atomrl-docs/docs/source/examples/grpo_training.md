# GRPO Training

Group Relative Policy Optimization (GRPO) normalizes rewards within each prompt’s sample group and applies a clipped surrogate policy loss—no critic network is required. This page covers the single-GPU quick-start recipe, then the full-size GRPO examples where the trainer and the rollout engine run on separate nodes.

| `run.sh` id (alias) | Model | Training | Rollout | Hosts | Status |
|---|---|---|---|---|---|
| `quickstart-grpo-qwen3-0.6b` | Qwen3-0.6B | FSDP2 | ATOM | 1 GPU | validated |
| `grpo-qwen3moe-vllm-2node` (8) | Qwen3-30B-A3B | Megatron TP=4, EP=8, host 1 | vLLM BF16, TP=2 × 4, host 2 | 2×8 | validated |
| `grpo-qwen3moe-atom-2node` | Qwen3-30B-A3B | Megatron TP=4, EP=8, host 1 | ATOM BF16, TP=2 × 4, host 2 | 2×8 | validated |
| `grpo-dsv4-flash-3node` | DeepSeek-V4-Flash | Megatron TP=4, PP=4, EP=4, hosts 1–2 | vLLM FP8 (per block), TP=8, host 3 | 3×8 | long run |

## BF16 baseline configuration

The reference recipe `configs/grpo_dense_bf16.yaml` trains a small dense Qwen3 checkpoint with ATOM generation and FSDP2 updates:

```yaml
policy:
  model_name: Qwen/Qwen3-0.6B
  training_backend: fsdp2
  generation_backend: atom

algorithm:
  name: grpo
  grpo:
    num_generations: 8
    kl_coeff: 0.0
    clip_ratio: 0.2

quantization:
  rollout:
    precision: bf16
  training:
    fp8: null
```

`num_generations` must divide the rollout batch so advantages can be reshaped into `[num_prompts, num_generations]`.

## Running with different configs

Launch the same driver with another YAML path:

```bash
# Baseline dense BF16
python examples/run_grpo.py --config configs/grpo_dense_bf16.yaml

# Same algorithm family, FP8 stack enabled
python examples/run_grpo.py --config configs/grpo_dense_fp8.yaml

# Larger multi-GPU sweep
python examples/run_grpo.py --config configs/grpo_dense_fp8_8gpu.yaml
```

### CLI overrides

`AtomRLConfig.from_yaml` accepts OmegaConf dotlist overrides after the config path:

```bash
python examples/run_grpo.py --config configs/grpo_dense_bf16.yaml \
  policy.train_global_batch_size=16 \
  algorithm.grpo.num_generations=4 \
  num_training_steps=50
```

Overrides are handy for interactive debugging without duplicating entire YAML files.

## Expected output

While exact metrics depend on the reward function and dataset, healthy runs share these traits:

- **Scheduler logs** show Ray workers placed on visible GPUs without repeated restart loops.
- **Rollout logs** report generation throughput and sequence lengths within `policy.max_total_sequence_length`.
- **Training logs** emit monotonically increasing step indices and finite `loss_pg` scalars from `GRPOAlgorithm.compute_loss`.
- **Checkpoints** appear under `checkpointing.checkpoint_dir` every `save_steps` updates.

```{note}
If `num_generations` does not divide the batch size built by your dataset and rollout settings, GRPO advantage computation raises a clear error—fix the global batch or generations before chasing GPU issues.
```

## Training and rollout on separate nodes

The full-size GRPO examples put the trainer and the rollout engine on different machines. After each step the trainer broadcasts its weights to every rollout replica over RCCL with RoCE GPU Direct RDMA ({doc}`/advance/weight_sync`). The recipes follow LMSYS MILES RL (GRPO 32×8, global batch 256, no KL). Each smoke runs 5 full-size steps of its long-run config, with validation and checkpointing off. The two Qwen3-30B-A3B configs are identical except for the rollout engine and R3 routing replay, which ATOM does not support.

Qwen3-30B-A3B on 2×8 MI355X, RoCE between the nodes, 5 steps, release image `…-261119` (2026-11-19):

| Metric | vLLM rollout (example 8) | ATOM rollout |
|---|---|---|
| Time per step | 196–239 s | 199–234 s |
| Generation per step | 99–104 s | 103–107 s |
| Weight sync, trainer → 4 rollout replicas | 3.9–4.4 s | 4.5–5.0 s |
| `rollout_corr/k3_kl`, steps 1–5 | 0.00074–0.00083 | 0.00153–0.00171 |
| Train accuracy, steps 1–5 | 0.35–0.48 | 0.32–0.49 |

ATOM's higher `k3_kl` reflects the missing R3 routing replay.

Multi-host runs need a site file naming the hosts, their IPs and the RDMA NIC ([`examples/site.example.yaml`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/site.example.yaml)); the data root and the checkout must be visible at the same path on every host.

```bash
bash examples/run.sh prepare 8 --site site.yaml   # Qwen3-30B-A3B and the DAPO data
bash examples/run.sh 8 --site site.yaml
bash examples/run.sh show 8 --site site.yaml      # the commands, per host
```

[`examples/docs/07-disaggregated-rdma.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/07-disaggregated-rdma.md) deploys example 8 by hand: images, RDMA checks, Ray and the launch.

`run_grpo.sh` (Qwen3-30B-A3B) and `run_grpo_dsv4.sh` (DeepSeek-V4-Flash) take:

| Variable | Meaning |
|---|---|
| `MODE`, `BACKEND` | `smoke` / `longrun` and `vllm` / `atom`; pick the config when `CONFIG_OVERRIDE` is unset |
| `CONFIG_OVERRIDE` | config relative to the AtomRL root |
| `STEPS`, `MODEL_PATH`, `TRAIN_FILE`, `VAL_FILE`, `CKPT_DIR`, `LOG` | run length, model, data, outputs |
| `WEIGHT_SYNC_BACKEND` | `rdma` or `shared_folder` |
| `RAY_ROLE`, `NODE_IP`, `HEAD_IP`, `GPUS_PER_NODE` | `head` / `worker` start a Ray node, `driver` runs the trainer |
| `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` | the RDMA NIC; `run.sh` sets them from the site file |

The DeepSeek-V4-Flash long-run config reads the node IPs from `ACTOR_NODE_IPS` and `ROLLOUT_NODE_IPS`. The smokes run in the release image; the manual deployment and the DeepSeek-V4 example build their own images from the ATOM repository root:

```bash
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target trainer -t qwen3-30b-a3b:trainer .
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target rollout -t qwen3-30b-a3b:rollout .
docker build -f atomrl/examples/GRPO/docker/Dockerfile.dsv4 --target trainer -t dsv4-flash:trainer .
```

## Next steps

- FP8 numerics: {doc}`/examples/fp8_training` and {doc}`/advance/fp8_quantization`
- Algorithm details: {doc}`/advance/algorithms` and {doc}`/api/algorithms`
- GRPO performance optimization on MI355X (GRPOPerf, benchmarked on NeMo-RL v0.8's GRPO cases) is in progress: {doc}`/roadmap`
