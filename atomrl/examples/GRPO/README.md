# GRPO: training and rollout on separate nodes

GRPO with the trainer and the rollout engine on different machines. After each step the
trainer broadcasts its weights to every rollout replica over RCCL with RoCE GPU Direct
RDMA. The recipes follow LMSYS MILES RL (GRPO 32×8, global batch 256, no KL). The
DeepSeek-V4-Flash FP8 recipe at the end is the exception: trainer and rollout share the
GPUs.

## Examples

| `run.sh` id (alias) | Model | Training | Rollout | Hosts | Status |
|---|---|---|---|---|---|
| `grpo-qwen3moe-vllm-2node` (8) | Qwen3-30B-A3B | Megatron TP=4, EP=8, host 1 | vLLM BF16, TP=2 × 4, host 2 | 2×8 | validated |
| `grpo-qwen3moe-atom-2node` | Qwen3-30B-A3B | Megatron TP=4, EP=8, host 1 | ATOM BF16, TP=2 × 4, host 2 | 2×8 | validated |
| `grpo-dsv4-flash-3node` | DeepSeek-V4-Flash | Megatron TP=4, PP=4, EP=4, hosts 1–2 | vLLM FP8 (per block), TP=8, host 3 | 3×8 | long run |

Each smoke runs 5 full-size steps of its long-run config, with validation and
checkpointing off. The two Qwen3-30B-A3B configs are identical except for the rollout
engine and R3 routing replay, which ATOM does not support.

## Results

Qwen3-30B-A3B on 2×8 MI355X, RoCE between the nodes, 5 steps, release image
`…-261119` (2026-11-19):

| Metric | vLLM rollout (example 8) | ATOM rollout |
|---|---|---|
| Time per step | 196–239 s | 199–234 s |
| Generation per step | 99–104 s | 103–107 s |
| Weight sync, trainer → 4 rollout replicas | 3.9–4.4 s | 4.5–5.0 s |
| `rollout_corr/k3_kl`, steps 1–5 | 0.00074–0.00083 | 0.00153–0.00171 |
| Train accuracy, steps 1–5 | 0.35–0.48 | 0.32–0.49 |
| `k3_kl` at step 1, all runs | 0.000818 / 0.000820 / 0.000815 / 0.000819 / 0.000821 | 0.00168 / 0.00171 |

ATOM's higher `k3_kl` reflects the missing R3 routing replay. Its generation, 145–150 s per
step on the previous image, now matches vLLM's.

## Run

Multi-host runs need a site file naming the hosts, their IPs and the RDMA NIC
([`../site.example.yaml`](../site.example.yaml)); the data root and this checkout must
be visible at the same path on every host.

```bash
bash examples/run.sh prepare 8 --site site.yaml   # Qwen3-30B-A3B and the DAPO data
bash examples/run.sh 8 --site site.yaml
bash examples/run.sh show 8 --site site.yaml      # the commands, per host
```

[docs/07-disaggregated-rdma.md](../docs/07-disaggregated-rdma.md) deploys example 8 by
hand, step by step: images, RDMA checks, Ray and the launch.

## Launcher variables

`run_grpo.sh` (Qwen3-30B-A3B) and `run_grpo_dsv4.sh` (DeepSeek-V4-Flash) take:

| Variable | Meaning |
|---|---|
| `MODE`, `BACKEND` | `smoke` / `longrun` and `vllm` / `atom`; pick the config when `CONFIG_OVERRIDE` is unset |
| `CONFIG_OVERRIDE` | config relative to the AtomRL root |
| `STEPS`, `MODEL_PATH`, `TRAIN_FILE`, `VAL_FILE`, `CKPT_DIR`, `LOG` | run length, model, data, outputs |
| `WEIGHT_SYNC_BACKEND` | `rdma` or `shared_folder` |
| `RAY_ROLE`, `NODE_IP`, `HEAD_IP`, `GPUS_PER_NODE` | `head` / `worker` start a Ray node, `driver` runs the trainer |
| `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` | the RDMA NIC; `run.sh` sets them from the site file |

The DeepSeek-V4-Flash long-run config reads the node IPs from `ACTOR_NODE_IPS` and
`ROLLOUT_NODE_IPS`.

## Images

The smokes run in the release image. The manual deployment and the DeepSeek-V4 example
build their own, from the ATOM repository root:

```bash
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target trainer -t qwen3-30b-a3b:trainer .
docker build -f atomrl/examples/GRPO/docker/Dockerfile --target rollout -t qwen3-30b-a3b:rollout .
docker build -f atomrl/examples/GRPO/docker/Dockerfile.dsv4 --target trainer -t dsv4-flash:trainer .
```

## DeepSeek-V4-Flash FP8, colocated

FP8 training and ATOM FP8 rollout on the same 4×8 MI355X GPUs: GRPO with 64 prompts × 8,
with R3 routing replay off (ATOM + R3 is fail-closed). The rollout loads the FP8 checkpoint
as is; after each step the trainer quantizes its weights into the checkpoint's FP8 layout
and sends them over CUDA IPC, and ATOM writes them without quantizing again. Between
rollouts ATOM sleeps at level 1: it frees its KV cache and keeps its weights on the GPU,
because it cannot reload DeepSeek-V4 FP8 weights it released.

| Config | Rollout | Image |
|---|---|---|
| `configs/grpo_dsv4_fp8_atom_colocate.yaml` | ATOM FP8, TP=8 per node | `atomrl-dsv4:fp8-atom` |

Build the image from the root of a clean ATOM checkout. At startup the trainer checks that
every ATOM rank reports `checkpoint_format_weight_update`, and refuses a sleep level that
would release weights a rank cannot reload.

```bash
docker build -f atomrl/examples/GRPO/docker/Dockerfile.dsv4-fp8-atom \
  --build-arg ATOM_COMMIT=$(git rev-parse HEAD) -t atomrl-dsv4:fp8-atom .
```

The config reads the FP8 checkpoint from `$DATA_ROOT/models` and trains on DAPO-Math-17k
and validates on AIME-2024 as published, the raw downloads in `$DATA_ROOT/raw` rather than
the filtered copies of [Models and Data](../docs/03-data.md#31-download). Download them at
these revisions. The checkpoint, `PeterYang12/DeepSeek-V4-Flash-FP8-vllm`, is
`sgl-project/DeepSeek-V4-Flash-FP8` (revision `ae01d80c`), an FP8 re-packaging of
`deepseek-ai/DeepSeek-V4-Flash`, with the three format fixes its model card lists: `wo_a`
stored as FP8 with its block scales, an index that matches the shards, and `expert_dtype: fp8`;
by the card, no weight value changed. The official checkpoint's FP4
experts cannot take this recipe's checkpoint-format weight sync.

```bash
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
D = os.environ["DATA_ROOT"]
snapshot_download("PeterYang12/DeepSeek-V4-Flash-FP8-vllm",
                  local_dir=f"{D}/models/DeepSeek-V4-Flash-FP8-vllm",
                  revision="00b8a2bbe1e19262955af97732568401adcc97a2")
snapshot_download("BytedTsinghua-SIA/DAPO-Math-17k", repo_type="dataset",
                  local_dir=f"{D}/raw/DAPO-Math-17k",
                  revision="65877096c24ffa7abc4e4fa5edb95cf3413a5674")
snapshot_download("BytedTsinghua-SIA/AIME-2024", repo_type="dataset",
                  local_dir=f"{D}/raw/AIME-2024",
                  revision="aa49075e24ad594b79fdf0bdcefa735c2181be67")
PY
```

Keep the image's `PYTORCH_ALLOC_CONF=expandable_segments:False` and `RCCL_MSCCL_ENABLE=0`
when starting Ray on every node: expandable segments require `pidfd_getfd` for GPU IPC, and
with MSCCL on, the rollout's device memory grows on every wake. With the four nodes in one Ray
cluster and `DATA_ROOT` set on each node, run a one-step smoke test from the `atomrl`
directory on the Ray head:

```bash
python3 -m atomrl.trainer.main \
  --config examples/GRPO/configs/grpo_dsv4_fp8_atom_colocate.yaml num_training_steps=1
```
