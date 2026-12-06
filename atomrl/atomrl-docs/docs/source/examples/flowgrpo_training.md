# FlowGRPO on Qwen-Image

This example reproduces verl-omni's official recipe [`run_qwen_image_ocr_veomni.sh`](https://github.com/verl-project/verl-omni/blob/9ab544d81f93cbf49754aabacfa67f6fcf01b505/examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_veomni.sh) on one node with 8× AMD Instinct MI350X: full-parameter FlowGRPO on Qwen-Image (20B DiT), VeOmni training engine, vLLM-Omni rollout, Qwen3-VL-8B as the OCR reward, 300 steps. Source: [`examples/FlowGRPO`](https://github.com/ROCm/ATOM/tree/main/atomrl/examples/FlowGRPO).

- **Baseline**: the official recipe, with only paths, GPU count and ROCm attention backends changed.
- **Lumen**: the baseline plus two [Lumen](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen) patches on the actor.

| | Official (4× H200) | Baseline (8× MI350X) | Lumen (8× MI350X) |
|---|---:|---:|---:|
| Best validation reward | 0.975 | 0.960 | **0.978** |
| Throughput (images/GPU/s) | 0.517 | 0.496 | **0.523** |
| Time per step | 247.7 s | 129.1 s | **122.4 s** |

## Correctness

Validation reward on the OCR test split (1018 prompts). The official reference is verl-omni's public W&B run [`andyzhou/VeRL-Omni-demo/8p8y9olb`](https://wandb.ai/andyzhou/VeRL-Omni-demo/runs/8p8y9olb) (same algorithm and hyper-parameters, 4× H200, FSDP engine, ends at step 277).

| step | official | baseline | Lumen |
|---:|---:|---:|---:|
| 0 | | 0.402 | 0.403 |
| 30 | 0.689 | 0.644 | 0.618 |
| 60 | 0.851 | 0.815 | 0.822 |
| 90 | 0.932 | 0.901 | 0.919 |
| 120 | 0.964 | 0.928 | 0.937 |
| 180 | 0.975 | 0.934 | 0.964 |
| 240 | 0.950 | 0.939 | 0.968 |
| 270 | 0.924 | 0.960 | 0.975 |
| 300 | | 0.949 | **0.978** |

All three reach the same plateau (validation 0.95–0.98). The official run rises faster over the first 120 steps and then declines; both MI350X runs keep rising to step 300, and the Lumen run ends highest. Training health matches the official run: clip fraction 0.11–0.31 (official 0.09–0.24), grad norm 0.005–0.018 (official 0.006–0.019), and no non-finite gradients.

## Performance

| run | GPUs | engine | time per step | throughput (images/GPU/s) |
|---|---|---|---:|---:|
| official, W&B run | 4× H200 | FSDP | 247.7 s | 0.517 |
| official, docs | 64× H100 | VeOmni | 100 s | 0.079 |
| baseline | 8× MI350X | VeOmni | 129.1 s | 0.496 |
| **Lumen** | 8× MI350X | VeOmni | **122.4 s** | **0.523** |

Medians over all training steps, validation and checkpoint steps excluded. Every step trains on 32 prompts × 16 images, so images/GPU/s is the comparable number across GPU counts. Lumen accelerates only the actor (`old_log_prob` + `update_actor`, 31.5 → 29.1 s, −8%), which is about 24% of a step.

## Lumen patches (`LUMEN=1`)

The patches are installed only in the actor processes that build the VeOmni training engine; the rollout and the reward model are untouched.

| `LUMEN_PATCH` | what | numerics |
|---|---|---|
| `rmsnorm_fuse` | diffusers RMSNorm forward fused by `torch.compile` | 55.6 dB vs FP32 (original 52.6 dB) |
| `local_adamw` | fused AdamW on the FSDP2 local shards | bit-identical |

A third patch, `mask_all_true_to_none`, saves about 3% more actor time but slows the train reward over steps 30–150, so it is off by default.

## Requirements

- 8× MI350X (gfx950, 288 GB); peak memory about 208 GB per GPU.
- Host memory ≥ 1.5 TB: the 8 sleeping rollout replicas keep their pipelines in host memory (~900 GB).
- ≥ 1 TB free under `$WORK`: models 71 GB; each checkpoint 228 GB, the last 2 are kept.
- Docker, and a host ROCm driver compatible with ROCm 7.2.

## Reproduce

`bash examples/run.sh flowgrpo-qwen-image-baseline` (or `flowgrpo-qwen-image-lumen`) runs the steps below end to end with 90 steps. By hand:

```bash
export WORK=/path/to/work
git clone -b main https://github.com/ROCm/ATOM.git $WORK/src/ATOM
EX=$WORK/src/ATOM/atomrl/examples/FlowGRPO

docker pull vllm/vllm-openai-rocm:v0.27.0
WORK=$WORK bash $EX/launch_container.sh         # container qwen-image-rl
docker exec qwen-image-rl bash $EX/setup_env.sh # ~30 min; ends with SETUP OK

docker exec -d qwen-image-rl bash -c "RUN_NAME=base bash $EX/run_flowgrpo.sh"           # baseline
docker exec -d qwen-image-rl bash -c "RUN_NAME=lumen LUMEN=1 bash $EX/run_flowgrpo.sh"  # Lumen
docker exec qwen-image-rl python3 $EX/compare.py $WORK/runs/base $WORK/runs/lumen
```

Append `trainer.total_training_steps=90` for a quick comparison (validation at steps 30/60/90, about 3.5 h per run).

## Differences from the official recipe

No algorithm or hyper-parameter changes; only:

| item | official | here | why |
|---|---|---|---|
| GPUs | script default 4 | 8 (`NUM_GPUS`) | one 8-GPU node |
| actor param / optimizer offload | on | off | fits in 288 GB; offload exhausts host memory and is slow |
| attention backends | default | actor `native` (torch SDPA); rollout `TORCH_SDPA`, `enforce_eager=True` | ROCm |
| validation before training | off | on | a step-0 reference point |
| seeds | default | data and rollout fixed to 42 | same-seed comparisons |

A second diffusion-RL example, FlowGRPO for SimWAM's action expert on NAVSIM, is in review; see {doc}`/roadmap`.
