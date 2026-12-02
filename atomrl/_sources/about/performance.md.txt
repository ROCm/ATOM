# Performance

AtomRL's performance comes from ATOM rollout, Lumen training kernels, asynchronous scheduling and RDMA weight sync on AMD Instinct GPUs. This page collects the measured results; each table links to the example that reproduces it. Every row was recorded in the published release image unless it says otherwise.

## Nomenclature

- **Training / rollout GPUs**: `4 + 4` means 4 GPUs train while 4 generate; "synchronous on 8" means all 8 GPUs alternate between training and colocated rollout.
- **Smoke / long run**: a smoke runs a few steps of a full-size config and is judged against recorded references; a long run is the full training run behind it.
- **`k3_kl`**: `rollout_corr/k3_kl`, the KL estimate between the trainer's and the rollout engine's log-probabilities on the same tokens. Lower means better train/rollout alignment.
- **Time per step**: wall-clock time of one RL step, including generation, log-probabilities, the update and weight sync.

## Asynchronous training

Qwen3-30B-A3B-Base DAPO on DAPO-Math-17k, 20k-token responses, identical hyperparameters. Reproduce with {doc}`/examples/dapo_training`; settings in {doc}`/advance/async_training`.

| | Synchronous, 8 GPUs | Fully async, 4 + 4 GPUs |
|---|---|---|
| Time to step 60 | 555 min | **204 min (2.7×)** |
| Train reward, steps 1–60 | 0.426 | 0.421 |
| AIME24, steps 10–60 | 0.225 | 0.211 |

| | Fully async, 4 + 4, one node | Fully async, 8 + 8, two nodes (vLLM) | Fully async, 8 + 8, two nodes (ATOM) |
|---|---|---|---|
| Hardware | 1×8 MI355X | 2×8 MI355X, RoCE | 2×8 MI355X, RoCE |
| Time to step 30 | 108 min | 47 min (2.3×) | **41 min (2.6×)** |
| Train reward, steps 21–30 | 0.474 | 0.467 | 0.470 |
| AIME24 at step 30 | 0.228 | 0.225 | 0.212 |

## Rollout engine and training backend

Qwen3-30B-A3B DAPO, same training config, 4k responses, 8× MI355X:

| Training + rollout | Example | Time per step | `k3_kl` |
|---|---|---|---|
| FSDP2 + vLLM | 6 | 106.7 s | 0.00144 |
| Megatron + vLLM | 7 | 103.0 s | 0.00161 |
| FSDP2 + ATOM | 9 | **56.7 s (1.9×)** | 0.00153 |

## Disaggregated GRPO

Qwen3-30B-A3B GRPO with the trainer (Megatron TP=4, EP=8) on one node and four rollout replicas (TP=2) on another, 2×8 MI355X, RoCE, 5 full-size steps. Reproduce with {doc}`/examples/grpo_training`.

| | vLLM rollout | ATOM rollout |
|---|---|---|
| Time per step | 196–239 s | 199–234 s |
| Generation per step | 99–104 s | 103–107 s |
| Weight sync, trainer → 4 replicas | 3.9–4.4 s | 4.5–5.0 s |
| `k3_kl`, steps 1–5 | 0.00074–0.00083 | 0.00153–0.00171 |

ATOM's higher `k3_kl` reflects the missing R3 routing replay on the ATOM path.

## Diffusion RL

Qwen-Image (20B DiT) full-parameter FlowGRPO, VeOmni training, vLLM-Omni rollout, 300 steps. These runs used the example scripts outside the release harness. Reproduce with {doc}`/examples/flowgrpo_training`.

| Run | GPUs | Time per step | Images/GPU/s | Best validation reward |
|---|---|---:|---:|---:|
| verl-omni official (W&B run) | 4× H200 | 247.7 s | 0.517 | 0.975 |
| AtomRL baseline | 8× MI350X | 129.1 s | 0.496 | 0.960 |
| AtomRL + Lumen actor patches | 8× MI350X | **122.4 s** | **0.523** | **0.978** |

## Reproducibility

Every smoke in the {doc}`/examples/catalog` is judged against references recorded over 3–5 runs. For example, the DAPO smokes are judged on `k3_kl` at step 1 with a ±30% or ±50% tolerance; all eight passed on 2026-11-17. Per-example references, spreads and results: {doc}`/examples/dapo_training` and [`release/VALIDATION.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/release/VALIDATION.md).
