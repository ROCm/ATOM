# DeepSeek-V4

Native Megatron training for DeepSeek-V4 with Lumen's `get_dsv4_spec` and a GRPO policy loss on MI308X. The model implementation is `lumen/models/dsv4/`. Source: [`examples/dsv4`](https://github.com/ROCm/ATOM/tree/main/atomrl/examples/sft/dsv4).

## Training paths

| Profile | Hardware | Description |
|---|---|---|
| `DSV4_PROFILE=4layer` (default) | 1 node, 8× MI308X | 4-layer GRPO smoke |
| `DSV4_PROFILE=flash` | 2 nodes, 16 GPUs | 43-layer full-model GRPO (DeepSeek-V4-Flash), TP4 / PP4 / EP4 |

The finetune loads a pretrained checkpoint and updates nearly all weights with the GRPO policy loss (MoE router gate and e-score bias frozen). By default `DEBUG_TRAIN_ONLY=1` trains on a pre-generated `fake_rollout.pt`, with no SGLang or Ray. Pretrain scripts (`run_dsv4_*pretrain*`) are also provided. The full RL loop with vLLM FP8 rollout is AtomRL's `grpo-dsv4-flash-3node` example.

## Quick start

```bash
cd ATOM/atomrl/lumen
bash examples/dsv4/build_dsv4_lumen_image.sh

# 4-layer GRPO finetune, one node: prepares checkpoint, GSM8K and fake rollout on first run
bash examples/dsv4/run_dsv4.sh

# Flash full-model GRPO finetune, 2×8 GPUs, one-shot launch from the head
MASTER_ADDR=<head-ip> WORKER_SSH=${USER}@<worker-host> \
MODEL_DIR=/data1/${USER}/models WORKER_MODEL_DIR=/mnt/nvme0n1/${USER}/models \
SKIP_PREPARE=1 DSV4_HC_MULT=4 \
  bash examples/dsv4/launch_dsv4_2node.sh
```

## Key settings

| Variable | Default | Description |
|---|---|---|
| `GBS` / `SEQ_LEN` / `MBS` | `256` / `4096` / `1` | `GBS` must equal the rollout sample count (32 prompts × 8) |
| `NUM_ROLLOUT` | `10` | GRPO training steps |
| `DSV4_HC_MULT` | `4` | Must match the checkpoint directory `_torch_dist_hc{N}` |
| `V4_INDEXER_IMPL` | `aiter` | DSA indexer on the AITER Triton kernel |
| `V4_SPARSE_MLA_BACKEND` | `triton` | Sparse MLA |
| `OPTIMIZER_OFFLOAD_FRACTION` | `0.75` | Flash full-model CPU Adam offload |

Hyper-Connections (mHC) call AITER's DSV4 fused API directly. `tile_kernels` is used only by the FP8 QAT quant kernels in `lumen/ops/dsv4/qat.py`.

## Megatron patches

DeepSeek-V4 changes to Megatron are split into SOURCE (on-disk) and runtime (import/build-time) patches, both listed in [`PATCHES.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/lumen/examples/dsv4/PATCHES.md):

```bash
PYTHONPATH=~/ATOM/atomrl python3 examples/dsv4/patch_megatron_source.py --list --tag dsv4   # host / CI
python3 -m atomrl.lumen.patches --list --tag dsv4                                          # inside container
```
