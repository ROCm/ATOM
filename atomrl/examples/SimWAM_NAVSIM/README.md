# SimWAM NAVSIM FlowGRPO

FlowGRPO for the action expert of [SimWAM](https://github.com/H-EmbodVis/SimWAM) on NAVSIM, on 4× AMD Instinct MI350X, with Lumen kernels and a faster training loop. SimWAM is a pinned, unmodified checkout; everything here is a runtime patch with an entry in the `LUMEN_PATCH` list. Ported from [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) at its bit-identical round (`f3f3ca5`).

## What you need

| Piece | Where |
|---|---|
| GPU | 4× MI350X (gfx950). |
| Image | The AtomRL release image (`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119`), on which this example is tested; `launch_container.sh` mounts this checkout over the copy inside (`IMAGE=` picks another). |
| SimWAM | `$WORK/src/SimWAM` at `1433ee7`, with its `navsim` devkit; `setup_env.sh` clones it. |
| Weights | Under `$WORK/src/SimWAM`, as SimWAM's README describes: `Wan-AI/Wan2.2-TI2V-5B` (with `Wan2.2_VAE.pth`), the Wan2.1 tokenizer from `Wan-AI/Wan2.1-T2V-1.3B`, `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt` and `weights/SimWAM.pt`. |
| NAVSIM | nuPlan maps, navtrain logs, sensor blobs and the navtrain metric cache; the `NUPLAN_*` / `NAVSIM_*` variables in `run_grpo.sh`, by default under `$SIMWAM_ROOT/data`. |

## Setup

```bash
# host
WORK=/path/to/work CUDA_VISIBLE_DEVICES=4,5,6,7 bash atomrl/examples/SimWAM_NAVSIM/launch_container.sh
# container
cd /opt/atomrl/ATOM/atomrl/examples/SimWAM_NAVSIM
bash setup_env.sh
SIMWAM_ROOT=$WORK/src/SimWAM NAVSIM_LOG_PATH=... NAVSIM_SENSOR_BLOBS_PATH=... NAVSIM_METRIC_CACHE_PATH=... \
  python3 tools/make_scene_filter.py --out $WORK/navtrain_pdm_score_below0p9_complete.yaml
```

- Host directories outside `$WORK` (symlinks do not resolve in the container) go in `EXTRA_MOUNTS`, mounted read-only at the same path.
- `setup_env.sh` leaves the image's torch, triton and aiter alone and never asks pip to resolve torch, so images with a local torch build (e.g. one built from `atomrl/docker/Dockerfile.dev`) work too. DeepSpeed (0.19.8) is only needed without `manual_dp`.
- SimWAM's published hard filter lists frames missing from the OpenScene tarballs, which aborts startup. `tools/make_scene_filter.py` keeps the tokens whose CAM_F0 frames all exist and that have a metric cache: the 2784-token list of the reference runs, checked by count and SHA-256.

## Training

```bash
RUN_NAME=<name> NPROC=4 bash run_grpo.sh data.train.scene_filter=$WORK/navtrain_pdm_score_below0p9_complete.yaml
```

- `run_grpo.sh` passes SimWAM's Hydra overrides (`max_steps=20000`, `save_every=1000`, ...); extra overrides go after the script. Task `navsim_grpo_action_pdm_384x672_flowgrpo_lora`: bf16, LoRA r=16 on q/k/v/o, group size 8, 10 denoising steps of which 3 are stochastic.
- `run.sh` entries: `simwam-navsim-grpo` (default switches) and `simwam-navsim-grpo-bitexact` (`LUMEN_PATCH=bitexact`).
- The first run in a fresh container JIT-compiles AITER's `mha_fwd` (about 5 minutes).
- `GPU_MAX_HW_QUEUES` (HIP's hardware queues per device, default 4) is not set by the scripts. HIP reads it when it initializes, so export it in the shell before `run_grpo.sh`: `GPU_MAX_HW_QUEUES=1` (or `2`) works around a stall of the first FSDP2 forward at world size 2 on a cross-queue wait between the compute and RCCL streams (seen with AtomRL's FSDP2 trainer; this example's default `manual_dp` path runs without it).
- The run directory is `$WORK/runs/$RUN_NAME` (`RUN_NAME` defaults to the start time), as in FlowGRPO: `train.log`, SimWAM's outputs and the LoRA-merged checkpoints (`checkpoints/weights/`, about 12 GB per 1000 steps with optimizer state). `wandb.enabled=true` logs to W&B, online when `WANDB_API_KEY` is set.
- The log has one `ep=... step=... loss=... kl=... gnorm=...` line per step, matched by `ep=... step=`: SimWAM's rich logging strips the `[grpo]` tag of its format string, so the line reads `>> ep=... step=.../N ...`. `gnorm=inf` means the bool masks reached attention unapplied (a Lumen SDPA route without the bool-mask handling), and the `run.sh` entries fail on `gnorm=inf` or `gnorm=nan` anywhere in the log.

## Switches: `LUMEN_PATCH`

As in FlowGRPO, `LUMEN_PATCH` lists the patches, `,` or `:` separated; it is resolved once (`options.py`) and logged at startup. `default` (also when it is unset), `bitexact` and `none` stand for preset lists, and `-name` removes an entry named before it:

```bash
bash run_grpo.sh ...                                    # default
LUMEN_PATCH=bitexact bash run_grpo.sh ...               # bit-identical mode
LUMEN_PATCH=default:-cuda_graph bash run_grpo.sh ...    # default without the no-grad CUDA graphs
LUMEN_PATCH=none:hf_attn_patch bash ...   # every patch of this directory off
```

### Lumen entries

They become the arguments of one `LumenConfig(...).enable(model)` after `configure_grpo`, as in FlowGRPO; no new `LumenConfig` fields. A Lumen entry is a `LumenConfig` field, by name (`True`) or as `field=value`: `lumen_norm=class`, and `dit_sdpa_efficient=aiter_backward`, with which this example's attention entry (`attention.py`) drops the masks it declares all True. The former aliases (`layernorm_class`, `aiter_backward`, `drop_true_masks`, `mask_fallback`) are refused with the new spelling. Any other off-by-default `LumenConfig` switch is accepted by name; `lumen_linear` is ignored (it binds its GEMM per `nn.Linear`, bypassing the per-step GEMM split of `batched_logp`).

| Entry | `LumenConfig` | In `default` / `bitexact` | What it changes |
|---|---|---|---|
| `hf_attn_patch` | `hf_attn_patch=True` | yes / yes | SDPA through Lumen attention. SimWAM passes 2-D bool keep-masks; Lumen turns them into additive biases and keeps masked calls that need a gradient on torch (its backward does not apply the bias). Without it everything goes to torch SDPA, which changes the log-probs. |
| `dit_sdpa_efficient=aiter_backward` | `dit_sdpa_efficient="aiter_backward"` | yes / no | The DiT SDPA route takes unmasked calls: PyTorch's flash forward, and when they need a gradient AITER's flash-attention backward in its deterministic mode. To give it SimWAM's calls, this example's attention entry (`attention.py`, replacing `wan_video_dit.flash_attention`, also in `mot`) calls SDPA without the masks it declares all True (checked per condition and per prefill, outside any CUDA graph, `attention.sdpa_masks_all_true`). SimWAM's 2-D bool masks and their checks stay as they are; only the SDPA call leaves them out. Those calls skip the Lumen route, so `lean_attn` installs no wrapper of its own. Not bit-identical. On Lumen-RL#51 (measured there): cycle 810 → 748 ms from dropping the masks, and -8.5% of GPU time from the AITER backward. The former `aiter_backward` and `drop_true_masks` entries are this one. |
| `lumen_norm=class` | `lumen_norm="class"` | yes / no | Affine `nn.LayerNorm` (the cross-attention input norm) on AITER's Triton `layer_norm`, patched on the class. Not bit-identical. The former `layernorm_class` entry. |
| `aiter_conv` | `aiter_conv=True` | yes / no | VAE `nn.Conv2d` / `nn.Conv3d` on AITER's Triton convolutions. Not bit-identical. |

### Patches of this directory, bit-identical

In both `default` and `bitexact`. With `LUMEN_PATCH=bitexact` a run is bit-identical to `LUMEN_PATCH=none:hf_attn_patch` (LoRA init, rollouts, rewards, log-probs, LoRA weights, loss, KL, grad norm; checked on Lumen-RL#51 over 8 steps on 4 GPUs).

| Entry | What it does |
|---|---|
| `lora_seed` | Seeds all RNGs (plus rank) with the config's `seed` (42) before LoRA A is drawn; SimWAM seeds only later. |
| `ref_cache` | Reference log-probs once per rollout instead of once per inner epoch. |
| `lean_attn` | Masks inside `action_velocity` are all True, so one capturable Triton launch with a broadcast zero bias replaces one per sample. |
| `cuda_graph` | No-grad `action_velocity` replays one CUDA graph per input shape. |
| `kv_slot` | In those graphs the per-layer `cat` of video and action K/V writes only the action rows of a static buffer (denoising -5.8%). |
| `batched_logp` | The grad-enabled log-probs of the 3 stochastic steps run in one call; GEMMs still run per step. `train_graph`, `batched_gemm` and `batched_logp_nograd` need it; removing it alone is refused. |
| `shared_kv` | The repeated condition lives in one set of buffers per shape that the graphs read in place (-8.8 GB per rank). |
| `kv_slot_train` | `kv_slot` inside the training graphs (training forward -7.4%, -2.1 GB). |
| `xattn_grouped` | With `xattn_kv`, batched no-grad calls attend each step group to one copy of the context K/V. |
| `pdm_workers` | PDM rewards in a pool of 8 spawned workers; without it, serial scoring. |
| `overlap_reward`, `pdm_prefetch` | PDM scoring overlaps the rollout's log-probs; the next batch's metric caches load while the current one trains (cycle 509 to 425 ms). |
| `fused_lora` | The LoRA output is added with one `torch.add(alpha=scaling)`. |
| `manual_dp` | Multi-GPU without DeepSpeed: one all-reduced bf16 gradient buffer and `MasterAdamW`, bit-identical to ZeRO-1. `SimWAMGRPOTrainer.__init__` is rebuilt without its DeepSpeed check (an error if the check is not found exactly once). Checkpoints are not interchangeable with DeepSpeed's. |
| `train_graph` | Needs `manual_dp`. The grad-enabled forward and backward replay from CUDA graphs. Only the calls `batched_logp` scores in one forward (rigorous SDE, unmerged window, two or more steps, no gradient checkpointing) replay; calls it hands back to SimWAM, which calls `action_velocity` once per step before one backward, run eagerly. Known limitation: a second capture, for a new input shape, crashes in `CUDAGraph.capture_end` (seen with torch 2.10 / ROCm 7.2.4). The shape is fixed by the batch size, the group size and the SDE window; with the task's settings it is 24 rows per rank, captured once. If you change any of them, run with `LUMEN_PATCH=default:-train_graph`. |
| `train_grad_flat` | The training graphs write the LoRA gradients into `MasterAdamW`'s flat buffer (-6 ms). |
| `verify` | Not in either preset: `lean_attn`, `cuda_graph` and `train_graph` compare each call with the eager path. |

### Patches of this directory, faster, not bit-identical

In `default`, not in `bitexact`. With them the rollout's log-probs equal the first inner update's bit for bit. Gains on Lumen-RL: the cycle with each switch added in turn (4 GPUs, from 810 ms), or the share of GPU time (2 GPUs).

| Entry | What it does |
|---|---|
| `batched_gemm` | One GEMM over all batched steps instead of one per step (625.5 ms). |
| `batched_logp_nograd` | The rollout's log-probs are batched the same way; listed with `batched_gemm` or not at all (606 ms). |
| `aiter_rmsnorm` | SimWAM `RMSNorm` (width 3072) on AITER's CK `rms_norm` through `rmsnorm.py` (a class-level route on SimWAM's `RMSNorm`); fp32 formula backward (563.5 ms). |
| `prefill_graph` | The frozen video prefill replays a CUDA graph (-4.2%). |
| `xattn_kv` | Cross-attention K/V of the context once per condition (-8.9%, +0.76 GB per rank). |

### Patches of this directory, AITER Triton kernels

In neither preset until their GPU checks are done; add them by name (`LUMEN_PATCH=default:exact_gate`). Lumen-RL#51's own Triton kernels are replaced by AITER ops, wrapped in `aiter_fusions.py` with torch backwards. `LORA_CAT` is not ported: no gain beyond noise in an ablation.

| Entry | What it does |
|---|---|
| `exact_gate` | `GateModule` (`x + gate * residual`, twice per block) in one launch of `fused_indexed_gated_residual` with `round_intermediate`: bit-identical. Denoising -4% on Lumen-RL. |
| `triton_rope` | `rope_apply` on AITER's cached-table RoPE (GPT-J pairs, fp32) instead of float64 complex arithmetic. |
| `triton_rmsnorm_bwd` | With `aiter_rmsnorm`, the input gradient in one `rms_norm_backward` launch. Needs [aiter#8979](https://github.com/ROCm/aiter/pull/8979). |
| `fused_ln_modulate` | `modulate(norm(x), shift, scale)` before self-attention and the FFN in one `fused_layernorm_indexed_adaln` launch each way. Needs [aiter#8980](https://github.com/ROCm/aiter/pull/8980). GPU phases -6.5% on Lumen-RL. |

## Reference numbers (Lumen-RL, not yet re-measured on this image)

cv350, 4× MI350X, rank 0, median cycle (one rollout plus four optimizer steps) of steps 16–60:

| Code | Cycle |
|---|---:|
| `f3f3ca5`, DeepSpeed | 1316.5 ms |
| `f3f3ca5` defaults | 812.5 ms |

A 20000-step run of `f3f3ca5` (`hf_attn_patch` only) averaged 1054.1 ms per cycle; its final checkpoint scored PDMS 91.13 on the full navtest.

## navtest

```bash
CKPT=/path/to/step_020000.pt bash run_navtest_eval.sh
python3 tools/score_pdms.py --pred-dir $OUT/pred_actions --out $OUT/pdms.json \
  --metric-cache /path/to/metric_cache_navtest [--scene-filter <filter.yaml> ...]
```

`run_navtest_eval.sh` applies `patches/eval_navsim_lumen.patch` to SimWAM once: merged weights come from `ckpt=`, and the Lumen entries of `LUMEN_PATCH` apply inside the eval (a checkout patched by an earlier version of the patch is restored first). Inference is action-only, 384×672, 10 steps; `NAVSIM_SCENE_FILTER` restricts it to a subset. `score_pdms.py` scores the saved trajectories with NAVSIM v1's `pdm_score` at the reported weights (progress 5, TTC 5, comfort 2), not the training weights.
