# SimWAM NAVSIM FlowGRPO

FlowGRPO for the action expert of [SimWAM](https://github.com/H-EmbodVis/SimWAM) on NAVSIM, on 4× AMD Instinct MI350X, with Lumen kernels and a faster training loop. SimWAM is a pinned, unmodified checkout; everything here is a runtime patch with a switch in `configs/optimizations.yaml`. Ported from [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) at its bit-identical round (`f3f3ca5`); see [Differences from Lumen-RL](#differences-from-lumen-rl).

## What you need

| Piece | Where |
|---|---|
| GPU | 4× MI350X (gfx950). |
| Image | The AtomRL release image (`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119`); `launch_container.sh` mounts this checkout over the copy inside. |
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
- `setup_env.sh` leaves the image's torch, triton and aiter alone. DeepSpeed (0.19.8) is only needed with `manual_dp: false`.
- SimWAM's published hard filter lists frames missing from the OpenScene tarballs, which aborts startup. `tools/make_scene_filter.py` keeps the tokens whose CAM_F0 frames all exist and that have a metric cache: the 2784-token list of the reference runs, checked by count and SHA-256.

## Training

```bash
NPROC=4 bash run_grpo.sh data.train.scene_filter=$WORK/navtrain_pdm_score_below0p9_complete.yaml
```

- `run_grpo.sh` passes SimWAM's Hydra overrides (`max_steps=20000`, `save_every=1000`, ...); extra overrides go after the script. Task `navsim_grpo_action_pdm_384x672_flowgrpo_lora`: bf16, LoRA r=16 on q/k/v/o, group size 8, 10 denoising steps of which 3 are stochastic.
- `run.sh` entries: `simwam-navsim-grpo` (default switches) and `simwam-navsim-grpo-bitexact`.
- The first run in a fresh container JIT-compiles AITER's `mha_fwd` (about 5 minutes).
- Logs go to stdout: one `[grpo] ep=... step=... loss=... kl=... gnorm=...` line per step; `gnorm=inf` means the mask fallback is missing, and the `run.sh` entries fail on it.
- The run directory is `$SIMWAM_ROOT/runs/grpo/<task>/<RUN_ID>` (`RUN_ID` defaults to the start time): SimWAM's logs and LoRA-merged checkpoints (`checkpoints/weights/`, about 12 GB per 1000 steps with optimizer state).

## Switches: `OPT_CONFIG`

`configs/optimizations.yaml` is the default and lists every switch; `OPT_CONFIG=<file>` picks another file, which lists only what it changes (`configs/optimizations_bitexact.yaml`). Then `SIMWAM_GRPO_<KEY>=<value>` overrides `simwam.<key>` and `LUMEN_ENABLE=<flags>` the Lumen patches. The resolved switches are logged at startup.

### `lumen`

`LumenConfig` flags, each applied on its own after `configure_grpo`. `lumen_linear` is not accepted: it binds its GEMM per `nn.Linear`, bypassing the per-step GEMM split of `batched_logp`.

| Key | Default | What it changes |
|---|---|---|
| `hf_attn_patch` | on | SDPA through Lumen attention. Off sends everything to torch SDPA, which changes the log-probs. |
| `hf_attn_mask_fallback` | on | Bool keep-masks become additive biases; masked calls that need a gradient stay on torch (Lumen's backward does not apply the bias). Without it every step logs `gnorm=inf`. |
| `aiter_conv` | on | VAE `nn.Conv2d` / `nn.Conv3d` on AITER's Triton convolutions. Not bit-identical. |
| `sdpa_drop_true_masks` | on | SDPA without the masks this example declares all True (checked per condition and per prefill, `hf_patch.sdpa_masks_all_true`), so torch takes its flash path in rollout and training. Applied after `lean_attn`, which it wraps. Not bit-identical. |
| `sdpa_aiter_backward` | on | Those calls, when grad-enabled: torch's flash forward, AITER's flash-attention backward (`sdpa_aiter_backward_deterministic`). |
| `aiter_layernorm` | on | Affine `nn.LayerNorm` (the cross-attention input norm) on AITER's Triton `layer_norm`. Not bit-identical. |

### `simwam`, bit-identical

With `optimizations_bitexact.yaml` a run is bit-identical to the same run with every patch off (LoRA init, rollouts, rewards, log-probs, LoRA weights, loss, KL, grad norm; checked on Lumen-RL#51 over 8 steps on 4 GPUs).

| Key (default) | What it does |
|---|---|
| `lora_seed` (`42`) | Seeds all RNGs (plus rank) before LoRA A is drawn; SimWAM seeds only later. |
| `ref_cache` | Reference log-probs once per rollout instead of once per inner epoch. |
| `lean_attn` | Masks inside `action_velocity` are all True, so one capturable Triton launch with a broadcast zero bias replaces one per sample. `lean_attn_verify` compares with `hf_attn_patch`. |
| `cuda_graph` | No-grad `action_velocity` replays one CUDA graph per input shape. `cuda_graph_verify` compares with eager. |
| `kv_slot` | In those graphs the per-layer `cat` of video and action K/V writes only the action rows of a static buffer (denoising -5.8%). |
| `batched_logp` | The grad-enabled log-probs of the 3 stochastic steps run in one call; GEMMs still run per step. |
| `shared_kv` | The repeated condition lives in one set of buffers per shape that the graphs read in place (-8.8 GB per rank). |
| `kv_slot_train` | `kv_slot` inside the training graphs (training forward -7.4%, -2.1 GB). |
| `xattn_grouped` (`nograd`) | With `xattn_kv`, batched no-grad calls attend each step group to one copy of the context K/V. |
| `pdm_workers` (`8`) | PDM rewards in a pool of spawned workers (`0`: serial). |
| `overlap_reward`, `pdm_prefetch` | PDM scoring overlaps the rollout's log-probs; the next batch's metric caches load while the current one trains (cycle 509 to 425 ms). |
| `fused_lora` | The LoRA output is added with one `torch.add(alpha=scaling)`. |
| `manual_dp` | Multi-GPU without DeepSpeed: one all-reduced bf16 gradient buffer and `MasterAdamW`, bit-identical to ZeRO-1. `SimWAMGRPOTrainer.__init__` is rebuilt without its DeepSpeed check (nothing is installed if the check is not found exactly once). Checkpoints are not interchangeable with DeepSpeed's. |
| `train_graph` | Needs `manual_dp`. The grad-enabled forward and backward replay from CUDA graphs. `train_graph_verify` compares with eager. |
| `train_grad_flat` | The training graphs write the LoRA gradients into `MasterAdamW`'s flat buffer (-6 ms). |

### `simwam`, faster, not bit-identical

On by default, off in `optimizations_bitexact.yaml` (with `sdpa_drop_true_masks`, `sdpa_aiter_backward` and `aiter_layernorm`). With them the rollout's log-probs equal the first inner update's bit for bit.

| Key | What it does |
|---|---|
| `batched_gemm` | One GEMM over all batched steps instead of one per step. |
| `batched_logp_nograd` | The rollout's log-probs are batched the same way. Keep it with `batched_gemm`. |
| `aiter_rmsnorm` | SimWAM `RMSNorm` (width 3072) on AITER's CK `rms_norm` through Lumen's `patch_rmsnorm_class`; fp32 formula backward. |
| `prefill_graph` | The frozen video prefill replays a CUDA graph. |
| `xattn_kv` | Cross-attention K/V of the context once per condition (+0.76 GB per rank). |

Lumen-RL, 4 GPUs, 60 steps, adding one switch at a time: 810 ms; `sdpa_drop_true_masks` 748; `batched_gemm` 625.5; `batched_logp_nograd` 606; `aiter_rmsnorm` 563.5. On 2 GPUs: `prefill_graph` -4.2%, `sdpa_aiter_backward` -8.5%, `xattn_kv` -8.9% of the GPU phases.

## Reference numbers (Lumen-RL, not yet re-measured on this image)

cv350, 4× MI350X, rank 0, median cycle (one rollout plus four optimizer steps) of steps 16–60:

| Code | Cycle |
|---|---:|
| Base example (`d0ada15`, DeepSpeed, `hf_attn_patch,lumen_linear`) | 6076 ms |
| `f3f3ca5`, DeepSpeed | 1316.5 ms |
| `f3f3ca5` defaults | 812.5 ms |

A 20000-step run of `f3f3ca5` (`hf_attn_patch` only) averaged 1054.1 ms per cycle; its final checkpoint scored PDMS 91.13 on the full navtest.

## navtest

```bash
CKPT=/path/to/step_020000.pt bash run_navtest_eval.sh
python3 tools/score_pdms.py --pred-dir $OUT/pred_actions --out $OUT/pdms.json \
  --metric-cache /path/to/metric_cache_navtest [--scene-filter <filter.yaml> ...]
```

`run_navtest_eval.sh` applies `patches/eval_navsim_lumen.patch` to SimWAM once: merged weights come from `ckpt=`, and the `lumen` flags of `OPT_CONFIG` apply inside the eval. Inference is action-only, 384×672, 10 steps; `NAVSIM_SCENE_FILTER` restricts it to a subset. `score_pdms.py` scores the saved trajectories with NAVSIM v1's `pdm_score` at the reported weights (progress 5, TTC 5, comfort 2), not the training weights.

## Differences from Lumen-RL

- **Layout:** SimWAM is pinned and cloned by `setup_env.sh` (the FlowGRPO pattern); Lumen is the in-tree `atomrl.lumen`.
- **In `atomrl.lumen`, off by default:** the mask fallback of `hf_attn_patch` (`hf_attn_mask_fallback`), capture-safe unit scales in the attention dispatcher, `sdpa_drop_true_masks` / `sdpa_aiter_backward`, `aiter_layernorm`, and `patch_rmsnorm_class`.
- **Switches:** YAML instead of about 40 environment variables. Dropped: `AITER_FMHA_GRAD`, `COMPILE_RMSNORM`, `FUSED_MODULATE`, `LORA_ADDMM`, `NUMA_AFFINITY`, `PREFILL_NOCOPY`, `CAPTURE_OPLOG`, `BATCHED_LOGP_VERIFY`, `BATCHED_CHUNK`, `LEAN_ATTN=loop`, `XATTN_GROUPED=1`, `TRAIN_GRAPH_WARMUP` (fixed at 3), `PDM_PREFETCH=rollout` and `MANUAL_DP_GRAD_AVG=fp32` (all off by default or diagnostic), and the bit-identical `KV_SLOT_SHARED_NOGRAD`, `KV_SLOT_STEP_SHARED`, `EXPAND_VIEW`, `VIS_BACKGROUND` and `EVAL_EMPTY_CACHE`.
- **Not ported:** `lumen_linear`'s LoRA GEMM hook and the DeepSpeed overflow-check patch. The switches that need unmerged AITER kernels come separately.

## Files

| File | Role |
|---|---|
| `launch_container.sh`, `setup_env.sh` | Container and pinned packages. |
| `tools/make_scene_filter.py` | The loadable scene filter. |
| `run_grpo.sh`, `train_grpo.py` | Training. |
| `options.py`, `configs/optimizations*.yaml` | The switches. |
| `plugin.py` | `enable_lumen` and the training-loop patches. |
| `manual_dp.py`, `train_graphs.py` | Manual data parallel; training CUDA graphs. |
| `run_navtest_eval.sh`, `patches/eval_navsim_lumen.patch`, `tools/score_pdms.py` | navtest inference and PDMS. |
| `examples.yaml` | `run.sh` entries. |
