# SimWAM NAVSIM FlowGRPO

FlowGRPO for the action expert of [SimWAM](https://github.com/H-EmbodVis/SimWAM) on NAVSIM, on 4× AMD Instinct MI350X, with Lumen kernels and a faster training loop. SimWAM is a pinned, unmodified checkout. Everything here is a runtime patch with its own switch:

- `plugin.py` applies `LUMEN_ENABLE` after `configure_grpo` and holds most of the training-loop patches.
- `manual_dp.py` holds multi-GPU training without DeepSpeed.
- `train_graphs.py` holds the CUDA graphs of the grad-enabled forward and backward.

Ported from [Lumen-RL#51](https://github.com/ZhangDanyang-AMD/Lumen-RL/pull/51) at its bit-identical round (`f3f3ca5`), which built on Lumen-RL `dev/world-model-rl` (`d0ada15`). See [Differences from Lumen-RL](#differences-from-lumen-rl).

## What you need

| Piece | Where |
|---|---|
| GPU | 4× MI350X (gfx950). |
| Image | The AtomRL release image (`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119`); `launch_container.sh` mounts this checkout over the copy inside. |
| SimWAM | `$WORK/src/SimWAM` at `1433ee7`, with its `navsim` devkit; `setup_env.sh` clones it. |
| Weights | Under `$WORK/src/SimWAM`, as SimWAM's README describes: <ul><li>`Wan-AI/Wan2.2-TI2V-5B` (including `Wan2.2_VAE.pth`);</li><li>the Wan2.1 tokenizer from `Wan-AI/Wan2.1-T2V-1.3B`;</li><li>the ActionDiT checkpoint `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt`;</li><li>the imitation-learning warm start `weights/SimWAM.pt`.</li></ul> |
| NAVSIM | nuPlan maps, navtrain logs, sensor blobs and the navtrain metric cache. The paths are the `NUPLAN_*` / `NAVSIM_*` variables in `run_grpo.sh`, by default under `$SIMWAM_ROOT/data`. |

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

Data and weights may live outside `$WORK`; a symlink from `$WORK` to them does not resolve inside the container, so list their host directories in `EXTRA_MOUNTS` (space-separated) and `launch_container.sh` mounts each read-only at the same path.

`setup_env.sh` installs SimWAM and the trainer packages without touching the image's torch, triton or aiter. It pins DeepSpeed to the 0.19.8 the reference runs used; DeepSpeed is only needed with `SIMWAM_GRPO_MANUAL_DP=0`.

About the scene filter:
- SimWAM's published hard filter (`navtrain_pdm_score_below0p9`, 17389 tokens) lists frames whose camera image is not in the OpenScene tarballs. The scene loader reads every CAM_F0 frame of the 14-frame window, so the first missing file aborts startup.
- `tools/make_scene_filter.py` keeps the tokens whose CAM_F0 frames all exist and that have a metric cache.
- With the full data this is the 2784-token list the reference runs used. The script reports whether its output matches it, by token count and SHA-256.

## Training

```bash
NPROC=4 bash run_grpo.sh data.train.scene_filter=$WORK/navtrain_pdm_score_below0p9_complete.yaml
```

- `configs/simwam_navsim_grpo.yaml` is passed as Hydra overrides: `task`, `max_steps=20000`, `save_every=1000`, `num_workers=4`, `grpo.eval.num_batches=8`. Extra overrides go after the script.
- Defaults: bf16, LoRA r=16 on the action expert's q/k/v/o, group size 8, 10 denoising steps of which 3 are stochastic.
- The task is `navsim_grpo_action_pdm_384x672_flowgrpo_lora`: front camera at 384×672.
- The first run in a fresh container JIT-compiles AITER's attention forward (`mha_fwd`, about 5 minutes on MI350X); later runs in the same container reuse it.
- Checkpoints land in `$SIMWAM_ROOT/runs/grpo/.../<RUN_ID>/checkpoints/weights/`, LoRA-merged. Each 1000 steps add about 12 GB of weights plus optimizer state, so put `runs/` on a data disk.

## Lumen kernels: `LUMEN_ENABLE`

A comma-separated list of `LumenConfig` flags, each applied on its own. Empty, `0`, `false`, `none` or `off` applies nothing. The default is `hf_attn_patch,aiter_conv`.

| Flag | What it changes |
|---|---|
| `hf_attn_patch` | SDPA goes through Lumen attention. SimWAM passes a bool mask on every call, so only the no-grad calls (rollout, old and reference log-probs) take Lumen. Masked calls that need a gradient stay on torch, because Lumen's backward does not apply the bias. Dropping the flag sends everything to torch SDPA, which changes the log-probs. |
| `aiter_conv` | `nn.Conv2d` / `nn.Conv3d` through AITER's Triton convolutions, which covers the Wan2.2 VAE. This changes results from the first step. `LUMEN_ENABLE=hf_attn_patch` keeps the VAE on torch. |

`lumen_linear` is not accepted here. LumenConfig binds its GEMM on each `nn.Linear`, which bypasses the per-step GEMM split of `install_batched_logprobs`. The tuned GEMM also has no entry for these shapes.

## Training-loop patches

With `LUMEN_ENABLE=hf_attn_patch` and the switches under [Faster, not bit-identical](#faster-not-bit-identical) set to `0`, a run with the patches below is bit-identical to the same run with all of them off: the LoRA init, every rollout tensor and reward, every log-prob, every LoRA weight after every step, and loss, KL and grad norm. Lumen-RL#51 checked this against its base example over 8 steps on 4 GPUs.

| Patch | Switch (default) | What it does |
|---|---|---|
| `plugin.install_lora_init_seed` | `SIMWAM_GRPO_LORA_SEED` (`42`, `off`) | Seeds all RNGs (plus rank) right before `configure_grpo`. On this path SimWAM seeds only in the trainer, after LoRA A is drawn. |
| `plugin.install_ref_logprob_cache` | `SIMWAM_GRPO_REF_CACHE` (`1`) | Reference log-probs once per rollout instead of once per inner epoch. |
| `plugin.install_lean_lumen_attention` | `SIMWAM_GRPO_LEAN_ATTN` (`1`; `loop`; `0`) | With `hf_attn_patch`: inside `action_velocity` the masks are all True (checked once per condition), so one Triton launch with a resident, broadcast zero bias replaces one launch per sample. `loop` replays `hf_attn_patch` op for op. `SIMWAM_GRPO_LEAN_ATTN_VERIFY=1` compares every uncaptured call with `hf_attn_patch`. |
| `plugin.install_action_velocity_graphs` | `SIMWAM_GRPO_CUDA_GRAPH` (`1`) | No-grad `action_velocity` (rollout denoising, old and reference log-probs) replays one CUDA graph per input shape. `SIMWAM_GRPO_CUDA_GRAPH_VERIFY=1` compares every replay with eager. |
| `plugin.install_batched_logprobs` | `SIMWAM_GRPO_BATCHED_LOGP` (`1`) | The grad-enabled log-probs of the 3 stochastic steps run in one `action_velocity` call. Every GEMM still runs once per step on its slice, with the original shapes and strides. `SIMWAM_GRPO_BATCHED_CHUNK=rmsnorm,attn` also splits those ops per step; `SIMWAM_GRPO_BATCHED_LOGP_VERIFY=1` re-runs the per-step path and compares. |
| `plugin.install_parallel_pdm_reward` | `SIMWAM_GRPO_PDM_WORKERS` (`8`, `0`) | PDM rewards are scored in a pool of spawned workers. |
| `plugin.install_overlap_reward_logprobs` | `SIMWAM_GRPO_OVERLAP_REWARD` (`1`) | PDM scoring runs while the rollout's old and reference log-probs are computed. |
| `plugin.install_fused_lora_add` | `SIMWAM_GRPO_FUSED_LORA` (`1`) | The LoRA output is added with one `torch.add(out, lora, alpha=scaling)`. |
| `plugin.install_compiled_rmsnorm` | `SIMWAM_GRPO_COMPILE_RMSNORM` (`0`) | `torch.compile`d RMSNorm. Off because it changes the log-probs slightly (reduction order). |
| `manual_dp.install_manual_data_parallel` | `SIMWAM_GRPO_MANUAL_DP` (`1`; `0` uses DeepSpeed ZeRO-1) | Multi-GPU training without DeepSpeed. One flat bf16 gradient buffer is all-reduced, and `MasterAdamW` steps an fp32 master; by default this is bit-identical to ZeRO-1. `SIMWAM_GRPO_MANUAL_DP_GRAD_AVG=fp32` keeps the averaged gradient in fp32, which is not bit-identical. `SimWAMGRPOTrainer.__init__` is rebuilt from its source without its DeepSpeed check, and Accelerate's model wrapping and autocast are bypassed; nothing is installed if that check is not found exactly once. Checkpoints are not interchangeable with DeepSpeed's. |
| `train_graphs.install_train_graphs` | `SIMWAM_GRPO_TRAIN_GRAPH` (`1`) | Needs manual data parallel; capture segfaults under DeepSpeed. The grad-enabled `action_velocity` forward and backward replay from CUDA graphs per input shape, and the LoRA gradients leave the graph as outputs. `SIMWAM_GRPO_TRAIN_GRAPH_VERIFY=1` compares every replay with eager; `SIMWAM_GRPO_TRAIN_GRAPH_WARMUP` (`3`) sets the eager warmup calls before a capture. |
| `plugin.install_batched_logprobs` | `SIMWAM_GRPO_SHARED_KV` (`1`) | The condition repeated over the batched steps (video K/V of every layer, context) is kept in one set of buffers per shape that the CUDA graphs read in place, instead of one copy per condition plus one per graph: peak allocated memory -8.8 GB per rank in training on 2 GPUs. |
| `plugin.install_action_velocity_graphs` | `SIMWAM_GRPO_KV_SLOT` (`1`) | Inside the no-grad graphs the per-layer `cat` of the cached video K/V and the action K/V writes only the action rows behind the video rows of a static buffer (denoising -5.8%). |
| `train_graphs.install_train_graphs` | `SIMWAM_GRPO_KV_SLOT_TRAIN` (`1`) | The same inside the captured training forward, on the shared buffers (training forward -7.4%, -2.1 GB). |
| `plugin.install_action_velocity_graphs` | `SIMWAM_GRPO_KV_SLOT_SHARED_NOGRAD` (`1`) | The batched no-grad log-probs also write only the action rows, into the training graphs' buffers (rollout log-probs -4 to -5 ms). |
| `plugin.install_action_velocity_graphs` | `SIMWAM_GRPO_KV_SLOT_STEP_SHARED` (`1`) | The per-step denoising graphs read the video K/V in place from the shared buffers instead of copying them per condition (7.25 GB to 163 MB copied per 40 steps, -1.45 GB). |
| `plugin.install_expand_view` | `SIMWAM_GRPO_EXPAND_VIEW` (`1`) | For a one-sample condition the group's video K/V is an `expand` view instead of `repeat_interleave` copies (-716 MB). |
| `plugin.install_cross_attn_kv` | `SIMWAM_GRPO_XATTN_GROUPED` (`nograd`; `1`; `0`) | A batched no-grad call attends each step group to one copy of the context K/V instead of repeating it (`1` also groups the training forward, which made its backward slower). |
| `train_graphs.install_train_graphs` | `SIMWAM_GRPO_TRAIN_GRAD_FLAT` (`1`) | The training graphs' backward writes the LoRA gradients straight into `MasterAdamW`'s flat buffer, so the per-gradient clones and the optimizer's concatenation go away (backward -3 ms, optimizer -3 ms). |
| `plugin.install_overlap_reward_logprobs` | `SIMWAM_GRPO_PDM_PREFETCH` (`1`; `rollout`; `0`) | The next batch is fetched one call early and every PDM worker loads its metric caches while the current batch trains, so scoring no longer waits for them (4 GPUs, 1000 steps: mean cycle 425 vs 509 ms with `rollout`). Each worker keeps the caches of its latest 8 tokens. |
| `plugin.install_background_visualize` | `SIMWAM_GRPO_VIS_BACKGROUND` (`1`) | Rank 0 draws the periodic rollout figures in a background thread, so the other ranks no longer wait about 0.6 s per figure. Same figures byte for byte. |
| `plugin.install_eval_empty_cache` | `SIMWAM_GRPO_EVAL_EMPTY_CACHE` (`1`) | `torch.cuda.empty_cache()` after each eval (-6.4 GB in use afterwards). |
| `plugin.install_prefill_graph` | `SIMWAM_GRPO_PREFILL_NOCOPY` (`0`) | The prefill graph returns its own outputs instead of a copy. Off: half the prefills then run eagerly for 0.8 GB. |
| `plugin.install_numa_affinity` | `SIMWAM_GRPO_NUMA_AFFINITY` (`0`) | Pins each rank's threads to its GPU's NUMA node. Off: no gain measured. |
| `plugin.install_exact_gate` | `SIMWAM_GRPO_EXACT_GATE` (`1`) | `GateModule` (`x + gate * residual`, twice per DiT block) in one AITER launch (`fused_indexed_gated_residual` with `round_intermediate`): the product is rounded to bf16 before the add, as torch does, so the output is the same bit for bit; the backward runs the ops autograd would. Not used with `SIMWAM_GRPO_FUSED_MODULATE=1`. Denoising -4% on Lumen-RL with its own kernel. |
| `plugin.install_fused_lora_add` | `SIMWAM_GRPO_LORA_NOGRAD_SKIP` (`1`) | With `SIMWAM_GRPO_LORA_CAT`, the no-grad calls keep nothing for a backward (autograd's `needs_input_grad` follows `requires_grad` even under `no_grad`). GPU phases -3.6% on Lumen-RL. |
| diagnostic | `SIMWAM_GRPO_CAPTURE_OPLOG` (`0`) | Records the copy-like aten ops run while each CUDA graph is captured (what every replay runs again) into `plugin._STATS["capture_oplog"]`. |

### Faster, not bit-identical

All on by default unless noted. With them on, the rollout's log-probs equal the first inner update's bit for bit (the importance ratio is exactly 1 before the first optimizer step); with the first three off they differ by about 1e-3 on average.

| Patch | Switch (default) | What it does |
|---|---|---|
| `plugin.install_drop_true_masks` | `SIMWAM_GRPO_DROP_MASKS` (`1`) | Calls SDPA without the attention masks when they are all True, which they are here (checked once per condition and per prefill). Torch then takes its flash path (AITER's CK forward) for rollout and training alike. |
| `plugin.install_batched_logprobs` | `SIMWAM_GRPO_BATCHED_GEMM` (`1`) | In the batched log-prob call each GEMM runs once over all steps instead of once per step. |
| `plugin.install_batched_logprobs` | `SIMWAM_GRPO_BATCHED_LOGP_NOGRAD` (`1`) | The rollout's old and reference log-probs are batched the same way, so the rollout scores a chain with the same kernels as the training. Keep it with `SIMWAM_GRPO_BATCHED_GEMM`. |
| `plugin.install_aiter_rmsnorm` | `SIMWAM_GRPO_AITER_RMSNORM` (`1`) | SimWAM's `RMSNorm` on AITER's CK `rms_norm`; the backward computes the input gradient from the RMSNorm formula in fp32. |
| `plugin.install_aiter_rmsnorm` | `SIMWAM_GRPO_TRITON_RMSNORM_BWD` (`1`) | That input gradient in one launch: AITER's Triton `rms_norm_backward`, with 1 / rms computed in the kernel and no weight gradient (the norm weights are frozen). Needs AITER with `rms_norm_backward`. |
| `plugin.install_triton_rope` | `SIMWAM_GRPO_TRITON_ROPE` (`1`) | `rope_apply` on AITER's Triton cached-table RoPE (GPT-J pairs, fp32), forward and backward, instead of float64 complex arithmetic (casts, complex multiply, casts back). |
| `plugin.install_drop_true_masks` | `SIMWAM_GRPO_AITER_ATTN_BWD` (`1`) | Grad-enabled maskless calls keep torch's flash forward and run the backward with AITER's flash-attention backward, deterministic by default (`SIMWAM_GRPO_AITER_ATTN_BWD_DETERMINISTIC`). |
| `plugin.install_drop_true_masks` | `SIMWAM_GRPO_AITER_FMHA_GRAD` (`0`; `1`; `all`) | Grad-enabled (`all`: every) maskless call on AITER's Triton `flash_attn_func`. Off: it makes the training log-probs differ from the rollout's again. |
| `plugin.install_prefill_graph` | `SIMWAM_GRPO_PREFILL_GRAPH` (`1`) | The video prefill (frozen expert, fixed shapes) replays a CUDA graph. |
| `plugin.install_cross_attn_kv` | `SIMWAM_GRPO_XATTN_KV` (`1`) | The action expert's cross-attention K/V of the text context is computed once per condition (and on one copy of the context in a batched call) into buffers the CUDA graphs read (+0.76 GB per rank). |
| `plugin.install_aiter_layernorm` | `SIMWAM_GRPO_AITER_LAYERNORM` (`1`) | Affine `nn.LayerNorm` (the cross-attention input norm) on AITER's Triton `layer_norm`, forward and backward. |
| `plugin.install_fused_ln_modulate` | `SIMWAM_GRPO_FUSED_LN_MODULATE` (`1`) | `modulate(norm(x), shift, scale)` before self-attention and before the FFN of every DiT block (LayerNorm without affine weights) in one AITER launch each way (`fused_layernorm_indexed_adaln` and its backward; shift / scale gradients in torch), fp32 inside with one bf16 rounding. Needs AITER with the LayerNorm mode of `fused_rmsnorm_indexed_adaln`. GPU phases -6.5% on Lumen-RL with its own kernel. |
| `plugin.install_fused_lora_add` | `SIMWAM_GRPO_LORA_CAT` (`1`) | Each LoRA layer's `A` is stored right below its frozen base weight in one tensor `[W; A]` (set up after `configure_grpo`, before any capture), so one GEMM gives the base output and `x @ A.T`, and AITER's `fused_gemm_a16w16_mul_add` adds `scaling * mid @ B.T` in fp32 with one rounding: two kernels per adapted layer instead of four; the backward stays on torch GEMMs. GPU phases -5.9% on Lumen-RL with its own kernel. |
| `plugin.install_fused_modulate` | `SIMWAM_GRPO_FUSED_MODULATE` (`0`) | `modulate` / `GateModule` with `torch.addcmul`. Off: no faster on 4 GPUs. |
| `plugin.install_fused_lora_add` | `SIMWAM_GRPO_LORA_ADDMM` (`0`) | The second LoRA GEMM accumulates into the base output (`addmm`). Off: about 3% slower. |

On Lumen-RL (4× MI350X, 60 steps, `LUMEN_ENABLE=hf_attn_patch`), each step adding one switch: all four off 810 ms; masks dropped 748 ms; one GEMM over the steps 625.5 ms; no-grad calls batched 606 ms; AITER RMSNorm 563.5 ms. On 2 GPUs, prefill graph -4.2%, AITER attention backward -8.5%, cross-attention K/V -8.9% of the GPU phases.

## Reference numbers (Lumen-RL, not yet re-measured on this image)

These were measured on cv350 (4× MI350X, GPUs 4–7) with Lumen-RL's container and its aiter, rank 0, median of the 11 cycles from step 16 of 60-step runs. One cycle is one rollout plus four optimizer steps.

| Code | Cycle |
|---|---:|
| Base example (`d0ada15`, DeepSpeed, `hf_attn_patch,lumen_linear`) | 6076 ms (one run) |
| `f3f3ca5` with `SIMWAM_GRPO_MANUAL_DP=0` (DeepSpeed) | 1316.5 ms |
| `f3f3ca5` defaults (manual data parallel and training CUDA graphs) | 812.5 ms |

A 20000-step run of `f3f3ca5` with `LUMEN_ENABLE=hf_attn_patch` averaged 1054.1 ms per cycle (87.8 min first to last cycle, eval included). Its step-20000 checkpoint scored PDMS 91.13 on the full navtest (12146 tokens).

## navtest

```bash
CKPT=/path/to/step_020000.pt bash run_navtest_eval.sh
```

The script applies `patches/eval_navsim_lumen.patch` to the SimWAM checkout once. That patch drops `model.checkpoint_path`, because the merged weights come from `ckpt=`, and applies `LUMEN_ENABLE` inside SimWAM's eval.

Inference is action-only on the current frame, 384×672, 10 steps. `NAVSIM_SCENE_FILTER=<filter.yaml>` restricts it to a subset of navtest. The navtest metric cache (`NAVSIM_METRIC_CACHE_PATH`) is needed only for scoring:

```bash
python3 tools/score_pdms.py --pred-dir $OUT/pred_actions --out $OUT/pdms.json \
  --metric-cache /path/to/metric_cache_navtest [--scene-filter <filter.yaml> ...]
```

It scores each `pred_actions/<token>.npy` with NAVSIM v1's `pdm_score` at the reported weights (progress 5, TTC 5, comfort 2), not the training reward weights (10, 5, 2). It prints the PDMS and the sub-metric means, and writes the per-token results for paired comparisons.

## Differences from Lumen-RL

- **Layout:** the example lives in `atomrl/examples/SimWAM_NAVSIM`, with SimWAM pinned and cloned by `setup_env.sh` (the FlowGRPO pattern) instead of nested in the repository. Lumen is the in-tree `atomrl.lumen`, and the image is the AtomRL release image.
- **Lumen fixes:** the two `dev/world-model-rl` Lumen fixes this example needs are in `atomrl.lumen`: the bool-mask handling and masked-backward fallback of `hf_attn_patch`, and capture-safe unit scales in the attention dispatcher. Without the fallback every step logs `gnorm=inf`.
- **Scene filter:** the 2784-token list is generated by `tools/make_scene_filter.py` instead of being committed.
- **`lumen_linear`:** not accepted, and its LoRA GEMM hook is gone (see above).
- **DeepSpeed patch removed:** `install_foreach_grad_checks`, which patched DeepSpeed's per-gradient overflow check under `SIMWAM_GRPO_MANUAL_DP=0`, is not ported.
- **Module split:** manual data parallel and the training graphs are their own modules (`manual_dp.py`, `train_graphs.py`).
- **AITER imports:** `SIMWAM_GRPO_AITER_FMHA_GRAD` imports `flash_attn_func` from `aiter.ops.triton.attention.mha`, where it lives in AITER main, instead of `aiter.ops.triton.mha`.
- **Kernels in AITER:** Lumen-RL#51's own Triton kernels (`fused_kernels.py`) are not in this example; `aiter_fusions.py` wraps the AITER ops that replace them, with the same torch backwards. RMSNorm backward: `rms_norm_backward`. RoPE: the cached-table RoPE. LayerNorm + modulate: `fused_layernorm_indexed_adaln`. LoRA up-add: `fused_gemm_a16w16_mul_add`. Exact gate: `fused_indexed_gated_residual`.
- **Not in this example yet:** AITER's tuned GEMM table (`SIMWAM_GRPO_AITER_GEMM`) and the FlyDSL VAE convolutions.

## Files

| File | Role |
|---|---|
| `launch_container.sh` | Start the release image with this checkout and `$WORK` mounted. |
| `setup_env.sh` | Pinned SimWAM and the trainer packages. |
| `tools/make_scene_filter.py` | The loadable hard-subset scene filter. |
| `run_grpo.sh`, `train_grpo.py`, `configs/simwam_navsim_grpo.yaml` | Training. |
| `plugin.py` | `enable_lumen` and the training-loop patches. |
| `manual_dp.py`, `train_graphs.py` | Manual data parallel; training CUDA graphs. |
| `run_navtest_eval.sh`, `patches/eval_navsim_lumen.patch` | navtest inference. |
| `tools/score_pdms.py` | NAVSIM v1 PDMS of the saved trajectories. |
| `bench_kernels.py` | Kernel check on the real modules without data. |
| `examples.yaml` | `run.sh` entry `simwam-navsim-grpo`. |
