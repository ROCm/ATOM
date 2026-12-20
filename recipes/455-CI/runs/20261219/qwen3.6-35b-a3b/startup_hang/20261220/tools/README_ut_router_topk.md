# UT: router GEMM -> top-k -> DP gather (455-CI Qwen3.6 warmup hang, 2026-12-20)

Status: `ut_router_topk_1220.py` was written from a reading of ATOM `09f0f52c`
and run on e15-06 on 2026-12-20 (results in `../../startup_hang_20261220.md`): a
rocprofv3 kernel trace confirmed the kernels and grids below; no configuration
stalled. aiter is not in that checkout: every aiter detail below is inferred from
how ATOM calls it, and is marked as a guess where it is one.

## Summary

- The packet one XCC never read is the **MoE router gate** of
  `Qwen3NextSparseMoeBlock`: a BF16 `MergedReplicatedLinear` with
  256 expert rows + 1 shared-expert-gate row, zero-padded to 272 rows. It runs
  through `aiter.tuned_gemm.tgemm.mm` on the rank's **own 16384 rows**: under
  this recipe ATOM routes before the DP gather.
- **384 workgroups is explained** (derived): (16384 / 128) M-tiles x
  ceil(272 / 128) N-tiles = 128 x 3 = 384. The same tile rule reproduces the
  measured grids of all five a16w16 GEMMs of the layer in the ring (table below).
  Gathered rows (M = 65536) would give 1536.
- The **collective after top-k** is the DP all-gather of MoE rows:
  one grouped `all_gatherv` on the DP group (4 ranks) of
  `[hidden_states bf16 (16384, 2048), topk_weights fp32 (16384, 8), topk_ids int32 (16384, 8)]`.
  The recipe has `ATOM_DISABLE_MORI_EP=1` and no `--enable-expert-parallel`,
  so the MoE under DP attention is all-gather -> experts (TP 4 over the DP
  ranks) -> reduce-scatter.
- The norm before the gate is `post_attention_layernorm` (Gemma RMSNorm, residual
  add), run by aiter `fused_qk_rmsnorm_group_quant` in its **no-quant** mode: BF16
  output plus residual output, no FP8.

## Run (in the image)

Copy `ut_router_topk_1220.py` to the node (any directory without an `atom/` or
`aiter/` folder in it), then inside the container:

```sh
source /root/venv/atom-venv-gfx1250/bin/activate     # ATOM at /app/ATOM, aiter in the venv
export HIP_VISIBLE_DEVICES=0,1,2,3                   # the 4 GPUs to use; check they are free
export AITER_LOG_LEVEL=WARNING HIP_FORCE_DEV_KERNARG=1 HSA_ENABLE_SDMA=1 \
       HSA_USE_SVM=1 HSA_XNACK=1 AITER_CUSTOM_AR_MAX_SIZE=0 ATOM_DISABLE_MORI_EP=1
python -m torch.distributed.run --nproc-per-node 4 ut_router_topk_1220.py --minutes 30   # torchrun resolves to the rocm-venv, which has no ATOM
```

The `export` line is the server's environment from the 455-CI recipe;
`ATOM_DP_LM_HEAD_MODE` is left out because the UT has no LM head.

| Flag | Default | Meaning |
|---|---|---|
| `--iters N` | 10^9 | iterations (one layer tail each) |
| `--minutes M` | 0 (none) | stop after about M minutes; with NCCL the ranks agree on the stop over gloo at each progress line |
| `--sync-every K` | 20 | record an event every K iterations, poll it with `--timeout` (60 s). The poll is one group behind, so the GPU always has the next group queued, as the server's run-ahead does |
| `--no-nccl` | off | skip the all-gather: tells whether the NCCL kernel queued behind is needed |
| `--with-pre` | off | also run the GDN tail before the norm: `core_attn_out.zero_()`, gated RMSNorm (8 torch kernels), `out_proj` (the `opus_gemm` packet) |
| `--tokens` | 16384 | rows a rank |
| `--print-every` | 1000 | progress line interval |
| `--host-gap-us N` | 0 | busy-wait a random 0..N us on the host after each op, so each packet lands on an idle queue |
| `--storm` | off | a side thread keeps mapping new device memory (`hipMalloc` 64 MiB chunks, freed in batches of 64) |
| env `UT_NORMAL_EXIT=1` | unset | exit normally instead of `os._exit`, so a profiler writes its output |

Output lines, UTC (add 8 h for Beijing time):
`START ...`, `PROGRESS rank= iter= done= it/s= utc=` (iter: enqueued, done:
confirmed complete), `DONE ...`, and on a stall
`HANG rank= gpu= pid= iter= enqueued= utc= <reason>`. After `HANG` the process
sleeps forever so the host can read its GPU queues; kill it by hand.

Suggested order: a short run first to check that the kernel names and grids
match the ring (rocprofv3 kernel trace, or the ring dump used for
`hang_s5`/`hang_s7`): norm 16384 WGs, gate 384 WGs, top-k 1024 WGs of 32x8,
NCCL 256 WGs. Then `--minutes 30`, `--with-pre`, and `--no-nccl` if it hangs.
For repeated cold processes:
`for i in $(seq 1 30); do python -m torch.distributed.run --nproc-per-node 4 ut_router_topk_1220.py --iters 40 --sync-every 40; done`
(a hang stops the loop where it is).

## Call chain (ATOM 09f0f52c)

How the server gets to the layout: `--enable-dp-attention -tp 4` is rewritten to
DP 4 x TP 1 (`atom/model_engine/engine_core_mgr.py:292`, `:296`), so the
attention and the norms run with TP world size 1 on each rank's own tokens.

| Step | Call site | What runs | Packet in the ring |
|---|---|---|---|
| warmup forward | `atom/model_engine/model_runner.py:1793` `self.forward(dummy_batch)` | 1 seq x 16384 tokens a rank (`:1723-1757`) | — |
| layer loop | `atom/models/qwen3_next.py:968-969` (`Qwen3_5Model` inherits it); arch -> `Qwen3_5MoeMultimodalModel` (`atom/models/registry.py:27`) | `Qwen3_5DecoderLayer`, forward inherited from `Qwen3NextDecoderLayer.forward` (`qwen3_next.py:833`) | — |
| GDN core (dummy) | `atom/models/qwen3_5.py:468` -> `atom/model_ops/attention_gdn.py:221-223` | no GDN metadata in the warmup: `core_attn_out.zero_()` | `FillFunctor<BFloat16>`, 32768 WGs |
| gated norm | `qwen3_5.py:473` -> `RMSNormGated.forward` -> `forward_native` (`atom/model_ops/layernorm.py:749-768`, `:648-695`); built at `qwen3_next.py:577-584` with `norm_before_gate=True`, no fused quant because `out_proj` is BF16 (excluded in the checkpoint's quant config) | `x.pow(2).mean`, `+eps`, `rsqrt`, `*`, `*w`, `silu(z)`, `*` | pow, mean, add, rsqrt, mul, mul, silu, mul |
| out_proj | `qwen3_5.py:474` -> `RowParallelLinear` (`qwen3_next.py:586-594`) -> `LinearBase.forward` `tgemm.mm` (`atom/model_ops/linear.py:1790-1796`) | BF16 GEMM M=16384 N=2048 K=4096 | `opus_gemm_gfx1250_4wave_wl_co_128x128x256x128_...` |
| post-attention norm | `qwen3_next.py:886` -> `GemmaRMSNorm.forward` (`layernorm.py:1198-1208`) -> `forward_cuda` (`:1117-1122`) -> `gemma_rms_norm` (`:1211-1256`) -> aiter `fused_qk_rmsnorm_group_quant(q=x, q_weight=w, q_epsilon=eps, q_out_unquantized=out, q_res_out=res_out, q_residual=residual, gemma_norm=True)` (`:1243-1251`) | Gemma RMSNorm (x (1 + w)) after the residual add; BF16 out + residual out; no quant. Not the fused-allreduce variant: `allreduce_norm_fusion_enabled` needs TP world > 1 (`qwen3_5.py:143-160`, `:619`); the norm has no quant config (`qwen3_5.py:568-572`) | `aiter::fused_qk_rmsnorm_group_quant_kernel<bf16, DB8, 128,16,8, 1,1,1,1,0,0,0>`, 16384 WGs |
| router gate | `qwen3_next.py:888` -> `Qwen3NextSparseMoeBlock.forward` (`:268-296`), `self.gate(hidden_states)` at `:275`; gate built at `:213-220` as `MergedReplicatedLinear(2048, [256, 1], quant_config=None, output_row_alignment=16)` | `tgemm.mm(x, weight, None, otype=bf16)` (`linear.py:1794`) on a weight zero-padded from 257 to 272 rows (`linear.py:1603-1604`, `:1626-1651`); output sliced back to 257 (`:1928-1930`), then `[:, :256]` (`qwen3_next.py:277`) | `_gemm_a16w16_gfx1250_bandwidth_bound_kernel_BLOCK_M_128_BLOCK_N_128_BLOCK_K_64_NUM_BUFFERS_4_LAYOUT_TN_...`, 384 WGs (**missed by one XCC**) |
| MoE entry | `qwen3_next.py:280-282` -> `FusedMoE.forward` (`atom/model_ops/moe.py:6150-6168`) -> `moe_forward` (`:3828-3835`) -> `forward_impl` (`:6461`) -> DP world > 1 -> `forward_impl_graph` (`:6478-6484`, `:6368`) | — | — |
| top-k | `moe.py:6389-6393` `_route` (`:6257-6274`; no `fused_route` for Qwen) -> `Mxfp4MoEMethod.select_experts` (`:2281-2308`; HERD off under DP attention, `:1605-1617`, `:1708-1716`) -> `_select_logical` (`:573-597`) -> `FusedMoE.select_experts` (`:6021`), `num_valid_rows` at `:6053`, `fused_topk` at `:6074` -> `rocm_aiter_topk_softmax` (`atom/model_ops/topK.py:542-559`) -> impl (`:300-363`) -> aiter `topk_softmax(...)` (`:351-360`); the Triton top-k is not taken on gfx1250 (`:243-297`: no gfx1250 entry) | softmax top-8 of 256, renormalized; shared expert not fused (BF16 shared vs MXFP4 routed, `topK.py:24-93`, `moe.py:4021-4031`), so scoring func `""` | `vllm::moe::topkGatingSoftmax<bf16, 16, 256, 8, 32, true, 0, SharedExpertScoringFunc 0>`, 1024 WGs of 32x8 |
| DP gather | `moe.py:6384` (`gathers_dp_rows`, `:4986-4996`) -> `pack_routed_rows` (`atom/model_ops/fused_moe/routed_rows.py:43-56`; wire None, so BF16 rows: `moe.py:622-628`, `:1743-1751`) -> `tbo_on_comm(gather)` (`:6421`; no TBO: a plain call) -> `dp_gather_routed_rows` (`:524-565`) -> `gather_rows` (`atom/distributed/comm_utils.py:8-15`) -> `all_gatherv` (`moe.py:513-517`) -> `get_dp_group().device_communicator.all_gatherv([h, w, ids], dim=0, sizes=[16384]*4)` | grouped all-gather with per-rank sizes, DP group of 4 | `ncclDevKernel_Generic_32(ncclDevKernelArgsStorage<5120>)`, 256 WGs (**never starts**) |
| after (not in the UT) | experts `expert_pass` (`moe.py:6425`), `reduce_scatterv` (`:6437-6444`), shared expert (`qwen3_next.py:283-289`) | | FillFunctor<int>, moe_route_lds, ..., moe_gather_reduce, 2 x NCCL, shared-expert GEMMs |

Why all-gather and not all-to-all: `use_ep` needs `--enable-expert-parallel`
(`moe.py:355`), so `exchanges_tokens` is False and no all-to-all backend is
selected (`:276-311`); `ATOM_DISABLE_MORI_EP=1` would also turn MoRI off (`:303`).
The MoE is then TP over the flattened DP x TP ranks: tp_size 4, tp_rank = dp_rank
(`:330-336`, `:376-377`, `:406-419`).

## Shapes at the warmup forward (one rank)

| Tensor | Shape | Dtype | Source |
|---|---|---|---|
| tokens a rank | 16384 | — | `warmup_max_tokens` = `max_num_batched_tokens` 16384, not divided under DP attention (`model_runner.py:1723-1731`); `num_seqs` = max(min(16384 // 262144, 20), 1) = 1, `seq_len` = 16384 (`:1741-1757`); the server log says the same |
| norm input / residual / outputs | (16384, 2048) | bf16 | `hidden_size` 2048 |
| router gate weight | (272, 2048) | bf16 | 256 `num_experts` + 1 shared-expert-gate row = 257 (`qwen3_next.py:213-220`; `n_shared_experts = 1` set at `qwen3_5.py:710`, `:984-985`), padded to a multiple of 16 = 272 (`linear.py:1639`); BF16 because `quant_config=None` (`linear.py:916-922`) and the checkpoint excludes `mlp.gate` |
| router GEMM | M 16384, N 272, K 2048 -> (16384, 272) | bf16 out | above; output viewed as (16384, 257), then (16384, 256) with row stride 272 |
| router_logits into top-k | (16384, 256), stride (272, 1) | bf16 | `qwen3_next.py:277` |
| topk_weights / topk_ids | (16384, 8) | fp32 / int32 | `num_experts_per_tok` 8; `topK.py:318-319` |
| num_valid_rows | (1,) = [16384] | int32 | `pass_scheduled_tokens_gpu` (`forward_context.py:1054-1064`) -> `batch_info.gpu[1:2]` (`model_runner.py:359-361`, `:3319`) |
| all-gather send, per rank | 64 MiB + 512 KiB + 512 KiB | bf16 / fp32 / int32 | 16384 x 2048 x 2 B; 16384 x 8 x 4 B (x 2) |
| all-gather output, per rank | (65536, 2048), (65536, 8), (65536, 8) | same | 4 x 16384 rows |
| `--with-pre`: qkvz, z | (16384, 12288), z = last 4096 columns viewed (16384, 32, 128) | bf16 | key_dim 16 x 128 = 2048, value_dim 32 x 128 = 4096, qkvz = 2 x 2048 + 2 x 4096 (`qwen3_5.py:459`, `:462`); qkvz and ba unmerged, as the ring shows two GEMMs |
| `--with-pre`: out_proj | M 16384, N 2048, K 4096 | bf16 | `value_dim` 4096 at TP 1; `out_proj` excluded from quant |

Both stalled layers (21st and 30th MoE layer = layer index 20 and 29) are
`linear_attention` (GDN) layers in `layer_types`, which is why the ops before the
norm are the gated norm and `out_proj`.

## Packet check

Measured grids are from `hang_s5_ring_hist.txt` (first `grid` field, workgroups
in x; slot numbers from that file). Derived grids use the tile rule
ceil(M / BLOCK_M) x ceil(N / BLOCK_N), with M = 16384 and N from the code.

| Slot (s5) | Kernel | N (source) | BLOCK_M x BLOCK_N | Derived WGs | Measured WGs |
|---|---|---|---|---|---|
| 2368 | in_proj_qkvz, compute_bound | 12288 (qkvz above) | 256 x 256 | 64 x 48 = 3072 | 3072 |
| 2369 | in_proj_ba, bandwidth_bound | 64 (32 heads x 2) | 128 x 128 | 128 x 1 = 128 | 128 |
| 2382 | **router gate**, bandwidth_bound | 272 (257 padded) | 128 x 128 | 128 x 3 = 384 | 384 |
| 2361 | shared expert gate_up, compute_bound | 1024 (2 x 512) | 128 x 256 | 128 x 4 = 512 | 512 |
| 2363 | shared expert down, compute_bound | 2048 | 256 x 256 | 64 x 8 = 512 | 512 |

Two other kernels give M = 16384 by their own grid rules:

| Kernel | Grid rule | Derived | Measured |
|---|---|---|---|
| `fused_qk_rmsnorm_group_quant` | one row per WG (guess), 2048 / 128 threads = 16 values a thread | 16384 | 16384 WGs of 128 |
| `topkGatingSoftmax<bf16,16,256,8,32,...>` | vLLM launcher (guess: aiter's copy is the same): 256 experts / 16 values a thread = 16 threads a row; wave 32 -> 2 rows a wave; 8 waves -> 16 rows a CTA; block (32, 8) | 16384 / 16 = 1024 | 1024 WGs of 32x8 |

These checks rest on grid models, not on aiter source; they are consistent with
each other but are not independent proof of the model. N = 257 would also give
3 N-tiles, so the grid alone does not show the padding; the code does.

## Guesses and open questions

1. **Guess:** the a16w16 grid is one WG per BLOCK_M x BLOCK_N output tile (no
   split-K, not persistent). Inferred from the five GEMMs above; to confirm,
   read aiter's gfx1250 `gemm_a16w16` (ATOM imports
   `aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16`,
   `atom/model_ops/mla_fused/fused_kup_qpe.py:463`) and `tgemm`'s dispatch.
2. **Open:** why `tgemm.mm` picks the bandwidth_bound 128x128x64 config for
   (16384, 272, 2048) — a tuned-table row or a gfx1250 heuristic; not visible
   from ATOM. The UT calls `tgemm.mm` with the same shapes, so it should pick the
   same kernel; the first short run has to confirm it.
3. **Open:** LDS 147424 B of the gate kernel is not derived. 4 buffers x (128x64 +
   128x64) bf16 = 131072 B; the other 16352 B are presumably shared-memory
   padding.
4. **Guess:** aiter's `device_communicator.all_gatherv` on a list is vLLM's: one
   NCCL group of `ncclBroadcast` per (tensor, root), 3 x 4 = 12 ops, one
   `ncclDevKernel_Generic` launch. ATOM's own comment
   (`comm_utils.py:9-11`) says aiter's grouped `all_gatherv` "copies bytes
   whatever the dtype". The ring shows one NCCL kernel right after top-k, which
   fits. The UT calls the same method, so the guess matters only for the reading.
5. **Guess:** the warmup takes the eager branch of `dp_gather_routed_rows`
   (`running_tokens_are_unified` False); both branches call `all_gatherv` with
   [16384] x 4 here, so the kernels are the same.
6. **Guess:** `num_valid_rows` is set in the dummy forward as in a real one
   (`model_runner.py:3319` builds every forward's context); if it were None
   the top-k launch would get no count. The UT passes the tensor.
7. **Unknown:** the meaning of the norm kernel's template flags
   (`DB8`, `1,1,1,1,0,0,0`). Both norms of a GDN layer launch the same
   instantiation in the ring (slots 2367 and 2381), and both are the no-quant
   call with a residual.
8. **Not modelled:** in s5 a non-kernel packet sits between `out_proj` and the
   norm of the stalled layer (slot 2380); in s7 there is none (slots 2404 ->
   2405). The UT adds one HIP event packet every `--sync-every` iterations.
9. **Not in the UT:** the 20+ earlier layers, the GDN input GEMMs, the MXFP4
   experts and their FlyDSL kernels, the two NCCL kernels of the
   reduce-scatter, the shared expert, model load and its memory layout, and the
   server's process and queue history. The UT replays only the four
   (`--with-pre`: fourteen) kernel packets nearest the stall, in steady state, with
   cached memory after the first iteration (the server ran with `HSA_XNACK=1`
   `HSA_USE_SVM=1`). If it does not hang, the next step is to add the MoE
   expert and reduce-scatter packets, or to replay a whole layer.
10. **Limit of the HANG report:** the main thread polls events and prints `HANG`
    itself. A watchdog thread reports a main thread blocked elsewhere (the gloo
    stop vote), but it cannot run while the main thread holds the GIL inside a
    blocking kernel launch; `--sync-every` keeps the run-ahead to two groups so
    the queue should not fill.
11. **ATOM imports outside a server:** `gemma_rms_norm` and
    `rocm_aiter_topk_softmax` need no current ATOM config on gfx1250 (the
    Triton top-k gate returns before `get_current_atom_config`, `topK.py:280-284`);
    importing `atom.model_ops.layernorm` / `topK` / `atom.distributed.pp_comm`
    outside a server has not been tried.
