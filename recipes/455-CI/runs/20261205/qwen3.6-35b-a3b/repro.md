# Qwen3.6-35B-A3B: `--block-size 128` without unified attention gives garbage on ATOM main; DP4 at the default block size works (455-CI 2026-12-05, follow-up 2026-12-07)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261205` (digest `sha256:fe8e84f5c6919227a64b24c94e0bd0a685516e90546777fa1ad4f73543e4a36e`), ROCm 10.2; ATOM `main@533f817ed`, aiter `main@e161aeea8`
- For the recipe's FP8 KV decode: ROCm/aiter#9220's `aiter/ops/flydsl/kernels/pa_decode/op_gemm.py` mounted (FlyDSL 0.5.5 attribute syntax)
- Last good: none on main; this is the model's first run. The recipe comes from the Qwen3.6 MLPerf image `rocm/fw-bringup-mlperf:gfx1250-atom-qwen-20261121` (branch code) via ROCm/ATOM#4193 and #4208
- Machine: one MI455X node, 4 GPUs (e15-06 and e15-07)
- Weights, two builds:
  - A: `Qwen3.6-35B-A3B-MXFP4` on e15-07 (`hf download`, HF commit `95a723d0`), the CI run's weights
  - B: `Qwen3.6-35B-A3B-BF16-MXFP4`, the MLPerf submission's checkpoint (Quark 0.12.post1 MXFP4 of `Qwen/Qwen3.6-35B-A3B@995ad96e`, routed experts only; its `QUANTIZATION.md` has the provenance)

## Steps
1. Start the test container with the ROCm 10.2 base's venv on `PATH` (and the #9220 file mounted read-only for FP8 KV).
2. Start the server with the 455-CI recipe's Qwen3.6 command (455-CI `d0e2d07a`), as run: [server_cmd_fix9220.sh](server_cmd_fix9220.sh).
3. Send one completion:
   ```bash
   curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
     -d '{"model":"/models/Qwen3.6-35B-A3B-MXFP4","prompt":"Question: What is 12 plus 30?\nAnswer:","max_tokens":40,"temperature":0}'
   ```

## Expected vs actual
- Expected: a sensible answer; GSM8K near 0.86 / 0.95 (TP1 below).
- Actual: the text is `" !!!!!!!!…"`; GSM8K 0.0015 / 0.0000.

## What we checked
GSM8K, 3-shot `local-completions`, flexible-extract / strict-match, one run each:

| Weights | Server | KV cache | `max_gen_toks` | GSM8K |
|---|---|---|---|---|
| A | recipe (`-tp 4 --enable-dp-attention`, MTP 3, block 128) | fp8 + #9220 | 256 | 0.0015 / 0.0000 |
| A | recipe | bf16 | 256 | 0.0129 / 0.0000 |
| B | recipe | fp8 + #9220 | 256 | 0.0015 / 0.0000 |
| B | recipe without `--enable-dp-attention` (TP4) | fp8 + #9220 | 256 | 0.0023 / 0.0000 |
| A | recipe without `AITER_CUSTOM_AR_MAX_SIZE=0` | fp8 + #9220 | 2048 | 0.0030 / 0.0000 |
| A | recipe flags, no recipe variables except `ATOM_PA_FLYDSL=1` | fp8 + #9220 | 2048 | 0.0023 / 0.0008 |
| B | plain TP4 + MTP 3 | bf16 | 2048 | **0.8666 / 0.9416** |
| B | plain TP4 (no recipe variables, no MTP; `--max-model-len 32768 --max-num-seqs 64`) | bf16 | 2048 | **0.8529 / 0.9340** |
| A | TP1, MTP 3 (the 2026-12-02 Qwen3.5 command) | bf16 | 256 | 0.4981 / 0.4610 |
| A | TP1, no MTP | bf16 | 256 | 0.5474 / 0.4966 |
| B | TP1, no MTP | bf16 | 256 | 0.6270 / 0.5967 |
| B | TP1, no MTP | bf16 | 2048 | **0.8620 / 0.9469** |
| Qwen3.5-35B-A3B | TP1, MTP 3 | bf16 | 256 | 0.8711 / 0.8620 (2026-12-02: 0.8726) |
| Qwen3.5-35B-A3B | plain TP4, no MTP | bf16 | 2048 | 0.9189 / 0.9196 |

- TP1 is correct. Its low scores at the default 256 tokens are truncation: Qwen3.6 writes an empty `<think></think>` and a longer chain than Qwen3.5, and one of four probe answers ended exactly at token 256. The recipe's GSM8K now sets `max_gen_toks=2048`.
- Plain TP4 is correct too, so ATOM main serves Qwen3.6 on 4 GPUs. The recipe's command is what breaks it: garbage for both weight builds, both KV dtypes, with or without DP attention, with or without aiter's custom all-reduce, and with none of the recipe's environment variables. So the cause is in its flags (MTP 3, `--block-size 128`, `--level 0`, the capture sizes, the batch and chunk sizes, `--max-model-len 262144`). Plain TP4 with MTP 3 is correct (0.8666 / 0.9416), so MTP is not it either.
- Follow-up on 2026-12-06 (e15-06, weights B, bf16 KV, `max_gen_toks=2048`): one recipe flag at a time on plain TP4 + MTP 3:

  | Added flag | GSM8K |
  |---|---|
  | none | 0.8666 / 0.9416 |
  | `--attn-prefill-chunk-size 16384` | 0.8643 / 0.9416 |
  | `--max-num-batched-tokens 16384` | 0.8719 / 0.9287 |
  | `--max-model-len 262144 --max-num-seqs 20` | 0.8704 / 0.9378 |
  | `--cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,20]" --max-num-seqs 20` | 0.8628 / 0.9348 |
  | `--level 0` | 0.8544 / 0.9287 |
  | **`--block-size 128`** | **0.0121 / 0.0015** |

  So `--block-size 128` alone breaks the output. The likely mechanism is the one in ROCm/ATOM#2842 (open, 446 commits behind main, conflicts in 10 engine files): GDN PAGE checkpoint images share block ids with KV, released units keep the image bytes, and masked lanes of paged attention read them (block 0 above all) as fp8 K/V, about 1 byte in 128 a NaN. ROCm/aiter#7836 (bound the 2D gathered page ids, open) alone does not fix it: the full recipe with #7836 and #9220 mounted still gives 0.0023 / 0.0008.
- The full recipe without `--block-size 128` (DP4, fp8 KV + #9220, all its variables) did not start: warmup hung for 25 minutes (all four GPUs at 100%, VRAM 9%, memory activity 0, the DP workers spinning at about 88% CPU, no dmesg errors), snapshot in `hang_snapshot.txt` of that run on e15-06 (not in the repo). `docker stop` freed the GPUs cleanly.
- Next: find which recipe setting hangs warmup at the default block size (DP attention, fp8 FlyDSL decode, or a variable), and get ROCm/ATOM#2842 (or an equivalent fix) onto main so `--block-size 128` works.
- The original MLPerf image (`rocm/fw-bringup-mlperf:gfx1250-atom-qwen-20261121`, its official c64 environment and `serve_ep.sh dp`, weights A) gives GSM8K 0.276 / 0.298 with `max_gen_toks=2048`, finishing 1319 questions in 36 s. Its own check is the inline workflow accuracy of the agentic run (gate 0.5586), so it is no GSM8K reference either.
- At TP4, `--max-model-len 262144` with the default `--max-num-seqs` fails at startup: the per-request state cache (3.93 GB for 512 slots) exceeds the KV budget at `--gpu-memory-utilization 0.90`. The plain TP4 run uses `--max-model-len 32768 --max-num-seqs 64`.

## Follow-up 2026-12-07

What changed in the conclusions above:
- The ROCm/ATOM#2842 mechanism is not confirmed; the cause of the block-128 garbage is still unknown.
- The 0.276 / 0.298 of the original image is not a reference: that check called `serve_ep.sh` directly, so it ran without MTP (`SPEC=3` is set by `run_ep.sh`) and without the c64 point's settings.
- The warmup hang is intermittent, not caused by the default block size.

### What the original recipe runs
Dry run of the image's whole c64 chain (`official_point.sh 64` → `run_point.sh` → `run_ep.sh` → `serve_ep.sh dp`) without GPU, stopped where `serve_ep.sh` writes `server_cmd.txt` / `server_env.txt`: the command matches the 455-CI recipe except `--kv_cache_dtype fp8_k4v4pt` and `--block-size 128`, and `serve_ep.sh` sets `ATOM_USE_UNIFIED_ATTN=1`. The 455-CI recipe had that switch on 2026-12-04 and dropped it on 2026-12-05 (`d0e2d07a`): main's FP8 KV has per-token scales, which `unified_attention` cannot carry, so with FP8 KV decode must run on FlyDSL paged attention. Of the 130 variables, the others that main reads and the recipe does not set are EP-only (`ATOM_MORI_V2`, `MEGA_DISPATCH_WIRE`, `ATOM_MEGA_STAGE1_FUSED`; the c64 point does not use EP) or the image's own platform settings.

### Three separate problems
1. **`--block-size 128` without `ATOM_USE_UNIFIED_ATTN`: garbage.** The attention kernels then use 16-token pages, so each 128-token block is split into 8 pages; that path is wrong for this model. It reproduces at TP1, without MTP and without prefix caching. Cause not found. The original recipe does not take this path.
2. **DP4 + `--block-size 128` + `ATOM_USE_UNIFIED_ATTN=1` (bf16 KV): GPU memory fault.** An idle DP rank's dummy step calls `unified_attention` with zero sequences; the gfx1250 split-rebalance reduce computes the sequence index as −1 and reads `seqused_k[-1]` (fault address `0xfffffffff000`, kernel `reduce_segments_split_rebalance_gluon`). Fix: [ROCm/ATOM#4275](https://github.com/ROCm/ATOM/pull/4275) (skip the call on an idle rank; merged 2026-12-08). [ROCm/aiter#9359](https://github.com/ROCm/aiter/pull/9359) (return early with no sequence) was closed: the fix stays in the caller, as [ROCm/ATOM#4025](https://github.com/ROCm/ATOM/pull/4025) did for the LM head and the sampler. With #4275: GSM8K 0.8696 / 0.9401.
3. **DP4 startup sometimes hangs in warmup** (2026-12-05 e15-06, 2026-12-07 e15-07). All ranks wait in `warmup_model` → `_wait_for_pending_copies` → `Event.synchronize`; three ranks run `ncclDevKernel_Generic_32`, the fourth has no active dispatch and its main queue stops at an AMD vendor-specific packet (header `0x1500`) before its NCCL launch. With ROCm/ATOM#3191's DP capture barrier ported, 8 cold starts on e15-07 did not hang, which does not show that it helps. Restart when it happens.

### GSM8K (`max_gen_toks=2048`, weights B, e15-07)

| Server | KV | GSM8K |
|---|---|---|
| DP4, default block (the 455-CI recipe since 2026-12-07) | fp8 + ROCm/aiter#9220 | 0.8840 / 0.9431 |
| the same + ROCm/ATOM#3191 ported | fp8 + ROCm/aiter#9220 | 0.8582 / 0.9363 |
| DP4, `--block-size 128`, `ATOM_USE_UNIFIED_ATTN=1` + ROCm/ATOM#4275 | bf16 | 0.8696 / 0.9401 |

### Next
- Once the CI image has ROCm/ATOM#4275 (merged 2026-12-08), decide whether 455-CI goes to block 128 with `ATOM_USE_UNIFIED_ATTN=1` (bf16 KV on main) or stays at the default block with FP8 KV.
- Problem 1: compare a TP1 layer dump at block 16 and block 128.
- Problem 3: if it recurs, take the same snapshot and report it to the ROCm runtime.
- Tracked in [wuhuikx/LLM-Booster#909](https://github.com/wuhuikx/LLM-Booster/issues/909).
