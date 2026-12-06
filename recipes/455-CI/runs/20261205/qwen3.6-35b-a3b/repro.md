# Qwen3.6-35B-A3B: `--block-size 128` gives garbage output on ATOM main; without it the recipe's server hangs in warmup (455-CI 2026-12-05)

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
