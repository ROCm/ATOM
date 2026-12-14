# MI455X reference results and recipes for 8 models (455-CI, 2026-12-12)

This file gives the latest accuracy and performance that the 455-CI validation measured on MI455X (gfx1250), and the exact commands behind them, so that a newer ROCm stack can be run the same way and compared. All numbers are from the 2026-12-12 session unless a row says otherwise. Raw results: [`recipes/455-CI/runs/20261212/`](https://github.com/ROCm/ATOM/tree/455-CI/recipes/455-CI/runs/20261212) and the [session report](https://github.com/ROCm/ATOM/blob/455-CI/recipes/result/20261212-result.md) on the `455-CI` branch of ROCm/ATOM.

## 1. Results

### 1.1 GSM8K accuracy

Measured, 1319 questions. The few-shot count and the endpoint differ by model; the commands are in §5. Run-to-run differences within ±0.02 are usually noise.

| Model | Server | GSM8K flexible-extract | GSM8K strict-match | Few-shot | lm_eval endpoint |
|---|---|---|---|---|---|
| Kimi-K3 | TP8 + DCP8, 2 trays | 0.9666 | 0.9674 | 5 | chat |
| GLM-5.2 | TP4 | 0.9682 | 0.9689 | 5 | chat |
| MiniMax-M3 | TP4 + EAGLE3 | 0.9507 | 0.9386 | 5 (multi-turn) | chat |
| DeepSeek R1 | DP4 attention + EP4 | 0.9553 | 0.9560 | 3 | completions |
| DeepSeek-V4.1-Flash | TP4 (c4 server) ¹ | 0.9727 | 0.9735 | 5 (InferenceX task) | chat |
| DeepSeek-V4.1-Flash | DEP4 (c64 server) | 0.9750 | 0.9757 | 5 (InferenceX task) | chat |
| DeepSeek-V4-Pro | DP4 attention + EP4 | 0.9507 | 0.9515 | 3 | completions |
| Qwen-3.8 Flash | TP1 + MTP | 0.9780 | 0.9780 | 5 (custom task) | chat |
| Qwen3.6-35B-A3B | DP4 attention + MoE TP4 + MTP | 0.8741 | 0.9447 | 3 | completions |

¹ With `ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0` (see §5.5), same image, same day.

### 1.2 Performance, MLPerf Endpoint (agentic) models

Measured; one 10-minute run per point. tok/s/GPU is the client's `system_tps` divided by the GPU count; interactivity is the client's `e2e_avg_interactivity`.

| Model | GPUs | Parallel | Concurrency | tok/s/GPU | E2E interactivity (tok/s/user) |
|---|---|---|---|---|---|
| Kimi-K3 (no DSpark) | 8 | TP8 + DCP8 | 4 | 15.26 | 48.35 |
| Kimi-K3 (no DSpark) | 8 | TP8 + DCP8 | 64 | 45.17 | 6.49 |
| DeepSeek R1 | 4 | DP4 attention + EP4 | 4 | 11.24 | 18.25 |
| DeepSeek R1 | 4 | DP4 attention + EP4 | 64 | 90.63 | 8.01 |
| DeepSeek-V4.1-Flash ¹ | 4 | TP4 | 4 | 221.13 | 535.11 |
| DeepSeek-V4.1-Flash | 4 | DEP4 | 64 | 1650.79 | 184.17 |
| Qwen3.6-35B-A3B ² | 4 | DP4 attention + MoE TP4 | 4 | 94.88 | 185.48 |
| Qwen3.6-35B-A3B ² | 4 | DP4 attention + MoE TP4 | 64 | 1142.10 | 105.00 |

¹ With `ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0`, 884.53 tok/s ÷ 4, 1137 of 1137 samples succeeded. ² Retested on 2026-12-13 with the same image and the `Qwen3.6-35B-A3B-BF16-MXFP4` weights (§5.8).

### 1.3 Performance, 8K/1K models

Measured; ATOM `benchmark_serving`, random data, input 8192 / output 1024 (`--random-range-ratio 0.8`, `--ignore-eos`), 10 × concurrency requests. tok/s/GPU is `total_token_throughput` (input + output tokens) divided by the GPU count.

| Model | GPUs | Parallel | Concurrency | tok/s/GPU | ITL p50 (ms) | TPOT mean (ms) |
|---|---|---|---|---|---|---|
| GLM-5.2 | 4 | TP4 | 4 | 524.68 | 14.82 | 16.17 |
| GLM-5.2 | 4 | TP4 | 64 | 3182.52 | 18.13 | 43.19 |
| MiniMax-M3 | 4 | TP4 + EAGLE3 | 4 | 3126.80 | 5.71 | 2.39 |
| MiniMax-M3 | 4 | TP4 + EAGLE3 | 64 | 14292.54 | 10.74 | 9.35 |
| DeepSeek-V4-Pro | 4 | DP4 attention + EP4 | 4 | 265.94 | 31.39 | 31.89 |
| DeepSeek-V4-Pro | 4 | DP4 attention + EP4 | 64 | 7125.53 | 13.50 | 17.66 |
| Qwen-3.8 Flash ³ | 1 | TP1 + MTP | 4 | 8353.03 | 7.16 | 3.69 |
| Qwen-3.8 Flash ³ | 1 | TP1 + MTP | 64 | 36828.39 | 16.09 | 14.74 |

³ MTP acceptance length forced to 2.32 (`--spec-decode-acceptance-length 2.32`, §5.7); not the real acceptance.

MiniMax-M3 EAGLE3 acceptance in these runs (accepted ÷ draft tokens, `/debug/mtp_stats` read before and after each concurrency): c4 55.4% (27753 / 50139), c64 64.4% (460677 / 715392).

## 2. Reference environment

| Item | Value |
|---|---|
| GPU | AMD Instinct MI455X, gfx1250, B0 silicon (`rocminfo` ASIC Revision 1); one tray = 1 CPU + 4 GPUs |
| Server image | `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212`, digest `sha256:14c3ce345acccccfad9a3e35f3d84d52381b28c2c4fd4d34c718aab5d2f9f66c` |
| ROCm in the image | 10.2.0 (`/opt/rocm/.info/version`) |
| Python packages (`/root/venv/atom-venv-gfx1250`) | torch 2.14.0+rocm10.2.0, triton 3.9.0+amd.rocm10.2.0.git24d5394c, flydsl 0.5.5 |
| ATOM | `main@51ba0aa843fabcfb204399364df9e28a8a39cc6a` (2026-12-12), installed editable at `/app/ATOM` |
| aiter | `main@6bc089a6bc1a029db3e294f96d0f35e1308fe637` (2026-12-12), installed editable at `/app/aiter` |
| GSM8K and 8K/1K client image | `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261121` (lm_eval and ATOM `benchmark_serving` run in a second container from this image) |
| MLPerf Endpoint client | [`mlcommons/endpoints`](https://github.com/mlcommons/endpoints) @ `4b385eb`, unmodified, installed on the host (§4.2) |
| amdgpu driver mode | mtype −1, noretry 1, GPU recovery 0, halt on hang 1 (recorded on both trays of the Kimi-K3 pair) |
| Host settings | Kimi-K3: `kernel.numa_balancing = 0`. DeepSeek-V4.1-Flash DEP4: `echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit` (reset by a reboot) |

The image's entrypoint activates `/root/venv/atom-venv-gfx1250`. Processes started with `docker exec` do not run the entrypoint; activate the venv first (`source /root/venv/atom-venv-gfx1250/bin/activate`) or pass its `bin` in `PATH`.

## 3. Comparing a new stack with these numbers

- **Same commands, same client.** Use the commands of §4 and §5 unchanged, the same weights revision and the same client commit. The MLPerf Endpoint client counts output tokens its own way per model (for DeepSeek R1 it counts the answer only, not the reasoning), so numbers from another client are not comparable.
- **8K/1K noise.** Throughput varies 1–2% run to run on the same image and tray.
- **MLPerf Endpoint noise is larger.** The bench samples at temperature 1.0 without a seed, so output lengths differ run to run, and shorter outputs lower tok/s/GPU at unchanged speed. On 2026-12-13 the same image re-run gave Kimi-K3 c64 decode TPOT p50 (over every generated token) 110.4 ms against 103.9 ms on 12-12 (6%). Before reading a difference as a regression, compare `OSL per-turn mean` in each run's `report.txt`; if the throughput moves with it, confirm with a fixed-load A/B (both stacks, random prompts with a fixed output length and `--ignore-eos`, compare ITL p50 and TTFT).
- **c4 vs c64.** A c4 Endpoint run completes far fewer turns in 10 minutes (141 for DeepSeek R1, 172 for Kimi-K3, 1137 for DeepSeek-V4.1-Flash on 12-12) than c64, so it is noisier.
- **MiniMax-M3 acceptance.** Compare the c64 acceptance or the acceptance during GSM8K, not c4: c4 is 40 greedy synthetic prompts, and a 1-ulp numeric change can move it by more than 15 points (2026-12-13: seed 0 gave 56% vs 74% between two builds whose seeds 0–7 pooled were 65.5% vs 66.0%). c64 varied by 2 points between two runs of one build.
- **Known gaps in these numbers.**
  - DeepSeek-V4.1-Flash DEP4 c64 (1650.79) is still below its level before ROCm/aiter#8809. ROCm/ATOM#4207 (not merged) restored it on the 20261205 image: 2362.92 vs 1663.24 tok/s/GPU (+42.1%). Compare against 1650.79 unless the new stack includes such a fix.
  - Kimi-K3 runs without DSpark speculative decoding (it needs ROCm/ATOM#2760 and ROCm/aiter#7912, #7913 on gfx1250), so its numbers are not MLPerf submission points.
  - Qwen-3.8 Flash performance uses a forced MTP acceptance length of 2.32.

## 4. Common setup and benchmark commands

### 4.1 Test container

```bash
docker run -d --name ci455-<model> --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined -v <model directory>:/models/<model name>:ro -v <result directory>:/results \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212      # entrypoint activates the venv, then sleep infinity
docker exec ci455-<model> rm -rf /root/.cache/atom        # clear ATOM's compile cache before each server start
```

All server commands below run inside this container with `AITER_LOG_LEVEL=WARNING`. Each model uses one server for both concurrencies, except DeepSeek-V4.1-Flash (TP4 for c4, DEP4 for c64) and Qwen-3.8 Flash (one server for GSM8K, another for performance). GSM8K runs before the benchmarks on the same server. Check readiness with `curl -sf http://127.0.0.1:<PORT>/v1/models`.

### 4.2 MLPerf Endpoint benchmark (Kimi-K3, DeepSeek R1, DeepSeek-V4.1-Flash, Qwen3.6-35B-A3B)

Install the client once per host (no GPU needed); the dataset is checked by SHA-256:

```bash
CLIENT=<host directory>
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
git clone -q https://github.com/mlcommons/endpoints.git $CLIENT/endpoints
git -C $CLIENT/endpoints checkout -q --detach 4b385eb
(cd $CLIENT/endpoints && UV_FROZEN=1 uv sync --frozen)
mkdir -p $CLIENT/data
curl -fsSL -o $CLIENT/data/mlperf_agentic_inference_dataset.jsonl \
  https://endpoints.mlcommons-storage.org/mlperf_agentic_inference_dataset/mlperf_agentic_inference_dataset.jsonl
echo "1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae  $CLIENT/data/mlperf_agentic_inference_dataset.jsonl" | sha256sum -c -
```

Each concurrency `CONC` gets a warmup (another seed; 2 × CONC trajectories below concurrency 16, else CONC; stops when the first user completes) and then a 10-minute measured run (613 trajectories, requests issued for 600 s, 4-hour cap). Set `SERVED_NAME` (the model name in requests), `TOKENIZER` (the model directory on the host), `SERVER` (`host:port`), `CLIENT`, `CONC` and `RESULT_DIR`, per model in §5:

```bash
point_yaml() {   # point_yaml <name> <concurrency> <trajectories> <warmup|run> <report_dir>
  cat << YAML
name: "$1"
version: "1.0"
type: "online"
model_params:
  name: "$SERVED_NAME"
  tokenizer_name: "$TOKENIZER"
  temperature: 1.0
  top_p: 1.0
  max_new_tokens: 8192
  streaming: "on"
datasets:
  - name: agentic_combined
    type: performance
    path: $CLIENT/data/mlperf_agentic_inference_dataset.jsonl
    accuracy_config:
      eval_method: agentic_inference_inline
      num_repeats: 1
    agentic_inference:
      turn_timeout_s: 86400.0
      enable_salt: true
      inject_tool_delay: true
      num_trajectories_to_issue: $3
      stop_issuing_on_first_user_complete: true
settings:
  runtime:
YAML
  if [ "$4" = warmup ]; then
    printf '    scheduler_random_seed: 1\n    dataloader_random_seed: 2\n'
  else
    printf '    max_issue_duration_ms: 600000\n'
  fi
  cat << YAML
  timeouts:
    run_timeout_s: 14400
  load_pattern:
    type: agentic_inference
    target_concurrency: $2
  client:
    warmup_connections: 0
    max_idle_time: 0.5
endpoint_config:
  endpoints: ["http://$SERVER"]
  api_type: openai
report_dir: $5
YAML
}
run_point() { (ulimit -n 524288 && cd $CLIENT/endpoints && UV_FROZEN=1 uv run inference-endpoint benchmark from-config --config "$1" --mode perf); }

mkdir -p $RESULT_DIR
NW=$(( CONC < 16 ? 2 * CONC : CONC ))
point_yaml warmup-c$CONC $CONC $NW warmup $RESULT_DIR/warmup > $RESULT_DIR/warmup.yaml
point_yaml run-c$CONC $CONC 613 run $RESULT_DIR/report > $RESULT_DIR/run.yaml
run_point $RESULT_DIR/warmup.yaml > $RESULT_DIR/warmup.log 2>&1
run_point $RESULT_DIR/run.yaml > $RESULT_DIR/bench.log 2>&1
```

Results: `$RESULT_DIR/report/performance/result_summary.json` (`system_tps`, `e2e_avg_interactivity`) and `$RESULT_DIR/report/report.txt` (also `OSL per-turn mean`, failed samples).

### 4.3 8K/1K benchmark (GLM-5.2, MiniMax-M3, DeepSeek-V4-Pro, Qwen-3.8 Flash)

Runs in the client container (`gfx1250-atom-ci455-20261121`, `--network host`). Set `MODEL_PATH` and `PORT` per model in §5:

```bash
mkdir -p $RESULT_DIR
python3 -m atom.benchmarks.benchmark_serving \
  --model=$MODEL_PATH --backend=vllm --base-url=http://127.0.0.1:$PORT \
  --dataset-name=random --random-input-len=8192 --random-output-len=1024 --random-range-ratio=0.8 \
  --max-concurrency=$CONC --num-prompts=$((CONC * 10)) --num-warmups=$((CONC * 2)) \
  --request-rate=inf --ignore-eos --trust-remote-code \
  --save-result --result-dir=$RESULT_DIR --result-filename=raw.json \
  --percentile-metrics="ttft,tpot,itl,e2el"
```

tok/s/GPU = `total_token_throughput` ÷ GPUs; ITL p50 = `median_itl_ms`; TPOT mean = `mean_tpot_ms`.

### 4.4 GSM8K

lm_eval runs in the client container against the server. `ACC_DIR` is the output directory; `HF_HUB_OFFLINE=0` because the image sets it to 1 and lm_eval downloads `openai/gsm8k`. The reported score is `exact_match,flexible-extract`; `exact_match,strict-match` is recorded too.

## 5. Per-model recipes

### 5.1 Kimi-K3 (2.8T)

- Weights: [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3) @ `f831ab66814297da540d832a5235f8e904f29d06`, at `/models/Kimi-K3` on both trays.
- 8 GPUs on 2 trays in the same UALink vPOD; attention TP8 + DCP8, MoE TP8. One TP group spans both trays: node0 runs TP ranks 0–3 and serves requests, node1 runs ranks 4–7. No DSpark (§3).
- Host, both trays: `echo 0 > /proc/sys/kernel/numa_balancing`.

Server (both trays; `RANK0=0` on node0, `RANK0=4` on node1; start in either order):

```bash
RANK0=0 MASTER=<node0 data-plane IP>
NIC=<data-plane NIC between the trays>
MODEL=/models/Kimi-K3
PORT=8000
export ROCM_HOME=$ROCM_PATH ROCM_SOURCE_DIR=$ROCM_PATH HIP_PATH=$ROCM_PATH
export USE_ROCM=1 MAX_JOBS=16 PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive HF_HUB_OFFLINE=1
export HIP_VISIBLE_DEVICES=0,1,2,3
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export K3_HOME=/opt/k3 K3_ATOM_DIR=/app/ATOM
export ATOM_ENGRAM_MLOCK=1 ATOM_MEGA_MASK_PAD_ROWS=1 ATOM_MLA_QH128_ASM_PAGE_SIZE=64
# architecture
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 GPU_ARCH_LIST=gfx1250 GPU_TARGETS=gfx1250 MORI_GPU_ARCHS=gfx1250
export AITER_RUNTIME_GPU_ARCH=gfx1250 FLYDSL_GPU_ARCH=gfx1250
export HSA_OVERRIDE_GFX_VERSION=12.5.0 ENABLE_CK=0
export MORI_AMD_SMI_PATH=$ROCM_PATH/lib/libamd_smi.so.27
# attention: MLA decode on the FlyDSL PS1 path
export ATOM_USE_TRITON_MLA=0 AITER_MLA_DECODE_PS1_FLYDSL=1 ATOM_USE_TRITON_MLA_SHUFFLE_KV=0 ATOM_USE_UNIFIED_ATTN=1
# MoE
export ATOM_MOE_GU_ITLV=1 ATOM_USE_TRITON_MOE_DECODE=0 AITER_USE_GROUPED_GEMM=1
# GEMM, quantization, rope
export ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=1 ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE=1
export AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
# communication (RCCL only across the trays)
export NCCL_MNNVL_ENABLE=1 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=1 NCCL_GRAPH_REGISTER=0
export NCCL_SOCKET_IFNAME=$NIC GLOO_SOCKET_IFNAME=$NIC MORI_SOCKET_IFNAME=$NIC
export AITER_CUSTOM_AR_USE_SYMM_MEM=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DP_LM_HEAD_MODE=default
# runtime, loading, caches
export HSA_USE_SVM=1 HSA_ENABLE_SDMA=1 HSA_XNACK=0        # HSA_XNACK=0 matches amdgpu noretry=1
export ATOM_LOADER_NUM_THREADS=4
export TRITON_CACHE_DIR=/root/.triton/cache HSA_COREDUMP_PATTERN=/root/.cache/gpucore.%p
export ATOM_PROFILER_TIMEOUT=3600 ROCPROFILER_REGISTER_FORCE_LOAD=0
ONLINE_QUANT='{"global_quant_config": "per_block_fp8", "layer_quant_config": {"*self_attn.kv_b_proj": "ptpc_fp8"}, "exclude_layer": ["*self_attn.[qkv]_conv1d*", "*block_sparse_moe.experts*", "*block_sparse_moe.routed_expert_*"]}'
cd /tmp   # from /app, the image's aiter checkout would shadow the installed aiter package
python3 -m atom.entrypoints.openai_server \
  --model "$MODEL" --served-model-name moonshotai/Kimi-K3 --trust-remote-code --server-port "$PORT" \
  -tp 8 --tensor-parallel-size-local 4 --tensor-parallel-rank "$RANK0" --decode-context-parallel-size 8 \
  --data-parallel-master-ip "$MASTER" --data-parallel-base-port 29700 \
  --kv_cache_dtype fp8 --cudagraph-mode FULL --max-num-seqs 32 --gpu-memory-utilization 0.90 \
  --max-num-batched-tokens 16384 --no-enable_prefix_caching \
  --online_quant_config "$ONLINE_QUANT" --disable-uvicorn-access-log
```

GSM8K (against node0):

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template --tasks gsm8k --num_fewshot 5 \
  --model_args "model=moonshotai/Kimi-K3,tokenizer=/models/Kimi-K3,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=32,timeout=1800,tokenized_requests=False,max_length=16384" \
  --gen_kwargs max_tokens=12288,temperature=0,top_p=1 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.2 with `SERVED_NAME=moonshotai/Kimi-K3`, `TOKENIZER=<Kimi-K3 directory on node0's host>`, `SERVER=<node0 IP>:8000`; client on node0's host.

### 5.2 GLM-5.2

- Weights: [`amd/GLM-5.2-MXFP4`](https://huggingface.co/amd/GLM-5.2-MXFP4) @ `386bd0e4ec821f7b07975701cec3c3b953a5576a`, at `/models/GLM-5.2-MXFP4`.
- 4 GPUs, TP4; FP8 KV cache; non-expert layers quantized online to per-token FP8; no MTP.

```bash
export AITER_QUICK_REDUCE_QUANTIZATION=INT4 AITER_USE_FLYDSL_MOE_SORTING=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_MLA_DECODE_PS1_FLYDSL=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
export ATOM_LOADER_NUM_THREADS=4   # default 16; one tray once hit a machine-wide CPU ProcessorError while loading, not seen at 4
cd /tmp
python3 -m atom.entrypoints.openai_server \
  --model /models/GLM-5.2-MXFP4 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp8 --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config": "ptpc_fp8", "exclude_layer": ["lm_head", "model.embed_tokens", "*.mlp.gate", "*expert*"]}'
```

GSM8K:

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template \
  --model_args "model=/models/GLM-5.2-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,timeout=1800,tokenized_requests=False,max_length=1048576" \
  --tasks gsm8k --gen_kwargs max_tokens=16384,temperature=0,top_p=1 --num_fewshot 5 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.3 with `MODEL_PATH=/models/GLM-5.2-MXFP4`, `PORT=8000`.

### 5.3 MiniMax-M3 (428B)

- Weights: [`amd/MiniMax-M3-MXFP4`](https://huggingface.co/amd/MiniMax-M3-MXFP4) @ `b83d14e3d64bf373a207f3c2a7e9f0b0f1e7fc3a` (AMD Quark MXFP4 of `MiniMaxAI/MiniMax-M3`), at `/models/MiniMax-M3-MXFP4`; EAGLE3 draft [`Inferact/MiniMax-M3-EAGLE3-GQA`](https://huggingface.co/Inferact/MiniMax-M3-EAGLE3-GQA) @ `96692486b5fd38ebf8fd2a5f6bb53427d30819a8`, at `/models/MiniMax-M3-EAGLE3-GQA`. The revisions are the Hugging Face download records of the copies used (downloaded 2026-10-19).
- 4 GPUs, TP4 + EAGLE3 (3 draft tokens, real acceptance); FP8 KV cache; non-MoE layers quantized online to per-token FP8. API port 8890, engine port 8896.

```bash
export NCCL_IB_DISABLE=1 RCCL_IB_DISABLE=1 AITER_QUICK_REDUCE_QUANTIZATION=INT4 ATOM_FORCE_ATTN_TRITON=1
export ATOM_GC_THRESHOLD=20000,50,50 ATOM_PA_FLYDSL=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1 AITER_QUICK_REDUCE_CAST_BF16_TO_FP16=1
export ATOM_MONO_ENABLE=0          # with mono on, a decode step takes hundreds of ms on gfx1250
export ATOM_M3_INDEXER_CP=1        # for concurrency 15 and above
# ATOM's loader calls omp_set_num_threads through the global symbol table; without libgomp preloaded every rank exits while loading
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1
cd /tmp
python3 -u -m atom.entrypoints.openai_server \
  --model /models/MiniMax-M3-MXFP4 --served-model-name /models/MiniMax-M3-MXFP4 \
  --host 0.0.0.0 --port 8896 --server-port 8890 --tensor-parallel-size 4 --trust-remote-code \
  --kv_cache_dtype fp8 --gpu-memory-utilization 0.95 --block-size 128 \
  --max-num-batched-tokens 32768 --attn-prefill-chunk-size 16384 --max-num-seqs 128 \
  --online_quant_config '{"global_quant_config": "ptpc_fp8", "exclude_layer": ["lm_head", "model.embed_tokens", "vision_tower", "multi_modal_projector", "patch_merge_mlp", "*block_sparse_moe"]}' \
  --default-chat-template-kwargs '{"thinking_mode": "enabled"}' \
  --enable-prefix-caching \
  --method eagle3 --draft-model /models/MiniMax-M3-EAGLE3-GQA --num-speculative-tokens 3 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,26,28,30,32,34,36,40,48,56,64]'
```

GSM8K:

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template --fewshot_as_multiturn \
  --model_args "model=/models/MiniMax-M3-MXFP4,base_url=http://127.0.0.1:8890/v1/chat/completions,num_concurrent=32,max_retries=3,max_gen_toks=16384,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 5 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.3 with `MODEL_PATH=/models/MiniMax-M3-MXFP4`, `PORT=8890`. Acceptance for one concurrency: read `curl -s http://127.0.0.1:8890/debug/mtp_stats` before and after it and divide the differences of `total_accepted_tokens` and `total_draft_tokens` (the `acceptance_rate` in the result JSON is cumulative since server start). `server.log` also prints `[MTP Stats Interval]` lines.

### 5.4 DeepSeek R1

- Weights: [`amd/Deepseek-S3_sq_a05_v2_mlperf6_1`](https://huggingface.co/amd/Deepseek-S3_sq_a05_v2_mlperf6_1) @ `1415311f5a898bc5fb0579612edacf4d4eb75bed` (Quark MXFP4, MLPerf v6.1 closed division), at `/models/Deepseek-S3_sq_a05_v2_mlperf6_1/`. The trailing `/` is part of the model name; use it identically in lm_eval and the benchmark.
- 4 GPUs, attention DP4 (DP attention), MoE EP4; FP8 KV cache, block 64; `q_b_proj` quantized online to MXFP4. Context limit 163,840 tokens: about 0.1% of the dataset's requests (mostly one conversation) exceed it and fail if issued; the 12-12 runs had 0 failed samples.

```bash
env ATOM_MLA_ABSORB_BF16_FUSE_QOUT=1 ATOM_MLA_KV_SHUFFLED=1 ATOM_MEGA_MASK_PAD_ROWS=1 MEGA_COMBINE_WIRE=bf16 \
  AITER_DISABLE_KERNARG_PRELOAD=1 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1 ATOM_DP_LM_HEAD_MODE=allgather \
  ATOM_USE_UNIFIED_ATTN=1 ATOM_USE_TRITON_MLA=0 ATOM_MLA_PAGE_SIZE=1 AITER_MLA_DECODE_PS1_FLYDSL=1 \
  AITER_ROPE_TRITON_BACKEND=1 ATOM_ENABLE_DS_QKNORM_FUSION=0 ATOM_LOADER_NUM_THREADS=4 \
  ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION=0 ATOM_ENABLE_DS_QKNORM_QUANT_FUSION=0 ATOM_USE_TRITON_GEMM=1 \
  ATOM_USE_TRITON_MLA_SHUFFLE_KV=0 ENABLE_CK=0 AITER_USE_GROUPED_GEMM=1 AITER_FORCE_A8W4=0 \
  AITER_USE_OPUS_MOE_SORTING=1 ATOM_MOE_GU_ITLV=1 ATOM_MORI_V2=1 ATOM_MORI_V2_FUSED=1 ATOM_MEGA_STAGE1_FUSED=0 \
  MEGA_DISPATCH=mori MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250 AITER_FLYDSL_GATHER_REDUCE_WAVE_MIN_TOKENS=-1 \
  ATOM_GC_THRESHOLD=20000,50,50 MEGA_DISPATCH_WIRE=fp4 \
python3 -m atom.entrypoints.openai_server -tp 4 --model /models/Deepseek-S3_sq_a05_v2_mlperf6_1/ \
  --kv_cache_dtype fp8 --block-size 64 \
  --enable-expert-parallel --enable-dp-attention \
  --online_quant_config '{"layer_quant_config":{"*.self_attn.q_b_proj":"mxfp4"}}' \
  --max-num-seqs 2048 --gpu-memory-utilization 0.975 \
  --cudagraph-capture-sizes '[1,2,4,8,16,32,48,64,128,256,512,1024,1536,2048]'
```

GSM8K:

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-completions \
  --model_args "model=/models/Deepseek-S3_sq_a05_v2_mlperf6_1/,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,max_gen_toks=2048,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.2 with `SERVED_NAME=/models/Deepseek-S3_sq_a05_v2_mlperf6_1/`, `TOKENIZER=<host directory>/Deepseek-S3_sq_a05_v2_mlperf6_1`, `SERVER=127.0.0.1:8000`.

### 5.5 DeepSeek-V4.1-Flash

- Weights: [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) @ `dba1be0a40aa45a94ad051997016db3960a90277` (later commits change the chat template and encoding), at `/models/DeepSeek-V4.1-Flash`.
- 4 GPUs. c4 uses a TP4 server, c64 a DEP4 server (EP4 + DP attention); GSM8K runs on each. Both use DSpark speculative decoding (5 tokens).
- **TP4 needs `ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0`** on ATOM main since ROCm/ATOM#4402 (2026-12-10): without it the TP4 server hangs at the first decode steps on gfx1250 (all ranks in `Event.synchronize`, GPUs at 100%). The 12-12 CI run without it failed; the numbers in §1 are the same image with it. DEP4 is not affected.
- DEP4 host setting: `echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit` (`ATOM_ENGRAM_UVA=1` depends on it).

Server for c4 (TP4):

```bash
cd /app/ATOM
export HIP_VISIBLE_DEVICES=0,1,2,3
export ATOM_DSPARK_PROB_DRAFT=1 ATOM_DSPARK_BLOCK_VERIFY=1
export AITER_CUSTOM_AR_MIN_SIZE=131072 AITER_CUSTOM_AR_MAX_SIZE=8388608 ATOM_GC_THRESHOLD=20000,50,50 HSA_XNACK=1
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=1
export ATOM_MONO_ENABLE=1
export ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0    # TP4 hangs on gfx1250 with the default cap of 32 (ROCm/ATOM#4402)
python3 -u -m atom.entrypoints.openai_server --model /models/DeepSeek-V4.1-Flash --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --max-num-seqs 64 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 --block-size 16 \
  --level 0 --method dspark --num-speculative-tokens 5 \
  --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]" \
  --disable-uvicorn-access-log
```

Server for c64 (DEP4). `$R/configs` are tuned GEMM tables shipped in the image's recipe directory:

```bash
cd /app/ATOM
R=/app/endpoints-recipe-dsv41
export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 ATOM_DISABLE_MMAP=true AITER_LOG_LEVEL=WARNING
export AITER_REUSE_IDENTICAL_COMM_GROUPS=1 HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export MORI_AMD_SMI_PATH=/opt/rocm/lib/libamd_smi.so.27 MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250
export HIP_FORCE_DEV_KERNARG=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1
export ATOM_GC_THRESHOLD=20000,50,50 AITER_CUSTOM_AR_MIN_SIZE=131072 AITER_CUSTOM_AR_MAX_SIZE=8388608
export MORI_SHMEM_HEAP_SIZE=17179869184
export ATOM_DSPARK_PROB_DRAFT=1 ATOM_DSPARK_BLOCK_VERIFY=1
export ATOM_DP_SESSION_AFFINITY=1
export ATOM_ENGRAM_UVA=1 ATOM_ENGRAM_UVA_COPY=0
export ATOM_PREFILL_DECODE_INTERVAL=24
export ATOM_MORI_V2=1 MEGA_DISPATCH_WIRE=fp4
export ATOM_DP_LM_HEAD_MODE=allgather
export ATOM_STEP_TIMER=1 ATOM_STEP_TIMER_EVERY=500
export MAX_JOBS=16
export ATOM_DSV41_ROPE_HEAD_BLOCK=1
export ATOM_DECODER_GRAPH_SIZES=1,2,3,4,8,16
export ATOM_TOKEN_GRAPH_SIZES=256,512,1024,2048,3072,4096,5120,6144
C=/app/aiter/aiter/configs; M=$C/model_configs
export AITER_CONFIG_GEMM_BF16="$C/bf16_tuned_gemm.csv:$M/dsr1_bf16_tuned_gemm.csv:$M/dsv3_bf16_tuned_gemm.csv:$M/dsv41_bf16_tuned_gemm.csv:$M/dsv4_bf16_tuned_gemm.csv:$M/flux2_bf16_tuned_gemm.csv:$M/glm47_bf16_tuned_gemm.csv:$M/glm53_bf16_tuned_gemm.csv:$M/glm53_flash_bf16_tuned_gemm.csv:$M/glm5_bf16_tuned_gemm.csv:$M/gptoss_bf16_tuned_gemm.csv:$M/inkling_bf16_tuned_gemm.csv:$M/kimi_bf16_tuned_gemm.csv:$M/kimik2_bf16_tuned_gemm.csv:$M/kimik3_bf16_tuned_gemm.csv:$M/llama405B_bf16_tuned_gemm.csv:$M/llama70B_bf16_tuned_gemm.csv:$M/minimax_m3_eagle_bf16_tuned_gemm.csv:$M/minimax_m3_mxfp4_bf16_tuned_gemm.csv:$M/muse_glimmer_bf16_tuned_gemm.csv:$M/q3vl_bf16_tuned_gemm.csv:$M/qwen32B_bf16_tuned_gemm.csv:$M/qwen38_flash_next_bf16_tuned_gemm.csv:$M/qwen3_5_397b_bf16_tuned_gemm.csv:$M/qwen3_8_27b_bf16_tuned_gemm.csv:$M/qwen3_8_2p4t_a95b_bf16_tuned_gemm.csv:$M/qwen3_8b_bf16_tuned_gemm.csv:$M/wan22_bf16_tuned_gemm.csv"
export AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE="$C/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$R/configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.minus_recipe9.csv:$M/dsv4_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$M/minimax_m3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$M/kimik3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$R/configs/dsv41_dep4_dense_mx32_tuned.csv"
export AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE="$C/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:$M/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:$R/configs/dsv41_dep4_bmm_mx32_tuned.csv"
export AITER_MEGA_S1F=1 AITER_S1F_BLOCK_RUNS=4,2,8,8 AITER_S1F_MAX_RECV=4096 AITER_S1F_ANY_TILE=1
export AITER_TDM_COMPACT_ROUTE_UPTO=1024 AITER_TDM_COMPACT_ROUTE_SPEC=384,16
export ATOM_PREFILL_ADMIT=adaptive ATOM_PREFILL_ADMIT_VERSION=2
export ATOM_ENGRAM_MLOCK=1 ATOM_HYI_TPL_EXECUTOR=1 ATOM_HYI_DROP_FINISHED_SEQS=1 ATOM_HYI_ENC_MEMO=1
export ATOM_DSPARK_PROB_FUSED_CHAIN=1
export ATOM_DP_LOGITS_PEER_EXCHANGE=1
export AITER_MOE_LOC=1
python3 -u -m atom.entrypoints.openai_server --model /models/DeepSeek-V4.1-Flash --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp4 --index-cache-dtype fp4 --gpu-memory-utilization 0.9 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 --block-size 16 \
  --level 0 --max-num-seqs 64 --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]" \
  --enable-expert-parallel --enable-dp-attention --all2all-backend high-throughput \
  --method dspark --num-speculative-tokens 5 \
  --disable-uvicorn-access-log --api-server-count 4
```

The `AITER_CONFIG_*` values are the 12-12 ones with the two directories abbreviated as `$C` and `$M`. On a newer aiter, drop any entry whose file no longer exists or whose shapes duplicate another file (aiter exits with `Found ... duplicate shape entries`).

GSM8K (both servers; the SemiAnalysis InferenceX GSM8K task at [`7e5bf5b5a`](https://github.com/SemiAnalysisAI/InferenceX/blob/7e5bf5b5a26f021510ce2c0a824852c99e141402/inferencex-e2e/infx/bench/eval/lm_eval.py), lm-eval pinned to `b315ef3`; needs internet):

```bash
export OPENAI_API_KEY=EMPTY
INFX=https://raw.githubusercontent.com/SemiAnalysisAI/InferenceX/7e5bf5b5a26f021510ce2c0a824852c99e141402/inferencex-e2e/infx/evals
mkdir -p /tmp/infx/patch
curl -sf -o /tmp/infx/gsm8k.yaml $INFX/gsm8k.yaml
curl -sf -o /tmp/infx/patch/sitecustomize.py $INFX/patches/lm_eval_sitecustomize.py
pip install -q --no-deps --break-system-packages \
  "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@b315ef3b05176acc9732bb7fdec116abe1ecc476"
PYTHONPATH=/tmp/infx/patch HF_HUB_OFFLINE=0 python3 -m lm_eval --model local-chat-completions \
  --apply_chat_template --tasks /tmp/infx/gsm8k.yaml --output_path "$ACC_DIR" --log_samples \
  --model_args "model=/models/DeepSeek-V4.1-Flash,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,timeout=1800,tokenized_requests=False,max_length=1048576" \
  --gen_kwargs "max_tokens=16384,temperature=0" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.2 with `SERVED_NAME=/models/DeepSeek-V4.1-Flash`, `TOKENIZER=<host directory>/DeepSeek-V4.1-Flash`, `SERVER=127.0.0.1:8000`; c4 against the TP4 server, c64 against the DEP4 server.

### 5.6 DeepSeek-V4-Pro

- Weights: [`deepseek-ai/DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) @ `b5968e9190ef611bbf34a7229255be88a0e937c1`, at `/models/DeepSeek-V4-Pro`.
- 4 GPUs, attention DP4 (DP attention), MoE EP4 (MegaMoE); FP8 KV cache, FP4 index cache; no prefix cache.

```bash
env ATOM_MEGA_COMBINE_WIRE=fp4 PYTHONPATH=/app/aiter HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1 \
  AITER_DISABLE_KERNARG_PRELOAD=0 ATOM_USE_TRITON_MOE=0 ATOM_USE_TRITON_MOE_DECODE=0 ATOM_USE_TRITON_MOE_A4W4=0 \
  ATOM_USE_UNIFIED_ATTN=1 ATOM_FORCE_ATTN_TRITON=0 ATOM_USE_V4_PREFILL_ASM_FOR_DECODE=1 ATOM_LOADER_USE_THREADPOOL=1 \
  AITER_ROPE_TRITON_BACKEND=1 ATOM_ENABLE_DS_QKNORM_FUSION=0 ATOM_ENABLE_DS_INPUT_RMSNORM_QUANT_FUSION=0 \
  ATOM_ENABLE_DS_QKNORM_QUANT_FUSION=0 ATOM_USE_TRITON_GEMM=1 ATOM_LOADER_NUM_THREADS=4 ENABLE_CK=0 \
  AITER_USE_OPUS_MOE_SORTING=1 AITER_FORCE_A8W4=0 AITER_USE_GROUPED_GEMM=1 ATOM_USE_AITER_TRITON_ATTN=1 \
  AITER_TRITON_USE_HERD=1 ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE=1 ATOM_DSV4_USE_GFX1250_MXFP8_ASM_GEMM=1 \
  AITER_CUSTOM_AR_MIN_SIZE=131072 ATOM_MOE_GU_ITLV=1 ATOM_MORI_V2=1 MEGA_DISPATCH=mori ATOM_WO_A_USE_FLYDSL=1 \
  MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250 ATOM_MEGA_STAGE2_FUSED=1 ATOM_MEGA_STAGE1_FUSED=1 \
  AITER_FLYDSL_GATHER_REDUCE_WAVE_MIN_TOKENS=-1 ATOM_GC_THRESHOLD=20000,50,50 AITER_CUSTOM_AR_MAX_SIZE=8388608 \
  ATOM_DP_LM_HEAD_MODE=allgather MEGA_DISPATCH_WIRE=fp4 \
python3 -m atom.entrypoints.openai_server -tp 4 --model /models/DeepSeek-V4-Pro \
  --kv_cache_dtype fp8 --index-cache-dtype fp4 --no-enable_prefix_caching \
  --enable-expert-parallel --enable-dp-attention --disable_uvicorn_access_log
```

GSM8K:

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-completions \
  --model_args "model=/models/DeepSeek-V4-Pro,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,max_gen_toks=2048,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.3 with `MODEL_PATH=/models/DeepSeek-V4-Pro`, `PORT=8000`.

### 5.7 Qwen-3.8 Flash

- Weights: [`amd/Qwen3.8-Flash-Next-Quark-MXFP4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4) @ `b71e28afcd4b43add751159862235035613a58ab` (includes the MTP layer), at `/models/Qwen3.8-Flash-Next-Quark-MXFP4`.
- 1 GPU, TP1; MTP with 3 draft tokens, draft-layer MoE experts quantized online to MXFP4; FP8 KV cache, BF16 index cache, block 16; prefix cache on.
- Two servers. The performance server adds `--spec-decode-acceptance-length 2.32`, which fixes the MTP acceptance length at 2.32 and makes every returned token the text `synthetic`; it is for performance only. GSM8K uses the same command without that flag; stop it before starting the performance server.

Performance server:

```bash
HIP_VISIBLE_DEVICES=0 ENABLE_CK=0 GPU_ARCHS=gfx1250 \
ATOM_MOE_GU_ITLV=1 ATOM_GDN_STATE_MIDSTEP=1 \
python3 -m atom.entrypoints.openai_server \
  --model /models/Qwen3.8-Flash-Next-Quark-MXFP4 --served-model-name /models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code -tp 1 \
  --max-num-seqs 160 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 \
  --enable_prefix_caching --timeout-keep-alive 60 \
  --method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.32 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.0.mlp.experts*":"mxfp4"}}' \
  --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 16 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128]'
```

GSM8K (on the server without `--spec-decode-acceptance-length`; 5-shot is set in the task file):

```bash
cat > "$ACC_DIR/qwen38_gsm8k.yaml" <<'EOF'
tag:
  - math_word_problems
task: gsm8k
dataset_path: openai/gsm8k
dataset_name: main
output_type: generate_until
training_split: train
fewshot_split: train
test_split: test
doc_to_text: "Question: {{question}}\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer:"
doc_to_target: "{{answer}}"
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
    ignore_case: true
    ignore_punctuation: false
    regexes_to_ignore:
      - ","
      - "\\$"
      - "(?s).*#### "
      - "\\.$"
generation_kwargs:
  until:
    - "</s>"
    - "<|im_end|>"
  do_sample: false
  temperature: 0.0
repeats: 1
num_fewshot: 5
filter_list:
  - name: strict-match
    filter:
      - function: regex
        group_select: -1
        regex_pattern: "#### (\\-?[0-9\\.\\,]+)"
      - function: take_first
  - name: flexible-extract
    filter:
      - function: regex
        group_select: -1
        regex_pattern: "(-?[$0-9.,]{2,})|(-?[0-9]+)"
      - function: take_first
metadata:
  version: 3.0
EOF
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template --tasks "$ACC_DIR/qwen38_gsm8k.yaml" \
  --model_args "model=/models/Qwen3.8-Flash-Next-Quark-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=,max_retries=5,num_concurrent=65,timeout=1800,tokenized_requests=False,max_length=16384" \
  --gen_kwargs max_tokens=12288,temperature=0,top_p=1 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.3 with `MODEL_PATH=/models/Qwen3.8-Flash-Next-Quark-MXFP4`, `PORT=8000`, against the performance server.

### 5.8 Qwen3.6-35B-A3B

- Weights: `Qwen3.6-35B-A3B-BF16-MXFP4`, mounted at `/models/Qwen3.6-35B-A3B-MXFP4`. It is an AMD-internal checkpoint, not on Hugging Face: an AMD Quark 0.12.post1 MXFP4 post-training quantization of [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) @ `995ad96eacd98c81ed38be0c5b274b04031597b0`, made for the MLPerf Endpoints Qwen3.6-35B-A3B submission. Only the routed experts are MXFP4 (weights static, activations dynamic, e8m0 scales, group 32); every other tensor is the BF16 source. Its `QUANTIZATION.md` records the method and SHA-256 sums. Owner: Vinayak Gokhale (`vigokhal`); ask Vinayak Gokhale for a copy. A different checkpoint named `Qwen3.6-35B-A3B-MXFP4` scored 0.8226 / 0.9151 on the same image and gave 101.76 / 1137.80 tok/s/GPU at c4 / c64; use the BF16-MXFP4 one to compare with §1.
- 4 GPUs; attention DP4 (DP attention), MoE TP4; MTP with 3 draft tokens, draft-layer MoE experts quantized online to MXFP4; FP8 KV cache, block 16 (default). `--max-num-seqs` is per DP rank.
- The DP4 server occasionally hangs in warmup at start (seen twice in about ten cold starts); stop and restart it.

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 AITER_LOG_LEVEL=WARNING HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
export MORI_AMD_SMI_PATH=/opt/rocm/lib/libamd_smi.so.27 MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250
export HIP_FORCE_DEV_KERNARG=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1
export TRITON_CACHE_AUTOTUNING=1 ATOM_GC_THRESHOLD=20000,50,50 AITER_CUSTOM_AR_MAX_SIZE=0
export ATOM_DISABLE_MORI_EP=1
export ATOM_GDN_STATE_MIDSTEP=1 ATOM_PA_FLYDSL=1
export ATOM_DP_SESSION_AFFINITY=1 ATOM_DP_LM_HEAD_MODE=default ATOM_DP_DRAFT_ARGMAX=0
export ATOM_DP_PREFILL_BALANCE_SLACK=0.02 ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT=53000
export ATOM_PREFILL_DECODE_INTERVAL=8 ATOM_PREFILL_DELAYER_STALL_TICKS=1 ATOM_TOKENIZE_CACHE_MB=0
export ATOM_TOKEN_GRAPH_SIZES=256,512,1024,1536,2048,3072,4096,6144,8192,12288,16384
python3 -u -m atom.entrypoints.openai_server --model /models/Qwen3.6-35B-A3B-MXFP4 --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 --enable-dp-attention \
  --kv_cache_dtype fp8 --gpu-memory-utilization 0.9 \
  --max-model-len 262144 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --level 0 --max-num-seqs 20 --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,20]" \
  --method mtp --num-speculative-tokens 3 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.*.mlp.experts":"mxfp4"}}' \
  --disable-uvicorn-access-log
```

GSM8K (`max_gen_toks=2048`: the model emits an empty `<think></think>` first, and lm_eval's default 256 tokens truncates answers):

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-completions \
  --model_args "model=/models/Qwen3.6-35B-A3B-MXFP4,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,max_gen_toks=2048,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

Benchmark: §4.2 with `SERVED_NAME=/models/Qwen3.6-35B-A3B-MXFP4`, `TOKENIZER=<host directory of the BF16-MXFP4 checkpoint>`, `SERVER=127.0.0.1:8000`.
