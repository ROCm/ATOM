# 455-CI recipe

各模型在 455-CI 镜像（`rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<YYYYMMDD>`，ATOM main + aiter main）上的 server、GSM8K 和 bench 命令。流程、指标口径和记录方式见 [`455-CI-guide.md`](455-CI-guide.md)；这里只写命令。

收录了 [`455-CI-guide.md`](455-CI-guide.md) §1 的全部 8 个模型：Kimi-K3 (2.8T)、GLM-5.2、MiniMax-M3 (428B)、DeepSeek R1、DeepSeek-V4.1-Flash、DeepSeek-V4-Pro、Qwen-3.8 Flash、Qwen3.6-35B-A3B。

这些命令按 B0（e15）写。MI455 A0（J07）上能跑哪些模型、需要哪些改动和完整命令，见 [`455-CI-A0-recipe.md`](455-CI-A0-recipe.md)。

## 通用约定

- 下面的命令都在测试容器里执行，路径都是容器内的路径。容器参数：

  ```bash
  docker run -d --name ci455-<slug> --network host --ipc host --shm-size 128g \
    --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE \
    --security-opt seccomp=unconfined -v <模型目录>:/models:ro -v <结果目录>:/results \
    "$NEW_IMAGE"    # 镜像入口是 sleep infinity
  ```

- `MODEL_PATH` 是容器内的模型路径，也是 server 的 `--model`。没有加 `--served-model-name` 的模型，请求里的模型名就是它（ATOM 会校验这个名字）。
- **性能命令按场景统一**（指南 §3.1）：MLPerf Endpoint 和 8K/1K 各一套，写在下面两节，所有模型都用它，各模型那一节只给和模型有关的几个值。精度命令可以按模型不同。
- "参考值"是 2026-11-11 摸底时测的，用的不是 455-CI 镜像，GSM8K 也不是 §3.3 的口径。只用来判断量级，不是 baseline。

### MLPerf Endpoint 的 bench（所有模型共用）

四个模型都跑 MLPerf Endpoints 的 agentic 测试：同一个 client 版本（[`mlcommons/endpoints`](https://github.com/mlcommons/endpoints) @ `4b385eb`，不改代码）、同一份数据集、同一个配置模板和 warmup。各模型那一节只给三个值（DeepSeek-V4.1-Flash 另外设两个采样变量 `TOP_P`、`MODEL_PARAMS_EXTRA`，见它那一节）：

- `SERVED_NAME`：请求里的模型名，也就是 server 的 `--served-model-name`，没设就是 `--model`；
- `TOKENIZER`：client 所在宿主机上这个模型的目录，也就是挂进容器、成为 `/models/...` 的那个目录；
- `SERVER`：server 的地址，单机是 `127.0.0.1:<PORT>`，Kimi-K3 是 node0 的 IP 加端口。

client 装在宿主机上（不需要 GPU），每台机器装一次，数据集按 sha256 校验：

```bash
CLIENT=<宿主机上的目录>
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
git clone -q https://github.com/mlcommons/endpoints.git $CLIENT/endpoints
git -C $CLIENT/endpoints checkout -q --detach 4b385eb
(cd $CLIENT/endpoints && UV_FROZEN=1 uv sync --frozen)
mkdir -p $CLIENT/data
curl -fsSL -o $CLIENT/data/mlperf_agentic_inference_dataset.jsonl \
  https://endpoints.mlcommons-storage.org/mlperf_agentic_inference_dataset/mlperf_agentic_inference_dataset.jsonl
echo "1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae  $CLIENT/data/mlperf_agentic_inference_dataset.jsonl" | sha256sum -c -
```

每个并发先 warmup，再正式测 10 分钟。warmup 用另一组 seed：C < 16 时 2C 条轨迹，否则 C 条，第一个 user 跑完就停。正式测试 613 条轨迹，发 10 分钟请求，整轮最长 4 小时。采样参数除 DeepSeek-V4.1-Flash 外都一样：temperature 1.0、top_p 1.0、每轮最多生成 8192 个 token。DeepSeek-V4.1-Flash 从 2026-12-27 起用 client 自带的官方 DSV4 配置，在它那一节设 `TOP_P` 和 `MODEL_PARAMS_EXTRA`；其他模型不设，生成的 yaml 和原来一样。

```bash
# point_yaml <name> <并发> <轨迹数> <warmup|run> <report_dir>
point_yaml() {
  cat << YAML
name: "$1"
version: "1.0"
type: "online"
model_params:
  name: "$SERVED_NAME"
  tokenizer_name: "$TOKENIZER"
  temperature: 1.0
  top_p: ${TOP_P:-1.0}
  max_new_tokens: 8192
  streaming: "on"${MODEL_PARAMS_EXTRA:+
$MODEL_PARAMS_EXTRA}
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

NW=$(( CONC < 16 ? 2 * CONC : CONC ))
point_yaml warmup-c$CONC $CONC $NW warmup $RESULT_DIR/warmup > $RESULT_DIR/warmup.yaml
point_yaml run-c$CONC $CONC 613 run $RESULT_DIR/report > $RESULT_DIR/run.yaml
run_point $RESULT_DIR/warmup.yaml > $RESULT_DIR/warmup.log 2>&1
run_point $RESULT_DIR/run.yaml > $RESULT_DIR/bench.log 2>&1
```

- 结果在 `$RESULT_DIR/report/performance/result_summary.json`（指南 §4.1），inline 精度在 `$RESULT_DIR/report/scores.json`。
- server 的上下文上限要够。按 4 个字符一个 token 估，数据集里每个对话的第一条请求就有约 3.7 万 token（system prompt 加 62 个工具定义），中位数约 4.3 万，最长约 17 万。上限更短的模型，超长的请求会失败，按指南 §4.1 把失败数写进 `note`。
- 配置模板取自 Kimi-K3 的 MLPerf 复现手册，去掉了 `submission_ref`（client 只拿它做提交校验，以及在没写模型名时补上模型名，不影响测试），加了整轮 4 小时的上限。MLPerf 给每个模型的官方 yaml 里采样参数各不相同，这里统一用一组；DeepSeek-V4.1-Flash 例外，用它的官方 yaml 的采样参数（见那一节）。

### 8K/1K 的 bench（所有模型共用）

ATOM 的 `benchmark_serving`：随机数据，输入 8192、输出 1024，`--random-range-ratio 0.8`，请求数 `10 × CONC`，warmup `2 × CONC`（不计入结果），`--ignore-eos`。各模型那一节只给 `MODEL_PATH` 和 `PORT`，要多用 prompt 时再给 `PROMPTS_PER_CONC`（请求数 = `PROMPTS_PER_CONC × CONC`，默认 10；目前只有 MiniMax-M3 的 c4 用）。每卡吞吐按指南 §4.1 取 `total_token_throughput ÷ GPU 数`。

```bash
python3 -m atom.benchmarks.benchmark_serving \
  --model=$MODEL_PATH --backend=vllm --base-url=http://127.0.0.1:$PORT \
  --dataset-name=random --random-input-len=8192 --random-output-len=1024 --random-range-ratio=0.8 \
  --max-concurrency=$CONC --num-prompts=$((CONC * ${PROMPTS_PER_CONC:-10})) --num-warmups=$((CONC * 2)) \
  --request-rate=inf --ignore-eos --trust-remote-code \
  --save-result --result-dir=$RESULT_DIR --result-filename=raw.json \
  --percentile-metrics="ttft,tpot,itl,e2el"
```

---

## Kimi-K3 (2.8T)

- 场景：MLPerf Endpoint；GPU：8（2 node, 2 tray x 1P4G），两台在同一个 UALink vpod 里
- 并行：注意力 TP8 + DCP8，MoE TP8；一个 TP 组跨两台，node0 跑 TP rank 0–3 并对外服务，node1 跑 rank 4–7
- MODEL_PATH：`/models/Kimi-K3`（[`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3) @ `f831ab66814297da540d832a5235f8e904f29d06`）；DSpark 草稿：`/models/Kimi-K3-DSpark`（[`Inferact/Kimi-K3-DSpark`](https://huggingface.co/Inferact/Kimi-K3-DSpark) @ `cf6b8244620e7ea4b0651d214f28e89eac75bed6`，目前不用，见下）。两台都要有，路径相同
- 对外模型名：`moonshotai/Kimi-K3`；PORT：`8000`（node0）

**main 上暂时不开 DSpark**：
- 一个 TP 组跨节点的 [ROCm/ATOM#2647](https://github.com/ROCm/ATOM/pull/2647) 已于 2026-11-16 合入，main 认识 `--tensor-parallel-size-local` 和 `--tensor-parallel-rank`。
- gfx1250 上 DSpark 和 DCP 同时开还要 [ROCm/ATOM#2760](https://github.com/ROCm/ATOM/pull/2760) + [ROCm/aiter#7912](https://github.com/ROCm/aiter/pull/7912) + [ROCm/aiter#7913](https://github.com/ROCm/aiter/pull/7913)（见 `455-CI/pending_fixes.csv`），都还没合入。开 DSpark 时 `atom/config.py` 会断言 `Speculative decode + DCP is only supported on gfx950`。
- 所以下面的 server 不开 DSpark，其他参数不变，先测 GSM8K 精度。参照：#2760 描述里同一配置（TP8 + DCP8，MoE TP8）不开 DSpark 的 GSM8K strict-match 是 0.9621 ± 0.0053（2026-10-19，`gyu/k3-455-tp8` 分支，不是 main）。
- 不开 DSpark 的性能不是 MLPerf 的点，记录时注明"无 DSpark"，不和开 DSpark 的历史数据比。上面三个 PR 合入后恢复 `--method dspark --draft-model /models/Kimi-K3-DSpark --num-speculative-tokens 4`。

命令取自 `rocm/fw-bringup:gfx1250-atom-k3-20261110` 镜像里的 K3 MLPerf 复现手册（`/opt/k3/k3-mlperf-repro/recipe.md`），去掉了只在 DP > 1 时生效的 `ATOM_MEGA_*`、`MORI_*`、`ATOM_DP_*` 和采 profile 用的变量，以及 DSpark（见上）。c4 和 c64 用同一个 server，按 c64 的点配置：max-num-seqs 64。手册的点是 c8 到 c512，c4 不在其中，用这个配置跑 c4 还没有验证过。

### server

两台都先关 NUMA balancing（`echo 0 > /proc/sys/kernel/numa_balancing`，在宿主机上执行）。1 TB 内存的 tray 起 server 前再执行 `sync; echo 1 > /proc/sys/vm/drop_caches`，并打开下面的 `ATOM_LOADER_PREFETCH=false`。

```bash
# 两台相同，只有 RANK0 不同：node0 填 0，node1 填 4
RANK0=0
NODE0_IP=<node0 的数据面 IP>
NIC=<两台之间的数据面网卡>            # 镜像 ENV 里的 lo 只适合单机，必须改

export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 GPU_ARCH_LIST=gfx1250 MORI_GPU_ARCHS=gfx1250 GPU_TARGETS=gfx1250
export HSA_OVERRIDE_GFX_VERSION=12.5.0 ENABLE_CK=0
export HSA_USE_SVM=1 HSA_ENABLE_SDMA=1 HSA_XNACK=1 ATOM_LOADER_NUM_THREADS=4
# export ATOM_LOADER_PREFETCH=false    # 1 TB 内存的 tray
export ATOM_USE_TRITON_MLA=0 AITER_MLA_DECODE_PS1_FLYDSL=1 ATOM_USE_TRITON_MLA_SHUFFLE_KV=0 ATOM_USE_UNIFIED_ATTN=1
export ATOM_USE_ASM_FP8_PREFILL_ATTN=1
export ATOM_TOKEN_GRAPH_SIZES=256,512,1024,1536,2048,3072,4096,5120,6144,7168,8192,10240,12288,14336,16384
export ATOM_MOE_GU_ITLV=1 ATOM_USE_TRITON_MOE_DECODE=0 AITER_USE_GROUPED_GEMM=1 AITER_FLYDSL_USE_HERD=1 ATOM_MONO_ENABLE=0
export ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=1 ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE=1 ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE=1
export AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
export NCCL_MNNVL_ENABLE=1 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=1
export MORI_SOCKET_IFNAME=$NIC NCCL_SOCKET_IFNAME=$NIC GLOO_SOCKET_IFNAME=$NIC
export AITER_CUSTOM_AR_USE_SYMM_MEM=1 AITER_CUSTOM_AR_MAX_SIZE=8388608
export RCCL_DDA_LL_ONESHOT_THRESHOLD=2097152 RCCL_DDA_LL_TWOSHOT_THRESHOLD=134217728
export ATOM_USE_CUSTOM_ALL_GATHER=0
export NCCL_GRAPH_REGISTER=0          # 必需：否则 decode CUDA graph 录制时 RCCL 报 invalid argument

M=64
cd /tmp
python3 -m atom.entrypoints.openai_server \
  --model /models/Kimi-K3 --served-model-name moonshotai/Kimi-K3 --trust-remote-code --server-port 8000 \
  -tp 8 --tensor-parallel-size-local 4 --tensor-parallel-rank $RANK0 --decode-context-parallel-size 8 \
  --data-parallel-master-ip $NODE0_IP --data-parallel-base-port 29700 \
  --kv_cache_dtype fp8 --block-size 128 --cudagraph-mode FULL --gpu-memory-utilization 0.90 \
  --max-num-seqs $M --cudagraph-capture-sizes "[$(seq -s, 1 $M)]" \
  --max-num-batched-tokens 16384 --enable_prefix_caching --state-checkpoint-interval-tokens -1 \
  --online_quant_config '{"global_quant_config": "per_block_fp8", "layer_quant_config": {"*self_attn.kv_b_proj": "ptpc_fp8"}, "exclude_layer": ["*self_attn.[qkv]_conv1d*", "*block_sparse_moe.experts*", "*block_sparse_moe.routed_expert_*"]}' \
  --disable_uvicorn_access_log
```

两台先起哪台都行，会互相等。只在 node0 上查 `curl -sf http://$NODE0_IP:8000/v1/models`。

### gsm8k

和指南 §3.3 不同的地方有三处：
- 请求里的模型名是 `moonshotai/Kimi-K3`，tokenizer 指向本地 checkpoint；
- K3 先思考再回答，要走 chat 接口，`max_tokens` 至少 12288，否则思考没写完，`content` 是空的，这题记 0 分；
- 5-shot，和 K3 复现手册的 baseline（strict-match 0.9659）一致。

```bash
lm_eval --model local-chat-completions --apply_chat_template --tasks gsm8k --num_fewshot 5 \
  --model_args "model=moonshotai/Kimi-K3,tokenizer=/models/Kimi-K3,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=32,timeout=1800,tokenized_requests=False,max_length=16384" \
  --gen_kwargs max_tokens=12288,temperature=0,top_p=1 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

accuracy.csv 的 `num_fewshot` 写 `5`。

### bench

按通用约定的 MLPerf Endpoint 命令：`SERVED_NAME=moonshotai/Kimi-K3`，`TOKENIZER=<node0 宿主机上 Kimi-K3 的目录>`，`SERVER=$NODE0_IP:8000`。client 装在 node0 的宿主机上。

---

## GLM-5.2

- 场景：8K/1K；GPU：4（1 tray x 1P4G）
- 并行：TP4；FP8 KV cache；非 expert 层在线量化成 ptpc_fp8，不开 MTP
- MODEL_PATH：`/models/GLM-5.2-MXFP4`（[`amd/GLM-5.2-MXFP4`](https://huggingface.co/amd/GLM-5.2-MXFP4) @ `386bd0e4ec821f7b07975701cec3c3b953a5576a`）；PORT：`8000`

**当前 main 上跑不起来，预期记 N/A**：CUDA graph 录制时 4 个 rank 都报 `ValueError: unexpected KV cache shape (<blocks>, 16, 1, 144)`。ATOM 把 FP8 index 行补齐到 144 字节，aiter 的 gfx1250 FP8 paged MQA logits kernel 只接受 132 字节。修复是 [ROCm/aiter#7812](https://github.com/ROCm/aiter/pull/7812)，合入前加 `--index_cache_dtype fp4` 也绕不开：gfx1250 上 ATOM 会退回 FP8。

命令取自 ATOM main 的 [`recipes/GLM-5.md`](GLM-5.md)（GLM-5.2 MXFP4 Server）。gfx1250 另加两项选 kernel 的环境变量：
- `ATOM_MOE_GU_ITLV=1`：gfx1250 的 fused_moe 只接受 gate/up 交错的权重布局；
- `AITER_MLA_DECODE_PS1_FLYDSL=1`：gfx1250 的 ASM MLA decode 只支持 non-persistent，要换成 FlyDSL PS1 decode。

### server

```bash
export AITER_QUICK_REDUCE_QUANTIZATION=INT4 AITER_USE_FLYDSL_MOE_SORTING=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_MLA_DECODE_PS1_FLYDSL=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
export ATOM_LOADER_NUM_THREADS=4         # 默认 16；曾有 tray 在加载权重时整机报 CPU ProcessorError，降到 4 后没再出现
cd /tmp
python3 -m atom.entrypoints.openai_server \
  --model /models/GLM-5.2-MXFP4 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp8 --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config": "ptpc_fp8", "exclude_layer": ["lm_head", "model.embed_tokens", "*.mlp.gate", "*expert*"]}'
```

`--max-num-seqs`（512）和 CUDA graph 尺寸用 ATOM 默认值，c4 和 c64 用同一个 server。

### gsm8k

GLM-5.2 先思考再回答，要走 chat 接口：用 ATOM main `recipes/GLM-5.md` 的命令（修正了它 URL 里的 `//v1` 和接口类型），5-shot，和 LLM-Booster#470 的 baseline（strict 0.9644 / flexible 0.9636）同一测法。指南 §3.3 的 `local-completions` 3-shot 不套 chat template，2026-11-14 同一个镜像和 server 上只有 0.9219，换成下面的命令是 0.9629。

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template \
  --model_args "model=/models/GLM-5.2-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,timeout=1800,tokenized_requests=False,max_length=1048576" \
  --tasks gsm8k --gen_kwargs max_tokens=16384,temperature=0,top_p=1 --num_fewshot 5 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

accuracy.csv 的 `num_fewshot` 写 `5`。

### bench

按通用约定的 8K/1K 命令，`MODEL_PATH=/models/GLM-5.2-MXFP4`，`PORT=8000`。

### 已知问题

- Triton 低于 3.9 时还有两处会挂。`gfx1250-atom-20261109-dsv41` 带的是 3.9.0.dev20261022；`gfx1250-atom-20261111` 没有逐个核对，按同一系列推断也是 3.9。
  - ATOM main 默认在 gfx1250 TP4 上打开 aiter 的 Gluon all-reduce（`ATOM_ENABLE_GLUON_FUSED_AR=1`），Triton 3.8 编译它会报 `CompilationError`；
  - GSM8K 一开始的大 prefill 会在 Triton 3.8 上触发 LLVM 断言 `PHINode ... same type`，rank 0 退出，API 进程还在，lm_eval 一直等到超时。
- `recipes/GLM-5.md` 里那条 GSM8K 命令照抄跑不通：`//v1` 返回 404，`local-completions` 发到 chat 接口返回 422。用指南 §3.3 的命令。

### 参考值

2026-11-11，K3 1110 镜像换成 main，加 aiter#7812，`ATOM_ENABLE_GLUON_FUSED_AR=0`，Triton 3.9：
- GSM8K：chat、5-shot，strict 0.9644 / flexible 0.9636；
- 8K/1K 每卡吞吐：c64 3,504 tok/s/GPU，c4 516 tok/s/GPU；
- MI355X 上同一 recipe 的 c64 是 2,934 tok/s/GPU（11,734 ÷ 4，来自 `recipes/GLM-5.md`）。

---

## MiniMax-M3 (428B)

- 场景：8K/1K；GPU：4（1 tray x 1P4G）
- 并行：TP4 + EAGLE3（3 个草稿 token，真实接受率）；FP8 KV cache；非 MoE 层在线量化成 ptpc_fp8
- MODEL_PATH：`/models/MiniMax-M3-MXFP4`（`amd/MiniMax-M3-MXFP4`）；草稿：`/models/MiniMax-M3-EAGLE3-GQA`（`Inferact/MiniMax-M3-EAGLE3-GQA`）；PORT：`8890`（API）、`8896`（engine）

命令取自 `rocm/fw-bringup:gfx1250-minimax-m3-20261110` 镜像里的 `/app/endpoints-recipe-minimax-m3/server.sh`，参数原样，按并发 64 配置：max-num-seqs 128，开 indexer CP。c4 和 c64 用同一个 server。main 上没有 M3 的 prefill token graph，`ATOM_MINIMAX_M3_PREFILL_TOKEN_GRAPH` 不设。

### server

```bash
export NCCL_IB_DISABLE=1 RCCL_IB_DISABLE=1 AITER_QUICK_REDUCE_QUANTIZATION=INT4 ATOM_FORCE_ATTN_TRITON=1
export ATOM_GC_THRESHOLD=20000,50,50 ATOM_PA_FLYDSL=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1 AITER_QUICK_REDUCE_CAST_BF16_TO_FP16=1
export ATOM_MONO_ENABLE=0                  # gfx1250 上开 mono 时 decode 一步要几百 ms
export ATOM_M3_INDEXER_CP=1                # 并发 15 及以上用
# ATOM main 的 loader 通过全局符号表调用 omp_set_num_threads，不预加载 libgomp 时加载权重会让每个 rank 退出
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

### gsm8k

MiniMax-M3 默认开思考（`thinking_mode: enabled`），要走 chat 接口：用 ATOM main `recipes/MiniMax-M3.md` 的命令（chat template，few-shot 按多轮，`max_gen_toks=16384`），5-shot，和那里的 known-good（MXFP4 + EAGLE3 TP4 flexible 0.947）同一测法。指南 §3.3 的 `local-completions` 3-shot 不套 chat template，2026-11-14 同一个镜像和 server 上只有 0.8726，换成下面的命令是 0.9492；3-shot 把 `max_gen_toks` 放到 2048 也只有 0.8590，不是截断。

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-chat-completions --apply_chat_template --fewshot_as_multiturn \
  --model_args "model=/models/MiniMax-M3-MXFP4,base_url=http://127.0.0.1:8890/v1/chat/completions,num_concurrent=32,max_retries=3,max_gen_toks=16384,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 5 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

accuracy.csv 的 `num_fewshot` 写 `5`。

### bench

按通用约定的 8K/1K 命令，`MODEL_PATH=/models/MiniMax-M3-MXFP4`，`PORT=8890`；**c4 设 `PROMPTS_PER_CONC=40`**（160 条 prompt），c64 照旧。

EAGLE3 的接受率跟着 prompt 走。c4 只有 40 条 seed 0 的 prompt 时，镜像之间一点数值变化就能让这批 prompt 换一条生成路径，c4 吞吐跟着跳：2026-12-12 −10.5%，2026-12-19 +14.4%（接受率 55.4% → 60.3%），而 ITL P50 只变了 −1.4% 和 0%（5.79 → 5.71 → 5.71 ms）。2026-12-12 的复现里，同一个 12-12 镜像原样和去掉 ROCm/ATOM#3619 的 FP32 改动两个版本，seed 0–7 合并（320 条）后接受率只差 0.5 个点（65.48% 对 66.00%，`runs/20261212/minimax-m3/repro.md`），单看 seed 0 却是 56% 对 74%。用 160 条以后的第一场，c4 和之前 40 条的 c4 不能直接比，在 findings 里写明。

结果 JSON 里的 `acceptance_rate` 是 server 启动以来的累计值（读的是 `/debug/mtp_stats`），会把 GSM8K 和前一个并发都算进去。要看单个并发的接受率，就在 bench 前后各读一次 `curl -s http://127.0.0.1:8890/debug/mtp_stats`，用 `total_accepted_tokens / total_draft_tokens` 的差值算。

### 参考值

2026-11-11，M3 1110 镜像换成 main（不打补丁）：
- GSM8K：chat、5-shot，strict 0.9469 / flexible 0.9568；
- 8K/1K 每卡吞吐：c64 11,237 tok/s/GPU，c4 3,331 tok/s/GPU；
- 随机数据下 EAGLE3 接受率：c64 68.8%，c4 62.8%。

---

## DeepSeek R1

- 场景：MLPerf Endpoint；GPU：4（1 tray x 1P4G）
- 并行：注意力 DP4（DP attention），MoE EP4；FP8 KV cache，block 64；prefix cache 和 chunked prefill 用 ATOM 的默认值（都开）；`q_b_proj` 在线量化成 MXFP4
- MODEL_PATH：`/models/Deepseek-S3_sq_a05_v2_mlperf6_1/`（[`amd/Deepseek-S3_sq_a05_v2_mlperf6_1`](https://huggingface.co/amd/Deepseek-S3_sq_a05_v2_mlperf6_1) @ `1415311f5a898bc5fb0579612edacf4d4eb75bed`，MLPerf v6.1 closed division 的 Quark MXFP4 权重，455-CI 固定用它；结尾的 `/` 是模型名的一部分，lm_eval 和 bench 要写成一样）；PORT：`8000`

**旧权重 `DeepSeek-R1-0528-MXFP4-MTP-MoEFP4` 在 main 上能跑**（2026-11-13 复测，换 MLPerf v6.1 权重之前）。偶发问题：2026-11-12 在 main 上第一次跑时，GSM8K 开始后 rank 0 退出过一次，报 `RuntimeError: Triton Error [HIP]: Code: 200, Message: device kernel image is invalid`。出错的是 o_proj 的 aiter Triton `gemm_a8w8`（`atom/model_ops/linear.py:615`）现场 JIT 出的一个新 M 档位 kernel，在加载（`hipModuleLoadDataEx`）时失败。之后同样的代码和命令又跑了两遍 GSM8K 和一轮完整性能测试，都没再出现，同一个 kernel 也能正常加载。这个 recipe 用 `--gpu-memory-utilization 0.975`，c64 时每卡空闲显存只剩 1–2 GiB，推断是新 kernel 加载时正好显存不够，没有证实。再遇到时按指南 §3.4 记失败，`note` 写明是这个问题。旧权重的 o_proj 是 8-bit（走这个 `gemm_a8w8`），MLPerf v6.1 权重的 o_proj 是 MXFP4，新权重上还没验证过。

命令取自 `gfx1250-atom-2026111x` 镜像里的 `/app/scripts/dsr1/serve_dsr1fp4_a8w8_dp4ep4_realEPLB.sh`，模型换成了上面的 MLPerf v6.1 权重，去掉了脚本里的 `--no-enable_prefix_caching` 和 `--no-enable-chunked-prefill`（2026-11-14），其余参数原样。那两项是给单轮的 MLPerf R1 数据集用的；agentic 测试的 prompt 有 2.6 万 token 以上，超过 `max_num_batched_tokens`（16384），不开 chunked prefill 就永远排不上，多轮对话不开 prefix cache 每一轮都要重新 prefill 整段历史。这些参数是按旧权重整理的，第一次用新权重时先确认 server 起得来、GSM8K 正常。不用同目录的 `serve_dsr1fp4_a8w8_dp4ep4.sh`：它默认 `FAKE_EPLB=1`，加 `--fake-eplb --hf-overrides '{"num_hash_layers": 0}'`，假路由输出乱码，GSM8K 没法测。c4 和 c64 用同一个 server。

### server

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

### gsm8k

和指南 §3.3 不同的地方：
- 加 `max_gen_toks=2048`，和镜像里的 `/app/scripts/dsr1/eval_dsr1fp4.sh` 一致；
- 镜像 ENV 里有 `HF_HUB_OFFLINE=1`，lm_eval 拉不到 `openai/gsm8k`，要加 `HF_HUB_OFFLINE=0`。

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-completions \
  --model_args "model=/models/Deepseek-S3_sq_a05_v2_mlperf6_1/,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,max_gen_toks=2048,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

### bench

按通用约定的 MLPerf Endpoint 命令：`SERVED_NAME=/models/Deepseek-S3_sq_a05_v2_mlperf6_1/`，`TOKENIZER=<宿主机上的模型目录>/Deepseek-S3_sq_a05_v2_mlperf6_1`，`SERVER=127.0.0.1:8000`。

- R1 不在 MLPerf Endpoints 官方支持的模型里（官方是 Kimi K3、Qwen3.6-35B-A3B、DeepSeek-V4.1-Flash），这里按同一套 agentic 测试跑，数字只在 455-CI 里自己比。
- R1 的上下文上限是 163,840 token，数据集里约 0.1% 的请求（集中在一个对话）超过它，会记为失败请求，按指南 §4.1 把个数写进 `note`。

### 参考值

旧权重 `DeepSeek-R1-0528-MXFP4-MTP-MoEFP4`，同一台机器，用统一前的 bench 测的（MLPerf 的 DeepSeek-R1 数据集，单轮问答）。现在权重和 bench 都换了，数字不能直接比，只能看量级：

| | GSM8K flexible / strict | c4 tok/s/GPU | c4 interactivity | c64 tok/s/GPU | c64 interactivity |
|---|---|---|---|---|---|
| 2026-11-13，main（ATOM `f7b8962fd`、aiter `65714259c`） | 0.9538 / 0.9538 | 69.47（277.86 ÷ 4） | 74.57 | 702.71（2,810.84 ÷ 4） | 55.91 |
| 2026-11-12，`gfx1250-atom-20261111` 原样（私有分支 `jiaolyu/duty1111-main-rebase`） | 0.9522 / 0.9522 | 66.90（267.59 ÷ 4） | 71.20 | 679.99（2,719.95 ÷ 4） | 53.76 |

- tok/s/GPU 是 client 的 `tps` ÷ 4，interactivity 是 `e2e_avg_interactivity`（tok/s/user）。
- c4 两边各完成 20 条；c64 main 362 条，镜像 353 条。每个点只跑了一次。
- main 上 GSM8K 另一次复测是 0.9545。

---

## DeepSeek-V4.1-Flash

- 场景：MLPerf Endpoint；GPU：4（1 tray x 1P4G）
- MODEL_PATH：`/models/DeepSeek-V4.1-Flash`（[`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) @ `dba1be0a40aa45a94ad051997016db3960a90277`）；PORT：`8000`。下载时要指定这个 revision：HF 上之后的提交没改权重和 config，但加了 `chat_template.jinja`、改了 encoding，endpoint 的 bench 发的是 chat 请求，请求格式可能跟着变
- c4 和 c64 用两个不同的 server，和镜像里 `/app/endpoints-recipe-dsv41/run_ep.py` 的分法一致：c4 用 TP4（它 c8 的配置），c64 用 DEP4（EP4 + DP attention，`--max-num-seqs 64`）。GSM8K 在两个 server 上各测一次，accuracy.csv 记两行，`note` 写 TP4 / DEP4。
- 宿主机要设 `echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit`（DEP4 的 `ATOM_ENGRAM_UVA=1` 依赖它，机器重启后复位）。

**当前 main 上 c4 和 c64 的 bench 都会挂，预期记 N/A**：bench 的 temperature 1.0 让投机解码的校验采样走 aiter 的 `fused_mixed_sample`（ROCm/ATOM#2914），它没有 gfx1250 的配置，第一个请求就报 `FileNotFoundError`，等 [ROCm/aiter#8267](https://github.com/ROCm/aiter/pull/8267)（2026-11-21 挂上它的配置验证过 TP4 和 DEP4）。GSM8K 不受影响。DEP4 的 FP4 KV cache 已在 main（ROCm/ATOM#2989、ROCm/aiter#7407）。另外 DEP4 用的下面这些环境变量在 main 上没有代码读，等于没开：`ATOM_DSPARK_PROB_DRAFT`、`ATOM_DSPARK_BLOCK_VERIFY`（ROCm/ATOM#2724）、`ATOM_DSPARK_PROB_FUSED_CHAIN`（#2877）、`ATOM_DP_LOGITS_PEER_EXCHANGE`（#2882）、`AITER_MOE_LOC`（ROCm/aiter#7332 + ROCm/ATOM#3144），以及 `AITER_S1F_*`、`AITER_TDM_COMPACT_ROUTE_*`、`ATOM_PREFILL_ADMIT*`、`ATOM_ENGRAM_MLOCK`、`ATOM_HYI_*`、`ATOM_STEP_TIMER`（只在镜像的私有分支里）。c4（TP4）在 main 上能跑。

### server，c4（TP4）

命令取自镜像 `/app/endpoints-recipe-dsv41/serve_tp4.sh`，`TP4_CFG=c8`：

```bash
cd /app/ATOM
export HIP_VISIBLE_DEVICES=0,1,2,3
export ATOM_DSPARK_PROB_DRAFT=1 ATOM_DSPARK_BLOCK_VERIFY=1
export AITER_CUSTOM_AR_MIN_SIZE=131072 AITER_CUSTOM_AR_MAX_SIZE=8388608 ATOM_GC_THRESHOLD=20000,50,50 HSA_XNACK=1
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=1
export ATOM_MONO_ENABLE=1
export ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0    # TP4 hangs on gfx1250 with the default cap of 32, see below
python3 -u -m atom.entrypoints.openai_server --model /models/DeepSeek-V4.1-Flash --trust-remote-code \
  --host 0.0.0.0 --server-port 8000 -tp 4 \
  --kv_cache_dtype bf16 --index-cache-dtype fp8 \
  --max-num-seqs 64 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 --block-size 16 \
  --level 0 --method dspark --num-speculative-tokens 5 \
  --cudagraph-capture-sizes "[1,2,3,4,5,6,7,8,12,16,24,32,40,48,56,64]" \
  --disable-uvicorn-access-log
```

**2026-12-12 起 TP4 加 `ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0`**：[ROCm/ATOM#4402](https://github.com/ROCm/ATOM/pull/4402)（12-10 合入）把 prefill 时放到 side stream 上的 Engram UVA 查表限制为每层 32 个程序（在 MI355X DEP4 上调的值），之后 gfx1250 TP4 在 GSM8K 头几步 decode 卡死：4 个 TP rank 都停在 `Event.synchronize`，GPU 100%。设 0 恢复 #4402 之前的查表方式，只影响这个 prefill 重叠优化，Engram 照常工作。2026-12-12 在 20261212 镜像上：GSM8K 0.9727，c4 221.13 tok/s/GPU，0 失败（2026-12-05：221.18）。二分过程见 [`runs/20261212/deepseek-v4.1-flash/repro.md`](455-CI/runs/20261212/deepseek-v4.1-flash/repro.md)。DEP4 不受影响，不加。#4402 在 gfx1250 上修好后去掉这一行。

### server，c64（DEP4）

命令取自镜像 `/app/endpoints-recipe-dsv41/serve_dep4.sh`，`MAXSEQ=64`。三个 `AITER_CONFIG_*` 是调参表，只影响性能，指向 aiter 里的 CSV 和镜像 recipe 目录 `$R/configs` 下的 3 个 CSV；换成 aiter main 后某个文件不存在或 shape 重复时，把那一项删掉。2026-11-12 的 aiter main（`65714259c`）上这些文件都在。`AITER_CONFIG_GEMM_BF16` 原来还有 `$R/configs/dsv41_bf16_all_tuned.csv`，它和 aiter main 的 `model_configs/dsv41_bf16_tuned_gemm.csv` 有 6 个 gfx1250 shape 重复，aiter 合并时报 `Found 12 duplicate shape entries` 退出（2026-11-18、11-21），已删掉；这 6 个 shape 用 aiter 表里的行。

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
export AITER_CONFIG_GEMM_BF16="/app/aiter/aiter/configs/bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/dsr1_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/dsv3_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/flux2_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/glm47_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/glm53_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/glm53_flash_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/gptoss_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/inkling_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/kimi_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/kimik2_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/kimik3_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/llama405B_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/llama70B_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/minimax_m3_eagle_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/minimax_m3_mxfp4_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/muse_glimmer_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/q3vl_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen32B_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen38_flash_next_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen3_5_397b_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen3_8_27b_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen3_8_2p4t_a95b_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/qwen3_8b_bf16_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/wan22_bf16_tuned_gemm.csv"
export AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE="/app/aiter/aiter/configs/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$R/configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.minus_recipe9.csv:/app/aiter/aiter/configs/model_configs/dsv4_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/minimax_m3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter/aiter/configs/model_configs/kimik3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$R/configs/dsv41_dep4_dense_mx32_tuned.csv"
export AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE="/app/aiter/aiter/configs/batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:/app/aiter/aiter/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:$R/configs/dsv41_dep4_bmm_mx32_tuned.csv"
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

### gsm8k

**V4.1-Flash 的 GSM8K 按 InferenceX 的写法测（2026-12-08 起），不按指南 §3.3**：走 chat 接口加 chat template，和 SemiAnalysis InferenceX 上 V4.1-Flash 的 GSM8K 是同一个口径，数可以直接对比。命令取自 [SemiAnalysisAI/InferenceX `7e5bf5b5a`](https://github.com/SemiAnalysisAI/InferenceX/blob/7e5bf5b5a26f021510ce2c0a824852c99e141402/inferencex-e2e/infx/bench/eval/lm_eval.py)（Apache-2.0），在测试容器里跑：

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

和指南 §3.3（`local-completions`、3-shot、不套 chat template）不同的地方：
- 走 `/v1/chat/completions`，由 server 套 chat template。ATOM 对 V4.1 默认开 thinking（reasoning effort 默认 high），这里不另设。
- InferenceX 自己的 `gsm8k.yaml`：5-shot，每题要求最后一行写 `#### [number]`；打分前去掉逗号、`$` 和末尾的句号。任务名仍是 `gsm8k`，`exact_match,strict-match` / `exact_match,flexible-extract` 两个分数照常读。
- `max_tokens` 是 min(上下文 − 4096, 16384)，V4.1 的上下文是 1048576，所以是 16384；temperature 0。
- InferenceX 的 `sitecustomize.py` 在 `content` 为空时改读 `reasoning_content`。lm-eval 固定在 `b315ef3`（0.4.9.2）。
- `num_concurrent` 在 InferenceX 里是那个点的并发，这里用 64。
- 前面加 `HF_HUB_OFFLINE=0`（镜像 ENV 里是 1），装 lm-eval 和下载两个文件也要能连外网。

**12-08 之前的 V4.1 GSM8K 都是指南 §3.3 的口径**（约 0.92，和官方 Base 模型 8-shot 的 93.0、ATOM CI 的基线 0.9224 是同一类数），和这里的数不能直接比，跨这个日期比较时要换算口径。同一镜像、同一 server 上两种口径的对照（2026-12-08，e15-06，`gfx1250-atom-ci455-20261205`，strict-match / flexible-extract）：

| server | InferenceX 口径（现在用的） | 指南 §3.3 口径（2026-12-05 CI） |
|---|---|---|
| c4 TP4 | 0.9750 / 0.9742（1286 / 1319） | 0.9174 / 0.9189 |
| c64 DEP4 | 0.9735 / 0.9727（1284 / 1319） | 0.9196 / 0.9196 |
| InferenceX 自己的一次（eval 12787） | 0.9757（1287 / 1319） | — |

### bench

按通用约定的 MLPerf Endpoint 命令：`SERVED_NAME=/models/DeepSeek-V4.1-Flash`，`TOKENIZER=<宿主机上的模型目录>/DeepSeek-V4.1-Flash`，`SERVER=127.0.0.1:8000`。c4 和 c64 的 server 不同（见上），bench 命令相同。

**2026-12-27 起采样参数用 V4.1 的官方 DSV4 配置**：即 client 自带的 `examples/10_Agentic_Inference/dsv4_agentic_benchmark.yaml`（ruleset `mlperf-endpoints-v1.0-2026-10-C1-A`）的 `model_params`。3,043 tok/s/GPU 的目标值所在的镜像 `gfx1250-atom-dsv41-pd-20261119` 也用这组参数：`/app/endpoints-recipe-dsv41/run_ep.py:35` 拿 client（`d3c57f2`）的这个 yaml 做配置，`mkcfg.py:12` 只改其中的模型名和 tokenizer，那个 yaml 第 12–19 行就是下面这组采样参数（`README_hyi4752.md:79-80` 也写明了）。跑通用 bench 之前先设：

```bash
TOP_P=0.95
MODEL_PARAMS_EXTRA='  top_k: 0
  chat_template_kwargs:
    thinking: true
    reasoning_effort: max'
```

跑完 V4.1 的 bench 后 `unset TOP_P MODEL_PARAMS_EXTRA`（或在子 shell 里设、在同一个子 shell 里跑），别的模型不能带着它们跑。这组参数只随 bench 请求下发，不改 server 命令，所以 GSM8K 不受影响。它会改变负载：`reasoning_effort: max` 让每轮输出接近翻倍，10 分钟内完成的轮数变少，prefill 的工作量下降，吞吐因此上升，单个 token 的速度并没有变快。2026-12-27 在 e15-07 上用 20261226 镜像做了对比，每组都重启 server，数据在 `runs/20261227/deepseek-v4.1-flash/ab_bench_config/`：

| Run | Point | Sampling | Client tok/s/GPU | Server generated tok/s/GPU | Output tokens per turn | Turns in 10 min | TPOT p50 (ms) | Inline accuracy |
|---|---|---|---|---|---|---|---|---|
| cur-a-c64 | c64 DEP4 | recipe (old) | 2399.44 | 2262.62 | 510.0 | 11459 | 2.127 | 0.5544 |
| off-a-c64 | c64 DEP4 | official | 2994.71 | 2912.04 | 964.1 | 7692 | 2.198 | 0.5385 |
| off-b-c64 | c64 DEP4 | official | 3008.94 | 2927.29 | 978.5 | 7636 | 2.205 | 0.5452 |
| tp4-cur-c4 | c4 TP4 | recipe (old) | 218.98 | 203.79 | 471.8 | 1120 | 1.471 | 0.5356 |
| tp4-off-c4 | c4 TP4 | official | 244.73 | 239.03 | 809.0 | 737 | 1.521 | 0.5224 |

官方配置下 c64 两次的均值是 3,001.82 tok/s/GPU，达到 3,043 的 98.6%；两次相差 0.5%。和旧配置比：client 吞吐 +25.1%，server 自己统计的生成吞吐 +29.0%，每轮输出 +90.5%，完成轮数 −33.1%，TPOT p50 +3.5%。c4 是 244.73 tok/s/GPU（+11.8%），TPOT p50 +3.4%；c4 原来的目标 228 是 2026-11-25 用旧采样测的，不和新序列比：`perf_target.csv` 里 c4 的目标值因此留空（报告里显示 `—`），等用官方采样重测后再填。server 统计的生成量和 client 一起上升，说明不是计数口径的差别。

按新参数测出的数从 2026-12-27 起是一个新序列，不和之前的 V4.1 数直接比。

### 参考值

2026-11-12，同一台机器，用统一前的 bench 写法测的（镜像里的 client `d3c57f2`、dsv4 yaml 的采样参数、一条 chat 请求做 warmup）：

| | GSM8K flexible / strict | tok/s/GPU | E2E avg interactivity | inline 精度 |
|---|---|---|---|---|
| c4 TP4，main（ATOM `f7b8962fd`、aiter `65714259c`） | 0.9196 / 0.9196 | 274.51（1098.06 ÷ 4） | 502.76 | 0.5061 |
| c4 TP4，`gfx1250-atom-20261111` 原样 | 0.9219 / 0.9212 | 283.92（1135.67 ÷ 4） | 531.07 | 0.5106 |
| c64 DEP4，`gfx1250-atom-20261111` 原样 | 0.9196 / 0.9196 | 3,098.08（12,392.34 ÷ 4） | 317.68 | 0.5477 |

每个点只跑了一次。inline 精度是 client 自带的 agentic 打分，`run_ep.py` 的门槛是 0.5236；c4 十分钟只评到约 700 个 turn。

---

## DeepSeek-V4-Pro

- 场景：8K/1K；GPU：4（1 tray x 1P4G）
- 并行：注意力 DP4（DP attention），MoE EP4（MegaMoE）；FP8 KV cache，FP4 index cache；不开 prefix cache
- MODEL_PATH：`/models/DeepSeek-V4-Pro`（[`deepseek-ai/DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) @ `b5968e9190ef611bbf34a7229255be88a0e937c1`，455-CI 固定用它）；PORT：`8000`。2026-11-12 摸底测的是另一份 `DeepSeek-V4-Pro-0813`（config 多 `dspark_*` 字段，attention 权重的类型和 shape 相同），下面的报错是在那份上看到的

**当前 main 上跑不起来，预期记 N/A；`gfx1250-atom-20261111` 原样镜像同样跑不起来**：加载权重后录 CUDA graph 时，4 个 rank 都在 `layers.1.attn` 的 `wqkv_a` 上报 `IndexError: tuple index out of range`，位置是 aiter 的 FlyDSL gfx1250 mxfp8 GEMM（`aiter/ops/flydsl/mxfp8_bpreshuffle_gemm_gfx1250.py:411` → `kernels/tensor_shim.py:336`）。[ROCm/aiter#7178](https://github.com/ROCm/aiter/pull/7178)（已合入 main）给 `launch_gemm_a8w8` 加了带默认值的参数 `arg_scale_out`，dense mxfp8 的调用方没跟着改，少传参数，同一个 kernel 第二次走缓存时越界。镜像里带的是这个 PR 的预合入版，所以也崩。脚本默认的 `FAKE_EPLB=1` 和 `FAKE_EPLB=0` 结果一样。

命令取自镜像 `/app/scripts/dsv4/serve_dsv4_ep4.sh`（默认 `FUSED=1 STAGE1=1 TRITON_MOE=0`），去掉 `FAKE_EPLB=1` 加的 `--fake-eplb --hf-overrides '{"num_hash_layers": 0}'`：假路由输出乱码，GSM8K 没法测。c4 和 c64 用同一个 server。

### server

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

### gsm8k

和指南 §3.3 不同的地方：加 `max_gen_toks=2048`（镜像里的 `/app/scripts/dsv4/eval_dsv4.sh`），前面加 `HF_HUB_OFFLINE=0`。

```bash
HF_HUB_OFFLINE=0 lm_eval --model local-completions \
  --model_args "model=/models/DeepSeek-V4-Pro,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,max_gen_toks=2048,tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1
```

### bench

按通用约定的 8K/1K 命令，`MODEL_PATH=/models/DeepSeek-V4-Pro`，`PORT=8000`。

### 参考值

还没有：2026-11-12 在 main 和 `gfx1250-atom-20261111` 上都没起来（见上）。

---

## Qwen-3.8 Flash

- 场景：8K/1K；GPU：1（1 card）
- 并行：TP1；MTP，每步 3 个草稿 token，草稿层的 MoE 专家在线量化成 MXFP4；FP8 KV cache，BF16 index cache，block 16；开 prefix cache
- MODEL_PATH：`/models/Qwen3.8-Flash-Next-Quark-MXFP4`（[`amd/Qwen3.8-Flash-Next-Quark-MXFP4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4) @ `b71e28afcd4b43add751159862235035613a58ab`）；PORT：`8000`。仓库里带 MTP 层（`mtp.layers.0.*`），`--method mtp` 不用另配草稿模型

**main 上还缺 [ROCm/aiter#8295](https://github.com/ROCm/aiter/pull/8295)**（登记在 [`455-CI/pending_fixes.csv`](455-CI/pending_fixes.csv)）。gfx1250 上跑 Qwen3.8 需要的修复 [ROCm/ATOM#3225](https://github.com/ROCm/ATOM/pull/3225) 和性能调优 [ROCm/aiter#7847](https://github.com/ROCm/aiter/pull/7847) 已在 2026-11-16、11-17 合入 main。aiter#7847 的调优表里有 17 行 gfx1250 BF16 GEMM 走 hipBLASLt（`libtype=torch`），同一张卡上有别的队列在跑时（ATOM 每一步的 D2H 拷贝就是），这个 hipBLASLt kernel 会用错操作数：GPU page fault，地址很小（2026-11-18 的 `0x4e2000`），或者结果里整块 16 行是错的。aiter#8295 把这 17 行换成 Triton，Triton 在这些形状上也快 2.5–11 倍（8K/1K c64 吞吐 +10.9%）。合入前在 main 上可能出这个 fault，跑挂时按指南 §3.7 用这个 PR 作说法。

命令由 Qwen3.8 的开发同事提供（2026-11-13），按 455-CI 的规矩改了四处，其余参数原样：
- 去掉 `PYTHONPATH=/workspace/ATOM`：那是开发机上的 ATOM checkout，455-CI 只用镜像里 `/app/ATOM` 的 main；
- 模型换成 HF 上的 `amd/Qwen3.8-Flash-Next-Quark-MXFP4`（原命令用的是开发机上的 `/home/memin/model/Qwen3.8-Flash-Next-Quark-MXFP4-ATOM-MTP`），放在容器里的 `/models/...`，`--served-model-name` 跟着换，两者保持一样；
- `python` 换成 `python3`：镜像里 ATOM 装在系统 Python 上，其他模型的命令也都用 `python3`；
- 加 `HIP_VISIBLE_DEVICES=0`：只给它 1 张卡（指南 §3.2）。

**`--spec-decode-acceptance-length 2.32` 只能用在性能测试。** 它让 MTP 的平均接受长度固定为 2.32，不看草稿和目标模型是否一致；打开时 server 返回的每个 token 文本都是 `synthetic `，吞吐和时延照常统计。所以：
- GSM8K 要单独起一个不带这一项的 server，测完停掉，再用下面的完整命令起 server 测 c4 和 c64；
- 性能是在接受长度固定为 2.32 下测的，不反映真实的接受率。`perf.csv` 的 `note` 写 `forced MTP acceptance length 2.32`。

### server

```bash
HIP_VISIBLE_DEVICES=0 ENABLE_CK=0 GPU_ARCHS=gfx1250 \
ATOM_MOE_GU_ITLV=1 ATOM_GDN_STATE_MIDSTEP=1 \
python3 -m atom.entrypoints.openai_server \
  --model /models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --served-model-name /models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code \
  -tp 1 \
  --max-num-seqs 160 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.95 \
  --enable_prefix_caching \
  --timeout-keep-alive 60 \
  --method mtp \
  --num-speculative-tokens 3 \
  --spec-decode-acceptance-length 2.32 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.0.mlp.experts*":"mxfp4"}}' \
  --kv_cache_dtype fp8 \
  --index-cache-dtype bf16 \
  --block-size 16 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128]'
```

### gsm8k

先用上面的命令去掉 `--spec-decode-acceptance-length 2.32` 起 server，其余不变。测完按指南 §3.2 第 4 步停掉 server，再用完整命令起 server 测性能。

Qwen-3.8 Flash 先思考再回答，要走 chat 接口：chat template，5-shot，`max_tokens=12288`，任务定义用 Qwen3.8 开发同事测 known-good 时的 `qwen38_gsm8k.yaml`（题目后要求最后一行写 `#### <数字>`）。指南 §3.3 的 `local-completions` 3-shot 不套 chat template，生成上限是 lm_eval 默认的 256 token，思考常常写不完。2026-11-19 同一个镜像（`gfx1250-atom-ci455-20261118`）、同一个 server 上，§3.3 的命令只有 0.4754，换成下面的命令是 0.9795，和开发分支上测的 0.978 一致。

按指南 §3.3 的流程测（`wait_infer_drain.sh` 盯 server、读分数都不变），把其中的 `lm_eval` 换成下面两条：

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

few-shot 数写在 yaml 里，命令行不再给 `--num_fewshot`。1319 题在 65 并发下约 4 分钟。accuracy.csv 的 `num_fewshot` 写 `5`。

### bench

按通用约定的 8K/1K 命令，`MODEL_PATH=/models/Qwen3.8-Flash-Next-Quark-MXFP4`，`PORT=8000`。

---

## Qwen3.6-35B-A3B

- 场景：MLPerf Endpoint；GPU：4（1 tray x 1P4G）
- 并行：注意力 DP4（DP attention），MoE TP4（`perf.csv` 里记作 `dp4tp4`）；MTP，每步 3 个草稿 token，草稿层的 MoE 专家在线量化成 MXFP4；FP8 KV cache，block size 用默认的 16（镜像是 128，见下面的「2026-12-07 去掉 `--block-size 128`」）
- MODEL_PATH：`/models/Qwen3.6-35B-A3B-MXFP4`；PORT：`8000`。**权重用 `Qwen3.6-35B-A3B-BF16-MXFP4`**，挂到这个路径：AMD 内部的 checkpoint，不在 Hugging Face 上。它是 [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) @ `995ad96eacd98c81ed38be0c5b274b04031597b0` 用 AMD Quark 做的 MXFP4 训练后量化，只量化路由专家，其余都是 BF16 原值；做法记在目录里的 `QUANTIZATION.md`。负责人 Vinayak Gokhale（`vigokhal`），要拷贝找他。455-CI 的 GSM8K 从 2026-12-09 起、性能从 2026-12-13 起都用它（`455-CI-BKC-reference.md` §5.8）。检查值（2026-12-19 在 e15-07 上算的，不含 `.cache/` 下的下载记录）：

  ```bash
  cd Qwen3.6-35B-A3B-BF16-MXFP4
  find . -type f -not -path './.cache/*' | wc -l                                       # 40：26 个 shard、13 个配置和 tokenizer 文件、QUANTIZATION.md
  find . -type f -not -path './.cache/*' -printf '%s\n' | awk '{s+=$1} END {print s}'  # 24630680849
  sha256sum model.safetensors.index.json   # 4b737f134b6f26dc0ab8e8df86235f4376d3a9905b1ffc6e7f309f953dd471be
  ```

  `QUANTIZATION.md` 提到的 `checksums_bf16_mxfp4.sha256` 不在这个目录里。

  **不要用名字相近的 `Qwen3.6-35B-A3B-MXFP4`**：e15-07 上的 `/data/Qwen3.6-35B-A3B-MXFP4` 是 2026-11-06 用 `hf download` 下的另一个 checkpoint（HF commit `95a723d08a9490559dae23d0cff1d9466213d989`，42 个 shard），这份 recipe 原来写的 `Qwen3.6-35B-A3B-MXFP4.tar.xz`（SHA-256 `63a4d90ce6fdb648f09bf0ea66489b66a91bf57321a408ecf871b6025660e90e`，114 个文件，24629961488 字节）的检查值也和它对得上。同一个 20261212 镜像上它的 GSM8K 是 0.8226 / 0.9151（BF16-MXFP4 是 0.8741 / 0.9447），c4 / c64 是 101.76 / 1137.80 tok/s/GPU，不能和历史数据比。
  `config.json` 的 architectures 是 `Qwen3_5MoeForConditionalGeneration`，这是对的：Qwen3.6 沿用 3.5 的模型类。不要用名字相近的 `Qwen3.6-35B-A3B-MXFP4-experts-MXFP8-gemm-lmhead`，那是另一个 checkpoint。

命令取自 Qwen3.6 的 MLPerf 镜像 `rocm/fw-bringup-mlperf:gfx1250-atom-qwen-20261121`（ID `081131e3edff`）里 `/opt/qwen35/official/official_point.sh 64`，即 2026-11-22 那轮 sweep 的 c64 点；server 参数和环境变量是在不挂 GPU 的容器里截下来的（2026-12-04）。按 455-CI 的规矩改了这些，其余参数原样：
- 模型路径换成容器里的 `/models/Qwen3.6-35B-A3B-MXFP4`；`MORI_AMD_SMI_PATH` 换成 CI 镜像里的 `/opt/rocm/lib/libamd_smi.so.27`；`--disable_uvicorn_access_log` 改成 main 的拼法 `--disable-uvicorn-access-log`。
- `--kv_cache_dtype fp8_k4v4pt` 改成 `fp8`。`fp8_k4v4pt`（K 用 NVFP4、V 用按 token 缩放的 FP4，见镜像的 `points.tsv`）只在镜像的分支里，main 的选项是 `bf16`、`fp8`、`fp4`、`nvfp4`。main 上 MHA 的 unified attention（`atom/model_ops/attention_mha.py`）处理的是 `fp8`；`fp4`、`nvfp4` 能不能用于这个模型没查。
- 环境变量只留 main 上有代码读的（按变量名 `git grep` ATOM main `43d62ba04` 和 aiter main `95ee0ed96`）。脚本额外设的 109 个 `ATOM_*` / `AITER_*` 留了 15 个；去掉的 92 个只在镜像的分支里，main 上设了等于没开，按前缀分：`ATOM_MTP_*` 16 个、`ATOM_GDN_*` 8 个、`ATOM_FOLD_*` 8 个、`AITER_GFX12_*` 7 个、`AITER_GDN_*` 6 个、`ATOM_FUSED_*` 5 个，其余 42 个分在 22 个前缀里。另外去掉了镜像的 `PYTHONPATH`（指向它自带的 aiter、mori、FlyDSL）、main 上只有 EP 路径读的 `MEGA_DISPATCH_WIRE`、`ATOM_MORI_V2`、`ATOM_MEGA_STAGE1_FUSED`（这里不开 EP），以及只给脚本用的参数（`KV`、`MAXSEQ`、`SPEC` 等，已经体现在 server 参数里）。`ATOM_DISABLE_MORI_EP=1` 留着：不开 EP 它也起作用，DP attention 下镜像里装了 mori 时，`atom/model_ops/topK.py` 会关掉 shared expert 和 MoE 的融合，设成 1 才允许融合。
- **MoE 的并行方式和镜像不同**：镜像设了 `ATOM_DP_REPLICATE_EXPERTS=1` 和 `ATOM_DP_INDEPENDENT=1`，每张卡放全部专家，4 个 DP rank 各跑各的。这两个变量 main 上没有，同样的 `-tp 4 --enable-dp-attention` 在 main 上会把 MoE 按 TP4 切到 4 张卡（`atom/model_ops/moe.py` 把 DP 并进 TP），每层多出跨卡通信。所以这里的数字不能和 11-22 的 sweep 直接比。
- c4 和 c64 用同一个 server，即 c64 点的参数：镜像的 `points.tsv` 没有比 c64 更低的点。

**这套命令还没在 ATOM main 上跑过**（2026-12-04 写入）。第一场跑挂按指南 §3.7 处理。

MLPerf Endpoints 官方支持的就是 Qwen3.6-35B-A3B。2026-12-04 之前 455-CI 测的是 Qwen3.5-35B-A3B（slug `qwen-35b-a3b`，TP1，1 张卡），那些数据留在原 slug 下，不和这里的比。

### server

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 AITER_LOG_LEVEL=WARNING HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
export MORI_AMD_SMI_PATH=/opt/rocm/lib/libamd_smi.so.27 MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250
export HIP_FORCE_DEV_KERNARG=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 HSA_ENABLE_SDMA=1 HSA_USE_SVM=1 HSA_XNACK=1 HSA_NO_SCRATCH_RECLAIM=1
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

`--enable-dp-attention` 把 `-tp 4` 改成 4 个 DP rank，`--max-num-seqs` 是每个 rank 的上限：c64 平均每个 rank 16 个。

**2026-12-21 加 `HSA_NO_SCRATCH_RECLAIM=1`**：不加时 ROCr 每次 NCCL kernel（每个线程要 3600 B scratch）用完就释放 scratch、下一次再申请，冷启动的第一次 forward 里偶发某个 XCC 漏读一个 AQL 包，server 卡在 warmup（e15-06，20261219 镜像：13 次冷启动卡 6 次）。加上后 12 次冷启动 0 次卡，decode ITL p50 降 28%（c4 13.13 → 9.44 ms），GSM8K 不变（4 次对照），代价是每卡多占约 2 GB 显存（KV 少 0.65%）。根因在 ROCr / CP 固件，这只是绕过。数据见 [startup_hang_20261220.md](455-CI/runs/20261219/qwen3.6-35b-a3b/startup_hang_20261220.md)。其他模型还没测，没有加。

**2026-12-07 去掉 `--block-size 128`**，用默认的 16，DP4 不变。main 上 block 128 有两个问题（[repro](455-CI/runs/20261205/qwen3.6-35b-a3b/repro.md)）：
- 不开 unified attention 时输出乱码（GSM8K 约 0.01）：attention 的 page 是 16，调度器的 block 要换算成多个 page，这条路径对这个模型算错，TP1 也复现，还没修。
- 开 `ATOM_USE_UNIFIED_ATTN=1` 时，空闲 DP rank 的 dummy step 以 0 个序列调用 unified attention，gfx1250 的 split rebalance reduce 读 `seqused_k[-1]`，GPU 访存越界。修复：[ROCm/ATOM#4275](https://github.com/ROCm/ATOM/pull/4275)（空闲 rank 不调用，2026-12-08 合入）；[ROCm/aiter#9359](https://github.com/ROCm/aiter/pull/9359) 已关闭，修复统一放在调用方，同 [ROCm/ATOM#4025](https://github.com/ROCm/ATOM/pull/4025)。挂上 #4275 后 DP4 + block 128 + unified attention + bf16 KV 的 GSM8K 是 0.8696 / 0.9401。main 的 unified attention 读不了逐 token 缩放的 FP8 KV，所以这条路要用 bf16 KV。

这条命令（默认 block，FP8 KV + aiter#9220）测过 GSM8K 0.8840 / 0.9431（2026-12-07，e15-07，Qwen3.6-35B-A3B-BF16-MXFP4 权重，`max_gen_toks=2048`）。CI 镜像带上 #4275 后，再看是否改回 block 128 + `ATOM_USE_UNIFIED_ATTN=1`（这条路在 main 上只能用 bf16 KV）。

2026-12-21 之前（不加 `HSA_NO_SCRATCH_RECLAIM=1`）DP4 启动偶尔卡在 warmup（2026-12-05 e15-06 一次，2026-12-07 e15-07 一次；e15-07 上另外 8 次冷启动都正常）：一个 rank 的主队列停在 NCCL 前的一个 AMD vendor 包上，其余 rank 在 collective 里等它。原因和现在的设置见上面「2026-12-21 加 `HSA_NO_SCRATCH_RECLAIM=1`」一段；万一还卡住，按 §3.7 停掉重跑。

2026-12-05 第一次在 main 上跑时改了两处：加 `ATOM_PA_FLYDSL=1`，去掉镜像脚本里的 `ATOM_USE_UNIFIED_ATTN=1`。main 上 FP8 KV cache 带逐 token 的缩放，unified attention 不支持，gfx1250 上 decode 只能走 FlyDSL paged attention；而 `ATOM_USE_UNIFIED_ATTN=1` 会让 decode 留在 unified attention 上（`attention_mha.py` 的 `_flydsl_may_take_decode`）。两处不改，server 启动时都会退出：`NotImplementedError: layer 3 cannot decode its per-token FP8 KV cache on this GPU: set ATOM_PA_FLYDSL=1` / `FlyDSL paged decode did not take this call`, `unified_attention cannot carry per-token KV scales, and there is no gluon fallback`。

**2026-12-05 的 main 上还跑不起来**：FlyDSL 0.5.5（ROCm/aiter#8460）改了 ROCDL 属性的写法，FlyDSL paged attention 的 FP8 decode kernel 编译失败（`MLIRError: Unable to parse attribute: "#rocdl<wmma_c_modifier none>"`，MiniMax-M3 也是这个原因）。修复是 [ROCm/aiter#9220](https://github.com/ROCm/aiter/pull/9220)（未合入）。

### gsm8k

按指南 §3.3，`MODEL_PATH=/models/Qwen3.6-35B-A3B-MXFP4`，`PORT=8000`，`--model_args` 里加 `max_gen_toks=2048`。Qwen3.6 先输出一个空的 `<think></think>` 再写推理，默认 256 个 token 会截掉一部分答案：2026-12-05 同一个 TP1 server 上，256 时 flexible 0.6270、strict 0.5967，2048 时 0.8620、0.9469。

### bench

按通用约定的 MLPerf Endpoint 命令：`SERVED_NAME=/models/Qwen3.6-35B-A3B-MXFP4`，`TOKENIZER=<宿主机上 Qwen3.6-35B-A3B-BF16-MXFP4 的目录>`，`SERVER=127.0.0.1:8000`。

### 参考值

镜像原样跑的 c64（2026-11-22，正式时长，测量窗口 3,570 s，不是 10 分钟）：12,609.2 tok/s，即 3,152.3 tok/s/GPU（÷ 4）；inline 精度 0.5615。MoE 的并行方式和这里不同，只用来判断量级。
