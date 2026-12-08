# 455-CI accuracy models on MI455 A0 (J07): recipe

Complete commands to run GSM8K for the 455-CI models that work on the J07 rack (MI455 A0). Each model section can be copied and run as it is.

The commands are [`455-CI-recipe.md`](455-CI-recipe.md) as of the `gfx1250-atom-ci455-20261128` image (ATOM `380aeb8a`, aiter `9da59281`), plus the changes A0 needs. Every result quoted was measured on J07 on 2026-12-01 and 2026-12-02. Times are Beijing time.

Since ROCm/ATOM#4193 the CI tests Qwen3.6-35B-A3B on 4 GPUs instead of Qwen3.5-35B-A3B on 1. Qwen3.6 has not been run on A0, so section 3 keeps the Qwen3.5 command that was measured.

## Status of the 8 models on A0

The table below gives the measured A0 GSM8K score next to the B0 score. B0 is the 455-CI run of 2026-11-28 on e15 with the same image. Scores are lm_eval GSM8K `exact_match,flexible-extract`.

| Model | GPUs | A0 status | A0 GSM8K | B0 GSM8K | Recipe |
|---|---|---|---|---|---|
| Qwen-3.8 Flash | 1 | Runs | 0.9780 | 0.9788 | [section 2](#2-qwen-38-flash) |
| Qwen3.5-35B-A3B (Qwen3.6 in the current CI) | 1 | Runs | 0.8726 | 0.8802 | [section 3](#3-qwen35-35b-a3b) |
| MiniMax-M3 | 4 | Runs | 0.9447 | 0.9454 | [section 4](#4-minimax-m3) |
| GLM-5.2 | 4 | Runs | 0.9666 | 0.9674 | [section 5](#5-glm-52) |
| Kimi-K3 | 8 (2 trays) | Runs | 0.9644 | 0.9697 | [section 6](#6-kimi-k3-two-trays) |
| DeepSeek-V4.1-Flash | 4 | Blocked: the ATOM MonoKernel needs 256 CUs, and A0 has 192 | — | 0.9287 | — |
| DeepSeek-V4-Pro | 4 | Blocked: aiter asm `mla_sparse_prefill_fp8_asm` is B0-only | — | fail | — |
| DeepSeek R1 | 4 | Blocked: aiter asm `mla_ps64_qh128_fp8_asm_fwd` is B0-only | — | 0.9560 | — |

---

## 1. One-time setup on each J07 tray

**Check the tray.** On the host:

```bash
sudo dmesg | grep -c 'SMU: No response'      # must be 0 (J07-04 failed this on 2026-12-02)
ls /sys/class/kfd/kfd/proc                     # only inb-node-agent may hold the GPUs
```

J07-15 lost its connection twice on 2026-12-01, and the RCCL and mori hangs of that day happened only there. Avoid it until it has been re-checked.

**Pull the image.** It is private on Docker Hub and takes 63.6 GB.

```bash
docker login
docker pull rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
# sha256:58d7808f5fbfdf020616ebfc421327e095e839d2b59d1b296861ff09dca8d2fd; ATOM 380aeb8a, aiter 9da59281
```

**Get the B0→A0 translation prefix.** ROCr on J07 reports `gfx1250` with ASIC revision 0, so every kernel loads as B0 code. The rocjitsu prefix translates it to A0 at load; without it, every answer is `!!!!`. The prefix is not in the image. Get it from the owner of the A0 translation, put it in `~/a0prefix`, then check it:

```bash
stat -c '%s %n' ~/a0prefix/lib/libhsa_hotswap_rocjitsu.so ~/a0prefix/lib/librocjitsu_gfx1250_b0_to_a0.so.0.3.0   # 129112, 8002216
ls ~/a0prefix/share/rocjitsu/translations/gfx1250-b0-a0/v1 | wc -l                                                # 1976
```

**Prepare the GSM8K data and tasks.** The HF API rate-limits J07's shared egress (HTTP 429), so lm_eval reads the dataset from local parquet files. These are `openai/gsm8k` at revision `740312add88f781978c0658806c59bc2815b9866`, the revision used in these runs. If the download below also gets 429 on the tray, fetch the two files on another machine and copy them over.

```bash
mkdir -p ~/gsm8k && cd ~/gsm8k
R=https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main
curl -fL -o train.parquet $R/train-00000-of-00001.parquet
curl -fL -o test.parquet  $R/test-00000-of-00001.parquet
```

`gsm8k_local.yaml` is lm_eval 0.4.13's built-in `gsm8k.yaml` with only the dataset source changed. Every model except Qwen-3.8 uses it.

```bash
cat > ~/gsm8k/gsm8k_local.yaml <<'EOF'
tag:
  - math_word_problems
task: gsm8k
dataset_path: parquet
dataset_kwargs:
  data_files:
    train: /gsm8k/train.parquet
    test: /gsm8k/test.parquet
output_type: generate_until
training_split: train
fewshot_split: train
test_split: test
doc_to_text: "Question: {{question}}\nAnswer:"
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
    - "Question:"
    - "</s>"
    - "<|im_end|>"
  do_sample: false
  temperature: 0.0
repeats: 1
num_fewshot: 5
filter_list:
  - name: "strict-match"
    filter:
      - function: "regex"
        regex_pattern: "#### (\\-?[0-9\\.\\,]+)"
      - function: "take_first"
  - name: "flexible-extract"
    filter:
      - function: "regex"
        group_select: -1
        regex_pattern: "(-?[$0-9.,]{2,})|(-?[0-9]+)"
      - function: "take_first"
metadata:
  version: 3.0
EOF
```

`qwen38_gsm8k_local.yaml` is the Qwen-3.8 task from the recipe, again with only the dataset source changed. The prompt asks for the answer on a last line `#### <number>`.

```bash
cat > ~/gsm8k/qwen38_gsm8k_local.yaml <<'EOF'
tag:
  - math_word_problems
task: gsm8k
dataset_path: parquet
dataset_kwargs:
  data_files:
    train: /gsm8k/train.parquet
    test: /gsm8k/test.parquet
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
```

**Add swap for the 4-GPU models.** This applies to MiniMax-M3, GLM-5.2 and Kimi-K3, on both K3 trays. A J07 tray has 250 GB of host RAM. On A0, each rank takes 51.7–60.1 GiB of host memory during RCCL initialisation, and without swap the OOM killer stops the ranks. Measured swap peaks were 141 GiB for MiniMax-M3 and 136 GiB on the busier Kimi-K3 tray.

```bash
sudo fallocate -l 192G /swapfile_a0 && sudo chmod 600 /swapfile_a0 && sudo mkswap /swapfile_a0 && sudo swapon /swapfile_a0
```

**At the end of the session:**

```bash
docker rm -f <container>; sudo swapoff /swapfile_a0 && sudo rm /swapfile_a0; docker logout
```

**Notes for every model below.**
- ATOM ignores SIGTERM. Stop a server with `pkill -9 -f openai_server; pkill -9 -f 'ATOM::'`, or remove the container.
- A model passes the gate when all of the following hold:
  - the answer is non-empty and has no `!!!!`;
  - `outcome=translated` appears in the server log;
  - no log line has a non-zero `translation_status`.

---

## 2. Qwen-3.8 Flash

- 1 GPU, port 8000.
- Weights: `amd/Qwen3.8-Flash-Next-Quark-MXFP4@b71e28afcd4b43add751159862235035613a58ab`.
- Measured on A0 (J07-10, 2026-12-01): GSM8K **0.9780**; B0 0.9788.
- For GSM8K the server runs **without** `--spec-decode-acceptance-length 2.32`. That flag makes every returned token `synthetic `, so it is for perf runs only.

```bash
# host
docker run -d --name qwen38 --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v <weights dir>:/models/Qwen3.8-Flash-Next-Quark-MXFP4:ro -v ~/a0prefix:/app/rjprefix:ro -v ~/gsm8k:/gsm8k \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
docker exec -it qwen38 bash
```

```bash
# inside the container
source /root/venv/atom-venv-gfx1250/bin/activate
export LD_LIBRARY_PATH=/app/rjprefix/lib:$LD_LIBRARY_PATH
export HSA_TOOLS_LIB=/app/rjprefix/lib/libhsa_hotswap_rocjitsu.so HSA_HOTSWAP_VERBOSE=1
rm -rf /root/.cache/atom/*

cat > /root/server.sh <<'EOF'
HIP_VISIBLE_DEVICES=0 ENABLE_CK=0 GPU_ARCHS=gfx1250 ATOM_MOE_GU_ITLV=1 ATOM_GDN_STATE_MIDSTEP=1 \
python3 -m atom.entrypoints.openai_server --model /models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --served-model-name /models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --host 0.0.0.0 --server-port 8000 --trust-remote-code -tp 1 --max-num-seqs 160 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95 --enable_prefix_caching \
  --timeout-keep-alive 60 --method mtp --num-speculative-tokens 3 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.0.mlp.experts*":"mxfp4"}}' \
  --kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 16 \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128]'
EOF
nohup bash /root/server.sh > /root/server.log 2>&1 &
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done; echo server ready

# gate
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"/models/Qwen3.8-Flash-Next-Quark-MXFP4","prompt":"The capital of France is","max_tokens":16,"temperature":0}'; echo
grep -c outcome=translated /root/server.log; grep 'translation_status=' /root/server.log | grep -vc 'translation_status=0'

# GSM8K: chat template, 5-shot, max_tokens 12288
pip show lm-eval >/dev/null 2>&1 || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q "lm-eval[api]==0.4.13"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lm_eval --model local-chat-completions --apply_chat_template \
  --tasks /gsm8k/qwen38_gsm8k_local.yaml \
  --model_args "model=/models/Qwen3.8-Flash-Next-Quark-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=,max_retries=5,num_concurrent=65,timeout=1800,tokenized_requests=False,max_length=16384" \
  --gen_kwargs max_tokens=12288,temperature=0,top_p=1 --output_path /root/gsm8k --log_samples
pkill -9 -f openai_server; pkill -9 -f 'ATOM::'
```

---

## 3. Qwen3.5-35B-A3B

- 1 GPU, port 8000.
- Weights: `amd/Qwen3.5-35B-A3B-MXFP4@2e19c6576db91e5d5a93455415619262218bf8a1`.
- Measured on A0: GSM8K **0.8726** at TP1 (J07-10, 2026-12-01) and again 0.8726 at TP4 (J07-16, 2026-12-02); B0 0.8802.
- **A0 change: `--gpu-memory-utilization 0.8`.** A0 has 288 GiB per GPU. At the default 0.9, CUDA graph capture needs 16 GiB but only 3.41 GiB is left, so it runs out of memory.

```bash
# host
docker run -d --name qwen35b --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v <weights dir>:/models/Qwen3.5-35B-A3B-MXFP4:ro -v ~/a0prefix:/app/rjprefix:ro -v ~/gsm8k:/gsm8k \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
docker exec -it qwen35b bash
```

```bash
# inside the container
source /root/venv/atom-venv-gfx1250/bin/activate
export LD_LIBRARY_PATH=/app/rjprefix/lib:$LD_LIBRARY_PATH
export HSA_TOOLS_LIB=/app/rjprefix/lib/libhsa_hotswap_rocjitsu.so HSA_HOTSWAP_VERBOSE=1
rm -rf /root/.cache/atom/*

cat > /root/server.sh <<'EOF'
HIP_VISIBLE_DEVICES=0 python3 -m atom.entrypoints.openai_server \
  --model /models/Qwen3.5-35B-A3B-MXFP4 \
  --tensor-parallel-size 1 --max-model-len 262144 --server-port 8000 \
  --gpu-memory-utilization 0.8 \
  --method mtp --num-speculative-tokens 3 \
  --online_quant_config '{"layer_quant_config":{"mtp.layers.*.mlp.experts":"mxfp4"}}'
EOF
nohup bash /root/server.sh > /root/server.log 2>&1 &
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done; echo server ready

# gate
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"/models/Qwen3.5-35B-A3B-MXFP4","prompt":"The capital of France is","max_tokens":16,"temperature":0}'; echo
grep -c outcome=translated /root/server.log; grep 'translation_status=' /root/server.log | grep -vc 'translation_status=0'

# GSM8K: completions, 3-shot
pip show lm-eval >/dev/null 2>&1 || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q "lm-eval[api]==0.4.13"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lm_eval --model local-completions \
  --model_args "model=/models/Qwen3.5-35B-A3B-MXFP4,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=65,max_retries=3,tokenized_requests=False,trust_remote_code=True" \
  --tasks /gsm8k/gsm8k_local.yaml --num_fewshot 3 --output_path /root/gsm8k --log_samples
pkill -9 -f openai_server; pkill -9 -f 'ATOM::'
```

---

## 4. MiniMax-M3

- 4 GPUs, API port 8890. Needs swap (section 1).
- Weights: `amd/MiniMax-M3-MXFP4` and the EAGLE3 draft `Inferact/MiniMax-M3-EAGLE3-GQA`.
- Measured on A0 (J07-06, 2026-12-02), verbatim recipe:
  - server ready after 1282 s; the GSM8K requests took 8.5 min;
  - GSM8K **0.9447** (strict-match 0.9303); B0 0.9454;
  - swap peaked at 141 GiB.

```bash
# host
docker run -d --name minimax --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v <weights dir>:/models/MiniMax-M3-MXFP4:ro \
  -v <draft dir>:/models/MiniMax-M3-EAGLE3-GQA:ro \
  -v ~/a0prefix:/app/rjprefix:ro -v ~/gsm8k:/gsm8k \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
docker exec -it minimax bash
```

```bash
# inside the container
source /root/venv/atom-venv-gfx1250/bin/activate
export LD_LIBRARY_PATH=/app/rjprefix/lib:$LD_LIBRARY_PATH
export HSA_TOOLS_LIB=/app/rjprefix/lib/libhsa_hotswap_rocjitsu.so HSA_HOTSWAP_VERBOSE=1
rm -rf /root/.cache/atom/*

cat > /root/server.sh <<'EOF'
export NCCL_IB_DISABLE=1 RCCL_IB_DISABLE=1 AITER_QUICK_REDUCE_QUANTIZATION=INT4 ATOM_FORCE_ATTN_TRITON=1
export ATOM_GC_THRESHOLD=20000,50,50 ATOM_PA_FLYDSL=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1 AITER_QUICK_REDUCE_CAST_BF16_TO_FP16=1
export ATOM_MONO_ENABLE=0
export ATOM_M3_INDEXER_CP=1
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
EOF
nohup bash /root/server.sh > /root/server.log 2>&1 &
until curl -sf http://127.0.0.1:8890/v1/models >/dev/null; do sleep 10; done; echo server ready

# gate
curl -s http://127.0.0.1:8890/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"/models/MiniMax-M3-MXFP4","prompt":"The capital of France is","max_tokens":16,"temperature":0}'; echo
grep -c outcome=translated /root/server.log; grep 'translation_status=' /root/server.log | grep -vc 'translation_status=0'

# GSM8K: chat template, 5-shot, few-shot as multi-turn
pip show lm-eval >/dev/null 2>&1 || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q "lm-eval[api]==0.4.13"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lm_eval --model local-chat-completions --apply_chat_template --fewshot_as_multiturn \
  --model_args "model=/models/MiniMax-M3-MXFP4,base_url=http://127.0.0.1:8890/v1/chat/completions,num_concurrent=32,max_retries=3,max_gen_toks=16384,tokenized_requests=False,trust_remote_code=True" \
  --tasks /gsm8k/gsm8k_local.yaml --num_fewshot 5 --output_path /root/gsm8k --log_samples
pkill -9 -f openai_server; pkill -9 -f 'ATOM::'
```

---

## 5. GLM-5.2

- 4 GPUs, port 8000. Needs swap (section 1).
- Weights: `amd/GLM-5.2-MXFP4@386bd0e4ec821f7b07975701cec3c3b953a5576a` (438 GB). Download it to the tray's local disk.
- Measured on A0 (J07-06, 2026-12-01): server ready after 971 s; GSM8K **0.9666** (strict-match 0.9666), and lm_eval took 22.5 min; B0 0.9674.
- The command below is the verbatim recipe. The measured run also set `RCCL_DDA_ENABLE=0 NCCL_PROTO=Simple`. That setting is dropped here: on healthy trays, MiniMax-M3, Kimi-K3, Qwen-35B at TP4 and the RCCL all_reduce UTs all passed without it.

```bash
# host
docker run -d --name glm --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v <weights dir>:/models/GLM-5.2-MXFP4:ro -v ~/a0prefix:/app/rjprefix:ro -v ~/gsm8k:/gsm8k \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
docker exec -it glm bash
```

```bash
# inside the container
source /root/venv/atom-venv-gfx1250/bin/activate
export LD_LIBRARY_PATH=/app/rjprefix/lib:$LD_LIBRARY_PATH
export HSA_TOOLS_LIB=/app/rjprefix/lib/libhsa_hotswap_rocjitsu.so HSA_HOTSWAP_VERBOSE=1
rm -rf /root/.cache/atom/*

cat > /root/server.sh <<'EOF'
export AITER_QUICK_REDUCE_QUANTIZATION=INT4 AITER_USE_FLYDSL_MOE_SORTING=1
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 HSA_OVERRIDE_GFX_VERSION=12.5.0
export ATOM_MOE_GU_ITLV=1 AITER_MLA_DECODE_PS1_FLYDSL=1 AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
export ATOM_LOADER_NUM_THREADS=4
cd /tmp
python3 -m atom.entrypoints.openai_server \
  --model /models/GLM-5.2-MXFP4 --server-port 8000 -tp 4 \
  --kv_cache_dtype fp8 --no-enable_prefix_caching \
  --online_quant_config '{"global_quant_config": "ptpc_fp8", "exclude_layer": ["lm_head", "model.embed_tokens", "*.mlp.gate", "*expert*"]}'
EOF
nohup bash /root/server.sh > /root/server.log 2>&1 &
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done; echo server ready

# gate
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"/models/GLM-5.2-MXFP4","prompt":"The capital of France is","max_tokens":16,"temperature":0}'; echo
grep -c outcome=translated /root/server.log; grep 'translation_status=' /root/server.log | grep -vc 'translation_status=0'

# GSM8K: chat template, 5-shot, max_tokens 16384
pip show lm-eval >/dev/null 2>&1 || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q "lm-eval[api]==0.4.13"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lm_eval --model local-chat-completions --apply_chat_template \
  --model_args "model=/models/GLM-5.2-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,timeout=1800,tokenized_requests=False,max_length=1048576" \
  --tasks /gsm8k/gsm8k_local.yaml --gen_kwargs max_tokens=16384,temperature=0,top_p=1 --num_fewshot 5 \
  --output_path /root/gsm8k --log_samples
pkill -9 -f openai_server; pkill -9 -f 'ATOM::'
```

---

## 6. Kimi-K3 (two trays)

- 8 GPUs over two trays (TP8, 4 per tray), port 8000 on node0. Both trays need swap (section 1).
- Weights: `moonshotai/Kimi-K3@f831ab66814297da540d832a5235f8e904f29d06`. A complete checkpoint has 96 `model-*.safetensors` shards. Check this with `ls <dir>/model-*.safetensors | wc -l` before starting: a partial copy only fails at load.
- Measured on A0 (node0 J07-06 + node1 J07-16, 2026-12-02), verbatim recipe:
  - the first cross-tray collective passed 7 min after launch;
  - loading took about 5 min from local disk and about 17 min from network storage;
  - server ready after 1831 s; the GSM8K requests took 10.5 min;
  - GSM8K **0.9644** (strict-match 0.9644); B0 0.9697.
- **A0 change: `ATOM_LOADER_PREFETCH=false`.** The recipe prefetches checkpoints for 1 TB trays, and J07 trays have 250 GB.
- The image sets `NCCL_SOCKET_IFNAME=lo` by default, and the commands below override it with the front-end NIC, the interface that carries node0's IP.

Set these on both trays first:

```bash
NODE0_IP=<node0 IP>                   # ip -4 -o addr on node0
NIC=<front-end NIC>                   # the interface that carries NODE0_IP
K3=<K3 weights dir>
docker run -d --name k3 --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v $K3:/models/Kimi-K3:ro -v ~/a0prefix:/app/rjprefix:ro -v ~/gsm8k:/gsm8k \
  rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261128
docker exec -it -e NODE0_IP=$NODE0_IP -e NIC=$NIC k3 bash
```

Inside the container on **both** trays:

```bash
source /root/venv/atom-venv-gfx1250/bin/activate
export LD_LIBRARY_PATH=/app/rjprefix/lib:$LD_LIBRARY_PATH
export HSA_TOOLS_LIB=/app/rjprefix/lib/libhsa_hotswap_rocjitsu.so HSA_HOTSWAP_VERBOSE=1
rm -rf /root/.cache/atom/*

cat > /root/server.sh <<'EOF'
: "${RANK0:?}" "${NODE0_IP:?}" "${NIC:?}"
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 GPU_ARCH_LIST=gfx1250 MORI_GPU_ARCHS=gfx1250 GPU_TARGETS=gfx1250
export HSA_OVERRIDE_GFX_VERSION=12.5.0 ENABLE_CK=0
export HSA_USE_SVM=1 HSA_ENABLE_SDMA=1 HSA_XNACK=1 ATOM_LOADER_NUM_THREADS=4
export ATOM_LOADER_PREFETCH=false                   # A0: 250 GB host RAM per tray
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
export NCCL_GRAPH_REGISTER=0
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
EOF
```

Start node0 first, then node1:

```bash
RANK0=0 nohup bash /root/server.sh > /root/server.log 2>&1 &      # on node0
RANK0=4 nohup bash /root/server.sh > /root/server.log 2>&1 &      # on node1
```

On node0, once the server is ready:

```bash
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done; echo server ready

# gate
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"moonshotai/Kimi-K3","prompt":"The capital of France is","max_tokens":16,"temperature":0}'; echo
grep -c outcome=translated /root/server.log; grep 'translation_status=' /root/server.log | grep -vc 'translation_status=0'

# GSM8K: chat template, 5-shot, max_tokens 12288; the tokenizer is the local checkpoint
pip show lm-eval >/dev/null 2>&1 || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q "lm-eval[api]==0.4.13"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lm_eval --model local-chat-completions --apply_chat_template \
  --tasks /gsm8k/gsm8k_local.yaml --num_fewshot 5 \
  --model_args "model=moonshotai/Kimi-K3,tokenizer=/models/Kimi-K3,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=32,timeout=1800,tokenized_requests=False,max_length=16384" \
  --gen_kwargs max_tokens=12288,temperature=0,top_p=1 --output_path /root/gsm8k --log_samples
```

Stop node0 and node1 with `pkill -9 -f openai_server; pkill -9 -f 'ATOM::'` in each container.

---

## 7. Known pitfalls on J07

- **Startup is slow on A0.** RCCL initialisation alone took 208–274 s in our runs; the slowness is attributed to the kernels being translated at load, which was not verified. A 4-GPU server log can stay quiet for that long after the `ModelRunner rank=...` lines.
- **`rocm-smi` GPU utilisation is wrong on A0.** An idle GPU shows 67–100 %. To see whether a GPU is idle or hung, use `rocgdb -p <rank pid> -batch -ex 'info dispatches'`. Rank processes are named `ATOM::TP<n>`.
- **Do not use `amd-smi reset`.** On J07-15 it reset only GPU 0 and left its SMU unresponsive; only a reboot fixed it.
- **Host OOM.** If a rank of a 4-GPU model disappears during start-up, check `sudo dmesg | grep -i 'out of memory'` and add swap.
- **torch GEMMs that go to hipBLASLt fail on A0.** The image has no `gfx1250v0` Tensile library, and such calls fail with `HIPBLAS_STATUS_INVALID_VALUE`. None of the models above hit this.
