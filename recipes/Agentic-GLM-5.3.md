# GLM-5.3 AgentX Recipe on MI355X

This recipe runs the SemiAnalysis/Weka AgentX replay workload against
GLM-5.3 (MXFP4 experts, FP8 attention) with ATOM on one 8x MI355X node. It
covers the standalone single-node deployment at three concurrency points: C1,
C2 and C24.

**GLM-5.3 runs on ATOM main plus the out-of-tree
[plugin_poc](https://github.com/aifw-kernel-poc/plugin_poc) package.** The
GLM-5.3 specific decode work does not live in ATOM; plugin_poc loads it through
ATOM's extension points (`ATOM_EXTENSIONS`, `atom/extensions.py`) and a recipe
file per concurrency point. Every command and number below uses both. ATOM and
AITER themselves are unpatched.

All points use:

- `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (attention weights are block FP8 as shipped;
  no online re-quantization)
- TP8 on 8x MI355X (`gfx950`); C24 adds decode context parallel 8
- FP8 KV cache, FP4 index cache, 64-token blocks, native prefix caching
- MTP with three draft tokens, forced acceptance length 2.94 (the InferenceX
  golden AL for GLM-5.3 at depth 3) for performance runs
- the AgentX workload: public dataset `semianalysis_cc_traces_weka_062126`,
  3,600 s per point

## What plugin_poc adds

| Point | plugin_poc recipe | What it serves | `ATOM_MONO_ENABLE` |
|---|---|---|---|
| C1 | `recipes/glm53/tp8-c1` | GLM mono decode for every MoE layer and the MTP draft layer (block-FP8 attention read as stored), plus AITER's adaptive top-k for the DSA indexer decode | `1` |
| C2 | `recipes/glm53/tp8-c2` | the same as C1 for one or two requests per step | `1` |
| C24 | `recipes/glm53/tp8-c24` | the adaptive top-k only; mono is off because it does not serve decode context parallel | `0` |

Everything else (scheduler, prefill, KV and index caches, MTP, DCP) is ATOM
main's own code. A recipe is fixed for the life of the process: to change
points, restart the server.

## 1. Environment

| Item | Value |
|---|---|
| Hardware | 8x MI355X (`gfx950`) |
| Docker image | `rocm/atom-dev:nightly_202612070634` |
| Image digest | `sha256:5035759e31cc664274c45dc85a82d1e4dc31bfe26331dff250a0e7532d2ac999` |
| ATOM | `main` at `68f3f4992e5c6730ef60810e8d956428ce23297c` (the commit every result below was measured on), served from a checkout on `PYTHONPATH` |
| AITER | the image's (it already carries `aiter.plugin`) |
| plugin_poc | `f58ed8c0745be1161f385a3f70388cc968578ff2` |
| Model | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` |

```bash
docker run -it --name glm-5.3-agentx --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /path/to/models:/models:ro \
  rocm/atom-dev:nightly_202612070634 bash
```

Inside the container, fetch ATOM main and plugin_poc and register the plugin's
entry points (`atom.extensions` for ATOM, `aiter.plugins` for AITER):

```bash
export ATOM_DIR=/workspace/ATOM
export PLUGIN_DIR=/workspace/plugin_poc

git clone https://github.com/ROCm/ATOM.git "${ATOM_DIR}"
git -C "${ATOM_DIR}" checkout 68f3f4992e5c6730ef60810e8d956428ce23297c
git clone https://github.com/aifw-kernel-poc/plugin_poc.git "${PLUGIN_DIR}"
git -C "${PLUGIN_DIR}" checkout f58ed8c0745be1161f385a3f70388cc968578ff2

pip install --no-deps --no-build-isolation -e "${PLUGIN_DIR}"
export PYTHONPATH="${ATOM_DIR}"

# A new ATOM tree or a new recipe changes what gets compiled.
rm -rf "${HOME}/.cache/atom/"*

# Optional: validate a recipe on CPU before the launch.
python3 -m core.host.plugin_recipe "${PLUGIN_DIR}/recipes/glm53/tp8-c1"
```

## 2. Start the Server

Start a fresh server for each concurrency point.

| Concurrency | Parallelism | `--max-num-seqs` | `--cudagraph-capture-sizes` | `--gpu-memory-utilization` | Mono |
|---|---|---:|---|---:|---|
| C1 | TP8 | 1 | `[1]` | 0.95 | on |
| C2 | TP8 | 4 | `[1,2,4]` | 0.95 | on |
| C24 | TP8 + DCP8 | 48 | `[1,2,4,8,12,...,48]` (step 4) | 0.90 | off |

Shared by all points: `--kv_cache_dtype fp8 --index_cache_dtype fp4
--block-size 64 --enable_prefix_caching --max-num-batched-tokens 16384
--method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.94`.

C24 runs at memory utilization 0.90, not 0.95: at 0.95, 4 of 7 hour-long runs
stalled or ran out of memory in the indexer top-k all-gather; at 0.90, 5 of 5
were clean at the same throughput.

The environment below must match the recipe's `env` block. plugin_poc refuses
to start when the server environment sets one of these keys to a different
value.

```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_EXTENSIONS=plugin_poc
export PLUGIN_POC_ARM=plugin

EXTRA_ARGS=()
case "${CONC}" in
  1)
    RECIPE=tp8-c1; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=1
    CUDAGRAPH_CAPTURE_SIZES='[1]'; GPU_MEM_UTIL=0.95
    ;;
  2)
    RECIPE=tp8-c2; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=4
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4]'; GPU_MEM_UTIL=0.95
    ;;
  24)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=48
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,36,40,44,48]'; GPU_MEM_UTIL=0.90
    EXTRA_ARGS=(--decode-context-parallel-size 8)
    ;;
  *)
    echo "Unsupported CONC=${CONC}" >&2
    exit 2
    ;;
esac
export ATOM_MONO_ENABLE
export PLUGIN_POC_RECIPE="${PLUGIN_DIR}/recipes/glm53/${RECIPE}/serve.json"

python3 -m atom.entrypoints.openai_server \
  --model "${MODEL_DIR}" \
  --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --server-port 8000 \
  --tensor-parallel-size 8 \
  "${EXTRA_ARGS[@]}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --enable_prefix_caching \
  --max-num-batched-tokens 16384 \
  --kv_cache_dtype fp8 \
  --index_cache_dtype fp4 \
  --block-size 64 \
  --method mtp \
  --num-speculative-tokens 3 \
  --spec-decode-acceptance-length 2.94 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --cudagraph-capture-sizes "${CUDAGRAPH_CAPTURE_SIZES}" \
  2>&1 | tee "server-glm-5.3-c${CONC}.log"
```

Check the server log before using a number:

- every point: one `extensions: loaded plugin_poc` line per TP rank (8). Without
  them the server ran ATOM alone, with no error.
- C1 and C2: `glm53-mono: GLM mono decode installed` on each rank and a
  `GLM-5.2 MonoKernel on: atom::glm53_mono_...` line, with no `MonoKernel off`
  or `fallback` line. A line naming `atom::glm5_mono_` means ATOM's own mono
  served, not the plugin's.
- C24: `MonoKernel off: switched off` is expected (mono is disabled on purpose).

### Forced Acceptance Semantics

`--spec-decode-acceptance-length 2.94` fixes the mean acceptance length; the
draft and the target verification still run. 2.94 is depth 3 of the InferenceX
golden AL file `glm-5.3-nvfp4__mtp__native__default-default.yaml`. This mode is
**performance-only**: remove the flag for GSM8K or any other accuracy run.

## 3. Run the AgentX Benchmark

The numbers below were taken with the InferenceX AgentX client
(`agentx-harness==1.0.14`). From an InferenceX checkout, against the server
above:

```bash
export CONC=${CONC:-1}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export OUTPUT_DIR=${OUTPUT_DIR:-results/glm-5.3-agentx-c${CONC}}
mkdir -p "${OUTPUT_DIR}"

env -u PYTHONPATH \
  CONC="${CONC}" DURATION=3600 AIPERF_EXPERIMENTAL_FAST=0 \
  FRAMEWORK=atom PRECISION=fp4 TP=8 GPU_COUNT=8 EP_SIZE=1 DP_ATTENTION=false \
  SPEC_DECODING=mtp IS_MULTINODE=false EVAL_ONLY=false KV_OFFLOADING=none \
  MODEL="${MODEL_DIR}" SERVED_MODEL_NAME=amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  MODEL_PREFIX=glm5.3 PORT=8000 \
  RESULT_DIR="${OUTPUT_DIR}" RESULT_FILENAME="agentx_c${CONC}" AGENTIC_OUTPUT_DIR="${OUTPUT_DIR}" \
  AIPERF_APPLY_CHAT_TEMPLATE=true \
  AIPERF_REQUIRED_SERVER_METRIC_PREFIX=atom: \
  AIPERF_SERVER_METRICS_URLS=http://localhost:8000/metrics \
  AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=0 \
  bash benchmarks/srt_agentic.sh 2>&1 | tee "${OUTPUT_DIR}/client.log"
```

The client installs the harness into its own virtual environment and runs:

```bash
agentx profile \
  --url http://localhost:8000 \
  --model amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tokenizer "${MODEL_DIR}" \
  --tokenizer-trust-remote-code \
  --concurrency "${CONC}" \
  --benchmark-duration 3600 \
  --server-metrics http://localhost:8000/metrics \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --apply-chat-template \
  --output-artifact-dir "${OUTPUT_DIR}/aiperf_artifacts"
```

Do not install `agentx-harness` into the server's Python environment.
`--model` on the client must equal the server's `--served-model-name`.

## 4. Accuracy

Restart the server without `--spec-decode-acceptance-length` (real MTP
verification) and run GSM8K through chat completions, 5-shot, greedy, with
`num_concurrent` equal to the point's concurrency:

```bash
export CONC=${CONC:-1}
python3 -m lm_eval \
  --model local-chat-completions \
  --apply_chat_template \
  --tasks gsm8k \
  --num_fewshot 5 \
  --model_args "model=amd/GLM-5.3-Quark-MXFP4-AttnFP8,base_url=http://localhost:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=${CONC},timeout=1800,tokenized_requests=False,max_length=1048576" \
  --gen_kwargs max_tokens=16384,temperature=0
```

The chat template opens a thinking block, so every answer carries its full
reasoning; allow for long outputs at C1.

## 5. Results

AgentX, 3,600 s per point, MI355X TP8, plugin_poc `f58ed8c0`, forced AL 2.94.
P90 interactivity and E2E-normalized interactivity are in tok/s/user (higher is
better). Every number is ATOM main `68f3f4992e` (2026-12-17), set up as in
sections 1-3; each row is one hour on one node.

| Concurrency | Configuration | P90 interactivity | E2E-norm | SGLang on MI355X (InferenceX public), P90 | ATOM vs SGLang |
|---|---|---:|---:|---:|---:|
| C1 | TP8, mono, MTP3 | 391.96 | 176.55 | 385.4 | +1.7% |
| C2 | TP8, mono, MTP3 | 309.87 | 174.26 | 306.2 | +1.2% |
| C24 | TP8 + DCP8, MTP3 | 73.76 | 58.93 | 40.6 | +81.7% |

- C24: five one-hour runs of main (`038724462` to `68f3f4992e`) on four nodes
  ranged from 73.05 to 74.48.
- The SGLang column is the public InferenceX number for GLM-5.3 on MI355X; it
  was not re-measured here.

Accuracy (GSM8K, C1 configuration, real MTP3 verification, all 1,319
questions, 5-shot chat completions):

| Filter | Value |
|---|---:|
| strict-match | 0.9742 |
| flexible-extract | 0.9742 |
