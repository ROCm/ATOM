# GLM-5.3 AgentX Recipe on MI355X

This recipe runs the SemiAnalysis/Weka AgentX replay workload against
GLM-5.3 (MXFP4 experts, FP8 attention) with ATOM on MI355X, along one curve:
six single-node points at low concurrency and four prefill/decode
disaggregated (P/D, 1P1D on one node) points at high concurrency.

| Points | Deployment | GPUs | Code |
|---|---|---:|---|
| C1, C2 | single node, TP8, ATOM + plugin_poc | 8 | ATOM of section 1 + plugin_poc |
| C4, C6 | single node, TP4, ATOM + plugin_poc (AITER's adaptive top-k only) | 4 | ATOM of section 1 + plugin_poc |
| C8, C12 | single node, TP4, ATOM alone | 4 | ATOM of section 1 |
| C56, C96, C112 | P/D 1P1D: prefill TP1 x PP3 + decode TP4 x DCP4 | 7 | ATOM pull request [#4897](https://github.com/ROCm/ATOM/pull/4897) |
| C112 | P/D 1P1D: prefill TP1 x PP4 + decode DEP4 | 8 | ATOM pull request [#4897](https://github.com/ROCm/ATOM/pull/4897) |

Every point was measured for one hour; section 6 has the numbers. Between C12
and C56 the P/D points give more throughput per GPU at the same interactivity
than single-node TP4 + DCP4 at C16 or C24, so the curve has no single-node
point above C12.

Common to every point:

- `amd/GLM-5.3-Quark-MXFP4-AttnFP8`, attention weights read as stored (no
  online re-quantization)
- FP8 KV cache, FP4 index cache, 64-token blocks
- MTP with three draft tokens and a forced acceptance length of 2.94, the
  InferenceX golden value for GLM-5.3 at that depth
  ([`glm-5.3-nvfp4__mtp__native__default-default.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/glm-5.3-nvfp4__mtp__native__default-default.yaml))
- the AgentX workload: public dataset `semianalysis_cc_traces_weka_062126`,
  3,600 s per point

## What runs where (single node)

| Point | Decode path | plugin_poc recipe | `ATOM_MONO_ENABLE` |
|---|---|---|---|
| C1 | plugin_poc GLM mono decode for every layer of one request (MoE, the dense layers 0-2 and the MTP draft layer; block-FP8 attention read as stored), the indexer refresh in one prologue launch, AITER's long-row top-k provider for the DSA indexer's decode top-k | `recipes/glm53/tp8-c1-densemono-prologue-topklong` | `1` |
| C2 | the same mono decode and prologue for steps of one or two requests; the indexer's decode top-k split by rows: the long-row provider at 1 to 8 rows, AITER's adaptive kernel at 9 to 16; steps with more requests run ATOM's own decode | `recipes/glm53/tp8-c2-densemono-prologue-topklong` | `1` |
| C4, C6 | ATOM's own GLM mono decode (TP4, steps of one or two requests; larger steps run ATOM's decode), and AITER's adaptive top-k for the DSA indexer's decode top-k | `tp4-c4` (written in section 1; not in plugin_poc) | `1` |
| C8, C12 | ATOM's own GLM mono decode as at C4; AITER's default top-k | none (`ATOM_EXTENSIONS` unset) | `1` |

plugin_poc is an out-of-tree package that ATOM loads through its extension
points (`ATOM_EXTENSIONS`, `atom/extensions.py`), one recipe file per
deployment. It checks a recipe against the server's tensor parallel size and
CUDA graph mode. A recipe is fixed for the life of the process: to change
points, restart the server.

## 1. Environment (single node)

| Item | Value |
|---|---|
| Hardware | MI355X (`gfx950`), 8 GPUs per node |
| Docker image | `rocm/atom-dev:nightly_202612070634` |
| Image digest | `sha256:5035759e31cc664274c45dc85a82d1e4dc31bfe26331dff250a0e7532d2ac999` |
| ATOM | `main` at `89615400a94c8b9f6846c97798bb7f6b434f2d57` with two pull requests merged on top: [#4793](https://github.com/ROCm/ATOM/pull/4793) at `2576197396c15851d924eb260150c254fdcc2c1a` (fewer launches around the MTP draft steps; open) and [#4794](https://github.com/ROCm/ATOM/pull/4794) at `9ea85d65e106a7c550369a2a6ce9dad0da473a17` (skips the dense MLA work plan of an MTP verify step, which no sparse GLM-5.3 layer reads; merged into `main` since). Resulting tree `33ac949e53b10703b8b725956f2b6a51d507bc68`. Both changes are on by default; no environment variable. Served from a checkout on `PYTHONPATH` |
| AITER | the image's (it already carries `aiter.plugin`) |
| plugin_poc | `main` at `30b868d02399504ff954f6186e48e1964bf7f540` (2026-12-30), the commit that merged the last of plugin_poc pull requests 458, 462, 470, 467, 474 and 476 |
| Model | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` |

The one-hour runs used local builds of the plugin_poc pull requests named
above, made before they were merged: C1 and the third C2 run carried all six,
the first two C2 runs all but 476, and C4 / C6 all but 474 and 476 (474 and
476 change only the TP8 mono decode, which C4 / C6 do not load). Equivalence
of the merged code with those builds is expected, not measured.

```bash
docker run -it --name glm-5.3-agentx --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /path/to/models:/models:ro \
  rocm/atom-dev:nightly_202612070634 bash
```

Inside the container, build the ATOM tree, fetch plugin_poc and register the
plugin's entry points (`atom.extensions` for ATOM, `aiter.plugins` for AITER):

```bash
export ATOM_DIR=/workspace/ATOM
export PLUGIN_DIR=/workspace/plugin_poc

git clone https://github.com/ROCm/ATOM.git "${ATOM_DIR}"
cd "${ATOM_DIR}"
git fetch origin pull/4793/head pull/4794/head
git checkout 89615400a94c8b9f6846c97798bb7f6b434f2d57
git -c user.name=recipe -c user.email=recipe@localhost merge --no-edit 2576197396c15851d924eb260150c254fdcc2c1a
git -c user.name=recipe -c user.email=recipe@localhost merge --no-edit 9ea85d65e106a7c550369a2a6ce9dad0da473a17
git rev-parse 'HEAD^{tree}'   # 33ac949e53b10703b8b725956f2b6a51d507bc68
cd -

git clone https://github.com/aifw-kernel-poc/plugin_poc.git "${PLUGIN_DIR}"
git -C "${PLUGIN_DIR}" checkout 30b868d02399504ff954f6186e48e1964bf7f540

pip install --no-deps --no-build-isolation -e "${PLUGIN_DIR}"
export PYTHONPATH="${ATOM_DIR}"

# A new ATOM tree or a new recipe changes what gets compiled.
rm -rf "${HOME}/.cache/atom/"*
```

The C4 / C6 recipe is not in plugin_poc. Write it into the checkout; it names
no plugin_poc kernel, only AITER's adaptive top-k provider for the DSA
indexer's decode top-k (`top_k_per_row_decode`), and leaves the decode to
ATOM's own GLM mono:

```bash
mkdir -p "${PLUGIN_DIR}/recipes/glm53/tp4-c4"
cat > "${PLUGIN_DIR}/recipes/glm53/tp4-c4/serve.json" <<'EOF'
{
  "schema": "atom.plugin_recipe/2",
  "arch": "GlmMoeDsaForCausalLM",
  "strategy": "glm53-tp4-mono-topk",
  "note": "GLM-5.3 TP4 without decode context parallel: ATOM's own GLM mono decode (ATOM_MONO_ENABLE 1) plus AITER's adaptive top-k for the DSA indexer's decode top-k. No seam.",
  "graph": {
    "mode": "any"
  },
  "defaults": {
    "on_decline": "native",
    "allow_partition": true
  },
  "model_options": {
    "target_model_cls": "pp_models.glm53.model.GlmMoeDsaPluginForCausalLM"
  },
  "seams": {},
  "aiter": {
    "top_k_per_row_decode": [
      "topk-decode-adaptive-provider"
    ]
  },
  "env": {
    "AITER_QUICK_REDUCE_QUANTIZATION": "NONE",
    "AITER_USE_FLYDSL_MOE_SORTING": "1",
    "ATOM_MONO_ENABLE": "1"
  },
  "requires": {
    "atom_hook_api": ">=3,<4"
  },
  "runtime": {
    "expect": {
      "cudagraph_mode": "FULL"
    }
  }
}
EOF

# Optional: validate the recipes on CPU before the launch.
for r in tp8-c1-densemono-prologue-topklong tp8-c2-densemono-prologue-topklong tp4-c4; do
  python3 -m core.host.plugin_recipe "${PLUGIN_DIR}/recipes/glm53/${r}"
done
```

The measured runs used this file with a longer `note`; every other field is
as above.

## 2. Single Node: Start the Server (C1 to C12)

Start a fresh server for each concurrency point.

| Concurrency | Parallelism | plugin_poc recipe | Mono | `--max-num-seqs` | `--cudagraph-capture-sizes` | `--gpu-memory-utilization` |
|---|---|---|---|---:|---|---:|
| C1 | TP8 | `tp8-c1-densemono-prologue-topklong` | on (plugin_poc) | 1 | `[1]` | 0.95 |
| C2 | TP8 | `tp8-c2-densemono-prologue-topklong` | on (plugin_poc) | 4 | `[1,2,4]` | 0.95 |
| C4 | TP4 | `tp4-c4` | on (ATOM) | 8 | `[1,2,4,8]` | 0.95 |
| C6 | TP4 | `tp4-c4` | on (ATOM) | 12 | `[1,2,4,8,12]` | 0.95 |
| C8 | TP4 | none | on (ATOM) | 16 | `[1,2,4,8,12,16]` | 0.95 |
| C12 | TP4 | none | on (ATOM) | 24 | `[1,2,4,8,12,16,20,24]` | 0.95 |

`--max-num-seqs` is twice the concurrency at every point except C1. Shared by
all points: `--kv_cache_dtype fp8 --index_cache_dtype fp4 --block-size 64
--enable_prefix_caching --max-num-batched-tokens 16384 --method mtp
--num-speculative-tokens 3 --spec-decode-acceptance-length 2.94`.

A TP4 instance uses four GPUs. Every TP4 number in section 6 was taken with one
instance on the node and the node's other four GPUs idle; two instances on one
node (`GPUS=0,1,2,3 PORT=8000` and `GPUS=4,5,6,7 PORT=8001 ENGINE_PORT=8106`,
the engine's internal port must differ between instances) share the host's
CPUs and were not measured together.

The environment below must match the recipe's `env` block where a recipe is
loaded: plugin_poc refuses to start when the server environment sets one of
its keys to a different value.

```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}
export TP=${TP:-8}
export PORT=${PORT:-8000}
export ENGINE_PORT=${ENGINE_PORT:-8006}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_USE_FLYDSL_MOE_SORTING=1
export ATOM_MONO_ENABLE=1

RECIPE=
case "${TP}:${CONC}" in
  8:1)
    RECIPE=tp8-c1-densemono-prologue-topklong; MAX_NUM_SEQS=1
    CUDAGRAPH_CAPTURE_SIZES='[1]'
    ;;
  8:2)
    RECIPE=tp8-c2-densemono-prologue-topklong; MAX_NUM_SEQS=4
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4]'
    ;;
  4:4)
    RECIPE=tp4-c4; MAX_NUM_SEQS=8; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8]'
    ;;
  4:6)
    RECIPE=tp4-c4; MAX_NUM_SEQS=12; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12]'
    ;;
  4:8)
    MAX_NUM_SEQS=16; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]'
    ;;
  4:12)
    MAX_NUM_SEQS=24; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24]'
    ;;
  *)
    echo "Unsupported TP=${TP} CONC=${CONC}" >&2
    exit 2
    ;;
esac
if [ "${TP}" = 8 ]; then
  export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
else
  export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
fi
if [ -n "${RECIPE}" ]; then
  export ATOM_EXTENSIONS=plugin_poc
  export PLUGIN_POC_ARM=plugin
  export PLUGIN_POC_RECIPE="${PLUGIN_DIR}/recipes/glm53/${RECIPE}/serve.json"
else
  unset ATOM_EXTENSIONS PLUGIN_POC_ARM PLUGIN_POC_RECIPE
fi

python3 -m atom.entrypoints.openai_server \
  --model "${MODEL_DIR}" \
  --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --server-port "${PORT}" \
  --port "${ENGINE_PORT}" \
  --tensor-parallel-size "${TP}" \
  --gpu-memory-utilization 0.95 \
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
  2>&1 | tee "server-glm-5.3-c${CONC}_tp${TP}_port${PORT}.log"
```

Check the server log before using a number:

- C1 and C2: one `extensions: loaded plugin_poc` line per TP rank (8), one
  `glm53-mono: GLM mono decode installed` line per rank, and
  `GLM-5.2 MonoKernel on: atom::glm53_mono_...` lines, with no `MonoKernel off`
  or `fallback` line. Without the plugin lines the server ran ATOM alone, with
  no error. Each rank also logs `topk-decode-long-provider: first launch`; at C2
  also `topk-decode-adaptive-rows5-provider: first launch`.
- C4 and C6: one `extensions: loaded plugin_poc` line per rank (4),
  `topk-decode-adaptive-provider: first launch` lines, and
  `GLM-5.2 MonoKernel on: atom::glm5_mono_..._tp4_...` lines (ATOM's own mono
  decode, which serves TP4); no `glm53-mono` line (the recipe has no seam).
- C8 and C12: no plugin lines (plugin_poc is not loaded on purpose), and the
  same `GLM-5.2 MonoKernel on: atom::glm5_mono_..._tp4_...` lines.

### Forced Acceptance Semantics

`--spec-decode-acceptance-length` fixes the mean acceptance length; the draft
and the target verification still run. The value is the GLM-5.3 golden AL for
the point's draft depth. This mode is **performance-only**: remove the flag for
GSM8K or any other accuracy run.

## 3. P/D: Start the Deployment (C56 to C112)

**Requirements.** The P/D points need ATOM pull request
[#4897](https://github.com/ROCm/ATOM/pull/4897), which carries both planes of
the FP4 index cache (packed data and its e8m0 scale) over Mooncake P/D; ATOM
`main` without it refuses `--index-cache-dtype fp4` with P/D. They also need
`MC_IB_TC=104` set for every Mooncake process: several runs without it
stopped on Mooncake completion-queue timeouts. The points were measured on the
branch of #4897 before its rebase onto `main`.

One MI355X node, 1P1D: prefill and decode on separate GPUs of the node, an
ATOMesh router in front, Mooncake moving the KV and index caches from prefill
to decode, and a Mooncake Store as the prefill's prefix tier. Throughput per
GPU is over the GPUs the deployment uses (7 or 8).

| Item | PP3 + DCP4 (C56, C96, C112) | PP4 + DEP4 (C112) |
|---|---|---|
| GPUs | 7: prefill GPUs 0-2, decode GPUs 4-7 (GPU 3 unused) | 8: prefill GPUs 0-3, decode GPUs 4-7 |
| Prefill parallelism | TP1 x PP3, `VLLM_PP_LAYER_PARTITION=25,28,25` | TP1 x PP4, `VLLM_PP_LAYER_PARTITION=20,20,20,18` |
| Prefill GPU memory utilization | 0.92 | TBD (see #4897) |
| Prefill `OFFLOAD_LOAD_WORKERS` | 4 | TBD (see #4897) |
| Decode parallelism | TP4 x DCP4 (`--decode-context-parallel-size 4`) | DEP4: data-parallel attention 4 + expert parallel 4 |
| Decode GPU memory utilization | 0.90 | TBD (see #4897) |
| Decode `--max-num-batched-tokens` | 512 | TBD (see #4897) |
| Decode `ATOM_DCP_DECODE_SKIP_REDUCE` | 1 | not applicable (no DCP) |
| `ATOM_PD_EARLY_HANDOFF` | 0 | TBD (see #4897) |
| `MC_IB_TC` | 104 at C56 and C96; the C112 run was measured without it | TBD (see #4897) |
| Mooncake Store | 2 x 768 GiB, `MOONCAKE_STORE_PAGE_CACHE_DROP_DIRS` = the model directory | TBD (see #4897) |
| Router | ATOMesh, TBD (see #4897) | ATOMesh, `cache_aware` |
| KV / index cache, blocks | FP8 KV, FP4 index, block size 64 | same |
| Speculative decoding | MTP3, `--spec-decode-acceptance-length 2.94` | same |
| Maximum sequences, CUDA graph sizes, image | TBD (see #4897) | TBD (see #4897) |

The client is the same as in section 4, pointed at the router's port.

## 4. Run the AgentX Benchmark

The numbers below were taken with the InferenceX AgentX client
(`agentx-harness==1.0.14`). From an InferenceX checkout, against a server from
section 2. Set `CONC`, `TP` and `PORT` as for the server point (`CONC` must be
set: it defaults to 1); `DCP_SIZE` is 1 at every single-node point. The client
records the parallelism in the result file, and it is part of the output
directory and result file name.

```bash
export CONC=${CONC:-1}
export TP=${TP:-8}
export DCP_SIZE=${DCP_SIZE:-1}
export PORT=${PORT:-8000}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export OUTPUT_DIR=${OUTPUT_DIR:-results/glm-5.3-agentx-c${CONC}_tp${TP}_dcp${DCP_SIZE}}
mkdir -p "${OUTPUT_DIR}"

env -u PYTHONPATH \
  CONC="${CONC}" DURATION=3600 AIPERF_EXPERIMENTAL_FAST=0 \
  FRAMEWORK=atom PRECISION=fp4 TP="${TP}" GPU_COUNT="${TP}" DCP_SIZE="${DCP_SIZE}" \
  EP_SIZE=1 DP_ATTENTION=false \
  SPEC_DECODING=mtp IS_MULTINODE=false EVAL_ONLY=false KV_OFFLOADING=none \
  MODEL="${MODEL_DIR}" SERVED_MODEL_NAME=amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  MODEL_PREFIX=glm5.3 PORT="${PORT}" \
  RESULT_DIR="${OUTPUT_DIR}" RESULT_FILENAME="agentx_c${CONC}_tp${TP}_dcp${DCP_SIZE}" AGENTIC_OUTPUT_DIR="${OUTPUT_DIR}" \
  AIPERF_APPLY_CHAT_TEMPLATE=true \
  AIPERF_REQUIRED_SERVER_METRIC_PREFIX=atom: \
  AIPERF_SERVER_METRICS_URLS="http://localhost:${PORT}/metrics" \
  AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=0 \
  bash benchmarks/srt_agentic.sh 2>&1 | tee "${OUTPUT_DIR}/client.log"
```

The client installs the harness into its own virtual environment and runs:

```bash
agentx profile \
  --url "http://localhost:${PORT}" \
  --model amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --tokenizer "${MODEL_DIR}" \
  --tokenizer-trust-remote-code \
  --concurrency "${CONC}" \
  --benchmark-duration 3600 \
  --server-metrics "http://localhost:${PORT}/metrics" \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --apply-chat-template \
  --output-artifact-dir "${OUTPUT_DIR}/aiperf_artifacts"
```

Do not install `agentx-harness` into the server's Python environment.
`--model` on the client must equal the server's `--served-model-name`.

## 5. Accuracy

Restart the server without `--spec-decode-acceptance-length` (real MTP
verification) and run GSM8K through chat completions, 5-shot, greedy, with
`num_concurrent` equal to the point's concurrency:

```bash
export CONC=${CONC:-1}
export PORT=${PORT:-8000}
python3 -m lm_eval \
  --model local-chat-completions \
  --apply_chat_template \
  --tasks gsm8k \
  --num_fewshot 5 \
  --model_args "model=amd/GLM-5.3-Quark-MXFP4-AttnFP8,base_url=http://localhost:${PORT}/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=${CONC},timeout=1800,tokenized_requests=False,max_length=1048576" \
  --gen_kwargs max_tokens=16384,temperature=0
```

The chat template opens a thinking block, so every answer carries its full
reasoning; allow for long outputs at C1.

| Configuration | strict-match | flexible-extract |
|---|---:|---:|
| TP8, C1 recipe `tp8-c1-densemono-prologue-topklong`, the ATOM tree of section 1, plugin_poc build with pull requests 458, 462, 470, 467 and 474 (2026-12-26) | 0.9750 | 0.9742 |
| TP8, C2 recipe `tp8-c2-densemono-prologue-topklong` in an earlier revision that listed only the long-row top-k provider (the served one adds AITER's adaptive kernel at 9 to 16 rows), an earlier ATOM build (2026-12-23) | 0.9750 | 0.9742 |
| TP4, C4 to C12 | not measured | not measured |
| P/D, prefill TP1 x PP4 + decode TP4 x DCP4, FP4 index cache, the code of #4897 (2026-12-26) | 0.910 | not reported |

All rows: real MTP3 verification, all 1,319 questions, 5-shot chat
completions. Pull request 476 is bit-identical by its own description and was
not in the C1 row's build.

## 6. Results

AgentX, 3,600 s per point, MI355X, forced AL 2.94. P90 interactivity and
E2E-normalized interactivity (P90) are in tok/s/user (higher is better); token
throughput is the client's per-GPU total (input plus output) token rate over
the GPUs the deployment uses. Dates are the end of the hour (UTC+8). Each
point is one run except C2, the mean of three.

Single node (the ATOM and plugin_poc code of section 1):

| Point | Deployment | GPUs | P90 interactivity | E2E-norm P90 | Token throughput per GPU (tok/s) | Date | SGLang MI355X 2026-12-19, P90 at the same tok/s/GPU | ATOM vs SGLang, P90 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| C1 | TP8, plugin_poc | 8 | 502.87 | 231.37 | 3,488 | 2026-12-27 | 463.66 (C1, same concurrency) | +8.5% |
| C2 | TP8, plugin_poc | 8 | 368.16 | 200.80 | 3,489 | 2026-12-26, 2026-12-26, 2026-12-27 | 354.15 (C2, same concurrency) | +4.0% |
| C4 | TP4, plugin_poc (top-k only) | 4 | 189.81 | 137.03 | 7,903 | 2026-12-26 | 146.84 | +29.3% |
| C6 | TP4, plugin_poc (top-k only) | 4 | 143.27 | 116.20 | 9,907 | 2026-12-26 | 131.99 | +8.5% |
| C8 | TP4 | 4 | 132.87 | 104.48 | 12,410 | 2026-12-27 | 114.82 | +15.7% |
| C12 | TP4 | 4 | 108.45 | 76.15 | 15,336 | 2026-12-26 | 90.59 | +19.7% |

P/D, 1P1D on one node (the code of #4897):

| Point | Deployment | GPUs | P90 interactivity | E2E-norm P90 | Token throughput per GPU (tok/s) | Date | SGLang MI355X 2026-12-19, tok/s/GPU at the same P90 | ATOM vs SGLang, tok/s/GPU |
|---|---|---:|---:|---:|---:|---|---:|---:|
| C56 | prefill TP1 x PP3 + decode TP4 x DCP4 | 7 | 73.77 | 45.37 | 41,143 | 2026-12-29 | 31,568 | +30.3% |
| C96 | prefill TP1 x PP3 + decode TP4 x DCP4 | 7 | 49.08 | 22.06 | 56,027 | 2026-12-29 | 35,208 | +59.1% |
| C112 | prefill TP1 x PP3 + decode TP4 x DCP4 | 7 | 46.19 | 13.90 | 56,532 | 2026-12-28 | 35,394 | +59.7% |
| C112 | prefill TP1 x PP4 + decode DEP4 | 8 | 59.96 | 11.27 | 49,950 | 2026-12-27 | 34,506 | +44.8% |

- C2: 374.36 / 368.35 / 361.78 P90 and 3,402 / 3,498 / 3,568 tok/s/GPU in the
  three runs. Reruns of one configuration on one node moved P90 by about
  +/-2 % in our runs; a gap of a few percent to another framework is within
  that.
- The SGLang columns are the public InferenceX GLM-5.3 FP4 results on MI355X
  of 2026-12-19, not re-measured here. Single node: P90 read off the line
  through SGLang's single-node points (TP8 at C1 to C4, TEP4 at C4 to C20) at
  ATOM's tok/s/GPU, by linear interpolation. C1 and C2 use SGLang's point at the
  same concurrency instead: SGLang's C1 and C2 both sit at 3,400 to 3,500
  tok/s/GPU, so a read at equal throughput there is not meaningful. P/D:
  tok/s/GPU read at ATOM's P90 off the upper envelope of all SGLang points,
  which at these P90 values is formed by its P/D points (1P1D, 8 or 12 GPUs):
  between C64 (12 GPUs, 82.39 / 28,506) and C88 (12 GPUs, 66.73 / 34,069) for
  ATOM's C56, and between C88 and C80 (8 GPUs, 37.88 / 35,930) for the others.
- P90 interactivity of the P/D points is 1 / p90 of the per-request
  inter-token latency over the profiling-phase requests, the same definition
  as InferenceX's `p90_intvty`.
- The C112 PP3 + DCP4 run was measured without `MC_IB_TC=104`; the C56 and
  C96 runs with it.
