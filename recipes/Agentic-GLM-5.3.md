# GLM-5.3 AgentX Recipe on MI355X

This recipe runs the SemiAnalysis/Weka AgentX replay workload against
GLM-5.3 (MXFP4 experts, FP8 attention) with ATOM on MI355X at ten concurrency
points in three deployments:

| Points | Deployment | GPUs per instance | Status |
|---|---|---:|---|
| C1, C2 | single node, TP8, ATOM + plugin_poc | 8 | measured, one hour on each of three nodes |
| C4, C6, C8, C12, C16 | single node, TP4 (a node holds two instances), ATOM alone; its own GLM mono decode at C4 to C12, decode context parallel 4 (DCP4) at C16 | 4 | C8 measured (one hour, one node); C16 screened (900 s); C4, C6, C12 and the C16 hour to be measured |
| C24 | prefill/decode disaggregated (P/D), 1P3D | 16 | to be measured |
| C56, C112 | P/D, 1P1D on one node | 8 | to be measured |

Small concurrency runs on one node; C24 and above run prefill/decode
disaggregated, as ATOM's GLM-5.2 InferenceX submission does. The P/D points
take that GLM-5.2 configuration (InferenceX key
`glm5.2-fp4-mi355x-atom-disagg-agentic-mtp`; its 1P1D layout is also
documented in [`Agentic-GLM-5.2.md`](Agentic-GLM-5.2.md)) and change only the
model, the index cache setting and the
image and ATOM commit of the single-node points (section 3). They have not been
run with GLM-5.3 yet. GLM-5.2 and GLM-5.3 have the same Hugging Face
architecture (`GlmMoeDsaForCausalLM`, identical dimensions); the published
checkpoints differ in the precision of the attention projections, which are
BF16 in `amd/GLM-5.2-MXFP4` (left unquantized) and 128x128 block FP8 in
`amd/GLM-5.3-Quark-MXFP4-AttnFP8`. The routed experts are MXFP4 in both.

Common to every point:

- `amd/GLM-5.3-Quark-MXFP4-AttnFP8`, attention weights read as stored (no
  online re-quantization)
- FP8 KV cache and native prefix caching; FP4 index cache on one node, FP8 at
  the P/D points (ATOM refuses the FP4 sparse indexer with P/D KV transfer)
- MTP with a forced acceptance length from the InferenceX golden table for
  GLM-5.3
  ([`glm-5.3-nvfp4__mtp__native__default-default.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/glm-5.3-nvfp4__mtp__native__default-default.yaml)):
  2.94 at three draft tokens, 3.48 at five
- the AgentX workload: public dataset `semianalysis_cc_traces_weka_062126`,
  3,600 s per point

## What runs where

| Point | Decode path | plugin_poc recipe | `ATOM_MONO_ENABLE` |
|---|---|---|---|
| C1 | plugin_poc GLM mono decode for every layer of one request (MoE, the dense layers 0-2 and the MTP draft layer; block-FP8 attention read as stored), the indexer refresh in one prologue launch, AITER's long-row top-k provider for the DSA indexer's decode top-k | `recipes/glm53/tp8-c1-densemono-prologue-topklong` | `1` |
| C2 | the same mono decode and prologue for steps of one or two requests, with AITER's adaptive top-k; steps with more requests run ATOM's own decode | `recipes/glm53/tp8-c2-densemono-prologue` | `1` |
| C4, C6, C8, C12 | ATOM's own GLM mono decode (TP4, steps of one or two requests); larger steps run ATOM's decode | none (`ATOM_EXTENSIONS` unset) | `1` |
| C16 | ATOM's decode with DCP4; mono is off (it does not serve DCP) | none | `0` |
| C24, C56, C112 | ATOM's decode; mono is off, as in the GLM-5.2 P/D configuration | none | `0` |

plugin_poc is an out-of-tree package that ATOM loads through its extension
points (`ATOM_EXTENSIONS`, `atom/extensions.py`), one recipe file per
deployment. It checks a recipe against the server's tensor parallel size and
CUDA graph mode. A recipe is fixed for the life of the process: to change
points, restart the server.

## 1. Environment

| Item | Value |
|---|---|
| Hardware | MI355X (`gfx950`), 8 GPUs per node |
| Docker image | `rocm/atom-dev:nightly_202612070634` |
| Image digest | `sha256:5035759e31cc664274c45dc85a82d1e4dc31bfe26331dff250a0e7532d2ac999` |
| ATOM | `main` at `68f3f4992e5c6730ef60810e8d956428ce23297c`, served from a checkout on `PYTHONPATH` (see the note below) |
| AITER | the image's (it already carries `aiter.plugin`) |
| plugin_poc | `edb37e64f3249fc06ef8d94a775d5a07a10a79bc`: `main` at `205f486d` plus the C1 recipe from plugin_poc pull request 458 (recipe file only); the pin moves to `main` once that pull request is merged |
| Model | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` |

**ATOM base of the measured numbers.** The single-node numbers in section 6
were measured on ATOM `68f3f4992e` plus two small ATOM changes that are not on
`main` yet and will be submitted as separate pull requests: fewer kernel
launches around the MTP draft steps (`ATOM_DRAFT_LEAN=1`), and skipping the
dense MLA work plan of an MTP verify step, which no sparse layer of GLM-5.3
reads (`ATOM_MTP_SKIP_DENSE_PLAN=1`). Neither changes results. In step
benchmarks at one request they took 0.2 to 1.9 % and 0.8 to 1.0 % off the
decode step; in a one-hour C24 pair they were within 1 %. The commands below
set both variables; ATOM `main` ignores them until the changes land, so on
unpatched `main` expect the single-node points to be about 1 to 2 % slower than
the table.

```bash
docker run -it --name glm-5.3-agentx --network host --ipc host --shm-size 128g \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /path/to/models:/models:ro \
  rocm/atom-dev:nightly_202612070634 bash
```

Inside the container, fetch ATOM and plugin_poc and register the plugin's
entry points (`atom.extensions` for ATOM, `aiter.plugins` for AITER):

```bash
export ATOM_DIR=/workspace/ATOM
export PLUGIN_DIR=/workspace/plugin_poc

git clone https://github.com/ROCm/ATOM.git "${ATOM_DIR}"
git -C "${ATOM_DIR}" checkout 68f3f4992e5c6730ef60810e8d956428ce23297c
git clone https://github.com/aifw-kernel-poc/plugin_poc.git "${PLUGIN_DIR}"
# main 205f486d plus the C1 recipe of plugin_poc pull request 458.
git -C "${PLUGIN_DIR}" fetch origin pull/458/head
git -C "${PLUGIN_DIR}" checkout edb37e64f3249fc06ef8d94a775d5a07a10a79bc

pip install --no-deps --no-build-isolation -e "${PLUGIN_DIR}"
export PYTHONPATH="${ATOM_DIR}"

# A new ATOM tree or a new recipe changes what gets compiled.
rm -rf "${HOME}/.cache/atom/"*

# Optional: validate the TP8 recipes on CPU before the launch.
python3 -m core.host.plugin_recipe "${PLUGIN_DIR}/recipes/glm53/tp8-c1-densemono-prologue-topklong"
python3 -m core.host.plugin_recipe "${PLUGIN_DIR}/recipes/glm53/tp8-c2-densemono-prologue"
```

The TP4 points do not load plugin_poc: with `ATOM_EXTENSIONS` unset, ATOM
runs alone even when the package is installed.

## 2. Single Node: Start the Server (C1 to C16)

Start a fresh server for each concurrency point.

| Concurrency | Parallelism | plugin_poc recipe | Mono | `--max-num-seqs` | `--cudagraph-capture-sizes` | `--gpu-memory-utilization` |
|---|---|---|---|---:|---|---:|
| C1 | TP8 | `tp8-c1-densemono-prologue-topklong` | on (plugin_poc) | 1 | `[1]` | 0.95 |
| C2 | TP8 | `tp8-c2-densemono-prologue` | on (plugin_poc) | 4 | `[1,2,4]` | 0.95 |
| C4 | TP4 | none | on (ATOM) | 8 | `[1,2,4,8]` | 0.95 |
| C6 | TP4 | none | on (ATOM) | 12 | `[1,2,4,8,12]` | 0.95 |
| C8 | TP4 | none | on (ATOM) | 16 | `[1,2,4,8,12,16]` | 0.95 |
| C12 | TP4 | none | on (ATOM) | 24 | `[1,2,4,8,12,16,20,24]` | 0.95 |
| C16 | TP4 + DCP4 | none | off | 32 | `[1,2,4,8,12,...,32]` (step 4) | 0.90 |

`--max-num-seqs` is twice the concurrency at every point except C1. Shared by
all points: `--kv_cache_dtype fp8 --index_cache_dtype fp4 --block-size 64
--enable_prefix_caching --max-num-batched-tokens 16384 --method mtp
--num-speculative-tokens 3 --spec-decode-acceptance-length 2.94`. C16 adds
decode context parallel 4 (`--decode-context-parallel-size 4`); mono is off
there because it does not serve decode context parallel, and GPU memory
utilization is 0.90, as in the measured C16 run.

A TP4 instance uses four GPUs, so a node holds two: one with
`GPUS=0,1,2,3 PORT=8000`, the other with `GPUS=4,5,6,7 PORT=8001
ENGINE_PORT=8106` (the engine's internal port must differ between instances on
one node). The TP4 numbers in section 6 were taken with one instance on the
node.

The environment below must match the recipe's `env` block at the TP8 points:
plugin_poc refuses to start when the server environment sets one of its keys to
a different value.

```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}
export TP=${TP:-8}
export PORT=${PORT:-8000}
export ENGINE_PORT=${ENGINE_PORT:-8006}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_USE_FLYDSL_MOE_SORTING=1
# The two ATOM changes the numbers were measured with (section 1); ATOM main ignores them.
export ATOM_DRAFT_LEAN=1
export ATOM_MTP_SKIP_DENSE_PLAN=1

RECIPE=
ATOM_MONO_ENABLE=1
GPU_MEM_UTIL=0.95
DCP_SIZE=1
case "${TP}:${CONC}" in
  8:1)
    RECIPE=tp8-c1-densemono-prologue-topklong; MAX_NUM_SEQS=1
    CUDAGRAPH_CAPTURE_SIZES='[1]'
    ;;
  8:2)
    RECIPE=tp8-c2-densemono-prologue; MAX_NUM_SEQS=4
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4]'
    ;;
  4:4)
    MAX_NUM_SEQS=8; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8]'
    ;;
  4:6)
    MAX_NUM_SEQS=12; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12]'
    ;;
  4:8)
    MAX_NUM_SEQS=16; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]'
    ;;
  4:12)
    MAX_NUM_SEQS=24; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24]'
    ;;
  4:16)
    MAX_NUM_SEQS=32; CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32]'
    ATOM_MONO_ENABLE=0; GPU_MEM_UTIL=0.90; DCP_SIZE=4
    ;;
  *)
    echo "Unsupported TP=${TP} CONC=${CONC}" >&2
    exit 2
    ;;
esac
export ATOM_MONO_ENABLE
export DCP_SIZE
EXTRA_ARGS=()
if [ "${DCP_SIZE}" != 1 ]; then
  EXTRA_ARGS=(--decode-context-parallel-size "${DCP_SIZE}")
fi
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
  2>&1 | tee "server-glm-5.3-c${CONC}_tp${TP}_dcp${DCP_SIZE}_port${PORT}.log"
```

Check the server log before using a number:

- C1 and C2: one `extensions: loaded plugin_poc` line per TP rank (8), one
  `glm53-mono: GLM mono decode installed` line per rank, and a
  `GLM-5.2 MonoKernel on: atom::glm53_mono_...` line, with no `MonoKernel off`
  or `fallback` line. Without the plugin lines the server ran ATOM alone, with
  no error. At C1, each rank also logs `topk-decode-long-provider: first
  launch`.
- C4 to C12 (TP4): no plugin lines (plugin_poc is not loaded on purpose), and
  `GLM-5.2 MonoKernel on: atom::glm5_mono_..._tp4_...` lines: ATOM's own mono
  decode, which serves TP4.
- C16 (TP4 + DCP4): no plugin lines, and `MonoKernel off: switched off` is
  expected (mono is disabled on purpose).

### Forced Acceptance Semantics

`--spec-decode-acceptance-length` fixes the mean acceptance length; the draft
and the target verification still run. The value is the GLM-5.3 golden AL for
the point's draft depth. This mode is **performance-only**: remove the flag for
GSM8K or any other accuracy run.

## 3. Prefill/Decode Disaggregated: C24, C56, C112

The P/D points are ATOM's GLM-5.2 InferenceX configuration with the GLM-5.3
model. Each point is a router (atomesh) in front of one prefill worker and one
or more decode workers; KV moves from prefill to decode over Mooncake (RDMA),
and the prefill offloads reusable prompt KV to a Mooncake store in host DRAM.

| Point | Topology | GPUs | Prefill | Decode | Draft tokens | Forced AL | Routing |
|---|---|---:|---|---|---:|---:|---|
| C24 | 1P3D, four nodes | 16 | 1 x TP1 x PP4 | 3 x TP4 | 5 | 3.48 | cache aware |
| C56 | 1P1D, one node | 8 | 1 x TP1 x PP4 (GPUs 0-3) | 1 x TP4 x DCP4 (GPUs 4-7) | 3 | 2.94 | round robin |
| C112 | 1P1D, one node | 8 | 1 x TP1 x PP4 (GPUs 0-3) | 1 x TP4 x DCP4 (GPUs 4-7) | 3 | 2.94 | round robin |

The draft depth per point is GLM-5.2's (five at C24, three at 1P1D); the forced
acceptance length is GLM-5.3's golden value for that depth.

| Setting | Prefill | Decode, C24 | Decode, C56 and C112 |
|---|---|---|---|
| Compilation | level 3, enforce eager | level 3, full CUDA graphs | level 3, full CUDA graphs |
| `--gpu-memory-utilization` | 0.85 | 0.95 | 0.94 |
| `--max-num-seqs` | 512 | 48 | 512 |
| `--max-num-batched-tokens` | 8192 | 16384 | 2048 |
| `--cudagraph-capture-sizes` | none (eager) | `[1,2,4,8,12,...,48]` (step 4) | `[1,2,4,8,16,...,256]` (step 8) |
| PP layer partition | `20,20,20,18` | - | - |
| KV offload | Mooncake store in host DRAM (`kv_role` offload) | - | - |

Shared by both roles: `--kv_cache_dtype fp8 --index_cache_dtype fp8
--block-size 16 --method mtp --timeout-keep-alive 900`, `ATOM_MONO_ENABLE=0`,
`ATOM_MLA_PAGE_SIZE=1`, `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=2047`,
`ATOM_USE_TRITON_MLA=0`, `TOPK_FORCE_PATH=one`,
`AITER_USE_FLYDSL_MOE_SORTING=1`.

What changes against GLM-5.2:

| Item | GLM-5.2 (2026-11-24) | GLM-5.3 (this recipe) |
|---|---|---|
| Model | `amd/GLM-5.2-MXFP4` | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` |
| Index cache | ATOM's default (FP8, the KV cache type) | FP8, set explicitly: with P/D KV transfer ATOM refuses the FP4 sparse indexer the single-node points use |
| Image | `rocm/atom-dev:nightly_202611171508` | `rocm/atom-dev:nightly_202612070634` |
| ATOM | the image's | `68f3f4992e`, first on `PYTHONPATH` (section 1) |
| Forced AL | GLM-5.2 golden (3.61 at five draft tokens, 2.99 at three) | GLM-5.3 golden (3.48, 2.94) |

Everything else (topology, parallelism, memory, batch limits, KV transfer and
offload, routing) is GLM-5.2's.

### InferenceX Configuration

On SemiAnalysis's cluster the P/D points run through the InferenceX multi-node
harness (srt-slurm). The GLM-5.3 entry for `configs/amd-master.yaml`, next to
the GLM-5.2 one:

```yaml
glm5.3-fp4-mi355x-atom-disagg-agentic-mtp:
  image: rocm/atom-dev:nightly_202612070634@sha256:5035759e31cc664274c45dc85a82d1e4dc31bfe26331dff250a0e7532d2ac999
  model: amd/GLM-5.3-Quark-MXFP4-AttnFP8
  model-prefix: glm5.3
  runner: cluster:mi355x-amds
  precision: fp4
  framework: atom
  router: { name: atomesh, version: "5f3ae2b5be695df4cf6cf53a16b226b6f8e73301" }
  kv-p2p-transfer: mooncake
  multinode: true
  disagg: true
  srt-recipe-dir: glm5.3/atom/mi355x-fp4/agentx
  scenarios:
    agentic-coding:
    - search-space:
      - spec-decoding: "mtp"
        conc-list: [ 56, 112 ]
        kv-offloading: dram
        kv-offload-backend: { name: mooncake, version: "206d6340a8b578f44519ccef90bdbfe8483d0231" }
        srt-recipe: disagg-variants.yaml:override_1p1d_mcstore
        prefill: { num-worker: 1, gpus-per-worker: 4, tp: 1, pp: 4, ep: 1, dp-attn: false }
        decode: { num-worker: 1, gpus-per-worker: 4, tp: 4, dcp-size: 4, ep: 1, dp-attn: false }
      - spec-decoding: "mtp"
        conc-list: [ 24 ]
        kv-offloading: dram
        kv-offload-backend: { name: mooncake, version: "206d6340a8b578f44519ccef90bdbfe8483d0231" }
        srt-recipe: disagg-variants.yaml:override_1p3d_mcstore_c24
        prefill: { num-worker: 1, gpus-per-worker: 4, tp: 1, pp: 4, ep: 1, dp-attn: false }
        decode: { num-worker: 3, gpus-per-worker: 4, tp: 4, ep: 1, dp-attn: false }
```

The recipe file `glm5.3/atom/mi355x-fp4/agentx/disagg-variants.yaml` is
GLM-5.2's `glm5.2/atom/mi355x-fp4/agentx/disagg-variants.yaml` with these
changes:

```diff
@@ -1,6 +1,6 @@
 base:
   schema: 2
-  name: mi355x-glm52-atom-agentx-disagg-mtp
+  name: mi355x-glm53-atom-agentx-disagg-mtp
   slurm:
     time_limit: "08:00:00"
   resources:
@@ -43,14 +43,18 @@
           NCCL_IB_DISABLE: "1"
           # GLM-5.2 mono serves only decode batches of 1-2 and does not refuse a P/D connector.
           ATOM_MONO_ENABLE: "0"
+          # The ATOM commit of the single-node points (mounted below) ahead of the image's.
+          PYTHONPATH: /workspace/ATOM
         VLLM_PP_LAYER_PARTITION: "20,20,20,18"
         OFFLOAD_PROFILE: "1"
         OFFLOAD_MIN_LOAD_TOKENS: "0"
       args:
         <<: &server
-          served-model-name: amd/GLM-5.2-MXFP4
+          served-model-name: amd/GLM-5.3-Quark-MXFP4-AttnFP8
           trust-remote-code: true
           kv_cache_dtype: fp8
+          # ATOM refuses the FP4 sparse indexer with P/D KV transfer; FP8 is also the default here.
+          index_cache_dtype: fp8
           block-size: 16
           level: 3
           cudagraph-mode: FULL
@@ -78,6 +82,8 @@
   extra_mount:
     # The node-local hub cache the single-node GLM-5.2 points already fill.
     - /var/lib/hf-hub-cache:/mnt/hf_home/hub
+    # An ATOM checkout at 68f3f4992e5c6730ef60810e8d956428ce23297c.
+    - /path/to/ATOM:/workspace/ATOM:ro
   health_check:
     max_attempts: 1080
     interval_seconds: 5
```

The harness sets the forced acceptance length from the golden table and runs
the AgentX client of section 4 against the router.

### Manual 1P1D Launch

To launch C56 or C112 by hand on one node, use the prefill, decode and atomesh
commands of [`Agentic-GLM-5.2.md`](Agentic-GLM-5.2.md) (PD Disaggregated
Deployment: prefill TP1 x PP4 on GPUs 0-3, decode TP4 x DCP4 on GPUs 4-7,
Mooncake KV transfer, atomesh router) with these changes on both workers:

- `MODEL_PATH` set to the GLM-5.3 checkpoint, and no `--online_quant_config`
  (the GLM-5.3 attention weights are already FP8)
- `--index_cache_dtype fp8`
- `--spec-decode-acceptance-length 2.94` in place of 2.99
- `PYTHONPATH` set to the ATOM checkout of section 1

That recipe offloads prefill KV through LMCache, where the InferenceX
configuration above uses a Mooncake store; the published GLM-5.2 numbers come
from the latter.

## 4. Run the AgentX Benchmark

The numbers below were taken with the InferenceX AgentX client
(`agentx-harness==1.0.14`). From an InferenceX checkout, against a server from
section 2. Set `TP`, `DCP_SIZE` (4 at C16, else 1) and `PORT` as for the server
point; the client records the parallelism in the result file, and it is part of
the output directory and result file name.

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

## 6. Results

AgentX, 3,600 s per point, MI355X. P90 interactivity and E2E-normalized
interactivity are in tok/s/user (higher is better); token throughput is the
client's per-GPU total (input plus output) token rate over the GPUs of one
instance. Measured rows: ATOM `68f3f4992e` with the two changes of section 1,
plugin_poc code as pinned in section 1, forced AL 2.94. Each measured C1 and C2
number is the mean of three one-hour runs on three nodes.

| Concurrency | Deployment | GPUs | P90 interactivity | E2E-norm P90 | Token throughput per GPU (tok/s) | SGLang MI355X 2026-12-19, P90 / tok/s/GPU | ATOM vs SGLang, P90 | ATOM GLM-5.2 MI355X 2026-11-24, P90 / tok/s/GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | TP8, plugin_poc | 8 | 490.30 | 197.97 | 3,392 | 463.66 / 3,415 (TP8) | +5.7% | 283.99 / 2,838 (TP8) |
| C2 | TP8, plugin_poc | 8 | 346.84 | 183.82 | 3,413 | 354.15 / 3,451 (TP8) | -2.1% | 274.14 / 2,840 (TP8) |
| C4 | TP4 | 4 | to be measured | to be measured | to be measured | 155.96 / 6,673 (TEP4) | - | - |
| C6 | TP4 | 4 | to be measured | to be measured | to be measured | - | - | - |
| C8 | TP4 | 4 | 130.00 | 100.84 | 12,357 | 118.88 / 11,675 (TEP4) | +9.4% | - |
| C12 | TP4 | 4 | to be measured | to be measured | to be measured | 94.05 / 14,680 (TEP4) | - | - |
| C16 | TP4 + DCP4 | 4 | to be measured | to be measured | to be measured | 59.14 / 19,999 (TEP4) | - | - |
| C24 | P/D 1P3D | 16 | to be measured | to be measured | to be measured | - | - | 150.08 / 10,277 (1P3D) |
| C56 | P/D 1P1D | 8 | to be measured | to be measured | to be measured | - | - | 56.64 / 31,085 (1P1D) |
| C112 | P/D 1P1D | 8 | to be measured | to be measured | to be measured | - | - | 38.94 / 39,116 (1P1D) |

- C1: 489.96 / 490.38 / 490.55 on three nodes. C2: 344.36 / 347.75 / 348.40.
  C8 (TP4): one hour on one node.
- C4 (TP4): a 900 s screen of this configuration on one node read 151.47 P90
  and 6,326 tok/s/GPU. A TP4 plugin_poc recipe that adds AITER's adaptive top-k
  to ATOM's mono decode read 205.61 and 6,039 in the same screen; it is not in
  plugin_poc yet, and C4 moves to it if a one-hour run confirms the gain.
- C16 (TP4 + DCP4): a 900 s screen of this configuration on one node read
  65.81 P90, 51.08 E2E-norm and 17,520 tok/s/GPU; the one-hour run is pending.
  A 900 s screen is not comparable to the one-hour rows.
- The rows marked "to be measured" are configurations to be run: their
  one-hour numbers will come from runs on SemiAnalysis's machines. The C6, C12
  and P/D commands and log expectations have not been checked by any run yet.
- The SGLang column is the public InferenceX GLM-5.3 FP4 curve on MI355X of
  2026-12-19, with the submission's own parallelism in brackets; it was not
  re-measured here. That curve is TP8 at C1 to C4, TEP4 at C4 to C20, and P/D
  from C32 on; it has no point at C6, C24, C56 or C112. At C4 its TP8 point is
  285.79 / 4,647.
- The GLM-5.2 column is ATOM's public InferenceX GLM-5.2 submission on MI355X
  of 2026-11-24 (TP8 at C1 and C2, P/D at C24 and above). It is a different
  checkpoint with a higher golden acceptance length (3.61 at five draft tokens
  against GLM-5.3's 3.48, 2.99 at three against 2.94), so it is a reference,
  not a like-for-like comparison.
- Each point is a single configuration; a gap of a few percent to another
  framework in the middle of the curve is within run-to-run variation and is
  not a conclusion.

Accuracy (GSM8K, real MTP3 verification, all 1,319 questions, 5-shot chat
completions):

| Configuration | strict-match | flexible-extract |
|---|---:|---:|
| TP8, C1 (`tp8-c1-densemono-prologue`, the C1 recipe with AITER's adaptive top-k in place of the long-row provider) | 0.9735 | 0.9735 |
| TP8, C2 (`tp8-c2-densemono-prologue` with the long-row top-k provider) | 0.9750 | 0.9742 |
| TP4 (C4 to C16) | to be measured | to be measured |
| P/D (C24 to C112) | to be measured | to be measured |

Both top-k providers return the indexer's stable top-2048, so the provider
swap in the two measured rows does not change which tokens attention reads.
