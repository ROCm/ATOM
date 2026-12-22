# GLM-5.3 AgentX Recipe on MI355X

This recipe runs the SemiAnalysis/Weka AgentX replay workload against
GLM-5.3 (MXFP4 experts, FP8 attention) with ATOM on one 8x MI355X node. It
covers the standalone single-node deployment at nine concurrency points: C1,
C2, C4, C8, C16, C24, C32, C48 and C64, plus an optional C8 point on four GPUs
(TP4).

**GLM-5.3 runs on ATOM main plus the out-of-tree
[plugin_poc](https://github.com/aifw-kernel-poc/plugin_poc) package.** The
GLM-5.3 specific decode work does not live in ATOM; plugin_poc loads it through
ATOM's extension points (`ATOM_EXTENSIONS`, `atom/extensions.py`) and a recipe
file per concurrency point. Every TP8 command and number below uses both; the
optional C8 TP4 point runs ATOM main alone. ATOM and AITER themselves are
unpatched.

The per-point table in section 2 is authoritative; where a point differs from
the list below, the table wins. Common to the points unless that table says
otherwise:

- `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (attention weights are block FP8 as shipped;
  no online re-quantization)
- parallelism per point: TP8 on 8x MI355X (`gfx950`) for C1, C2 and C4; TP8
  plus decode context parallel 8 (DCP8) for C16 to C64; C8 is not decided yet
  (TP8 with mono or TP8 + DCP8, set by a same-node A/B); the optional C8 TP4
  point runs on four GPUs without plugin_poc
- FP8 KV cache, FP4 index cache, 64-token blocks, native prefix caching
- MTP with three draft tokens, forced acceptance length 2.94 (the InferenceX
  golden AL for GLM-5.3 at depth 3) for performance runs; the DCP8 points may
  move to five draft tokens (section 2)
- the AgentX workload: public dataset `semianalysis_cc_traces_weka_062126`,
  3,600 s per point
- the SGLang reference numbers in section 5 are its FP4 submissions, except at
  C24, where the only single-node SGLang number is an FP8 curve

## What plugin_poc adds

| Point | plugin_poc recipe | What it serves | `ATOM_MONO_ENABLE` |
|---|---|---|---|
| C1 | `recipes/glm53/tp8-c1` | GLM mono decode for every MoE layer and the MTP draft layer (block-FP8 attention read as stored), plus AITER's adaptive top-k for the DSA indexer decode | `1` |
| C2, C4 (and C8 if the A/B picks TP8 with mono; not decided yet) | `recipes/glm53/tp8-c2` | the same as C1 for the steps with one or two requests; steps with more requests run ATOM's own decode | `1` |
| C16, C24, C32, C48, C64 (and C8 if the A/B picks DCP8; not decided yet) | `recipes/glm53/tp8-c24` | the adaptive top-k only; mono is off because it does not serve decode context parallel | `0` |
| C8 TP4 (optional) | none: plugin_poc is not loaded (`ATOM_EXTENSIONS` unset) | nothing; ATOM main alone | `0` |

A plugin_poc recipe name names a deployment, not a concurrency: `tp8-c2` is
TP8 with mono and serves C2 to C8, `tp8-c24` is TP8 + DCP8 and serves every
DCP8 point. plugin_poc checks a recipe against the server's tensor parallel
size and CUDA graph mode, not against `--max-num-seqs` or DCP, so no new
recipe files are needed.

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
| C4 | TP8 | 8 | `[1,2,4,8]` | 0.95 | on |
| C8 | not decided yet: TP8 or TP8 + DCP8 | 16 | `[1,2,4,8,12,16]` | 0.95 (TP8) or 0.90 (DCP8) | on (TP8) or off (DCP8) |
| C16 | TP8 + DCP8 | 32 | `[1,2,4,8,12,...,32]` (step 4) | 0.90 | off |
| C24 | TP8 + DCP8 | 48 | `[1,2,4,8,12,...,48]` (step 4) | 0.90 | off |
| C32 | TP8 + DCP8 | 64 | `[1,2,4,8,12,...,64]` (step 4) | 0.90 | off |
| C48 | TP8 + DCP8 | 96 | `[1,2,4,8,16,...,96]` (step 8) | 0.90 | off |
| C64 | TP8 + DCP8 | 128 | `[1,2,4,8,16,...,128]` (step 8) | 0.90 | off |
| C8 TP4 (optional) | TP4 | 16 | `[1,2,4,8,12,16]` | 0.95 | off (no plugin) |

`--max-num-seqs` is twice the concurrency at every point except C1.

Shared by all points: `--kv_cache_dtype fp8 --index_cache_dtype fp4
--block-size 64 --enable_prefix_caching --max-num-batched-tokens 16384
--method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.94`.
Not decided yet: the DCP8 points may move to five draft tokens (forced AL
3.48) if the C16 A/B picks it.

The DCP8 points run at memory utilization 0.90, not 0.95: at 0.95, 4 of 7
hour-long C24 runs stalled or ran out of memory in the indexer top-k
all-gather; at 0.90, 5 of 5 were clean at the same throughput.

The environment below must match the recipe's `env` block. plugin_poc refuses
to start when the server environment sets one of these keys to a different
value. `TP=4` selects the optional C8 TP4 point (no plugin_poc).

```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}
export TP=${TP:-8}

export PYTHONNOUSERSITE=1
export AITER_QUICK_REDUCE_QUANTIZATION=NONE
export AITER_USE_FLYDSL_MOE_SORTING=1

EXTRA_ARGS=()
DCP_SIZE=1
RECIPE=
case "${TP}:${CONC}" in
  8:1)
    RECIPE=tp8-c1; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=1
    CUDAGRAPH_CAPTURE_SIZES='[1]'; GPU_MEM_UTIL=0.95
    ;;
  8:2)
    RECIPE=tp8-c2; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=4
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4]'; GPU_MEM_UTIL=0.95
    ;;
  8:4)
    RECIPE=tp8-c2; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=8
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8]'; GPU_MEM_UTIL=0.95
    ;;
  8:8)
    # Not decided yet: TP8 with mono (tp8-c2, 0.95, no DCP) or TP8 + DCP8 (below), set by a same-node A/B.
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=16
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  8:16)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=32
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  8:24)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=48
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,36,40,44,48]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  8:32)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=64
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  8:48)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=96
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  8:64)
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=128
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128]'; GPU_MEM_UTIL=0.90
    DCP_SIZE=8
    ;;
  4:8)
    # Optional point: ATOM main alone on four GPUs (the tp8 recipes do not serve TP4).
    ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=16
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16]'; GPU_MEM_UTIL=0.95
    ;;
  *)
    echo "Unsupported TP=${TP} CONC=${CONC}" >&2
    exit 2
    ;;
esac
export ATOM_MONO_ENABLE
export DCP_SIZE
if [ "${DCP_SIZE}" != 1 ]; then
  EXTRA_ARGS=(--decode-context-parallel-size "${DCP_SIZE}")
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
  --server-port 8000 \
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
  2>&1 | tee "server-glm-5.3-c${CONC}_tp${TP}_dcp${DCP_SIZE}.log"
```

Check the server log before using a number:

- every TP8 point: one `extensions: loaded plugin_poc` line per TP rank (8).
  Without them the server ran ATOM alone, with no error. The optional TP4 point
  has none (plugin_poc is not loaded there on purpose).
- C1, C2 and C4 (and C8 if it runs with mono): `glm53-mono: GLM mono decode
  installed` on each rank and a `GLM-5.2 MonoKernel on: atom::glm53_mono_...`
  line, with no `MonoKernel off` or `fallback` line. A line naming
  `atom::glm5_mono_` means ATOM's own mono served, not the plugin's.
- DCP8 points and the TP4 point: `MonoKernel off: switched off` is expected
  (mono is disabled on purpose).

### Forced Acceptance Semantics

`--spec-decode-acceptance-length 2.94` fixes the mean acceptance length; the
draft and the target verification still run. 2.94 is depth 3 of the InferenceX
golden AL file `glm-5.3-nvfp4__mtp__native__default-default.yaml`. This mode is
**performance-only**: remove the flag for GSM8K or any other accuracy run.
If the DCP8 points move to five draft tokens, their forced AL is 3.48,
depth 5 of the same file.

## 3. Run the AgentX Benchmark

The numbers below were taken with the InferenceX AgentX client
(`agentx-harness==1.0.14`). From an InferenceX checkout, against the server
above. Set `TP` and `DCP_SIZE` as for the server point (`DCP_SIZE=8` at the
DCP8 points, `TP=4` at the TP4 point); the client records them in the result
file, and they are part of the output directory and result file name, so the
two C8 deployments and the TP4 C8 point do not overwrite each other.

```bash
export CONC=${CONC:-1}
export TP=${TP:-8}
export DCP_SIZE=${DCP_SIZE:-1}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export OUTPUT_DIR=${OUTPUT_DIR:-results/glm-5.3-agentx-c${CONC}_tp${TP}_dcp${DCP_SIZE}}
mkdir -p "${OUTPUT_DIR}"

env -u PYTHONPATH \
  CONC="${CONC}" DURATION=3600 AIPERF_EXPERIMENTAL_FAST=0 \
  FRAMEWORK=atom PRECISION=fp4 TP="${TP}" GPU_COUNT="${TP}" DCP_SIZE="${DCP_SIZE}" \
  EP_SIZE=1 DP_ATTENTION=false \
  SPEC_DECODING=mtp IS_MULTINODE=false EVAL_ONLY=false KV_OFFLOADING=none \
  MODEL="${MODEL_DIR}" SERVED_MODEL_NAME=amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  MODEL_PREFIX=glm5.3 PORT=8000 \
  RESULT_DIR="${OUTPUT_DIR}" RESULT_FILENAME="agentx_c${CONC}_tp${TP}_dcp${DCP_SIZE}" AGENTIC_OUTPUT_DIR="${OUTPUT_DIR}" \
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

AgentX, 3,600 s per point, MI355X, plugin_poc `f58ed8c0`, forced AL 2.94.
P90 interactivity and E2E-normalized interactivity are in tok/s/user (higher is
better); token throughput is the client's per-GPU total (input plus output)
token rate. Every number is ATOM main `68f3f4992e`, set up as in sections 1-3;
each row is one hour on one node.

Only C1, C2 and C24 are measured in this PR. The other rows (C4, C8, C16, C32,
C48, C64 and the optional TP4 C8 point) are configurations to be run: their
one-hour P90 interactivity, E2E-normalized interactivity and token throughput
will come from runs on SemiAnalysis's machines, and until then their commands
and log expectations have not been checked by a measured run.

| Concurrency | Configuration | P90 interactivity | E2E-norm | Token throughput per GPU (tok/s) | SGLang MI355X 2026-12-19, P90 | ATOM vs SGLang | tokenspeed MI355X 2026-12-20, P90 |
|---|---|---:|---:|---:|---:|---:|---:|
| C1 | TP8, mono, MTP3 | 391.96 | 176.55 | 3,021 | 463.66 (TP8) | -15.5% | 369.56 (TP8) |
| C2 | TP8, mono, MTP3 | 309.87 | 174.26 | 3,131 | 354.15 (TP8) | -12.5% | 339.42 (TP8) |
| C4 | TP8, mono, MTP3 | not measured yet (to be run) | not measured yet | not measured yet | 285.79 (TP8) | - | 306.34 (TP8) |
| C8 | TP8 with mono or TP8 + DCP8 (A/B to decide), MTP3 | not measured yet (to be run) | not measured yet | not measured yet | 118.88 (TP4) | - | 174.54 (TP4) |
| C16 | TP8 + DCP8, MTP3 or MTP5 (A/B to decide) | not measured yet (to be run) | not measured yet | not measured yet | 59.14 (TP4) | - | 81.44 (TP4 + DCP4) |
| C24 | TP8 + DCP8, MTP3 | 73.76 | 58.93 | 17,656 | 40.60 (TP8 + DCP4, FP8, 2026-12-01) | +81.7% | 59.62 (TP4 + DCP4) |
| C32 | TP8 + DCP8, MTP3 or MTP5 (A/B to decide) | not measured yet (to be run) | not measured yet | not measured yet | - | - | 47.31 (TP4 + DCP4) |
| C48 | TP8 + DCP8, MTP3 or MTP5 (A/B to decide) | not measured yet (to be run) | not measured yet | not measured yet | - | - | 29.77 (TP4 + DCP4) |
| C64 | TP8 + DCP8, MTP3 or MTP5 (A/B to decide) | not measured yet (to be run) | not measured yet | not measured yet | - | - | - |
| C8 (optional) | TP4, MTP3, no plugin_poc | not measured yet (to be run) | not measured yet | not measured yet | 118.88 (TP4) | - | 174.54 (TP4) |

- The SGLang and tokenspeed columns are the public InferenceX single-node
  numbers for GLM-5.3 on MI355X (FP4, MTP, except the FP8 SGLang C24 entry),
  with each submission's own parallelism in brackets; they were not re-measured
  here. SGLang's 2026-12-19
  curve covers C1 to C20 on one node; its C32 and higher points are
  prefill/decode disaggregated and are not listed. For C24 the only single-node
  SGLang number is the 2026-12-01 FP8 curve.
- C24: five one-hour runs of main (`038724462` to `68f3f4992e`) on four nodes
  ranged from 73.05 to 74.48.
- Each point is a single hour on one node; a gap of a few percent to another
  framework in the middle of the curve is within run-to-run variation and is
  not a conclusion.

Accuracy (GSM8K, real MTP3 verification, all 1,319 questions, 5-shot chat
completions):

| Configuration | strict-match | flexible-extract |
|---|---:|---:|
| TP8, mono (`tp8-c1`), C1 | 0.9742 | 0.9742 |
| TP8, mono (`tp8-c2`), C2 | not measured yet | not measured yet |
| TP8 + DCP8 (`tp8-c24`), C24 | not measured yet | not measured yet |
| TP4, no plugin_poc, C8 (optional point) | not measured yet | not measured yet |

Only the C1 configuration is measured in this PR. The other three rows will be
run with the GSM8K command in section 4, alongside the one-hour runs above.
