export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
# GLM-5.3 AgentX Recipe on MI355X
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
This recipe runs the SemiAnalysis/Weka AgentX replay workload against
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
GLM-5.3 (MXFP4 experts, FP8 attention) with ATOM on one 8x MI355X node. It
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
covers the standalone single-node deployment at three concurrency points: C1,
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
C2 and C24.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
**GLM-5.3 runs on ATOM main plus the out-of-tree
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
[plugin_poc](https://github.com/aifw-kernel-poc/plugin_poc) package.** The
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
GLM-5.3 specific decode work does not live in ATOM; plugin_poc loads it through
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
ATOM's extension points (`ATOM_EXTENSIONS`, `atom/extensions.py`) and a recipe
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
file per concurrency point. Every command and number below uses both. ATOM and
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
AITER themselves are unpatched.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
All points use:
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (attention weights are block FP8 as shipped;
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  no online re-quantization)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- TP8 on 8x MI355X (`gfx950`); C24 adds decode context parallel 8
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- FP8 KV cache, FP4 index cache, 64-token blocks, native prefix caching
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- MTP with three draft tokens, forced acceptance length 2.94 (the InferenceX
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  golden AL for GLM-5.3 at depth 3) for performance runs
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- the AgentX workload: public dataset `semianalysis_cc_traces_weka_062126`,
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  3,600 s per point
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## What plugin_poc adds
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Point | plugin_poc recipe | What it serves | `ATOM_MONO_ENABLE` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
|---|---|---|---|
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C1 | `recipes/glm53/tp8-c1` | GLM mono decode for every MoE layer and the MTP draft layer (block-FP8 attention read as stored), plus AITER's adaptive top-k for the DSA indexer decode | `1` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C2 | `recipes/glm53/tp8-c2` | the same as C1 for one or two requests per step | `1` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C24 | `recipes/glm53/tp8-c24` | the adaptive top-k only; mono is off because it does not serve decode context parallel | `0` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Everything else (scheduler, prefill, KV and index caches, MTP, DCP) is ATOM
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
main's own code. A recipe is fixed for the life of the process: to change
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
points, restart the server.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## 1. Environment
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Item | Value |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
|---|---|
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Hardware | 8x MI355X (`gfx950`) |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Docker image | `rocm/atom-dev:nightly_202612070634` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Image digest | `sha256:5035759e31cc664274c45dc85a82d1e4dc31bfe26331dff250a0e7532d2ac999` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| ATOM | `main` at `68f3f4992e5c6730ef60810e8d956428ce23297c` (the commit every result below was measured on), served from a checkout on `PYTHONPATH` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| AITER | the image's (it already carries `aiter.plugin`) |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| plugin_poc | `f58ed8c0745be1161f385a3f70388cc968578ff2` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Model | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
docker run -it --name glm-5.3-agentx --network host --ipc host --shm-size 128g \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  -v /path/to/models:/models:ro \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  rocm/atom-dev:nightly_202612070634 bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Inside the container, fetch ATOM main and plugin_poc and register the plugin's
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
entry points (`atom.extensions` for ATOM, `aiter.plugins` for AITER):
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export ATOM_DIR=/workspace/ATOM
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export PLUGIN_DIR=/workspace/plugin_poc
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
git clone https://github.com/ROCm/ATOM.git "${ATOM_DIR}"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
git -C "${ATOM_DIR}" checkout 68f3f4992e5c6730ef60810e8d956428ce23297c
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
git clone https://github.com/aifw-kernel-poc/plugin_poc.git "${PLUGIN_DIR}"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
git -C "${PLUGIN_DIR}" checkout f58ed8c0745be1161f385a3f70388cc968578ff2
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
pip install --no-deps --no-build-isolation -e "${PLUGIN_DIR}"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export PYTHONPATH="${ATOM_DIR}"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
# A new ATOM tree or a new recipe changes what gets compiled.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
rm -rf "${HOME}/.cache/atom/"*
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
# Optional: validate a recipe on CPU before the launch.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
python3 -m core.host.plugin_recipe "${PLUGIN_DIR}/recipes/glm53/tp8-c1"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## 2. Start the Server
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Start a fresh server for each concurrency point.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Concurrency | Parallelism | `--max-num-seqs` | `--cudagraph-capture-sizes` | `--gpu-memory-utilization` | Mono |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
|---|---|---:|---|---:|---|
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C1 | TP8 | 1 | `[1]` | 0.95 | on |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C2 | TP8 | 4 | `[1,2,4]` | 0.95 | on |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C24 | TP8 + DCP8 | 48 | `[1,2,4,8,12,...,48]` (step 4) | 0.90 | off |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Shared by all points: `--kv_cache_dtype fp8 --index_cache_dtype fp4
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
--block-size 64 --enable_prefix_caching --max-num-batched-tokens 16384
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
--method mtp --num-speculative-tokens 3 --spec-decode-acceptance-length 2.94`.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
C24 runs at memory utilization 0.90, not 0.95: at 0.95, 4 of 7 hour-long runs
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
stalled or ran out of memory in the indexer top-k all-gather; at 0.90, 5 of 5
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
were clean at the same throughput.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
The environment below must match the recipe's `env` block. plugin_poc refuses
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
to start when the server environment sets one of these keys to a different
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
value.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export PYTHONNOUSERSITE=1
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export AITER_QUICK_REDUCE_QUANTIZATION=NONE
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export AITER_USE_FLYDSL_MOE_SORTING=1
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export ATOM_EXTENSIONS=plugin_poc
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export PLUGIN_POC_ARM=plugin
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
EXTRA_ARGS=()
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
case "${CONC}" in
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  1)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    RECIPE=tp8-c1; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=1
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    CUDAGRAPH_CAPTURE_SIZES='[1]'; GPU_MEM_UTIL=0.95
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    ;;
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  2)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    RECIPE=tp8-c2; ATOM_MONO_ENABLE=1; MAX_NUM_SEQS=4
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4]'; GPU_MEM_UTIL=0.95
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    ;;
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  24)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    RECIPE=tp8-c24; ATOM_MONO_ENABLE=0; MAX_NUM_SEQS=48
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    CUDAGRAPH_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,36,40,44,48]'; GPU_MEM_UTIL=0.90
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    EXTRA_ARGS=(--decode-context-parallel-size 8)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    ;;
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  *)
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    echo "Unsupported CONC=${CONC}" >&2
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    exit 2
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
    ;;
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
esac
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export ATOM_MONO_ENABLE
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export PLUGIN_POC_RECIPE="${PLUGIN_DIR}/recipes/glm53/${RECIPE}/serve.json"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
python3 -m atom.entrypoints.openai_server \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --model "${MODEL_DIR}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --served-model-name amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --trust-remote-code \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --host 0.0.0.0 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --server-port 8000 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --tensor-parallel-size 8 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  "${EXTRA_ARGS[@]}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --enable_prefix_caching \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --max-num-batched-tokens 16384 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --kv_cache_dtype fp8 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --index_cache_dtype fp4 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --block-size 64 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --method mtp \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --num-speculative-tokens 3 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --spec-decode-acceptance-length 2.94 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --max-num-seqs "${MAX_NUM_SEQS}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --cudagraph-capture-sizes "${CUDAGRAPH_CAPTURE_SIZES}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  2>&1 | tee "server-glm-5.3-c${CONC}.log"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Check the server log before using a number:
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- every point: one `extensions: loaded plugin_poc` line per TP rank (8). Without
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  them the server ran ATOM alone, with no error.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- C1 and C2: `glm53-mono: GLM mono decode installed` on each rank and a
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  `GLM-5.2 MonoKernel on: atom::glm53_mono_...` line, with no `MonoKernel off`
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  or `fallback` line. A line naming `atom::glm5_mono_` means ATOM's own mono
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  served, not the plugin's.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- C24: `MonoKernel off: switched off` is expected (mono is disabled on purpose).
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
### Forced Acceptance Semantics
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
`--spec-decode-acceptance-length 2.94` fixes the mean acceptance length; the
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
draft and the target verification still run. 2.94 is depth 3 of the InferenceX
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
golden AL file `glm-5.3-nvfp4__mtp__native__default-default.yaml`. This mode is
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
**performance-only**: remove the flag for GSM8K or any other accuracy run.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## 3. Run the AgentX Benchmark
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
The numbers below were taken with the InferenceX AgentX client
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
(`agentx-harness==1.0.14`). From an InferenceX checkout, against the server
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
above:
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export CONC=${CONC:-1}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
export OUTPUT_DIR=${OUTPUT_DIR:-results/glm-5.3-agentx-c${CONC}}
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
mkdir -p "${OUTPUT_DIR}"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
env -u PYTHONPATH \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  CONC="${CONC}" DURATION=3600 AIPERF_EXPERIMENTAL_FAST=0 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  FRAMEWORK=atom PRECISION=fp4 TP=8 GPU_COUNT=8 EP_SIZE=1 DP_ATTENTION=false \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  SPEC_DECODING=mtp IS_MULTINODE=false EVAL_ONLY=false KV_OFFLOADING=none \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  MODEL="${MODEL_DIR}" SERVED_MODEL_NAME=amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  MODEL_PREFIX=glm5.3 PORT=8000 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  RESULT_DIR="${OUTPUT_DIR}" RESULT_FILENAME="agentx_c${CONC}" AGENTIC_OUTPUT_DIR="${OUTPUT_DIR}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  AIPERF_APPLY_CHAT_TEMPLATE=true \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  AIPERF_REQUIRED_SERVER_METRIC_PREFIX=atom: \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  AIPERF_SERVER_METRICS_URLS=http://localhost:8000/metrics \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=0 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  bash benchmarks/srt_agentic.sh 2>&1 | tee "${OUTPUT_DIR}/client.log"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
The client installs the harness into its own virtual environment and runs:
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
agentx profile \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --url http://localhost:8000 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --model amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --tokenizer "${MODEL_DIR}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --tokenizer-trust-remote-code \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --concurrency "${CONC}" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --benchmark-duration 3600 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --server-metrics http://localhost:8000/metrics \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --public-dataset semianalysis_cc_traces_weka_062126 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --apply-chat-template \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --output-artifact-dir "${OUTPUT_DIR}/aiperf_artifacts"
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Do not install `agentx-harness` into the server's Python environment.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
`--model` on the client must equal the server's `--served-model-name`.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## 4. Accuracy
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Restart the server without `--spec-decode-acceptance-length` (real MTP
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
verification) and run GSM8K through chat completions, 5-shot, greedy, with
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
`num_concurrent` equal to the point's concurrency:
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```bash
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
python3 -m lm_eval \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --model local-chat-completions \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --apply_chat_template \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --tasks gsm8k \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --num_fewshot 5 \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --model_args "model=amd/GLM-5.3-Quark-MXFP4-AttnFP8,base_url=http://localhost:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=${CONC},timeout=1800,tokenized_requests=False,max_length=1048576" \
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  --gen_kwargs max_tokens=16384,temperature=0
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
```
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
The chat template opens a thinking block, so every answer carries its full
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
reasoning; allow for long outputs at C1.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
## 5. Results
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
AgentX, 3,600 s per point, MI355X TP8, plugin_poc `f58ed8c0`, forced AL 2.94.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
P90 interactivity and E2E-normalized interactivity are in tok/s/user (higher is
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
better). Every number is ATOM main `68f3f4992e` (2026-12-17), set up as in
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
sections 1-3; each row is one hour on one node.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Concurrency | Configuration | P90 interactivity | E2E-norm | SGLang on MI355X (InferenceX public), P90 | ATOM vs SGLang |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
|---|---|---:|---:|---:|---:|
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C1 | TP8, mono, MTP3 | 391.96 | 176.55 | 385.4 | +1.7% |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C2 | TP8, mono, MTP3 | 309.87 | 174.26 | 306.2 | +1.2% |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| C24 | TP8 + DCP8, MTP3 | 73.76 | 58.93 | 40.6 | +81.7% |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- C24: five one-hour runs of main (`038724462` to `68f3f4992e`) on four nodes
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  ranged from 73.05 to 74.48.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
- The SGLang column is the public InferenceX number for GLM-5.3 on MI355X; it
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
  was not re-measured here.
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
Accuracy (GSM8K, C1 configuration, real MTP3 verification, all 1,319
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
questions, 5-shot chat completions):
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}

export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| Filter | Value |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
|---|---:|
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| strict-match | 0.9742 |
export MODEL_DIR=${MODEL_DIR:-/models/GLM-5.3-Quark-MXFP4-AttnFP8}
| flexible-extract | 0.9742 |
