# Qwen3.8 DFlash2

This recipe serves the BF16 `Qwen/Qwen3.8-27B` target with the
`incoai/Qwen3.8-27B-DFlash2` block drafter on gfx950. The supported scope is
text-only, TP1, PP1 and PCP1 through either native ATOM or the ATOM vLLM
plugin. Multimodal/MRoPE requests and the Qwen3.8 Mono program are refused.

## Dependencies

DFlash2 uses AIter's generic block-local convolution from
[#9110](https://github.com/ROCm/aiter/pull/9110) and its unified-attention
extension from
[#9114](https://github.com/ROCm/aiter/pull/9114). Both operations are available
in AIter main at `3f2a65e98178aa3bea85b9b145628835bd1062f2` and newer.
ATOM enables unified attention's default-off `bidirectional_query_block` mode;
it does not carry a local attention kernel.
The imported modules are
`aiter.ops.triton.conv.block_local_dynamic_conv1d` and
`aiter.ops.unified_attention`.

Install the merged AIter commit (or a newer release containing it):

```bash
git clone https://github.com/ROCm/aiter.git
cd aiter
git checkout --detach 3f2a65e98178aa3bea85b9b145628835bd1062f2
git submodule update --init --recursive
MAX_JOBS=64 PREBUILD_KERNELS=0 GPU_ARCHS=gfx950 python setup.py develop
cd -
pip install -e . --no-deps
```

The vLLM plugin additionally requires exactly the version and commit in
`atom/plugin/vllm/vllm-version.env`: vLLM 0.31.0 at
`db9527a46873454610df6dbedf79a36d6bf1a7f6`. The plugin is tested against
that pinned version; other vLLM builds are unsupported.
Before using the plugin commands, inspect the pinned installation's own CLI;
ATOM's repository tests do not validate vLLM's external argument parser:

```bash
vllm serve --help
```

## Runtime width

`NUM_SPECULATIVE_TOKENS` is a runtime choice from 1 through
`dflash_config.block_size - 1`. The current draft has block size 8, so its
range is 1 through 7. Width 7 is the maximum, not a production requirement.
The commands below deliberately use a non-7 width:

```bash
export NUM_SPECULATIVE_TOKENS=3
```

Restart the server after changing the width. Use the same value in the launch,
validation labels and benchmark metadata.

## Launch

Set model, cache and port variables once:

```bash
export TARGET_MODEL="Qwen/Qwen3.8-27B"
export DRAFT_MODEL="incoai/Qwen3.8-27B-DFlash2"
export HF_HOME="/models/huggingface-cache"
export API_PORT=8000
export ENGINE_PORT=8006
export PLUGIN_TARGET_PORT=8010
export PLUGIN_DFLASH_PORT=8011
export NUM_SPECULATIVE_TOKENS=3
export AITER_LOG_LEVEL=INFO
```

The `/models` value is a container-neutral mount point; change `HF_HOME` to
the cache location exposed to the runtime.

### Native ATOM

`ATOM_SPEC_LOSSLESS_SAMPLING=1` keeps sampled requests distribution-preserving
through DFlash2's probability-ratio verification. Greedy requests are
unchanged. Leave it unset only when intentionally testing greedy-proposal
fallback behavior.

```bash
export ATOM_SPEC_LOSSLESS_SAMPLING=1
python -m atom.entrypoints.openai_server \
  --model "${TARGET_MODEL}" \
  --draft-model "${DRAFT_MODEL}" \
  --method dflash \
  --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --server-port "${API_PORT}" \
  --port "${ENGINE_PORT}" \
  --tensor-parallel-size 1 \
  --kv_cache_dtype bf16 \
  --spec-decode-kv-cache-dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90
```

These limits admit text tokens only. DFlash2 rejects non-scalar MRoPE media
positions before forwarding rather than silently serving image or video input.

### vLLM with the ATOM plugin

Install the ATOM checkout so its vLLM platform and model-registry entry points
are visible. Keep `ATOM_DISABLE_VLLM_PLUGIN` unset.

```bash
export SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
vllm serve "${TARGET_MODEL}" \
  --host 0.0.0.0 \
  --port "${API_PORT}" \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --kv-cache-dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90 \
  --speculative-config "${SPECULATIVE_CONFIG}"
```

The plugin uses vLLM's DFlash2 speculator and ATOM's AIter convolution adapter.
Native `ATOM_SPEC_LOSSLESS_SAMPLING` is not a plugin setting; vLLM owns sampled
proposal and verification behavior on this path.

## Smoke test

Wait for health, inspect VRAM, then send greedy and sampled OpenAI-compatible
completion requests. Neither request exposes a public random-state control.

```bash
curl --fail "http://127.0.0.1:${API_PORT}/health"
rocm-smi --showmeminfo vram

curl --fail "http://127.0.0.1:${API_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Write one sentence about matrix multiplication.","max_tokens":32,"temperature":0}'

curl --fail "http://127.0.0.1:${API_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Name a practical use of parallel computing.","max_tokens":64,"temperature":0.8,"top_p":0.95}'
```

For native ATOM, inspect Prometheus metrics:

```bash
curl --fail "http://127.0.0.1:${API_PORT}/metrics" | \
  grep -E 'atom:mtp_(draft_tokens_total|accepted_tokens_total|acceptance_rate|average_tokens_per_forward)'
```

The exact exported samples are `atom:mtp_draft_tokens_total`,
`atom:mtp_accepted_tokens_total`, `atom:mtp_acceptance_rate` and
`atom:mtp_average_tokens_per_forward`. The draft counter's increase is the
native proposer marker. The `[MTP Stats]` log reports accepted/total draft
tokens, acceptance rate and average tokens per forward (the average acceptance
length). With sampled native requests, `DFlash2 sparse-q ratio verification
active` confirms that the lossless verifier ran. The vLLM path exposes its
SpecDecoding metrics; confirm nonzero proposed and accepted drafts and its mean
acceptance length there.

A sampled native validation run with the public Qwen3.8 target and DFlash2
checkpoint recorded 292 accepted drafts from 1,981 proposals (14.74% overall)
and an average 2.0318 committed tokens per forward at `S=7`.

Through the vLLM plugin at `S=3` (TP1, gsm8k 5-shot, greedy, bf16 KV cache),
three runs on MI350X recorded 0.8736 overall acceptance and per-position
0.941-0.942, 0.875 and 0.803-0.804, with gsm8k flexible-extract 0.725-0.729.
Tapping the target one layer early (the auxiliary layer IDs without their
`+1`) lowers this only to 0.8658 overall and 0.937, 0.868 and 0.793 per
position, so a floor 1.5 points under the measured runs does not catch that
mistake; one 0.5 points under them does. The nightly TP1 cell therefore gates
on 0.868 overall and 0.936, 0.870 and 0.798 per position. It serves with a bf16
KV cache: with fp8 the plugin target's gsm8k score falls to about 1% with or
without the draft, so acceptance measured there does not describe the draft.

## Correctness validation

The native public completion API exposes response text, usage and finish
reason. Internal token IDs and logprobs are not exposed by the public native
API. The checks below establish API-level equivalence from those public fields,
HTTP status and metrics; they are not internal token evidence.

### Native API equivalence

Run the target-only server first. It deliberately omits every speculative
flag.

#### Native target-only

```bash
export NATIVE_TARGET_PORT=8001
export NATIVE_TARGET_ENGINE_PORT=8007
export NATIVE_TARGET_JSON="$(mktemp)"
export NATIVE_TARGET_STATUS="$(mktemp)"
export NATIVE_TARGET_METRICS="$(mktemp)"
python -m atom.entrypoints.openai_server \
  --model "${TARGET_MODEL}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --server-port "${NATIVE_TARGET_PORT}" \
  --port "${NATIVE_TARGET_ENGINE_PORT}" \
  --tensor-parallel-size 1 \
  --kv_cache_dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90 > native-target.log 2>&1 &
SERVER_PID=$!
trap 'kill -TERM "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true' EXIT
until curl --fail "http://127.0.0.1:${NATIVE_TARGET_PORT}/health"; do sleep 2; done
curl --silent --show-error \
  --output "${NATIVE_TARGET_JSON}" \
  --write-out '%{http_code}' \
  "http://127.0.0.1:${NATIVE_TARGET_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Continue exactly: The result is","max_tokens":32,"temperature":0}' \
  > "${NATIVE_TARGET_STATUS}"
curl --fail "http://127.0.0.1:${NATIVE_TARGET_PORT}/metrics" \
  > "${NATIVE_TARGET_METRICS}"
kill -TERM "${SERVER_PID}"
wait "${SERVER_PID}"
trap - EXIT
```

Run DFlash2 on the original ports, issue the identical request, compare the
supported API fields, and stop it cleanly.

#### Native DFlash2

```bash
export NATIVE_DFLASH_JSON="$(mktemp)"
export NATIVE_DFLASH_STATUS="$(mktemp)"
export NATIVE_DFLASH_METRICS="$(mktemp)"
python -m atom.entrypoints.openai_server \
  --model "${TARGET_MODEL}" \
  --draft-model "${DRAFT_MODEL}" \
  --method dflash \
  --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --server-port "${API_PORT}" \
  --port "${ENGINE_PORT}" \
  --tensor-parallel-size 1 \
  --kv_cache_dtype bf16 \
  --spec-decode-kv-cache-dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90 > native-dflash.log 2>&1 &
SERVER_PID=$!
trap 'kill -TERM "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true' EXIT
until curl --fail "http://127.0.0.1:${API_PORT}/health"; do sleep 2; done
curl --silent --show-error \
  --output "${NATIVE_DFLASH_JSON}" \
  --write-out '%{http_code}' \
  "http://127.0.0.1:${API_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Continue exactly: The result is","max_tokens":32,"temperature":0}' \
  > "${NATIVE_DFLASH_STATUS}"
curl --fail "http://127.0.0.1:${API_PORT}/metrics" \
  > "${NATIVE_DFLASH_METRICS}"
python - \
  "${NATIVE_TARGET_JSON}" "${NATIVE_DFLASH_JSON}" \
  "${NATIVE_TARGET_STATUS}" "${NATIVE_DFLASH_STATUS}" \
  "${NATIVE_TARGET_METRICS}" "${NATIVE_DFLASH_METRICS}" <<'PY'
import json
import sys

target_json, dflash_json, target_status, dflash_status, target_metrics, dflash_metrics = (
    sys.argv[1:]
)
target, dflash = (
    json.load(open(path, encoding="utf-8"))
    for path in (target_json, dflash_json)
)
assert open(target_status, encoding="utf-8").read() == "200"
assert open(dflash_status, encoding="utf-8").read() == "200"
assert target["choices"][0]["text"] == dflash["choices"][0]["text"]
assert target["usage"]["completion_tokens"] == dflash["usage"]["completion_tokens"]
assert target["choices"][0]["finish_reason"] == dflash["choices"][0]["finish_reason"]

def metric_names(path):
    lines = open(path, encoding="utf-8")
    return {
        line.split(None, 1)[0].split("{", 1)[0]
        for line in lines
        if line.strip() and not line.startswith("#")
    }

target_names = metric_names(target_metrics)
dflash_names = metric_names(dflash_metrics)
assert target_names and dflash_names and target_names.intersection(dflash_names)
assert "atom:mtp_draft_tokens_total" in dflash_names
print("native greedy text, length, finish reason, HTTP status and metrics match")
PY
kill -TERM "${SERVER_PID}"
wait "${SERVER_PID}"
trap - EXIT
```

### Plugin API equivalence

Keep the ATOM plugin enabled for both arms. Run one server at a time so the
comparison changes only speculative decoding.

#### Plugin target-only

```bash
export PLUGIN_TARGET_JSON="$(mktemp)"
vllm serve "${TARGET_MODEL}" \
  --host 0.0.0.0 \
  --port "${PLUGIN_TARGET_PORT}" \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --kv-cache-dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90 > plugin-target.log 2>&1 &
SERVER_PID=$!
trap 'kill -TERM "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true' EXIT
until curl --fail "http://127.0.0.1:${PLUGIN_TARGET_PORT}/health"; do sleep 2; done
curl --fail "http://127.0.0.1:${PLUGIN_TARGET_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Continue exactly: The result is","max_tokens":32,"temperature":0}' \
  > "${PLUGIN_TARGET_JSON}"
kill -TERM "${SERVER_PID}"
wait "${SERVER_PID}"
trap - EXIT
```

#### Plugin DFlash2

```bash
export PLUGIN_DFLASH_JSON="$(mktemp)"
export SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
vllm serve "${TARGET_MODEL}" \
  --host 0.0.0.0 \
  --port "${PLUGIN_DFLASH_PORT}" \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --kv-cache-dtype bf16 \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --gpu-memory-utilization 0.90 \
  --speculative-config "${SPECULATIVE_CONFIG}" > plugin-dflash.log 2>&1 &
SERVER_PID=$!
trap 'kill -TERM "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true' EXIT
until curl --fail "http://127.0.0.1:${PLUGIN_DFLASH_PORT}/health"; do sleep 2; done
curl --fail "http://127.0.0.1:${PLUGIN_DFLASH_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Continue exactly: The result is","max_tokens":32,"temperature":0}' \
  > "${PLUGIN_DFLASH_JSON}"
python - "${PLUGIN_TARGET_JSON}" "${PLUGIN_DFLASH_JSON}" <<'PY'
import json
import sys

target, dflash = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
assert target["choices"][0]["text"] == dflash["choices"][0]["text"]
print("plugin greedy response text matches")
PY
curl --fail "http://127.0.0.1:${PLUGIN_DFLASH_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.8-27B","prompt":"Name a practical use of parallel computing.","max_tokens":64,"temperature":0.8,"top_p":0.95}'
kill -TERM "${SERVER_PID}"
wait "${SERVER_PID}"
trap - EXIT
```

For sampled requests, do not require request-by-request equality. Run a
sufficiently large fixed prompt set against fresh target-only and DFlash2
servers and compare the sampled distribution by output length, token frequency
or task score. Check that the accepted-draft ratio and average acceptance
length are plausible across repeats; do not claim deterministic replay.

Run an `S=1`, `S=3`, `S=7` smoke matrix. Restart for each width, repeat the
health, greedy and sampled checks, and confirm proposed/accepted draft counters
increase. This covers minimum, non-7 and maximum widths.

## Tests

Focused repository tests:

```bash
pytest -q tests/test_arg_utils_spec.py
pytest -q tests/gpu/test_qwen38_dflash2.py
pytest -q tests/plugin/test_vllm_dflash2.py
pytest -q tests/model_ops/test_dflash2_unified_attention.py
```

From the checked-out AIter tree on gfx950:

```bash
pytest -q op_tests/triton_tests/conv/test_block_local_dynamic_conv1d.py
pytest -q op_tests/triton_tests/attention/test_unified_attention.py
python op_tests/op_benchmarks/triton/bench_block_local_dynamic_conv1d.py
python op_tests/op_benchmarks/triton/bench_unified_attention.py \
  -bidirectional_query_block
```

These benchmark commands use the pinned PR scripts' documented defaults.
Inspect that pinned AIter source before adding version-specific options; ATOM's
tests validate these paths, not AIter's external command-line parser.

Benchmark either server with ATOM's repository-native client:

```bash
python -m atom.benchmarks.benchmark_serving \
  --backend vllm \
  --base-url "http://127.0.0.1:${API_PORT}" \
  --model "${TARGET_MODEL}" \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --random-range-ratio 1.0 \
  --num-prompts 64 \
  --max-concurrency 8 \
  --request-rate inf \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el
```

Record the configured width beside throughput and latency results.

## Known limits and troubleshooting

- **Text only:** multimodal input and non-identical MRoPE position planes are
  rejected. Equal text position planes are collapsed to scalar positions.
- **No Mono:** the Qwen3.8 Mono program is refused with DFlash2; disable that
  deployment rather than expecting a fallback inside Mono.
- **AIter minimum:** missing convolution or the unified-attention extension
  means the installed AIter predates merged commit
  `3f2a65e98178aa3bea85b9b145628835bd1062f2`. Install that commit or a newer
  AIter release.
- **Width:** startup rejects values outside
  `1..dflash_config.block_size - 1`. A value below the training maximum is
  valid and may change accepted length and throughput.
- **Plugin contract:** install the vLLM version and commit recorded in
  `atom/plugin/vllm/vllm-version.env`. The plugin is tested against that pin;
  other vLLM builds are unsupported.
- **Sampled native requests:** keep `ATOM_SPEC_LOSSLESS_SAMPLING=1` and look
  for the sparse-q verifier marker. Do not combine it with forced synthetic
  acceptance controls.
