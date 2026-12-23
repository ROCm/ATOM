# GPT-OSS with SGLang on ROCm

This recipe runs `openai/gpt-oss-120b` with SGLang in the SGLang-ATOM image.
It uses SGLang's GPT-OSS implementation: GPT-OSS is not registered as an ATOM
external model in the plugin's [model registry](../atom/plugin/register.py).
For the native ATOM server, use the separate [GPT-OSS recipe](GPT-OSS.md).

The backend selection and EP restrictions below follow SGLang `v1.0.0`
(the pin selected by the [release workflow](../.github/workflows/docker-release.yaml)).
This recipe has not yet been validated with a complete model run; startup,
graph capture, GSM8K accuracy, and performance remain unverified. The older
import-only result is described under [Troubleshooting](#troubleshooting).

## Prepare the image and model

The example uses eight ROCm GPUs with TP8, EP1, and a single server. Set
`GPU_IDS` to the intended GPUs; keep the number of visible GPUs and `--tp-size`
consistent. Obtain the complete official GPT-OSS-120B checkpoint, including
its tokenizer and MXFP4 quantization metadata, before starting the server.

Run on the host:

```bash
export MODEL_DIR=/path/to/gpt-oss-120b
export OUTPUT_DIR="$PWD/gpt-oss-sglang-results"
export GPU_IDS=0,1,2,3,4,5,6,7
export IMAGE=rocm/atom-dev:sglang-latest

# Skip the download if MODEL_DIR already contains the complete checkpoint.
hf download openai/gpt-oss-120b --local-dir "$MODEL_DIR"
mkdir -p "$OUTPUT_DIR"

docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}' \
  | tee "$OUTPUT_DIR/image-digests.json"
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')

docker run --rm -it --name gpt-oss-sglang \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES="$GPU_IDS" \
  -v "${MODEL_DIR}:/models/gpt-oss-120b:ro" \
  -v "${OUTPUT_DIR}:/results" \
  --entrypoint /bin/bash "$IMAGE_ID"
```

The `hf` command is provided by the Hugging Face Hub CLI. The `sglang-latest`
tag can move, so keep the image digest and installed versions with the results.
The container above uses the local image ID obtained immediately after pulling.

Inside the container, record the environment before launching:

```bash
python3 -m pip freeze > /results/pip-freeze.txt
python3 -m pip show sglang triton triton-kernels lm-eval \
  | tee /results/package-versions.txt
python3 -c 'import torch; print("Torch:", torch.__version__, "HIP:", torch.version.hip)' \
  | tee /results/torch-version.txt
```

Use the SGLang and Triton-kernels versions selected together by the
[release workflow](../.github/workflows/docker-release.yaml) and
[base image](../docker/atom_release.dockerfile). If the installed SGLang version
differs from `v1.0.0`, check the corresponding release's arguments and backend
support before treating this as the same configuration. Do not replace just
one package to reproduce an old import result.

## Start the server

For the official MXFP4 checkpoint on ROCm, SGLang selects AITER attention and
its AITER-aware automatic MoE path when `SGLANG_USE_AITER=1`; see the pinned
[GPT-OSS backend selection](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/model_overrides/gpt_oss.py).
Start with that configuration:

```bash
set -o pipefail
unset SGLANG_EXTERNAL_MODEL_PACKAGE
export SGLANG_USE_AITER=1

python3 -m sglang.launch_server \
  --model-path /models/gpt-oss-120b \
  --served-model-name openai/gpt-oss-120b \
  --tp-size 8 \
  --ep-size 1 \
  --attention-backend aiter \
  --moe-runner-backend auto \
  --reasoning-parser gpt-oss \
  --context-length 8192 \
  --max-running-requests 32 \
  --mem-fraction-static 0.8 \
  --host 0.0.0.0 \
  --port 30000 \
  2>&1 | tee /results/server.log
```

The context, concurrency, and memory settings above define a starting
configuration, not a tuned performance result. Do not set
`SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models` or `--model-impl atom`
for this recipe; neither establishes an ATOM GPT-OSS plugin implementation.

### Explicit `triton` MoE variant

To test the runner discussed in [#2065](https://github.com/ROCm/ATOM/issues/2065),
stop the server and replace `--moe-runner-backend auto` with
`--moe-runner-backend triton`, keeping `--ep-size 1`. On SGLang `v1.0.0` the
former `triton_kernel` choice is just `triton`
([GPT-OSS override](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/model_overrides/gpt_oss.py#L104)).
This recipe keeps `--ep-size 1` for the explicit `triton` runner as the
validated layout from [#2065](https://github.com/ROCm/ATOM/issues/2065);
SGLang `v1.0.0` no longer asserts `ep_size == 1` for that backend at
startup (the old `triton_kernel` check is gone). Prefer `--attn-dp-size`
over the removed `--enable-dp-attention` pair when enabling attention DP.
The native ATOM DP + EP example does not establish EP support for this
runner or for other SGLang MoE backends. Record the selected backend
separately when comparing configurations.

## Check the service and a chat request

Leave the server running. From another host terminal, enter the same container:

```bash
docker exec -it gpt-oss-sglang bash
```

Then run:

```bash
curl -fsS http://127.0.0.1:30000/health
curl -fsS http://127.0.0.1:30000/v1/models | tee /results/models.json
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai/gpt-oss-120b","messages":[{"role":"user","content":"What is 17 + 25? Give the final answer."}],"temperature":0,"max_tokens":512}' \
  | tee /results/chat-smoke.json
```

Confirm that the response contains a final answer in the assistant's `content`,
not only reasoning text or a length-truncated response. A successful health
request alone does not validate generation or accuracy.

## Run GSM8K

The image's [base Dockerfile](../docker/atom_release.dockerfile) installs
`lm-eval[api]`. In the second container shell, run the full GSM8K test split
without `--limit`:

```bash
lm_eval --model local-chat-completions --apply_chat_template \
  --model_args model=openai/gpt-oss-120b,base_url=http://127.0.0.1:30000/v1/chat/completions,num_concurrent=16,max_retries=3,max_gen_toks=2048,tokenized_requests=False \
  --tasks gsm8k \
  --num_fewshot 3 \
  --gen_kwargs temperature=0 \
  --log_samples \
  --output_path /results/gsm8k
```

Keep the full result JSON and per-question outputs, including errors and
truncated answers, with the server log and environment record. Report the
completed question count and both strict/flexible extraction scores. The
native recipe's accuracy threshold is not a measured SGLang result; this
recipe does not yet claim a passing score or a performance improvement.

## Troubleshooting

- **`triton` + EP8 unvalidated:** this recipe still uses EP1 for the
  explicit `triton` runner. SGLang `v1.0.0` no longer rejects EP8 for
  that backend at startup; treat EP>1 as unmeasured here.
- **`routing` is undefined:** inspect the earlier optional `triton_kernels`
  import error and the actual package versions before adding a routing shim.
  Keep the image's paired SGLang, Triton, and Triton-kernels versions together.
- **Only an import probe passes:** this does not validate model startup,
  graph capture, or accuracy. The [older #2065 report](https://github.com/ROCm/ATOM/issues/2065#issuecomment-7091244186)
  used `rocm/atom-dev:nightly_202611171508` with the `git7cb7b059` Triton and
  Triton-kernels pair for an import check. That ATOM base image did not include
  SGLang and is not the serving-image validation for this recipe.
