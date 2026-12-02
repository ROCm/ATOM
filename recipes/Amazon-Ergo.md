# Amazon Ergo Usage Guide

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a Mixture-of-Experts model from Amazon for software
engineering and agentic work: 1.1T total parameters, 55B active per token, and a 1M-token context. ATOM provides
built-in support via `ErgoForCausalLM`, text only. Its architecture:
* Hybrid attention: 48 sliding-window layers (512 tokens, GPT-J RoPE) and 16 global layers with no position
  embedding (every 4th layer), GQA with 64 query and 8 KV heads, and QK RMSNorm.
* An FP32 residual stream with learned residual gates around every attention and MoE block.
* A dense ReLU² MLP in layer 0. Every other layer has 256 routed, non-gated ReLU² experts with sigmoid top-8 routing,
  plus a shared expert. Each expert has its own learned RMSNorm on its output, applied before the weighted sum.

ATOM serves the MXFP4 checkpoint (`Amazon-FMR/Ergo`, 626 GB) as stored. The routed experts are MXFP4, with MXFP8
activations; the rest of the model stays BF16 or FP32.

## Preparing environment

Pull the latest docker from https://hub.docker.com/r/rocm/atom/ :
```bash
docker pull rocm/atom:latest
```
All the operations below will be executed inside the container.

## Launching server

### Serving on 4xMI355X GPUs (TP4, FP8 KV Cache)

```bash
python -m atom.entrypoints.openai_server \
  --model Amazon-FMR/Ergo \
  --kv_cache_dtype fp8 -tp 4
```

### Serving on 8xMI355X GPUs (TP8, FP8 KV Cache)

```bash
python -m atom.entrypoints.openai_server \
  --model Amazon-FMR/Ergo \
  --kv_cache_dtype fp8 -tp 8
```

### Serving on 4xMI355X GPUs (TP4, BF16 KV Cache)

```bash
python -m atom.entrypoints.openai_server \
  --model Amazon-FMR/Ergo \
  -tp 4
```

Tips on server configuration:
- **Memory:** the checkpoint fits 4 x MI355X, about 157 GB of weights per GPU. TP8 halves that and leaves more room
  for the KV cache.
- **Experts:** the routed experts are split across the TP ranks whole, 64 per rank at TP4 and 32 at TP8. An expert's
  output is normalized before the weighted sum, so an expert cannot be split. No `--enable-expert-parallel` flag is
  needed. DP attention has not been validated.
- **No extra flags:** `--trust-remote-code` is not needed, and neither is a transformers version that knows Ergo.
  ATOM loads `model_type: ergo` itself.

## Chat requests

Ergo always reasons before it answers. ATOM has no Ergo reasoning parser yet, so the reasoning comes back inline in
`content`, ahead of the answer. Leave enough `max_tokens` for both:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Amazon-FMR/Ergo",
  "messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}],
  "max_tokens": 2048,
  "temperature": 0
}'
```

## Performance baseline

The following script can be used to benchmark the performance:

```bash
python -m atom.benchmarks.benchmark_serving \
  --model=Amazon-FMR/Ergo --backend=vllm --base-url=http://localhost:8000 \
  --dataset-name=random \
  --random-input-len=${ISL} --random-output-len=${OSL} \
  --random-range-ratio=0.8 \
  --num-prompts=$(( $CONC * 10 )) \
  --max-concurrency=$CONC \
  --request-rate=inf --ignore-eos \
  --save-result --percentile-metrics="ttft,tpot,itl,e2el"
```

### Accuracy test

We use the gsm8k dataset for the accuracy test, the same as CI. Install `lm-eval` first:

```bash
pip install lm-eval[api]
```

Then run:

```bash
lm_eval \
  --model local-completions \
  --model_args model=Amazon-FMR/Ergo,base_url=http://localhost:8000/v1/completions,num_concurrent=65,max_retries=3,tokenized_requests=False,trust_remote_code=True \
  --tasks gsm8k \
  --num_fewshot 3
```

Here are the reference values on MI355X (`rocm/atom-dev:nightly_202612011644`, CUDA graphs).

TP4, FP8 KV cache:
```bash
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     3|exact_match|↑  |0.9310|±  |0.0070|
|     |       |strict-match    |     3|exact_match|↑  |0.9287|±  |0.0071|
```

TP8, FP8 KV cache:
```bash
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     3|exact_match|↑  |0.9265|±  |0.0072|
|     |       |strict-match    |     3|exact_match|↑  |0.9234|±  |0.0073|
```

TP4, BF16 KV cache:
```bash
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     3|exact_match|↑  |0.9340|±  |0.0068|
|     |       |strict-match    |     3|exact_match|↑  |0.9318|±  |0.0069|
```

CI accuracy threshold (nightly, TP4 and TP8 with an FP8 KV cache): `flexible-extract ≥ 0.90`.

A needle placed beyond the 512-token sliding window, in a prompt of about 3,000 tokens, is found in all three
configurations.

## Not supported yet

- The DSpark speculative drafter (`Amazon-FMR/Ergo-dspark`).
- The reasoning and tool-call parsers.
- Pipeline parallelism and `torch.compile` of the model. CUDA graphs work.
