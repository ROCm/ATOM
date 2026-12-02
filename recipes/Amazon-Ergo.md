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
  --num-warmups=$(( $CONC * 2 )) \
  --request-rate=inf --ignore-eos \
  --save-result --percentile-metrics="ttft,tpot,itl,e2el"
```

Performance on MI355X GPUs with the following environment:
- Date measured: 2026-12-02.
- Docker image: `rocm/atom-dev:nightly_202612011644`.
- ATOM: the Ergo PR (ROCm/ATOM#4078, commit b952bfa2).
- The FP8 KV cache server commands above, with no other flags.
- The TP4 rows come from two TP4 servers running side by side on GPUs 0-3 and 4-7, each taking part of the sweep.

TTFT is the median. With `--request-rate=inf`, the first `CONC` requests arrive together and wait on each other's
prefill, so the TTFT tail at high concurrency mostly measures that first wave.

### TP4 (4xMI355X, FP8 KV Cache)

| ISL  | OSL  | Concurrency | Num Prompts | Output Throughput (tok/s) | Total Throughput (tok/s) | Total Throughput per GPU (tok/s) | Median TTFT (ms) | Mean TPOT (ms) |
| ---- | ---- | ----------- | ----------- | ------------------------- | ------------------------ | -------------------------------- | ---------------- | -------------- |
| 1024 | 1024 | 1           | 10          | 53                        | 103                      | 26                               | 207.4            | 18.52          |
| 1024 | 1024 | 2           | 20          | 94                        | 190                      | 47                               | 220.5            | 20.58          |
| 1024 | 1024 | 4           | 40          | 171                       | 340                      | 85                               | 182.2            | 22.89          |
| 1024 | 1024 | 8           | 80          | 303                       | 605                      | 151                              | 188.9            | 25.63          |
| 1024 | 1024 | 16          | 160         | 511                       | 1,022                    | 255                              | 197.9            | 30.44          |
| 1024 | 1024 | 32          | 320         | 794                       | 1,586                    | 397                              | 210.6            | 38.66          |
| 1024 | 1024 | 64          | 640         | 1,211                     | 2,426                    | 607                              | 224.6            | 50.97          |
| 1024 | 1024 | 128         | 1280        | 1,727                     | 3,454                    | 863                              | 295.8            | 71.45          |
| 1024 | 1024 | 256         | 2560        | 2,316                     | 4,643                    | 1,161                            | 351.0            | 106.65         |
| 1024 | 8192 | 1           | 10          | 53                        | 59                       | 15                               | 207.8            | 18.76          |
| 1024 | 8192 | 2           | 20          | 97                        | 110                      | 27                               | 177.6            | 20.11          |
| 1024 | 8192 | 4           | 40          | 178                       | 200                      | 50                               | 182.2            | 22.18          |
| 1024 | 8192 | 8           | 80          | 312                       | 350                      | 88                               | 188.9            | 25.12          |
| 1024 | 8192 | 16          | 160         | 541                       | 609                      | 152                              | 196.8            | 28.96          |
| 1024 | 8192 | 32          | 320         | 869                       | 977                      | 244                              | 207.2            | 35.54          |
| 8192 | 1024 | 1           | 10          | 51                        | 427                      | 107                              | 789.0            | 18.98          |
| 8192 | 1024 | 2           | 20          | 87                        | 795                      | 199                              | 829.9            | 21.73          |
| 8192 | 1024 | 4           | 40          | 151                       | 1,347                    | 337                              | 817.4            | 25.19          |
| 8192 | 1024 | 8           | 80          | 249                       | 2,241                    | 560                              | 828.8            | 30.39          |
| 8192 | 1024 | 16          | 160         | 379                       | 3,412                    | 853                              | 828.2            | 40.13          |
| 8192 | 1024 | 32          | 320         | 516                       | 4,641                    | 1,160                            | 848.6            | 58.46          |
| 8192 | 1024 | 64          | 640         | 666                       | 6,021                    | 1,505                            | 876.5            | 90.95          |
| 8192 | 1024 | 128         | 1280        | 799                       | 7,193                    | 1,798                            | 1,490.1          | 151.79         |

### TP8 (8xMI355X, FP8 KV Cache)

| ISL  | OSL  | Concurrency | Num Prompts | Output Throughput (tok/s) | Total Throughput (tok/s) | Total Throughput per GPU (tok/s) | Median TTFT (ms) | Mean TPOT (ms) |
| ---- | ---- | ----------- | ----------- | ------------------------- | ------------------------ | -------------------------------- | ---------------- | -------------- |
| 1024 | 1024 | 1           | 10          | 55                        | 106                      | 13                               | 172.8            | 17.82          |
| 1024 | 1024 | 2           | 20          | 103                       | 207                      | 26                               | 135.6            | 18.95          |
| 1024 | 1024 | 4           | 40          | 195                       | 387                      | 48                               | 139.5            | 20.12          |
| 1024 | 1024 | 8           | 80          | 341                       | 682                      | 85                               | 144.8            | 22.73          |
| 1024 | 1024 | 16          | 160         | 614                       | 1,229                    | 154                              | 149.4            | 25.30          |
| 1024 | 1024 | 32          | 320         | 981                       | 1,961                    | 245                              | 157.9            | 31.19          |
| 1024 | 1024 | 64          | 640         | 1,570                     | 3,146                    | 393                              | 166.6            | 39.22          |
| 1024 | 1024 | 128         | 1280        | 2,347                     | 4,695                    | 587                              | 198.1            | 52.42          |
| 1024 | 1024 | 256         | 2560        | 3,295                     | 6,605                    | 826                              | 241.9            | 74.77          |
| 1024 | 8192 | 1           | 10          | 56                        | 62                       | 8                                | 112.0            | 17.99          |
| 1024 | 8192 | 2           | 20          | 102                       | 115                      | 14                               | 136.7            | 19.21          |
| 1024 | 8192 | 4           | 40          | 195                       | 219                      | 27                               | 139.9            | 20.23          |
| 1024 | 8192 | 8           | 80          | 348                       | 392                      | 49                               | 143.9            | 22.45          |
| 1024 | 8192 | 16          | 160         | 640                       | 720                      | 90                               | 148.6            | 24.46          |
| 1024 | 8192 | 32          | 320         | 1,068                     | 1,202                    | 150                              | 155.3            | 28.80          |
| 8192 | 1024 | 1           | 10          | 53                        | 450                      | 56                               | 580.4            | 18.19          |
| 8192 | 1024 | 2           | 20          | 95                        | 872                      | 109                              | 598.1            | 19.96          |
| 8192 | 1024 | 4           | 40          | 175                       | 1,555                    | 194                              | 606.4            | 21.92          |
| 8192 | 1024 | 8           | 80          | 290                       | 2,606                    | 326                              | 616.7            | 26.22          |
| 8192 | 1024 | 16          | 160         | 470                       | 4,231                    | 529                              | 610.1            | 32.44          |
| 8192 | 1024 | 32          | 320         | 670                       | 6,019                    | 752                              | 606.4            | 45.05          |
| 8192 | 1024 | 64          | 640         | 901                       | 8,137                    | 1,017                            | 628.0            | 67.28          |
| 8192 | 1024 | 128         | 1280        | 1,113                     | 10,022                   | 1,253                            | 1,036.8          | 108.89         |

On 8 GPUs, two TP4 servers match or beat one TP8 server at the same total concurrency, in both throughput and TPOT.
The gap is widest with long prompts (8192/1024: 2 x 6,021 tok/s at concurrency 64 each, against 10,022 tok/s at 128).
TP8 gives a single request the lowest latency, TTFT most of all.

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
