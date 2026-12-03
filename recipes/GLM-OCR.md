# GLM-OCR (bf16) via ROCm/ATOM

Native `GlmOcrForConditionalGeneration` support: image input on the native engine
and the OpenAI-compatible chat API.

Verified on RX 9070 XT (gfx1201); not yet run on Instinct.

## Model

[`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR): 2.65 GB of bf16
weights. A 0.5B GLM decoder (16 layers, GQA, sandwich norms, interleaved MRoPE)
behind a 24-block ViT (patch 14, 2D RoPE, 2x2 merge). Images only: the
checkpoint's video tokens and its MTP layer are not read.

```bash
hf download zai-org/GLM-OCR --local-dir <model_dir>
```

## Launch

On gfx1201 the engine needs the environment of the
[Qwen3-8B-FP8 recipe](Qwen3-8B-FP8.md):

```bash
export ATOM_USE_UNIFIED_ATTN=1 ATOM_USE_TRITON_GEMM=1 AITER_ROPE_NATIVE_BACKEND=1
export ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT=0
export ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_SILU_MUL_QUANT=0
export ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION=0

python -m atom.entrypoints.openai_server \
  --model <model_dir> \
  --level 0 --kv_cache_dtype bf16 --block-size 64 -tp 1 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.5 \
  --server-port 8000
```

On a 16 GB card keep `--gpu-memory-utilization` at 0.6 or below: the ViT needs
another 1-2 GB for a scanned page (24,000 patches), outside the KV pool.

## Image request

```bash
IMAGE_BASE64=$(base64 -w 0 invoice.png)

curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-OCR",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Transcribe all the text in this image."},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE_BASE64"'"}}
        ]
      }
    ],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 1024,
    "temperature": 0
  }'
```

GLM-OCR is a thinking model. Switch thinking off for transcription (`enable_thinking:
false`, as above); leave it on for questions that need reasoning over the page.

## Verified results on RX 9070 XT (gfx1201, 16 GB)

Against `transformers` (`GlmOcrForConditionalGeneration`), greedy decoding:

- 6 (image, prompt) cases: the generated token sequences are identical.
- MRoPE positions identical to `GlmOcrModel.get_rope_index`; the ViT in fp32 has a
  relative error of 8.1e-5.
- Text log-probabilities over 539 generated tokens: mean absolute difference 0.0067
  to transformers bf16, whose own gap to fp32 is 0.0053.

| Input | Prompt tokens | TTFT | Decode |
|---|---|---:|---:|
| invoice | 885 | 1.5 s | 5 ms/token |
| A4 page, 300 dpi | 6069 | 3.3 s | 5 ms/token |
