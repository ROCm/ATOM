# WeMM-Video-4B (BF16 / FP8) via ROCm/ATOM

Native `WeMMVideoForConditionalGeneration` support: image, audio and video input
on the native engine and the OpenAI-compatible chat API.

Verified on RX 9070 XT (gfx1201); not yet run on Instinct.

## Model

[`tencent/WeMM-Video-4B`](https://huggingface.co/tencent/WeMM-Video-4B) (BF16,
11.2 GB) or [`tencent/WeMM-Video-4B-FP8`](https://huggingface.co/tencent/WeMM-Video-4B-FP8)
(7.66 GB: the decoder's linear layers in FP8, everything else BF16).

The decoder and the ViT are Qwen3.5-4B's. The audio tower (a Whisper large-v3
encoder and a 2-layer Q-Former, 300 tokens per 30 s segment) and the video input
are WeMM's own.

```bash
hf download tencent/WeMM-Video-4B-FP8 --local-dir <model_dir>
```

## Launch

Qwen3.5's linear-attention layers keep about 25 MB of recurrent state per
concurrent request, reserved for every `--max-num-seqs` slot (the default 512 is
12.6 GB): lower it. With the audio tower the FP8 model takes about 9.8 GB.

On gfx1201 the engine needs the environment of the
[Qwen3-8B-FP8 recipe](Qwen3-8B-FP8.md), plus the two fused-norm kernels that only
build on CDNA switched off:

```bash
export ATOM_USE_UNIFIED_ATTN=1 ATOM_USE_TRITON_GEMM=1 AITER_ROPE_NATIVE_BACKEND=1
export ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_RMSNORM_QUANT=0
export ATOM_LLAMA_ENABLE_AITER_TRITON_FUSED_SILU_MUL_QUANT=0
export ATOM_ENABLE_ALLREDUCE_RMSNORM_FUSION=0
export ATOM_ENABLE_AITER_FUSED_QK_GEMMA_RMSNORM=0
export ATOM_ENABLE_AITER_FUSED_GEMMA_RMSNORM_GROUP_QUANT=0

python -m atom.entrypoints.openai_server \
  --model <model_dir> \
  --level 0 --kv_cache_dtype bf16 --block-size 64 -tp 1 \
  --max-model-len 16384 --max-num-seqs 8 \
  --gpu-memory-utilization 0.7 \
  --server-port 8000
```

For the BF16 checkpoint use `--gpu-memory-utilization 0.9` on a 16 GB card.

## Requests

Images, audio and video go in as content parts of `user` messages, and can be
mixed in one request. Sources are base64 data URLs (see
[API image input](../docs/api_image_input.md)).

```bash
AUDIO_BASE64=$(base64 -w 0 speech.flac)
VIDEO_BASE64=$(base64 -w 0 clip.mp4)

curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "WeMM-Video-4B",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Describe the video in one sentence, then transcribe the audio."},
          {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,'"$VIDEO_BASE64"'"}},
          {"type": "input_audio", "input_audio": {"data": "'"$AUDIO_BASE64"'", "format": "flac"}}
        ]
      }
    ],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 256,
    "temperature": 0
  }'
```

- **Audio:** any format libsndfile reads (WAV, FLAC, OGG, MP3, ...), any rate and
  channel count; it is resampled to 16 kHz mono. `{"type": "audio_url", "audio_url":
  {"url": ...}}` is accepted too.
- **Video:** any format libav reads (MP4, MKV, WebM, ...). Frames are sampled with
  the checkpoint's policy: 2 per second, 4 to 128 frames, in pairs, with a pixel
  budget shared by all frames.
- **A video's own audio track is not read.** Pass the sound as a separate audio item.

## Verified results on RX 9070 XT (gfx1201, 16 GB), FP8

Against the checkpoint's own code and `transformers`' native Qwen3.5 with WeMM's
weights:

- Inputs are identical to the checkpoint's processor: 4 audio and 6 video cases
  (token ids equal, features and pixels differ by 0); the frame policy agrees on
  2000 of 2000 cases. The audio tower in fp32 has a relative error of 1.5e-6, the
  ViT of 6.2e-6.
- Greedy decoding: 5 of 5 audio cases produce the checkpoint model's token sequence
  exactly; images (3 of 7), videos (1 to 2 of 6) and two-image requests (1 of 2)
  are partly identical, the rest diverge where two candidates are nearly tied and
  score the same under the reference.
- Text log-probabilities with BF16 weights over 960 generated tokens: mean absolute
  difference 0.0065 to `transformers` bf16, whose own sdpa-versus-eager gap is 0.0069.
- 300 to 700 prompt tokens: TTFT 0.15-0.3 s, then 10.5 ms/token.

On gfx1201 the linear-attention kernels autotune per input shape on first use and
the results are not cached across processes: expect about 6 s at the first prefill
of a process, and 50 to 180 s the first time a new video size or frame count is seen.

## Not supported yet

A video's own audio track, per-request frame options, and zip frame archives. A
video is decoded sequentially in one pass, which is exact but slow for long files.
