# MAGI-2 Usage Guide (text to video and audio)

MAGI-2 turns a prompt into a video with sound: up to 10 s of 1280x720 at 25 fps
plus a 44.1 kHz audio track, in 16 denoise steps without classifier-free
guidance. It runs on `atom/diffusion/`; [MiniMax-H3](MiniMax-H3.md) describes
that subsystem. Text to video is the only task. Reference images, videos and
audio are refused.

Tested on 8x MI355X (gfx950) in BF16; other GPU types are refused. Weights are
under the MAGI Model Community License; read it before you use or publish
anything made with them.

## Preparing environment

Use the `rocm/atom-dev` image (tested with `nightly_202612281448`) with a
version of ATOM that has `atom/diffusion/models/magi2`. Attention needs an aiter
with ROCm/aiter#5798, merged on 2026-09-28; the image has it. The image has no
`av`, which writes the MP4:

```bash
pip install av
```

The model root holds one directory per download, and a manifest you write:

```
base/              DiT shards and audio_latent_stats.safetensors
text_encoder/      Qwen3.5-27B
turbo_vae/         video decoder
ear_vae/           audio decoder
model_index.json   {"_class_name": "Magi2Pipeline"}
```

```bash
export MAGI2_ROOT=/data/models/MAGI-2
echo '{"_class_name": "Magi2Pipeline"}' > $MAGI2_ROOT/model_index.json
```

## Launching the server

```bash
python -m atom.diffusion.entrypoints.diffusion_server \
  --model $MAGI2_ROOT --num-gpus 8 --output-dir /data/outputs --port 30010
```

The experts alone take 864 GiB, split over the GPUs, so fewer than 8 do not leave
room for a clip. The server answers once every GPU has its weights and has run one
warmup step of the largest clip. If that fails, the server stops with the error;
`--no-warmup` skips it.
The 10 s 720p clip peaks at about 190 GiB on the first GPU.

```bash
curl -s localhost:30010/v1/videos -H 'Content-Type: application/json' \
  -d '{"task": "t2va", "prompt": "A tabby cat walks along a garden wall. Birdsong.", "seconds": 5, "seed": 42}'
curl -s localhost:30010/v1/videos/<id>                      # status
curl -s localhost:30010/v1/videos/<id>/content -o out.mp4   # when completed
```

`"target": {"height": 1280, "width": 720}` changes the size. Height and width
must be multiples of 16. A clip is at most 10 s long and may not have more
latent rows than 10 s at 720p and 25 fps; a frame may not have more than 720p.
The prompt limit is 16,384 tokens.

## MXFP8 experts

`--moe-quant mxfp8` (for `tools/magi2`, `MAGI2_MOE_QUANT=mxfp8`) quantizes the
MoE experts to FP8 with one power-of-two scale per 32 weights as they load.
The router stays FP32 and rows go in and come out in BF16; inside the kernel
the activations are rounded to FP8 as well. It changes the output; compare runs
with `judge.py --lossy --blind`.

## Without a server

One clip per seed, weights loaded once:

```bash
torchrun --standalone --nproc-per-node 8 tools/magi2/clip.py prompt.txt 5 outputs 42 43
```

## Validation

Unit tests:

```bash
pytest tests/diffusion                      # CPU
pytest tests/gpu/diffusion                  # needs 2 or more MI355X
```

Every change to the model or its kernels also runs the fixed test set, before
and after, **on the same machine**:

```bash
export NODE=$(hostname)                       # inside a container, pass the host's name
RUN="torchrun --standalone --nproc-per-node 8 tools/magi2/suite.py"
$RUN out/ref                                  # without the change
# With it. Exit code 0 is a pass.
$RUN out/new --ref out/ref && python tools/magi2/judge.py out/ref out/new
```

It checks, in this order:

1. **Numbers.** The new code gets the reference's saved inputs, so one step is
   compared with one step. Then every layer is checked alone, all fed the same
   embedding. The second check is the sharper one: differences grow through 40
   layers, and a fault in one layer can hide below the noise of a whole step.
2. **Speed and memory** of a 10 s 720p clip. Speed is compared only when both
   runs were on one machine, because machines differ by more than most changes
   gain. The slowest GPU is reported: it sets the pace of all of them. Memory
   is that of the fullest GPU and is always compared.
3. **Eight 5 s clips** with fixed prompts and seeds: NaN, frozen or silent
   clips, jumps, and large shifts in brightness, sharpness, motion or loudness.
   This finds broken clips, not slightly worse ones.

Two runs of the same code are not bit-identical, so the limits in
`tools/magi2/limits.json` sit above that noise. Do not raise a limit to make a
change pass.

A change that trades accuracy for speed (lower precision, sparse attention,
skipped steps) uses `--lossy --blind out/pairs`. The step and layer numbers are
then printed but do not fail the run (the text-feature limit still does), and
people compare the clip pairs without knowing which side is new: `NAME.mp4`
shows both, `NAME-left.mp4` and `NAME-right.mp4` have the sound.

`suite.py out/ref --selftest` also breaks the model on purpose and prints what
the numbers part sees. Run it after changing the suite.
