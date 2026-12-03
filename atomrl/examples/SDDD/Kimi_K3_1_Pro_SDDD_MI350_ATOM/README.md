<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved. -->
<!-- Copyright (c) 2026 ATOM Project Contributors -->

# Kimi K3.1 Pro BF16 DSpark on MI350

This example trains a five-layer causal MLA draft from scratch, exports it as
BF16, and serves it with native ATOM. The teacher uses TP8/DCP8 with BF16 MLA
KV and FP8 index cache. The draft trains on one eight-GPU node; each rank packs
up to 32K tokens, with a shared pool of 4,096 anchors per pack in the full
recipe. Training uses plain RoPE, teacher-argmax CE, and Muon plus AdamW.

## Prepare training

Use the [Kimi K3.1 Pro checkpoint](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
at revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` on every node. The
preflight checks model geometry; obtain the exact revision when downloading
because other revisions can have the same geometry.
The draft node reads its own copy of this checkpoint for the frozen embedding
and LM head. The launcher does not write those tensors to shared storage.

From the repository root, build and distribute the same image to every node:

```bash
export TRAIN_IMAGE=kimi_k3_1_pro_dspark_atom:local
bash atomrl/examples/SDDD/Kimi_K3_SDDD_MI350_ATOM/docker/build.sh
```

Export `DATA_ROOT` as a node-local mount, `SHARED_ROOT` as a common mount,
`MODEL` to the local target checkpoint, and `DATASET_PATH` to a JSONL file on
the shared mount. Each row has a `conversations` array containing `role` and
`content`; the last assistant turn holds the response to distill, including
reasoning if available. Use a dataset you can distribute or regenerate; no
historical training data or benchmark prompts ship with this example.

Compute the steps in the training image on the draft node. Keep the dataset,
config, seed, rank count and token cache unchanged between preprocessing and
launch. The shortest planned epoch determines the number of steps used for
each epoch. The eval rows are reserved before packing.

```bash
export MODEL_PATH="$MODEL"
export TOKEN_CACHE_DIR="$DATA_ROOT/cache/kimi_k3_1_pro_dspark_atom"
export CONFIG_NAME=train_from_scratch.yaml
EX=atomrl/examples/SDDD/Kimi_K3_1_Pro_SDDD_MI350_ATOM
IN_IMAGE="/opt/atomrl/ATOM/$EX"
docker run --rm \
  -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" \
  -e MODEL_PATH="$MODEL" -e DATASET_PATH="$DATASET_PATH" \
  "$TRAIN_IMAGE" python3 "$IN_IMAGE/selfcheck/preprocess_dataset.py" \
  --config "$IN_IMAGE/configs/$CONFIG_NAME" --cache-dir "$TOKEN_CACHE_DIR"
```

Set `EXTRA_OVERRIDES` to the printed `num_training_steps=N` and run the
launcher. `ONNODE_ENV` must name a shell file defining `onnode <node> <command>`;
see the [shared Kimi K3 launcher instructions](../Kimi_K3_SDDD_MI350_ATOM/README.md).
`K3_NODES` lists the Ray head first and uses the last node for draft training
unless `K3_DRAFT_NODE` selects another. Use five nodes for the full recipe.

```bash
export EXTRA_OVERRIDES="num_training_steps=N"
bash "$EX/scripts/launch_multinode.sh"
```

For smoke, use `CONFIG_NAME=smoke_test.yaml`, one teacher and one draft node,
and a small representative input file. At least 16 rows must survive
preprocessing (at least eight for training and eight held out). Preprocess
with the smoke config to confirm the splits and `num_training_steps=1`.
The smoke config reduces the anchor budget but still exercises causal packs,
held-out eval and a checkpoint. Production and smoke checkpoints are separate
unless you explicitly override `CKPT_DIR`. Give each fresh run its own
checkpoint directory. For a same-run restart, keep the step count and all
packing inputs unchanged and add `checkpointing.resume=true` to `EXTRA_OVERRIDES`.

## Export and benchmark

Use a checkpoint produced by this recipe. The default output uses YaRN. The
optional `--plain-output` writes the training RoPE variant with the same weights.
ATOM reuses the target's embedding and LM head; neither is in the draft export.
Use new output directories for each export; existing exports are not overwritten.

```bash
python3 "$EX/scripts/export_dspark_hf.py" --ckpt /path/to/checkpoint.pt \
  --output /path/to/pro-bf16-yarn --plain-output /path/to/pro-bf16-plain
export IMAGE="$TRAIN_IMAGE" TARGET_MODEL="$MODEL" DRAFT=/path/to/pro-bf16-yarn
bash "$EX/scripts/run_benchmark.sh" greedy /path/to/public-questions.jsonl results/pro
bash "$EX/scripts/run_benchmark.sh" sampled /path/to/public-questions.jsonl results/pro
```

Use public question rows with `id` and `prompt` (or `question_id` and `turns[0]`).
Greedy runs target-only and DSpark and compares their output. Sampled runs at
temperature 1 and top-p 0.95 and refuses to publish a result unless the native
lossless verifier is armed. The native serving topology is TP8/DCP1 with a
seven-token draft width, not the DCP8 teacher topology. CPU tests exercise
the contracts but do not validate production GPU memory, numerical alignment,
or throughput.
