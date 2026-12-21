# Qwen3.5 Rollout Logprob Consistency Design

## Goal

Prevent synchronous GRPO from silently training on a materially different policy than the ATOM rollout policy for Qwen3.5/Qwen3.8 models.

## Scope

The fix covers two independently reproduced consistency defects:

1. Qwen3.5 GDN state pools must honor the checkpoint text configuration's `mamba_ssm_dtype`, including the standard names `float32` and `bfloat16`.
2. Trainer sampled-token log probabilities must normalize over the tokenizer's real vocabulary, in FP32, whenever the checkpoint vocabulary contains padded tail rows that ATOM rollout masks.

The change does not extend the full `ATOMRL_CONSISTENT` attention/kernel replacement to Qwen3.5.

## Design

### GDN state dtype

The shared GDN state allocator will resolve the text model configuration, read `mamba_ssm_dtype` for Qwen3.5 text and MoE text model types, normalize checkpoint dtype names to PyTorch dtypes, and reject unsupported values. Existing Kimi and GLM environment-controlled behavior remains unchanged.

### Sampled-token scoring

Before Ray actor workers are created, the controller loads the tokenizer and records its real vocabulary size in the worker configuration. The FSDP packed-logprob path will:

- retain the fused cross-entropy path when checkpoint and tokenizer vocabulary sizes match;
- otherwise use chunked FP32 `log_softmax`;
- set logits in the padded vocabulary tail to negative infinity before normalization;
- apply the same rule to old-policy and actor-update logprob computation.

This behavior is explicit configuration propagated to workers, not a process-local environment workaround.

### Safety

Training setup will fail when the configured real vocabulary size is non-positive or greater than the model logits width. Runtime metrics will continue reporting train/rollout mismatch. The formal smoke run will stop if `mismatch/abs_diff` exceeds `0.02`.

## Tests

1. Unit tests prove Qwen3.5 GDN state allocation follows `float32` and `bfloat16` checkpoint contracts and rejects unsupported names.
2. Unit tests prove sampled-token scoring excludes padded vocabulary rows and matches an FP32 masked reference.
3. Controller/worker tests prove the tokenizer vocabulary size reaches both old-logprob and actor-update scoring paths.
4. Existing CPU unit suites run locally.
5. A 5–10 step MI350 smoke run verifies finite metrics, `mismatch/abs_diff <= 0.02`, and no correction-KL growth.

## Non-goals

- Kernel-level bitwise alignment for every Qwen3.5 attention and GDN operation.
- Changing the GRPO objective, learning rate, reward function, or rollout correction algorithm.
- Reusing the collapsed step-100 checkpoint.
