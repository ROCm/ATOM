# RL draft co-training: Qwen3-8B + DSpark

Reproducible configs and launch scripts are in
[`examples/rl-draft-cotraining/`](../examples/rl-draft-cotraining/README.md).
No benchmark results or generated logs are checked in.

## Architecture

AtomRL can train the Qwen3 policy and its DSpark speculative drafter in one RL
update:

1. ATOM generates rollouts from one target/draft version.
2. The policy forward captures detached embeddings, configured residual taps,
   and final hidden states.
3. DSpark consumes those features on the same packed microbatch. Policy and
   draft losses share one backward pass while separate optimizers update
   disjoint parameters.
4. Weight sync transfers the target and draft-private weights. A new rollout
   version activates only after both refits succeed.

The draft uses the target-owned embedding and LM head as detached inputs, so
the auxiliary objective cannot alter policy gradients through shared weights.

## Supported layouts

The synchronous configs use eight colocated actor/ATOM pairs. Each actor is one
FSDP2 data-parallel rank and each ATOM replica remains TP1/DP1. While training
updates the policy and draft, level-2 sleep releases the target (policy)
weights, the target and draft KV cache, and the CUDA graphs. The draft-private
weights (the DSpark layers, a small fraction of the target) stay resident on the
rollout GPU and are overwritten by the draft refit, so budget for them in
`gpu_memory_utilization` alongside the actor.

The asynchronous configs use four actor GPUs and four rollout GPUs with
one-step off-policy scheduling and shared-folder weight transfer. Both layouts
include matched AR and DSpark arms.

The example uses Qwen3-8B, GRPO, BF16 training/rollout, DAPO-Math-17k, and
AIME-2024. The DSpark arm adds
`deepseek-ai/dspark_qwen3_8b_block7` with separate draft optimizer settings.

## Known limitations: Megatron follow-up

Draft co-training supports `policy.training_backend: fsdp2` only. Config
validation rejects `policy.draft.enabled: true` with any Megatron backend
(`megatron`, `megatron_native`, `megatron_lumen_dsv4`). The draft path depends
on FSDP2 in these places, which a Megatron port has to abstract:

- **Draft attachment.** `AtomActorWorker` builds the draft only for
  `fsdp`/`fsdp2`. It derives the draft's sharding from FSDP settings and sets
  `draft_trainer` and `draft_capture_service` directly on the engine. A backend-neutral
  `BaseEngine.attach_draft()` hook would replace this.
- **Joint optimizer step.** `BaseEngine.train_batch` calls
  `optimizer_grad_norm()` and `optimizer_apply_step()`, which only the FSDP
  engine implements.
- **Capture modules.** `draft_capture.resolve_qwen_capture_modules` expects the
  Hugging Face Qwen layout (`embed_tokens`, `layers`, `norm`). Megatron needs a
  resolver for each engine.
- **Draft backend operations.** `DraftTrainer` hard-codes FSDP2 for
  wrapping (`FSDP2Backend.apply_fsdp2`), gradient clipping
  (`fsdp2_clip_grad_norm_`) and DTensor gathering for weight export. A draft
  backend protocol (wrap, clip, export, checkpoint) would make these pluggable.
- **Checkpointing.** On engines with `save_dist_checkpoint` (Megatron),
  `AtomActorWorker.save_checkpoint` returns before the draft state is written,
  so the draft would not be saved or resumed.

## Run

```bash
cd atomrl
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-ar smoke
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-dspark smoke
```

See the example README for full and asynchronous commands. Generated logs,
metadata, checkpoints, models, and datasets remain local and are ignored.
