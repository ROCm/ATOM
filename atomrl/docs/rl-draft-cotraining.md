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
FSDP2 data-parallel rank and each ATOM replica remains TP1/DP1. Level-2 sleep
releases rollout weights and KV cache while training updates the policy and
draft.

The asynchronous configs use four actor GPUs and four rollout GPUs with
one-step off-policy scheduling and shared-folder weight transfer. Both layouts
include matched AR and DSpark arms.

The example uses Qwen3-8B, GRPO, BF16 training/rollout, DAPO-Math-17k, and
AIME-2024. The DSpark arm adds
`deepseek-ai/dspark_qwen3_8b_block7` with separate draft optimizer settings.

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
