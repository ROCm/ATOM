# Qwen3-8B synchronous RL + DSpark co-training

This example connects Qwen3-8B RL training to the official
[`deepseek-ai/dspark_qwen3_8b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7)
draft. The official checkpoint uses Qwen3 grouped-query attention (GQA), not
multi-latent attention (MLA). The draft implementation therefore uses separate
query and compact key/value heads with GQA.

This recipe is a level-2, single-node synchronous DAPO flow for eight MI350X
GPUs. The actor uses FSDP2 data parallelism across all eight GPUs, with one TP1,
DP1 ATOM replica colocated on each actor GPU. Each actor microbatch runs one
policy forward. Hooks on that forward capture detached token embeddings, the
mask-token embedding row, configured intermediate residual taps, and the final
normalized hidden state. One DSpark draft forward consumes those features. The
policy loss and weighted draft loss share one backward call, while independent
policy and draft optimizers each take one step.

The policy embedding table and LM head remain policy-owned. The captured token
and mask embeddings and the LM-head snapshot are detached, read-only draft
inputs; draft loss cannot add gradients to either shared policy weight. The
policy loss can still produce its own embedding and LM-head gradients.

## Synchronous cycle

For each update, the connected sequence is:

1. Require rollout weights and KV cache to be generation-ready, then generate.
2. Drain requests and put the colocated rollout engine into level-2 sleep,
   releasing KV cache and weights before training.
3. Run one packed policy forward, capture detached teacher features, and run one
   draft forward.
4. Backpropagate the combined objective once. Validate both gradient norms, then
   step the draft optimizer and policy optimizer separately.
5. Wake rollout weights. Send the target policy first, then the draft, with the
   same next rollout version. The ATOM server activates that version only after
   both loads succeed.
6. Wake the KV cache and allow the next generation. A failed draft load leaves
   the version inactive and KV asleep, so generation remains fenced.

The supported topology is one node with N colocated actor/ATOM pairs: actor
data parallelism is N, while every ATOM replica remains tensor parallel 1 and
per-replica data parallel 1. The checked-in benchmark uses N=8.

## Run

Run from the `atomrl/` directory using the repository trainer entrypoint and the
checked-in config:

```bash
python3 -u -m atomrl.trainer.main \
  --config examples/SDDD/Qwen3_8B_RL_DSpark/config.yaml
```

The config downloads `Qwen/Qwen3-8B` and
`deepseek-ai/dspark_qwen3_8b_block7`, uses FSDP2 for policy training, ATOM for
generation, DAPO for the policy objective, BF16 training and rollout, a 4K
response limit, and level-2 rollout sleep. Checkpoint save and resume are
disabled in this DP8 benchmark.

## What to monitor

Expected training metrics include:

- `draft/loss`, `draft/ce_loss`, `draft/tv_loss`, and `draft/conf_loss`;
- policy `grad_norm` and `draft/grad_norm`;
- `optimizer_step_applied=1` for a finite joint update;
- the actor's `joint_local_version` and the rollout server's target, draft, and
  active versions advancing together (the first successful update activates
  version 1);
- per-rollout speculative counters `rollout/spec_total_steps`,
  `rollout/spec_total_draft_tokens`, and
  `rollout/spec_total_accepted_tokens`;
- `rollout/spec_acceptance_rate` (accepted draft tokens divided by proposed
  draft tokens) and `rollout/spec_acceptance_length` (one target token plus
  accepted draft tokens per verification forward);
- exact acceptance-length histogram metrics
  `rollout/spec_distribution_count/<accepted>` and normalized
  `rollout/spec_distribution_percent/<accepted>`.

All draft losses and both gradient norms must remain finite. The active rollout
version must not advance after only the target load.

Speculative metrics are deltas of cumulative counters summed across all eight
ATOM replicas. They cover only the current rollout, not the full process
lifetime. Rollout step 0 measures the initial policy and initial draft; step
`k` measures the pair produced by the preceding `k` online updates/refits.
Level-2 sleep and refit do not reset the counters. A counter decrease indicates
a restarted/replaced server and fails the rollout metric calculation instead
of reporting a negative delta. Policy-only runs report
`rollout/spec_enabled=0` and omit acceptance counters.

## Memory tuning

The main memory/throughput controls are:

- `policy.draft.num_anchors`: fewer sampled anchors reduce DSpark activation and
  loss memory;
- `policy.train_micro_batch_size`: reduce this first if the policy forward or
  combined backward runs out of memory;
- `policy.max_total_sequence_length`, `policy.max_response_length`,
  `policy.generation.atom_cfg.max_model_len`, and the matching vLLM limits:
  shorter sequences reduce policy activations, captured teacher tensors, and KV
  cache use.

Keep the ATOM and vLLM sequence limits consistent. Changing the anchor count
changes sampling geometry and must be treated as a checkpoint compatibility
change.

## Checkpoints

In the supported one-GPU compatibility mode, an actor checkpoint contains the
policy model and optimizer shards plus extra
state (global step, scheduler state, and CPU/GPU RNG state). Co-training adds a
draft manifest and generation-specific draft model and optimizer payloads,
optional optimizer parameter-state payloads, draft scheduler state, anchor RNG
state, checkpoint identity and geometry, `completed_steps`, and
`joint_local_version`.

The draft payload contains only draft-private parameters. The shared policy
embedding and LM head are not duplicated into it. On resume, payload sizes,
digests, model geometry, optimizer structure, and RNG state are validated before
mutation. The target and draft are then refit to the rollout server before
generation is permitted. Online-draft save, validation, and load currently
raise explicitly when the actor world size is greater than one. The DP8 example
therefore leaves `checkpointing.checkpoint_dir` empty and resume disabled.

## Current validation and limitations

The CPU mocked end-to-end tests pass. They exercise real toy
`Qwen3DSparkModel`, `DraftTrainer`, packed capture, combined backward, separate
optimizers, version publication, and failure fencing. ROCm GPU execution remains
unverified.

Current limitations:

- Ray + ATOM + FSDP2 is the intended runtime, but has not yet been validated
  together on a ROCm GPU for this recipe.
- Only one node with N colocated actor/ATOM pairs is supported; each ATOM
  replica must use TP=1 and per-replica DP=1.
- Co-training is synchronous only; one-step off-policy and fully asynchronous
  modes are unsupported.
- SFT is unsupported.
- Online draft transfer does not support RDMA or safetensors; it uses IPC or
  shared memory selected by the `auto` transport.
- Online draft checkpoint save/resume remains one-GPU-only.
- No GPU performance, memory, checkpoint-resume, or Linux IPC/SHM
  claims are made yet.

## ROCm GPU handoff checklist

- [ ] Download both official checkpoints and verify strict policy/draft loading.
- [ ] Complete one joint update and confirm both optimizers step exactly once.
- [ ] Confirm finite `draft/loss`, CE, TV, confidence, and both gradient norms.
- [ ] Verify exact target sampling and losslessness against the reference path.
- [ ] Measure speculative acceptance length and confirm it is greater than 1.
- [ ] Confirm in-place target/draft refit preserves the expected tensor addresses.
- [ ] Verify level-2 sleep/wake memory release, restoration, and generation fencing.
- [ ] Record peak allocated and reserved VRAM for rollout and joint training.
- [ ] Resume a checkpoint and verify the exact next anchor sample and rollout version.
- [ ] Validate Linux IPC/shared-memory transfer and cleanup behavior.
