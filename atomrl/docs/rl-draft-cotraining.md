# RL draft co-training: Qwen3-8B + DSpark

The reproducible configs, launch scripts, parsers, verified summaries, and
W&B uploader are under
[`examples/rl-draft-cotraining/`](../examples/rl-draft-cotraining/README.md).

## Architecture

AtomRL co-trains the Qwen3-8B policy and its DSpark speculative drafter during
the same synchronous RL update:

1. Eight colocated ATOM TP1 replicas generate rollouts using one target/draft
   version.
2. The policy train forward captures detached token embeddings, configured
   intermediate residuals, and final hidden states.
3. DSpark consumes those features on the same packed microbatch. Policy and
   draft losses share one backward, while separate optimizers update disjoint
   parameters.
4. ATOM wakes its weight storage and receives the target, then the
   draft-private weights. A version becomes active only after both refits
   succeed.
5. KV storage is restored and the next rollout starts.

The draft uses the target-owned embedding and LM head as detached inputs, so
the auxiliary draft objective cannot change policy gradients. Draft training
uses an independent AdamW optimizer.

## Paper-aligned configuration

The formal pair follows the Qwen3-8B DSpark setting from *Online Draft
Co-Training for Speculative Decoding in Large-Scale, Long-Context RL
Post-Training* as closely as the available system allows:

- Qwen3-8B (non-Base), GRPO, DAPOMath-17K;
- 4,096 input and 16,384 output tokens;
- 512 responses per update (32 prompts × 16 samples);
- BF16 policy, LR `1e-6`, five warmup updates, weight decay `0.1`;
- DSpark LR `3e-5`, 64 anchors, weight decay `0.01`, loss weight `1`;
- temperature/top-p `1/1`;
- AIME-2024 at completed updates 5 and 10 (30 problems × 32 prepared copies).

The local system used 8× AMD Instinct MI350X, FSDP2 DP8 policy/draft training,
and eight colocated ATOM TP1 rollout replicas. The paper used 32× H100,
Megatron TP2 training, and vLLM. Results therefore measure an ATOM
reproduction of the workload, not hardware-neutral replication of the paper.

## Verified results

Across all ten updates, including AIME at updates 5 and 10:

- wall time: AR `6435.605 s`, DSpark `4279.938 s` — **1.5037×**;
- pooled E2E token speedup: **1.4929×**;
- rollout time: AR `3718.543 s`, DSpark `2278.468 s` — **1.6320×**;
- pooled rollout token speedup: **1.6203×**;
- policy update: `903.003 s` vs `945.8882 s` — **4.75% overhead**;
- refit: `12.3273 s` vs `22.73552 s`;
- mean train/inference K3 KL: `6.859e-4` vs `6.898e-4`.

Removing validation updates gives **1.3823×** E2E wall speedup and **1.3733×**
pooled E2E token speedup. Rollout remains **1.6246×** faster by wall time and
**1.6141×** faster by pooled ms/token.

The paper reports acceptance / rollout / E2E of `3.63 / 2.18× / 1.83×` in its
main table and `3.66 / 2.39× / 2.02×` in Table 6. The local main-run
acceptance averaged `3.415` with range `3.299–3.638`.

A fixed-prompts32 control run isolates online draft adaptation:

- acceptance length: `3.46513 → 3.65069` (**+5.36%**);
- acceptance rate: **+2.6508 percentage points**;
- draft loss: `0.0219817 → 0.0200653` (**−8.72%**).

At update 10, AIME accuracy was `0.567708` for AR and `0.551042` for DSpark.
Ten updates are insufficient to claim a policy-quality difference.

## Measurement method

Rollout text is sampled at temperature 1, so output lengths differ. Reported
performance therefore includes both wall time and pooled ms/output-token:

1. sum seconds and generated tokens independently for each arm;
2. compute `1000 × total_seconds / total_generated_tokens`;
3. divide AR ms/token by DSpark ms/token.

The checked-in summary distinguishes:

- all 10 updates, including validation;
- steady updates after compilation warmup;
- core updates excluding validation;
- fixed-prompt acceptance progression.

## Reproduction and W&B

```bash
cd atomrl
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh ar full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh dspark full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh fixed-prompts32 full
```

Summarize matched paper logs with `scripts/summarize.py --expected-steps 10
--validation-steps 5,10`. Upload every callback scalar and the immutable raw
trainer log with `scripts/upload_wandb.py --metadata <training-metadata.json>`.
`WANDB_API_KEY` is read only from the environment and must never be placed in
configs, command arguments, logs, or Git.

The verified BF16 histories and raw-log artifacts are in W&B project
[`danyzhan-amd/ATOMRL`](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL),
group `qwen3-8b-dspark-cotrain-mi350x`.

Current scope is one node with colocated actor/rollout GPUs and synchronous
training. ATOM train/inference separation and matched FP8 AR/DSpark runs are
follow-up work.
