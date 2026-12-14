# Score centering

Score centering (SC; Marek & Ryabinin, [arXiv 2609.20807](https://arxiv.org/abs/2609.20807))
corrects the policy gradient for a sampler that differs from the trainer: an FP8 rollout,
another engine's kernels, MoE routing, staleness. Under such a sampler `q` the gradient splits
into the signal (a covariance term) and a drift term that distils the trainer `p` toward `q`.
SC subtracts the sampler's expected score, so only the signal remains. It is a no-op
on-policy and needs only the sampler's top-k token ids and log-probs per response token.

AtomRL implements it as most frameworks do (verl, slime, Miles): a REINFORCE objective plus
an additive correction, with the importance-sampling rule applied inside the correction. The
tail beyond the captured head is modelled as the trainer's tail rescaled (`q_v = ρ·p_v`),
which folds into the head; the estimator is documented in `atomrl/algorithms/score_centering.py`.

## Enabling it

```yaml
algorithm:
  name: dapo                 # or grpo
  score_centering:
    enabled: true
    top_k: 32                # sampler head per token (the paper's conservative default: 128)
    is_mode: tis             # none | tis | icepop: the IS rule inside the correction
    tis_clip: 2.0            # tis: f(r) = min(r, c)
quantization:
  rollout_correction:
    rollout_is: ""           # SC applies its own IS rule; controller weights are not used
```

| Key | Default | Meaning |
|---|---|---|
| `base_objective` | `reinforce` | `reinforce`: SC replaces the clip loss. `ppo_clip_additive`: keep the algorithm's clip loss (with controller token-IS weights) and add the SC correction. |
| `icepop_low` / `icepop_high` | 0.5 / 5.0 | `icepop`: `f(r) = r·1[lo ≤ r ≤ hi]` |
| `eps` | 1e-6 | floor on both tail masses |
| `rho_pin_tail` | 1e-5 | `ρ := 1` where both tails are below this: there `ρ` is fp32 noise. 0 disables. |
| `support_replay` | false | filtered sampling: with vLLM `top_k` < `score_centering.top_k` the sampler's support fits in the head, so the trainer renormalizes over it and the correction is exact |
| `chunk_rows` | 4096 | row chunk of the trainer's log-prob op (`rows × V` fp32 workspace) |
| `validate_rows` | true | check the captured head rows on the controller |

## Requirements

`validate_score_centering` refuses other combinations at setup:

* vLLM rollout over `transport: ray_http`, with `calculate_log_probs: true`, on the Ray
  controller (`controller.ray.enabled`). ATOM rollout cannot capture the head yet.
* `megatron_native` or `fsdp2` training; DAPO (`loss_mode: token_level`) or GRPO; no KL loss
  term, no distillation, no `algorithm.loss_mode`.
* Unfiltered sampling (`top_k: -1`, `top_p: 1.0`), or `support_replay` with
  `0 < top_k < score_centering.top_k` (strictly smaller: vLLM keeps every token tied at the
  k-th logit).
* `rollout_is` empty or `token`, no `rollout_is_batch_normalize`. With `token` and
  `reinforce` the controller weights are ignored (a warning says so).
* Megatron with `context_parallel_size: 1`.

## Metrics

Token means under `sc/`: `sampler_head_mass` and `train_head_mass` (the head's mass under `q`
and `p`), `tail_ratio_mean` (`ρ`), `correction_abs`, `sample_weight_mean`,
`frac_low_head_mass` (share of tokens whose sampler head holds < 90 % of the mass, where the
tail model carries weight), and per mode `frac_truncated` (tis), `frac_masked` (icepop),
`frac_support_unproven` (support replay).

On Qwen3-8B-Base with a BF16 vLLM rollout, SC cost +5 % `train_s` on Megatron and +1 % on
FSDP2, with no change in peak memory.

## Configs

Run with `examples/DAPO/run_dapo.sh`, `CONFIG_OVERRIDE=<config>` and dotlist overrides in
`EXTRA_OVERRIDE`.

* `dapo_qwen3_8b_ray_megatron_vllm_fp8_sc_smoke.yaml`: Megatron, FP8 vLLM rollout, so the
  sampler/trainer gap is real (`rollout_corr/kl` ~4e-3) and the correction does work.
* `dapo_qwen3_8b_ray_megatron_vllm_fp8_sc_longrun.yaml`: the A/B long run (AIME validation
  sampled at T = 0.6). Its arms are overrides of it:
  * SC + TIS: as is
  * SC, no IS: `algorithm.score_centering.is_mode=none`
  * DAPO + TIS: `algorithm.score_centering.enabled=false quantization.rollout_correction.rollout_is=token`
  * DAPO, no IS: `algorithm.score_centering.enabled=false`
* A BF16 smoke is a base smoke plus overrides, on `dapo_qwen3_8b_ray_megatron_smoke.yaml`
  (Megatron) or `dapo_qwen3_8b_ray_vllm_smoke.yaml` (FSDP2):
  `algorithm.score_centering.enabled=true quantization.rollout_correction.rollout_is=""`

## Not supported yet

* ATOM rollout: it needs ATOM to return the sampler head.
* General top-p without a smaller top-k, and an FP32 rollout LM head (both need vLLM changes).
* Context parallelism: the head log-probs would need the same cross-rank reconstruction as the
  token log-probs.
* Vocab-parallel logits (`parallel_output=True`): every engine scores full-vocab logits today.
