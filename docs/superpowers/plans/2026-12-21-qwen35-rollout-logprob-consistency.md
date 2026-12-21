# Qwen3.5 Rollout Logprob Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Qwen3.5 ATOM rollout and trainer sampled-token log probabilities use the same GDN state dtype and effective vocabulary.

**Architecture:** Resolve recurrent-state storage from the checkpoint text config in the shared GDN allocator. Derive the tokenizer vocabulary before Ray workers launch, propagate it through `TrainingConfig`, and make actor/reference workers configure the existing packed-logprob scorer to mask padded checkpoint rows independently of the full Qwen3 consistency mode.

**Tech Stack:** Python, PyTorch, OmegaConf/dataclasses, Ray actors, pytest, MI350X.

---

### Task 1: Honor the Qwen3.5 GDN checkpoint dtype

**Files:**
- Modify: `atom/model_ops/attentions/gdn_attn.py:574-593`
- Test: `tests/test_qwen38_mono.py`

- [ ] **Step 1: Write failing dtype-contract tests**

Add tests that call `GDNStateMixin._state_dtypes` through a minimal runner stub:

```python
@pytest.mark.parametrize(
    ("checkpoint_dtype", "expected"),
    [("float32", torch.float32), ("bfloat16", torch.bfloat16)],
)
def test_qwen35_gdn_state_dtype_follows_checkpoint(checkpoint_dtype, expected):
    builder = object.__new__(GDNStateMixin)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            torch_dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                model_type="qwen3_5_text",
                mamba_ssm_dtype=checkpoint_dtype,
            ),
        )
    )
    assert builder._state_dtypes() == (torch.bfloat16, expected)


def test_qwen35_gdn_state_dtype_rejects_unknown_name():
    builder = object.__new__(GDNStateMixin)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            torch_dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                model_type="qwen3_5_text",
                mamba_ssm_dtype="float16",
            ),
        )
    )
    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        builder._state_dtypes()
```

- [ ] **Step 2: Verify RED**

Run:

```bash
pytest -q tests/test_qwen38_mono.py -k "gdn_state_dtype"
```

Expected: Qwen3.5 returns BF16 for `float32`, and the unsupported-name case does not fail correctly.

- [ ] **Step 3: Implement the minimal resolver**

Extend `_state_dtypes` for `qwen3_5_text` and `qwen3_5_moe_text`. Read `mamba_ssm_dtype` from the text config, normalize `float32/fp32` and `bfloat16/bf16`, and return the resolved PyTorch dtype. Preserve Kimi/GLM environment-driven behavior.

- [ ] **Step 4: Verify GREEN**

Run the focused command from Step 2 and expect all selected tests to pass.

### Task 2: Score sampled tokens over the real vocabulary

**Files:**
- Modify: `atomrl/atomrl/engine/training/packing.py:217-336`
- Test: `atomrl/tests/unit/test_packing.py`
- Test: `atomrl/tests/integration/test_train_infer_consistency.py`

- [ ] **Step 1: Write failing scoring tests**

Add a CPU test whose padded tail has dominant logits:

```python
def test_vocab_mask_applies_without_full_consistency(monkeypatch):
    monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
    packing.reset_env_cache()
    logits = torch.zeros(3, 8)
    logits[:, 5:] = 20
    ids = torch.tensor([0, 1, 2])
    cu = torch.tensor([0, 3], dtype=torch.int32)
    got = packed_token_log_probs(logits, ids, cu)
    expected = torch.log_softmax(logits[:, :5].float(), -1)[
        torch.arange(2), ids[1:]
    ]
    torch.testing.assert_close(got, expected)
```

Add invalid-size coverage asserting a configured vocabulary larger than the logits width raises `ValueError`.

- [ ] **Step 2: Verify RED**

Run:

```bash
pytest -q atomrl/tests/unit/test_packing.py -k "vocab_mask"
```

Expected: the non-consistency run ignores the mask or uses the fused full-vocabulary denominator.

- [ ] **Step 3: Implement independent masked scoring**

Keep `ATOMRL_CONSISTENT` responsible for attention/kernel replacement, but treat a nonzero `ATOMRL_TRAIN_VOCAB_MASK` independently:

```python
consistent, vocab_mask = _consistency_env()
if vocab_mask < 0 or vocab_mask > logits.shape[-1]:
    raise ValueError(
        f"sampled logprob vocabulary {vocab_mask} exceeds logits width "
        f"{logits.shape[-1]}"
    )
use_masked_scoring = 0 < vocab_mask < logits.shape[-1]
if logits.is_cuda and not consistent and not use_masked_scoring:
    return _fused_sampled_log_probs(logits, packed_ids, cu_seqlens, temperature)
z = shifted_logits[start:end]
if consistent or use_masked_scoring:
    z = z.float()
if use_masked_scoring:
    z[..., vocab_mask:] = float("-inf")
```

- [ ] **Step 4: Verify GREEN**

Run the focused unit test and the consistency environment tests. Expect both suites to pass.

### Task 3: Derive and propagate tokenizer vocabulary size

**Files:**
- Modify: `atomrl/atomrl/core/config.py:420-439`
- Modify: `atomrl/atomrl/trainer/rl_trainer.py:2562-2830`
- Modify: `atomrl/atomrl/workers/actor_worker.py:173-220`
- Modify: `atomrl/atomrl/workers/ref_worker.py:26-70`
- Test: `atomrl/tests/unit/test_config.py`
- Test: `atomrl/tests/unit/test_rl_trainer_alignment.py`
- Test: `atomrl/tests/unit/workers/test_actor_worker_engine_config.py`

- [ ] **Step 1: Write failing propagation tests**

Add `TrainingConfig.sampled_logprob_vocab_size: int = 0` validation tests, a controller helper test that derives `len(tokenizer)`, and worker tests asserting `ATOMRL_TRAIN_VOCAB_MASK` is set before model initialization.

- [ ] **Step 2: Verify RED**

Run:

```bash
pytest -q \
  atomrl/tests/unit/test_config.py \
  atomrl/tests/unit/test_rl_trainer_alignment.py \
  atomrl/tests/unit/workers/test_actor_worker_engine_config.py \
  -k "vocab"
```

Expected: the field/helper is missing and workers do not configure the scoring mask.

- [ ] **Step 3: Implement controller derivation**

Load the tokenizer before serializing `cfg_dict` in the Ray setup path:

```python
self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
self.config.policy.training.sampled_logprob_vocab_size = len(self._tokenizer)
cfg_dict = self._to_plain_dict(self.config)
```

Reuse the tokenizer later instead of loading it twice. Apply the same derivation in the non-Ray setup path.

- [ ] **Step 4: Implement worker propagation**

Before actor/reference model initialization, read the configured size, validate it is positive, set `ATOMRL_TRAIN_VOCAB_MASK`, and clear the packing environment cache. This guarantees old-policy, update-policy, and reference scoring share the same effective vocabulary.

- [ ] **Step 5: Verify GREEN**

Run the focused command from Step 2 and expect all selected tests to pass.

### Task 4: Regression verification

**Files:**
- No production files beyond Tasks 1–3.

- [ ] **Step 1: Run related CPU suites**

```bash
pytest -q \
  tests/test_qwen38_mono.py \
  atomrl/tests/unit/test_packing.py \
  atomrl/tests/integration/test_train_infer_consistency.py \
  atomrl/tests/unit/test_config.py \
  atomrl/tests/unit/test_rl_trainer_alignment.py \
  atomrl/tests/unit/workers/test_actor_worker_engine_config.py
```

Expected: all tests pass.

- [ ] **Step 2: Run formatting and lint checks**

```bash
python -m black --check atom atomrl tests
python -m ruff check atom atomrl tests
```

Expected: no new formatting or lint failures.

- [ ] **Step 3: Run MI350 smoke**

Run 5–10 synchronous GRPO steps with Qwen3.8, ATOM rollout, LR `0` for the parity gate, and then a low-LR learning smoke. Require:

- rollout state layout reports `torch.float32`;
- `mismatch/abs_diff <= 0.02`;
- finite loss, gradient, and correction metrics;
- no upward correction-KL trend.

- [ ] **Step 4: Commit implementation**

```bash
git add atom atomrl tests
git commit -m "fix(atomrl): align Qwen3.5 rollout logprobs"
```
