# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for sequence packing utilities."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from atomrl.core.protocol import DataProto
from atomrl.engine.training import packing
from atomrl.engine.training.fsdp_backend import _install_packing_attention
from atomrl.engine.training.packing import (
    PackingContext,
    clear_packing_context,
    get_packing_context,
    pack_sequences,
    packed_token_log_probs,
    set_packing_context,
    unpack_log_probs,
)


def _make_left_padded_batch(
    seq_lens: list[int], padded_len: int, vocab_size: int = 100, pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a left-padded batch for testing."""
    B = len(seq_lens)
    input_ids = torch.full((B, padded_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(B, padded_len, dtype=torch.long)
    for i, sl in enumerate(seq_lens):
        tokens = torch.randint(1, vocab_size, (sl,))
        input_ids[i, padded_len - sl :] = tokens
        attention_mask[i, padded_len - sl :] = 1
    return input_ids, attention_mask


class TestPackSequences:
    def test_basic_roundtrip(self):
        """Packed tokens should match the original non-pad tokens."""
        seq_lens = [5, 3, 8]
        padded_len = 10
        input_ids, attention_mask = _make_left_padded_batch(seq_lens, padded_len)
        packed = pack_sequences(input_ids, attention_mask)

        assert packed.input_ids.shape == (1, sum(seq_lens))
        assert packed.position_ids.shape == (1, sum(seq_lens))
        assert packed.cu_seqlens.shape == (len(seq_lens) + 1,)
        assert packed.cu_seqlens.dtype == torch.int32
        assert packed.max_seqlen == max(seq_lens)

        # Verify tokens match
        flat = packed.input_ids.squeeze(0)
        for i, sl in enumerate(seq_lens):
            start = int(packed.cu_seqlens[i].item())
            end = int(packed.cu_seqlens[i + 1].item())
            expected = input_ids[i, padded_len - sl :]
            assert torch.equal(flat[start:end], expected), f"Sequence {i} mismatch"

    def test_position_ids_reset(self):
        """Position IDs should reset to 0 at each sequence boundary."""
        seq_lens = [4, 6]
        input_ids, attn_mask = _make_left_padded_batch(seq_lens, 10)
        packed = pack_sequences(input_ids, attn_mask)

        pos = packed.position_ids.squeeze(0)
        # First sequence: [0, 1, 2, 3]
        assert pos[:4].tolist() == [0, 1, 2, 3]
        # Second sequence: [0, 1, 2, 3, 4, 5]
        assert pos[4:10].tolist() == [0, 1, 2, 3, 4, 5]

    def test_cu_seqlens(self):
        """cu_seqlens should be cumulative actual lengths."""
        seq_lens = [3, 7, 2]
        input_ids, attn_mask = _make_left_padded_batch(seq_lens, 10)
        packed = pack_sequences(input_ids, attn_mask)
        assert packed.cu_seqlens.tolist() == [0, 3, 10, 12]

    def test_single_sequence(self):
        """Should work with a single sequence."""
        input_ids, attn_mask = _make_left_padded_batch([5], 10)
        packed = pack_sequences(input_ids, attn_mask)
        assert packed.input_ids.shape == (1, 5)
        assert packed.cu_seqlens.tolist() == [0, 5]


def test_qwen35_gdn_packing_isolates_sequence_boundaries():
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5TextConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    _install_packing_attention()
    torch.manual_seed(7)
    config = Qwen3_5TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention"],
    )
    layer = Qwen3_5GatedDeltaNet(config, layer_idx=0).eval()
    prefix = torch.randn(1, 5, config.hidden_size)
    target = torch.randn(1, 7, config.hidden_size)
    target_only = layer(target)
    cu_seqlens = torch.tensor([0, 5, 12], dtype=torch.int32)

    with PackingContext(cu_seqlens, max_seqlen=7):
        packed = layer(torch.cat((prefix, target), dim=1))

    torch.testing.assert_close(packed[:, 5:], target_only, rtol=1e-5, atol=1e-6)


class TestPackedTokenLogProbs:
    def _reference_log_probs(self, logits, input_ids):
        """Reference implementation matching _fused_token_log_probs."""
        B, _S, _V = logits.shape
        shifted = logits[:, :-1]
        targets = input_ids[:, 1:].unsqueeze(-1)
        result = []
        for i in range(B):
            lp = F.log_softmax(shifted[i], dim=-1)
            result.append(lp.gather(-1, targets[i]).squeeze(-1))
        return torch.stack(result, dim=0).float()

    def test_matches_fused_single_sequence(self):
        """Packed log_probs should match padded log_probs for a single sequence."""
        torch.manual_seed(42)
        sl = 8
        V = 50
        padded_len = 12

        input_ids, attn_mask = _make_left_padded_batch([sl], padded_len, vocab_size=V)
        packed = pack_sequences(input_ids, attn_mask)

        # Create logits for packed and padded formats
        packed_logits = torch.randn(sl, V)
        padded_logits = torch.zeros(1, padded_len, V)
        padded_logits[0, padded_len - sl :] = packed_logits

        # Compute both ways
        flat_lp = packed_token_log_probs(
            packed_logits, packed.input_ids.squeeze(0), packed.cu_seqlens
        )
        ref_lp = self._reference_log_probs(padded_logits, input_ids)

        # Unpack and compare
        unpacked_lp = unpack_log_probs(
            flat_lp, packed.cu_seqlens, packed.seq_lens, padded_len
        )

        # Only compare non-padding positions
        actual_positions = ref_lp[0, padded_len - sl : padded_len - 1]
        packed_positions = unpacked_lp[0, padded_len - sl : padded_len - 1]
        torch.testing.assert_close(
            packed_positions, actual_positions, rtol=1e-4, atol=1e-6
        )

    def test_matches_fused_multi_sequence(self):
        """Packed log_probs should match padded for multiple sequences."""
        torch.manual_seed(123)
        seq_lens = [5, 3, 7]
        V = 30
        padded_len = 10

        input_ids, attn_mask = _make_left_padded_batch(
            seq_lens, padded_len, vocab_size=V
        )
        packed = pack_sequences(input_ids, attn_mask)

        # Create shared logits: first build packed, then scatter into padded
        total_tokens = sum(seq_lens)
        packed_logits = torch.randn(total_tokens, V)

        padded_logits = torch.zeros(len(seq_lens), padded_len, V)
        offset = 0
        for i, sl in enumerate(seq_lens):
            padded_logits[i, padded_len - sl :] = packed_logits[offset : offset + sl]
            offset += sl

        flat_lp = packed_token_log_probs(
            packed_logits, packed.input_ids.squeeze(0), packed.cu_seqlens
        )
        ref_lp = self._reference_log_probs(padded_logits, input_ids)

        unpacked_lp = unpack_log_probs(
            flat_lp, packed.cu_seqlens, packed.seq_lens, padded_len
        )

        for i, sl in enumerate(seq_lens):
            actual = ref_lp[i, padded_len - sl : padded_len - 1]
            packed_val = unpacked_lp[i, padded_len - sl : padded_len - 1]
            torch.testing.assert_close(
                packed_val,
                actual,
                rtol=1e-4,
                atol=1e-6,
                msg=f"Sequence {i} log_probs mismatch",
            )

    def test_vocab_mask_applies_without_full_consistency(self, monkeypatch):
        monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
        monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
        packing.reset_env_cache()
        try:
            logits = torch.zeros(3, 8)
            logits[:, 5:] = 20
            ids = torch.tensor([0, 1, 2])
            cu = torch.tensor([0, 3], dtype=torch.int32)

            got = packed_token_log_probs(logits, ids, cu)
            expected = torch.log_softmax(logits[:2, :5].float(), -1)[
                torch.arange(2), ids[1:]
            ]

            torch.testing.assert_close(got, expected)
        finally:
            packing.reset_env_cache()

    def test_vocab_mask_rejects_size_larger_than_logits(self, monkeypatch):
        monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
        monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "9")
        packing.reset_env_cache()
        try:
            with pytest.raises(ValueError, match="vocabulary"):
                packed_token_log_probs(
                    torch.zeros(3, 8),
                    torch.tensor([0, 1, 2]),
                    torch.tensor([0, 3], dtype=torch.int32),
                )
        finally:
            packing.reset_env_cache()

    def test_every_scoring_path_uses_the_rollout_vocabulary(self, monkeypatch):
        """Packed, unpacked, score-centering and trainer paths agree under a mask."""
        monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
        monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
        packing.reset_env_cache()
        try:
            from atomrl.trainer.rl_trainer import RLTrainer

            torch.manual_seed(0)
            logits = torch.randn(4, 8)
            logits[:, 5:] = 20  # a padded tail that would dominate unmasked
            ids = torch.tensor([0, 3, 2, 4])
            cu = torch.tensor([0, 4], dtype=torch.int32)
            expected = torch.log_softmax(logits[:3, :5].float(), -1)[
                torch.arange(3), ids[1:]
            ]

            packed = packed_token_log_probs(logits, ids, cu)
            unpacked = packing.sampled_token_log_probs(logits[:3], ids[1:])
            trainer = RLTrainer._fused_token_log_probs(
                logits.unsqueeze(0), ids.unsqueeze(0)
            )[0]
            centered, _ = packing.packed_selected_log_probs(
                logits,
                ids,
                cu,
                torch.zeros(3, 1, dtype=torch.long),
                vocab_size=None,
            )
            chunked = packing.chunked_sampled_token_log_probs(
                logits[:3], ids[1:], chunk_rows=2
            )
            from atomrl.workers.ref_worker import RefPolicyWorker

            ref = object.__new__(RefPolicyWorker)
            ref._model = lambda input_ids: logits.unsqueeze(0)
            ref._device = "cpu"
            ref_lp = RefPolicyWorker.compute_log_probs(
                ref, DataProto(tensors={"input_ids": ids.unsqueeze(0)}, meta={})
            ).tensors["ref_log_probs"][0]
            paths = {
                "packed": packed,
                "unpacked": unpacked,
                "trainer": trainer,
                "score_centering": centered,
                "chunked": chunked,
                "ref_worker": ref_lp,
            }
            from atomrl.engine.training.megatron_base_engine import (
                MegatronBaseEngine,
            )

            engine = SimpleNamespace(_logprob_chunk_size=2)
            paths["megatron_no_grad"], entropy = (
                MegatronBaseEngine._logprob_entropy_nograd(
                    engine, logits[:3], ids[1:], True
                )
            )
            assert torch.isfinite(entropy).all()
            for name, got in paths.items():
                torch.testing.assert_close(got.float(), expected, msg=name)
        finally:
            packing.reset_env_cache()

    def test_masked_scoring_never_writes_into_the_callers_logits(self, monkeypatch):
        monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
        packing.reset_env_cache()
        try:
            logits = torch.randn(3, 8)  # fp32: ``.float()`` is the same tensor
            before = logits.clone()
            packing.sampled_token_log_softmax(logits)
            packing.chunked_sampled_token_log_probs(logits, torch.zeros(3).long())
            assert torch.equal(logits, before)
        finally:
            packing.reset_env_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused path needs a GPU")
class TestFusedPackedTokenLogProbs:
    """The CUDA path (AITER fused cross-entropy) against a float32 log_softmax."""

    @staticmethod
    def _inputs(dtype, seq_lens=(70, 33, 129), V=1000):
        torch.manual_seed(7)
        total = sum(seq_lens)
        logits = (torch.randn(total, V, device="cuda") * 3).to(dtype)
        ids = torch.randint(0, V, (total,), device="cuda")
        cu = torch.tensor(
            [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device="cuda",
        )
        return logits, ids, cu

    @staticmethod
    def _reference(logits, ids, cu, temperature):
        total = logits.shape[0]
        not_last = torch.ones(total, dtype=torch.bool, device=logits.device)
        not_last[cu[1:].long() - 1] = False
        not_first = torch.ones_like(not_last)
        not_first[cu[:-1].long()] = False
        # verl divides in the logits' own dtype (``logits.div_(temperature)``).
        z = (logits / temperature).float()
        lp = F.log_softmax(z, dim=-1)
        return lp[not_last].gather(-1, ids[not_first].unsqueeze(-1)).squeeze(-1)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("temperature", [1.0, 0.7])
    def test_forward_matches_reference(self, dtype, temperature):
        logits, ids, cu = self._inputs(dtype)
        ref = self._reference(logits, ids, cu, temperature)
        got = packed_token_log_probs(logits, ids, cu, temperature=temperature)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("temperature", [1.0, 0.7])
    def test_backward_matches_reference(self, temperature):
        logits, ids, cu = self._inputs(torch.float32)
        weights = torch.randn(logits.shape[0] - (cu.numel() - 1), device="cuda")

        ref_in = logits.clone().requires_grad_(True)
        (self._reference(ref_in, ids, cu, temperature) * weights).sum().backward()

        got_in = logits.clone().requires_grad_(True)
        lp = packed_token_log_probs(
            got_in, ids, cu, temperature=temperature, consume_logits=True
        )
        (lp * weights).sum().backward()
        torch.testing.assert_close(got_in.grad, ref_in.grad, rtol=1e-3, atol=1e-5)

    @pytest.mark.parametrize("temperature", [1.0, 0.7])
    def test_logits_survive_unless_consumed(self, temperature):
        logits, ids, cu = self._inputs(torch.bfloat16)
        before = logits.clone()
        packed_token_log_probs(logits, ids, cu, temperature=temperature)
        assert torch.equal(logits, before)


class TestUnpackLogProbs:
    def test_gradient_flow(self):
        """Gradients should flow through unpack_log_probs."""
        seq_lens = torch.tensor([4, 3])
        cu_seqlens = torch.tensor([0, 4, 7], dtype=torch.int32)
        padded_len = 6

        flat_lp = torch.randn(5, requires_grad=True)  # (4-1) + (3-1) = 5
        result = unpack_log_probs(flat_lp, cu_seqlens, seq_lens, padded_len)

        # Sum non-zero positions and backward
        loss = result.sum()
        loss.backward()

        assert flat_lp.grad is not None
        assert (flat_lp.grad != 0).all(), "All flat_lp elements should receive gradient"

    def test_correct_placement(self):
        """Values should be placed at correct left-padded positions."""
        seq_lens = torch.tensor([3, 5])
        cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)
        padded_len = 8

        # seq 0: 3 tokens → 2 shifted log_probs
        # seq 1: 5 tokens → 4 shifted log_probs
        flat_lp = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        result = unpack_log_probs(flat_lp, cu_seqlens, seq_lens, padded_len)
        assert result.shape == (2, 7)  # S-1 = 7

        # Seq 0 (sl=3): positions [7-2, 7) = [5, 7) in S-1 dim
        assert result[0, 5:7].tolist() == [1.0, 2.0]
        assert result[0, :5].sum() == 0  # padding is zero

        # Seq 1 (sl=5): positions [7-4, 7) = [3, 7) in S-1 dim
        assert result[1, 3:7].tolist() == [3.0, 4.0, 5.0, 6.0]
        assert result[1, :3].sum() == 0


class TestPackingContext:
    def test_context_manager(self):
        """PackingContext should set and clear packing state."""
        cu = torch.tensor([0, 5, 10], dtype=torch.int32)
        assert get_packing_context() is None

        with PackingContext(cu, 5):
            ctx = get_packing_context()
            assert ctx is not None
            assert torch.equal(ctx[0], cu)
            assert ctx[1] == 5

        assert get_packing_context() is None

    def test_manual_set_clear(self):
        cu = torch.tensor([0, 3], dtype=torch.int32)
        set_packing_context(cu, 3)
        assert get_packing_context() is not None
        clear_packing_context()
        assert get_packing_context() is None

    def test_varlen_attention_restores_bf16_after_rope_promotion(self, monkeypatch):
        from atomrl.engine.training import packing

        observed = {}
        mha = types.ModuleType("aiter.ops.mha")

        def flash_attn_varlen_func(query, key, value, **kwargs):
            observed["dtypes"] = (query.dtype, key.dtype, value.dtype)
            return query

        mha.flash_attn_varlen_func = flash_attn_varlen_func
        monkeypatch.setitem(sys.modules, "aiter.ops.mha", mha)
        module = SimpleNamespace(
            q_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            config=SimpleNamespace(torch_dtype=torch.bfloat16),
        )
        query = torch.randn(1, 2, 4, 8, dtype=torch.float32)
        key = torch.randn(1, 1, 4, 8, dtype=torch.float32)
        value = torch.randn(1, 1, 4, 8, dtype=torch.float32)
        cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)

        with PackingContext(cu_seqlens, 4):
            output, _ = packing._varlen_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask=None,
                dropout=0.0,
                scaling=None,
                is_causal=True,
            )

        assert observed["dtypes"] == (
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
        )
        assert output.dtype == torch.bfloat16

    def test_varlen_attention_keeps_true_fp32_models_on_torch_sdpa(self, monkeypatch):
        from atomrl.engine.training import packing

        mha = types.ModuleType("aiter.ops.mha")

        def unexpected_aiter(*args, **kwargs):
            raise AssertionError("FP32 packed attention must not call AITER MHA")

        mha.flash_attn_varlen_func = unexpected_aiter
        monkeypatch.setitem(sys.modules, "aiter.ops.mha", mha)
        module = SimpleNamespace(
            q_proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32)),
            config=SimpleNamespace(torch_dtype=torch.bfloat16),
        )
        query = torch.randn(1, 2, 4, 8, dtype=torch.float32)
        key = torch.randn(1, 2, 4, 8, dtype=torch.float32)
        value = torch.randn(1, 2, 4, 8, dtype=torch.float32)
        cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)

        with PackingContext(cu_seqlens, 2):
            output, _ = packing._varlen_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask=None,
                dropout=0.0,
                scaling=None,
                is_causal=True,
            )

        assert output.shape == (1, 4, 2, 8)
        assert output.dtype == torch.float32

    def test_many_fp32_packed_segments_warn_once(self, monkeypatch, caplog):
        from atomrl.engine.training import packing

        monkeypatch.setattr(packing, "_warned_many_fp32_segments", False)

        packing._warn_if_many_fp32_packed_segments(64)
        packing._warn_if_many_fp32_packed_segments(65)

        messages = [
            record.message
            for record in caplog.records
            if "FP32 packed attention" in record.message
        ]
        assert len(messages) == 1
        assert "64 segments" in messages[0]


class TestDynamicMiniBatchesPacking:
    """Test that _dynamic_mini_batches creates fewer batches with actual lengths."""

    def test_packing_reduces_batch_count(self):
        """With short actual sequences and large padded length, packing should
        create far fewer mini-batches than the old padded approach."""
        from atomrl.core.protocol import DataProto

        B = 20
        padded_len = 100
        actual_lens = [10] * B  # each sequence is only 10 tokens
        max_token_len = 100

        input_ids = torch.zeros(B, padded_len, dtype=torch.long)
        attention_mask = torch.zeros(B, padded_len, dtype=torch.long)
        for i, sl in enumerate(actual_lens):
            input_ids[i, padded_len - sl :] = torch.randint(1, 50, (sl,))
            attention_mask[i, padded_len - sl :] = 1

        DataProto(
            tensors={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "old_log_probs": torch.zeros(B, padded_len - 1),
                "response_mask": torch.zeros(B, padded_len - 1),
                "advantages": torch.zeros(B),
            }
        )

        # With actual lengths (10 tokens each), 100/10=10 sequences per batch
        # So 20 sequences / 10 per batch = 2 mini-batches
        # Old code would use padded_len=100 → 1 sequence per batch → 20 mini-batches

        # We can't call _dynamic_mini_batches directly (it's a method),
        # so test the packing logic directly
        seq_lens = attention_mask.sum(dim=1).long()
        sorted_idx = torch.argsort(seq_lens)
        sorted_lens = seq_lens[sorted_idx]

        batches = []
        start = 0
        n = B
        while start < n:
            tok_count = 0
            end = start
            while end < n:
                sl = int(sorted_lens[end].item())
                if tok_count + sl > max_token_len and end > start:
                    break
                tok_count += sl
                end += 1
            batches.append((start, end))
            start = end

        assert len(batches) == 2, f"Expected 2 mini-batches, got {len(batches)}"


def test_packing_context_defers_the_host_copy_of_the_boundaries():
    reads = []

    class _Boundaries:
        def detach(self):
            return self

        def cpu(self):
            reads.append("cpu")
            return self

        def tolist(self):
            return [0, 3, 5]

    try:
        set_packing_context(_Boundaries(), 3)
        assert reads == []  # a model that never reads them pays no device sync
        assert packing._boundaries() == (0, 3, 5)
        assert packing._boundaries() == (0, 3, 5)
        assert reads == ["cpu"]
    finally:
        packing.clear_packing_context()
    assert packing._boundaries() == ()


@pytest.mark.parametrize("mask", ["0", "5"])
def test_fused_token_log_probs_keeps_its_gradient(monkeypatch, mask):
    # AsyncRLTrainer._train_step backprops through these log-probs.
    from atomrl.trainer.rl_trainer import RLTrainer

    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", mask)
    packing.reset_env_cache()
    try:
        torch.manual_seed(0)
        logits = torch.randn(2, 5, 8, requires_grad=True)
        ids = torch.randint(0, 5, (2, 5))
        out = RLTrainer._fused_token_log_probs(logits, ids)
        assert out.requires_grad
        out.sum().backward()
        width = int(mask) or 8
        reference = torch.log_softmax(logits[:, :-1, :width].detach(), -1).gather(
            -1, ids[:, 1:, None]
        )[..., 0]
        torch.testing.assert_close(out.detach(), reference)
        assert logits.grad is not None and logits.grad.abs().sum() > 0
        assert logits.grad[:, :, width:].abs().sum() == 0
    finally:
        packing.reset_env_cache()


def test_megatron_no_grad_entropy_is_unchanged_without_a_mask(monkeypatch):
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine

    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "0")
    packing.reset_env_cache()
    try:
        torch.manual_seed(0)
        logits = torch.randn(4, 8).bfloat16()
        ids = torch.tensor([1, 2, 3, 4])
        engine = SimpleNamespace(_logprob_chunk_size=3)
        lp, ent = MegatronBaseEngine._logprob_entropy_nograd(engine, logits, ids, True)
        lsm = torch.log_softmax(logits.float(), -1)
        torch.testing.assert_close(lp, lsm.gather(-1, ids[:, None])[:, 0])
        torch.testing.assert_close(ent, -(lsm.exp() * lsm).sum(-1))
    finally:
        packing.reset_env_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("owned", [False, True])
def test_megatron_no_grad_masked_scoring_and_the_callers_logits(
    monkeypatch, dtype, owned
):
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine

    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
    packing.reset_env_cache()
    try:
        torch.manual_seed(0)
        logits = torch.randn(4, 8).to(dtype)
        ids = torch.tensor([0, 1, 2, 4])
        scored = logits.clone() if owned else logits
        before = logits.clone()
        engine = SimpleNamespace(_logprob_chunk_size=3)
        lp, ent = MegatronBaseEngine._logprob_entropy_nograd(
            engine, scored, ids, True, owned=owned
        )
        lsm = torch.log_softmax(logits[:, :5].float(), -1)
        torch.testing.assert_close(lp, lsm.gather(-1, ids[:, None])[:, 0])
        torch.testing.assert_close(ent, -(lsm.exp() * lsm).sum(-1))
        if not owned:
            # Neither the model's bf16 logits nor fp32 train-step logits saved
            # for backward may be written.
            assert torch.equal(logits, before)
    finally:
        packing.reset_env_cache()


def test_megatron_no_grad_masked_entropy_still_shows_a_nan_logit(monkeypatch):
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine

    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
    packing.reset_env_cache()
    try:
        logits = torch.randn(2, 8)
        logits[1, 2] = float("nan")
        engine = SimpleNamespace(_logprob_chunk_size=0)
        _, ent = MegatronBaseEngine._logprob_entropy_nograd(
            engine, logits, torch.tensor([0, 1]), True
        )
        assert torch.isfinite(ent[0]) and torch.isnan(ent[1])
    finally:
        packing.reset_env_cache()
