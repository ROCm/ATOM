# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Contract tests for FlashDep4Attention 7-op (`6..96`) and 3-op (`144..384`) decode mono."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from aiter_stub import atom_under_stubs

import atom.config as atom_config_mod
from atom.config import use_custom_atom_config
from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec
from atom.utils.forward_context import AttentionMetaData, Context, ForwardContext

PLAIN_10_BUCKETS = frozenset({6, 12, 18, 24, 30, 36, 42, 48, 72, 96})
QKV_Q_6_BUCKETS = frozenset({144, 192, 240, 288, 336, 384})


class TestDSV41AttnMonoGuards(unittest.TestCase):
    def setUp(self):
        load = self.enterContext(atom_under_stubs())
        self.attn_mod = load("atom.models.deepseek_v41.attention")
        self.mono_mod = load("atom.models.deepseek_v41.flash_attn_mono")
        self.flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")

    def _build_env(
        self,
        *,
        mode=AttentionMode.REUSE,
        has_indexer: bool = False,
        num_tokens: int = 6,
    ):
        obj = object.__new__(self.flash_dep4.FlashDep4Attention)
        torch.nn.Module.__init__(obj)
        kv_owner = None if mode == AttentionMode.WINDOW else 2
        obj.spec = LayerAttentionSpec(
            0 if mode == AttentionMode.WINDOW else (2 if has_indexer else 3),
            0 if mode == AttentionMode.WINDOW else 1,
            mode,
            kv_owner=kv_owner,
            topk_owner=kv_owner,
            index_group_start=(
                0 if mode == AttentionMode.WINDOW else (2 if has_indexer else 3)
            ),
            index_group_size=1 if mode == AttentionMode.WINDOW else 5,
        )
        obj.heads = 64
        obj.head_dim = 512
        obj.groups = 8
        obj.o_rank = 1024
        obj.softmax_scale = 1.0 / math.sqrt(512.0)
        obj.compressor = None
        obj.compress_stream = None
        obj.indexer = object() if has_indexer else None
        obj._fuse_woa_quant = True
        for name in ("wqkv_a", "wq_b", "wo_a", "wo_b"):
            setattr(
                obj,
                name,
                SimpleNamespace(
                    runs_bf16=False,
                    bias=None,
                    tp_size=1,
                    weight=torch.empty((1,), dtype=torch.uint8),
                    weight_scale=torch.empty((1,), dtype=torch.uint8),
                ),
            )
        obj.qk_norm = object.__new__(self.attn_mod.DualRMSNormMXFP8)
        obj.qk_norm.q_norm = SimpleNamespace(
            weight=torch.ones((1280,), dtype=torch.bfloat16), eps=1e-6
        )
        obj.qk_norm.k_norm = SimpleNamespace(
            weight=torch.ones((512,), dtype=torch.bfloat16), eps=1e-6
        )
        obj.qk_norm.amax_floor = 1e-10
        obj.attn_sink = torch.zeros((64,), dtype=torch.float32)

        hidden = torch.zeros((num_tokens, 5120), dtype=torch.bfloat16)
        hidden_fp8 = torch.zeros((num_tokens, 5120), dtype=self.attn_mod.FP8_DTYPE)
        hidden_scale = torch.ones((num_tokens, 160), dtype=torch.uint8)
        step = SimpleNamespace(
            decode=True,
            requests=[1],
            running_tokens=num_tokens,
            max_q_len=6,
            batch_ids=torch.zeros((num_tokens,), dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32),
            slots=torch.zeros((max(1, num_tokens // 6),), dtype=torch.int32),
        )
        win = SimpleNamespace(
            ring_start=0, ring_slots=133, slot_rows=133, ring_stride=133, run_rows=133
        )
        csa_pair = (
            torch.zeros((4, 256), dtype=torch.uint8),
            torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
        )
        ring_pair = (
            torch.zeros((4, 512), dtype=self.attn_mod.FP8_DTYPE),
            torch.zeros((4, 16), dtype=torch.float8_e8m0fnu),
        )
        cache = SimpleNamespace(
            packed=True,
            window_fp8=True,
            num_pages=16,
            geometry=SimpleNamespace(window=lambda lid, npg: win),
            rope_positions=lambda s: torch.zeros((num_tokens,), dtype=torch.int64),
            attention_indices=lambda sp, st, a8w4=True: (
                torch.zeros((0,), dtype=torch.int32),
                torch.zeros((num_tokens + 1,), dtype=torch.int32),
                torch.zeros((num_tokens,), dtype=torch.int32),
                torch.arange(0, num_tokens + 1, dtype=torch.int32),
            ),
            main_view=lambda owner: (
                (csa_pair[0][:0], csa_pair[1][:0]) if owner is None else csa_pair
            ),
            ring_view=lambda lid: ring_pair,
        )
        rope = SimpleNamespace(
            rope_dim=64,
            cos_cache=torch.ones((16, 32), dtype=torch.bfloat16),
            sin_cache=torch.ones((16, 32), dtype=torch.bfloat16),
        )
        meta = AttentionMetaData()
        meta.image_mask = None
        meta.queries = None
        meta.step = step
        meta.cache = cache
        real_ctx = ForwardContext(
            attn_metadata=meta,
            context=Context(
                positions=torch.zeros((num_tokens,), dtype=torch.int64),
                is_prefill=False,
                scheduled_bs=1,
                scheduled_tokens=num_tokens,
                running_bs=1,
                running_tokens=num_tokens,
                is_draft=False,
                forward_mode=None,
            ),
            in_hipgraph=True,
            tr_graph=None,
        )
        return obj, hidden, hidden_fp8, hidden_scale, cache, step, rope, real_ctx

    @staticmethod
    def _fake_mono_api(m7=None, m_qkvq=None):
        return SimpleNamespace(
            BUCKET_SET=PLAIN_10_BUCKETS,
            QKV_Q_BUCKET_SET=QKV_Q_6_BUCKETS,
            RING_CONST=133,
            enabled=lambda: True,
            sandwich_iod_enabled=lambda: True,
            try_attn_mono=m7 or MagicMock(return_value=None),
            try_qkv_q_iod_mono=m_qkvq or MagicMock(return_value=None),
        )

    def test_plain_7op_and_sandwich_qkv_q_routing(self) -> None:
        sentinel6 = torch.ones((6, 5120), dtype=torch.bfloat16)
        obj6, h6, fp8_6, scl6, c6, st6, r6, ctx6 = self._build_env(num_tokens=6)
        m7 = MagicMock(return_value=sentinel6)
        api6 = self._fake_mono_api(m7=m7)
        with (
            patch.object(self.mono_mod, "dsv41_attn_mono", api6),
            patch.object(self.mono_mod, "dep4_active", lambda: True),
            patch.object(
                self.mono_mod.forward_context, "get_forward_context", return_value=ctx6
            ),
            patch.object(
                self.mono_mod, "supports_fused_a8w4_attention", return_value=True
            ),
            patch.object(self.mono_mod, "tbo_active", lambda: False),
        ):
            res = obj6.forward(h6, scl6, c6, st6, r6, hidden_fp8=fp8_6)
            self.assertIs(res, sentinel6)
            m7.assert_called_once()

            ctx6.context.forward_mode = SimpleNamespace(
                use_cudagraph=True,
                sync=SimpleNamespace(any_rank_has_prefill=True),
            )
            self.assertIsNone(
                self.mono_mod.try_decode_attn_mono(
                    obj6, h6, scl6, c6, st6, r6, None, fp8_6
                )
            )

            ctx6.context.forward_mode = SimpleNamespace(
                use_cudagraph=False,
                sync=SimpleNamespace(any_rank_has_prefill=False),
            )
            ctx6.in_hipgraph = False
            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                self.assertIsNone(
                    self.mono_mod.try_decode_attn_mono(
                        obj6, h6, scl6, c6, st6, r6, None, fp8_6
                    )
                )
            ctx6.in_hipgraph = True
            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                self.assertIs(
                    self.mono_mod.try_decode_attn_mono(
                        obj6, h6, scl6, c6, st6, r6, None, fp8_6
                    ),
                    sentinel6,
                )

        # At 144 tokens, 7-op declines and 3-op qkv_q_iod feeds _attend_fused_a8w4 -> _project_quantized_out.
        num_tokens = 144
        obj144, h144, fp8_144, scl144, c144, st144, r144, ctx144 = self._build_env(
            num_tokens=num_tokens
        )
        q_mock = torch.ones((num_tokens, 64, 512), dtype=torch.bfloat16)
        out_mock = torch.full((num_tokens, 5120), 7.0, dtype=torch.bfloat16)
        attended = []
        obj144._fused_output_buffers = lambda n, d: (
            torch.zeros((n, 8, 4096), dtype=self.attn_mod.FP8_DTYPE),
            torch.ones((n, 8, 128), dtype=torch.float8_e8m0fnu),
        )
        obj144._attend_fused_a8w4 = lambda q, kvn, *a: attended.append(
            (q, kvn, st144.attention_inputs)
        )
        obj144._project_quantized_out = MagicMock(return_value=out_mock)
        m7_144 = MagicMock(return_value=out_mock)
        m_qkvq = MagicMock(return_value=q_mock)
        api144 = self._fake_mono_api(m7=m7_144, m_qkvq=m_qkvq)
        with (
            patch.object(self.mono_mod, "dsv41_attn_mono", api144),
            patch.object(self.mono_mod, "dep4_active", lambda: True),
            patch.object(
                self.mono_mod.forward_context,
                "get_forward_context",
                return_value=ctx144,
            ),
            patch.object(
                self.mono_mod, "supports_fused_a8w4_attention", return_value=True
            ),
            patch.object(self.mono_mod, "tbo_active", lambda: False),
        ):
            res144 = obj144.forward(h144, scl144, c144, st144, r144, hidden_fp8=fp8_144)
            self.assertIs(res144, out_mock)
            m7_144.assert_not_called()
            m_qkvq.assert_called_once()
            obj144._project_quantized_out.assert_called_once()
            self.assertEqual(len(attended), 1)
            self.assertIs(attended[0][0], q_mock)
            self.assertIsNone(attended[0][1])

            idx_obj, *_ = self._build_env(
                mode=AttentionMode.FULL, has_indexer=True, num_tokens=num_tokens
            )
            self.assertIsNone(
                self.mono_mod.try_decode_qkv_q_mono(
                    idx_obj, h144, scl144, c144, st144, r144, None, fp8_144
                )
            )
            with patch.object(self.mono_mod, "dep4_active", lambda: False):
                self.assertIsNone(
                    self.mono_mod.try_decode_qkv_q_mono(
                        obj144, h144, scl144, c144, st144, r144, None, fp8_144
                    )
                )

    def test_real_default_forward_context_and_tr_hybrid_config(self) -> None:
        sentinel6 = torch.ones((6, 5120), dtype=torch.bfloat16)
        obj6, h6, fp8_6, scl6, c6, st6, r6, ctx6 = self._build_env(num_tokens=6)
        api6 = self._fake_mono_api(m7=MagicMock(return_value=sentinel6))
        default_fc = ForwardContext()
        self.assertIsInstance(default_fc.attn_metadata, dict)
        self.assertFalse(hasattr(default_fc, "atom_config"))

        prev_cfg = atom_config_mod._current_atom_config
        try:
            atom_config_mod._current_atom_config = None
            self.assertFalse(self.mono_mod.tr_hybrid_configured(default_fc))
            with (
                patch.object(self.mono_mod, "dsv41_attn_mono", api6),
                patch.object(
                    self.mono_mod.forward_context,
                    "get_forward_context",
                    return_value=default_fc,
                ),
                patch.object(
                    self.flash_dep4, "get_forward_context", return_value=default_fc
                ),
                patch.object(
                    self.mono_mod, "supports_fused_a8w4_attention", return_value=True
                ),
                patch.object(self.mono_mod, "tbo_active", lambda: False),
                patch.object(self.flash_dep4, "tbo_active", lambda: False),
            ):
                self.assertFalse(self.flash_dep4._decode_text_only_step())
                # Default ForwardContext() leaves attn_metadata={} (no image_mask): still text-only.
                self.assertIs(
                    self.mono_mod.try_decode_attn_mono(
                        obj6, h6, scl6, c6, st6, r6, None, fp8_6
                    ),
                    sentinel6,
                )

            tr_cfg = SimpleNamespace(
                enforce_eager=False,
                compilation_config=SimpleNamespace(
                    cudagraph_mode=SimpleNamespace(uses_tr_hybrid=lambda: True)
                ),
            )
            with use_custom_atom_config(tr_cfg):
                self.assertTrue(self.mono_mod.tr_hybrid_configured(ctx6))
                with (
                    patch.object(self.mono_mod, "dsv41_attn_mono", api6),
                    patch.object(
                        self.mono_mod.forward_context,
                        "get_forward_context",
                        return_value=ctx6,
                    ),
                    patch.object(
                        self.mono_mod,
                        "supports_fused_a8w4_attention",
                        return_value=True,
                    ),
                    patch.object(self.mono_mod, "tbo_active", lambda: False),
                ):
                    self.assertIsNone(
                        self.mono_mod.try_decode_attn_mono(
                            obj6, h6, scl6, c6, st6, r6, None, fp8_6
                        )
                    )

            non_tr_cfg = SimpleNamespace(
                compilation_config=SimpleNamespace(
                    cudagraph_mode=SimpleNamespace(uses_tr_hybrid=lambda: False)
                ),
            )
            with use_custom_atom_config(non_tr_cfg):
                self.assertFalse(self.mono_mod.tr_hybrid_configured(ctx6))
        finally:
            atom_config_mod._current_atom_config = prev_cfg


if __name__ == "__main__":
    unittest.main()
