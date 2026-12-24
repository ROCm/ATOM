# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Contract tests for DeepSeek-V4.1 `7-op plain`, `3-op qkv_q_iod`, and `2-op wo_ab_iod`."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from aiter_stub import atom_without_aiter, importable

from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

attn_mod = None
Attention = None
DraftAttention = None
_stub_ctx = None


def setUpModule():
    global attn_mod, Attention, DraftAttention, _stub_ctx
    if importable("aiter"):
        from atom.models.deepseek_v41 import attention as _attn_mod
        from atom.models.deepseek_v41.dspark import DraftAttention as _DraftAttention

        attn_mod = _attn_mod
        Attention = _attn_mod.Attention
        DraftAttention = _DraftAttention
    else:
        _stub_ctx = atom_without_aiter()
        load = _stub_ctx.__enter__()
        attn_mod = load("atom.models.deepseek_v41.attention")
        Attention = attn_mod.Attention
        DraftAttention = load("atom.models.deepseek_v41.dspark").DraftAttention


def tearDownModule():
    global _stub_ctx
    if _stub_ctx is not None:
        _stub_ctx.__exit__(None, None, None)
        _stub_ctx = None


ALL_16_BUCKETS = frozenset(
    {6, 12, 18, 24, 30, 36, 42, 48, 72, 96, 144, 192, 240, 288, 336, 384}
)
IOD_6_BUCKETS = frozenset({144, 192, 240, 288, 336, 384})
WO_AB_5_BUCKETS = frozenset({144, 192, 288, 384, 480})


class TestDSV41AttnMonoGuards(unittest.TestCase):
    def _build_env(
        self,
        *,
        cls=None,
        mode=AttentionMode.REUSE,
        has_indexer: bool = False,
        rows: int = 6,
    ):
        if cls is None:
            cls = Attention
        obj = object.__new__(cls)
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
        obj.qk_norm = object.__new__(attn_mod.DualRMSNormMXFP8)
        obj.qk_norm.q_norm = SimpleNamespace(
            weight=torch.ones((1280,), dtype=torch.bfloat16), eps=1e-6
        )
        obj.qk_norm.k_norm = SimpleNamespace(
            weight=torch.ones((512,), dtype=torch.bfloat16), eps=1e-6
        )
        obj.qk_norm.amax_floor = 1e-10
        obj.attn_sink = torch.zeros((64,), dtype=torch.float32)

        hidden = torch.zeros((rows, 5120), dtype=torch.bfloat16)
        hidden_fp8 = torch.zeros((rows, 5120), dtype=attn_mod.FP8_DTYPE)
        hidden_scale = torch.ones((rows, 160), dtype=torch.uint8)
        step = SimpleNamespace(
            decode=True,
            requests=[1],
            running_tokens=rows,
            max_q_len=6,
            batch_ids=torch.zeros((rows,), dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32),
            slots=torch.zeros((max(1, rows // 6),), dtype=torch.int32),
        )
        win = SimpleNamespace(
            ring_start=0, ring_slots=133, slot_rows=133, ring_stride=133, run_rows=133
        )
        csa_pair = (
            torch.zeros((4, 256), dtype=torch.uint8),
            torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
        )
        ring_pair = (
            torch.zeros((4, 512), dtype=attn_mod.FP8_DTYPE),
            torch.zeros((4, 16), dtype=torch.float8_e8m0fnu),
        )
        cache = SimpleNamespace(
            packed=True,
            window_fp8=True,
            num_pages=16,
            geometry=SimpleNamespace(window=lambda lid, npg: win),
            rope_positions=lambda s: torch.zeros((rows,), dtype=torch.int64),
            attention_indices=lambda sp, st, a8w4=True: (
                torch.zeros((0,), dtype=torch.int32),
                torch.zeros((rows + 1,), dtype=torch.int32),
                torch.zeros((rows,), dtype=torch.int32),
                torch.arange(0, rows + 1, dtype=torch.int32),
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
        fake_ctx = SimpleNamespace(
            tr_graph=None,
            atom_config=SimpleNamespace(
                enforce_eager=False,
                compilation_config=SimpleNamespace(
                    cudagraph_mode=SimpleNamespace(uses_tr_hybrid=lambda: False)
                ),
            ),
            context=SimpleNamespace(is_prefill=False, is_draft=False),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=step, cache=cache
            ),
        )
        return obj, hidden, hidden_fp8, hidden_scale, cache, step, rope, fake_ctx

    def test_default_policy_plain_7op_and_sandwich_iod_routing(self) -> None:
        # 1. At rows = 6..96, default policy routes SWA/REUSE to 7-op `attn_mono`
        sentinel6 = torch.ones((6, 5120), dtype=torch.bfloat16)
        obj6, h6, fp8_6, scl6, c6, st6, r6, ctx6 = self._build_env(rows=6)
        with (
            patch.dict("os.environ", {}, clear=False),
            patch.object(
                attn_mod, "_try_attn_mono", MagicMock(return_value=sentinel6)
            ) as m7,
            patch.object(attn_mod, "_attn_mono_enabled", return_value=True),
            patch.object(attn_mod, "_ATTN_MONO_BUCKETS", ALL_16_BUCKETS),
            patch.object(attn_mod, "_ATTN_MONO_IOD_BUCKETS", IOD_6_BUCKETS),
            patch.object(attn_mod, "_dep4_active", return_value=True),
            patch.object(
                attn_mod.forward_context, "get_forward_context", return_value=ctx6
            ),
            patch.object(attn_mod, "supports_fused_a8w4_attention", return_value=True),
            patch("atom.utils.tbo.ubatching.tbo_active", return_value=False),
        ):
            attn_mod.os.environ.pop("ATOM_DSV41_ATTN_MONO_IOD", None)
            res = obj6.forward(h6, scl6, c6, st6, r6, hidden_fp8=fp8_6)
            self.assertIs(res, sentinel6)
            m7.assert_called_once()

            # Mixed DP step (peer rank prefill) isolated with use_cudagraph=True -> None
            ctx6.context.forward_mode = SimpleNamespace(
                use_cudagraph=True,
                sync=SimpleNamespace(any_rank_has_prefill=True),
            )
            self.assertIsNone(
                obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6)
            )

            # Eager serving step outside in_hipgraph / stream capture -> None
            ctx6.context.forward_mode = SimpleNamespace(
                use_cudagraph=False,
                sync=SimpleNamespace(any_rank_has_prefill=False),
            )
            ctx6.in_hipgraph = False
            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                self.assertIsNone(
                    obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6)
                )

            # Capture loop warmup (in_hipgraph=True) or active stream capture -> allowed
            ctx6.in_hipgraph = True
            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                self.assertIs(
                    obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6),
                    sentinel6,
                )
            ctx6.in_hipgraph = False
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                self.assertIs(
                    obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6),
                    sentinel6,
                )

            # Plugin mode (vLLM / SGLang) or ATOM_DSV41_OPT=0 -> blocked even with forward_mode=None
            ctx6.context.forward_mode = None
            with patch.object(attn_mod, "is_plugin_mode", return_value=True):
                self.assertIsNone(
                    obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6)
                )
            with patch.dict("os.environ", {"ATOM_DSV41_OPT": "0"}, clear=False):
                self.assertIsNone(
                    obj6._try_decode_attn_mono(h6, scl6, c6, st6, r6, None, fp8_6)
                )

        # 2. At rows = 144, default policy skips 7-op, runs 3-op `qkv_q_iod` -> native `_attend_fused_a8w4` -> 2-op `wo_ab_iod`!
        rows = 144
        obj144, h144, fp8_144, scl144, c144, st144, r144, ctx144 = self._build_env(
            rows=rows
        )
        q_mock = torch.ones((rows, 64, 512), dtype=torch.bfloat16)
        out_mock = torch.full((rows, 5120), 7.0, dtype=torch.bfloat16)
        attended = []
        obj144._fused_output_buffers = lambda r, d: (
            torch.zeros((r, 8, 4096), dtype=attn_mod.FP8_DTYPE),
            torch.ones((r, 8, 128), dtype=torch.float8_e8m0fnu),
        )
        obj144._attend_fused_a8w4 = lambda q, kvn, *a: attended.append(
            (q, kvn, st144.attention_inputs)
        )
        with (
            patch.dict("os.environ", {}, clear=False),
            patch.object(
                attn_mod, "_try_attn_mono", MagicMock(return_value=out_mock)
            ) as m7_144,
            patch.object(
                attn_mod, "_try_qkv_q_iod_mono", MagicMock(return_value=q_mock)
            ) as m_qkvq,
            patch.object(
                attn_mod, "_try_wo_ab_iod_mono", MagicMock(return_value=out_mock)
            ) as m_woab,
            patch.object(attn_mod, "_attn_mono_enabled", return_value=True),
            patch.object(attn_mod, "_sandwich_iod_enabled", return_value=True),
            patch.object(attn_mod, "_ATTN_MONO_BUCKETS", ALL_16_BUCKETS),
            patch.object(attn_mod, "_ATTN_MONO_IOD_BUCKETS", IOD_6_BUCKETS),
            patch.object(attn_mod, "_QKV_Q_MONO_BUCKETS", IOD_6_BUCKETS),
            patch.object(attn_mod, "_WO_AB_MONO_BUCKETS", WO_AB_5_BUCKETS),
            patch.object(attn_mod, "_dep4_active", return_value=True),
            patch.object(
                attn_mod.forward_context, "get_forward_context", return_value=ctx144
            ),
            patch.object(attn_mod, "supports_fused_a8w4_attention", return_value=True),
            patch("atom.utils.tbo.ubatching.tbo_active", return_value=False),
        ):
            attn_mod.os.environ.pop("ATOM_DSV41_ATTN_MONO_IOD", None)
            res144 = obj144.forward(h144, scl144, c144, st144, r144, hidden_fp8=fp8_144)
            self.assertIs(res144, out_mock)
            m7_144.assert_not_called()
            m_qkvq.assert_called_once()
            m_woab.assert_called_once()
            self.assertEqual(len(attended), 1)
            self.assertIs(attended[0][0], q_mock)
            self.assertIsNone(attended[0][1])

            # 3. FULL / REINDEX layer (has_indexer=True) skips `qkv_q_iod` AND STILL HITS `wo_ab_iod`!
            idx_obj, *_ = self._build_env(
                mode=AttentionMode.FULL, has_indexer=True, rows=rows
            )
            self.assertIsNone(
                idx_obj._try_decode_qkv_q_mono(
                    h144, scl144, c144, st144, r144, None, fp8_144
                )
            )
            ox = torch.zeros((rows, 8, 4096), dtype=attn_mod.FP8_DTYPE)
            oscl = torch.ones((rows, 8, 128), dtype=torch.float8_e8m0fnu)
            self.assertIs(
                idx_obj._project_quantized_out(ox, oscl, (rows,), torch.bfloat16),
                out_mock,
            )

            # 4. DraftAttention subclass rejected by BOTH `qkv_q_iod` AND `wo_ab_iod`
            dr_obj, *_ = self._build_env(cls=DraftAttention, rows=rows)
            self.assertIsNone(
                dr_obj._try_decode_qkv_q_mono(
                    h144, scl144, c144, st144, r144, None, fp8_144
                )
            )
            self.assertIsNone(
                dr_obj._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
            )

            # 4b. `qkv_q_iod` and `wo_ab_iod` also reject mixed step, eager uncaptured step, plugin mode, and ATOM_DSV41_OPT=0
            ctx144.context.forward_mode = SimpleNamespace(
                use_cudagraph=True,
                sync=SimpleNamespace(any_rank_has_prefill=True),
            )
            self.assertIsNone(
                obj144._try_decode_qkv_q_mono(
                    h144, scl144, c144, st144, r144, None, fp8_144
                )
            )
            self.assertIsNone(
                idx_obj._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
            )
            ctx144.context.forward_mode = SimpleNamespace(
                use_cudagraph=False,
                sync=SimpleNamespace(any_rank_has_prefill=False),
            )
            ctx144.in_hipgraph = False
            with patch("torch.cuda.is_current_stream_capturing", return_value=False):
                self.assertIsNone(
                    obj144._try_decode_qkv_q_mono(
                        h144, scl144, c144, st144, r144, None, fp8_144
                    )
                )
                self.assertIsNone(
                    idx_obj._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
                )
            ctx144.context.forward_mode = None
            with patch.object(attn_mod, "is_plugin_mode", return_value=True):
                self.assertIsNone(
                    obj144._try_decode_qkv_q_mono(
                        h144, scl144, c144, st144, r144, None, fp8_144
                    )
                )
                self.assertIsNone(
                    idx_obj._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
                )
            with patch.dict("os.environ", {"ATOM_DSV41_OPT": "0"}, clear=False):
                self.assertIsNone(
                    obj144._try_decode_qkv_q_mono(
                        h144, scl144, c144, st144, r144, None, fp8_144
                    )
                )
                self.assertIsNone(
                    idx_obj._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
                )

            # 5. When dep4.active() is False, BOTH `qkv_q_iod` AND `wo_ab_iod` decline
            with patch.object(attn_mod, "_dep4_active", return_value=False):
                self.assertIsNone(
                    obj144._try_decode_qkv_q_mono(
                        h144, scl144, c144, st144, r144, None, fp8_144
                    )
                )
                self.assertIsNone(
                    obj144._try_decode_wo_ab_mono(ox, oscl, (rows,), torch.bfloat16)
                )

    def test_import_tolerates_missing_iod_bucket_set(self) -> None:
        import importlib
        import sys
        import types

        fake_mono = types.ModuleType("aiter.ops.dsv41_attn_mono")
        fake_mono.BUCKET_SET = frozenset({6})
        fake_mono.QKV_Q_BUCKET_SET = frozenset({144})
        fake_mono.WO_AB_BUCKET_SET = frozenset({144})
        fake_mono.RING_CONST = 133
        fake_mono.enabled = lambda: True
        fake_mono.sandwich_iod_enabled = lambda: True
        fake_mono.try_attn_mono = lambda **kw: None
        fake_mono.try_qkv_q_iod_mono = lambda **kw: None
        fake_mono.try_wo_ab_iod_mono = lambda **kw: None
        with atom_without_aiter():
            orig_mono = sys.modules.get("aiter.ops.dsv41_attn_mono")
            orig_attn = sys.modules.get("atom.models.deepseek_v41.attention")
            try:
                sys.modules["aiter.ops.dsv41_attn_mono"] = fake_mono
                sys.modules.pop("atom.models.deepseek_v41.attention", None)
                reloaded = importlib.import_module("atom.models.deepseek_v41.attention")
                self.assertEqual(reloaded._ATTN_MONO_IOD_BUCKETS, frozenset())
                self.assertEqual(reloaded._ATTN_MONO_RING_CONST, 133)
            finally:
                if orig_mono is None:
                    sys.modules.pop("aiter.ops.dsv41_attn_mono", None)
                else:
                    sys.modules["aiter.ops.dsv41_attn_mono"] = orig_mono
                if orig_attn is None:
                    sys.modules.pop("atom.models.deepseek_v41.attention", None)
                else:
                    sys.modules["atom.models.deepseek_v41.attention"] = orig_attn


if __name__ == "__main__":
    unittest.main()
