# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for DeepSeek-V4.1 hybrid MoE pre-dispatch fusion and DEP4 MXFP8 seam reuse."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from aiter_stub import atom_without_aiter, importable


class TestDsv41MoePreMonoIntegration(unittest.TestCase):
    def test_decode_text_only_step_guards(self):
        ctx_mgr = None
        if importable("aiter"):
            import atom.models.deepseek_v41.moe as moe_mod
        else:
            ctx_mgr = atom_without_aiter()
            load = ctx_mgr.__enter__()
            moe_mod = load("atom.models.deepseek_v41.moe")
        self.addCleanup(lambda: ctx_mgr.__exit__(None, None, None) if ctx_mgr else None)
        _decode_text_only_step = moe_mod._decode_text_only_step

        # Decode text-only step -> True
        ctx_ok = SimpleNamespace(
            context=SimpleNamespace(is_prefill=False, is_draft=False),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with patch(
            "atom.models.deepseek_v41.moe.get_forward_context", return_value=ctx_ok
        ):
            self.assertTrue(_decode_text_only_step())

        # Multimodal image_mask present (bias_vl path) -> False
        ctx_mm = SimpleNamespace(
            context=SimpleNamespace(is_prefill=False, is_draft=False),
            attn_metadata=SimpleNamespace(
                image_mask=torch.zeros(6, dtype=torch.bool),
                queries=None,
                step=SimpleNamespace(decode=True),
            ),
        )
        with patch(
            "atom.models.deepseek_v41.moe.get_forward_context", return_value=ctx_mm
        ):
            self.assertFalse(_decode_text_only_step())

        # Bounded-replay tail query slice -> False
        ctx_q = SimpleNamespace(
            context=SimpleNamespace(is_prefill=False, is_draft=False),
            attn_metadata=SimpleNamespace(
                image_mask=None,
                queries=SimpleNamespace(rows=[0]),
                step=SimpleNamespace(decode=True),
            ),
        )
        with patch(
            "atom.models.deepseek_v41.moe.get_forward_context", return_value=ctx_q
        ):
            self.assertFalse(_decode_text_only_step())

        # Draft forward -> False
        ctx_draft = SimpleNamespace(
            context=SimpleNamespace(is_prefill=False, is_draft=True),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with patch(
            "atom.models.deepseek_v41.moe.get_forward_context", return_value=ctx_draft
        ):
            self.assertFalse(_decode_text_only_step())

        # Mixed DP step where a peer rank runs prefill (isolated with use_cudagraph=True) -> False
        ctx_mixed = SimpleNamespace(
            in_hipgraph=False,
            context=SimpleNamespace(
                is_prefill=False,
                is_draft=False,
                forward_mode=SimpleNamespace(
                    use_cudagraph=True,
                    sync=SimpleNamespace(any_rank_has_prefill=True),
                ),
            ),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with patch(
            "atom.models.deepseek_v41.moe.get_forward_context", return_value=ctx_mixed
        ):
            self.assertFalse(_decode_text_only_step())

        # Eager serving step outside CUDA graph capture -> False; in_hipgraph / capturing -> True
        ctx_eager = SimpleNamespace(
            in_hipgraph=False,
            context=SimpleNamespace(
                is_prefill=False,
                is_draft=False,
                forward_mode=SimpleNamespace(
                    use_cudagraph=False,
                    sync=SimpleNamespace(any_rank_has_prefill=False),
                ),
            ),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with (
            patch(
                "atom.models.deepseek_v41.moe.get_forward_context",
                return_value=ctx_eager,
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            self.assertFalse(_decode_text_only_step())
            ctx_eager.in_hipgraph = True
            self.assertTrue(_decode_text_only_step())
            ctx_eager.in_hipgraph = False
        with (
            patch(
                "atom.models.deepseek_v41.moe.get_forward_context",
                return_value=ctx_eager,
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            self.assertTrue(_decode_text_only_step())

        # Plugin mode (vLLM / SGLang) and ATOM_DSV41_OPT=0 -> False even with forward_mode=None
        ctx_plain = SimpleNamespace(
            in_hipgraph=False,
            context=SimpleNamespace(is_prefill=False, is_draft=False),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with (
            patch(
                "atom.models.deepseek_v41.moe.get_forward_context",
                return_value=ctx_plain,
            ),
            patch(
                "atom.models.deepseek_v41.attention.is_plugin_mode", return_value=True
            ),
        ):
            self.assertFalse(_decode_text_only_step())
        with (
            patch(
                "atom.models.deepseek_v41.moe.get_forward_context",
                return_value=ctx_plain,
            ),
            patch.dict("os.environ", {"ATOM_DSV41_OPT": "0"}, clear=False),
        ):
            self.assertFalse(_decode_text_only_step())

        # TP-sharded experts (tp_size > 1) are rejected even if _c16 is False
        layer_tp4 = SimpleNamespace(
            _c16=False,
            _is_draft_layer=False,
            _use_comm_fused_dispatch=False,
            gate=SimpleNamespace(
                weight=torch.zeros((384, 5120), dtype=torch.bfloat16),
                e_score_correction_bias=torch.zeros((384,), dtype=torch.float32),
            ),
            experts=SimpleNamespace(
                tp_size=4, _shared_in_expert=None, balance_router_logits=None
            ),
        )
        with (
            patch(
                "atom.models.deepseek_v41.moe.get_forward_context",
                return_value=ctx_plain,
            ),
            patch(
                "atom.models.deepseek_v41.moe._is_non_gfx1250_gpu", return_value=False
            ),
        ):
            self.assertFalse(moe_mod._decode_mono_eligible_for(layer_tp4))
            layer_tp4.experts.tp_size = 1
            self.assertTrue(moe_mod._decode_mono_eligible_for(layer_tp4))


if __name__ == "__main__":
    unittest.main()
