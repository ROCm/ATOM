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

        # Mixed DP step where a peer rank runs prefill -> False (prevents eager 256-WG JOIN hang)
        ctx_mixed = SimpleNamespace(
            context=SimpleNamespace(
                is_prefill=False,
                is_draft=False,
                forward_mode=SimpleNamespace(
                    use_cudagraph=False,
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

        # Eager serving step outside CUDA graph capture -> False
        ctx_eager = SimpleNamespace(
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


if __name__ == "__main__":
    unittest.main()
