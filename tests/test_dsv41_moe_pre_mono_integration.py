# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for FlashDep4MoE pre-dispatch fusion and fused mHC combine epilogue."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from aiter_stub import atom_under_stubs


class TestDsv41MoePreMonoIntegration(unittest.TestCase):
    def setUp(self):
        load = self.enterContext(atom_under_stubs())
        self.flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")
        self.mhc_mod = load("atom.model_ops.deepseek_v41.mhc")

    def test_decode_text_only_step_guards(self):
        _decode_text_only_step = self.flash_dep4._decode_text_only_step
        self.enterContext(patch.object(self.flash_dep4, "tbo_active", lambda: False))

        ctx_ok = SimpleNamespace(
            in_hipgraph=True,
            context=SimpleNamespace(
                is_prefill=False, is_draft=False, forward_mode=None
            ),
            attn_metadata=SimpleNamespace(
                image_mask=None, queries=None, step=SimpleNamespace(decode=True)
            ),
        )
        with patch.object(self.flash_dep4, "get_forward_context", return_value=ctx_ok):
            self.assertTrue(_decode_text_only_step())

        for ctx_bad in (
            SimpleNamespace(
                in_hipgraph=True,
                context=SimpleNamespace(
                    is_prefill=False, is_draft=False, forward_mode=None
                ),
                attn_metadata=SimpleNamespace(
                    image_mask=torch.zeros(6, dtype=torch.bool),
                    queries=None,
                    step=SimpleNamespace(decode=True),
                ),
            ),
            SimpleNamespace(
                in_hipgraph=True,
                context=SimpleNamespace(
                    is_prefill=False, is_draft=False, forward_mode=None
                ),
                attn_metadata=SimpleNamespace(
                    image_mask=None,
                    queries=SimpleNamespace(rows=[0]),
                    step=SimpleNamespace(decode=True),
                ),
            ),
            SimpleNamespace(
                in_hipgraph=True,
                context=SimpleNamespace(
                    is_prefill=False, is_draft=True, forward_mode=None
                ),
                attn_metadata=SimpleNamespace(
                    image_mask=None, queries=None, step=SimpleNamespace(decode=True)
                ),
            ),
            SimpleNamespace(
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
            ),
        ):
            with patch.object(
                self.flash_dep4, "get_forward_context", return_value=ctx_bad
            ):
                self.assertFalse(_decode_text_only_step())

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
            patch.object(
                self.flash_dep4, "get_forward_context", return_value=ctx_eager
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            self.assertFalse(_decode_text_only_step())
            ctx_eager.in_hipgraph = True
            self.assertTrue(_decode_text_only_step())

        moe_layer = object.__new__(self.flash_dep4.FlashDep4MoE)
        torch.nn.Module.__init__(moe_layer)
        moe_layer.n_routed_experts = 384
        moe_layer.dim = 5120
        moe_layer._use_comm_fused_dispatch = False
        moe_layer.gate = SimpleNamespace(
            weight=torch.zeros((384, 5120), dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros((384,), dtype=torch.float32),
        )
        moe_layer.experts = SimpleNamespace(
            tp_size=4,
            _shared_in_expert=None,
            balance_router_logits=None,
            gathers_dp_rows=False,
            reduce_results=False,
            sp_mega_moe=None,
            moe_parallel_config=SimpleNamespace(pcp_merge=False, dp_logical_ratio=1),
        )
        with patch.object(self.flash_dep4, "get_forward_context", return_value=ctx_ok):
            self.assertFalse(moe_layer.decode_mono_eligible())
            moe_layer.experts.tp_size = 1
            self.assertTrue(moe_layer.decode_mono_eligible())
            # Derived from V4MoE dimensions: mismatched gate shape refuses.
            moe_layer.dim = 4096
            self.assertFalse(moe_layer.decode_mono_eligible())

    def _check_fused_epilogue_case(
        self, *, pre_mono_hit: bool, ep_mode: int, consumed: bool
    ):
        blk = object.__new__(self.flash_dep4.FlashDep4RuntimeBlock)
        torch.nn.Module.__init__(blk)
        blk._fuse_combine_ep_mode = ep_mode
        blk.hc_ffn_fn_packed = torch.ones((1,)) if pre_mono_hit else None
        blk.hc_ffn_scale = torch.ones((3,))
        blk.hc_ffn_base = torch.ones((24,))
        blk.hc_options = {
            "rms_eps": 1e-6,
            "hc_eps": 1e-6,
            "sinkhorn_iters": 4,
            "post_mult": 2.0,
        }
        blk.ffn_norm = SimpleNamespace(weight=torch.ones((32,)), eps=1e-6)

        ffn_out = torch.full((1, 2, 32), 3.0, dtype=torch.bfloat16)
        shared_mod = SimpleNamespace(reads_mxfp8_input=lambda: True)
        if pre_mono_hit:
            ffn_layer = object.__new__(self.flash_dep4.FlashDep4MoE)
            torch.nn.Module.__init__(ffn_layer)
            ffn_layer.layer_id = 5
            ffn_layer.tp_size = 1
            ffn_layer.routed_scaling_factor = 1.0
            ffn_layer.shared_experts = shared_mod
            ffn_layer.gate = SimpleNamespace(
                weight=torch.ones((4, 32)),
                e_score_correction_bias=torch.zeros((4,)),
            )
            ffn_layer.experts = SimpleNamespace(
                top_k=2,
                renormalize=True,
                scoring_func="sqrtsoftplus",
                num_fused_shared_experts=0,
            )
            ffn_layer.decode_mono_eligible = lambda: True
            ffn_layer.forward_pre_routed = Mock(return_value=ffn_out.reshape(2, 32))
            blk.ffn = ffn_layer
        else:
            blk.ffn = Mock(return_value=ffn_out)
            blk.ffn.shared_experts = shared_mod
            blk.ffn.tp_size = 1

        residual = torch.ones((1, 2, 4, 32), dtype=torch.bfloat16)
        normed = torch.ones((1, 2, 32), dtype=torch.bfloat16)
        quant_out = torch.zeros((1, 2, 32), dtype=torch.uint8)
        quant_scale = torch.ones((1, 2, 1), dtype=torch.uint8)
        next_pre = torch.full((1, 2, 4), 2.0, dtype=torch.float32)
        post_out = torch.full((1, 2, 4), 0.5, dtype=torch.float32)
        comb_out = torch.eye(4, dtype=torch.float32).expand(1, 2, 4, 4)
        tw = torch.ones((2, 2), dtype=torch.float32)
        ti = torch.zeros((2, 2), dtype=torch.int32)

        blk.prepare_ffn = Mock(
            return_value=(
                (normed, quant_out, quant_scale),
                residual,
                next_pre,
                post_out,
                comb_out,
            )
        )
        finish_spy = Mock(wraps=blk.finish_ffn)
        blk.finish_ffn = finish_spy
        blk._can_arm_combine_epilogue = Mock(return_value=True)

        armed_slots = []
        cleared_slots = []

        def fake_arm(mode, ep_out, res, post, comb, pre, *, expects_shared):
            self.assertEqual(mode, ep_mode)
            self.assertTrue(expects_shared)
            self.assertEqual(
                ep_out.shape, residual.shape if mode == 1 else normed.shape
            )
            ep_out.fill_(9.0)
            slot = SimpleNamespace(consumed=consumed, ep_out=ep_out)
            armed_slots.append(slot)
            return slot

        fake_try_pre = Mock(
            return_value=(
                residual,
                normed,
                quant_out,
                quant_scale,
                next_pre,
                post_out,
                comb_out,
                tw,
                ti,
            )
        )
        with (
            patch.object(
                self.flash_dep4, "pass_scheduled_tokens_gpu", side_effect=lambda n: n
            ),
            patch.object(self.flash_dep4, "try_moe_pre_mono", fake_try_pre),
            patch.object(self.flash_dep4, "arm_combine_mhc_epilogue", fake_arm),
            patch.object(
                self.flash_dep4, "clear_combine_mhc_epilogue", cleared_slots.append
            ),
        ):
            # Call ffn_forward directly to exercise the real dispatch + epilogue.
            state = blk.ffn_forward(normed, residual, next_pre, post_out, comb_out)

        self.assertEqual(len(armed_slots), 1)
        self.assertEqual(cleared_slots, armed_slots)
        if pre_mono_hit:
            fake_try_pre.assert_called_once()
            blk.prepare_ffn.assert_not_called()
        else:
            blk.prepare_ffn.assert_called_once()
        if consumed:
            finish_spy.assert_not_called()
            if ep_mode == 1:
                self.assertIsInstance(state, self.mhc_mod.SinglePassHCState)
                self.assertTrue(torch.equal(state.residual, armed_slots[0].ep_out))
                self.assertIs(state.pre_mix, next_pre)
                self.assertIsNone(state.pending)
            else:
                self.assertIsInstance(state, self.flash_dep4._CollapsedHCState)
                self.assertTrue(torch.equal(state.collapse(), armed_slots[0].ep_out))
                with self.assertRaisesRegex(RuntimeError, "collapsed"):
                    state.settle()
                with self.assertRaisesRegex(RuntimeError, "collapsed"):
                    state.fields()
        else:
            self.assertEqual(finish_spy.call_count, 1)
            f_args = finish_spy.call_args.args
            self.assertEqual(len(f_args), 5)
            self.assertTrue(torch.equal(f_args[0].reshape_as(ffn_out), ffn_out))
            self.assertIs(f_args[1], residual)
            self.assertIs(f_args[2], next_pre)
            self.assertIs(f_args[3], post_out)
            self.assertIs(f_args[4], comb_out)
            self.assertTrue(torch.equal(state.pending, ffn_out))

    def test_ffn_forward_fused_epilogue_consumed_unconsumed_and_cleanup(self):
        """Exercise real ffn_forward across consumed, unconsumed, and exception cleanup paths."""
        for pre_mono_hit in (True, False):
            for ep_mode in (1, 2):
                for consumed in (True, False):
                    self._check_fused_epilogue_case(
                        pre_mono_hit=pre_mono_hit,
                        ep_mode=ep_mode,
                        consumed=consumed,
                    )

        blk = object.__new__(self.flash_dep4.FlashDep4RuntimeBlock)
        torch.nn.Module.__init__(blk)
        blk._fuse_combine_ep_mode = 1
        blk.hc_ffn_fn_packed = None
        blk.ffn = Mock(side_effect=RuntimeError("ffn boom"))
        blk.ffn.shared_experts = None
        blk.ffn.tp_size = 1
        residual = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16)
        normed = torch.ones((1, 2, 8), dtype=torch.bfloat16)
        next_pre = torch.ones((1, 2, 4), dtype=torch.float32)
        post_out = torch.ones((1, 2, 4), dtype=torch.float32)
        comb_out = torch.ones((1, 2, 4, 4), dtype=torch.float32)
        blk.prepare_ffn = Mock(
            return_value=(normed, residual, next_pre, post_out, comb_out)
        )
        blk._can_arm_combine_epilogue = Mock(return_value=True)
        cleared = []
        sentinel_slot = SimpleNamespace(consumed=False)
        with (
            patch.object(
                self.flash_dep4,
                "arm_combine_mhc_epilogue",
                lambda *a, **kw: sentinel_slot,
            ),
            patch.object(self.flash_dep4, "clear_combine_mhc_epilogue", cleared.append),
            self.assertRaisesRegex(RuntimeError, "ffn boom"),
        ):
            blk.ffn_forward(normed, residual, next_pre, post_out, comb_out)
        self.assertEqual(cleared, [sentinel_slot])


if __name__ == "__main__":
    unittest.main()
