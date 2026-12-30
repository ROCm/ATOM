# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for FlashTp4* subclasses, CompactMetadataBuilder, and draft RTK."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from aiter_stub import atom_under_stubs


def _empty_module(cls):
    mod = object.__new__(cls)
    torch.nn.Module.__init__(mod)
    return mod


class Stream:
    def __init__(self, name: str, events: list[str]):
        self.name = name
        self.events = events

    def wait_stream(self, other):
        self.events.append(f"{self.name} waits {other.name}")


class TestC16Tp4Serving(unittest.TestCase):
    def setUp(self):
        load = self.enterContext(atom_under_stubs())
        self.attention_mod = load("atom.models.deepseek_v41.attention")
        self.flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        self.flash_common = load("atom.models.deepseek_v41.flash_common")
        self.flash_runner = load("atom.models.deepseek_v41.flash_runner")
        self.backend_mod = load("atom.model_ops.attentions.deepseek_v41.backend")
        self.ops_moe = load("atom.model_ops.moe")
        self.fc_mod = load("atom.utils.forward_context")

        self.events: list[str] = []
        self.active = ContextVar("c16_active", default=False)
        self.prepare_flags: list[bool] = []

        @contextmanager
        def decode_scope(enabled=True, *, prepare=False):
            self.prepare_flags.append(bool(enabled and prepare))
            tok = self.active.set(bool(enabled))
            try:
                yield
            finally:
                self.active.reset(tok)

        self.phase = NS(
            RESERVE_BYTES=118 << 30,
            active=self.active.get,
            decode_scope=decode_scope,
            on_stream_fork=lambda dev: self.events.append("c16_fork"),
            on_stream_join=lambda dev: self.events.append("c16_join"),
        )
        self.enterContext(patch.object(self.flash_tp4, "c16_phase2", self.phase))

    def test_compact_method_subclass_has_no_instance_methodtype_patches(self):
        """FlashCompactMxfp4MoEMethod binds via class MRO and delegates shuffle to aiter."""
        base = self.ops_moe.Mxfp4MoEMethod.__new__(self.ops_moe.Mxfp4MoEMethod)
        base.is_gfx1250 = True
        base.is_guinterleave = True
        base.fp8_activations = True
        base.use_triton = False
        base.use_triton_decode = False
        base.use_triton_ep = False
        base.use_flydsl_herd = False
        base.fused_experts = None
        base.quant_type = self.flash_tp4.QuantType.per_1x32
        base.num_experts = 384
        base.intermediate_size = 640
        base.intermediate_pad = 64

        compact = self.flash_tp4.FlashCompactMxfp4MoEMethod.from_base(base)
        self.assertIs(type(compact), self.flash_tp4.FlashCompactMxfp4MoEMethod)
        for attr in (
            "_process_weight_layout_after_loading",
            "apply",
            "apply_compact_tp4",
        ):
            self.assertNotIn(attr, vars(compact))

        w1_raw = torch.empty((384, 1280, 2560), dtype=torch.uint8)
        w2_raw = torch.empty((384, 5120, 320), dtype=torch.uint8)
        s1_raw = torch.empty((384, 1280, 160), dtype=torch.uint8)
        s2_raw = torch.empty((384, 5120, 20), dtype=torch.uint8)
        w1_c = torch.empty((384, 1152, 2560), dtype=torch.uint8)
        w2_c = torch.empty((384, 5120, 288), dtype=torch.uint8)
        s1_c = torch.empty((384, 36, 5120), dtype=torch.uint8)
        s2_c = torch.empty((384, 160, 640), dtype=torch.uint8)

        layer = _empty_module(torch.nn.Module)
        layer.activation = self.flash_tp4.ActivationType.Silu
        layer.top_k = 6
        layer.hidden_size = 5120
        layer.intermediate_size_per_partition = 576
        layer.num_fused_shared_experts = 0
        layer.apply_router_weight_on_input = False
        layer.w13_bias = None
        layer.w2_bias = None
        layer.expert_mask = None
        layer._comm_fused_moe = None
        layer.w13_weight = torch.nn.Parameter(w1_raw, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_raw, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(s1_raw, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(s2_raw, requires_grad=False)

        shuffle_spy = Mock(return_value=(w1_c, w2_c, s1_c, s2_c, 576))
        with patch.object(self.flash_tp4, "shuffle_tp4_compact_weights", shuffle_spy):
            compact._process_weight_layout_after_loading(layer)

        self.assertEqual(shuffle_spy.call_count, 1)
        self.assertEqual(
            [t.data_ptr() for t in shuffle_spy.call_args.args],
            [t.data_ptr() for t in (w1_raw, w2_raw, s1_raw, s2_raw)],
        )
        self.assertTrue(compact._compact_ready)
        self.assertEqual(
            (compact.intermediate_size, compact.intermediate_pad), (576, 0)
        )
        self.assertEqual(tuple(layer.w13_weight.shape), (384, 1152, 2560))
        self.assertEqual(tuple(layer.w2_weight.shape), (384, 5120, 288))

        # Direct call to tp4_compact_moe propagates TypeError without silent retry.
        layer.swiglu_limit = 10.0
        with (
            patch.object(
                self.flash_tp4,
                "tp4_compact_moe",
                Mock(side_effect=TypeError("bad arg")),
            ),
            self.assertRaisesRegex(TypeError, "bad arg"),
        ):
            compact.apply_compact_tp4(
                layer,
                torch.zeros((6, 5120), dtype=torch.bfloat16),
                torch.ones((6, 6)),
                torch.zeros((6, 6), dtype=torch.int32),
                layer.activation,
                False,
                None,
            )

    def test_flash_tp4_moe_dual_stream_prequant_and_deferred_reduce(self):
        main_s = Stream("main", self.events)
        alt_s = Stream("alt", self.events)

        @contextmanager
        def stream_ctx(s):
            self.events.append(f"enter_{s.name}")
            try:
                yield
            finally:
                self.events.append(f"exit_{s.name}")

        moe_layer = _empty_module(self.flash_tp4.FlashTp4MoE)
        moe_layer.prefix = "layers.0.ffn"
        moe_layer.alt_stream = alt_s
        moe_layer.router_logits = lambda x: "logits"
        moe_layer.combine_outputs = Mock(return_value="combined_large")

        shared_out = Mock()
        shared_out.record_stream = lambda s: self.events.append(f"record_{s.name}")
        moe_layer.shared_experts = Mock(
            side_effect=lambda x, **kw: (
                self.events.append("shared_mxfp8" if "x_fp8" in kw else "shared_bf16")
                or shared_out
            )
        )

        method = self.flash_tp4.FlashCompactMxfp4MoEMethod.__new__(
            self.flash_tp4.FlashCompactMxfp4MoEMethod
        )
        reduce_spy = Mock(return_value="reduced_small")
        method.c16_reduce = reduce_spy
        method.c16_prequant = True
        captured_calls = []

        def fake_apply_compact(*args, **kwargs):
            self.events.append("routed_compact")
            captured_calls.append(kwargs)
            if kwargs.get("defer"):
                return ("grouped", "rowmap", "gw")
            return "routed_dense"

        method.apply_compact_tp4 = fake_apply_compact

        experts = NS(
            quant_method=method,
            activation=self.flash_tp4.ActivationType.Silu,
            apply_router_weight_on_input=False,
            _routing_logits=lambda x, l: l,
            _route=lambda x, l, may_place=True: ("w", "ids", True),
        )
        moe_layer.experts = experts

        with (
            patch("torch.cuda.current_stream", return_value=main_s),
            patch("torch.cuda.stream", stream_ctx),
            patch.object(
                self.flash_tp4, "pass_scheduled_tokens_gpu", side_effect=lambda n: n
            ),
            self.phase.decode_scope(True),
        ):
            # 48 tokens (>32, <=96): uses prequant + deferred reduce + stream fork/join.
            x48 = torch.zeros((48, 5120), dtype=torch.bfloat16)
            x48_fp8 = torch.zeros((48, 5120), dtype=torch.float8_e4m3fn)
            x48_scl = torch.ones((48, 160), dtype=torch.uint8)
            out48 = moe_layer.dual_stream_moe_forward(x48, x48_fp8, x48_scl)
            self.assertEqual(out48, "reduced_small")
            self.assertEqual(
                self.events,
                [
                    "alt waits main",
                    "c16_fork",
                    "enter_alt",
                    "shared_mxfp8",
                    "exit_alt",
                    "record_main",
                    "routed_compact",
                    "main waits alt",
                    "c16_join",
                ],
            )
            self.assertIsNotNone(captured_calls[-1]["prequant"])
            self.assertTrue(captured_calls[-1]["defer"])
            reduce_spy.assert_called_once_with("grouped", "rowmap", "gw", shared_out)

            # 24 tokens (<=32): deferred reduce without prequant.
            x24 = torch.zeros((24, 5120), dtype=torch.bfloat16)
            x24_fp8 = torch.zeros((24, 5120), dtype=torch.float8_e4m3fn)
            x24_scl = torch.ones((24, 160), dtype=torch.uint8)
            moe_layer.single_stream_moe_forward(x24, x24_fp8, x24_scl)
            self.assertIsNone(captured_calls[-1]["prequant"])
            self.assertTrue(captured_calls[-1]["defer"])

            # 128 tokens (>96): combine_outputs without deferred reduce.
            x128 = torch.zeros((128, 5120), dtype=torch.bfloat16)
            out128 = moe_layer.single_stream_moe_forward(x128)
            self.assertEqual(out128, "combined_large")
            self.assertFalse(captured_calls[-1]["defer"])

    def test_runtime_model_post_load_immutability_and_decode_scope(self):
        runtime_mod = self.flash_tp4.FlashRuntimeModel.__bases__[0]
        model = _empty_module(self.flash_tp4.FlashTp4RuntimeModel)
        model._atom_config = NS(compilation_config=NS(static_forward_context={}))

        blk = _empty_module(torch.nn.Module)
        blk.hc_ffn_fn_packed = torch.ones((1,))
        blk.hc_ffn_fuse_quant = False
        ffn = _empty_module(torch.nn.Module)
        ffn.prefix = "layers.0.ffn"
        ffn.takes_mxfp8_input = lambda: True
        qm = self.flash_tp4.FlashCompactMxfp4MoEMethod.__new__(
            self.flash_tp4.FlashCompactMxfp4MoEMethod
        )
        qm._compact_ready = True
        ffn.experts = NS(quant_method=qm)
        blk.ffn = ffn
        model.layers = torch.nn.ModuleList([blk])

        with patch.object(self.flash_tp4, "fuse_quant_supported", return_value=True):
            model.post_load()
        self.assertTrue(blk.hc_ffn_fuse_quant)
        self.assertIsNotNone(model.weight_reload_refusal())
        with self.assertRaisesRegex(RuntimeError, "immutable"):
            model.before_weight_write()

        # Decode scope activates only on unified non-prefill non-draft steps.
        seen_active = []
        with patch.object(
            runtime_mod,
            "forward",
            lambda self, ids, pos, embeds=None: seen_active.append(self.phase_active()),
        ):
            model.phase_active = self.phase.active
            for (
                is_prefill,
                is_draft,
                unified,
                peer,
                in_graph,
                expected_active,
                expected_prep,
            ) in (
                (False, False, True, False, True, True, True),
                (False, False, True, False, False, True, False),
                (False, False, False, False, True, False, False),
                (True, False, True, False, True, False, False),
                (False, True, True, False, True, False, False),
                (False, False, True, True, True, False, False),
            ):
                fc = NS(
                    in_hipgraph=in_graph,
                    context=NS(
                        is_prefill=is_prefill,
                        is_draft=is_draft,
                        running_tokens_are_unified=unified,
                        forward_mode=NS(sync=NS(any_rank_has_prefill=peer)),
                    ),
                )
                with patch.object(
                    self.flash_tp4, "get_forward_context", return_value=fc
                ):
                    model(
                        torch.zeros(2, dtype=torch.long),
                        torch.zeros(2, dtype=torch.long),
                    )
                self.assertEqual(seen_active[-1], expected_active)
                self.assertEqual(self.prepare_flags[-1], expected_prep)

    def test_compact_metadata_builder_passes_side_stream_collective_false(self):
        """CompactMetadataBuilder passes side_stream_collective=False without copying runner."""
        seen = {}

        def fake_super_init(self, runner, *, side_stream_collective=None):
            seen["runner"] = runner
            seen["side_stream_collective"] = side_stream_collective
            self.single_step_planned = False

        model = _empty_module(self.flash_tp4.FlashTp4RuntimeModel)
        runner = NS(model=model, config=NS(load_dummy=None))
        with (
            patch.dict("os.environ", {"ATOM_MONO_ENABLE": "0"}),
            patch.object(
                self.backend_mod.DeepseekV41MetadataBuilder, "__init__", fake_super_init
            ),
        ):
            self.flash_runner.CompactMetadataBuilder(runner)
        self.assertIs(seen["runner"], runner)
        self.assertIs(seen["side_stream_collective"], False)

    def test_tp4_attention_2d_flat_wo_b_projection(self):
        layer = _empty_module(self.flash_tp4.FlashTp4Attention)
        layer.heads, layer.head_dim, layer.groups, layer.o_rank = 16, 4, 2, 64
        layer._fuse_woa_quant = True
        layer.wo_a = NS(
            runs_bf16=False,
            weight=torch.empty((128, 32)),
            weight_scale=torch.empty((4, 1)),
        )
        y8 = torch.zeros((6, 2, 64), dtype=torch.float8_e4m3fn)
        y_scl = torch.ones((6, 4), dtype=torch.uint8).view(torch.float8_e8m0fnu)

        for flat in (True, False):
            layer._flat_wo_b = flat
            layer.wo_b = Mock(
                return_value=torch.zeros((6, 5120) if flat else (2, 3, 5120))
            )
            with patch.object(
                self.attention_mod,
                "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant",
                return_value=(y8, y_scl),
            ):
                out = layer._project_quantized_out(
                    torch.zeros((6, 2, 32), dtype=torch.float8_e4m3fn),
                    torch.ones((6, 2, 1), dtype=torch.float8_e8m0fnu),
                    (2, 3),
                    torch.bfloat16,
                )
            self.assertEqual(tuple(out.shape), (2, 3, 5120))
            arg_shape = tuple(layer.wo_b.call_args.args[0].shape)
            self.assertEqual(arg_shape, (6, 128) if flat else (2, 3, 128))

    def test_draft_rtk_derives_gate_shape_from_v4_moe(self):
        """Draft RTK checks (layer.n_routed_experts, layer.dim) derived from V4MoE."""
        draft_moe = _empty_module(self.flash_tp4.FlashTp4DraftMoE)
        draft_moe.n_routed_experts = 128
        draft_moe.dim = 5120
        draft_moe._use_comm_fused_dispatch = False
        draft_moe.routed_scaling_factor = 1.0
        draft_moe.gate = NS(
            weight=torch.zeros((128, 5120), dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros((128,), dtype=torch.float32),
        )
        draft_moe.experts = NS(
            top_k=3,
            renormalize=True,
            scoring_func="sqrtsoftplus",
            num_fused_shared_experts=0,
            _shared_in_expert=None,
            balance_router_logits=None,
            gathers_dp_rows=False,
            reduce_results=False,
            sp_mega_moe=None,
            moe_parallel_config=NS(pcp_merge=False, dp_logical_ratio=1),
        )
        fc = NS(
            context=NS(is_prefill=False),
            attn_metadata=NS(image_mask=None),
        )
        rtk_spy = Mock(return_value=("tw", "ti"))
        with (
            patch.object(self.flash_common, "get_forward_context", return_value=fc),
            patch.object(self.flash_common, "_text_only_step", return_value=True),
            patch.object(self.flash_common, "tbo_active", return_value=False),
            patch.object(self.flash_common, "preload_dspark_rtk_gfx1250", Mock()),
            patch.object(self.flash_common, "try_dspark_rtk_gfx1250", rtk_spy),
            patch.object(
                self.flash_common, "pass_scheduled_tokens_gpu", side_effect=lambda n: n
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            self.assertEqual(
                self.flash_common.try_draft_rtk_routes(
                    draft_moe, torch.zeros((12, 5120), dtype=torch.bfloat16)
                ),
                ("tw", "ti"),
            )
            draft_moe.n_routed_experts = 64
            self.assertIsNone(
                self.flash_common.try_draft_rtk_routes(
                    draft_moe, torch.zeros((12, 5120), dtype=torch.bfloat16)
                )
            )


if __name__ == "__main__":
    unittest.main()
