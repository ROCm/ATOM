# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Behavioral compatibility checks for the MILES DSV4 Megatron training flow.

The fake quant call sites follow ATOM's FP8 rollout. The assertions inspect
AtomRL/Lumen source behavior; they do not copy MILES implementation code.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).parents[3]
SOURCE_ROOT = REPO_ROOT.parent / "atomrl" / "lumen"
ATTENTION = SOURCE_ROOT / "models/dsv4/megatron/deepseek_v4.py"
COMPRESSOR = SOURCE_ROOT / "models/dsv4/ops/compressor.py"
INDEXER = SOURCE_ROOT / "models/dsv4/megatron/v4_indexer.py"
FAKE_QUANT = SOURCE_ROOT / "ops/dsv4/fp8_fake_quant.py"
HYPER_CONNECTION = SOURCE_ROOT / "models/dsv4/ops/hyper_connection.py"


def _guarded_calls(path: Path, func: str) -> list[tuple[ast.Call, ast.stmt | None]]:
    """``(call, next statement)`` for every ``if self.use_fp8_qat: x = <func>(...)`` block."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        for field in ("body", "orelse"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for i, stmt in enumerate(stmts):
                if not (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Attribute)
                    and stmt.test.attr == "use_fp8_qat"
                ):
                    continue
                (assign,) = stmt.body
                assert isinstance(assign, ast.Assign) and isinstance(
                    assign.value, ast.Call
                )
                if _name(assign.value) == func:
                    found.append(
                        (assign.value, stmts[i + 1] if i + 1 < len(stmts) else None)
                    )
    return found


def _name(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) else call.func.attr


def _assert_rounded_then_rotated(path: Path) -> ast.Call:
    ((call, nxt),) = _guarded_calls(path, "fake_quant_per_vector")
    assert isinstance(nxt, ast.Assign) and _name(nxt.value) == "rotate_activation"
    assert ast.unparse(nxt.value.args[0]) == ast.unparse(call.args[0])
    return call


def test_fake_quant_follows_the_fp8_linears():
    for path in (ATTENTION, COMPRESSOR, INDEXER):
        source = path.read_text(encoding="utf-8")
        assert "config.fp8" not in source
        assert "fp8_simulate_qat" not in source
        assert (
            'self.use_fp8_qat = getattr(config, "lumen_dsv4_linear_fp8", False)'
            in source
        )


def _keywords(call: ast.Call) -> dict[str, str]:
    return {k.arg: ast.unparse(k.value) for k in call.keywords}


def test_fake_quant_call_sites_follow_atom():
    attention = ATTENTION.read_text(encoding="utf-8")
    (q_call, _), (kv_call, _) = _guarded_calls(ATTENTION, "fake_quant_kv_latent")
    for call in (q_call, kv_call):
        assert not call.keywords and len(call.args) == 2
    # After the query RoPE: only its NoPE channels are rounded.
    assert ast.unparse(q_call.args[0]) == "q"
    assert attention.index(
        "apply_rotary_emb(q[..., -rd:], freqs_cis)"
    ) < attention.index(ast.unparse(q_call))

    ((o_call, _),) = _guarded_calls(ATTENTION, "fake_quant_groups")
    ((wo_a_call, nxt),) = _guarded_calls(ATTENTION, "fake_quant_weight_blockwise")
    assert ast.unparse(o_call.args[0]) == "o" and not o_call.keywords
    assert (
        attention.index("apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)")
        < attention.index(ast.unparse(o_call))
        < attention.index('torch.einsum("bsgd,grd->bsgr", o, wo_a)')
    )
    assert ast.unparse(wo_a_call.args[0]) == "wo_a" and not wo_a_call.keywords
    assert "view(self.n_local_groups, self.o_lora_rank, -1)" in ast.unparse(nxt)

    ((compressed_kv_call, _),) = _guarded_calls(COMPRESSOR, "fake_quant_kv_latent")
    assert ast.unparse(compressed_kv_call.args[1]) == "self.rope_head_dim"
    assert _keywords(compressed_kv_call) == {
        "amax_floor": "None",
        "flush_negative": "True",
    }

    # Indexer queries and compressed indexer keys are rounded before the Hadamard rotation.
    query_call = _assert_rounded_then_rotated(INDEXER)
    assert _keywords(query_call) == {"pow2_scale": "False"}
    key_call = _assert_rounded_then_rotated(COMPRESSOR)
    assert _keywords(key_call) == {
        "amax_floor": "INDEXER_KEY_AMAX_FLOOR",
        "flush_negative": "True",
    }

    sources = "".join(
        path.read_text(encoding="utf-8")
        for path in (ATTENTION, COMPRESSOR, INDEXER, FAKE_QUANT)
    )
    assert "fp4" not in sources


def test_dsv4_learned_biases_start_from_finite_identity_semantics():
    compressor_source = COMPRESSOR.read_text(encoding="utf-8")
    attention_source = ATTENTION.read_text(encoding="utf-8")
    hc_source = HYPER_CONNECTION.read_text(encoding="utf-8")

    compact_compressor = "".join(compressor_source.split())
    compact_attention = "".join(attention_source.split())
    compact_hc = "".join(hc_source.split())
    assert "self.ape=nn.Parameter(torch.zeros(" in compact_compressor
    assert "self.attn_sink=nn.Parameter(torch.zeros(" in compact_attention
    assert "self.hc_head_fn=torch.nn.Parameter(torch.zeros(" in compact_hc
    assert "self.hc_head_base=torch.nn.Parameter(torch.zeros(" in compact_hc
    assert "self.hc_head_scale=torch.nn.Parameter(torch.zeros(" in compact_hc
