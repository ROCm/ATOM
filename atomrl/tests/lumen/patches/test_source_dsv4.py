# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Tests for DSV4 SOURCE patch registration."""

import importlib
import inspect
import runpy
import sys
import types
import typing
from pathlib import Path

import pytest

if "atomrl.lumen" not in sys.modules:
    _lumen = types.ModuleType("atomrl.lumen")
    _lumen.__path__ = [
        str(Path(__file__).resolve().parents[2].parent / "atomrl" / "lumen")
    ]
    sys.modules["atomrl.lumen"] = _lumen

from atomrl.lumen.patches import PatchPhase, PatchRegistry, list_patches
from atomrl.lumen.patches.source import dsv4


class TestDsv4SourcePatches:
    def setup_method(self):
        PatchRegistry.clear()
        importlib.reload(dsv4)

    EXPECTED: typing.ClassVar = {
        "dsv4_transformer_config",
        "moe_sqrtsoftplus",
        "dsv4_training_config",
        "moe_router_freeze",
        "dsv4_hash_routing",
        "skip_none_router_expert_bias",
        "dist_ckpt_skip_dsv4_norms",
        "shared_expert_clamp",
        "dsv4_transformer_block",
        "dsv4_transformer_layer",
        "dsv4_eav_specs",
        "tp_layers_condition_init",
    }

    def test_all_dsv4_source_patches_registered(self):
        names = {spec.name for spec in list_patches(PatchPhase.SOURCE, tags={"dsv4"})}
        assert self.EXPECTED <= names

    def test_hash_routing_depends_on_sqrtsoftplus(self):
        spec = PatchRegistry.get("dsv4_hash_routing")
        assert "moe_sqrtsoftplus" in spec.depends_on

    def test_transformer_config_fields_declared(self):
        spec = PatchRegistry.get("dsv4_transformer_config")
        assert "dsv4_mode" in spec.config_fields
        assert "dsv4_n_hash_layers" in spec.config_fields


_HASH_FILES = (
    "megatron/core/models/gpt/gpt_model.py",
    "megatron/core/transformer/transformer_block.py",
    "megatron/core/transformer/transformer_layer.py",
    "megatron/core/transformer/moe/moe_layer.py",
)
_ROUTER = "megatron/core/transformer/moe/router.py"
_MOE_UTILS = "megatron/core/transformer/moe/moe_utils.py"
_FRESH_ROUTER_CALL = """\
class TopKRouter(Router):
            scores, routing_map = topk_routing_with_score_function(
                fused=self.config.moe_router_fusion,
                router_replay=self.router_replay,
            )
"""
_OLD_ROUTER_CALL = """\
class TopKRouter(Router):
            scores, routing_map = topk_routing_with_score_function(
                fused=self.config.moe_router_fusion,
                router_replay=self.router_replay,
                tid2eid=self.tid2eid,
                input_ids=(
                    input_ids.reshape(-1)
                    if self.tid2eid is not None and input_ids is not None
                    else None
                ),
            )
"""
_FRESH_SCALING = "    if scaling_factor:\n        probs = probs * scaling_factor\n"
_OLD_SCALING = "    if scaling_factor and tid2eid is None:\n        probs = probs * scaling_factor\n"


def _apply_hash_routing(root: Path, router: str, moe_utils: str) -> tuple[str, str]:
    for relpath, content in [(p, "") for p in _HASH_FILES] + [
        (_ROUTER, router),
        (_MOE_UTILS, moe_utils),
    ]:
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(content)
    dsv4.patch_dsv4_hash_routing(str(root))
    return (root / _ROUTER).read_text(), (root / _MOE_UTILS).read_text()


@pytest.mark.parametrize(
    ("router", "moe_utils"),
    [(_FRESH_ROUTER_CALL, _FRESH_SCALING), (_OLD_ROUTER_CALL, _OLD_SCALING)],
    ids=["fresh", "patched-by-earlier-version"],
)
def test_hash_routing_flattens_input_ids_sequence_major_and_scales(
    tmp_path, router, moe_utils
):
    router_out, moe_utils_out = _apply_hash_routing(tmp_path, router, moe_utils)
    # Hidden states reach the router flattened from [s, b, h]; input_ids is [b, s].
    assert "input_ids.transpose(0, 1).reshape(-1)" in router_out
    assert "input_ids.reshape(-1)" not in router_out
    assert moe_utils_out == _FRESH_SCALING
    assert not dsv4.patch_dsv4_hash_routing(str(tmp_path))


def test_block_recompute_passes_ids_to_uncheckpointed_hash_layers(tmp_path):
    _apply_hash_routing(tmp_path, _FRESH_ROUTER_CALL, _FRESH_SCALING)
    block = tmp_path / "megatron/core/transformer/transformer_block.py"
    block.write_text("""
class Block:
    def forward(self, custom, padding_mask, input_ids):
        hidden_states = attention_mask = context = context_mask = rotary_pos_emb = None
        if self.recompute_method == 'block':
            for layer_idx in range(3):
                if layer_idx < 1:
                    continue
                else:
                    hidden_states, context = custom(layer_idx, layer_idx + 1)(
                        hidden_states, attention_mask, context, context_mask, rotary_pos_emb
                    )
""")
    assert dsv4.patch_dsv4_hash_routing(str(tmp_path))
    assert not dsv4.patch_dsv4_hash_routing(str(tmp_path))
    namespace = runpy.run_path(str(block))
    calls = []

    def custom(start, end):
        def forward(*args, padding_mask=None, input_ids=None):
            calls.append((start, end, padding_mask, input_ids))
            return None, None

        return forward

    model = namespace["Block"]()
    model.recompute_method = "block"
    mask, ids = object(), object()
    model.forward(custom, mask, ids)
    assert calls == [(1, 2, mask, ids), (2, 3, mask, ids)]


def _patched_topk_routing():
    pytest.importorskip("torch")
    moe_utils = pytest.importorskip("megatron.core.transformer.moe.moe_utils")
    route = getattr(moe_utils, "topk_routing_with_score_function", None)
    if route is None:
        pytest.skip("moe_utils is replaced by a stub module")
    if "tid2eid" not in inspect.signature(route).parameters:
        pytest.skip(
            "Megatron tree on the path does not carry the DSV4 hash-routing patch"
        )
    return route


def test_hash_layer_probs_are_normalized_and_scaled():
    """Hash routing: probs = sqrtsoftplus at tid2eid[ids], normalized, * scaling factor."""
    route = _patched_topk_routing()
    import torch

    num_experts, topk, scaling = 16, 6, 1.5
    gen = torch.Generator().manual_seed(0)
    tid2eid = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:topk] for _ in range(50)]
    ).int()
    input_ids = torch.randint(0, 50, (12,), generator=gen)
    logits = torch.randn(12, num_experts, generator=gen)
    probs, routing_map = route(
        logits,
        topk,
        scaling_factor=scaling,
        score_function="sqrtsoftplus",
        expert_bias=torch.randn(num_experts, generator=gen),
        tid2eid=tid2eid,
        input_ids=input_ids,
    )

    index = tid2eid[input_ids].long()
    scores = torch.nn.functional.softplus(logits).sqrt().gather(1, index)
    expected = torch.zeros_like(logits).scatter(
        1, index, scores / (scores.sum(-1, keepdim=True) + 1e-20) * scaling
    )
    torch.testing.assert_close(probs, expected, rtol=0, atol=0)
    assert torch.equal(routing_map, expected > 0)


# Megatron-LM fb455244's topk_routing_with_score_function: the lines the DSV4
# patches anchor on and the softmax/sigmoid paths they extend, verbatim; the
# docstring, input assert, fused, use_pre_softmax, group-limited top-k and
# deterministic paths left out.
_MOE_UTILS_ROUTING = """\
from typing import Optional, Tuple

import torch


def topk_routing_with_score_function(
    logits: torch.Tensor,
    topk: int,
    use_pre_softmax: bool = False,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    score_function: str = "softmax",
    expert_bias: Optional[torch.Tensor] = None,
    fused: bool = False,
    router_replay: Optional['RouterReplay'] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    def _compute_topk(scores, topk, num_groups=None, group_topk=None):
        return torch.topk(scores, k=topk, dim=1)

    def compute_topk(scores, topk, num_groups=None, group_topk=None):
        # Default behavior if no replay is active

        if router_replay is None:
            return _compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
        else:
            return router_replay.get_replay_topk(
                scores, topk, num_groups, group_topk, _compute_topk
            )

    if score_function == "softmax":
        scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).type_as(logits)
    elif score_function == "sigmoid":
        scores = torch.sigmoid(logits.float()).type_as(logits)
        if expert_bias is not None:
            scores_for_routing = scores + expert_bias
            _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
            scores = torch.gather(scores, dim=1, index=top_indices).type_as(logits)
        else:
            scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    else:
        raise ValueError(f"Invalid score_function: {score_function}")

    if scaling_factor:
        probs = probs * scaling_factor

    routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
    routing_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
    return routing_probs, routing_map
"""


def test_hash_layers_ignore_replayed_routes(tmp_path):
    """R3 replays the rollout's experts on top-k layers; hash layers keep the tid2eid lookup."""
    torch = pytest.importorskip("torch")
    config = tmp_path / "megatron/core/transformer/transformer_config.py"
    config.parent.mkdir(parents=True)
    config.write_text("")
    moe_utils = tmp_path / _MOE_UTILS
    moe_utils.parent.mkdir(parents=True)
    moe_utils.write_text(_MOE_UTILS_ROUTING)
    assert dsv4.patch_moe_sqrtsoftplus(str(tmp_path))
    _apply_hash_routing(tmp_path, _FRESH_ROUTER_CALL, moe_utils.read_text())
    route = runpy.run_path(str(moe_utils))["topk_routing_with_score_function"]

    num_experts, topk, tokens = 16, 6, 12
    gen = torch.Generator().manual_seed(0)
    tid2eid = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:topk] for _ in range(50)]
    ).int()
    input_ids = torch.randint(0, 50, (tokens,), generator=gen)
    logits = torch.randn(tokens, num_experts, generator=gen)
    replayed = torch.arange(topk).expand(tokens, topk)

    class Replay:
        """Megatron's RouterReplay in REPLAY_FORWARD: the recorded experts."""

        def get_replay_topk(self, scores, topk, num_groups, group_topk, compute):
            return scores.gather(1, replayed), replayed

    kwargs = {
        "scaling_factor": 1.5,
        "score_function": "sqrtsoftplus",
        "expert_bias": torch.randn(num_experts, generator=gen),
        "router_replay": Replay(),
    }
    _, hash_map = route(logits, topk, tid2eid=tid2eid, input_ids=input_ids, **kwargs)
    _, topk_map = route(logits, topk, **kwargs)

    looked_up = torch.zeros_like(hash_map).scatter(1, tid2eid[input_ids].long(), True)
    replay_map = torch.zeros_like(topk_map).scatter(1, replayed, True)
    assert not torch.equal(looked_up, replay_map)
    assert torch.equal(hash_map, looked_up)
    assert torch.equal(topk_map, replay_map)
