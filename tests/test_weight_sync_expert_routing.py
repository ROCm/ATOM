# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""How an expert weight reaches the fused buffers, and what happens if it
doesn't reach them the same way twice.

Two properties, both about the relayout. `weight_loader` writes plain
row-major bytes over buffers the kernel reads through aiter's per-expert
permutation, so every route into those buffers owes the same three things:
refuse the combinations the path does not implement, write, and register the
slices it wrote so the layout is re-established once at the end.

A route that skips the registration is silent -- the sync still reports
`updated=N` -- and so is a sync that registers a slice, shuffles it, and then
leaves the registration behind for the next sync to shuffle again. Per
`_finalize_expert_weight_sync`'s own docstring: shuffling an already-shuffled
slice does not undo the first shuffle, it produces a third layout. A sync
that fails part way through that relayout reaches aiter:
`gpu.test_weight_sync_expert_routing`.
"""

import pytest
import torch
from weight_sync_expert_routing_helpers import (
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    moe_model,
    updater_of,
)

from atom.model_engine.collective_rpc import WeightReloadRefused

# ── the route a trainer takes when it mirrors ATOM's own state dict ────────


def test_an_atom_named_expert_buffer_is_not_a_plain_parameter(monkeypatch):
    """`w13_weight` is a real parameter of the FusedMoE, so it resolves in
    `_get_param_to_module_mapping` and never reaches `_apply_unmatched_weight`.

    Down the plain dispatch it is a row-major `copy_` into a buffer the kernel
    reads through the expert permutation, with nothing registered for relayout
    and `updated` counting it as a success.
    """
    model, experts = moe_model()
    updater = updater_of(model)
    routed = []
    monkeypatch.setattr(
        type(updater),
        "_apply_named_expert_buffer",
        lambda self, *a: routed.append(a[0]),
        raising=True,
    )

    assert "mlp.experts.w13_weight" in updater._get_param_to_module_mapping()
    assert (
        updater.update_weights(
            [("mlp.experts.w13_weight", torch.ones_like(experts.w13_weight))]
        )
        == 1
    )

    assert routed == ["mlp.experts.w13_weight"]


@pytest.mark.parametrize("param_name", ["w13_weight", "w2_weight"])
def test_a_named_expert_buffer_registers_every_slice(param_name):
    """One tensor covers every expert, so every slice of the buffer is new and
    all of them need the layout re-established."""
    model, experts = moe_model()
    updater = updater_of(model)
    param = getattr(experts, param_name)
    incoming = torch.full_like(param, 3.0)

    updater._apply_named_expert_buffer(
        f"mlp.experts.{param_name}", param_name, experts, param, incoming
    )

    assert param.eq(3.0).all(), "the write did not land"
    pending = updater._expert_relayout_pending
    assert list(pending) == [(experts, param_name)]
    arrived = pending[(experts, param_name)]
    assert sorted(arrived) == list(range(EXPERTS))
    expected = {"w1", "w3"} if param_name == "w13_weight" else {"w2"}
    assert all(shards == expected for shards in arrived.values())


def test_a_partial_named_expert_buffer_is_refused():
    """Re-establishing the layout works on whole expert slices, so a write
    that covers part of one cannot be relaid out."""
    model, experts = moe_model()
    updater = updater_of(model)

    with pytest.raises(NotImplementedError, match="fused expert buffer"):
        updater._apply_named_expert_buffer(
            "mlp.experts.w13_weight",
            "w13_weight",
            experts,
            experts.w13_weight,
            torch.zeros(EXPERTS, INTERMEDIATE, HIDDEN, dtype=torch.bfloat16),
        )

    assert not updater._expert_relayout_pending


@pytest.mark.parametrize(
    ("layer", "reason"),
    [
        ({"dtype": torch.float8_e4m3fnuz}, "full-precision write cannot produce"),
        (
            {
                "expert_map": torch.zeros(EXPERTS, dtype=torch.int32),
                "num_redundant_experts": 2,
            },
            "redundant expert",
        ),
    ],
    ids=["quantized", "expert-parallel-redundant"],
)
def test_a_named_expert_buffer_is_refused_before_it_is_written(layer, reason):
    """The plain dispatch would have written it and reported updated=1."""
    model, experts = moe_model(**layer)
    updater = updater_of(model)
    before = experts.w13_weight.detach().clone()

    with pytest.raises(WeightReloadRefused, match=reason):
        updater.update_weights(
            [("mlp.experts.w13_weight", torch.ones_like(experts.w13_weight))]
        )
    assert experts.w13_weight.view(torch.uint8).equal(before.view(torch.uint8))


# ── the wrappers ModelRunner rebinds onto self.model ──────────────────────


def _tbo_wrapped(model):
    """The real `UBatchWrapper`. It needs no device to construct, so nothing
    here has to stand in for it and get its shape wrong."""
    from atom.utils.tbo.ubatch_wrapper import UBatchWrapper

    return UBatchWrapper(model)


def _compiled(model):
    """What compilation level 1 rebinds. `torch.compile` compiles nothing until
    the module is called; this is only its `OptimizedModule` shell."""
    return torch.compile(model, backend="eager")


@pytest.mark.parametrize("wrap", [_tbo_wrapped, _compiled], ids=["tbo", "compiled"])
def test_a_wrapper_does_not_move_the_names_the_trainer_sends(wrap):
    """Both hold the model as a CHILD, so `named_modules()` on the wrapper
    prefixes every parameter with the wrapper's own attribute name -- `model.`
    or `_orig_mod.` -- and then nothing the trainer sends matches anything."""
    model, experts = moe_model()
    updater = updater_of(model)
    updater.model = wrap(model)

    mapping = updater._get_param_to_module_mapping()

    assert "mlp.experts.w13_weight" in mapping
    assert mapping["mlp.experts.w13_weight"][0] is experts


@pytest.mark.parametrize("wrap", [_tbo_wrapped, _compiled], ids=["tbo", "compiled"])
def test_the_mappings_reached_by_attribute_are_unaffected(wrap):
    """These two are plain attribute lookups, and BOTH wrappers forward those to
    what they wrap (`UBatchWrapper.__getattr__`, `OptimizedModule.__getattr__`),
    so they were never the broken half. Pinned because asking the unwrapped
    model instead must not be a change: one module answering all four lookups is
    the point, not a repair."""
    model, _ = moe_model()
    model.get_expert_mapping = lambda: [("experts.w13_weight", "gate_proj", 0, "w1")]
    model.packed_modules_mapping = {"gate_proj": ("gate_up_proj", 0)}
    updater = updater_of(model)
    updater.model = wrap(model)

    assert updater._get_expert_params_mapping() == [
        ("gate_proj", "experts.w13_weight", 0, "w1")
    ]
    assert updater._get_packed_modules_mapping() == {"gate_proj": ("gate_up_proj", 0)}


def test_a_sync_that_matched_nothing_says_so_above_debug(caplog):
    """What the wrapper bug looked like from outside: `updated=0, skipped=N` on
    an info line, indistinguishable from a bucket that legitimately held
    nothing. The next name convention nobody has thought of gets this."""
    model, _ = moe_model()
    updater = updater_of(model)

    with caplog.at_level("WARNING", logger="atom"):
        updated = updater.update_weights([("nobody.knows.this", torch.zeros(2))])

    assert updated == 0
    assert "matched NOTHING" in caplog.text


def test_a_rebind_after_the_first_lookup_rebuilds_the_mapping():
    """The caches were `hasattr`-keyed: nothing invalidates that, and there is
    no hook here to invalidate it from. Keyed on the model they were built from,
    they rebuild themselves when that changes."""
    model, experts = moe_model()
    other_model, other_experts = moe_model()
    updater = updater_of(model)

    first = updater._get_param_to_module_mapping()
    assert first["mlp.experts.w13_weight"][0] is experts

    updater.model = other_model
    second = updater._get_param_to_module_mapping()

    assert second["mlp.experts.w13_weight"][0] is other_experts


# ── a sync with nothing to relay out ──────────────────────────────────────


def test_finalize_is_a_no_op_with_nothing_pending():
    """And does not import aiter to find that out, which is why the rest of
    this file's expert-routing tests run on a CPU box."""
    model, _ = moe_model()
    updater = updater_of(model)

    updater._finalize_expert_weight_sync()

    assert not updater._expert_relayout_pending


def test_the_updater_needs_no_expert_mapping_for_this_route():
    """`get_expert_mapping` is how a *checkpoint*-named expert is resolved; a
    buffer sent under ATOM's own name never consults it."""
    model, experts = moe_model()
    assert not hasattr(model, "get_expert_mapping")
    updater = updater_of(model)

    updater._apply_named_expert_buffer(
        "mlp.experts.w2_weight",
        "w2_weight",
        experts,
        experts.w2_weight,
        torch.full_like(experts.w2_weight, 5.0),
    )

    assert experts.w2_weight.eq(5.0).all()
