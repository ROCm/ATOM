# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MoRI v2 MegaMoE glue, without a GPU or aiter: MegaMoE, aiter's recipe
types, the cco communicators and triton_mega_moe are stand-ins, so what is
checked is ATOM's side -- the Triton-experts branch, how layers share one
MegaMoE, and the teardown order."""

import enum
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from aiter_stub import importable, stubbed_aiter

_FAKE_TRITON = () if importable("triton") else ("triton", "triton.language")
with stubbed_aiter("aiter.ops.flydsl.moe_common", "aiter.fused_moe", *_FAKE_TRITON):
    from atom.model_ops.fused_moe import mori_v2_prepare_finalize as mv2

TOKENS, TOPK, EPR, WORLD, MAX_TOKENS = 4, 2, 3, 4, 16
ARENA_BYTES = 3 << 20


class DispatchKind(str, enum.Enum):
    COMPACT = "compact"
    MORI = "mori"


class CombineKind(str, enum.Enum):
    FUSED_SCATTER = "fused_scatter"
    MORI = "mori"


@dataclass(frozen=True)
class Compute:
    activation: str
    gate_mode: str
    quant_type: str
    hidden_pad: int
    intermediate_pad: int
    swiglu_limit: float


@dataclass(frozen=True)
class Recipe:
    dispatch: DispatchKind
    combine: CombineKind
    dispatch_wire: str
    combine_wires: tuple
    compute: Compute


@dataclass(frozen=True)
class Geometry:
    rank: int
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    max_tokens_per_rank: int


API = SimpleNamespace(
    Recipe=Recipe,
    Compute=Compute,
    Geometry=Geometry,
    DispatchKind=DispatchKind,
    CombineKind=CombineKind,
)


class Log(list):
    def call(self, name, error=None):
        def run():
            self.append(name)
            if error is not None:
                raise error

        return run


class DevComm:
    def __init__(self, name, log):
        self.per_rank_size = ARENA_BYTES
        self.close = log.call(f"{name}.dev_comm.close")


class Comm:
    def __init__(self, name, log):
        self.name, self.log = name, log
        self.dev_comms = []
        self.barrier = lambda: None
        self.destroy = log.call(f"{name}.destroy")

    def create_dev_comm(self):
        self.dev_comms.append(DevComm(self.name, self.log))
        return self.dev_comms[-1]


class Mega:
    built: ClassVar[list] = []

    @classmethod
    def required_vmm_bytes(cls, recipe, geometry):
        return ARENA_BYTES

    @classmethod
    def from_recipe(cls, recipe, geometry, communicator, situ_beta, situ_linear_beta):
        mega = cls()
        mega.recipe, mega.geometry, mega.communicator = recipe, geometry, communicator
        mega.close = communicator.log.call(f"mega{len(cls.built)}.close")
        cls.built.append(mega)
        return mega


class Manager:
    def __init__(self, log):
        self.comm = Comm("manager_comm", log)
        self.sizes = []

    def get_or_create_cco_communicator(self, per_rank_vmm):
        self.sizes.append(per_rank_vmm)
        return self.comm


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    log = Log()
    own = []
    gathered = []

    # mori's Communicator; _init_cco_comm itself is the production one.
    def init(ep_size, ep_rank, uid, per_rank_vmm):
        own.append(Comm(f"own_comm{len(own)}", log))
        return own[-1]

    def gather(value):
        gathered.append(value)
        return [value] * WORLD

    monkeypatch.setattr(
        mv2, "Communicator", SimpleNamespace(get_unique_id=lambda: "uid", init=init)
    )
    monkeypatch.setattr(mv2, "_broadcast_from_ep_group", lambda value, src: value)
    monkeypatch.setattr(mv2, "_import_mega_recipe", lambda: API)
    monkeypatch.setattr(mv2, "_import_mega", lambda: Mega)
    monkeypatch.setattr(mv2, "_gather_from_ep_group", gather)
    monkeypatch.setattr(mv2, "_MEGA_TRANSPORTS", {})
    monkeypatch.setattr(mv2, "_OWN_COMMUNICATORS", [])
    monkeypatch.setattr(mv2, "_BORROWED_COMMUNICATOR", None)
    monkeypatch.setattr(mv2, "_SETTINGS_AGREED", False)
    monkeypatch.setattr(Mega, "built", [])
    return SimpleNamespace(log=log, own=own, gathered=gathered, manager=Manager(log))


def _build(
    state, max_tokens=MAX_TOKENS, situ_beta=None, activation="silu", combine_wire="fp4"
):
    return mv2.init_mega_transport(
        ep_rank=0,
        ep_size=WORLD,
        ep_src_global_rank=0,
        hidden_dim=64,
        max_num_inp_token_per_rank=max_tokens,
        num_experts=EPR * WORLD,
        num_experts_per_token=TOPK,
        inter_dim=32,
        activation=activation,
        gate_mode="interleave",
        quant_type="per_1x32",
        hidden_pad=0,
        intermediate_pad=0,
        swiglu_limit=0.0,
        situ_beta=situ_beta,
        combine_wire=combine_wire,
        all2all_manager=state.manager,
    )


def test_layers_share_one_megamoe_on_the_borrowed_communicator(fresh_state):
    beta = torch.tensor([1.5])
    first = _build(fresh_state, situ_beta=beta)
    # Every later layer: an equal recipe and geometry, its own beta tensor.
    assert _build(fresh_state, situ_beta=beta.clone()) is first
    assert Mega.built == [first]
    assert first.communicator is fresh_state.manager.comm
    assert fresh_state.manager.sizes == [ARENA_BYTES + mv2._CCO_DEVCOMM_BYTES]
    assert first.recipe.combine_wires == ("bf16", "fp4")
    assert first._atom_dev_comm is fresh_state.manager.comm.dev_comms[0]
    assert first._atom_per_rank_size == ARENA_BYTES
    assert not fresh_state.own


def test_the_default_wire_builds_bf16_once(fresh_state):
    assert _build(fresh_state, combine_wire="bf16").recipe.combine_wires == ("bf16",)


@pytest.mark.parametrize("other", [torch.tensor([2.5]), None])
def test_a_layer_with_other_situ_betas_is_refused(fresh_state, other):
    _build(fresh_state, situ_beta=torch.tensor([1.5]))
    with pytest.raises(ValueError, match="situ_beta"):
        _build(fresh_state, situ_beta=other)


def test_a_second_shape_gets_its_own_communicator(fresh_state):
    first = _build(fresh_state)
    second = _build(fresh_state, max_tokens=2 * MAX_TOKENS)
    assert first.communicator is fresh_state.manager.comm
    assert second.communicator is fresh_state.own[0]
    assert mv2._OWN_COMMUNICATORS == fresh_state.own
    assert len(fresh_state.manager.sizes) == 1


def test_megamoes_of_equal_size_never_share_a_communicator(fresh_state):
    # Different recipes, the same arena size: each is sized for one arena.
    first = _build(fresh_state)
    second = _build(fresh_state, activation="gelu")
    third = _build(fresh_state, activation="relu")
    assert first.communicator is fresh_state.manager.comm
    assert second.communicator is not third.communicator
    assert mv2._OWN_COMMUNICATORS == fresh_state.own
    assert fresh_state.own == [second.communicator, third.communicator]


def test_ranks_with_different_settings_are_refused(fresh_state, monkeypatch):
    monkeypatch.setattr(
        mv2, "_gather_from_ep_group", lambda value: [value, ("other",) + value[1:]]
    )
    with pytest.raises(RuntimeError, match="same on every EP rank"):
        _build(fresh_state)
    assert not Mega.built and not fresh_state.manager.sizes


def test_settings_are_agreed_before_aiter_checks_the_recipe(fresh_state, monkeypatch):
    # A rank whose gate mode aiter refuses must not leave the others waiting.
    def refuse(**fields):
        raise ValueError("gate_mode")

    monkeypatch.setattr(
        mv2, "_import_mega_recipe", lambda: SimpleNamespace(Compute=refuse)
    )
    with pytest.raises(ValueError, match="gate_mode"):
        _build(fresh_state)
    assert len(fresh_state.gathered) == 1
    assert fresh_state.gathered[0][-1] == "interleave"


def test_teardown_order_survives_a_failing_close(fresh_state):
    _build(fresh_state)
    _build(fresh_state, max_tokens=2 * MAX_TOKENS)
    newest = Mega.built[1]
    newest.close = fresh_state.log.call("mega1.close", RuntimeError("close failed"))

    with pytest.raises(RuntimeError, match="close failed"):
        mv2.close_mega_transports()
    # Newest first, each MegaMoE before its DevComm, all of them before the
    # communicators ATOM created; the borrowed one is the manager's to destroy.
    assert fresh_state.log == [
        "mega1.close",
        "own_comm0.dev_comm.close",
        "mega0.close",
        "manager_comm.dev_comm.close",
        "own_comm0.destroy",
    ]
    assert not mv2._MEGA_TRANSPORTS and not mv2._OWN_COMMUNICATORS
    assert mv2._BORROWED_COMMUNICATOR is None


def _mega(dispatch=DispatchKind.MORI, combine=CombineKind.FUSED_SCATTER):
    recipe = SimpleNamespace(dispatch=dispatch, combine=combine)
    return SimpleNamespace(recipe=recipe, max_tokens_per_rank=MAX_TOKENS)


def _forward(monkeypatch, mega, context, **shared):
    calls, _ = _forward_with_output(monkeypatch, mega, context, **shared)
    return calls


def _forward_with_output(monkeypatch, mega, context, **shared):
    calls = []

    def triton_mega_moe(*args, **kwargs):
        calls.append(kwargs)
        return args[1]

    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.fused_moe_triton",
        SimpleNamespace(triton_mega_moe=triton_mega_moe),
    )
    monkeypatch.setattr(
        mv2, "get_forward_context", lambda: SimpleNamespace(context=context)
    )
    monkeypatch.setattr(mv2, "get_dp_group", lambda: SimpleNamespace(world_size=2))
    prepare_finalize = SimpleNamespace(mega=mega, num_dispatchers=lambda: WORLD)
    kernel = mv2.MoriV2ModularKernel(prepare_finalize)
    experts = {
        name: torch.zeros(1)
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_scale",
            "w2_scale",
            "w13_swizzle_layout",
            "w2_swizzle_layout",
        )
    }
    out = kernel.forward(
        torch.zeros(TOKENS, 8),
        torch.zeros(EPR, 8, 8),
        torch.zeros(EPR, 8, 8),
        torch.zeros(TOKENS, TOPK),
        torch.zeros(TOKENS, TOPK, dtype=torch.int32),
        moe_extra_args={"triton_experts": experts},
        **shared,
    )
    return calls, out


def test_decode_step_reaches_triton_mega_moe(monkeypatch):
    context = SimpleNamespace(
        running_tokens_across_dp=[3, 5, 2, 4],
        running_tokens=4,
        is_prefill=False,
        running_tokens_are_unified=True,
    )
    (call,) = _forward(monkeypatch, _mega(), context)
    # What the group sent, below the arena's WORLD * MAX_TOKENS rows.
    assert call["recv_token_bound"] == 14
    assert call["m_eff"] == 4 * 2
    assert call["n_local_experts"] == EPR


def test_a_group_filling_the_arena_takes_no_bound(monkeypatch):
    context = SimpleNamespace(
        running_tokens_across_dp=[MAX_TOKENS] * WORLD,
        running_tokens=MAX_TOKENS,
        is_prefill=False,
        running_tokens_are_unified=True,
    )
    (call,) = _forward(monkeypatch, _mega(), context)
    # The group's rows reach the WORLD * MAX_TOKENS arena: no bound to pass.
    assert call["recv_token_bound"] is None


def test_no_context_keeps_the_full_arena(monkeypatch):
    (call,) = _forward(monkeypatch, _mega(), None)
    assert call["recv_token_bound"] is None and call["m_eff"] is None


@pytest.mark.parametrize(
    "dispatch,combine,message",
    [
        (DispatchKind.COMPACT, CombineKind.FUSED_SCATTER, "ATOM_MEGA_STAGE1_FUSED=0"),
        (DispatchKind.MORI, CombineKind.MORI, "ATOM_MEGA_STAGE2_FUSED=1"),
    ],
)
def test_unsupported_pairings_are_refused(monkeypatch, dispatch, combine, message):
    with pytest.raises(RuntimeError, match=message):
        _forward(monkeypatch, _mega(dispatch, combine), None)


def _stream_waits(monkeypatch):
    waited = []
    monkeypatch.setattr(
        mv2.torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(wait_event=waited.append),
    )
    return waited


def test_triton_experts_add_the_shared_output_after_their_combine(monkeypatch):
    waited = _stream_waits(monkeypatch)
    shared = torch.full((TOKENS, 8), 2.0)
    ready = object()
    _, out = _forward_with_output(
        monkeypatch, _mega(), None, shared_add=shared, shared_ready=ready
    )
    # The stand-in triton_mega_moe returns the (zero) hidden states.
    torch.testing.assert_close(out, shared, rtol=0, atol=0)
    assert waited == [ready]


def test_megamoe_is_handed_the_shared_output(monkeypatch):
    waited = _stream_waits(monkeypatch)
    calls = []

    class CallableMega(SimpleNamespace):
        def __call__(self, *args, **kwargs):
            calls.append(kwargs)
            return args[0]

    mega = CallableMega(**vars(_mega()))
    monkeypatch.setattr(
        mv2.MoriV2ModularKernel, "_assert_recipe_matches", lambda *_args: None
    )
    monkeypatch.setattr(
        mv2, "get_forward_context", lambda: SimpleNamespace(context=None)
    )
    prepare_finalize = SimpleNamespace(
        mega=mega, num_dispatchers=lambda: WORLD, combine_wire_for_step=lambda: "bf16"
    )
    kernel = mv2.MoriV2ModularKernel(prepare_finalize)
    shared, ready = torch.ones(TOKENS, 8), object()
    for kwargs in ({}, {"shared_add": shared, "shared_ready": ready}):
        kernel.forward(
            torch.zeros(TOKENS, 8),
            torch.zeros(EPR, 8, 8),
            torch.zeros(EPR, 8, 8),
            torch.zeros(TOKENS, TOPK),
            torch.zeros(TOKENS, TOPK, dtype=torch.int32),
            **kwargs,
        )
    # Always passed: MegaMoE adds it in its combine and waits on the event.
    assert calls[0]["shared_add"] is None and calls[0]["shared_ready"] is None
    assert calls[1]["shared_add"] is shared and calls[1]["shared_ready"] is ready
    assert waited == []


def _kernel_with_tile(recorded, max_tokens_per_rank=MAX_TOKENS):
    mega = _mega()
    mega.max_tokens_per_rank = max_tokens_per_rank
    mega.m_tile = lambda recv_token_bound: recorded.append(recv_token_bound) or 64
    prepare_finalize = SimpleNamespace(mega=mega, num_dispatchers=lambda: WORLD)
    return mv2.MoriV2ModularKernel(prepare_finalize)


def test_decode_m_tile_bounds_mega_m_tile_by_the_groups_total_decode_rows():
    # rows_per_rank * dp_size, the same quantity forward()'s own recv_token_bound
    # is (_recv_bound's sum(running_tokens_across_dp)), below the WORLD *
    # MAX_TOKENS arena.
    recorded = []
    kernel = _kernel_with_tile(recorded)

    tile = kernel.decode_m_tile(5, dp_size=4)

    assert tile == 64
    assert recorded == [20]


def test_decode_m_tile_drops_the_bound_once_it_reaches_the_arena():
    recorded = []
    kernel = _kernel_with_tile(recorded)

    tile = kernel.decode_m_tile(MAX_TOKENS, dp_size=WORLD)

    assert tile == 64
    assert recorded == [None]  # group rows == the arena: no bound


def test_decode_m_tile_returns_none_before_a_transport_is_bound():
    prepare_finalize = SimpleNamespace(mega=None, num_dispatchers=lambda: WORLD)
    kernel = mv2.MoriV2ModularKernel(prepare_finalize)

    assert kernel.decode_m_tile(10, dp_size=4) is None


@pytest.mark.parametrize("rows_per_rank", [0, -5])
def test_decode_m_tile_returns_none_for_non_positive_rows(rows_per_rank):
    kernel = _kernel_with_tile([])

    assert kernel.decode_m_tile(rows_per_rank, dp_size=4) is None


def _install_read_megakernel(monkeypatch, enabled: bool) -> None:
    import types

    for pkg in (
        "aiter",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250",
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.config",
    ):
        mod = sys.modules.get(pkg)
        if mod is None:
            mod = types.ModuleType(pkg)
            monkeypatch.setitem(sys.modules, pkg, mod)
            parent_name, _, child = pkg.rpartition(".")
            if parent_name:
                monkeypatch.setattr(sys.modules[parent_name], child, mod, raising=False)
    monkeypatch.setattr(
        sys.modules["aiter.ops.flydsl.kernels.mega_moe_gfx1250.config"],
        "read_megakernel",
        lambda: enabled,
        raising=False,
    )


def test_warmup_mega_transports_guards(monkeypatch):
    """No-op when there are no transports, no sizes, or megakernel is off."""
    calls = []

    class _Mega:
        geometry = Geometry(0, 4, 256, 128, 32, 4, 64)

        def warmup_compact_plan(self, *args, **kwargs):
            calls.append((args, kwargs))

    mega = _Mega()
    model = torch.nn.Module()

    # Empty transports
    monkeypatch.setattr(mv2, "_MEGA_TRANSPORTS", {})
    _install_read_megakernel(monkeypatch, True)
    mv2.warmup_mega_transports(model, [1, 4])
    assert calls == []

    # Empty capture sizes
    monkeypatch.setattr(mv2, "_MEGA_TRANSPORTS", {"k": mega})
    mv2.warmup_mega_transports(model, [])
    assert calls == []

    # read_megakernel() is False
    _install_read_megakernel(monkeypatch, False)
    mv2.warmup_mega_transports(model, [1, 4])
    assert calls == []


def test_warmup_mega_transports_warms_sorted_unique_bounds_with_layer_weights(
    monkeypatch,
):
    """Each active transport warms sorted unique positive clamped bounds with
    its own layer's weight tensors by identity, and ``None`` when unmatched."""
    import types

    class _FakeFusedMoE(torch.nn.Module):
        pass

    fake_moe = types.ModuleType("atom.model_ops.moe")
    fake_moe.FusedMoE = _FakeFusedMoE
    monkeypatch.setitem(sys.modules, "atom.model_ops.moe", fake_moe)
    _install_read_megakernel(monkeypatch, True)

    calls_a, calls_b = [], []

    class _Mega:
        def __init__(self, ep_size, max_tok, log):
            self.geometry = Geometry(0, ep_size, 256, 128, 32, 4, max_tok)
            self._log = log

        def warmup_compact_plan(self, recv_token_bound, token_count, *, weights=None):
            self._log.append((recv_token_bound, token_count, weights))

    mega_a = _Mega(ep_size=4, max_tok=16, log=calls_a)
    mega_b = _Mega(ep_size=2, max_tok=8, log=calls_b)

    w13 = torch.empty(1, dtype=torch.uint8)
    w2 = torch.empty(1, dtype=torch.uint8)
    w13_s = torch.empty(1, dtype=torch.uint8)
    w2_s = torch.empty(1, dtype=torch.uint8)

    kernel = object.__new__(mv2.MoriV2ModularKernel)
    kernel.prepare_finalize = SimpleNamespace(mega=mega_a)

    layer = _FakeFusedMoE()
    layer.quant_method = SimpleNamespace(fused_experts=kernel)
    layer.w13_weight = w13
    layer.w2_weight = w2
    layer.w13_weight_scale = w13_s
    layer.w2_weight_scale = w2_s

    other = _FakeFusedMoE()
    other.quant_method = SimpleNamespace(fused_experts=None)

    model = torch.nn.Sequential(other, layer)
    monkeypatch.setattr(mv2, "_MEGA_TRANSPORTS", {"a": mega_a, "b": mega_b})

    mv2.warmup_mega_transports(model, [32, 0, -2, 8, 8, 4, 16])

    assert [(b, t) for b, t, _ in calls_a] == [(16, 4), (32, 8), (None, 16)]
    for _, _, weights in calls_a:
        assert weights is not None
        assert weights[0] is w13
        assert weights[1] is w2
        assert weights[2] is w13_s
        assert weights[3] is w2_s

    assert [(b, t) for b, t, _ in calls_b] == [(8, 4), (None, 8)]
    assert all(w is None for _, _, w in calls_b)


@pytest.mark.parametrize("mori_v2", [True, False])
def test_capture_cudagraph_warms_mega_transports(monkeypatch, mori_v2):
    """``ModelRunner.capture_cudagraph`` calls ``warmup_mega_transports`` with
    the filtered decode token counts (including q-buckets and TBO ubatches)
    when ``ATOM_MORI_V2=1``, and skips it when ``ATOM_MORI_V2=0``."""
    from contextlib import nullcontext

    from aiter_stub import atom_under_stubs

    class _Stop(Exception):
        pass

    with atom_under_stubs() as load:
        mr = load("atom.model_engine.model_runner")
        dcp_ops = load("atom.model_ops.dcp_ops")
        indexer_cp = load("atom.distributed.indexer_cp")
        ubatch_mod = load("atom.utils.tbo.ubatch_splitting")
        mv2_mod = load("atom.model_ops.fused_moe.mori_v2_prepare_finalize")

        monkeypatch.setenv("ATOM_MORI_V2", "1" if mori_v2 else "0")
        monkeypatch.setattr(dcp_ops, "reset_dcp_mailbox_launches", lambda: None)
        monkeypatch.setattr(indexer_cp, "warmup_exchange", lambda *a: None)
        monkeypatch.setattr(
            mr, "torch_reserved_cap", SimpleNamespace(lift=lambda: None)
        )
        monkeypatch.setattr(mr, "sp_is_enabled", lambda: False)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)

        seen = []
        monkeypatch.setattr(
            mv2_mod,
            "warmup_mega_transports",
            lambda model, sizes: seen.append((model, sizes)),
        )

        model = torch.nn.Module()
        cfg = SimpleNamespace(
            speculative_config=None,
            capture_sizes=[2, 8],
            max_num_seqs=16,
            max_num_batched_tokens=64,
            enable_tbo_decode=False,
            torch_compile_level=0,
            enforce_eager=False,
            compilation_config=SimpleNamespace(level=0),
        )

        def _ubatches(bs, q):
            if bs == 8 and q == 2:
                return (
                    ubatch_mod.UBatchSlice(slice(0, 4), slice(0, 6)),
                    ubatch_mod.UBatchSlice(slice(4, 8), slice(6, 16)),
                )
            return None

        runner = SimpleNamespace(
            _recapture=SimpleNamespace(configure_custom_all_reduce=lambda: None),
            config=cfg,
            device="cpu",
            rank=0,
            model=model,
            capture_vote=lambda: None,
            warmup_kv_cache=lambda: None,
            _tr_hybrid_active=lambda: False,
            _dspark_capture_q_buckets=lambda full_q: [1, 2],
            _bucket_ubatches=_ubatches,
            forward_vars={
                "input_ids": SimpleNamespace(gpu=None),
                "positions": SimpleNamespace(gpu=None),
                "outputs": None,
            },
            capture_profiler=nullcontext(),
            prepare_capture_blank_targets=lambda: (_ for _ in ()).throw(_Stop()),
        )
        with pytest.raises(_Stop):
            mr.ModelRunner.capture_cudagraph(runner, profile=False)

    if mori_v2:
        assert len(seen) == 1
        assert seen[0][0] is model
        assert sorted(seen[0][1]) == [2, 4, 6, 8, 10, 16]
    else:
        assert seen == []
