# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every MegaMoE call takes AITER's fused route the EP group agreed on.

Exercise the real host dispatch and instance cache with CPU tensors. Only the
AITER constructor/kernel and per-forward distributed context are replaced;
these tests do not claim to validate GPU collectives or graph replay numerics.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as _load:
    mega = _load("atom.model_ops.fused_moe.flydsl_mega_experts")
    modular_kernel = _load("atom.model_ops.fused_moe.modular_kernel")
    moe = _load("atom.model_ops.moe")

LARGE_CAPACITY = 16384
SMALL_ROWS = 32
N_LAYERS = 61
# DSpark builds 3 draft stages, numbered after the target layers.
N_DRAFT = 3


def _context(rows, **overrides):
    values = {
        "running_bs": 64,
        "running_tokens": rows,
        "running_tokens_are_unified": True,
        "running_tokens_across_dp": None,
        "is_prefill": False,
        "is_dummy_run": False,
        "is_draft": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _layer(value=0, layer_id=0, *, pcp_merge=False, top_k=6, prefix=None):
    """A Mega layer with the state slot reserved by FusedMoE.__init__."""
    layer = SimpleNamespace(
        layer_id=layer_id,
        prefix=prefix or f"model.layers.{layer_id}.ffn.experts",
        moe_parallel_config=SimpleNamespace(pcp_merge=pcp_merge),
        _shared_in_expert=None,
        local_num_experts=48,
        top_k=top_k,
        **{
            name: torch.full((48, 4), value, dtype=torch.uint8)
            for name in ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale")
        },
    )
    mega.register_mega_layer(layer)
    return layer


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(mega, "_MEGA_CACHE", {})
    monkeypatch.setattr(mega, "_MEGA_LAYER_SLOTS", {})
    # Target layers, then the draft model's: both are built before any forward.
    for layer_id in range(N_LAYERS + N_DRAFT):
        _layer(layer_id=layer_id)
    state = SimpleNamespace(
        manager=SimpleNamespace(rank=0, world_size=8),
        forward_context=SimpleNamespace(
            context=None,
            ubatch_slices=None,
            in_hipgraph=False,
        ),
        ubatch=0,
        tbo=False,
        capturing=False,
        heap_initialized=False,
        events=[],
        instances={},
        layer=_layer(),
        shared_in=[],
        large_capacities={LARGE_CAPACITY},
        pcp=1,
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )

    class Communicator:
        @property
        def all2all_manager(self):
            # The real lazy property initializes MORI's symmetric heap.
            state.heap_initialized = True
            return state.manager

    ep_group = SimpleNamespace(device_communicator=Communicator())

    class FakeMegaMoEV2:
        """AITER's MegaMoEV2: builds its fused routes and runs the one a
        call's max_tokens picks, which must lie in [this rank's rows,
        capacity]."""

        def __init__(self, *, large_m_state_slots, **kwargs):
            assert state.heap_initialized
            assert not state.capturing, "constructor reached during capture"
            self.rank = kwargs["rank"]
            self.capacity = kwargs["max_tok_per_rank"]
            self.large_m_state_slots = large_m_state_slots
            self.kwargs = kwargs
            self.combine = torch.zeros(self.capacity, 8, dtype=torch.bfloat16)
            state.events.append(("build", self.rank, self.capacity))
            state.instances[self.rank, self.capacity] = self

        @property
        def large_m_available(self):
            return self.capacity in state.large_capacities

        def select_layer_state(self, layer_slot):
            assert self.large_m_available
            # AITER refuses a slot outside the ones it built.
            if not 0 <= layer_slot < self.large_m_state_slots:
                raise ValueError(
                    f"layer_slot={layer_slot} outside [0, {self.large_m_state_slots})"
                )
            state.events.append(("slot", self.rank, layer_slot))

        def forward(self, x, weights, ids, *, max_tokens, **shared):
            state.shared_in.append(shared.get("shared_in"))
            if not x.shape[0] <= max_tokens <= self.capacity:
                raise ValueError(
                    f"max_tokens={max_tokens} must be in "
                    f"[{x.shape[0]} (this rank's rows), {self.capacity}]"
                )
            state.events.append(("forward", self.rank, self.capacity))
            state.events.append(("hint", self.rank, max_tokens))
            # A view of the combine buffer, valid until the next call.
            out = self.combine[: x.shape[0]]
            out.fill_(self.capacity)
            return out

        def m_tile(self, max_tokens, run_tokens=None):
            state.events.append(
                ("m_tile", self.rank, (self.capacity, max_tokens, run_tokens))
            )
            return max_tokens

    def tbo_exclusive(fn, *args):
        state.events.append(("exclusive", state.manager.rank, state.ubatch))
        return fn(*args)

    def stub_module(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub_module("aiter.dist.parallel_state", get_ep_group=lambda: ep_group)
    stub_module("aiter.ops.flydsl.kernels.mega_moe", MegaMoEV2=FakeMegaMoEV2)
    stub_module(
        "atom.utils.forward_context", get_forward_context=lambda: state.forward_context
    )
    stub_module(
        "atom.utils.tbo.ubatching",
        tbo_current_ubatch_id=lambda: state.ubatch,
        tbo_active=lambda: state.tbo,
        tbo_exclusive=tbo_exclusive,
    )
    stub_module(
        "atom.distributed.pcp_utils",
        pcp_pad_len=lambda rows: -(-rows // state.pcp) * state.pcp,
    )

    def run(
        context,
        rows=None,
        *,
        rank=0,
        world=8,
        experts=384,
        mtpr=LARGE_CAPACITY,
        layer=None,
        **kwargs,
    ):
        state.manager.rank = rank
        state.manager.world_size = world
        state.forward_context.context = context
        if rows is None:
            rows = context.running_tokens
        layer = state.layer if layer is None else layer
        route = mega.mega_route(
            layer,
            model_dim=8,
            inter_dim=8,
            experts=experts,
            topk=6,
            mtpr=mtpr,
            **{"swiglu_limit": 0.0, **kwargs},
        )
        return mega.run_mega_moe(
            layer,
            torch.zeros(rows, 8, dtype=torch.bfloat16),
            torch.ones(rows, 6, dtype=torch.float32),
            torch.zeros(rows, 6, dtype=torch.int64),
            route=route,
        )

    def forward(backend, context, *, experts=384, topk=6):
        """One call of ``backend`` (a `MegaFusedExperts`), rank 0 of 8."""
        state.forward_context.context = context
        rows = context.running_tokens
        return backend(
            hidden_states=torch.zeros(rows, 8, dtype=torch.bfloat16),
            topk_weights=torch.ones(rows, topk, dtype=torch.float32),
            topk_ids=torch.zeros(rows, topk, dtype=torch.int64),
            global_num_experts=experts,
        )

    stub_module(
        "aiter",
        ActivationType=SimpleNamespace(Silu="silu", Swiglu="swiglu", Situv2="situv2"),
    )

    state.run = run
    state.forward = forward
    return state


def _built(runtime, rank=0):
    return [
        capacity
        for event, pe, capacity in runtime.events
        if event == "build" and pe == rank
    ]


def _forwarded(runtime):
    return [capacity for event, _, capacity in runtime.events if event == "forward"]


def _events(runtime, kind):
    return [value for event, _, value in runtime.events if event == kind]


def test_one_instance_serves_target_draft_and_prefill_steps(runtime):
    # MTP verification, serial draft steps and a prefill beside a decoding peer
    # all run the configured capacity's instance; its routes follow the hint.
    for rank, rows in enumerate((64, 512)):
        runtime.run(
            _context(rows, running_tokens_are_unified=False, is_prefill=rank == 1),
            rank=rank,
        )
    for context in (_context(256), _context(64, is_draft=True), _context(256)):
        runtime.run(context)

    assert _built(runtime, 0) == _built(runtime, 1) == [LARGE_CAPACITY]
    assert _forwarded(runtime) == [LARGE_CAPACITY] * 5


@pytest.mark.parametrize(
    ("context", "rows", "hint"),
    [
        (_context(64), 64, 64),
        # A scheduled-token table can be smaller than the graph's padded
        # height: the unified padded rows bound every rank's tensor.
        (_context(256), 200, 256),
        (_context(64, running_tokens_across_dp=(256,) * 8), 64, 64),
        (
            _context(
                512,
                running_tokens_are_unified=False,
                running_tokens_across_dp=(512, 4096),
            ),
            512,
            4096,
        ),
        # No row count known, or none on any rank: the capacity bounds them.
        (_context(512, running_tokens_are_unified=False), 512, LARGE_CAPACITY),
        (_context(0), 1, LARGE_CAPACITY),
        (None, 64, LARGE_CAPACITY),
    ],
)
def test_route_hint_is_the_dp_group_max_rows(runtime, context, rows, hint):
    runtime.run(context, rows=rows)

    assert _events(runtime, "hint") == [hint]


def test_a_plugin_bridge_hints_every_ranks_rows(runtime, monkeypatch):
    # A plugin bridge's running_tokens may count requests, not rows
    # (running_tokens_from_bs on a prefill): 4 prompts would hint 4, below
    # this rank's rows, which AITER refuses. The rows table its
    # set_forward_context gathers holds every rank's rows.
    monkeypatch.setattr(mega, "is_plugin_mode", lambda: True)
    prefill = _context(4, is_prefill=True, running_tokens_across_dp=(SMALL_ROWS + 1, 7))
    runtime.run(prefill, rows=7)
    runtime.run(_context(64, running_tokens_across_dp=(64, 64)), rows=64)
    runtime.run(_context(64, running_tokens_across_dp=(3 * LARGE_CAPACITY,)), rows=1)
    runtime.run(_context(64), rows=64)

    assert _events(runtime, "hint") == [
        SMALL_ROWS + 1,
        64,
        LARGE_CAPACITY,
        LARGE_CAPACITY,
    ]


def test_a_tbo_micro_batch_runs_alone_and_keeps_a_copy(runtime):
    runtime.tbo = True
    runtime.ubatch = 1
    out = runtime.run(_context(64))

    assert _events(runtime, "exclusive") == [1]
    # A copy, not the view of the combine buffer the other micro-batch's next
    # call overwrites.
    combine = runtime.instances[0, LARGE_CAPACITY].combine
    assert out.data_ptr() != combine.data_ptr()
    assert torch.all(out == LARGE_CAPACITY)

    runtime.tbo = False
    out = runtime.run(_context(64))
    assert _events(runtime, "exclusive") == [1]
    assert out.data_ptr() == combine.data_ptr()


def test_capture_hints_the_rows_as_eager_does(runtime):
    # The route depends on the rows alone: a capture and its warmup hint what
    # eager hints whether or not in_hipgraph is set (a draft capture leaves it
    # unset), so the warmup compiles exactly what the recording launches,
    # large-input route included.
    runtime.run(_context(SMALL_ROWS + 1))
    runtime.forward_context.in_hipgraph = True
    runtime.run(_context(SMALL_ROWS))
    runtime.run(_context(SMALL_ROWS + 1))
    runtime.run(_context(SMALL_ROWS + 1, is_draft=True))
    runtime.capturing = True
    runtime.run(_context(SMALL_ROWS + 1))
    runtime.run(_context(SMALL_ROWS + 1, is_draft=True))

    assert _events(runtime, "hint") == [
        SMALL_ROWS + 1,
        SMALL_ROWS,
        SMALL_ROWS + 1,
        SMALL_ROWS + 1,
        SMALL_ROWS + 1,
        SMALL_ROWS + 1,
    ]


def test_capture_cache_miss_is_rejected_before_symmetric_allocation(runtime):
    runtime.capturing = True
    with pytest.raises(
        RuntimeError, match=f"capacity {LARGE_CAPACITY}.*before graph capture"
    ):
        runtime.run(_context(64))

    assert runtime.events == []


def test_cached_instance_rebinds_layer_weights_without_breaking_eplb_aliases(
    runtime,
):
    runtime.run(_context(256))
    next_layer = _layer(value=7)
    runtime.capturing = True
    runtime.run(_context(64), layer=next_layer)

    assert _built(runtime) == [LARGE_CAPACITY]
    instance = runtime.instances[0, LARGE_CAPACITY]
    assert instance.w1.data_ptr() == next_layer._mega_w1.data_ptr()
    assert instance.w1_scale.data_ptr() == next_layer._mega_w1_scale.data_ptr()
    assert instance.w2 is next_layer._mega_w2
    assert instance.w2_scale is next_layer._mega_w2_scale

    next_layer._mega_w1[0].fill_(9)
    assert torch.all(instance.w1[0] == 9)


def test_each_layer_selects_the_slot_it_was_built_with(runtime):
    # Forward order and repeated calls do not change the slots assigned at
    # layer construction.
    ids = (2, 0, N_LAYERS + N_DRAFT - 1, N_LAYERS, 1)
    layers = [_layer(value, layer_id) for value, layer_id in enumerate(ids)]
    for layer in layers + layers:
        runtime.run(_context(512, running_tokens_are_unified=False), layer=layer)

    assert runtime.instances[0, LARGE_CAPACITY].large_m_state_slots == (
        N_LAYERS + N_DRAFT
    )
    assert _events(runtime, "slot") == list(ids) * 2


def test_construction_order_slots_match_sequential_layer_ids(monkeypatch):
    # A model that numbers its Mega layers (DeepSeek-V2/V3/R1, V4 and V4.1
    # with their MTP or DSpark draft layers after the target's) builds them
    # in layer-id order: every layer gets the slot its layer id selected,
    # one each, as many as there are layers. A layer built again under its
    # prefix keeps its slot.
    monkeypatch.setattr(mega, "_MEGA_LAYER_SLOTS", {})
    first_moe = 3  # R1's dense layers build no Mega layer
    ids = list(range(first_moe, N_LAYERS)) + [N_LAYERS + i for i in range(N_DRAFT)]
    layers = [_layer(layer_id=layer_id) for layer_id in ids]

    slots = [layer.mega_slot for layer in layers]
    assert slots == [layer_id - first_moe for layer_id in ids]
    assert mega._mega_layer_slots() == len(ids)
    assert _layer(layer_id=ids[5]).mega_slot == slots[5]
    assert mega._mega_layer_slots() == len(ids)


def test_slots_cover_the_layers_built_and_no_more(runtime, monkeypatch):
    # A target without a draft model: the slots end at its last layer, and a
    # layer built after the instance is refused by AITER rather than aliased.
    monkeypatch.setattr(mega, "_MEGA_LAYER_SLOTS", {})
    for layer_id in range(N_LAYERS):
        _layer(layer_id=layer_id)
    runtime.run(_context(512, running_tokens_are_unified=False))

    assert runtime.instances[0, LARGE_CAPACITY].large_m_state_slots == N_LAYERS
    with pytest.raises(ValueError, match=f"layer_slot={N_LAYERS} outside"):
        runtime.run(
            _context(512, running_tokens_are_unified=False),
            layer=_layer(layer_id=N_LAYERS),
        )


def test_a_layer_without_a_layer_id_owns_a_large_input_slot(runtime, monkeypatch):
    # Models that pass no layer_id (Qwen3, MiniMax, the DeepSeek-V3/R1 MTP
    # block) use the slots assigned at layer construction.
    monkeypatch.setattr(mega, "_MEGA_LAYER_SLOTS", {})
    layers = [
        _layer(value, layer_id=None, prefix=f"model.layers.{i}.mlp.experts")
        for value, i in enumerate((0, 1, 61))
    ]
    for layer in reversed(layers):
        runtime.run(_context(512, running_tokens_are_unified=False), layer=layer)

    assert runtime.instances[0, LARGE_CAPACITY].large_m_state_slots == 3
    assert _events(runtime, "slot") == [2, 1, 0]


@pytest.mark.parametrize("pcp", [2, 4])
@pytest.mark.parametrize("prefill_rows", [101, 102, 4093])
def test_pcp_merge_hints_the_gathered_padded_rows(runtime, pcp, prefill_rows):
    # Under ATOM_PCP_MOE_MERGE a split prefill gathers every PCP shard of the
    # step's rows padded to a PCP multiple; other passes hold the step's rows.
    # Every PCP rank hints the padded count, which bounds both.
    runtime.pcp = pcp
    layer = _layer(pcp_merge=True)
    padded = -(-prefill_rows // pcp) * pcp
    context = _context(
        prefill_rows,
        running_tokens_are_unified=False,
        running_tokens_across_dp=(prefill_rows,),
        is_prefill=True,
    )
    runtime.run(context, rows=padded, layer=layer)
    runtime.run(context, rows=prefill_rows, layer=layer)

    assert _events(runtime, "hint") == [padded, padded]


def test_unpadded_hint_is_refused_by_the_route_bounds(runtime):
    # Without pcp_merge the hint is the step's own rows: a gathered, padded
    # input above it is outside AITER's [run_tokens, mtpr] bounds.
    runtime.pcp = 2
    context = _context(
        101, running_tokens_are_unified=False, running_tokens_across_dp=(101,)
    )
    with pytest.raises(ValueError, match="max_tokens=101 must be in \\[102"):
        runtime.run(context, rows=102)


@pytest.mark.parametrize(
    ("context", "hint"),
    [
        # dp_size 1 never publishes a draft shape: the table still holds the
        # target's rows, and the draft's own unified count is the bound.
        (_context(6, is_draft=True, running_tokens_across_dp=(4096,)), 6),
        (
            _context(
                6,
                is_draft=True,
                running_tokens_are_unified=False,
                running_tokens_across_dp=(6, 18),
            ),
            18,
        ),
    ],
)
def test_draft_pass_hints_its_own_rows(runtime, context, hint):
    runtime.run(context, layer=_layer(layer_id=N_LAYERS))

    assert _events(runtime, "hint") == [hint]


class _SharedExpert:
    def __init__(self):
        self.rows = []
        self.gate_up_proj = SimpleNamespace(
            weight=torch.ones(4), weight_scale=torch.zeros(1)
        )
        self.w2 = SimpleNamespace(weight=torch.ones(2), weight_scale=torch.zeros(2))

    def __call__(self, x):
        self.rows.append(x.shape[0])
        return x + 1


def test_an_attached_shared_expert_goes_into_the_routed_call(runtime, monkeypatch):
    """attach_mega_shared_expert: the call's shared_in carries x's MXFP8 pair
    and the layer's shared expert weights (gate_up and down each in its own
    argument), and no dense run (AITER computes it in the fused kernels);
    without it the call passes none."""
    pair = (torch.zeros(1), torch.ones(1))

    class SharedExpertInput:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    stub = ModuleType("aiter.ops.flydsl.kernels.mega_moe.weights")
    stub.SharedExpertInput = SharedExpertInput
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    blockscale = ModuleType("atom.model_ops.blockscale")
    blockscale.quantize_fp8 = lambda x: pair
    monkeypatch.setitem(sys.modules, blockscale.__name__, blockscale)
    runtime.run(_context(32))
    assert runtime.shared_in == [None]

    expert = _SharedExpert()
    layer = _layer()
    layer._shared_in_expert = expert
    runtime.run(_context(32), layer=layer)
    kwargs = runtime.shared_in[-1].kwargs
    gate_up, down = expert.gate_up_proj, expert.w2
    expected = {
        "x_fp8": pair[0],
        "x_scale": pair[1],
        "gate_up": gate_up.weight,
        "gate_up_scale": gate_up.weight_scale,
        "down": down.weight,
        "down_scale": down.weight_scale,
    }
    assert {k: id(v) for k, v in kwargs.items()} == {
        k: id(v) for k, v in expected.items()
    }
    assert expert.rows == []

    # moe_forward_shared_mxfp8 holds the caller's MXFP8 pair of x on the
    # layer, keyed by TBO ubatch: this ubatch's call reads it in place of
    # quantize_fp8(x), another ubatch's call does not.
    seam = (torch.full((32, 8), 2.0), torch.full((32, 1), 3.0))
    layer._mega_shared_x_mxfp8 = {1: seam}
    runtime.ubatch = 1
    runtime.run(_context(32), layer=layer)
    kwargs = runtime.shared_in[-1].kwargs
    assert kwargs["x_fp8"] is seam[0] and kwargs["x_scale"] is seam[1]
    runtime.ubatch = 0
    runtime.run(_context(32), layer=layer)
    kwargs = runtime.shared_in[-1].kwargs
    assert kwargs["x_fp8"] is pair[0] and kwargs["x_scale"] is pair[1]


def test_without_model_settings_the_build_is_upstreams(runtime):
    runtime.run(_context(64))

    assert runtime.instances
    for instance in runtime.instances.values():
        assert instance.kwargs["act"] == "silu"
        assert instance.kwargs["combine_wire"] == "auto"


def test_cache_key_separates_activations_limits_and_wires(runtime):
    builds = [
        ("silu", 7.0, "auto"),
        ("swigluoai", 7.0, "auto"),
        ("swigluoai", 10.0, "auto"),
        ("swigluoai", 7.0, "bf16"),
    ]
    for act, limit, wire in builds * 2:
        runtime.run(
            _context(64),
            world=4,
            experts=128,
            act=act,
            swiglu_limit=limit,
            combine_wire=wire,
        )

    # One instance per (act, limit, wire), each built once and reused after.
    assert len(_built(runtime)) == len(builds)
    assert sorted(
        (
            m.kwargs["act"],
            m.kwargs["swiglu_limit"],
            m.kwargs["combine_wire"],
        )
        for m in mega._MEGA_CACHE.values()
    ) == sorted(builds)


def _backend(layer, **kwargs):
    return mega.MegaFusedExperts(
        layer, model_dim=8, inter_dim=8, mtpr=LARGE_CAPACITY, **kwargs
    )


def test_decode_m_tile_reads_the_instance_a_forward_built(runtime):
    # The instance answers at this rank's own (max_tokens, run_tokens) rows.
    # Before any forward the query answers None and builds nothing.
    backend = _backend(_layer())

    assert backend.decode_m_tile(64, dp_size=8) is None
    assert runtime.events == []

    runtime.forward(backend, _context(64))
    assert backend.decode_m_tile(64, dp_size=8) == 64
    assert backend.decode_m_tile(200, dp_size=8) == 200
    assert backend.decode_m_tile(0, dp_size=8) is None
    assert backend.decode_m_tile(-5, dp_size=8) is None
    assert _built(runtime) == [LARGE_CAPACITY]
    assert _events(runtime, "m_tile") == [
        (LARGE_CAPACITY, 64, 64),
        (LARGE_CAPACITY, 200, 200),
    ]


def test_decode_m_tile_reads_the_route_the_forward_fixed(runtime, monkeypatch):
    # The route is fixed at the first forward from its own arguments: a
    # routing width past layer.top_k (an EPLB-routed fused shared expert) and
    # the call's expert count, not the layer's. Later calls reuse it, so the
    # forward no longer re-reads the EP group or rebuilds the instance.
    layer = _layer(top_k=6)
    backend = _backend(layer)
    runtime.forward(backend, _context(64), experts=192, topk=7)
    route = backend._route
    assert (route.key_args["topk"], route.key_args["experts"]) == (7, 192)
    assert backend.decode_m_tile(64, dp_size=8) == 64

    def no_route(*args, **kwargs):
        raise AssertionError("the route is fixed at the first forward")

    monkeypatch.setattr(mega, "mega_route", no_route)
    runtime.forward(backend, _context(64), experts=192, topk=7)
    assert backend._route is route


def test_a_moe_method_asks_its_fused_experts_for_the_decode_tile(runtime):
    # FusedMoEMethodBase forwards to whichever fused_experts it holds: none
    # answers None, a plain modular kernel has no tile model, and the Mega
    # backend answers from the route its forward fixed.
    method = object.__new__(moe.Mxfp4MoEMethod)
    method.fused_experts = None
    assert method.decode_m_tile(64, dp_size=8) is None

    method.fused_experts = modular_kernel.FusedMoEModularKernel(None)
    assert method.decode_m_tile(64, dp_size=8) is None
    # Both arguments reach the backend (mori-v2 reads dp_size).
    method.fused_experts = SimpleNamespace(
        decode_m_tile=lambda rows, *, dp_size: (rows, dp_size)
    )
    assert method.decode_m_tile(64, dp_size=8) == (64, 8)

    method = object.__new__(moe.MegaMxfp4MoEMethod)
    method.fused_experts = _backend(runtime.layer)
    runtime.forward(method.fused_experts, _context(64))
    assert method.decode_m_tile(64, dp_size=8) == 64
    assert _events(runtime, "m_tile") == [(LARGE_CAPACITY, 64, 64)]


def _row_tail_call(backend, num_rows, local_rows):
    return backend(
        hidden_states=torch.zeros(num_rows, 8, dtype=torch.bfloat16),
        topk_weights=torch.ones(num_rows, 6, dtype=torch.float32),
        topk_ids=torch.zeros(num_rows, 6, dtype=torch.int64),
        global_num_experts=384,
        local_rows=local_rows,
    )


def test_row_tail_builds_a_ranks_capacity_and_hints_its_rows(runtime):
    # Kimi-K3's row tail (one DP rank): a rank holds ceil(16384 / 8) = 2048 rows
    # at most, and every rank hints the rows a rank, not the step's. The last
    # rank may hold fewer rows than it hints.
    backend = _backend(_layer())
    runtime.forward_context.context = _context(800)
    _row_tail_call(backend, 100, 100)
    _row_tail_call(backend, 993, 1000)

    assert _built(runtime) == [2048]
    assert _forwarded(runtime) == [2048, 2048]
    assert _events(runtime, "hint") == [100, 1000]


def test_a_row_tail_route_refuses_a_call_without_local_rows(runtime):
    backend = _backend(_layer())
    runtime.forward_context.context = _context(64)
    _row_tail_call(backend, 64, 64)
    with pytest.raises(RuntimeError, match="row tail"):
        runtime.forward(backend, _context(64))


def test_row_tail_switch_refuses_every_other_call(runtime, monkeypatch):
    monkeypatch.setenv("ATOM_MEGA_ROW_TAIL", "1")
    with pytest.raises(RuntimeError, match="ATOM_MEGA_ROW_TAIL"):
        runtime.forward(_backend(_layer()), _context(64))
    _row_tail_call(_backend(_layer()), 64, 64)


def test_situv2_layers_build_with_their_betas(runtime):
    layer = _layer()
    layer.activation = "situv2"
    layer.activation_situ_beta, layer.activation_situ_linear_beta = 4.0, 25.0
    runtime.forward(_backend(layer), _context(64))
    runtime.forward(_backend(_layer()), _context(64))

    situ, silu = (m.kwargs for m in mega._MEGA_CACHE.values())
    assert (situ["act"], situ["situ_beta"], situ["situ_linear_beta"]) == (
        "situv2",
        4.0,
        25.0,
    )
    # The other activations' build is unchanged.
    assert silu["act"] == "silu" and not {"situ_beta", "situ_linear_beta"} & set(silu)


def test_a_situv2_layer_without_betas_is_refused(runtime):
    layer = _layer()
    layer.activation = "situv2"
    with pytest.raises(AttributeError, match="activation_situ_beta"):
        runtime.forward(_backend(layer), _context(64))
