# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Slot-indexed MoE route capture: scatter, gather, CUDA-graph pad slots."""

from contextlib import contextmanager
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
from routed_experts_helpers import routes_patch

torch = pytest.importorskip("torch")

from atom.config import Config, check_return_routed_experts
from atom.model_engine.routed_experts import RequestRoutes
from atom.model_ops.fused_moe import routed_experts_capturer as cap_mod
from atom.model_ops.fused_moe.routed_experts_capturer import (
    UNCAPTURED,
    RoutedExpertsCapturer,
    RoutedExpertsPatch,
    capture_bytes_per_kv_block,
    capture_row_bytes,
    maybe_capture_routed_experts,
    merge_routed_patches,
    prefix_slots,
)
from atom.utils import forward_context as fc


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _segments(patch: RoutedExpertsPatch) -> list[tuple[int, int, np.ndarray]]:
    off = patch.offsets.tolist()
    return [
        (int(r), int(s), patch.rows[off[j] : off[j + 1]])
        for j, (r, s) in enumerate(zip(patch.req_ids, patch.starts))
    ]


def _store_take(capturer, slots, req_ids, starts, lens, **kw):
    """The step's patch as the scheduler receives it: rows on the host."""
    patch = capturer.gather_step(slots, req_ids, starts, lens, **kw)
    return patch._replace(rows=patch.rows.cpu().numpy())


@contextmanager
def _forward(slots):
    """A forward whose attention metadata carries ``slots``."""
    fc._forward_context = fc.ForwardContext(
        attn_metadata=SimpleNamespace(slot_mapping=slots)
    )
    try:
        yield
    finally:
        fc.reset_forward_context()


def _quant_method():
    """The part of a quant method a bind wraps."""
    return SimpleNamespace(select_experts=lambda layer, x, logits: (x, logits))


def _capture(capturer, layer_id, ids, slots, top_k=None):
    """A forward over ``slots`` whose only MoE layer is ``layer_id``."""
    capturer.unbind()
    layer = SimpleNamespace(
        prefix=f"model.layers.{layer_id}.mlp.experts",
        top_k=capturer.top_k if top_k is None else top_k,
        quant_method=_quant_method(),
    )
    capturer.bind(layer, layer_id)
    with _forward(slots):
        maybe_capture_routed_experts(layer, ids)


def test_config_flag_defaults_off():
    names = {f.name for f in fields(Config)}
    assert "enable_return_routed_experts" in names
    field = next(f for f in fields(Config) if f.name == "enable_return_routed_experts")
    assert field.default is False


def _host(is_vllm=True, is_sglang=False, v2=True, speculative=None):
    return SimpleNamespace(
        is_plugin_mode=True,
        is_vllm=is_vllm,
        is_sglang=is_sglang,
        vllm_config=(
            SimpleNamespace(use_v2_model_runner=v2, speculative_config=speculative)
            if is_vllm
            else None
        ),
        sglang_speculative_algorithm=speculative if is_sglang else None,
    )


def _r3_config(**overrides):
    base = {
        "enable_return_routed_experts": True,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "sequence_parallel_size": 1,
        "kv_transfer_config": {},
        "enable_rapidserve": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "fake_eplb": False,
        "plugin_config": None,
        "enable_dwdp": False,
        "moe_backend": "standard",
        "enable_expert_parallel": False,
    }
    return SimpleNamespace(**{**base, **overrides})


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"decode_context_parallel_size": 2}, "decode_context_parallel_size"),
        ({"prefill_context_parallel_size": 2}, "prefill_context_parallel_size"),
        ({"pipeline_parallel_size": 2}, "pipeline_parallel_size"),
        ({"sequence_parallel_size": 2}, "sequence_parallel_size"),
        ({"kv_transfer_config": {"kv_connector": "moriio"}}, "KV transfer"),
        ({"enable_rapidserve": True}, "never initializes"),
        ({"fake_eplb": True}, "fake-eplb"),
        ({"enable_dwdp": True}, "enable-dwdp"),
        ({"moe_backend": "mega"}, "moe-backend mega"),
        ({"plugin_config": _host(is_vllm=False)}, "requires vLLM or SGLang"),
        ({"plugin_config": _host(v2=False)}, "Model Runner V2"),
        ({"plugin_config": _host(), "enable_tbo": True}, "two-batch overlap"),
        ({"plugin_config": _host(speculative="mtp")}, "speculative decoding"),
        (
            {"plugin_config": _host(False, is_sglang=True, speculative="NGRAM")},
            "speculative decoding",
        ),
        ({"plugin_config": _host(), "pipeline_parallel_size": 2}, "pipeline_parallel"),
    ],
)
def test_unsupported_topologies_fail_closed(overrides, match):
    with pytest.raises(ValueError, match=match):
        check_return_routed_experts(_r3_config(**overrides))


def test_servers_refuse_the_flag():
    """No server endpoint returns routes, so a server must not pay for them."""
    from atom.model_engine.arg_utils import EngineArgs, refuse_server_routed_experts
    from atom.utils.arg_parser import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    refuse_server_routed_experts(parser, parser.parse_args([]))
    with pytest.raises(SystemExit):
        refuse_server_routed_experts(
            parser, parser.parse_args(["--enable-return-routed-experts"])
        )


def test_supported_topologies_pass():
    check_return_routed_experts(_r3_config())
    # ATOM's own engine returns a speculative request's routes.
    check_return_routed_experts(_r3_config(speculative_config=SimpleNamespace()))
    check_return_routed_experts(_r3_config(plugin_config=_host()))
    check_return_routed_experts(
        _r3_config(plugin_config=_host(is_vllm=False, is_sglang=True))
    )
    check_return_routed_experts(_r3_config(enable_dp_attention=True))
    check_return_routed_experts(
        _r3_config(moe_backend="mega", enable_expert_parallel=True)
    )
    check_return_routed_experts(
        _r3_config(enable_return_routed_experts=False, pipeline_parallel_size=2)
    )


def test_two_request_batch_order_segments():
    """A step's rows come back in batch token order, one segment per request."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=64, num_layers=3, top_k=2, device=device)
    # Request A on block 0, request B on block 1, two prefill tokens each.
    slots = torch.tensor([0, 1, 16, 17], device=device)
    ids = torch.tensor(
        [[10, 11], [12, 13], [20, 21], [22, 23]], dtype=torch.int32, device=device
    )
    _capture(capturer, 0, ids, slots)
    _capture(capturer, 1, ids + 100, slots)
    patch = _store_take(capturer, slots, [7, 9], [0, 0], [2, 2])
    assert patch.rows.dtype == np.int16
    assert patch.rows.shape == (4, 3, 2)
    (ra, sa, a), (rb, sb, b) = _segments(patch)
    assert (ra, sa, rb, sb) == (7, 0, 9, 0)
    np.testing.assert_array_equal(a[:, 0, :], [[10, 11], [12, 13]])
    np.testing.assert_array_equal(a[:, 1, :], [[110, 111], [112, 113]])
    np.testing.assert_array_equal(b[:, 0, :], [[20, 21], [22, 23]])

    # Next step decodes A alone at position 2.
    slots2 = torch.tensor([2], device=device)
    ids2 = torch.tensor([[14, 15]], dtype=torch.int32, device=device)
    _capture(capturer, 0, ids2, slots2)
    patch2 = _store_take(capturer, slots2, [7], [2], [1])
    [(r, s, rows)] = _segments(patch2)
    assert (r, s) == (7, 2)
    np.testing.assert_array_equal(rows[:, 0, :], [[14, 15]])


def test_patches_rebuild_request_history():
    routes = RequestRoutes(7)
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=32, num_layers=1, top_k=1, device=device)
    for start, n in ((0, 3), (3, 1), (4, 1)):
        slots = torch.arange(start, start + n, device=device)
        ids = slots.to(torch.int32).unsqueeze(-1) + 40
        _capture(capturer, 0, ids, slots)
        patch = _store_take(capturer, slots, [7], [start], [n])
        for _r, s, rows in _segments(patch):
            routes.apply(s, rows)
    assert routes.rows[:, 0, 0].tolist() == [40, 41, 42, 43, 44]


def test_length_contract_prompt_plus_completion_minus_one():
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=32, num_layers=1, top_k=1, device=device)
    prompt_len, completion_len = 4, 2
    # Routes exist for every forwarded token: all prompt tokens plus every
    # completion token except the last sampled id (never forwarded).
    n_routes = prompt_len + completion_len - 1
    slots = torch.arange(n_routes, device=device)
    ids = torch.arange(n_routes, device=device, dtype=torch.int32).unsqueeze(-1)
    _capture(capturer, 0, ids, slots)
    patch = _store_take(capturer, slots, [1], [0], [n_routes])
    assert patch.rows.shape[0] == prompt_len + completion_len - 1


def test_graph_dummy_does_not_clobber_slot_zero():
    """Trailing -1 must not restore the pre-write value of physical slot 0."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device=device)
    capturer.buffer[:, 0, :] = -7
    slots = torch.tensor([0, -1], device=device)
    ids = torch.tensor([[9, 8], [1, 2]], dtype=torch.int32, device=device)
    _capture(capturer, 0, ids, slots)
    assert capturer.buffer[0, 0].tolist() == [9, 8]
    assert capturer.buffer[capturer.num_slots, 0].tolist() == [1, 2]


def test_graph_dummy_negative_slots_ignored():
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device=device)
    capturer.buffer[:, 0, :] = -7
    slots = torch.tensor([-1, -1, 3], device=device)
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32, device=device)
    _capture(capturer, 0, ids, slots)
    # Pad rows must not clobber slot 0.
    got0 = capturer.buffer[0, 0].tolist()
    assert got0 == [-7, -7]
    got3 = capturer.buffer[3, 0].tolist()
    assert got3 == [5, 6]


def test_prefix_hit_segment_reads_cached_slots():
    """B prefix-hits A's block: its cached rows come first, then its new token."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=32, num_layers=1, top_k=2, device=device)
    slots = torch.tensor([0, 1, 2], device=device)
    ids = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.int32, device=device)
    _capture(capturer, 0, ids, slots)
    a = _store_take(capturer, slots, [1], [0], [3])

    b_slots = torch.tensor([3], device=device)
    _capture(
        capturer,
        0,
        torch.tensor([[5, 6]], dtype=torch.int32, device=device),
        b_slots,
    )
    prefix = (
        np.array([2]),
        np.array([0]),
        np.array([3]),
        prefix_slots([0, 1], 0, 3, 16),
    )
    b = _store_take(capturer, b_slots, [2], [3], [1], prefix=prefix)
    (r0, s0, cached), (r1, s1, new) = _segments(b)
    assert (r0, s0, r1, s1) == (2, 0, 2, 3)
    np.testing.assert_array_equal(cached, a.rows)
    np.testing.assert_array_equal(new[:, 0, :], [[5, 6]])


def test_a_long_prefix_is_gathered_in_chunks(monkeypatch):
    """Chunk edges inside a segment and between two leave the rows as they were."""
    capturer = RoutedExpertsCapturer(16, 1, 1, _device())
    capturer.buffer[:16, 0, 0] = torch.arange(100, 116, dtype=torch.int32)
    slots = torch.arange(14, 16, device=_device())
    prefix = tuple(np.array(v) for v in ([7], [0], [14], range(14)))
    whole = capturer.gather_step(slots, [7], [14], [2], prefix=prefix)
    monkeypatch.setattr(cap_mod, "GATHER_CHUNK_ROWS", 5)
    chunked = capturer.gather_step(slots, [7], [14], [2], prefix=prefix)
    assert chunked.rows.dtype == torch.int16
    assert chunked.rows.flatten().tolist() == list(range(100, 116))
    assert torch.equal(chunked.rows, whole.rows)
    assert chunked.offsets.tolist() == whole.offsets.tolist() == [0, 14, 16]


def test_gather_step_tags_every_segment_with_its_requests_epoch():
    """A cached-prefix segment carries the epoch of the request it belongs to,
    not of the batch position it lands at; untagged steps carry None."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=32, num_layers=1, top_k=2, device=device)
    slots = torch.tensor([4, 5], device=device)
    _capture(capturer, 0, torch.zeros((2, 2), dtype=torch.int32, device=device), slots)
    prefix = (np.array([2]), np.array([0]), np.array([2]), np.array([0, 1]))

    tagged = _store_take(
        capturer, slots, [1, 2], [7, 2], [1, 1], prefix=prefix, epochs=[0, 3]
    )
    np.testing.assert_array_equal(tagged.req_ids, [2, 1, 2])
    np.testing.assert_array_equal(tagged.epochs, [3, 0, 3])

    untagged = _store_take(capturer, slots, [1, 2], [7, 2], [1, 1], prefix=prefix)
    assert untagged.epochs is None


def test_bind_captures_the_ids_select_experts_returns():
    """A bound layer's `select_experts` records the ids it returns; one never
    bound is the class's method untouched. A second bind (a wake) does not
    wrap again."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device=device)
    topk_weights = torch.rand(1, 2, device=device)
    topk_ids = torch.tensor([[5, 6]], dtype=torch.int32, device=device)

    def select(layer, x, router_logits):
        return topk_weights, topk_ids

    unbound = SimpleNamespace(select_experts=select)
    layer = SimpleNamespace(
        prefix="model.layers.1.mlp.experts",
        top_k=2,
        quant_method=SimpleNamespace(select_experts=select),
    )
    capturer.bind(layer, 1)
    wrapped = layer.quant_method.select_experts
    capturer.bind(layer, 1)

    assert layer.quant_method.select_experts is wrapped
    assert unbound.select_experts is select
    with _forward(torch.tensor([3], device=device)):
        out = wrapped(layer, None, None)
    assert out == (topk_weights, topk_ids)
    assert capturer.buffer[3, 1].tolist() == [5, 6]


def test_maybe_capture_skips_an_unbound_layer():
    """Outside a forward, so reading slots would raise: it must not get that far."""
    layer = SimpleNamespace(top_k=2)
    maybe_capture_routed_experts(layer, torch.zeros((2, 2), dtype=torch.int32))


def test_moe_hook_writes_its_layer_at_this_forwards_slots():
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device=device)
    layer = SimpleNamespace(
        prefix="model.layers.1.mlp.experts", top_k=2, quant_method=_quant_method()
    )
    capturer.bind(layer, 1)
    with _forward(torch.tensor([3], device=device)):
        maybe_capture_routed_experts(
            layer, torch.tensor([[5, 6]], dtype=torch.int32, device=device)
        )
    assert capturer.buffer[3, 1].tolist() == [5, 6]
    assert (capturer.buffer[3, 0] == UNCAPTURED).all()


def _bound_layers(capturer, layer_ids):
    layers = {}
    for i in layer_ids:
        layers[i] = SimpleNamespace(
            prefix=f"model.layers.{i}.mlp.experts",
            top_k=capturer.top_k,
            quant_method=_quant_method(),
        )
        capturer.bind(layers[i], i)
    return layers


def _layer_ids(layer_id, num_tokens, device):
    ids = torch.arange(num_tokens * 2, dtype=torch.int32, device=device)
    return ids.reshape(num_tokens, 2) + 100 * layer_id


def test_the_last_moe_layer_writes_every_layer():
    """Dense layers (0 and 3 here) keep UNCAPTURED; the buffer is untouched
    until the last MoE layer, which writes them all."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=5, top_k=2, device=device)
    layers = _bound_layers(capturer, [1, 2, 4])
    slots = torch.tensor([6, 3], device=device)
    with _forward(slots):
        for i in (1, 2):
            maybe_capture_routed_experts(layers[i], _layer_ids(i, 2, device))
        assert (capturer.buffer == UNCAPTURED).all()
        maybe_capture_routed_experts(layers[4], _layer_ids(4, 2, device))
    rows = capturer.buffer[slots]
    for i in (1, 2, 4):
        assert torch.equal(rows[:, i], _layer_ids(i, 2, device))
    assert (rows[:, [0, 3]] == UNCAPTURED).all()
    assert (capturer.buffer[[0, 1, 2, 4, 5, 7, 8]] == UNCAPTURED).all()


def test_ids_in_a_buffer_every_layer_reuses_are_written_before_the_next_layer():
    """A fused shared expert's routes are rows of one prefilled buffer
    (`topk_meta_rows`): the next layer overwrites them."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=3, top_k=2, device=device)
    layers = _bound_layers(capturer, range(3))
    shared = torch.zeros((16, 3), dtype=torch.int32, device=device)
    slots = torch.tensor([6, 3], device=device)
    with _forward(slots):
        for i in range(3):
            shared[:2, :2] = _layer_ids(i, 2, device)
            maybe_capture_routed_experts(layers[i], shared[:2])
    for i in range(3):
        assert torch.equal(capturer.buffer[slots, i], _layer_ids(i, 2, device))


def test_a_whole_id_buffer_reused_by_a_later_layer_is_refused():
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device="cpu")
    layers = _bound_layers(capturer, range(2))
    ids = _layer_ids(0, 2, "cpu")
    with _forward(torch.tensor([0, 1])):
        maybe_capture_routed_experts(layers[0], ids)
        with pytest.raises(RuntimeError, match="one id buffer"):
            maybe_capture_routed_experts(layers[1], ids)


def test_interleaved_micro_batches_keep_their_own_routes():
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device=device)
    layers = _bound_layers(capturer, range(2))
    slots = torch.tensor([6, 3, 1], device=device)
    halves = (slots[:2], slots[2:])
    for i in range(2):
        for half, base in zip(halves, (0, 1000)):
            with _forward(half):
                ids = _layer_ids(i, len(half), device) + base
                maybe_capture_routed_experts(layers[i], ids)
    for half, base in zip(halves, (0, 1000)):
        for i in range(2):
            want = _layer_ids(i, len(half), device) + base
            assert torch.equal(capturer.buffer[half, i], want)


def test_a_forward_missing_a_layer_raises():
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device="cpu")
    layers = _bound_layers(capturer, range(2))
    slots = torch.tensor([0, 1])
    with _forward(slots):
        with pytest.raises(RuntimeError, match=r"layers \[0\] returned no routes"):
            maybe_capture_routed_experts(layers[1], _layer_ids(1, 2, "cpu"))
        maybe_capture_routed_experts(layers[0], _layer_ids(0, 2, "cpu"))
    with pytest.raises(RuntimeError, match="before its last MoE layer"):
        capturer.gather_step(slots, [1], [0], [2])
    # The next forward starts over.
    with _forward(slots):
        for i in range(2):
            maybe_capture_routed_experts(layers[i], _layer_ids(i, 2, "cpu"))
    assert capturer.gather_step(slots, [1], [0], [2]) is not None


def test_moe_outside_the_target_model_never_captures():
    """A drafter's MoE has a `layer_id` but is never bound."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device=device)

    class _DraftMoE:
        layer_id = 0

    with _forward(torch.tensor([0], device=device)):
        maybe_capture_routed_experts(
            _DraftMoE(), torch.tensor([[5, 6]], dtype=torch.int32, device=device)
        )
    assert (capturer.buffer == UNCAPTURED).all()


def _forward_metadata(monkeypatch, attn_metadata):
    from types import SimpleNamespace

    ctx = SimpleNamespace(attn_metadata=attn_metadata)
    monkeypatch.setattr(cap_mod, "get_forward_context", lambda: ctx)


def test_current_slot_mapping_reads_the_builder_metadata(monkeypatch):
    from types import SimpleNamespace

    slots = torch.tensor([3, 4])
    _forward_metadata(monkeypatch, SimpleNamespace(slot_mapping=slots))
    assert cap_mod.current_slot_mapping() is slots


@pytest.mark.parametrize("kind", ["none", "empty-dict", "per-layer-dict", "no-slots"])
def test_current_slot_mapping_refuses_without_one_slot_space(monkeypatch, kind):
    from types import SimpleNamespace

    attn_metadata = {
        "none": None,
        "empty-dict": {},
        "per-layer-dict": {
            "full_attn": SimpleNamespace(slot_mapping=torch.tensor([0, 1])),
            "gdn": SimpleNamespace(slot_mapping=torch.tensor([7, 8])),
        },
        "no-slots": object(),
    }[kind]
    _forward_metadata(monkeypatch, attn_metadata)
    with pytest.raises(RuntimeError, match="no single per-token slot_mapping"):
        cap_mod.current_slot_mapping()


def test_prefix_slots_match_gpu_formula():
    table = [4, 9, 2, 7]
    pos = torch.arange(50, dtype=torch.long)
    blocks = torch.tensor(table, dtype=torch.long)
    full = (blocks[pos // 16] * 16 + (pos % 16)).tolist()
    for lo, hi in ((0, 18), (5, 16), (15, 17), (16, 50), (33, 34)):
        assert prefix_slots(table, lo, hi, 16).tolist() == full[lo:hi]


def test_gather_step_drops_graph_pad_tail():
    """Graph-padded slot_mapping: only the step's real tokens are returned."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device=device)
    slots = torch.tensor([0, -1, -1], device=device)
    _capture(
        capturer,
        0,
        torch.tensor([[9, 8], [1, 2], [3, 4]], dtype=torch.int32, device=device),
        slots,
    )
    patch = _store_take(capturer, slots, [1], [0], [1])
    np.testing.assert_array_equal(patch.rows[:, 0, :], [[9, 8]])


def test_uncaptured_rows_are_minus_one():
    """Layers or slots no MoE layer wrote read back as UNCAPTURED, not expert 0."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device=device)
    slots = torch.tensor([0, 1], device=device)
    _capture(
        capturer,
        0,
        torch.tensor([[7, 8], [9, 10]], dtype=torch.int32, device=device),
        slots,
    )
    patch = _store_take(capturer, slots, [1], [0], [2])
    np.testing.assert_array_equal(patch.rows[:, 0, :], [[7, 8], [9, 10]])
    assert (patch.rows[:, 1, :] == UNCAPTURED).all()


def test_short_slot_mapping_raises_at_store():
    """A metadata builder exposing fewer slots than tokens is an error, not -1 rows."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=1, device=device)
    slots = torch.tensor([2], device=device)
    _capture(capturer, 0, torch.tensor([[5]], dtype=torch.int32, device=device), slots)
    with pytest.raises(
        RuntimeError, match="forwarded 3 tokens but its slot_mapping has 1"
    ):
        capturer.gather_step(slots, [1, 2], [0, 0], [2, 1])


@pytest.mark.parametrize("slot_count", [2, 4])
def test_capture_raises_when_topk_rows_and_slots_differ(slot_count):
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device="cpu")
    with pytest.raises(RuntimeError, match="routed 3 tokens"):
        _capture(
            capturer,
            0,
            torch.zeros((3, 2), dtype=torch.int32),
            torch.arange(slot_count),
        )


def test_capture_raises_when_fewer_columns_than_layer_top_k():
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=4, device="cpu")
    with pytest.raises(RuntimeError, match="top_k=4 with 3 top-k columns"):
        _capture(
            capturer,
            0,
            torch.zeros((1, 3), dtype=torch.int32),
            torch.tensor([0]),
            top_k=4,
        )


def test_capture_drops_fused_shared_columns_past_layer_top_k():
    """A top-2 layer with one fused shared column, in a buffer sized for a top-3
    layer: the shared id must not land in the third route column."""
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=3, device="cpu")
    slots = torch.tensor([1])
    _capture(capturer, 0, torch.tensor([[4, 7, 99]], dtype=torch.int32), slots, top_k=2)
    patch = _store_take(capturer, slots, [1], [0], [1])
    assert patch.rows[0, 0].tolist() == [4, 7, UNCAPTURED]


def test_empty_step_gathers_nothing():
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device="cpu")
    assert capturer.gather_step(torch.tensor([], dtype=torch.long), [], [], []) is None


def test_gathered_steps_are_independent():
    """A later gather neither replaces nor reorders an earlier one."""
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=1, device="cpu")
    _capture(capturer, 0, torch.tensor([[4]], dtype=torch.int32), torch.tensor([1]))
    a = capturer.gather_step(torch.tensor([1]), [1], [0], [1])
    _capture(capturer, 0, torch.tensor([[6]], dtype=torch.int32), torch.tensor([2]))
    b = capturer.gather_step(torch.tensor([2]), [2], [0], [1])
    assert b.req_ids.tolist() == [2]
    assert a.req_ids.tolist() == [1]
    assert a.rows[:, 0, 0].tolist() == [4]
    assert b.rows[:, 0, 0].tolist() == [6]


def test_gather_snapshots_slots_before_staging_reuse():
    """The next forward rewrites slot_mapping in place on the compute stream,
    behind the gather: the gathered rows are this step's."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=1, top_k=2, device=device)
    slots = torch.tensor([1], device=device)
    _capture(
        capturer, 0, torch.tensor([[7, 8]], dtype=torch.int32, device=device), slots
    )
    patch = capturer.gather_step(slots, [1], [0], [1])
    slots.fill_(2)
    _capture(
        capturer, 0, torch.tensor([[3, 4]], dtype=torch.int32, device=device), slots
    )
    np.testing.assert_array_equal(patch.rows.cpu()[:, 0, :], [[7, 8]])


def _prefix_batch(block_tables):
    from types import SimpleNamespace

    return SimpleNamespace(
        req_ids=[7, 9],
        block_tables=block_tables,
    )


def test_cached_prefix_slots_read_the_requests_own_table():
    req_ids, starts, lens, slots = cap_mod.batch_prefix_slots(
        _prefix_batch([[0], [5]]), [(1, 0, 4)], block_size=4
    )
    assert req_ids.tolist() == [9] and starts.tolist() == [0] and lens.tolist() == [4]
    assert slots.tolist() == [20, 21, 22, 23]


def test_cached_prefix_slots_refuse_a_dropped_block_table():
    """`ScheduledBatch` omits an empty table, which shifts every later row onto
    another request's blocks; the lookup refuses rather than read them."""
    with pytest.raises(RuntimeError, match="looked up by batch position"):
        cap_mod.batch_prefix_slots(_prefix_batch([[5]]), [(1, 0, 4)], block_size=4)


def test_reused_slot_keeps_dense_layers_uncaptured():
    """Layer 1 is dense: no request writes it, so a reused slot reads -1."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=3, top_k=2, device=device)
    slot = torch.tensor([3], device=device)
    for ids in ([[1, 2]], [[5, 6]]):  # request A, then B on the same slot
        for layer in (0, 2):
            _capture(
                capturer,
                layer,
                torch.tensor(ids, dtype=torch.int32, device=device),
                slot,
            )
    row = capturer.buffer[3].cpu().tolist()
    assert row == [[5, 6], [UNCAPTURED, UNCAPTURED], [5, 6]]


def test_capture_buffer_matches_its_budget():
    """The pool charge and the allocation come from one element type."""
    block_size, num_blocks, layers, top_k = 16, 3, 5, 4
    capturer = RoutedExpertsCapturer(
        num_slots=block_size * num_blocks,
        num_layers=layers,
        top_k=top_k,
        device="cpu",
    )
    assert capturer.buffer.dtype == cap_mod.CAPTURE_DTYPE
    assert capturer.buffer.nbytes == num_blocks * capture_bytes_per_kv_block(
        block_size, layers, top_k
    ) + capture_row_bytes(layers, top_k)


def test_capture_page_bytes_are_budgeted_per_block():
    item = cap_mod.CAPTURE_DTYPE.itemsize
    assert capture_bytes_per_kv_block(16, 58, 8) == 16 * 58 * 8 * item
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
        PAGED_CLASS,
        page_pool,
        plan_pools,
    )

    kv = page_pool(1024)
    capture = page_pool(capture_bytes_per_kv_block(16, 2, 2))
    plan = plan_pools([kv, capture], available_bytes=1024 * 10 + 256, max_num_seqs=1)
    assert plan.entry_bytes[PAGED_CLASS] == 1024 + capture_bytes_per_kv_block(16, 2, 2)


def test_lazy_wrapper_fused_moe_is_detected(monkeypatch):
    """`FusedMoE` is a LazyMoEWrapper in every mode, and the instances it makes
    are not isinstance(FusedMoE).

    Do not import ``atom.model_ops.moe``: FusedMoE pulls AITER, which needs a
    GPU (rocminfo) even to load the class.
    """
    import sys
    import types

    from torch import nn

    from atom.model_ops.fused_moe.routed_experts_capturer import is_fused_moe_module

    class InnerFusedMoE(nn.Module):
        pass

    class LazyMoEWrapper(InnerFusedMoE):
        def __new__(cls, *args, **kwargs):
            return InnerFusedMoE()

    fake_moe = types.ModuleType("atom.model_ops.moe")
    fake_moe.FusedMoE = LazyMoEWrapper
    monkeypatch.setitem(sys.modules, "atom.model_ops.moe", fake_moe)

    module = InnerFusedMoE()
    assert is_fused_moe_module(module)
    assert not isinstance(module, LazyMoEWrapper)
    assert not is_fused_moe_module(nn.Identity())


def test_is_fused_moe_module_undecorated_rejects_plain_modules(monkeypatch):
    import sys
    import types

    from torch import nn

    from atom.model_ops.fused_moe.routed_experts_capturer import is_fused_moe_module

    class FusedMoE(nn.Module):
        pass

    fake_moe = types.ModuleType("atom.model_ops.moe")
    fake_moe.FusedMoE = FusedMoE
    monkeypatch.setitem(sys.modules, "atom.model_ops.moe", fake_moe)

    assert is_fused_moe_module(FusedMoE())
    assert not is_fused_moe_module(nn.Identity())
    assert not is_fused_moe_module(nn.Linear(2, 2))


def test_in_place_slot_rewrite_between_forwards():
    """The staging slot buffer is rewritten in place between forwards; each
    forward's layers write and read that forward's slots."""
    device = _device()
    capturer = RoutedExpertsCapturer(num_slots=32, num_layers=3, top_k=2, device=device)
    staging = torch.tensor([0, 1, -1], device=device)
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32, device=device)
    for layer in range(3):
        _capture(capturer, layer, ids + 10 * layer, staging)
    first = _store_take(capturer, staging, [0], [0], [2])
    staging.copy_(torch.tensor([2, 3, -1], device=device))
    for layer in range(3):
        _capture(capturer, layer, ids + 100 + 10 * layer, staging)
    second = _store_take(capturer, staging, [0], [2], [2])
    for layer in range(3):
        np.testing.assert_array_equal(
            first.rows[:, layer], (ids[:2] + 10 * layer).cpu()
        )
        np.testing.assert_array_equal(
            second.rows[:, layer], (ids[:2] + 100 + 10 * layer).cpu()
        )
    # Pad slot (-1) lands in the sacrificial row, never a real slot.
    assert (capturer.buffer[4:32] == UNCAPTURED).all()


def test_apply_patch_extends_none_and_appends():
    routes = RequestRoutes(7)
    assert routes.rows is None
    first = np.arange(4, dtype=np.int16).reshape(2, 1, 2)
    routes.apply(0, first)
    np.testing.assert_array_equal(routes.rows, first)
    second = np.arange(4, 6, dtype=np.int16).reshape(1, 1, 2)
    routes.apply(2, second)
    assert routes.num_rows == 3
    np.testing.assert_array_equal(routes.rows, np.concatenate([first, second], axis=0))


def test_apply_patch_gap_raises():
    routes = RequestRoutes(7)
    routes.apply(0, np.zeros((2, 1, 1), dtype=np.int16))
    with pytest.raises(RuntimeError, match="positions 2..3 were never returned"):
        routes.apply(4, np.full((1, 1, 1), 5, dtype=np.int16))
    assert routes.num_rows == 2


def test_apply_patch_overlap_overwrites_and_keeps_high_water():
    routes = RequestRoutes(7)
    first = np.arange(6, dtype=np.int16).reshape(3, 1, 2)
    routes.apply(0, first)
    replacement = np.array([[[9, 8]]], dtype=np.int16)
    routes.apply(1, replacement)
    assert routes.num_rows == 3
    np.testing.assert_array_equal(routes.rows[1:2], replacement)
    np.testing.assert_array_equal(routes.rows[2:], first[2:])


def test_truncate_routed_experts_drops_tail():
    routes = RequestRoutes(7)
    routes.apply(0, np.arange(8, dtype=np.int16).reshape(4, 1, 2))
    routes.truncate(2)
    assert routes.rows.shape[0] == 2
    routes.truncate(0)
    assert routes.rows.shape == (0, 1, 2)


def test_finish_to_zero_rows_keeps_shape():
    """A one-token prompt that emits nothing still returns [0, layers, top_k]."""
    routes = RequestRoutes(7)
    routes.apply(0, np.zeros((1, 2, 2), dtype=np.int16))
    routes.finish(0)
    assert routes.outputs()["routed_experts"].shape == (0, 2, 2)
    assert routes.rows.dtype == np.int16


def test_apply_patch_deferred_overlap_keeps_prefix():
    """PP=1 deferred attach reports start = have-1; overwrite last row, keep prefix."""
    routes = RequestRoutes(7)
    first = np.arange(6, dtype=np.int16).reshape(3, 1, 2)
    routes.apply(0, first)
    nxt = np.array([[[90, 91], [92, 93]]], dtype=np.int16).reshape(2, 1, 2)
    routes.apply(routes.num_rows - 1, nxt)
    assert routes.num_rows == 4
    np.testing.assert_array_equal(routes.rows[:2], first[:2])
    np.testing.assert_array_equal(routes.rows[2:], nxt)


def test_apply_patch_does_not_alias_caller_array():
    routes = RequestRoutes(7)
    full = np.arange(12, dtype=np.int16).reshape(3, 2, 2)
    routes.apply(0, full)
    routes.apply(2, np.full((1, 2, 2), 99, dtype=np.int16))
    np.testing.assert_array_equal(full[2], [[8, 9], [10, 11]])
    np.testing.assert_array_equal(routes.rows[2], [[99, 99], [99, 99]])


def test_apply_patch_grows_capacity_across_many_decode_steps():
    routes = RequestRoutes(7)
    routes.apply(0, np.zeros((8, 2, 2), dtype=np.int16))
    for i in range(8, 64):
        routes.apply(
            routes.num_rows - 1,
            np.full((2, 2, 2), i, dtype=np.int16),
        )
    assert routes.num_rows == 64
    out = routes.rows
    assert out.shape == (64, 2, 2)
    np.testing.assert_array_equal(out[-2:], np.full((2, 2, 2), 63, dtype=np.int16))
    assert routes._buf.shape[0] >= 64


def _grown_routes(num_rows: int) -> RequestRoutes:
    routes = RequestRoutes(7)
    for i in range(num_rows):
        routes.apply(i, np.full((1, 4, 2), i, dtype=np.int16))
    return routes


def test_finished_routes_are_read_without_copying():
    routes = _grown_routes(9)
    routes.finish(7)
    first, second = routes.rows, routes.rows
    assert np.shares_memory(first, second)
    assert first.shape == (7, 4, 2)
    assert not first.flags.writeable


def test_finished_routes_pickle_without_the_spare_capacity():
    import pickle

    routes = _grown_routes(9)
    assert routes._buf.shape[0] > 9
    live = routes.rows.nbytes
    routes.finish(9)
    restored = pickle.loads(pickle.dumps(routes))
    assert restored._buf.nbytes == live
    np.testing.assert_array_equal(restored.rows, routes.rows)


def test_merge_routed_patches_keeps_segment_order_and_offsets():
    a = routes_patch((1, 0, np.full((2, 1, 2), 5)), to_rows=torch.from_numpy)
    rows = np.arange(8).reshape(4, 1, 2)
    b = routes_patch((1, 2, rows[:3]), (2, 0, rows[3:]))
    merged = merge_routed_patches([a, b])
    np.testing.assert_array_equal(merged.req_ids, [1, 1, 2])
    np.testing.assert_array_equal(merged.starts, [0, 2, 0])
    np.testing.assert_array_equal(merged.offsets, [0, 2, 5, 6])
    np.testing.assert_array_equal(merged.rows[2:], b.rows)
    assert isinstance(merged.rows, np.ndarray)
    alone = merge_routed_patches([a])
    assert isinstance(alone.rows, np.ndarray)
    np.testing.assert_array_equal(alone.rows, a.rows.numpy())
    assert merged.epochs is None


def test_merge_routed_patches_keeps_epochs_and_zero_fills_untagged_steps():
    held = routes_patch((1, 0, np.full((2, 1, 2), 5)))
    resumed = routes_patch((1, 0, np.full((3, 1, 2), 6)), epochs=[1])
    merged = merge_routed_patches([held, resumed])
    np.testing.assert_array_equal(merged.epochs, [0, 1])


def test_incremental_decode_payload_smaller_than_full_history():
    import pickle

    layers, top_k, ctx, batch = 48, 8, 512, 8
    full = {i: np.zeros((ctx, layers, top_k), dtype=np.int16) for i in range(batch)}
    patch = RoutedExpertsPatch(
        np.arange(batch),
        np.full(batch, ctx - 1),
        np.arange(batch + 1),
        np.zeros((batch, layers, top_k), dtype=np.int16),
    )
    full_size = len(pickle.dumps(full))
    patch_size = len(pickle.dumps(patch))
    assert patch_size * 20 < full_size


@pytest.mark.parametrize("in_kernel_routing", [True, False])
@pytest.mark.parametrize("capturing", [True, False])
def test_qwen4_exp_single_token_moe_captures_its_routes(
    monkeypatch, capturing, in_kernel_routing
):
    """Both batch-1 MoE branches capture the ids their kernel ran: the
    in-kernel routing's own ids, or `select_experts`'."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        q4 = load("atom.models.qwen4_exp")

    capturer = RoutedExpertsCapturer(num_slots=8, num_layers=2, top_k=2, device="cpu")
    kernel_ids = torch.tensor([[3, 1, 4]], dtype=torch.int32)
    selected_ids = torch.tensor([[2, 0, 4]], dtype=torch.int32)

    def kernel(x, topk_ids, *a, return_topk_ids=False, **kw):
        return (x, kernel_ids) if return_topk_ids else x

    monkeypatch.setattr(q4, "moe_decode_single_token", kernel)
    n = 5
    experts = SimpleNamespace(
        prefix="model.layers.1.mlp.experts",
        w13_weight=torch.zeros((n, 2)),
        w13_weight_scale=torch.zeros((n, 2)),
        w2_weight=torch.zeros((n, 2)),
        w2_weight_scale=torch.zeros((n, 2)),
        renormalize=True,
        scoring_func="softmax",
        use_grouped_topk=False,
        custom_routing_function=None,
        e_score_correction_bias=None,
        routed_scaling_factor=1.0 if in_kernel_routing else 2.0,
        top_k=2,
        topk_group=None,
        num_expert_group=None,
        shared_expert_scoring_func=None,
        global_num_experts=n,
        num_fused_shared_experts=1,
    )
    block = q4.Qwen4ExpSparseMoeBlock.__new__(q4.Qwen4ExpSparseMoeBlock)
    torch.nn.Module.__init__(block)
    block.experts = experts
    block.n_routed_experts = n - 1
    block._routes_in_kernel = None
    block._captures_routes = capturing
    # The out-of-kernel route's ids come from the layer's own select_experts,
    # which a bind wraps to record them.
    experts.quant_method = SimpleNamespace(
        select_experts=lambda layer, x, logits: (torch.ones((1, 3)), selected_ids)
    )
    if capturing:
        capturer.bind(experts, 1)
    x = torch.zeros((1, 2))
    with _forward(torch.tensor([6])):
        assert block._single_token_experts(x, torch.zeros((1, n))) is x
    assert block._routes_in_kernel is in_kernel_routing
    if capturing:
        ran = kernel_ids if in_kernel_routing else selected_ids
        assert capturer.buffer[6, 1].tolist() == ran[0, :2].tolist()
    else:
        assert (capturer.buffer == UNCAPTURED).all()


def test_muse_spark_refuses_capture_at_model_build():
    """Its MoE runs ``tokens * top_k`` top-1 slot rows, not one row a token."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        muse = load("atom.models.muse_spark.model")
    reason = muse._slot_moe_unsupported(
        SimpleNamespace(quant_method=SimpleNamespace()),
        SimpleNamespace(enable_return_routed_experts=True),
    )
    assert "--enable-return-routed-experts" in reason
