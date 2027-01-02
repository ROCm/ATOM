# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse Spark's DFlash2 draft keeps its sliding window as per-request rings
(`atom/spec_decode/draft_window.py`): the geometry, the default, what refuses it,
what the pool no longer charges for it, and that the ring holds every row the
draft's block pass reads."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.sub_pool_spec import Pool
from atom.spec_decode import draft_window as dw
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS, DraftKvBuilder
from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

WINDOW_TOKENS = 2048  # DFlash2's sliding_window
SPEC_TOKENS = 7  # block_size 8 less the anchor
BLOCK = 64
MUSE = dw.DraftWindow(
    window=WINDOW_TOKENS,
    read_page=0,
    lookahead=2 * SPEC_TOKENS,
    block_size=BLOCK,
    by_default=True,
)
# Kept as per-request state: 4 extra blocks so a late prompt-end anchor covers
# every tail the 256-token chunk grid leaves (307 tokens >= 256).
MUSE_KEPT = dw.DraftWindow(
    window=WINDOW_TOKENS,
    read_page=0,
    lookahead=2 * SPEC_TOKENS,
    block_size=BLOCK,
    by_default=True,
    extra_blocks=4,
)


def _config(*, state=None, block=BLOCK, arch="DFlash2DraftModel", transfer=None):
    draft = SimpleNamespace(
        architectures=[arch], sliding_window=WINDOW_TOKENS, num_key_value_heads=8
    )
    spec = SimpleNamespace(
        draft_model_hf_config=draft, num_speculative_tokens=SPEC_TOKENS
    )
    return SimpleNamespace(
        speculative_config=spec,
        kv_cache_block_size=block,
        tensor_parallel_size=4,
        dspark=SimpleNamespace(draft_window_state=state),
        enable_rapidserve=False,
        enable_dp_attention=False,
        kv_transfer_config=transfer or {},
        decode_context_parallel_size=1,
        hf_config=SimpleNamespace(
            architectures=["MuseSparkForCausalLM"], model_type="muse_spark"
        ),
    )


# ── geometry ────────────────────────────────────────────────────────────────


def test_the_muse_ring_is_33_blocks_of_64():
    assert MUSE.read_tokens == 2048 + 14
    assert MUSE.ring_blocks == 33 and MUSE.ring_tokens == 33 * 64
    assert dw.windowed_draft(_config()) == MUSE


def test_the_kept_muse_ring_carries_the_late_anchor_blocks():
    assert MUSE_KEPT.ring_blocks == 37 and MUSE_KEPT.ring_tokens == 37 * 64
    assert MUSE_KEPT.late_anchor_tokens == 307
    assert MUSE_KEPT.late_anchor_tokens >= 256
    assert dw.draft_window(_config()) == MUSE_KEPT
    # The extra blocks scale with the block size so the late window stays >= 256.
    for block in (16, 32, 64, 128):
        window = dw.draft_window(_config(block=block))
        assert window.late_anchor_tokens >= 256, block
    assert dw.draft_window(_config(block=16)).extra_blocks == 16
    assert dw.draft_window(_config(block=64)).extra_blocks == 4


def test_late_anchor_blocks_keeps_the_two_block_floor():
    assert dw.late_anchor_blocks(MUSE_KEPT) == dw.LATE_ANCHOR_BLOCKS == 2


def test_the_muse_ring_at_the_16_token_block():
    window = dw.windowed_draft(_config(block=16))
    assert window.ring_blocks == 129 and window.ring_tokens == 2064
    # still room for the lookahead past the window
    assert window.ring_tokens >= WINDOW_TOKENS + window.lookahead
    kept = dw.draft_window(_config(block=16))
    assert kept.ring_blocks == 145 and kept.ring_tokens == 145 * 16
    assert kept.late_anchor_tokens == 259
    assert kept.late_anchor_tokens >= 256


def test_the_draft_reads_pages_of_the_scheduler_block():
    """The block pass indexes the table by `pos // page` with the page its cache
    is viewed in: the scheduler's block, and a row's read starts at the row."""
    assert MUSE.read_pages == BLOCK
    m31 = dw.DraftWindow(window=4096, read_page=16, lookahead=14, block_size=128)
    assert m31.read_pages == 16


def test_each_slot_has_its_own_33_entries_past_the_null_entry():
    assert MUSE.first_entry(0) == 1 and MUSE.first_entry(2) == 1 + 2 * 33
    assert MUSE.ring_starts(np.array([0, 2, -1])).tolist() == [1, 67, 0]
    blocks = np.arange(100)
    assert (MUSE.entry_offset(blocks) == blocks % 33).all()


# ── which drafts, and when ──────────────────────────────────────────────────


def test_the_dflash2_draft_is_a_windowed_draft():
    assert dw.windowed_draft(_config()) is not None
    assert dw.windowed_draft(_config(arch="K3DSparkModel")) is None


def test_muse_keeps_the_ring_unless_told_not_to():
    assert dw.draft_window(_config()) == MUSE_KEPT
    assert dw.draft_window(_config(state=True)) == MUSE_KEPT
    assert dw.draft_window(_config(state=False)) is None


def test_the_muse_late_window_is_read_for_a_kept_ring_only():
    assert dw.late_anchor_tokens(_config()) == 307
    assert dw.late_anchor_tokens(_config(state=True)) == 307
    assert dw.late_anchor_tokens(_config(state=False)) == 0


def test_minimax_still_keeps_pages_unless_asked():
    m3 = _config(arch="DSparkMiniMaxDraftModel")
    assert dw.draft_window(m3) is None
    m3.dspark.draft_window_state = True
    assert dw.draft_window(m3) is not None


@pytest.mark.parametrize("block", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "transfer",
    [
        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
        {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
    ],
    ids=["producer", "consumer"],
)
def test_minimax_pd_keeps_the_two_late_anchor_blocks(block, transfer):
    """MiniMax-M3.1's P/D ring keeps main's `LATE_ANCHOR_BLOCKS` (2) on both
    sides whatever the block size; only the offload-only Muse ring scales its
    extra blocks (`late_anchor_blocks`)."""
    config = _config(
        arch="DSparkMiniMaxDraftModel", state=True, block=block, transfer=transfer
    )
    window = dw.windowed_draft(config)
    kept = dw.draft_window(config)
    assert dw.LATE_ANCHOR_BLOCKS == 2
    assert window.extra_blocks == 0
    assert kept.extra_blocks == dw.LATE_ANCHOR_BLOCKS == 2
    base = -(-window.read_tokens // block)
    assert kept.ring_blocks == base + 2
    if block < 128:
        # The pre-PR geometry `late_anchor_blocks` would have grown it here.
        assert dw.late_anchor_blocks(window) > 2
        assert kept.ring_blocks < base + dw.late_anchor_blocks(window)


def test_a_ring_is_a_state_holder_for_the_engine():
    from atom.model_engine.per_request_state import holds_per_request_state

    assert holds_per_request_state(_config())
    assert not holds_per_request_state(_config(state=False))


STORE = {"kv_connector": "mooncake_store", "kv_role": "offload"}


def test_muse_keeps_its_ring_under_the_mooncake_store():
    """The Store's state tier moves the ring beside the PAGE chunks."""
    for transfer in (
        STORE,
        {"kv_connector": "multi", "connectors": [STORE]},
    ):
        config = _config(transfer=transfer)
        assert dw.draft_window_refusal(config) is None
        assert dw.draft_window(config) == MUSE_KEPT
        config.dspark.draft_window_state = True
        assert dw.draft_window(config) == MUSE_KEPT


@pytest.mark.parametrize(
    ("transfer", "why"),
    [
        (
            {"kv_connector": "lmcache_offload", "kv_role": "offload"},
            "cannot keep the window",
        ),
        ({"kv_connector": "mooncake", "kv_role": "kv_producer"}, "not P/D over"),
        ({"kv_connector": "moriio", "kv_role": "kv_consumer"}, "not P/D over"),
        (
            {
                "kv_connector": "multi",
                "connectors": [STORE, {"kv_connector": "mooncake"}],
            },
            "not P/D over mooncake",
        ),
        ({"kv_connector": "multi", "connectors": []}, "topology is unparsed"),
    ],
    ids=["lmcache", "pd", "moriio", "store-plus-pd", "empty-multi"],
)
def test_muse_under_a_transport_that_cannot_move_the_ring_keeps_pages(transfer, why):
    """LMCache would hand back a hit without the ring and no P/D transport has
    been taught Muse's: the default quietly keeps pages and an explicit request is
    refused at startup."""
    config = _config(transfer=transfer)
    assert dw.draft_window(config) is None
    assert why in dw.draft_window_refusal(config)
    from atom.config import DSparkConfig

    dspark = DSparkConfig.from_dict({"draft_window_state": True})
    with pytest.raises(ValueError, match="draft_window_state:"):
        dspark.validate_draft_window(config)
    DSparkConfig().validate_draft_window(config)  # unset: nothing to refuse


def test_muse_refuses_the_store_under_pipeline_parallelism():
    config = _config(transfer=STORE)
    config.pipeline_parallel_size = 2
    assert "pipeline parallelism" in dw.draft_window_refusal(config)
    assert dw.draft_window(config) is None
    # With no transport there is nothing to move: pipeline stages are not the Store's.
    config.kv_transfer_config = {}
    assert dw.draft_window_refusal(config) is None


def test_muse_keeps_pages_under_dp_attention_unless_asked():
    config = _config()
    config.enable_dp_attention = True
    assert dw.draft_window(config) is None
    config.dspark.draft_window_state = True
    assert dw.draft_window(config) == MUSE_KEPT


def test_muse_refuses_rapidserve():
    config = _config()
    config.enable_rapidserve = True
    assert "RapidServe" in dw.draft_window_refusal(config)
    assert dw.draft_window(config) is None


def test_minimax_connectors_are_judged_as_before():
    store = {"kv_connector": "mooncake_store", "kv_role": "offload"}
    m3 = _config(arch="DSparkMiniMaxDraftModel", state=True, transfer=store)
    assert dw.draft_window_refusal(m3) is None


def test_the_default_config_has_no_choice_made():
    from atom.config import DSparkConfig

    assert DSparkConfig().draft_window_state is None
    assert (
        DSparkConfig.from_dict({"draft_window_state": False}).draft_window_state
        is False
    )


# ── what the pool charges ───────────────────────────────────────────────────


class _Binding:
    def __init__(self, layer_num, page_tokens=None):
        self.layer_num, self.page_tokens = layer_num, page_tokens


def _draft_pool():
    # one TP4 rank of the DFlash2 draft: 5 layers, 8 KV heads / 4, bf16
    return MhaKvPool(
        layers=5,
        block_size=BLOCK,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype=torch.bfloat16,
    )


def test_the_draft_no_longer_adds_a_page_share_to_every_block():
    """Pages: 327,680 B on every block of the full pool. The ring: a state class
    of 33 of those entries a request, and nothing in the paged allocation."""
    runner = SimpleNamespace(
        config=SimpleNamespace(decode_context_parallel_size=1, max_num_seqs=13),
        device=torch.device("cpu"),
        block_size=BLOCK,
    )
    paged = DraftKvBuilder(runner, (lambda **_: None), block_size=BLOCK)
    paged._kv_pool = _draft_pool()
    [page] = paged.sub_pool_specs()
    assert page.pool is Pool.PAGE and page.entry_bytes == 327_680

    ring = DraftWindowStateBuilder(runner, (lambda **_: None), MUSE)
    ring._kv_pool = _draft_pool()
    [state] = ring.sub_pool_specs()
    assert state.pool is Pool.STATE and state.name == STATE_SLOT_CLASS
    assert state.entry_bytes == 33 * 327_680
    assert ring.paged_pool_bytes(10_000) == 0
    # the full pool's block: 16 fp8 layers' 524,288 B alone, not 851,968 with it
    assert 524_288 + page.entry_bytes == 851_968
    kept = DraftWindowStateBuilder(runner, (lambda **_: None), MUSE_KEPT)
    kept._kv_pool = _draft_pool()
    [state] = kept.sub_pool_specs()
    assert state.entry_bytes == 37 * 327_680
    assert kept.state_transfer().paged_layout_id == "dspark-window-v1:w2048r37"


def test_a_ring_is_sized_for_pages_of_the_scheduler_block():
    runner = SimpleNamespace(
        config=SimpleNamespace(decode_context_parallel_size=1, max_num_seqs=13),
        device=torch.device("cpu"),
        block_size=BLOCK,
    )
    ring = DraftWindowStateBuilder(runner, (lambda **_: None), MUSE)
    ring._kv_pool = _draft_pool()
    ring._pool_rows = {DRAFT_KV_ROWS: {_Binding(n): n for n in range(5)}}
    ring.allocate_per_req_cache({STATE_SLOT_CLASS: 4})
    assert ring.kv_pool.entries == 1 + 4 * 33
    # a layer bound to another page would be read at the wrong stride
    ring._pool_rows = {DRAFT_KV_ROWS: {_Binding(0, 16): 0}}
    with pytest.raises(ValueError, match="sized for 64"):
        ring.allocate_per_req_cache({STATE_SLOT_CLASS: 4})


# ── the ring holds what the block pass reads ────────────────────────────────


def _step(window, state, end, length, slot, anchor_back):
    """One request's step over positions [end - length, end): write the kept rows
    to the ring, then read what the draft's block pass reads at the anchor
    `anchor_back` rows before `end`. `state` maps ring slot -> position held."""
    positions = np.arange(end - length, end)
    row_seq = np.zeros(length, dtype=np.int64)
    ring_slots = window.context_slots(
        positions, row_seq, np.array([end]), np.array([slot])
    )
    for pos, at in zip(positions, ring_slots):
        if at >= 0:
            state[int(at)] = int(pos)
    anchor = end - 1 - anchor_back
    # block row 0 sits at anchor + 1; it reads [row - window + 1, prefix) below it
    prefix = anchor + 1
    lo = max(0, prefix - window.window + 1)
    first = window.first_entry(slot)
    for pos in range(lo, prefix):
        entry = first + window.entry_offset(pos // window.block_size)
        at = entry * window.block_size + pos % window.block_size
        assert state.get(at) == pos, (end, anchor, pos)


@pytest.mark.parametrize("block", [64, 16])
def test_the_ring_holds_every_row_a_block_pass_reads(block):
    """A long prompt in chunks, then decode steps that verify 8 rows and accept
    a random prefix of them: at every anchor the window is still in the ring,
    and rejected rows written past it never overwrite one."""
    window = dw.draft_window(_config(block=block))
    state = {}
    rng = np.random.default_rng(7)
    end = 0
    while end < 9_000:
        chunk = min(3_000, 9_000 - end)
        end += chunk
        _step(window, state, end, chunk, slot=2, anchor_back=0)
    committed = end
    for _ in range(400):
        # a verify step writes 8 rows [committed, committed + 8) and commits the
        # first `accepted` of them; the draft then anchors at the last committed row
        accepted = int(rng.integers(1, SPEC_TOKENS + 2))
        _step(window, state, committed + 8, 8, 2, anchor_back=8 - accepted)
        committed += accepted


def test_a_short_prompt_reads_from_position_zero():
    state = {}
    _step(MUSE, state, 100, 100, slot=0, anchor_back=0)
    _step(MUSE, state, 101, 1, slot=0, anchor_back=0)


def test_two_requests_never_share_a_ring_entry():
    a = MUSE.context_slots(
        np.arange(5_000), np.zeros(5_000, np.int64), np.array([5_000]), np.array([0])
    )
    b = MUSE.context_slots(
        np.arange(5_000), np.zeros(5_000, np.int64), np.array([5_000]), np.array([1])
    )
    a, b = a[a >= 0], b[b >= 0]
    assert len(a) == len(b) == MUSE.ring_tokens
    assert not set(a.tolist()) & set(b.tolist())
