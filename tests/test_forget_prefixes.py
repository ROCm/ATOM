# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`forget_prefixes`: an idle server forgets its cached prefixes between two
benchmark runs, the index of a tier's state images included."""

import queue
from types import SimpleNamespace

from conftest import MockConfig

from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.state_offload import StateOffloadIndex


def _handler(scheduler):
    handler = EngineUtilityHandler.__new__(EngineUtilityHandler)
    handler.scheduler = scheduler
    handler.output_queue = queue.Queue()
    handler.label = "test"
    return handler


def test_the_index_forgets_every_image():
    index = StateOffloadIndex()
    for h in (3, 5, 8):
        index.note_stored(h)
    assert index.could_serve(5)
    assert index.forget_all() == 3
    assert not index.hashes and not index._hash_lru
    assert not index.could_serve(5)


def test_a_prompt_is_computed_again_after_the_command(seq_factory):
    config = MockConfig(
        num_kvcache_blocks=100, kv_cache_block_size=4, enable_prefix_caching=True
    )
    sched = Scheduler(config)
    prompt = list(range(1000, 1033))
    blocks = sched.block_manager
    first = seq_factory(prompt)
    blocks.allocate(first, 0)
    blocks.hash_blocks(first, len(prompt))
    blocks.deallocate(first)
    again = seq_factory(prompt)
    assert blocks.can_allocate(again, record=False) > 0
    index = StateOffloadIndex()
    index.note_stored(7)
    handler = _handler(SimpleNamespace(block_manager=blocks))
    blocks.state_offload, kept = index, getattr(blocks, "state_offload", None)
    try:
        reply = handler._handle_forget_prefixes({})
    finally:
        blocks.state_offload = kept
    assert reply == {"status": "success", "state_images_forgotten": 1}
    assert handler.output_queue.get_nowait() == ("UTILITY_RESPONSE", reply)
    assert blocks.can_allocate(seq_factory(prompt), record=False) == 0


def test_a_scheduler_without_blocks_answers():
    handler = _handler(None)
    assert handler._handle_forget_prefixes({})["state_images_forgotten"] == 0
