# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""PD disaggregation (one prefill and one decode server) for DeepSeek-V4.1 on
the SGLang plugin.

SGLang owns bootstrap, admission and the Mooncake KV manager; ATOM owns the
pool. The proxy pool's arena is a set of page-addressed regions (the
compressed KV sources and the index planes: SGLang page id == ATOM PAGE id)
and slot-addressed regions (the window rings, the compressor rings and the
cursor of one request: STATE slot == ``req_pool_idx``). This module declares
both to SGLang's KV manager:

- the page regions as the pool's KV buffers (``get_contiguous_buf_infos``), one
  entry per region, item length = bytes of one page;
- the slot regions as one ``StateType.REQUEST_ROW`` component, item length =
  bytes of one slot. SGLang's index payload for it is ``[req_pool_idx]`` on both
  sides, so the prefill slot is copied into the decode slot.

The decode server then starts the request with a plain DECODE row (SGLang's
PREBUILT batch runs no forward): the transferred cursor is what
``PagedAttentionCache.prepare_state`` reads. The V4.1 recipe has the launch
contract.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger("atom")

# Alignment filler the cache reports beside the data; nothing reads it.
_PADDING = ("page.padding", "state.padding")


# --- Launch contract ---


def pd_launch_refusals(disagg, memory, parallel, spec, sglang_envs=None) -> list:
    """What PD cannot run beside on this bridge; empty for a non-PD launch.

    DP attention, a MoE all-to-all backend and decode context parallelism stay
    refused for every launch by the caller; these are the PD-only ones."""
    mode = str(getattr(disagg, "disaggregation_mode", "null"))
    if mode == "null":
        return []
    backend = str(getattr(disagg, "disaggregation_transfer_backend", "mooncake"))
    staging = False
    if sglang_envs is not None:
        staging = bool(sglang_envs.SGLANG_DISAGG_STAGING_BUFFER.get())
    checks = (
        (f"transfer backend {backend} (mooncake only)", backend != "mooncake"),
        (
            "radix cache (launch both servers with --disable-radix-cache)",
            not memory.disable_radix_cache,
        ),
        (
            "--disaggregation-decode-enable-radix-cache",
            bool(getattr(disagg, "disaggregation_decode_enable_radix_cache", False)),
        ),
        ("speculative decoding", spec.speculative_algorithm is not None),
        ("pipeline parallelism (--pp-size > 1)", int(parallel.pp_size) != 1),
        (
            "--enable-pd-role-switch",
            bool(getattr(disagg, "enable_pd_role_switch", False)),
        ),
        (
            "--disaggregation-enable-kv-checksum",
            bool(getattr(disagg, "disaggregation_enable_kv_checksum", False)),
        ),
        ("SGLANG_DISAGG_STAGING_BUFFER", staging),
        ("HiSparse", bool(getattr(memory, "enable_hisparse", False))),
        (
            "--disaggregation-decode-enable-offload-kvcache",
            bool(
                getattr(disagg, "disaggregation_decode_enable_offload_kvcache", False)
            ),
        ),
        (
            (
                "a decode server without --disaggregation-decode-retraction-backup "
                "none (a retracted request must abort, not re-enter through EXTEND)"
            ),
            mode == "decode"
            and getattr(disagg, "disaggregation_decode_retraction_backup", None)
            != "none",
        ),
        (
            # The warm-up decodes on a slot that received no state.
            "a decode server without --skip-server-warmup",
            mode == "decode" and not _skips_warmup(),
        ),
        (
            # It has the KV ready before the decode slot is assigned, so a send
            # could reach a slot its previous request's last step still writes.
            "--optimistic-prefill-attempts above 0",
            int(getattr(disagg, "optimistic_prefill_attempts", 0) or 0) > 0,
        ),
    )
    return [f"PD disaggregation with {name}" for name, enabled in checks if enabled]


def _skips_warmup() -> bool:
    from sglang.srt.runtime_context import get_serving

    return bool(get_serving().skip_server_warmup)


def decode_extra_slots(disagg) -> int:
    """STATE slots a decode server's ``DecodeReqToTokenPool`` holds beyond
    ``max_running_requests``: SGLang's pre-allocation for requests in transfer,
    resolved by its argument hook before the pool is sized."""
    if str(getattr(disagg, "disaggregation_mode", "null")) != "decode":
        return 0
    return int(getattr(disagg, "disaggregation_decode_extra_slots", 0) or 0)


# --- Regions ---


def pd_regions(cache):
    """``(kv, state)``: named tensors of the arena's page-addressed and
    slot-addressed regions, in an order that depends on the geometry only.

    Every tensor is dense in its first dimension (one row per PAGE or slot)."""
    kv = [(f"page.{name}", t) for name, t in cache.page_regions if name not in _PADDING]
    for owner, planes in cache.index_planes.items():
        kv.extend((f"index.{owner}.{i}", plane) for i, plane in enumerate(planes))
    state = [(name, t) for name, t in cache.state_regions if name not in _PADDING]
    return kv, state


def _buf_infos(regions):
    ptrs, lens, items = [], [], []
    for name, t in regions:
        item = t.stride(0) * t.element_size()
        if not t.is_contiguous() or t.nbytes != t.shape[0] * item:
            raise RuntimeError(f"PD region {name} is not dense in its first dimension")
        ptrs.append(t.data_ptr())
        lens.append(t.nbytes)
        items.append(item)
    return ptrs, lens, items


def kv_buf_infos(pool):
    """The pool's KV buffers for SGLang's KV manager: one entry per page region."""
    cache = getattr(pool, "atom_cache", None)
    if cache is None or getattr(pool, "is_atom_v41_draft_proxy", False):
        # Nothing page-addressed to declare (the DSpark draft owns no bytes).
        return ([pool.raw_arena.data_ptr()], [pool.raw_arena.nbytes], [1])
    return _buf_infos(pd_regions(cache)[0])


def state_buf_infos(pool):
    """The slot regions, one item per STATE slot."""
    return _buf_infos(pd_regions(pool.atom_cache)[1])


def pd_kv_layout(pool) -> str:
    """The byte layout both PD peers must share; SGLang compares it at the
    handshake."""
    return pool.atom_cache.geometry.layout_id


def replace_state_components(kv_args, pool) -> None:
    """After SGLang's ``setup_state_kv_args``: drop the empty ``SWA`` component the
    proxy pool's base class registers (the window lives in the STATE ring) and
    declare the slot regions as ``REQUEST_ROW``."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import append_state_component

    fields = (
        "state_types",
        "state_data_ptrs",
        "state_data_lens",
        "state_item_lens",
        "state_dim_per_tensor",
        "state_conv_shard_groups",
        "state_slice_outer_counts",
        "state_layer_ids",
    )
    keep = [
        i
        for i, kind in enumerate(kv_args.state_types)
        if not (kind == StateType.SWA and not kv_args.state_data_ptrs[i])
    ]
    for field in fields:
        values = getattr(kv_args, field)
        setattr(kv_args, field, [values[i] for i in keep])
    ptrs, lens, items = state_buf_infos(pool)
    append_state_component(kv_args, StateType.REQUEST_ROW, ptrs, lens, items)
    logger.info(
        "ATOM V4.1 PD registered %d KV regions and %d request-row state regions",
        len(kv_args.kv_data_ptrs),
        len(ptrs),
    )


def restore_decode_capacity(cls) -> None:
    """A decode server's pre-allocation queue clamps its token capacity to the
    model runner's ``swa_max_total_num_tokens`` when the worker is hybrid-SWA
    and the allocator has no SWA tail pre-allocation. The proxy pool has no SWA
    token pool (the window is the STATE ring; the sizing reports 0 SWA tokens),
    so every request would be refused as exceeding a capacity of 0. Keep the
    full-token capacity SGLang passed in."""
    import inspect

    original = cls.__init__
    if getattr(original, "_atom_v41_pd", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if getattr(self.token_to_kv_pool, "is_atom_v41_proxy_pool", False):
            given = signature.bind(self, *args, **kwargs).arguments[
                "max_total_num_tokens"
            ]
            self.max_total_num_tokens = given

    init._atom_v41_pd = True
    cls.__init__ = init


def drop_host_rows_at_alloc(cls) -> None:
    """Drop a slot's host PAGE row (``HostPageRows``) when the decode server gives
    the slot to a new request. Elsewhere that request's EXTEND replaces the copy; a
    decode server runs none, and the copy's own check, the request id, passes when a
    client reuses its id."""
    from atom.plugin.sglang.deepseek_v41_bridge import forget_host_page_rows

    original = cls.alloc
    if getattr(original, "_atom_v41_pd", False):
        return

    @functools.wraps(original)
    def alloc(self, reqs):
        new = [not req.kv.holds_kv for req in reqs]
        slots = original(self, reqs)
        for slot, is_new in zip(slots or (), new):
            if is_new:
                forget_host_page_rows(slot)
        return slots

    alloc._atom_v41_pd = True
    cls.alloc = alloc


def install_v41_pd_patch() -> None:
    """Patch SGLang's PD state setup, the decode queue and the decode row pool for
    the V4.1 proxy pool (PD launches only)."""
    from sglang.srt.runtime_context import get_disagg

    if str(get_disagg().disaggregation_mode) == "null":
        return
    from sglang.srt.disaggregation import decode, prefill, utils

    original = utils.setup_state_kv_args
    if getattr(original, "_atom_v41_pd", False):
        return

    @functools.wraps(original)
    def setup(
        kv_args,
        token_to_kv_pool,
        draft_token_to_kv_pool=None,
        total_kv_layers=None,
        req_to_token_pool=None,
    ):
        original(
            kv_args,
            token_to_kv_pool,
            draft_token_to_kv_pool,
            total_kv_layers,
            req_to_token_pool,
        )
        if getattr(token_to_kv_pool, "is_atom_v41_proxy_pool", False):
            replace_state_components(kv_args, token_to_kv_pool)

    setup._atom_v41_pd = True
    utils.setup_state_kv_args = setup
    restore_decode_capacity(decode.DecodePreallocQueue)
    drop_host_rows_at_alloc(decode.DecodeReqToTokenPool)
    # Both modules imported the name already.
    prefill.setup_state_kv_args = setup
    decode.setup_state_kv_args = setup
    from atom.plugin.sglang.deepseek_v41_pd_verify import install_verify_hooks

    install_verify_hooks()
