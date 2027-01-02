# SPDX-License-Identifier: MIT
"""Run DeepSeek-V4.1 (CSA2) on vLLM's plugin path against a proxy KV cache.

vLLM owns block allocation and hands a backend a block table; V4.1's paged
runtime owns a pool whose geometry no vLLM KV-cache spec can describe -- 40
layers of window ring, two compression ratios, an FP8 index plane, an Engram
cursor, and a per-request STATE region whose size scales with concurrency
rather than with history. The bridge reconciles the two the way the V4 bridge
does: declare one fake attention layer whose ``FullAttentionSpec`` is a byte
arena (uint8, one head, a synthetic ``head_size``), let vLLM size and allocate
it, then carve V4.1's own planes out of that storage.

Two things make V4.1 simpler than V4 here, and one makes it harder.

Simpler: V4.1's PAGE size and vLLM's block size are both 256, so a vLLM block
id *is* a V4.1 page id -- no remapping, and the block table rows go straight
into ``RequestSpan.block_ids``. And V4.1 binds no per-layer cache: the cache
and the step travel on the metadata object every layer reads out of ATOM's
forward context, so there is nothing to rebind per module.

Harder: the pool holds two currencies in one contiguous region. PAGE bytes
scale with history (``geometry.paged_bytes`` per page); STATE bytes scale with
in-flight requests (``geometry.state_bytes`` per slot), and
``V41PoolGeometry.window()`` derives the ring's start from the *absolute* end
of the paged extent, so the two cannot be separate allocations. vLLM only
knows how to size a per-block quantity, so the STATE region is bought as a
tail of extra blocks that the KV-cache manager is then told not to hand out --
see ``deepseek_v41_state_reserve_patch``, which reduces ``num_blocks`` by
``v41_proxy_state_reserve_blocks()`` while leaving the tensor's byte size
alone. ``bind_deepseek_v41_proxy_cache`` re-checks that arithmetic against the
tensor it actually got, so a missing patch fails loudly instead of silently
overlapping PAGE and STATE.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec

logger = logging.getLogger(__name__)

# The one fake layer vLLM sees. Named under `model.layers.0.` so vLLM's own
# layer-name parsing (which expects a `layers.<idx>` segment) keeps working.
ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME = "model.layers.0.atom_deepseek_v41_proxy"
# V4.1's PAGE is 256 tokens. vLLM's block size is forced to the same number
# (`get_supported_kernel_block_sizes`), which is what makes a vLLM block id and
# a V4.1 page id the same id.
ATOM_DEEPSEEK_V41_BLOCK_SIZE = 256
# EntryMajorArena retypes carved planes (uint8 -> bf16 / fp8 / fp32), so the
# region it is handed has to start on a boundary every one of those dtypes can
# address.
ATOM_DEEPSEEK_V41_PROXY_ALIGNMENT = 256

_V41_ARCHITECTURES = ("DeepseekV41ForCausalLM",)
_V41_MODEL_TYPE = "deepseek_v41"

# Model path -> normalized text config. `atom.config.get_hf_config` reads and
# normalizes the checkpoint's config.json; doing that once per process keeps
# the sizing helpers below cheap enough to call from a patch.
_V41_TEXT_CONFIG_CACHE: dict[str, object] = {}


def is_deepseek_v41_model_config(model_config) -> bool:
    """Whether this model config describes a DeepSeek-V4.1 checkpoint.

    The one rule, so that everything keyed on "is this V4.1" answers the same
    way. It used to be asked in several places with different rules -- some
    reading ``architectures``, some also accepting ``model_type`` -- and the
    disagreement had a shape: a config carrying only the type got its STATE
    tail reserved out of the pool by the patch that uses the generous rule,
    and none of the refusals keyed on the strict one.

    Architectures first, because that is what the registry dispatched on, then
    ``model_type``: the AutoConfig shim in ``atom.plugin.vllm.register`` is
    what supplies the architectures, and a config built by another route may
    carry only the type. Both are read off the object itself or off its
    ``hf_config``, since callers hold one or the other.
    """
    if model_config is None:
        return False
    for source in (model_config, getattr(model_config, "hf_config", None)):
        if source is None:
            continue
        architectures = getattr(source, "architectures", None) or ()
        if any(str(arch) in _V41_ARCHITECTURES for arch in architectures):
            return True
        if str(getattr(source, "model_type", "")) == _V41_MODEL_TYPE:
            return True
    return False


def is_deepseek_v41_vllm_config(vllm_config) -> bool:
    """Whether this vLLM config is serving a DeepSeek-V4.1 checkpoint."""
    return is_deepseek_v41_model_config(getattr(vllm_config, "model_config", None))


def v41_text_config(vllm_config):
    """The normalized V4.1 text config, from the checkpoint.

    Not ``vllm_config.model_config.hf_config``, and this was measured rather
    than assumed. Going through vLLM's own ``ModelConfig`` -- which is what a
    worker gets -- leaves the shim carrying ``text_config=None`` and no
    ``vision_config`` at all: vLLM rebuilds it for the fields it reads and
    does not preserve the nested blocks. ``normalize_hf_config`` needs both,
    so the resolved object cannot be normalized, whatever is done to the
    shim's serialization. (Direct ``AutoConfig.from_pretrained`` does keep
    them, which is why this looks workable until a worker starts.)

    The consequence is that ``--hf-overrides`` cannot reach ATOM's schema on
    this path. It is refused at startup rather than dropped --
    ``enforce_deepseek_v41_constraints`` -- so an operator who passes one is
    told, instead of being served a model that quietly ignores it.

    ``atom.config.get_hf_config`` is the single authority for the
    normalization, and the runtime model is constructed from the same object.
    """
    from atom.config import get_hf_config

    model = str(vllm_config.model_config.model)
    config = _V41_TEXT_CONFIG_CACHE.get(model)
    if config is None:
        config = get_hf_config(model)
        _V41_TEXT_CONFIG_CACHE[model] = config
    return config


def _build_v41_pool_geometry(
    hf_config,
    block_size: int,
    *,
    kv_dtype: str,
    speculative_tokens: int,
    index_fp4: bool,
    index_layout: str | None,
):
    """The CSA2 pool geometry, from core's single authority.

    This was a copy of the arithmetic core runs inside
    `DeepseekV41MetadataBuilder.__init__`, because core carried no seam to
    call. This branch adds one (`build_v41_pool_geometry`) and calls it, which
    is worth doing precisely here: the pool is declared twice, once by the
    scheduler that sizes the proxy allocation and once by the runtime that
    addresses it, and two different shapes mean vLLM allocates N bytes while
    the kernels read M -- pool corruption, not an exception. Every other
    duplication on this path fails loudly when it drifts; this one would not,
    so it gets a seam instead of a test comparing the two copies.
    """
    from atom.models.deepseek_v41.pool_geometry import build_v41_pool_geometry

    return build_v41_pool_geometry(
        hf_config,
        block_size,
        kv_dtype=kv_dtype,
        speculative_tokens=speculative_tokens,
        index_fp4=index_fp4,
        index_layout=index_layout,
    )


def v41_enable_dp_attention(vllm_config) -> bool:
    """True when vLLM serves DeepSeek-V4.1 under DP+EP with TP=1.

    vLLM DP+EP runs attention per DP rank (TP=1) and shards MoE experts across
    DP x TP; DeepSeek-V4.1's runtime validator and DP-aware MoE paths require
    ``enable_dp_attention=True`` in that layout.
    """
    parallel = vllm_config.parallel_config
    return bool(
        parallel.enable_expert_parallel
        and parallel.data_parallel_size > 1
        and parallel.tensor_parallel_size == 1
    )


def _gather_dp_running_tokens_and_prefill(
    parallel_config, running_tokens: int, is_prefill: bool
) -> tuple[np.ndarray, bool]:
    """Gather every DP rank's ``running_tokens`` and whether any DP rank is
    prefilling in one CPU all-reduce (no collective when ``dp_size == 1``)."""
    dp_size = parallel_config.data_parallel_size
    if dp_size <= 1:
        return np.asarray([running_tokens], dtype=np.int32), False
    table = np.zeros(dp_size + 1, dtype=np.int32)
    table[parallel_config.data_parallel_rank] = running_tokens
    table[dp_size] = int(is_prefill)
    import torch.distributed as dist
    from aiter.dist.parallel_state import get_dp_group

    dist.all_reduce(torch.from_numpy(table), group=get_dp_group().cpu_group)
    counts = table[:dp_size]
    any_prefill = bool(table[dp_size])
    return counts, any_prefill


def _running_tokens_are_unified(
    running_tokens_per_dp_rank: np.ndarray, *, any_rank_has_prefill: bool = False
) -> bool:
    """Whether every DP rank executes a uniform decode width (matching native
    ``forward_context.py``: equal per-rank token counts and no prefilling peer).

    Uses ``tolist().count(...)`` rather than ``np.all(arr == arr[0])`` to avoid
    per-step NumPy broadcast overhead on the forward hot path.
    """
    if running_tokens_per_dp_rank.size <= 1:
        return True
    if any_rank_has_prefill:
        return False
    counts = running_tokens_per_dp_rank.tolist()
    return counts.count(counts[0]) == len(counts)


def v41_kv_cache_dtype(vllm_config) -> str:
    """Map vLLM's ``--kv-cache-dtype`` onto ATOM's V4.1 pool dtype.

    Proxy sizing, runtime cache binding and KV transport use this spelling
    normalization. Explicit NVFP4 remains FP4 on every supported head count.
    FP8 denotes ATOM's MXFP8 source planes, not a vLLM FP8 page layout.
    """
    resolved = getattr(vllm_config, "_atom_v41_kv_cache_dtype", None)
    if resolved is not None:
        return resolved
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) if cache_config else None
    dtype = str(cache_dtype or "auto")
    if dtype == "nvfp4":
        resolved = "fp4"
    elif dtype in ("fp8", "fp8_e4m3"):
        resolved = "fp8"
    elif dtype in ("auto", "bfloat16", "float16"):
        resolved = "bf16"
    else:
        raise ValueError(
            "DeepSeek-V4.1 on the vLLM plugin supports --kv-cache-dtype "
            "auto/bfloat16/float16/fp8/fp8_e4m3/nvfp4; "
            f"got {dtype!r}"
        )
    try:
        vllm_config._atom_v41_kv_cache_dtype = resolved
    except AttributeError:  # pragma: no cover - frozen config
        pass
    return resolved


def v41_speculative_tokens(vllm_config) -> int:
    """Draft tokens a DSpark verify step carries, or 0 when not speculating.

    Read off vLLM's own speculative config, the way the V4 bridge reads it:
    the draft is proposed and its acceptance decided by vLLM, and what ATOM
    owns is the CSA2 state a verify step leaves behind.
    """
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return 0
    n = getattr(spec, "num_speculative_tokens", None)
    return int(n) if n else 0


def v41_proxy_geometry(vllm_config):
    """The ``V41PoolGeometry`` the proxy pool is sized and carved by.

    One authority for the whole bridge: the proxy layer's ``head_size``, the
    state reserve, and the ``PagedAttentionCache`` bound at cache-bind time all
    come from this object, so the bytes vLLM allocated and the bytes the
    kernels address can never disagree. Cached on the vLLM config because it is
    read once per forward-context build on the fallback path.
    """
    cached = getattr(vllm_config, "_atom_v41_geometry", None)
    if cached is not None:
        return cached
    geometry = _build_v41_pool_geometry(
        v41_text_config(vllm_config),
        ATOM_DEEPSEEK_V41_BLOCK_SIZE,
        kv_dtype=v41_kv_cache_dtype(vllm_config),
        # The draft width a verify step retains. It moves the geometry -- an
        # extra nextn layer, a window widened by it, and ring slack for the
        # writes a rejected prefix leaves behind.
        speculative_tokens=v41_speculative_tokens(vllm_config),
        index_fp4=False,
        # What `Config` resolves for an FP8 plane: its one ordering.
        index_layout=None,
    )
    try:
        vllm_config._atom_v41_geometry = geometry
    except AttributeError:  # pragma: no cover - frozen config
        pass
    return geometry


def v41_proxy_head_size(vllm_config) -> int:
    """Synthetic ``head_size`` that makes one proxy block hold one V4.1 PAGE.

    ``FullAttentionSpec.page_size_bytes`` is
    ``2 * block_size * num_kv_heads * head_size * itemsize``; with uint8 and one
    head that is ``512 * head_size``. V4.1's ``paged_bytes`` is a multiple of
    512 for every supported configuration, so this is exact rather than rounded
    up -- the ceiling is kept only so an unforeseen geometry over-allocates
    instead of under-allocating.
    """
    paged_bytes = int(v41_proxy_geometry(vllm_config).paged_bytes)
    return -(-paged_bytes // (2 * ATOM_DEEPSEEK_V41_BLOCK_SIZE))


def v41_proxy_page_size_bytes(vllm_config) -> int:
    """Bytes one proxy block occupies -- vLLM's per-block accounting unit."""
    return 2 * ATOM_DEEPSEEK_V41_BLOCK_SIZE * v41_proxy_head_size(vllm_config)


def v41_proxy_state_reserve_blocks(vllm_config) -> int:
    """Proxy blocks to withhold from vLLM so the STATE region has room.

    V4.1's pool is ``paged_extents(pages)[1] + num_slots * state_bytes`` bytes
    of one contiguous allocation, and only the first term is a per-block
    quantity vLLM can express. The second is bought as this many extra blocks
    at the tail of the same tensor, which the reserve patch then subtracts from
    the block count the KV-cache manager is allowed to hand out. Returns 0 for
    anything that is not V4.1, so the patch is a no-op for every other model.
    """
    if not is_deepseek_v41_vllm_config(vllm_config):
        return 0
    geometry = v41_proxy_geometry(vllm_config)
    num_slots = v41_num_state_slots(vllm_config)
    state_bytes = int(geometry.state_bytes) * num_slots
    page_size_bytes = v41_proxy_page_size_bytes(vllm_config)
    return -(-state_bytes // page_size_bytes)


def v41_scheduler_state_slots(vllm_config) -> int:
    """STATE slots the allocator may hand to requests: one per scheduled seq."""
    return max(1, int(vllm_config.scheduler_config.max_num_seqs))


def v41_num_state_slots(vllm_config) -> int:
    """Slots the STATE region holds: the scheduler's, and capture's beside them.

    Capture has to run on the serving cache. The cache object is one of the
    captured arguments of the attention break, so a forward that ran on the
    private scratch cache leaves that cache in the graph for the life of the
    entry -- measured as `step.running_tokens` frozen at the warmup's while the buffers
    the kernels write are the serving width.

    But the rows vLLM stages for warmup and capture are not requests. They
    never finish, so anything that lends them slots out of the scheduler's
    share is lending them permanently, and a pool sized at exactly
    `max_num_seqs` then has no room for a full batch: `_acquire` only protects
    the keys active in *this* step, so it evicted a request that was live but
    not scheduled that step, and the decode that followed found a reset cursor
    where its own state should be ("needs state at 912, found 1").

    Giving capture its own half removes the competition rather than refereeing
    it. The widest synthetic batch is one row per scheduled sequence, so the
    half is the same size; at 64 slots of 5.03 MiB that is 322 MiB against a
    184 GiB pool. Every site that sizes or addresses the region reads this, so
    the reserve cannot be present in the allocation and absent from the
    addressing.
    """
    return 2 * v41_scheduler_state_slots(vllm_config)


def v41_capture_state_slots(num_reqs: int, vllm_config) -> np.ndarray:
    """Slots for a synthetic batch's rows: the capture half, taken in order.

    Distinct by construction, and disjoint from anything the allocator can
    hand out, so a synthetic batch can neither collide with itself (which
    `begin_step` refuses) nor with a request in flight.
    """
    base = v41_scheduler_state_slots(vllm_config)
    if num_reqs > base:
        raise ValueError(
            f"DeepSeek-V4.1 synthetic batch has {num_reqs} rows, more than the "
            f"{base} STATE slots reserved for capture"
        )
    return np.arange(base, base + num_reqs, dtype=np.int32)


def _v41_staged_running_tokens() -> int:
    """The padded width this forward will run, as of staging time.

    Not from the forward context: vLLM sets that around the model call, and
    this runs before it, so `batch_descriptor` there is the previous step's or
    absent. Staging a 12-row step for a graph captured at 256 produced

        shape '[12, -1, 512]' is invalid for input of size 131072

    on the first replay -- the live step narrower than the buffers the
    captured kernels write.

    `InputBatch.num_tokens_after_padding` is what vLLM itself sizes the
    forward from, and the pass-through patch puts that batch within reach
    here, which is the same source rather than a second guess at it.
    """
    try:
        from atom.plugin.vllm.req_id_passthrough_patch import get_current_input_batch

        batch = get_current_input_batch()
    except Exception:  # noqa: BLE001
        return 0
    padded = getattr(batch, "num_tokens_after_padding", None)
    if padded is not None:
        return int(padded)
    return int(getattr(batch, "num_tokens", 0) or 0)


def _v41_capture_batch(snapshot, vllm_config, builder=None):
    """The synthetic batch vLLM is about to capture, declared for what it is.

    Two things it is not, and both have to be said or the step is refused:

    It has no history. vLLM's dummy metadata carries a nonzero computed-token
    count, so the rows arrive looking like decodes mid-sequence, and
    `prepare_state` then checks their cursors against a position no slot has
    ever held -- "Request 1 needs state at 2, found 0", during capture, before
    the server is up. Declared fresh, every row takes the reset path that the
    judge exempts by position, which is also what is true of them.

    Its rows are not requests. They take slots from the half the allocator
    never hands out, so a capture cannot evict a request in flight nor collide
    with one -- and they stay on the serving cache, because the scratch cache's
    addresses would be recorded into the graph for the life of the entry.
    """
    query_lens = np.asarray(snapshot.query_lens, dtype=np.int32)
    num_reqs = int(snapshot.num_reqs)
    context_lens = query_lens.astype(np.int64)
    block_tables = snapshot.block_rows
    slots = v41_capture_state_slots(num_reqs, vllm_config)
    if _v41_capture_is_a_verify_step(query_lens, vllm_config):
        # A verify bucket, and it has to be captured as one. Rows at position
        # 0 record the compressor's cold branch and the prefill FFN, while a
        # replayed verify step runs the warm branch and `decode_ffn` -- ATOM's
        # own capture entry says as much and starts its rows a full window in
        # (`backend.build_for_cudagraph_capture`). Mirror it: one window of
        # history, and one page id repeated to cover it, because naming
        # distinct pages makes the capture write to the ones the block pool
        # hands out first.
        start = int(builder.cache.geometry.window_size)
        context_lens = (start + query_lens).astype(np.int64)
        pages = -(-(start + int(query_lens.max())) // ATOM_DEEPSEEK_V41_BLOCK_SIZE)
        block_tables = tuple(np.zeros(pages, dtype=np.int32) for _ in range(num_reqs))
        _v41_prime_capture_cursors(builder, slots, start)
    return SimpleNamespace(
        is_dummy_run=False,
        req_ids=snapshot.req_ids,
        num_scheduled_tokens=query_lens,
        context_lens=context_lens,
        # Neither is tracked on this path, and neither has a reader here.
        # `is_final_chunk` feeds `step.request_finals`, whose only consumer is
        # `bounded_replay`, which the model wrapper forces off for V4.1 on the
        # plugin. `replaying` names the seqs whose forward starts below where
        # they resumed, which needs restored state -- and prefix caching, KV
        # connectors and bounded replay are all refused here, so nothing
        # resumes. None and {} are what core reads as "this frontend does not
        # track it", not placeholders.
        is_final_chunk=None,
        replaying={},
        state_slots_committed=slots,
        block_tables=block_tables,
        total_seqs_num=num_reqs,
        total_tokens_num=int(query_lens.sum()),
    )


def _v41_profile_capture_batch(snapshot, builder):
    """Preserve the FULL descriptor while addressing only private scratch."""
    profile = SimpleNamespace(**vars(snapshot))
    lengths = np.asarray(snapshot.query_lens, dtype=np.int32)
    spec = builder.geometry.speculative_tokens
    verifying = (
        spec > 0
        and lengths.size > 0
        and 1 < int(lengths.max()) <= spec + 1
        and int(lengths.min()) == int(lengths.max())
    )
    start = builder.geometry.window_size if verifying else 0
    profile.ends = start + lengths
    profile.block_rows = tuple(
        np.zeros(-(-int(end) // builder.block_size), dtype=np.int32)
        for end in profile.ends
    )
    return _v41_scheduled_batch(
        profile, slots=np.arange(snapshot.num_reqs, dtype=np.int32)
    )


def _v41_prime_capture_cursors(builder, slots, start) -> None:
    """Put the capture slots' cursors where the capture says its rows are.

    A row at position 0 is *fresh*: `prepare_state` resets its slot and the
    stale-state judge exempts it by that position. A verify capture cannot be
    at position 0 -- the tentative step refuses it, and the compressor would
    record its cold branch -- so its rows are judged like any decode's, and
    the slot still holds whatever the previous capture left in it:

        Request 0 needs state at 128, found 6

    These slots are the capture half of the slot space, which the allocator
    never hands out, so nothing else reads what is written here and no request
    in flight can be looking at it. Setting the frontier is what declaring the
    rows fresh does for a position-0 capture; the history columns are left as
    they are, because a capture's values are read and thrown away.
    """
    import torch

    cursor = builder.cache.cursor
    index = torch.as_tensor(np.asarray(slots), dtype=torch.long, device=cursor.device)
    cursor[index, 0] = int(start)


def _v41_capture_is_a_verify_step(query_lens, vllm_config) -> bool:
    """Whether this capture records a draft block's verification.

    Only a uniform multi-token bucket is one: that is the shape vLLM captures
    a FULL decode graph in when it speculates, and the only shape whose rows
    all fit the tentative staging.
    """
    speculative = v41_speculative_tokens(vllm_config)
    if not speculative or not query_lens.size:
        return False
    width = int(query_lens.max())
    return 1 < width <= speculative + 1 and int(query_lens.min()) == width


# The previous step's Engram fork, when it was left open for the layers to
# join themselves.
_V41_OPEN_ENGRAM_FORK = None


def _v41_join_covers_the_layers(*, capturing=False) -> bool:
    """Whether layer waits are outside an ordinary FULL capture.

    V2 prepares FULL capture with runtime mode NONE. Only the explicit
    builder capture flag distinguishes it from a breakable warmup; checking
    the runtime mode alone can leave an external event wait inside the graph.
    """
    if capturing:
        return False
    from atom.plugin.vllm.vllm_runtime import breakable_capture_enabled

    if not breakable_capture_enabled():
        return False
    try:
        from vllm.config import CUDAGraphMode
    except ImportError:
        return False
    from atom.plugin.vllm.req_id_passthrough_patch import get_current_cudagraph_mode

    mode = get_current_cudagraph_mode()
    return mode is not None and mode != CUDAGraphMode.FULL


def _v41_close_previous_engram_fork() -> None:
    """Join a fork the last step left to its layers.

    Every layer that ran has waited on its own event, but a forward that
    consumed only some of them leaves the rest outstanding. Closed at the top
    of the next step's staging, the first place after that forward that is
    outside any capture.
    """
    global _V41_OPEN_ENGRAM_FORK

    rows, _V41_OPEN_ENGRAM_FORK = _V41_OPEN_ENGRAM_FORK, None
    join = None if rows is None else getattr(rows, "join", None)
    if join is not None:
        join()


def _v41_stage_outside_forward(
    builder, model, vllm_config, snapshot, *, capturing, profiling=False
):
    """One CSA2 step, staged where no graph can capture it.

    `capturing` is vLLM telling us the batch is synthetic -- it called
    `build_for_cudagraph_capture` rather than `build`. That is a better signal
    than anything derivable from the batch: four earlier attempts to infer it
    (duplicate request ids, a startup-only window, a capture-active flag, a
    reserved slot range) were each wrong in a way that only showed up under
    load. Serving capture uses reserved STATE slots in the serving cache;
    private scratch addresses must not enter a graph used for real requests.
    Profiling FULL graphs are discarded before serving and instead prepare
    against private scratch, without binding vLLM's placeholder KV pool.

    Returns what the forward needs and nothing it can recompute, or None when
    there is no batch to stage.
    """
    if snapshot is None or snapshot.num_reqs == 0:
        return None
    # Before anything of this step is staged: the last one may have left its
    # Engram fork for its layers, and they write the same staging buffers.
    _v41_close_previous_engram_fork()
    num_reqs = int(snapshot.num_reqs)
    # `capturing` is vLLM calling `build_for_cudagraph_capture`, which it only
    # does for a FULL graph. A PIECEWISE capture comes through `build` like any
    # other step, so the batch has to be recognised rather than announced --
    # by the repeated placeholder request id, which real traffic cannot
    # produce because vLLM never schedules one request twice in a step.
    from atom.plugin.vllm.vllm_runtime import in_dummy_run

    # Three signals, union, because no one of them covers every synthetic
    # batch and each was measured to miss a different kind:
    #
    #   capturing          vLLM calling `build_for_cudagraph_capture`, exact,
    #                      but only for a FULL graph.
    #   in_dummy_run()     the window `_dummy_run` spans -- which the warmup
    #                      forward before a capture does not go through, and
    #                      that one arrived with `synthetic=False`, 64 rows
    #                      and one slot between them.
    #   repeated req_id    what that warmup forward does have. Real traffic
    #                      cannot produce it: vLLM never schedules a request
    #                      twice in one step.
    synthetic = capturing or in_dummy_run() or _v41_request_ids_are_synthetic(snapshot)
    if profiling:
        batch = _v41_profile_capture_batch(snapshot, builder)
    elif synthetic:
        batch = _v41_capture_batch(snapshot, vllm_config, builder)
    else:
        slots = _v41_request_state_slots(snapshot, vllm_config)
        batch = _v41_scheduled_batch(snapshot, slots=slots)
        _v41_invalidate_reowned_slots(
            builder.cache, slots, snapshot.req_ids, snapshot.num_computed
        )
    running_bs, prepare_kwargs = _v41_prepare_shape(
        snapshot,
        batch,
        _v41_prepare_kwargs(builder, batch, synthetic),
        capturing=capturing,
    )
    running_tokens = max(_v41_staged_running_tokens(), int(batch.total_tokens_num))
    # Fetched before `_prepare`, not after. `_prepare` begins the step: it
    # resets the slots this batch recycles and leaves the step on the cache.
    # Bailing out after that and letting the forward stage the step again cost
    # one cursor advance every time it happened, which is why a decode batch
    # drifted further behind its own position the longer a run went -- four
    # steps behind at request 146, ten by request 135 of the next run.
    input_ids = _v41_step_input_ids(running_tokens)
    if input_ids is None:
        return None
    if profiling:
        # Profiling graphs are discarded before serving. Their descriptor still
        # needs real decode/verify metadata, but never the placeholder KV slab.
        prepare_kwargs.update(
            cache_override=builder._capture_dummy_cache(1, running_bs, running_tokens),
            engram_live=False,
        )
    try:
        metadata, step_positions = builder._prepare(
            batch,
            running_bs,
            running_tokens,
            **prepare_kwargs,
        )
    except ValueError as exc:
        if "STATE slot" not in str(exc):
            raise
        # Not `... or ()`: these are numpy arrays on the scheduled path and an
        # array's truth value raises -- which is how this diagnostic died on
        # the one failure it exists to explain, for the second time today.
        committed = getattr(batch, "state_slots_committed", None)
        slots = [] if committed is None else [int(x) for x in committed]
        tables = getattr(batch, "block_tables", None)
        raise ValueError(
            f"{exc} -- synthetic={synthetic} capturing={capturing} "
            f"num_reqs={num_reqs} slots={slots[:8]} distinct={len(set(slots))} "
            f"cache_slots={getattr(builder.cache, 'num_slots', None)} "
            f"spans={0 if tables is None else len(tables)}"
        ) from exc
    if profiling:
        # As in core capture: retain the decode branch, skip host state lookup.
        metadata.dummy = True
    try:
        builder.prepare_model_inputs(input_ids, metadata)
    except ValueError as exc:
        if "needs state at" not in str(exc):
            raise
        _dump_v41_state_rows(snapshot, batch, builder, exc)
        raise
    # The Engram staging too, not just `prepare_model_inputs`. The cursor
    # advance rides on it (`EngramStaging.start` -> `_advance_cursor`), and the
    # forward's own call is skipped for a step staged here -- so leaving it
    # behind meant the cursor was never written, and the second decode of a
    # request found position 0 where it had reached 2.
    rows = getattr(metadata, "engram_embeddings", None)
    stage = getattr(rows, "stage", None)
    if stage is not None:
        stage()
        # Left open when the layers can join it themselves, which is what buys
        # the overlap: each waits on its own event where it needs the rows, so
        # the gather runs under the layers ahead of it rather than finishing
        # before the first one starts.
        if _v41_join_covers_the_layers(capturing=capturing):
            global _V41_OPEN_ENGRAM_FORK
            _V41_OPEN_ENGRAM_FORK = rows
        else:
            # Nothing covers a wait issued from inside this forward, so close
            # it here. A captured layer waiting on an event recorded outside
            # the capture is refused:
            #
            #     hipErrorStreamCaptureIsolation: dependency created on
            #     uncaptured work in another stream
            join = getattr(rows, "join", None)
            if join is not None:
                join()
    metadata.staged_outside_forward = True
    _v41_settle_tentative_step(builder, metadata, synthetic)
    return SimpleNamespace(
        metadata=metadata,
        positions=step_positions,
        running_bs=running_bs,
        running_tokens=running_tokens,
        capturing=synthetic,
        # The slots this step committed, carried out for the state
        # checkpoints. They belong to `batch`, not to this object, and the
        # checkpoint path reads them off `prepared`: without this field
        # `_v41_state_checkpoints_around_forward` returns at its own gate on
        # every step, so no checkpoint is ever planned, the blocks a save
        # ships stay the zeros they were allocated as, and the first hit that
        # resumes from one reports `needs state at N, found 0`. Nothing in
        # between logs a thing -- the save rides, the tier stores and the load
        # restores, all faithfully carrying zeros.
        state_slots_committed=list(batch.state_slots_committed),
    )


def _v41_settle_tentative_step(builder, metadata, synthetic) -> None:
    """Say who owns a tentative step's accepted prefix, or that nobody does.

    Called by both staging paths. It used to live inline in the builder one,
    and the in-forward fallback -- which reaches `_prepare` through the same
    `_v41_prepare_kwargs`, so it can produce a tentative step just as easily --
    did neither half. A tentative step left unsettled is not a silent loss:
    the cache refuses the *next* step while one is outstanding, so the failure
    surfaces a step later and somewhere else.
    """
    if not getattr(metadata.step, "tentative", False):
        return
    if synthetic:
        # A capture is staged tentatively so it records the verify branch, but
        # nothing will ever sample it, so nothing will commit its prefix --
        # and the cache refuses the next step while one is outstanding
        # ("Commit the accepted prefix before reusing or checkpointing
        # state"). Drop it here: a synthetic step's accepted prefix is not a
        # quantity that exists.
        metadata.cache.pending = None
        return
    # Held until the sampler says how much of the draft block survived. Set
    # after staging, not at `_prepare`: a step that raised on the way here
    # never reached the cache, and leaving a stale handle behind would commit
    # the wrong step's prefix.
    global _V41_PENDING_SPECULATIVE_STEP
    _V41_PENDING_SPECULATIVE_STEP = (builder, metadata)


def _v41_step_input_ids(running_tokens):
    """This step's token ids, from the batch vLLM is about to run.

    Engram hashes them, so they have to be the step's own. The builder runs
    inside `ModelState.prepare_attn`, which holds the `InputBatch` -- the
    pass-through patch exposes it, and without that patch there is nothing
    here to hash and the caller falls back.
    """
    try:
        from atom.plugin.vllm.req_id_passthrough_patch import get_current_input_batch

        batch = get_current_input_batch()
    except Exception:  # noqa: BLE001
        return None
    ids = getattr(batch, "input_ids", None)
    return None if ids is None else ids[:running_tokens]


class AtomDeepseekV41ProxyMetadataBuilder(AttentionMetadataBuilder):
    """Snapshot and prepare the step before entering the captured forward.

    The snapshot takes the exact sequence lengths and PAGE rows from the host
    where the host has them, and from the device otherwise
    (`snapshot_v41_batch`). ATOM's metadata builder then stages
    Engram rows, cursor advances and slot resets once, outside the graph. The
    forward consumes ``atom_v41_prepared`` and kernels read the persistent
    buffers refreshed here. Profiling FULL capture uses private scratch;
    serving capture uses the bound pool and reserved STATE slots.

    Single-token decode is the default FULL support. With speculation,
    ``get_cudagraph_support`` advertises uniform verify batches; non-uniform
    batches still use PIECEWISE.
    """

    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec) -> AttentionCGSupport:
        """`UNIFORM_BATCH` once a draft widens the decode step.

        vLLM reads this before any step runs and, when it speculates, refuses
        a FULL decode graph from a backend that claims only single-token
        decode -- and because this plugin is not fx-split, there is no
        PIECEWISE to fall back to, so the whole deployment drops to eager.
        What the wider claim asserts is still the same thing the narrow one
        did: the host-side state is staged outside the forward, once per step.
        A verify bucket is uniform by construction (vLLM captures one shape
        per `uniform_decode_query_len`), and a step that is not uniform --
        a batch mixing widths, or one whose drafts were dropped so a prefill
        could run -- is routed by vLLM to the non-uniform path rather than to
        this graph.
        """
        if v41_speculative_tokens(vllm_config):
            return AttentionCGSupport.UNIFORM_BATCH
        return cls._cudagraph_support

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.vllm_config = vllm_config
        self.device = device

    def build(
        self, common_prefix_len: int, common_attn_metadata, fast_build: bool = False
    ):
        if common_prefix_len:
            raise ValueError(
                "ATOM DeepSeek-V4.1 proxy does not support cascade attention"
            )
        return self._build_and_attach(common_attn_metadata, capturing=False)

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # vLLM calls this instead of `build` for the synthetic batch it is
        # about to capture a FULL graph from -- which is how the capture says
        # so, rather than this guessing from the batch's shape. Same staging,
        # into the same persistent buffers; only the STATE slots differ.
        return self._build_and_attach(common_attn_metadata, capturing=True)

    def _build_and_attach(self, common_attn_metadata, *, capturing):
        """Stage this step outside the captured region, and hand it over.

        vLLM calls a builder once per step, before `set_forward_context` and
        before the (possibly graph-wrapped) model forward. Staging here is what
        makes a captured graph correct: the cursor advance, the per-slot reset
        and the Engram rows all happen on host-decided values, and a captured
        forward replays without re-running any of it. The kernels that do get
        captured read the persistent `forward_vars` buffers this refreshes in
        place, so their addresses are stable and their contents are this step's.

        Returns the same `CommonAttentionMetadata`, now carrying
        `atom_v41_prepared`, which the forward consumes instead of staging
        again. An unbound profiling FULL capture still prepares private scratch
        here: its forward cannot fall back to host staging inside the graph.
        Other unbound warmup paths retain the eager/PIECEWISE scratch fallback.
        """
        if common_attn_metadata is None:
            return common_attn_metadata
        sfc = self.vllm_config.compilation_config.static_forward_context
        proxy = sfc.get(ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME)
        common_attn_metadata.atom_v41_snapshot = snapshot_v41_batch(
            common_attn_metadata,
            page_group=getattr(proxy, "_atom_v41_page_group_id", None),
        )
        owner = getattr(proxy, "atom_v41_owner", None)
        model = None if owner is None else owner.model
        builder = getattr(proxy, "_atom_v41_builder", None)
        if model is None or builder is None:
            return common_attn_metadata
        bound = bind_deepseek_v41_proxy_cache(model, builder, self.vllm_config)
        profiling = (
            not bound
            and capturing
            and getattr(proxy, "_atom_v4_profiling_kv_cache", False)
        )
        if not bound and not profiling:
            return common_attn_metadata
        if not capturing:
            _v41_store_last_steps_decode_keeps(
                self.vllm_config, common_attn_metadata.atom_v41_snapshot
            )
        prepared = _v41_stage_outside_forward(
            builder,
            model,
            self.vllm_config,
            common_attn_metadata.atom_v41_snapshot,
            capturing=capturing,
            profiling=profiling,
        )
        if prepared is not None:
            common_attn_metadata.atom_v41_prepared = prepared
        if not capturing:
            # State checkpoints, both directions, around the forward this
            # builder is staging for. Here because this runs once per step,
            # before `set_forward_context` and outside anything a graph
            # captures -- the same reason the rest of the staging is here.
            _v41_state_checkpoints_around_forward(
                self.vllm_config, common_attn_metadata, prepared
            )
        return common_attn_metadata


class AtomDeepseekV41ProxyBackend(AttentionBackend):
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name() -> str:
        return "ATOM_DEEPSEEK_V41_PROXY"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        # `kv_cache_spec` is passed positionally by vLLM 0.31
        # (`attention.py` and `composite.py` both call it with one argument)
        # and not at all before that, so it is accepted and defaulted rather
        # than required. V4.1 answers the same way either way: its PAGE is
        # 256 tokens whatever spec is asking, which is the whole reason the
        # proxy layer exists.
        return [ATOM_DEEPSEEK_V41_BLOCK_SIZE]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return ATOM_DEEPSEEK_V41_BLOCK_SIZE

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # Block-major: permuting the leading (2, num_blocks) pair puts one
        # block's bytes contiguous, which is what lets the flat view below be a
        # page-indexed arena rather than two interleaved halves.
        return (
            (1, 0, 2, 3, 4) if not include_num_layers_dimension else (1, 0, 2, 3, 4, 5)
        )

    @staticmethod
    def get_impl_cls():
        return nn.Identity

    @staticmethod
    def get_builder_cls():
        return AtomDeepseekV41ProxyMetadataBuilder

    @classmethod
    def full_cls_name(cls) -> tuple[str, str]:
        return (cls.__module__, cls.__qualname__)


class AtomDeepseekV41ProxyAttention(nn.Module, AttentionLayerBase):
    """The one layer vLLM sees, so it sizes and allocates V4.1's pool."""

    def __init__(self, prefix: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME):
        super().__init__()
        self.prefix = prefix
        self._atom_v41_proxy_layer = True
        self.kv_cache = torch.tensor([])
        self.impl = nn.Identity()
        # Marked for `_mark_v4_proxy_cache_mode`, which flips the flag below
        # around the memory profile. Without the attribute the layer is never
        # marked and the flag never leaves its default, so the bind cannot
        # tell a profiling pool from the serving one -- see the guard in
        # `bind_deepseek_v41_proxy_cache`.
        self._atom_v4_proxy_layer = True
        self._atom_v4_profiling_kv_cache = False
        # This layer's KV cache group, written by
        # `install_v41_kv_cache_group_ids`; the builder reads the step's PAGE
        # rows from the host rows of this group.
        self._atom_v41_page_group_id = None

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AtomDeepseekV41ProxyBackend

    def get_kv_cache_spec(self, vllm_config) -> KVCacheSpec:
        return FullAttentionSpec(
            block_size=ATOM_DEEPSEEK_V41_BLOCK_SIZE,
            num_kv_heads=1,
            head_size=v41_proxy_head_size(vllm_config),
            dtype=torch.uint8,
        )


def register_deepseek_v41_proxy_layer(
    vllm_config,
    layer_name: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
) -> AtomDeepseekV41ProxyAttention:
    """Put the proxy layer in vLLM's static forward context. Idempotent."""
    sfc = vllm_config.compilation_config.static_forward_context
    existing = sfc.get(layer_name)
    if isinstance(existing, AtomDeepseekV41ProxyAttention):
        return existing
    if existing is not None:
        raise ValueError(f"Duplicate layer name: {layer_name}")
    proxy = AtomDeepseekV41ProxyAttention(prefix=layer_name)
    sfc[layer_name] = proxy
    return proxy


def _v41_scheduled_request_count(common_attn_metadata) -> int:
    """How many rows of this batch are requests, padding excluded.

    vLLM sizes the metadata it hands a builder differently per graph mode:
    `DefaultModelState.prepare_attn` uses `num_reqs_after_padding` for a FULL
    graph and `num_reqs` for everything else. Taking the number off the
    metadata therefore means requests under PIECEWISE and requests-plus-
    padding under FULL.

    The padding rows carry no scheduled tokens, so `_prepare` drops them when
    it builds the step's spans -- and `advance_cursor` then writes
    `scheduled_bs` cursors into the *first* `scheduled_bs` slots, which are no
    longer the slots those spans belong to once a padding row sits among them.
    A live request's cursor was left at the step before its own, and the
    refusal arrived hundreds of tokens later: 1159 wanted, 1158 found, under
    FULL only, while PIECEWISE ran the whole dataset clean.

    The input batch knows the unpadded count. The metadata count is a fallback
    for synthetic preparation only: real staging also requires V2's persistent
    request mapping, and fails closed when that mapping is unavailable.
    """
    padded = int(common_attn_metadata.num_reqs)
    try:
        from atom.plugin.vllm.req_id_passthrough_patch import get_current_input_batch

        batch = get_current_input_batch()
    except Exception:  # noqa: BLE001
        return padded
    scheduled = getattr(batch, "num_reqs", None)
    return padded if scheduled is None else min(padded, int(scheduled))


def snapshot_v41_batch(common_attn_metadata, page_group=None):
    """Snapshot exact step metadata and V2's persistent request indices.

    Like native ATOM, from the host where the host is exact: the lengths once
    `serving_synchronously` says the host upper bound is the step's own, and the
    PAGE rows from the host rows of `page_group` (the proxy layer's KV cache
    group) when every row of the step is there. Otherwise each is read from
    the device, with a blocking copy. Request ids and STATE indices are
    already in batch order on the host; their copies must describe this same
    metadata preparation.
    """
    num_reqs = _v41_scheduled_request_count(common_attn_metadata)
    qsl = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].numpy()
    query_lens = (qsl[1:] - qsl[:-1]).astype(np.int32)

    input_batch = None
    try:
        from atom.plugin.vllm.req_id_passthrough_patch import get_current_input_batch

        input_batch = get_current_input_batch()
    # Synthetic preparation can use device metadata alone. Real staging still
    # requires the V2 request mapping and will reject its absence.
    except Exception:  # noqa: BLE001
        input_batch = None

    # One source for the arithmetic, always. `query_lens` comes from
    # `common_attn_metadata`, so `num_computed` is taken from there too rather
    # than from the persistent `input_batch`: the two are ordered
    # independently, and a KV connector parks requests
    # (WAITING_FOR_REMOTE_KVS) and re-admits them, which condenses the
    # persistent batch and can leave the two orderings a row apart. Pairing
    # one request's `num_computed` with another's `query_len` yields a span
    # whose position is some other request's, and the V4.1 state cursor --
    # which is checked exactly -- then refuses the forward.
    from atom.plugin.vllm.req_id_passthrough_patch import (
        host_block_rows,
        serving_synchronously,
    )

    seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
    if seq_lens_cpu is None or not serving_synchronously():
        seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].cpu()
    seq_lens_np = np.asarray(seq_lens_cpu[:num_reqs], dtype=np.int64)
    num_computed = seq_lens_np - query_lens

    block_table_np = None
    req_ids = None
    if input_batch is not None:
        # Two separate acquisitions, because the two live on different
        # runners. The V2 `InputBatch` has `req_ids` and no block table at
        # all; reading both under one `try` meant its perfectly good request
        # ids were thrown away with the failed block-table lookup, and slot
        # keying silently fell back to first-block ids -- on the runner V4.1
        # selects by default, so on every run.
        try:
            req_ids = list(input_batch.req_ids)[:num_reqs]
        except Exception:  # noqa: BLE001
            # The accessor is an ATOM patch over another engine's internals;
            # absent is the caller's ordinary "fall back" case.
            req_ids = None
        # Not V2's view: it reads the pool-wide table per element. This
        # step's rows come from `host_block_rows` below, or from a copy of
        # only the columns this step needs.
        host_table = (
            None
            if getattr(input_batch, "copies_whole_table", False)
            else getattr(input_batch, "block_table", None)
        )
        if host_table is not None:
            try:
                block_table_np = host_table[0].block_table.np
            except Exception:  # noqa: BLE001
                block_table_np = None
        if req_ids is not None:
            # Keyed on the ids above, so the orderings have to agree. A row
            # divergence is not a missing accessor: it would key the state
            # slot by one request and the position by another, which is wrong
            # output rather than a crash, so it has to reach the caller.
            _check_row_alignment(input_batch, num_computed, num_reqs)
    # `context_lens` in ATOM's batch protocol is the request's end position
    # after this step -- vLLM's `seq_lens`. It decides how many PAGE columns
    # are live.
    ends = (num_computed + query_lens).astype(np.int64)
    widths = [-(-int(end) // ATOM_DEEPSEEK_V41_BLOCK_SIZE) for end in ends]
    block_rows = None
    if block_table_np is None and page_group is not None and req_ids is not None:
        block_rows = host_block_rows(req_ids, page_group, widths)
    if block_rows is None:
        if block_table_np is None:
            # Only the columns this step reads. The whole table was being
            # copied and then sliced per request; its width is the pool's, not
            # this step's, so the copy was paying for every PAGE a request
            # could ever own rather than the ones it owns now.
            table = common_attn_metadata.block_table_tensor
            widest = max(widths, default=0)
            block_table_np = table[:num_reqs, : max(widest, 1)].cpu().numpy()
        block_rows = [
            tuple(int(block) for block in block_table_np[i, : widths[i]])
            for i in range(num_reqs)
        ]
    ids_from_patch = req_ids is not None
    if req_ids is None:
        # No pass-through patch: key on the request's first block, which vLLM
        # keeps for the request's lifetime.
        req_ids = [row[0] if row else -1 for row in block_rows]
    from vllm.config import CUDAGraphMode

    from atom.plugin.vllm.req_id_passthrough_patch import get_current_cudagraph_mode

    mapping = getattr(input_batch, "idx_mapping_np", None)
    state_slots = None if mapping is None else np.asarray(mapping)[:num_reqs].copy()
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_reqs_padded=int(getattr(input_batch, "num_reqs_after_padding", num_reqs)),
        max_query_len=getattr(common_attn_metadata, "max_query_len", None),
        full_graph=get_current_cudagraph_mode() == CUDAGraphMode.FULL,
        state_slots=state_slots,
        req_ids=req_ids,
        ids_from_patch=ids_from_patch,
        query_lens=query_lens,
        num_computed=num_computed,
        ends=ends,
        block_rows=block_rows,
        total_tokens=int(query_lens.sum()),
    )


def make_deepseek_v41_metadata_builder(atom_config, vllm_config, device):
    """Build ATOM's own V4.1 metadata builder against a shim model runner.

    ``DeepseekV41MetadataBuilder`` reads a handful of attributes off the ATOM
    ``ModelRunner`` it normally lives on, and allocates its fixed-address
    staging buffers into that runner's ``forward_vars``. None of that needs a
    runner, so hand it the attributes and an empty ``forward_vars`` dict.

    ``positions`` is seeded here rather than left to the builder because
    ``CommonAttentionBuilder.__init__`` does not create it and
    ``prepare_batch_step`` takes the dtype of its request-start array from it;
    int64 matches what native ATOM allocates.
    """
    from atom.plugin.vllm.v41_core_overrides import (
        VllmDeepseekV41MetadataBuilder,
    )
    from atom.plugin.vllm.vllm_runtime import graphs_enabled
    from atom.utils import CpuGpuBuffer

    max_num_batched_tokens = int(vllm_config.scheduler_config.max_num_batched_tokens)
    runner = SimpleNamespace(
        block_size=ATOM_DEEPSEEK_V41_BLOCK_SIZE,
        device=device,
        config=atom_config,
        v41_graphs_enabled=graphs_enabled(vllm_config),
        max_bs=max(1, int(vllm_config.scheduler_config.max_num_seqs)),
        max_num_batched_tokens=max_num_batched_tokens,
        forward_vars={
            "positions": CpuGpuBuffer(
                max_num_batched_tokens,
                dtype=torch.int64,
                device=device,
                pin_memory=torch.device(device).type != "cpu",
            )
        },
    )
    return VllmDeepseekV41MetadataBuilder(runner)


def bind_deepseek_v41_proxy_cache(
    model,
    builder,
    vllm_config,
    layer_name: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
) -> bool:
    """Carve V4.1's pool out of vLLM's proxy allocation. Idempotent.

    Returns False for an empty or explicitly marked profiling pool. The caller
    uses private scratch instead; profiling FULL must prepare that scratch
    before entering capture, not through the forward's host-staging fallback.
    """

    sfc = vllm_config.compilation_config.static_forward_context
    proxy = sfc.get(layer_name)
    if not isinstance(proxy, AtomDeepseekV41ProxyAttention):
        return False
    if not isinstance(proxy.kv_cache, torch.Tensor) or proxy.kv_cache.numel() == 0:
        return False
    if getattr(proxy, "_atom_v4_profiling_kv_cache", False):
        # The memory profile runs with a placeholder pool -- 64 blocks, where
        # the serving one has 246218 -- and its cudagraph capture runs against
        # that same pool. Binding there carves the STATE tail out of a pool
        # 3800x too small and reports it as the pool being too small, which is
        # true of the placeholder and says nothing about the one that serves.
        #
        # This flag was once read while nothing set it: the patch that flips it
        # wrapped `vllm.v1.worker.gpu_model_runner.GPUModelRunner` while the
        # worker had instantiated the unrelated V2 runner, so it stayed False
        # through profiling. The repair for that belongs where the flag is set.
        # A guard here keyed on "is vLLM capturing" instead would be keyed on
        # the wrong question twice over: capture against the *serving* pool is
        # exactly when the bind must happen, or the captured graphs replay a
        # scratch cache.
        return False
    ptr = proxy.kv_cache.untyped_storage().data_ptr()
    if getattr(model, "_atom_v41_proxy_cache_ptr", None) == ptr:
        return True

    from atom.plugin.vllm.v41_core_overrides import (
        VllmBackedPagedAttentionCache,
    )

    # vLLM hands this back in one of two ranks, and the difference is which
    # side applied `get_kv_cache_stride_order`. Through 0.28 the tensor keeps
    # the declared `(2, num_blocks, ...)` and the permute below is what makes
    # one block's bytes contiguous. 0.31 returns it already block-major and
    # without the leading K/V pair: `(num_blocks, num_kv_heads, block_size,
    # head_size)`, stride[0] == block_size * head_size. Rank is the only thing
    # that distinguishes them, so it is what this reads -- and the byte check
    # further down is left to judge the size, rather than scaling anything
    # here on the assumption that the missing 2 means what it looks like.
    if proxy.kv_cache.dim() == 5:
        physical = proxy.kv_cache.permute(1, 0, 2, 3, 4)
    elif proxy.kv_cache.dim() == 4:
        physical = proxy.kv_cache
    else:
        raise RuntimeError(
            "DeepSeek-V4.1 proxy KV cache has an unexpected rank "
            f"{proxy.kv_cache.dim()} (shape {tuple(proxy.kv_cache.shape)}); "
            "this bridge knows the 5-dim pre-0.31 layout and the 4-dim "
            "block-major one 0.31 returns"
        )
    if not physical.is_contiguous():
        raise ValueError("DeepSeek-V4.1 proxy cache must be block-major contiguous")
    # The arena is the whole allocation, not the view over it. Through 0.28
    # those are the same tensor. 0.31 builds the view from the block count the
    # KV-cache manager will hand out (`make_kv_cache_view`), which is the count
    # AFTER `deepseek_v41_state_reserve_patch` withheld the STATE tail -- so
    # the tail is present in the allocation and absent from the view, and
    # sizing from `view.numel()` reports a pool short by exactly the reserve
    # while the bytes are sitting right there. Read the storage instead, which
    # is the same number on both versions.
    storage = proxy.kv_cache.untyped_storage()
    # From where this layer's slice begins, not from where the allocation does.
    # Reading from 0 made `raw.storage_offset()` 0 by construction, so the
    # alignment check below could not fail however the slice was placed, and
    # the size check measured bytes that belong to other layers.
    offset = proxy.kv_cache.storage_offset() * proxy.kv_cache.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=proxy.kv_cache.device)
    raw.set_(storage, offset, (storage.nbytes() - offset,))
    if offset % ATOM_DEEPSEEK_V41_PROXY_ALIGNMENT:
        raise RuntimeError(
            f"DeepSeek-V4.1 proxy KV storage offset {offset} is not "
            f"{ATOM_DEEPSEEK_V41_PROXY_ALIGNMENT}B-aligned; EntryMajorArena cannot "
            "retype carved planes safely"
        )

    geometry = v41_proxy_geometry(vllm_config)
    # The pool was sized from `geometry` by the reserve patch and is addressed
    # by the builder's own, derived from ATOM's resolved config. They are built
    # from the same text config, so they agree unless a setting the proxy
    # geometry does not read (the index plane's format, say) moved one of them.
    # Compare them rather than trust it: a divergence is a byte layout the
    # kernels and the allocation disagree about, which no later check catches.
    if builder.geometry != geometry:
        raise RuntimeError(
            "DeepSeek-V4.1 proxy pool geometry disagrees with the runtime's: "
            f"{geometry} vs {builder.geometry}"
        )
    num_slots = v41_num_state_slots(vllm_config)
    pages = int(vllm_config.cache_config.num_gpu_blocks or 0)
    if pages <= 0:
        return False
    # `pages` is what the KV-cache manager will hand out; the tensor also holds
    # the withheld tail the STATE region lives in. If the reserve patch never
    # ran, the two overlap -- catch that here rather than at the first request.
    #
    # `raw` runs to the end of the allocation, so with a draft model its layers
    # are still counted here: this is a necessary condition, not an exact one.
    # Where the proxy slice ends is not knowable from this layer alone -- the
    # view stops short of the withheld tail, which is precisely the part that
    # has to be included -- so a tighter bound would need the next layer's
    # offset, which this bind does not see.
    required = int(geometry.paged_extents(pages)[1]) + num_slots * int(
        geometry.state_bytes
    )
    if raw.numel() < required:
        raise RuntimeError(
            "DeepSeek-V4.1 proxy pool is too small: "
            # Facts only. An earlier version of this message named the
            # reserve patch as the cause; the patch had run, the shortfall
            # came from elsewhere, and a reader (me) spent a cycle on the
            # wrong suspect. The reasoning belongs here, not in what an
            # operator reads.
            f"{raw.numel()} bytes for {pages} PAGEs + {num_slots} STATE slots; "
            f"{required} needed, short by {required - raw.numel()}. "
            f"STATE tail: {v41_proxy_state_reserve_blocks(vllm_config)} blocks."
        )

    builder.num_blocks = pages
    builder.cache = VllmBackedPagedAttentionCache(
        geometry,
        pages,
        num_slots,
        builder.device,
        max_tokens=int(vllm_config.scheduler_config.max_num_batched_tokens),
        # The builder's own scorer scratch, as `allocate_per_req_cache` passes
        # on the native path: it is sized before the memory profile and shared
        # with the throwaway profiling cache.
        workspace=builder.score_workspace,
        prefill_window_staging=builder._prefill_window_staging,
        backing=raw,
    )
    from atom.plugin.vllm.state_slot_allocator import StateSlotAllocator

    if not hasattr(model, "_atom_v41_slot_allocator"):
        # The STATE slots this pool's requests draw from. Attached to the
        # model because that is the one object every reader of it can reach:
        # the metadata builder stages against it each step, and the offload
        # connector reserves one for a tier load before the request is ever
        # scheduled.
        model._atom_v41_slot_allocator = StateSlotAllocator(
            v41_scheduler_state_slots(vllm_config)
        )
    model._atom_v41_proxy_cache_ptr = ptr
    logger.info(
        "ATOM DeepSeek-V4.1: bound proxy pool -- %d PAGEs x %d B + %d STATE slots "
        "x %d B out of %d B (kv_cache_dtype=%s)",
        pages,
        int(geometry.paged_bytes),
        num_slots,
        int(geometry.state_bytes),
        raw.numel(),
        v41_kv_cache_dtype(vllm_config),
    )
    _v41_install_state_checkpoint_runtime(vllm_config, builder.cache, num_slots)
    return True


def get_deepseek_v41_proxy_metadata_from_vllm_context(
    layer_name: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
):
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    meta = get_forward_context().attn_metadata
    if isinstance(meta, dict):
        return meta.get(layer_name)
    if isinstance(meta, list) and meta and isinstance(meta[0], dict):
        return meta[0].get(layer_name)
    return None


def _dump_v41_state_rows(snapshot, batch, builder, exc) -> None:
    """Log every column a stale-cursor refusal is a disagreement between.

    Deliberately blind to its own failures: this runs on a path that is
    already raising, and a diagnostic that masks the error it is explaining is
    worse than no diagnostic.
    """
    try:
        # Not `... or []`: `state_slots_committed` is a numpy array on the
        # scheduled path, and an array's truth value raises. This diagnostic
        # died there, on the one failure it exists to explain, and reported
        # itself only as "could not dump state rows".
        committed = getattr(batch, "state_slots_committed", None)
        slots = [] if committed is None else list(committed)
        cache = getattr(builder, "cache", None)
        cursors = None
        if cache is not None:
            cursors = cache.cursor[:, 0].tolist()
        logger.error("DeepSeek-V4.1 stale-cursor refusal: %s", exc)
        logger.error(
            "  %-4s %-44s %10s %9s %6s %10s",
            "row",
            "req_id",
            "computed",
            "query",
            "slot",
            "cursor",
        )
        for i, req_id in enumerate(snapshot.req_ids):
            slot = int(slots[i]) if i < len(slots) else -1
            cursor = (
                int(cursors[slot])
                if cursors is not None and 0 <= slot < len(cursors)
                else -1
            )
            logger.error(
                "  %-4d %-44s %10d %9d %6d %10d",
                i,
                str(req_id)[-44:],
                int(snapshot.num_computed[i]),
                int(snapshot.query_lens[i]),
                slot,
                cursor,
            )
        # Two requests on one slot is a different bug from a cursor that ran
        # ahead, and the two are indistinguishable from the refusal alone.
        used = [int(s) for s in slots[: len(snapshot.req_ids)]]
        if len(set(used)) != len(used):
            logger.error("  SLOT COLLISION: %s", used)
    except Exception:
        logger.exception("DeepSeek-V4.1: could not dump state rows")


def _check_row_alignment(input_batch, num_computed, num_reqs: int) -> None:
    """Refuse a batch whose two orderings disagree, naming the row.

    `req_ids` and the block table are read from the persistent `input_batch`
    while the spans are built from `common_attn_metadata`. They address the
    same requests only while their row orders agree. If they ever do not, the
    state slot is keyed by one request and the position by another -- which is
    wrong output, not a crash, for every model that does not check its cursor.
    So it is checked here, where the row can still be named, rather than left
    to surface as a cursor that is off by the gap between two requests.
    """
    if getattr(input_batch, "atom_row_order_unverifiable", False):
        # The V2 runner keeps no second count ordered independently of the
        # step: `_V2InputBatchView` answers `num_computed_tokens_cpu` from the
        # batch's own `num_computed_tokens_np`, which disagrees with
        # `seq_lens - query_lens` on batches whose row order is fine. A check
        # fed a number that is not independent either fires on nothing (noise)
        # or proves nothing (tautology), so it is skipped here and named,
        # rather than left looking like it ran. Without this the first decode
        # dies with "the persistent batch and this step's attention metadata
        # disagree at row 0" -- which is the crash the note below predicts.
        return
    # Was KNOWN DEAD on the V2 path while nothing supplied the V1 field, and
    # the note is kept because the reasoning still governs the branch above:
    # this names the V1 runner's field, and V2's `InputBatch` carries
    # `num_computed_tokens_np` instead, so this returns before comparing
    # anything. Reading the V2 field is not the fix, and that is worth writing
    # down because it looks like one: `snapshot_v41_batch` takes `num_computed`
    # from `common_attn_metadata` precisely because the persistent batch is
    # ordered independently of it, and
    # `test_v2_snapshot_keeps_exact_lengths_and_persistent_indices` pins that
    # with a poisoned `num_computed_tokens_np` the step is expected to ignore.
    # Comparing the two would turn that documented independence into a crash.
    #
    # So what has to be settled first is whether a divergence is a bug at all
    # on this path, where AtomLMCacheOffloadConnector parks and re-admits
    # requests just as the note above describes. Until it is, this stays inert
    # rather than fatal on an unverified premise.
    batch_computed = getattr(input_batch, "num_computed_tokens_cpu", None)
    if batch_computed is None:
        return
    mine = np.asarray(batch_computed[:num_reqs], dtype=np.int64)
    if mine.shape != num_computed.shape:
        raise ValueError(
            "DeepSeek-V4.1: input_batch has "
            f"{mine.shape[0]} rows but the step describes {num_computed.shape[0]}"
        )
    bad = np.flatnonzero(mine != num_computed)
    if bad.size:
        row = int(bad[0])
        raise ValueError(
            "DeepSeek-V4.1: the persistent batch and this step's attention "
            f"metadata disagree at row {row}: input_batch says "
            f"{int(mine[row])} computed tokens, the step says "
            f"{int(num_computed[row])}. Their row orders have diverged, so "
            "req_ids and block tables cannot be trusted for this step."
        )


#: Which request last held each STATE slot, for real batches only.
_V41_SLOT_OWNERS: dict[int, object] = {}


def forget_v41_slot_owners(req_ids) -> None:
    """Drop the slot records of requests that finished, were preempted or resumed.

    A request id can come back (a client reusing ids, or
    `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`). With the old record still on
    the slot, the newcomer would read as the slot's own tenant, skip the
    invalidation below, and continue from the old request's state.
    """
    gone = set(req_ids)
    for slot in [slot for slot, owner in _V41_SLOT_OWNERS.items() if owner in gone]:
        del _V41_SLOT_OWNERS[slot]


#: Released with the slots (`paged_state_checkpoint.register_slot_allocator`).
V41_SLOT_OWNER_RECORDS = SimpleNamespace(release=forget_v41_slot_owners)


def _v41_invalidate_reowned_slots(cache, slots, req_ids, num_computed) -> None:
    """Force a restore for a request entering a slot another request last held.

    Its cursor can read the wanted position by coincidence -- a previous
    tenant that stopped on the same boundary -- and the stale-state contract
    would then pass that tenant's state. -1 matches no position, so
    `prepare_state` restores the row or refuses it. Only rows that start
    mid-prompt: one starting at 0 is fresh and reset there. Only with
    checkpoint restores wired: without them nothing resumes mid-prompt.
    """
    if getattr(cache, "checkpoint_restore", None) is None or req_ids is None:
        return
    changed = []
    for slot, req_id, start in zip(slots, req_ids, num_computed):
        slot = int(slot)
        if _V41_SLOT_OWNERS.get(slot) != req_id:
            _V41_SLOT_OWNERS[slot] = req_id
            if int(start) > 0:
                changed.append(slot)
    if changed:
        index = torch.as_tensor(changed, dtype=torch.long, device=cache.cursor.device)
        cache.cursor[index, 0] = -1


def _v41_request_state_slots(snapshot, vllm_config):
    """Use V2 RequestState ownership, never scheduled-subset LRU eviction."""
    slots = getattr(snapshot, "state_slots", None)
    if slots is None:
        raise ValueError(
            "DeepSeek-V4.1 requires V2 idx_mapping_np for real STATE slots"
        )
    slots = np.asarray(slots)
    capacity = int(vllm_config.scheduler_config.max_num_seqs)
    if (
        slots.shape != (snapshot.num_reqs,)
        or not np.issubdtype(slots.dtype, np.integer)
        or np.any(slots < 0)
        or np.any(slots >= capacity)
        or np.unique(slots).size != snapshot.num_reqs
    ):
        raise ValueError("DeepSeek-V4.1 received invalid V2 request STATE indices")
    return slots.astype(np.int32, copy=True)


def _v41_prepare_shape(snapshot, batch, kwargs, *, capturing):
    """FULL plans use descriptor capacity, independent of active compress rows."""
    running_bs = int(snapshot.num_reqs)
    if not (capturing or getattr(snapshot, "full_graph", False)):
        return running_bs, kwargs
    padded = int(getattr(snapshot, "num_reqs_padded", running_bs))
    width = getattr(snapshot, "max_query_len", None)
    if width is None:
        width = max(batch.num_scheduled_tokens, default=1)
    width = int(width)
    if padded < running_bs or width < max(
        1, max(batch.num_scheduled_tokens, default=0)
    ):
        raise ValueError("DeepSeek-V4.1 FULL graph capacity is smaller than its batch")
    return padded, {**kwargs, "max_q_len": width}


def _v41_scheduled_batch(snapshot, *, slots):
    """ATOM's scheduled-batch protocol, from the host snapshot.

    A request is a row with tokens, as in `ScheduledBatch`: vLLM's zero-token
    rows are dropped from every per-request field alike.
    """
    owns_tokens = np.asarray(snapshot.query_lens) > 0
    rows = np.flatnonzero(owns_tokens)
    return SimpleNamespace(
        is_dummy_run=False,
        req_ids=[snapshot.req_ids[i] for i in rows],
        num_scheduled_tokens=np.asarray(snapshot.query_lens, np.int32)[owns_tokens],
        context_lens=np.asarray(snapshot.ends)[owns_tokens],
        # Neither is tracked on this path, and neither has a reader here.
        # `is_final_chunk` feeds `step.request_finals`, whose only consumer is
        # `bounded_replay`, which the model wrapper forces off for V4.1 on the
        # plugin. `replaying` names the seqs whose forward starts below where
        # they resumed, which needs restored state -- and prefix caching, KV
        # connectors and bounded replay are all refused here, so nothing
        # resumes. None and {} are what core reads as "this frontend does not
        # track it", not placeholders.
        is_final_chunk=None,
        replaying={},
        state_slots_committed=[slots[i] for i in rows],
        block_tables=[snapshot.block_rows[i] for i in rows],
        total_seqs_num=rows.size,
        total_tokens_num=int(snapshot.total_tokens),
    )


def _v41_dummy_lengths(running_tokens, *, max_req_tokens, max_reqs):
    """Per-request token counts of the synthetic requests a profiling / warmup
    forward runs; their count is the forward's request width either way.

    The tokens are spread over as many requests as it takes to keep every one
    of them inside ``max_req_tokens``, the way ATOM's own ``warmup_model``
    splits its token budget. One request holding the whole forward would own
    ``running_tokens / block_size`` PAGEs, and vLLM profiles at
    ``max_num_batched_tokens`` -- twice ``max_model_len`` at the shipped
    defaults -- while every ``block_tables`` row is only as wide as
    ``max_model_len`` worth of PAGEs. Packing beyond that width is not a
    capacity to grow into: it is a request longer than the model can serve.

    A forward too wide to cover even at ``max_reqs`` full-length requests
    keeps the rows it can fill and leaves the rest of the width as padding,
    which the step already stages (position 0, batch id -1) and every V4.1
    kernel already skips.
    """
    num_reqs = max(1, min(max_reqs, -(-running_tokens // max_req_tokens)))
    base, spare = divmod(running_tokens, num_reqs)
    return tuple(
        min(max_req_tokens, base + (1 if i < spare else 0)) for i in range(num_reqs)
    )


def _v41_dummy_batch(lengths):
    """A dummy batch of synthetic requests of ``lengths`` tokens; none for an
    idle DP rank's step, whose rows are all padding on the serving pool.

    ``_prepare`` routes synthetic requests onto a private scratch
    ``PagedAttentionCache`` and fabricates their PAGE ids and slots, so they
    never touch the serving pool -- which may not exist yet.
    """
    return SimpleNamespace(
        is_dummy_run=True,
        req_ids=tuple(range(len(lengths))),
        num_scheduled_tokens=lengths,
        context_lens=lengths,
        # `_prepare` reads both before it reads `is_dummy_run`, so a dummy
        # batch needs them present even though it uses neither.
        is_final_chunk=None,
        replaying={},
        state_slots_committed=(),
        block_tables=(),
        total_seqs_num=len(lengths),
        total_tokens_num=sum(lengths),
    )


try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
except ImportError:  # vLLM too old for breakable capture; the break is a no-op

    def eager_break_during_capture(fn):
        return fn


def _v41_live_running_tokens(input_ids) -> int:
    """The padded width this forward runs, as of this step.

    `input_ids` cannot answer it on the replay path. It is one of the break's
    captured arguments, so it is the slice vLLM passed when the graph was
    recorded, and its length is that forward's width. vLLM pads a batch up to
    the descriptor it dispatched, so a two-request decode replayed on the
    width-32 graph must still stage 32 rows; staging 2 left the step narrower
    than the buffers the captured kernels write, and `rope_quant_window` said
    so as `shape '[2, 512]' is invalid for input of size 16384`.

    The descriptor on vLLM's forward context carries that width and is set
    before each call, outside the captured region, so it is live on replay.
    `input_ids` remains the fallback for callers that run with no vLLM forward
    context at all, where it is the only width there is.
    """
    fallback = int(input_ids.shape[0]) if input_ids is not None else 0
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return fallback
        descriptor = get_forward_context().batch_descriptor
    except (ImportError, AssertionError, AttributeError):
        return fallback
    num_tokens = getattr(descriptor, "num_tokens", None)
    result = fallback if num_tokens is None else max(fallback, int(num_tokens))

    return result


def _v41_request_ids_are_synthetic(snapshot) -> bool:
    """Whether this snapshot describes vLLM's own batch rather than traffic.

    vLLM's warmup and capture batches repeat one placeholder request id across
    rows. Real traffic never schedules one request twice in a step. Synthetic
    rows use the reserved STATE half on the serving pool so capture does not
    overwrite live requests or record private scratch addresses.

    A missing pass-through accessor also gives block-less synthetic rows the
    same fallback id. Real staging must still provide a valid V2 STATE mapping.
    """
    # Both keying modes make a repeat impossible for real traffic, which is
    # why this does not ask which one produced the ids. With the pass-through
    # patch they are vLLM's own request ids, unique in a step by construction.
    # Without it `snapshot_v41_batch` keys on the request's first block, and
    # two live requests cannot share one with prefix caching off. What does
    # repeat is a block-less row -- and a scheduled request always owns at
    # least one block, so those rows are not requests.
    ids = list(getattr(snapshot, "req_ids", None) or ())
    return bool(ids) and len(set(ids)) != len(ids)


def _v41_live_step_inputs(
    builder, input_ids, proxy_layer_name, vllm_config, *, force_dummy=False
):
    """This step's batch, read from state the replay path keeps current.

    Read here rather than passed in. `eager_break_during_capture` binds a
    break's arguments at capture time (weakly, so the cudagraph pool can
    reclaim them), and `_replay` never calls the model again -- it walks the
    recorded segments. A break handed a per-step Python object therefore sees
    the object from the forward that was recorded, on every later step: the
    batch this was staged for would be the warmup batch for the life of the
    graph.

    vLLM rebuilds its forward context and the attention metadata on it before
    each call, outside the captured region, so reading the snapshot through
    that context is live on replay. The builder owns stable metadata buffers;
    V2's persistent request mapping selects the STATE slots on each step.
    """
    common_attn_metadata = get_deepseek_v41_proxy_metadata_from_vllm_context(
        proxy_layer_name
    )
    snapshot = getattr(common_attn_metadata, "atom_v41_snapshot", None)
    running_tokens = _v41_live_running_tokens(input_ids)
    if (
        snapshot is None
        or force_dummy
        or builder.cache is None
        or snapshot.num_reqs == 0
    ):

        running_tokens = max(running_tokens, 1)
        lengths = _v41_dummy_lengths(
            running_tokens,
            max_req_tokens=builder.block_table_cols
            * builder.block_ratio
            * builder.block_size,
            max_reqs=builder.max_bs,
        )
        # Once the serving pool exists, a dummy is an idle DP rank's step.
        batch = _v41_dummy_batch(() if builder.cache is not None else lengths)
        return snapshot, batch, len(lengths), running_tokens, True
    # The same three-source test the builder path uses, not the request-id one
    # alone. Asking the ids by themselves is an inference about the batch, and
    # `apply_vllm_dummy_run_patch` exists because four such inferences were
    # each wrong: V2's dummy batches carry unique ids, so this read one as real
    # traffic and handed it the STATE slots real requests hold.
    from atom.plugin.vllm.vllm_runtime import in_dummy_run

    synthetic = (
        in_dummy_run()
        or torch.cuda.is_current_stream_capturing()
        or _v41_request_ids_are_synthetic(snapshot)
    )
    slots = (
        v41_capture_state_slots(int(snapshot.num_reqs), vllm_config)
        if synthetic
        else _v41_request_state_slots(snapshot, vllm_config)
    )
    batch = _v41_scheduled_batch(snapshot, slots=slots)
    return (
        snapshot,
        batch,
        int(snapshot.num_reqs),
        max(running_tokens, batch.total_tokens_num),
        False,
    )


def _v41_publish_metadata(metadata) -> None:
    """Put this step's metadata where the other breaks read it.

    The forward boundaries (`v41_begin_forward` / `v41_end_forward`) take the
    step off ATOM's forward context rather than as an argument, which is what
    lets them be breaks at all -- a break's arguments are bound at capture.
    But `set_forward_context` runs in the contextmanager around the model, and
    that is ordinary Python: `_replay` does not call the model, so on a replay
    the context still describes the forward the graph was recorded from.

    Updating the live context object from inside this break closes that gap.
    At capture there is no context yet and this does nothing; the
    contextmanager publishes the same object a moment later.
    """
    from atom.utils.forward_context import get_forward_context

    try:
        context = get_forward_context()
    except AssertionError:
        return
    context.attn_metadata = metadata


@eager_break_during_capture
def v41_stage_step(builder, input_ids, proxy_layer_name, force_dummy, vllm_config):
    """One CSA2 step's host-side work, as a single break point.

    Both halves have to be in the *same* eager break, and the break has to be
    here rather than on ``prepare_model_inputs`` alone. ``_prepare`` stages the
    step's index/indptr/slot tensors with kernels of its own; captured, they
    would replay the batch that happened to be scheduled when the graph was
    recorded, and the state work that follows would then be reading a stale
    description of the batch. ``prepare_model_inputs`` carries its own break
    decorator for the native engine; nested inside this one it is inert
    (``add_eager`` leaves ``_capturing`` False while it runs the callable), so
    this does not double-break.

    The decorator's in-place contract is met by construction rather than by
    care: ``_prepare`` returns a slice of the persistent ``positions.gpu``
    buffer, and everything else it produces is host-side and consumed only at
    capture time. A replay runs this function and no other Python here, so the
    captured segments keep reading the addresses they recorded while the
    contents are refreshed underneath them.
    """
    snapshot, batch, running_bs, running_tokens, synthetic = _v41_live_step_inputs(
        builder,
        input_ids,
        proxy_layer_name,
        vllm_config,
        force_dummy=force_dummy,
    )
    # Ordinary FULL capture must be prepared by the proxy before entering the
    # graph. The fallback is a PIECEWISE eager break or an eager profile run.
    if (
        torch.device(builder.device).type == "cuda"
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "DeepSeek-V4.1 FULL capture requires prepared proxy metadata"
        )
    prepare_kwargs = _v41_prepare_kwargs(builder, batch, synthetic)
    if snapshot is not None and not batch.is_dummy_run:
        running_bs, prepare_kwargs = _v41_prepare_shape(
            snapshot, batch, prepare_kwargs, capturing=False
        )
    metadata, step_positions = builder._prepare(
        batch, running_bs, running_tokens, **prepare_kwargs
    )
    # Engram embeddings, the per-request state reset and the cursor advance --
    # everything that must happen once per step, before any layer runs.
    try:
        builder.prepare_model_inputs(input_ids, metadata)
    except ValueError as exc:
        if "needs state at" not in str(exc):
            raise
        # One shot, at the only place where every column exists together:
        # ATOM's refusal names a request and two positions but not the batch
        # that produced them, and the connector is not in the picture at all.
        # Printing the whole table turns "off by one" into a row to look at.
        _dump_v41_state_rows(snapshot, batch, builder, exc)
        raise
    _v41_publish_metadata(metadata)
    _v41_settle_tentative_step(builder, metadata, synthetic)
    return metadata, step_positions, running_bs, running_tokens, synthetic


# The step whose Engram cursor is still waiting on the sampler, as
# `(builder, metadata)`. A tentative step does not advance its own cursor --
# only the accepted prefix does, and which prefix that is nobody knows until
# vLLM has rejected what it rejects. `v41_commit_speculative_state` closes it.
_V41_PENDING_SPECULATIVE_STEP: tuple | None = None


def _v41_prepare_kwargs(builder, batch, synthetic):
    """Tentative-step arguments for `_prepare`, empty without speculation.

    A speculative step runs the draft's whole block and keeps the Engram
    cursor off to one side; the sampler picks the accepted prefix afterwards.
    Synthetic batches (capture, dummy run) are excluded: nothing samples for
    them, so a tentative step there would be left uncommitted forever.
    """
    speculative_tokens = builder.geometry.speculative_tokens
    if not speculative_tokens:
        return {}
    if synthetic:
        # A capture is staged as whatever it records. A verify bucket has to
        # be recorded as one -- `tentative` is what selects the decode FFN and
        # the compressor's warm branch, so a capture without it records a
        # different model than every replay runs.
        lengths = [int(n) for n in batch.num_scheduled_tokens]
        if not lengths:
            return {}
        width = max(lengths)
        if not (1 < width <= speculative_tokens + 1 and min(lengths) == width):
            return {}
        return {"tentative": True, "max_q_len": width}
    lengths = [int(n) for n in batch.num_scheduled_tokens]
    ends = [int(n) for n in batch.context_lens]
    drafts = _v41_scheduled_draft_counts(len(lengths))
    if drafts is not None and not any(drafts):
        # vLLM scheduled no drafts this step. Nothing to verify, whatever the
        # rows look like.
        return {}
    rows = [
        (end - length, length, 0 if drafts is None else int(drafts[i]))
        for i, (end, length) in enumerate(zip(ends, lengths))
        if length
    ]
    if not rows:
        return {}

    # A tentative step is a verification step: every row is a draft block on
    # top of an existing prefix. A prefill row is neither -- it starts at
    # position 0 and is longer than a block -- and the cache refuses the mix.
    #
    # Which rows carry drafts is read from the scheduler, not inferred from
    # their shape. The inference was `position > 0 and 1 < length <= spec+1`,
    # and an ordinary chunked prefill satisfies it: a 4099-token prompt whose
    # first chunk took 4096 comes back as position=4096, length=3, which is
    # indistinguishable by shape from a 3-wide draft block and carries no
    # drafts at all. Sharing that step with a newly admitted request then
    # raised the mixed-step error below for a step that was never verifying
    # anything -- and clearing draft lists in the scheduler could not help,
    # because the positions and lengths it keyed on do not change.
    def _is_draft(row):
        position, length, draft_count = row
        if drafts is not None:
            return draft_count > 0
        # No per-request counts from this runner: fall back to the shape,
        # which is what this had before the counts were available.
        return position > 0 and 1 < length <= speculative_tokens + 1

    def _fits_tentative(row):
        position, length, _draft_count = row
        return position > 0 and length <= speculative_tokens + 1

    if not any(_is_draft(row) for row in rows):
        return {}
    if not all(_fits_tentative(row) for row in rows):
        # Draft rows beside prefill rows: the draft rows would advance their
        # cursor over tokens verification may yet reject. Loud, because the
        # damage is a silent per-request drift.
        raise NotImplementedError(
            "DeepSeek-V4.1 on the vLLM plugin cannot verify a draft block in "
            "the same step as a prefill "
            f"(rows position/length/drafts: {rows[:16]}, "
            f"spec={speculative_tokens})"
        )
    return {
        "tentative": True,
        "max_q_len": max(length for _position, length, _drafts in rows),
    }


def _v41_scheduled_draft_counts(num_rows):
    """Per-request draft counts for this step, or None if unavailable.

    vLLM's `InputBatch` carries `num_draft_tokens_per_req`, which is what the
    scheduler actually scheduled rather than what the rows look like. None
    when no batch is exposed, when this runner does not carry the field, or
    when its length disagrees with the step -- in each case the caller falls
    back to the shape rule rather than indexing into something that does not
    describe these rows.
    """
    from atom.plugin.vllm.req_id_passthrough_patch import get_current_input_batch

    batch = get_current_input_batch()
    if batch is None:
        return None
    per_req = getattr(batch, "num_draft_tokens_per_req", None)
    if per_req is None:
        # The field exists but is unset exactly when nothing was drafted, so
        # a batch that carries the attribute still answers the question.
        return [0] * num_rows if hasattr(batch, "num_draft_tokens_per_req") else None
    if len(per_req) != num_rows:
        return None
    return per_req


def v41_commit_speculative_state(anchors) -> bool:
    """Write the accepted prefix's cursor for the step the sampler just ended.

    `anchors`: each request's flat row of its last accepted token, in the
    scheduled order `_prepare` built. Returns whether a step was waiting.
    """
    global _V41_PENDING_SPECULATIVE_STEP

    pending = _V41_PENDING_SPECULATIVE_STEP
    if pending is None:
        return False
    _V41_PENDING_SPECULATIVE_STEP = None
    builder, metadata = pending
    builder.commit_speculative_state(metadata, anchors)
    return True


def v41_speculative_step_is_pending() -> bool:
    return _V41_PENDING_SPECULATIVE_STEP is not None


def _v41_prepared_for_this_step(proxy_layer_name):
    """What the builder staged for this step, or None if it did not run."""
    common = get_deepseek_v41_proxy_metadata_from_vllm_context(proxy_layer_name)
    return getattr(common, "atom_v41_prepared", None)


@contextmanager
def atom_deepseek_v41_forward_context(
    *,
    atom_config,
    builder,
    input_ids,
    positions,
    vllm_config=None,
    force_dummy: bool = False,
    proxy_layer_name: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
):
    """Drive one V4.1 step and publish it on ATOM's forward context.

    Yields the positions tensor the step staged, which is what the model must
    be called with: it spans the forward's full width (padding included) and
    carries each request's absolute positions, where vLLM's own tensor is only
    defined on the rows it scheduled.

    ``running_tokens`` is taken from ``input_ids``, not from the snapshot's
    token count, so ``step.running_tokens`` matches the row count the model will really
    run. ``v41_begin_forward`` asserts exactly that equality, and DP/TP token
    padding makes the two differ. The pad rows get position 0 and batch id -1,
    which every V4.1 kernel already skips.
    """
    from atom.utils.forward_context import (
        Context,
        reset_forward_context,
        set_forward_context,
    )

    # The metadata builder stages before both capture and replay. Consuming
    # that result here avoids advancing cursors or resetting slots twice.
    # Unbound eager/PIECEWISE warmup can use the host-staging fallback; FULL
    # capture, including profiling, must already carry prepared metadata.
    prepared = _v41_prepared_for_this_step(proxy_layer_name)
    if prepared is not None:
        metadata = prepared.metadata
        step_positions = prepared.positions
        running_bs = prepared.running_bs
        running_tokens = prepared.running_tokens
        dummy = False
    else:
        metadata, step_positions, running_bs, running_tokens, dummy = v41_stage_step(
            builder,
            input_ids,
            proxy_layer_name,
            force_dummy,
            vllm_config,
        )

    is_prefill = metadata.state.value.startswith("prefill")
    running_tokens_per_dp_rank, any_rank_has_prefill = (
        _gather_dp_running_tokens_and_prefill(
            atom_config.parallel_config, running_tokens, is_prefill
        )
    )
    # `Context.running_tokens_are_unified` defaults to True; plugin-reachable
    # consumers (`gathers_dp_rows`, `M_eff` trims, `combine_wire_for_step`,
    # `all_ranks_decode`) rely on it to mean every DP rank is decoding with
    # equal running widths and no prefilling peer. Derive it from the single
    # DP gather above.
    running_tokens_are_unified = _running_tokens_are_unified(
        running_tokens_per_dp_rank,
        any_rank_has_prefill=any_rank_has_prefill,
    )
    context = Context(
        positions=step_positions,
        is_prefill=is_prefill,
        is_dummy_run=dummy,
        scheduled_bs=metadata.step.scheduled_bs,
        scheduled_tokens=metadata.step.scheduled_tokens,
        running_bs=running_bs,
        running_tokens=running_tokens,
        running_tokens_are_unified=running_tokens_are_unified,
        input_ids=input_ids,
    )
    set_forward_context(
        attn_metadata=metadata,
        atom_config=atom_config,
        context=context,
        running_tokens_per_dp_rank=running_tokens_per_dp_rank,
        # False on this path, and not because nothing is being captured.
        #
        # `in_hipgraph` reads as "a graph is recording" but its one consumer
        # for V4.1 is `side_stream`, whose contract is narrower: it forks to a
        # side stream *only inside ATOM's own capture loop*, the window where
        # ATOM owns the thread and the capture. Natively the two coincide, so
        # the flag can stand for both. Under the plugin they come apart --
        # vLLM runs the capture, on its own thread, and a fork opened by this
        # flag then cannot be ended where it began:
        #
        #     capture_end() -> HIP error: attempt to terminate a thread-local
        #     capture sequence from another thread
        #
        # Measured, with `ATOM_DSV41_SIDE_STREAMS` at its default 0: the
        # compressor and indexer streams are None and never forked, and the
        # one that did fork is the MoE's `alt_stream`, which takes the same
        # gate.
        #
        # So this reports the thing the consumer actually asks about. A
        # second consumer wanting "a graph is recording" should ask
        # `BreakableCUDAGraphCapture.is_active()` for itself rather than
        # widen this -- there used to be a `_v41_capture_active()` here for
        # that, and in three months nothing called it.
        in_hipgraph=False,
    )
    try:
        yield step_positions
    finally:
        reset_forward_context()


def _v41_store_last_steps_decode_keeps(vllm_config, snapshot) -> None:
    """The decode keeps the last step committed to, before this step stages.

    Each row starts this step at the end the last one committed
    (`snapshot.num_computed`, the step's own `seq_lens - query_lens`), which is
    the boundary a keep is looked up by. The scheduler keeps one only for a
    request continuing on its own slot into this step (`_decide_committed`),
    so that slot still holds the committed state -- until `_prepare`: a step
    that is not speculative advances the cursor while it stages, and a keep
    stored after that pairs the last step's window with this step's cursor.
    Native ATOM issues these copies at the same point, in the next batch's
    build before the batch writes the slot. Its starts are the snapshot's, so
    nothing waits on the sampler's rejection counts.
    """
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        current_state_checkpoint_worker,
        register_v41_state_checkpoint_adapter,
    )
    from atom.plugin.vllm.paged_state_checkpoint import (
        state_checkpoints_on,
        store_decode_keeps,
    )
    from atom.plugin.vllm.req_id_passthrough_patch import get_current_req_ids

    adapter = register_v41_state_checkpoint_adapter()
    if snapshot is None or not state_checkpoints_on(adapter, vllm_config):
        return
    worker = current_state_checkpoint_worker(adapter)
    if worker is None or not worker.decode_candidates:
        return
    starts = np.asarray(snapshot.num_computed, dtype=np.int64)
    req_ids = list(get_current_req_ids() or [])[: len(starts)]
    store_decode_keeps(worker, req_ids, starts, fresh_rows=())


def _v41_state_checkpoints_around_forward(vllm_config, common_attn_metadata, prepared):
    """This step's checkpoint work, through `paged_state_checkpoint`.

    Everything about placement, ordering and the store contract lives in the
    mechanism (`run_state_checkpoint_step`): the stores the previous build
    left, this step's plan and the stores registered for after the forward.
    Restores for prefix hits are not among them: `prepare_state` ran them
    through the cache's hook, before the staging above. This function only
    hands the mechanism the row data the V4.1 bridge owns.

    Speculation needs no special case here. A speculative step's own ends are
    the drafted ends, and the mechanism already defers on that through
    `StateCheckpointWorker.decode_candidates` -- every boundary the step could
    commit to is recorded, and the next build stores the one it did
    (`_v41_store_last_steps_decode_keeps`).
    """
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        current_state_checkpoint_worker,
        register_v41_state_checkpoint_adapter,
    )
    from atom.plugin.vllm.paged_state_checkpoint import (
        plan_state_checkpoint_ops,
        run_state_checkpoint_step,
        state_checkpoints_on,
    )

    adapter = register_v41_state_checkpoint_adapter()
    _on = state_checkpoints_on(adapter, vllm_config)
    if not _on or prepared is None:
        return
    snapshot = getattr(common_attn_metadata, "atom_v41_snapshot", None)
    slots = getattr(prepared, "state_slots_committed", None)
    if snapshot is None or slots is None:
        return
    worker = current_state_checkpoint_worker(adapter)
    rows = len(slots)
    # The step staged just above is already marked tentative --
    # `PagedAttentionCache.prepare_state` sets `pending` while the builder
    # runs, which is before this. Every copy below then meets
    # `StateCopies._validate` -> `cache.require_committed()` and raises
    # "Commit the accepted prefix before reusing or checkpointing state",
    # for the restores as well as the stores.
    #
    # The guard is right and it is early here: it protects the slots from
    # being read or written while a tentative step's result is outstanding,
    # and this step's forward has not run. The slots still hold the previous
    # step's committed state, which is exactly what a decode keep stores and
    # what a prefix hit must overwrite before the forward reads it -- the
    # mechanism's own order puts both before the forward by design.
    #
    # So the handle is taken aside for the duration and put back. Nothing in
    # between can advance it: `run_state_checkpoint_step` issues copies and
    # returns, and the sampler that commits this step cannot run until after
    # the forward.
    cache = getattr(getattr(worker.copier, "_copies", None), "cache", None)
    _pending = getattr(cache, "pending", None) if cache is not None else None
    if _pending is not None:
        cache.pending = None
    try:
        run_state_checkpoint_step(
            worker,
            common_attn_metadata,
            capturing=bool(getattr(prepared, "capturing", False)),
            plan=lambda: plan_state_checkpoint_ops(
                worker,
                common_attn_metadata,
                rows=rows,
                slots=list(slots),
                # ndarray, not list: `plan_state_checkpoint_ops` does `chunk_start[:rows]
                # .astype(np.int64)` to pair every row's end with the plan. A list
                # got that far only once the store plan actually reached the
                # worker, so the wrong type sat here unexercised.
                chunk_start=np.asarray(snapshot.num_computed[:rows], dtype=np.int64),
                lens=np.asarray(snapshot.query_lens[:rows], dtype=np.int64),
                # The same exact `seq_lens - query_lens`, for the decode keeps
                # too: V2's input-batch count is an optimistic upper bound.
                starts=np.asarray(snapshot.num_computed[:rows], dtype=np.int64),
                # None: a prefix hit was restored in `prepare_state`, through
                # the cache's hook, before the staging above advanced the
                # cursor. Restoring here again would overwrite that.
                fresh_rows=(),
                block=int(adapter.block_size),
                is_target=True,
                name=adapter.name,
            ),
            reset_fn=lambda slot_ids: None,
            name=adapter.name,
        )
    finally:
        if _pending is not None:
            cache.pending = _pending


def _v41_install_state_checkpoint_runtime(vllm_config, cache, num_slots) -> None:
    """Stand up the checkpoint worker now the pool exists.

    Here because this is the first moment both halves exist: the state arena
    to copy out of, and the tensors vLLM gave the checkpoint layers. A failure is
    loud rather than silent -- with checkpoints on, the pool was already sized for
    them and prefix caching was admitted on the promise that something would
    fill them, so carrying on without a worker is the one outcome that must
    not happen quietly.
    """
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        current_state_checkpoint_worker,
        register_v41_state_checkpoint_adapter,
    )
    from atom.plugin.vllm.paged_state_checkpoint import state_checkpoints_on

    adapter = register_v41_state_checkpoint_adapter()
    if not state_checkpoints_on(adapter, vllm_config):
        return
    worker = current_state_checkpoint_worker(adapter)
    copies = getattr(getattr(worker, "copier", None), "_copies", None)
    if worker is None or getattr(copies, "cache", None) is not cache:
        # First bind, or a rebind: the copier copies against the arena it was
        # built on, so a new cache needs a new worker.
        worker = _v41_build_state_checkpoint_worker(vllm_config, adapter, num_slots)
    # On every bind: a cache without a restore refuses every cross-request hit.
    cache.checkpoint_restore = _v41_checkpoint_restore(adapter, worker)


def _v41_build_state_checkpoint_worker(vllm_config, adapter, num_slots):
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        build_v41_state_checkpoint_copier,
    )
    from atom.plugin.vllm.paged_state_checkpoint import (
        PagedStateCheckpointLayer,
        StateCheckpointWorker,
        register_state_checkpoint_worker,
    )

    try:
        copier = build_v41_state_checkpoint_copier(vllm_config, max_batch=num_slots)
        # The ids come off the layers, not off `vllm_config`: the mechanism's
        # runner hook writes `_atom_state_checkpoint_group_id` on each checkpoint layer in
        # `initialize_kv_cache`, which is this worker's own view of the KV
        # cache config. A config attribute would have to survive the trip to
        # a spawned worker, and nothing sends it.
        sfc = vllm_config.compilation_config.static_forward_context
        names = adapter.state_checkpoint_layer_names(adapter.sizing(vllm_config).k)
        layers = [sfc.get(name) for name in names]
        groups = [
            getattr(layer, "_atom_state_checkpoint_group_id", None) for layer in layers
        ]
        unbound = any(not isinstance(x, PagedStateCheckpointLayer) for x in layers)
        if unbound or any(gid is None for gid in groups):
            raise RuntimeError(
                "this worker has no bound checkpoint groups for "
                f"{names[:2]}...; vLLM built the KV cache config without the "
                "mechanism's runner hook"
            )
        worker = StateCheckpointWorker(adapter, copier, groups)
        register_state_checkpoint_worker(worker)
    except Exception as exc:
        raise RuntimeError(
            "DeepSeek-V4.1 checkpoints are on but their worker could "
            f"not be built: {exc}. Prefix caching was admitted on the promise "
            "that something fills the checkpoint blocks, and the pool was sized "
            "for them, so starting without it would serve hits from blocks "
            "nothing wrote."
        ) from exc
    return worker


def _v41_checkpoint_restore(adapter, worker):
    """The restore `VllmBackedPagedAttentionCache` runs before its contract.

    Without it every cross-request hit died in `_report_stale_state` with
    `needs state at N, found <whatever the slot's last tenant left>`. It gets
    `(slot, wanted_position, request_id)` for exactly the rows the contract is
    about to reject and returns how many it restored; the cache re-reads the
    cursors, so a wrong unit still dies loudly rather than answering from
    someone else's state.
    """
    from atom.plugin.vllm.paged_state_checkpoint import (
        execute_state_checkpoint_restores,
        state_checkpoint_unit_ids,
    )

    block = int(adapter.block_size)

    def restore(rows) -> int:
        if not rows:
            return 0
        from atom.plugin.vllm.req_id_passthrough_patch import get_current_req_ids

        # Same row space the store side uses: the position of the request id
        # in the batch's own id list, which is what indexes the checkpoint block
        # table. The step's row index is a different space.
        row_of = {rid: i for i, rid in enumerate(get_current_req_ids() or [])}
        wanted = [(slot, pos, row_of.get(rid)) for slot, pos, rid in rows]
        missing = [rid for (_s, _p, rid), (_, _, r) in zip(rows, wanted) if r is None]
        if missing:
            logger.warning(
                "DeepSeek-V4.1 checkpoint restore: %s not in this step's batch ids; "
                "leaving the contract to refuse the hit",
                missing,
            )
            return 0
        slots = [int(slot) for slot, _, _ in wanted]
        batch_rows = [int(row) for _, _, row in wanted]
        cols = [int(pos) // block - 1 for _, pos, _ in wanted]
        if any(c < 0 for c in cols):
            return 0
        units = state_checkpoint_unit_ids(
            worker.group_ids, batch_rows, cols, adapter.name
        )
        execute_state_checkpoint_restores(worker.copier, slots, units)
        return len(slots)

    return restore


def v41_page_planes(cache) -> list[tuple[str, torch.Tensor]]:
    """The PAGE-indexed planes of a bound V4.1 pool, in key-space order.

    Main page regions followed by each owner's index planes, in the same
    order as ``PagedAttentionCache.unit_regions`` and the native backend's
    ``lmcache_mp`` export. BF16 has one main page region; quantized caches
    expose separate data/scale planes and any page padding. The order is the
    stored object's key space, so derive it from the cache's region lists.

    Per-request STATE regions are disjoint from these PAGE regions and are
    excluded. STATE is addressed by request slot, not by page; a positional
    mover would hand one request another's rings.
    """
    names = [name for name, _ in cache.geometry.index_planes]
    return [(f"dsv41.{name}", plane) for name, plane in cache.page_regions] + [
        (f"dsv41.{name}_plane.{owner}", plane)
        for owner, owned in cache.index_planes.items()
        for name, plane in zip(names, owned)
    ]


def ensure_v41_proxy_bound(
    vllm_config,
    layer_name: str = ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
):
    """Bind the proxy pool from outside a forward, and return `(cache, slots)`.

    ``bind_deepseek_v41_proxy_cache`` normally runs on the first real forward.
    The KV-transfer connector needs the carved planes earlier than that --
    ``register_kv_caches`` runs during ``initialize_kv_cache`` -- and a
    connector that registered nothing on the first request would silently
    offload nothing until the second. Binding is idempotent (it compares the
    proxy storage pointer), so the forward re-enters it as a no-op.

    Raises rather than returning None: by this point vLLM has decided a block
    count and allocated the proxy tensor, so a failure here is a wiring fault
    -- the wrong model, or the state-reserve patch never installed -- and
    returning "not yet" would turn it into an offload that quietly does
    nothing.
    """
    sfc = vllm_config.compilation_config.static_forward_context
    proxy = sfc.get(layer_name)
    owner = getattr(proxy, "atom_v41_owner", None)
    if owner is None:
        raise RuntimeError(
            "DeepSeek-V4.1 proxy layer has no model wrapper attached; the KV "
            "transfer connector cannot reach the carved pool. The wrapper sets "
            "`proxy.atom_v41_owner` when it registers the layer."
        )
    builder = owner._deepseek_v41_builder
    if not bind_deepseek_v41_proxy_cache(owner.model, builder, vllm_config, layer_name):
        raise RuntimeError(
            "DeepSeek-V4.1 proxy pool is not allocated yet; the KV transfer "
            "connector must register after vLLM has sized the KV cache."
        )
    return builder.cache, owner.model._atom_v41_slot_allocator
