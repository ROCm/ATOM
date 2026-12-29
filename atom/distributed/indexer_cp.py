# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3 indexer-only context parallel: group access and the exchange.

The indexer scores every 128-token block to pick the top-k that sparse attention
will read. Under TP the index-Q heads shard like KV heads, so at TP4 each rank
gets one head and the decode scorer's ``tl.dot`` runs with M=1 against a
hardware floor of 16. Here every rank instead scores ALL index heads over 1/P of
the blocks (round-robin, ``owner(block) = block % P``) -- same multiply count,
full MMA occupancy -- and an all-to-all routes each head's top-k candidates to
the rank that owns that head. Sparse attention, KV geometry and MoE stay TP.

Scope: v1 requires ``tp_size == num_kv_heads``, which makes the CP group exactly
the TP group. That is why there is no ``new_group`` here: rank r already owns kv
head ``r // num_kv_head_replicas`` (``linear.py``), and with one replica per head
a rank's TP position IS the index head it owns, so the all-to-all's implicit
"chunk j goes to group rank j" mapping is already the right routing. Widening to
TP > num_kv_heads means a strided subgroup per head-set and a collective
``new_group`` on every rank; not wired.

This module is ATOM-native only -- the vLLM/SGLang bridges keep the TP path.
"""

import ctypes
import logging

import torch
import torch.distributed as dist

from atom.config import get_current_atom_config
from atom.distributed.group_agreement import group_agree
from atom.mono.runtime.hip_ipc import check_hip_error, load_runtime
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs

logger = logging.getLogger("atom")


def indexer_cp_enabled() -> bool:
    """True when M3 indexer-only CP is on and validated for this deployment.

    ``Config.__post_init__`` has already cleared the flag (with a warning) for
    every topology ``indexer_cp_unsupported_reason`` rejects, so reading it here
    needs no re-validation.

    Plugin mode is excluded here rather than documented as a convention, because
    getting it wrong is silent. CP widens ``index_q`` to every index head, and
    the plugin helpers reshape it with a ``view`` using the local head count
    (vLLM's ``_decode_topk`` and ``_prefill_topk``, and SGLang's
    ``minimax_m3_sparse_attention_for_sglang``). A 4-head tensor viewed as 1 head
    yields 4x the rows and no error at all. The bridges keep the TP path, so
    the flag must not be able to reach them.
    """
    if is_plugin_mode():
        return False
    config = get_current_atom_config()
    return bool(getattr(config.dcp_config, "indexer_dcp_only", False))


def index_cache_splits(config) -> int:
    """How many ways the indexer key cache is split across the TP ranks.

    Opt-in (``ATOM_M3_INDEX_CACHE_SPLIT=1``) on top of indexer CP. Under CP a
    decode scores block ``b`` (its position in the sequence) on rank ``b % P``
    only, so a split rank keeps only its own index keys: page ``p`` lives on
    rank ``p % P`` at row ``p // P``, and ``BlockManager`` hands the block for
    position ``b`` a page with ``p % P == b % P``. 1 (every rank holds the
    whole cache) without the flag.

    A split rank cannot run the prefill indexer, which scores its head over
    every block, so the flag is for a Mooncake P/D decode only; anything else
    refuses at startup rather than failing on its first prefill.

    Takes the config rather than reading the current one: the scheduler, which
    has to agree with the workers, asks before any current config is set.
    """
    if not envs.ATOM_M3_INDEX_CACHE_SPLIT:
        return 1
    if is_plugin_mode():
        raise NotImplementedError(
            "ATOM_M3_INDEX_CACHE_SPLIT is ATOM-native only; the plugin bridges "
            "keep the whole index cache on every rank"
        )
    if not config.dcp_config.indexer_dcp_only:
        raise ValueError(
            "ATOM_M3_INDEX_CACHE_SPLIT splits the index cache along indexer CP's "
            "blocks and needs ATOM_M3_INDEXER_CP=1 in effect (it is off, or was "
            "turned off for this deployment; see the dcp_config.indexer_dcp_only "
            "line in the log)"
        )
    if config.kv_cache_block_size != 128:
        raise ValueError(
            "a split MiniMax-M3 index cache is one 128-token sparse block a "
            f"KV block; got --block-size {config.kv_cache_block_size}"
        )
    kvt = config.kv_transfer_config or {}
    if not (
        kvt.get("kv_connector") == "mooncake" and kvt.get("kv_role") == "kv_consumer"
    ):
        # The Mooncake P/D consumer is the one deployment that never prefills
        # here and the one connector that receives a split index cache (each
        # rank its own pages, `KVTransferRegion.unit_split`); a producer, an
        # offload tier or another connector would address it by the whole
        # cache's page.
        raise NotImplementedError(
            "ATOM_M3_INDEX_CACHE_SPLIT only serves a Mooncake P/D decode "
            "(kv_connector=mooncake, kv_role=kv_consumer): a split rank cannot "
            f"prefill; got {kvt.get('kv_connector')!r} as {kvt.get('kv_role')!r}"
        )
    return config.tensor_parallel_size


def get_indexer_cp_group():
    """The process group the indexer shards context over.

    Exactly the TP group: see the module docstring for why v1 requires the
    square ``tp_size == num_kv_heads`` case.
    """
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def get_indexer_cp_rank() -> int:
    """This rank's shard index, which is also the index head it owns."""
    return get_indexer_cp_group().rank_in_group


def get_indexer_cp_world_size() -> int:
    return get_indexer_cp_group().world_size


# Above this many bytes of all-to-all payload, RCCL's launch overhead is
# amortized and the all-gather's 4x traffic is the dominant term; below it the
# overhead dominates and the wider-but-cheaper-to-launch collective wins.
#
# Measured on 4xMI355 inside a CUDA graph, us per exchange, sandwiched between
# two kernels exactly as production runs it (_bench_a2a_vs_allgather.py):
#
#   payload   topk=32          topk=64          topk=128
#   8KB       22.1 -> 11.2     --               --
#   128KB     14.9 -> 13.0     17.9 -> 15.5     14.9 -> 13.0
#   512KB     20.6 -> 20.2     20.8 -> 20.1     20.7 -> 20.2   <- crossover
#   640KB     --               21.1 -> 23.2     20.6 -> 22.2
#   1024KB    21.4 -> 29.2     25.7 -> 48.3     21.3 -> 29.2
#
# The crossover lands at 512KB for all three top-k values, i.e. it tracks total
# BYTES and not the tokens/topk factorization -- which is why the threshold is
# expressed in bytes rather than as a token count.
_ALLGATHER_MAX_PAYLOAD_BYTES = 512 * 1024
_MAILBOX_ARCHES = ("gfx950", "gfx1250")


def _mailbox_runtime():
    """The aiter IPC API used only while opening a mailbox.

    ``_should_use_vmm`` is private to aiter. ``CandidateMailbox`` imports these
    outside its fallback, so a renamed symbol fails setup instead of silently
    taking the collective path.

    Needs aiter with ROCm/aiter#6974, which adds every name used here
    (``IPCBufferPool.open_peer_buffers`` included). ``CandidateMailbox`` uses
    ``create(raw_cached=True)`` and requires ROCm 7.14 or later (aiter's
    gfx1250 hipIpc floor, applied on every arch); older ROCm or VMM setups take
    the collective fallback.
    """
    from aiter.dist.device_communicators.custom_all_reduce import (
        IPCBufferPool,
        _should_use_vmm,
    )

    return IPCBufferPool, _should_use_vmm


class CandidateMailbox:
    """Where ``select_exchanged_candidates`` sends each head's candidates: a
    mailbox of 2 banks x ``world`` senders x ``max_rows`` rows x ``MAX_TOPK``
    keys on every rank, mapped by every peer (hipIpc), and this rank's call
    counters.

    Cached memory, as aiter's gluon all-reduce inboxes: polling uncached memory
    is slower.

    Setup failures are agreed before any rank can return a usable mailbox.
    Failures before ``open_peer_buffers`` keep every rank out of the handle
    exchange; failures that return or raise from it are agreed afterward. A
    process that dies inside the exchange before publishing its handle can
    still leave peers in the TCPStore read until the store itself times out.
    """

    MAX_TOPK = 64
    BANKS = 2

    def __init__(self, cpu_group, world: int, max_rows: int, device):
        self.world = world
        self.max_rows = max_rows
        nbytes = self.BANKS * world * max_rows * self.MAX_TOPK * 8
        failure, self._pool = None, None
        IPCBufferPool, _should_use_vmm = _mailbox_runtime()
        try:
            if _should_use_vmm(True):
                raise RuntimeError("hipIpc of cached memory needs ROCm 7.14 or later")
            # All device allocations precede the first agreement. A rank-local
            # OOM therefore makes every rank skip the peer-handle exchange and
            # take the collective fallback.
            self.peers = torch.empty(world, dtype=torch.int64, device=device)
            self.send_calls = torch.zeros(
                world * max_rows, dtype=torch.int32, device=device
            )
            self.recv_calls = torch.zeros(max_rows, dtype=torch.int32, device=device)
            self._pool = IPCBufferPool(device, cpu_group)
            mailbox = self._pool.create("indexer_cp_mailbox", nbytes, raw_cached=True)
            err = load_runtime().hipMemset(
                ctypes.c_void_p(mailbox.data_ptr), 0, ctypes.c_size_t(nbytes)
            )
            check_hip_error(err, operation="hipMemset")
            torch.cuda.synchronize(device)
        except Exception as error:  # noqa: BLE001 - agree every rank-local failure
            failure = error
        if group_agree(failure is None, cpu_group):
            try:
                peers = self._pool.open_peer_buffers("indexer_cp_mailbox")
                self.peers.copy_(torch.tensor(peers, dtype=torch.int64, device="cpu"))
                torch.cuda.synchronize(device)
            except Exception as error:  # noqa: BLE001 - agree every mapping failure
                failure = error
            if not group_agree(failure is None, cpu_group):
                failure = failure or RuntimeError("a peer failed to map the mailbox")
        else:
            failure = failure or RuntimeError("a peer failed to allocate the mailbox")
        if failure is not None:
            if self._pool is not None:
                self._pool.close_peer_buffers()
                self._pool.close()
            raise RuntimeError(f"candidate mailbox: {failure}") from failure

    def fits(self, heads: int, tokens: int, topk: int) -> bool:
        return (
            heads == self.world
            and tokens <= self.max_rows
            and 1 <= topk <= self.MAX_TOPK
        )


_mailbox: CandidateMailbox | None = None


def candidate_mailbox() -> CandidateMailbox | None:
    """The one-launch exchange's mailbox, or None when decode keeps the
    collective (unsupported architecture, no graphs, or mapping failure)."""
    return _mailbox


def _open_candidate_mailbox(device, max_rows: int) -> None:
    global _mailbox
    from aiter.jit.utils.chip_info import get_gfx_runtime

    # The mailbox needs cross-GPU `.wt`/`.cv` to lower to sc0 sc1, as on
    # _MAILBOX_ARCHES. Other architectures keep the collective exchange.
    if _mailbox is not None or get_gfx_runtime() not in _MAILBOX_ARCHES:
        return
    group = get_indexer_cp_group()
    try:
        _mailbox = CandidateMailbox(
            group.cpu_group,
            group.world_size,
            max_rows,
            device,
        )
    except RuntimeError as error:
        # CandidateMailbox agrees recoverable setup failures before raising.
        logger.warning(
            "indexer CP keeps the collective candidate exchange: %s",
            error,
            exc_info=True,
        )


def exchange_candidates(keys: torch.Tensor) -> torch.Tensor:
    """Route each head's local candidates to the rank that owns that head.

    ``keys`` is [heads, tokens, topk] packed sort keys, head-major so that
    ``all_to_all_single``'s split of dim 0 sends head j to group rank j with no
    permutation. The return is [source_shard, tokens, topk] for this rank's one
    head, which ``merge_candidate_keys`` reads with a stride rather than
    copying.

    The payload is ``world * topk`` keys per token regardless of context length,
    which is what makes this cheaper than exchanging full score rows.

    Two transports, picked by payload size. The all-to-all is the minimal one --
    it moves exactly the keys this rank needs -- but RCCL's generic device
    kernel leaves ~5us of idle GPU on EACH side of itself inside a captured
    graph (measured: 5.3us before, 4.9us after, 2.87ms over the 300 calls in one
    decode trace, which is MORE than the 2.75ms the collective itself costs).
    aiter's registered-buffer collectives do not: in the same graph on the same
    stream, its all-reduce of comparable duration leaves 0.00us on both sides.
    Below the crossover that ~10us bubble outweighs sending 4x the bytes.
    """
    group = get_indexer_cp_group()
    if _can_all_gather(keys, group):
        return _exchange_via_all_gather(keys, group)
    received = torch.empty_like(keys)
    dist.all_to_all_single(received, keys, group=group.device_group)
    return received


def _can_all_gather(keys: torch.Tensor, group) -> bool:
    """Whether this exchange takes the all-gather transport.

    EVERY TERM MUST BE RANK-INVARIANT, and that is this function's whole reason
    to exist rather than an incidental property. The two transports are
    different collectives on the same group: if one rank answered True and
    another False, the first would sit in ``custom_all_gather`` while the second
    sat in ``all_to_all_single``, and the group would deadlock with no error at
    all. An earlier version wrapped the collective in ``except (AssertionError,
    RuntimeError, AttributeError): return None`` and fell back per rank, which
    is precisely that hazard -- a per-rank exception is not a per-rank
    recoverable event when the thing that raised is a collective.

    So the decision reads only inputs that are identical on every rank by
    construction, and nothing here can raise:

    * ``ATOM_USE_CUSTOM_ALL_GATHER`` -- the opt-out for aiter's custom gather
      of the large gathers (``embed_head.py`` passes it as ``use_custom``). It
      is set process-wide, never per rank. Honouring it is also what makes
      this transport switchable at all: without it, an operator who disabled
      the custom gather for the other large gathers still got it here. (The
      lossless race draft's small per-position records do not read it; their
      own switch is ``ATOM_SPEC_LOSSLESS_RACE_CUSTOM_GATHER``,
      ``race_sample.race_custom_gather``.)
    * the group's ``ca_comm`` and its ``disabled`` flag -- both fixed when the
      group was built, from world size and topology, which every rank shares.
    * ``should_custom_ag`` -- a pure function of payload bytes and contiguity.
      ``keys`` is [heads, tokens, topk], the same shape on every rank.

    The byte threshold is checked first because it is the performance decision;
    the rest is availability. When availability says no, the all-to-all is
    correct at every size -- just with the bubble documented above.
    """
    if keys.numel() * keys.element_size() > _ALLGATHER_MAX_PAYLOAD_BYTES:
        return False
    if not envs.ATOM_USE_CUSTOM_ALL_GATHER:
        return False
    ca_comm = getattr(getattr(group, "device_communicator", None), "ca_comm", None)
    if ca_comm is None or ca_comm.disabled:
        return False
    return bool(ca_comm.should_custom_ag(keys.view(torch.int32)))


def _exchange_via_all_gather(keys: torch.Tensor, group) -> torch.Tensor:
    """The same routing as the all-to-all, via aiter's bubble-free all-gather.

    Every rank receives every shard's candidates for every head, and then reads
    only its own head -- so this returns the same [source_shard, tokens, topk]
    view the all-to-all writes, sliced out of a 4x larger buffer with no copy.
    ``merge_candidate_keys`` already reads its input through ``SRC_STRIDE``, so
    a strided view costs it nothing.

    Callers must clear ``_can_all_gather`` first. There is deliberately no
    try/except here: see that function for why a per-rank fallback around a
    collective deadlocks rather than recovers.
    """
    world, tokens, topk = keys.shape
    # int64 must be viewed as int32 pairs rather than passed through: aiter's
    # own _INT_TO_FP_VIEW maps int64 -> float64, and float64 is missing from
    # _aiter_dtype_id's table, so the int64 path raises "Unsupported dtype:
    # torch.float64" (aiter/utility/dtypes.py:57). The kernel is a pure memcpy
    # parametrized only by sizeof(T), so splitting each key into two int32 lanes
    # is value-preserving.
    gathered = group.custom_all_gather(keys.view(torch.int32))
    # [world(src), world(head), tokens, topk] -- take this rank's head from
    # every source shard.
    return gathered.view(torch.int64).view(world, world, tokens, topk)[
        :, group.rank_in_group
    ]


def warmup_exchange(device, max_mailbox_rows: int, before_collective=None) -> None:
    """Run one eager all-to-all so capture never sees NCCL's lazy setup.

    NCCL establishes peer connections on a group's first collective. Doing that
    inside a CUDA graph capture hangs, so this must run before the capture loop
    -- it is a correctness requirement, not a warm cache. The model warmup pass
    does NOT cover it: that pass is prefill-only, and prefill stays on the TP
    path, which issues no all-to-all at all.

    The payload is one int64 per peer. Connection setup is per-group, not
    per-shape, and an all-to-all touches every peer whatever the size -- so the
    only thing that matters is that every rank passes the SAME shape, which
    taking no shape argument guarantees.

    BOTH transports are warmed explicitly rather than by calling
    ``exchange_candidates``. A tiny probe routes to the all-gather branch, so
    going through the dispatcher would warm aiter and leave RCCL cold -- and
    then a large batch at capture time would hit the all-to-all's lazy setup
    inside the graph, which is exactly the hang this function exists to prevent.

    The all-gather half still goes through ``_can_all_gather``, so a deployment
    that disabled aiter's custom gather warms only what it will actually run
    instead of raising here. That predicate is monotonic in payload size, so
    clearing it for the probe implies clearing it for the larger production
    payload -- the warmup cannot pass for a transport production then skips.

    It then opens the one-launch exchange's mailbox, a collective that capture
    must not see either. ``max_mailbox_rows`` is the runner's
    ``max_num_seqs * (mtp_k + 1)``, with the drafter's resolved ``mtp_k`` (0
    without one) rather than the possibly unset speculative config field.
    """
    if not indexer_cp_enabled():
        return
    world = get_indexer_cp_world_size()
    probe = torch.zeros((world, 1, 1), dtype=torch.int64, device=device)
    group = get_indexer_cp_group()
    received = torch.empty_like(probe)
    if before_collective is not None:
        before_collective()
    dist.all_to_all_single(received, probe, group=group.device_group)
    if _can_all_gather(probe, group):
        _exchange_via_all_gather(probe, group)
    torch.cuda.synchronize()
    _open_candidate_mailbox(device, max_mailbox_rows)
