# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where a sampling's units hand each other their work outside one launch.

Over TP ranks (`markov_sample_across_ranks`), one uncached peer buffer a rank
(`atom.mono.runtime.peer_memory.PeerBuffer`) and the launch count that tags
it (``launch_counts``). A token t is its owner rank's, ``t % tp_size``, the
``t // tp_size``-th of the tokens that rank owns. The buffer
(`SamplePeerLayout`), each region on a cache line of its own:

* the candidate flags (`Mailbox` pairs, ``[owned_tokens, tp_size]``): rank
  r's candidates of an owned token are in;
* the q-row flags (pairs, ``[max_num_tokens]``): the owner's q row of the
  token is in;
* a replicated launch's candidate flags (pairs, `replicated_entries`, laid
  out as its candidate rows below);
* the task claims (Int64, `task_claims` words: ``max_num_tokens +
  owned_tokens``, or a replicated launch's twice its tokens where more;
  `queue.claim_unit`, tagged by launch), each read and swapped by the
  rank's own CTAs alone: a token's candidates, then an owned token's
  sampling (a replicated launch's: every token's);
* the candidate rows (``[owned_tokens, tp_size, candidate_row_words]``
  words, pushed by every rank into the owner's buffer): the row's header
  (`candidate_header_words`: the candidates' count, then each of the rank's
  head blocks' head, 4 words each), then up to `MAX_NUM_Q_CANDIDATES`
  entries (global id, key << 16 | low half), the rank's selection in id
  order;
* the q rows (``[max_num_tokens, Q_ROW_WORDS]`` words, pushed by the owner
  into every rank's buffer): the stored ids (`MAX_NUM_Q_CANDIDATES` words),
  the probs (as many), the meta (n, sampled slot) and the drafted id;
* a replicated launch's (`replicated_tokens`) candidate rows (as the
  owner's), ``[2, REPLICATED_MAX_TOKENS, tp_size]`` rows but the
  second half cut to the tokens a batch holds (`replicated_index`): every
  rank pushes its candidates of every token into every rank's buffer, half
  ``launch parity`` of them.

Plain words, read once their pair carries the launch's tag. One copy of
each: a rank starts its next launch past its last one's every q row, each
pushed by the one CTA that ran the token's sampling past its reads of the
candidates (an owner CTA that lost the task reads none), so every owner is
past its reads of the candidates the next launch overwrites, and an owner
pushes the next launch's q rows past that launch's candidates of every
rank, so every rank is past its reads of the last launch's q rows.

A replicated launch has no q rows: each rank samples every token itself from
the same candidates, so no rank waits on another past them. The previous
launch may then still be reading its own buffer when a peer's next launch
pushes into it, hence the two halves, a launch's the one its count's parity
picks: a rank pushes launch L + 2's candidates only past its launch L + 1's
sampling, which waits on every rank's launch L + 1 candidates, each pushed
past that rank's launch L. Its regions are apart from the owner launch's, so
a batch that changes form between launches overwrites nothing still read.

``launch_counts`` (``[2]`` int32, ordinary device memory): the launch count,
then the arrival count of the launch's CTAs; the last CTA to arrive moves
the count on (`markov_sample_across_ranks`). Every rank runs the same
launches, so every rank's count is the same: the launch's tag
(`Mailbox.of_launch`). Zero at allocation, as is the buffer, so no pair
or claim left there carries a launch's tag.

On one rank, none: nothing there hands off across ranks
(`open_sample_peers`)."""

import functools
import logging
from typing import NamedTuple

import torch

from atom.model_ops.spec_sampling.draft.unit_plan import THREADS
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.utils import envs

logger = logging.getLogger("atom")

#: The widest store row: a selected id a thread.
MAX_NUM_Q_CANDIDATES = THREADS
#: A q row's words: the ids, the probs, the meta (n, sampled slot) and the
#: drafted id (int32, a word of padding).
Q_ROW_IDS_WORD = 0
Q_ROW_PROBS_WORD = MAX_NUM_Q_CANDIDATES
Q_ROW_META_WORD = 2 * MAX_NUM_Q_CANDIDATES
Q_ROW_OUT_WORD = Q_ROW_META_WORD + 2
Q_ROW_WORDS = Q_ROW_OUT_WORD + 2
#: A head's words (max bits, lowest id at it, Z bits, 0), and a candidate
#: row header's first quad (the count, 0, 0, 0).
HEAD_WORDS = 4
#: A `Mailbox` pair's bytes.
PAIR_BYTES = 8
#: A task claim's bytes (`queue.claim_unit`'s Int64).
CLAIM_BYTES = 8
#: Every region starts on a cache line of its own.
CACHE_LINE_BYTES = 128


def _cache_line_aligned(nbytes: int) -> int:
    return -(-nbytes // CACHE_LINE_BYTES) * CACHE_LINE_BYTES


def candidate_header_words(num_rank_blocks: int) -> int:
    """A candidate row's header: the count's quad, then each of the rank's
    ``num_rank_blocks`` head blocks' head."""
    return HEAD_WORDS * (1 + num_rank_blocks)


def candidate_row_words(num_rank_blocks: int) -> int:
    """A candidate row's words: its header, then `MAX_NUM_Q_CANDIDATES`
    entries of two words."""
    return candidate_header_words(num_rank_blocks) + 2 * MAX_NUM_Q_CANDIDATES


def owned_tokens(max_num_tokens: int, tp_size: int) -> int:
    """The most tokens of a batch of up to ``max_num_tokens`` one of
    ``tp_size`` ranks owns (token t rank ``t % tp_size``'s)."""
    return -(-max_num_tokens // tp_size)


#: The most tokens a replicated launch (`markov_sample_across_ranks`) takes:
#: every rank samples each of them itself, a CTA a token, so a batch past a
#: few would only repeat the owner launch's work on every rank. At 8 the
#: replicated launch is still the faster (MI355X, TP8: ~1-2 us a launch).
REPLICATED_MAX_TOKENS = 8


def replicated_tokens(max_num_tokens: int) -> int:
    """The most tokens of a batch of up to ``max_num_tokens`` a replicated
    launch takes."""
    return min(max_num_tokens, REPLICATED_MAX_TOKENS)


#: The GPUs the replicated launch was measured on, where it is the default.
#: Its build is no arch-specific code (every target's compiles), but no other
#: GPU has timed it; elsewhere a batch takes the owner launch unless
#: ``ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`` says otherwise.
REPLICATED_LAUNCH_ARCHS = ("gfx950",)


def _runtime_arch() -> str | None:
    """The GPU this process runs on (None where it cannot tell)."""
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime()
    except Exception:  # noqa: BLE001
        return None


@functools.cache
def replicated_launch_cap() -> int:
    """The most tokens a batch hands to the replicated launch:
    ``ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`` where set (0: every batch takes
    the owner launch), never past `REPLICATED_MAX_TOKENS`; unset,
    `REPLICATED_MAX_TOKENS` on the GPUs it was measured on
    (`REPLICATED_LAUNCH_ARCHS`), 0 elsewhere, said once. The same q rows and
    ids either way. Read once; the regions stay sized for `replicated_tokens`
    whatever it says."""
    cap = envs.ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS
    if cap is not None:
        return min(cap, REPLICATED_MAX_TOKENS)
    arch = _runtime_arch()
    if arch in REPLICATED_LAUNCH_ARCHS:
        return REPLICATED_MAX_TOKENS
    logger.info(
        "ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS: the replicated draft sampling "
        "launch was measured on %s only, this GPU is %s: every batch takes the "
        "owner launch (the same ids); set the variable to enable it",
        ", ".join(REPLICATED_LAUNCH_ARCHS),
        arch,
    )
    return 0


def replicated_entries(max_num_tokens: int, tp_size: int) -> int:
    """A replicated region's entries (flags, rows): half 0 holds
    `REPLICATED_MAX_TOKENS` tokens' worth, half 1 the batch's
    (`replicated_index`), ``tp_size`` ranks a token."""
    return (REPLICATED_MAX_TOKENS + replicated_tokens(max_num_tokens)) * tp_size


def replicated_index(parity: int, token_idx: int, source_rank: int, tp_size: int):
    """The entry of ``source_rank``'s candidates of token ``token_idx`` in a
    replicated region, half ``parity`` (the launch count's)."""
    return (parity * REPLICATED_MAX_TOKENS + token_idx) * tp_size + source_rank


def task_claims(max_num_tokens: int, tp_size: int) -> int:
    """The claim words of a rank's tasks of a batch of up to
    ``max_num_tokens`` tokens: each token's candidates, then each owned
    token's sampling (a replicated launch: each token's)."""
    return max(
        max_num_tokens + owned_tokens(max_num_tokens, tp_size),
        2 * replicated_tokens(max_num_tokens),
    )


class SamplePeerLayout(NamedTuple):
    """The byte layout of a sample peer buffer (the module's): each region's
    first byte, and ``nbytes`` the whole buffer."""

    q_row_flags_offset: int
    claims_offset: int
    candidates_offset: int
    q_rows_offset: int
    replicated_flags_offset: int
    replicated_rows_offset: int
    nbytes: int

    @property
    def data_byte_offset(self) -> int:
        """The first byte past the flags and the task claims: the candidate
        rows'."""
        return self.candidates_offset


def sample_peer_layout(
    max_num_tokens: int, num_rank_blocks: int, tp_size: int
) -> SamplePeerLayout:
    """The layout for any sampling of up to ``max_num_tokens`` tokens over
    ``tp_size`` ranks, each rank's plane row ``num_rank_blocks`` head blocks;
    the candidate flags from byte 0."""
    num_owned = owned_tokens(max_num_tokens, tp_size)
    num_replicated = replicated_entries(max_num_tokens, tp_size)
    q_row_flags_offset = _cache_line_aligned(num_owned * tp_size * PAIR_BYTES)
    replicated_flags_offset = q_row_flags_offset + _cache_line_aligned(
        max_num_tokens * PAIR_BYTES
    )
    claims_offset = replicated_flags_offset + _cache_line_aligned(
        num_replicated * PAIR_BYTES
    )
    candidates_offset = claims_offset + _cache_line_aligned(
        task_claims(max_num_tokens, tp_size) * CLAIM_BYTES
    )
    q_rows_offset = candidates_offset + _cache_line_aligned(
        num_owned * tp_size * candidate_row_words(num_rank_blocks) * 4
    )
    replicated_rows_offset = q_rows_offset + _cache_line_aligned(
        max_num_tokens * Q_ROW_WORDS * 4
    )
    nbytes = replicated_rows_offset + _cache_line_aligned(
        num_replicated * candidate_row_words(num_rank_blocks) * 4
    )
    return SamplePeerLayout(
        q_row_flags_offset,
        claims_offset,
        candidates_offset,
        q_rows_offset,
        replicated_flags_offset,
        replicated_rows_offset,
        nbytes,
    )


class SamplePeers(NamedTuple):
    """A rank's sample buffer as a launch takes it: its own bytes
    (``bytes``, uint8), every rank's base (``peer_bases``, int64, by TP
    rank) and the launch count words (``launch_counts``)."""

    bytes: torch.Tensor
    peer_bases: torch.Tensor
    launch_counts: torch.Tensor


def open_sample_peers(
    owner, nbytes: int, group, tp_rank: int, tp_size: int, device
) -> SamplePeers:
    """``owner``'s sample buffer of ``nbytes`` over the ``tp_size`` ranks of
    ``group`` (its CPU group; None at one rank), collective over it: every
    rank must reach it. Zeroed once, every rank past its zeroing before any
    rank can launch (device sync, then a group barrier: a peer's first push
    is never wiped by a zeroing still queued here). Its mappings close when
    ``owner`` is dropped. On one rank no launch reads it: no bytes, its one
    base the group's one rank."""
    launch_counts = torch.zeros(2, dtype=torch.int32, device=device)
    if tp_size == 1:
        local_bytes = torch.zeros(0, dtype=torch.uint8, device=device)
        local_base = torch.tensor(
            [local_bytes.data_ptr()], dtype=torch.int64, device=device
        )
        return SamplePeers(local_bytes, local_base, launch_counts)
    buffer, _ = owned_peer_buffer(owner, nbytes, group, tp_rank, tp_size, device)
    buffer.bytes.zero_()
    torch.cuda.synchronize(device)
    torch.distributed.barrier(group=group)
    return SamplePeers(buffer.bytes, buffer.addresses, launch_counts)
