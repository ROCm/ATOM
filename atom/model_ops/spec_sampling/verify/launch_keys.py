# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What keys a ratio verify launch (`ratio_verify`): the symbol its build
compiles under, and the arguments its step sets.

The kernel symbols, the three kernels' in one place: every parameter a
build compiles in is in its symbol (`build_key.kernel_symbol`), a value a
step passes at run time is not. A field means one parameter across them:
``slots_per_req``, ``num_tiles`` / ``num_vocab_shards`` /
``vocab_shard_size`` a token's (`LogitShards`), ``logit_format`` the logits'
element format (`LogitFormat`), ``filtered`` / ``has_per_req_top_k`` /
``has_per_req_top_p``, ``num_q_candidates`` the q store's,
``index_entry_words`` the words of an input id, ``slices_per_tile`` the
waves a tile of the tile statistics, ``block_verification`` the chain's
block rule, ``sr`` a digest of the chain's forced acceptance rates (present
only where it has one, `synthetic_rates_tag`).

The step arguments: each launch's `launch_replay.StepArg` names one, and
`ratio_verify` resolves every one of them once a step (`StepValues`: a
tensor's address, 0 for an absent one; the logits' vocab shard stride; a
filter's value; the Philox step; a filtered launch's tag), so no kernel's
host entry takes a tensor for its address alone."""

import hashlib
import struct
from collections.abc import Mapping
from enum import StrEnum

import torch

from atom.model_ops.spec_sampling.verify.layout import LogitFormat
from atom.model_ops.spec_sampling.verify.logits import LogitShards
from atom.mono.plan.build_key import kernel_symbol
from atom.mono.runtime.launch_replay import StepArg


def stats_symbol(
    slots_per_req: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    geometry: LogitShards,
    slices_per_tile: int,
    fmt: LogitFormat,
    push: bool = False,
) -> str:
    """`softmax_tile_stats_from_logits`' build; ``slices_per_tile`` the waves
    a tile; ``push``: each rank's own shard's tiles, stored into every
    rank's statistics (`logits.StatsPush`), a build without it named as
    before."""
    return kernel_symbol(
        "softmax_tile_stats",
        slots_per_req=slots_per_req,
        num_vocab_shards=geometry.num_vocab_shards,
        vocab_shard_size=geometry.vocab_shard_size,
        logit_format=fmt.name,
        filtered=filtered,
        has_per_req_top_k=has_per_req_top_k,
        has_per_req_top_p=has_per_req_top_p,
        slices_per_tile=slices_per_tile,
        **_peer_field(geometry),
        **({"push": True} if push else {}),
    )


def _peer_field(geometry: LogitShards) -> dict:
    """The symbol field of a build whose shards lie in peer buffers
    (`LogitShards.peer_tables`): none for any other, named as before."""
    return {"peer_tables": True} if geometry.peer_tables else {}


def renorm_symbol(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    num_index_entry_words: int,
    fmt: LogitFormat,
) -> str:
    """`top_k_top_p_renorm_from_tile_stats`' build."""
    return kernel_symbol(
        "top_k_top_p_renorm",
        slots_per_req=slots_per_req,
        num_tiles=geometry.num_tiles,
        num_vocab_shards=geometry.num_vocab_shards,
        vocab_shard_size=geometry.vocab_shard_size,
        logit_format=fmt.name,
        num_q_candidates=num_q_candidates,
        filtered=filtered,
        has_per_req_top_k=has_per_req_top_k,
        has_per_req_top_p=has_per_req_top_p,
        index_entry_words=num_index_entry_words,
        **_peer_field(geometry),
    )


def chain_speculative_sampling_symbol(
    slots_per_req: int,
    geometry: LogitShards,
    num_q_candidates: int,
    block_verification: bool,
    fmt: LogitFormat,
    filtered: bool,
    has_per_req_top_k: bool,
    has_per_req_top_p: bool,
    num_index_entry_words: int,
    synthetic_rates: tuple[float, ...] | None = None,
) -> str:
    """`chain_speculative_sampling_from_renorm`'s build; filtered, its
    floor units' counts and finish (``filtered`` ..
    ``num_index_entry_words`` the renorm's, `renorm_symbol`; 0
    unfiltered); under forced acceptance its conditional rates
    (`synthetic_rates_tag`), a build without them named as before."""
    forced = {}
    if synthetic_rates is not None:
        forced["sr"] = synthetic_rates_tag(synthetic_rates)
    return kernel_symbol(
        "chain_speculative_sampling",
        slots_per_req=slots_per_req,
        num_vocab_shards=geometry.num_vocab_shards,
        vocab_shard_size=geometry.vocab_shard_size,
        logit_format=fmt.name,
        num_q_candidates=num_q_candidates,
        block_verification=block_verification,
        filtered=filtered,
        has_per_req_top_k=has_per_req_top_k,
        has_per_req_top_p=has_per_req_top_p,
        index_entry_words=num_index_entry_words,
        **forced,
        **_peer_field(geometry),
    )


def synthetic_rates_tag(synthetic_rates: tuple[float, ...]) -> str:
    """Forced acceptance's conditional rates as a symbol field: the first 12
    hex digits of the SHA-1 of each rate's fp32 bits in hex, ``x`` between
    them. The build compiles the rates in; the symbol (and the compile
    cache's directory it names) stays one fixed length past the unforced
    name, whatever the slot count."""
    bits = "x".join(
        f"{struct.unpack('<I', struct.pack('<f', rate))[0]:08x}"
        for rate in synthetic_rates
    )
    return hashlib.sha1(bits.encode()).hexdigest()[:12]


class VerifyArg(StrEnum):
    """A step argument of the verify's launches, by the name they declare."""

    OUTPUT_TOKEN_IDS = "output_token_ids"
    VERIFY_OUTCOME = "verify_outcome"
    LOGITS = "logits"
    VOCAB_SHARD_STRIDE = "vocab_shard_stride"
    CU_NUM_DRAFT_TOKENS = "cu_num_draft_tokens"
    INPUT_IDS = "input_ids"
    TEMPERATURES = "temperatures"
    TOP_K_PTR = "top_k_ptr"
    TOP_K_VAL = "top_k_val"
    TOP_P_PTR = "top_p_ptr"
    TOP_P_VAL = "top_p_val"
    Q_IDS = "q_ids"
    Q_PROBS = "q_probs"
    Q_META = "q_meta"
    Q_ROW_BASE = "q_row_base"
    NOISE_STREAM_IDS = "noise_stream_ids"
    STEP = "step"
    LAUNCH_TAG = "launch_tag"


#: A step's value of every `VerifyArg`.
StepValues = Mapping[VerifyArg, int | float]


def step_args(values: StepValues, *names: VerifyArg) -> tuple[StepArg, ...]:
    """The `StepArg` of each of ``names``, at its value in ``values``."""
    return tuple(StepArg(name, values[name]) for name in names)


def index_entry_words(index_tensor: torch.Tensor) -> int:
    """32-bit words an entry of the int32 or int64 index tensor
    ``index_tensor``: a build constant, as a launch indexes it."""
    assert index_tensor.dtype in (torch.int32, torch.int64), index_tensor.dtype
    return 2 if index_tensor.dtype == torch.int64 else 1
