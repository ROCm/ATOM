# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio build's host side (``ratio_launch.RatioHeadBuild``): the head's launch
verifying a lossless drafter's sampled step by the probability ratio
(``spec_sampling.verify``'s ``ratio_verify``) over the step's logits as every
rank's launch holds them, each rank its own vocab shard's, a token's tiles cut
shard by shard (``num_tiles``); the launch's device side is ``ratio``.

What it is built for (``RatioVerifyBuild``, a build a filter variant:
``filter_variant_builds``), the arguments it takes past the head's (``ARGS``),
which CTAs run its stages (``cta_plan``: its tile statistics' spread,
``stats_plan``), and
its hand-offs, laid out once a head (every filter variant's alike: a head's
builds share its buffer), in two parts of the head's peer buffer:

- plain words in its never-zeroed part (``plain_regions``,
  ``PeerBuffer.plain``), each written before any read of it in a launch: LG
  a rank's logits [token][vocab shard] in the head's bf16; TILE_MAX /
  TILE_ARGMAX / TILE_EXP_SUM and COUNTS the tile statistics (TSTAT,
  [token][tile], a filtered token's window counts too) every rank pushes
  of its own tiles, COUNTS a pending token's fine counts too, in place of
  its window counts once every rank has read them; COARSE_BINS a pending
  token's coarse bins every rank pushes, [source rank][token][bin], a bin
  its ids and their mass (``COARSE_BIN_WORDS``); SURVIVOR_MASS a token's
  survivors' mass a tile (``RenormedProbs.survivor_mass``, [token][tile]):
  a pending token's mass above its floor bin, pushed by the tile's rank,
  then its own; Q_CANDIDATE_LOGITS a draft token's stored q's logits
  [token][place] (``ratio_q_logits``), each pushed by its id's rank;
- tagged flags (``peer_regions``), each announcing plain words of one
  hand-off: TSTAT_READY a tile's statistics [token][tile], pushed by the
  tile's rank; COARSE_READY / FINE_READY a pending token's coarse bins and
  fine counts [source rank][token]; Q_CANDIDATE_LOGITS_READY a rank's
  stored q's logits of a token [source rank][token]; and this rank's own,
  LG_READY a task's logits [task] and RENORMED a token's renormed
  probabilities [token]. Race carries the values in the tagged pairs
  themselves, locally per stripe and across ranks per (token, rank).

Every plain region and every flag peers push into is read by the other ranks
or pushed into by them, so each is kept in two copies, a launch's by its
tag's parity, as the head's other such regions (``kernel``); this rank's own
flags, one. This rank's own work (``scratch_regions``: the rest of the
renormed probabilities, a pending token's record and floor) lies in a device
buffer of the head's own, read by this rank alone, each region at an offset
the build fixes from the launch's ``scratch`` argument (``scratch_layout``).
"""

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from atom.model_ops.spec_sampling.sampling_filter import (
    RequestFilters,
    request_filters,
)
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.targets import RACE_REF_SHARD
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    RENORM_NAMES,
    ChainBuild,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import BINS, floor_work
from atom.model_ops.spec_sampling.verify.layout import (
    BF16,
    SCRATCH_ALIGN,
    TILE,
    WINDOW,
)
from atom.model_ops.spec_sampling.verify.layout import THREADS as VERIFY_THREADS
from atom.model_ops.spec_sampling.verify.logits import LogitShards
from atom.model_ops.spec_sampling.verify.race_plan import (
    MAX_RANKS,
    RACE_STRIPES,
    RACE_WORDS,
    ctas_per_slot,
)
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifySpec,
    filter_variant,
    warmup_forms,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    RenormBuildParams,
    RenormedProbs,
    WindowRead,
    renorm_build_params,
    renormed_probs,
)
from atom.mono.device import target
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import Writers, byte_layout
from atom.mono.runtime.consensus import MonoUnsupported

#: The head's logits (``common.logit_put``: the shard's dot rounded to bf16,
#: the original LM head's rounding).
LOGIT_FORMAT = BF16

# Measured window reads by target and complete shard geometry. A per-request
# top-k changes the instruction schedule even at the same tile count.
_WINDOW_READS = {
    ("gfx950", LogitShards(2, 64640, 4096), False): WindowRead.OFFSET,
    ("gfx950", LogitShards(2, 64640, 4096), True): WindowRead.OFFSET,
    ("gfx950", LogitShards(8, 16160, 4096), False): WindowRead.OFFSET_SHIFT,
    ("gfx950", LogitShards(8, 16160, 4096), True): WindowRead.OFFSET,
}
#: 32-bit words an input id (``launch_keys.index_entry_words``): the runner's
#: int32 ids.
INPUT_ID_WORDS = 1
#: Bytes of a word (an fp32 or int32 statistic) and a count (int16: a
#: window's or a fine one).
WORD_BYTES = 4
COUNT_BYTES = 2
#: Words a coarse bin a rank pushes (``plain_regions``' COARSE_BINS): its
#: ids, its fixed-point mass's low and high words and one unread, a 16-byte
#: store.
COARSE_BIN_WORDS = 4


class RaceMode(str, Enum):
    """What the head emits for a sampled Race row."""

    CHAIN = "chain"
    ANCHOR = "anchor"
    FUSED = "fused"


# The fused head targets gfx950. The standalone reducer also supports wave32.
FUSED_WAVE_SIZE = 64


def race_mode(
    armed: bool, vocab_shard_size: int, tp_size: int, slots_per_req: int
) -> RaceMode:
    """Resolve once for all widths and filters. A fused request's
    (position, rank) records must fit one wave of the eight-rank reducer."""
    if not armed:
        return RaceMode.CHAIN
    if (
        tp_size == MAX_RANKS
        and 2 <= slots_per_req <= FUSED_WAVE_SIZE // tp_size
        and vocab_shard_size == RACE_REF_SHARD
    ):
        return RaceMode.FUSED
    return RaceMode.ANCHOR


# A peer push can overlap the preceding launch. The writer determines
# both the allocation and which flags are indexed by launch parity.
FLAG_WRITERS = {
    "lg_ready": Writers.SELF,
    "tstat_ready": Writers.GROUP,
    "coarse_ready": Writers.GROUP,
    "fine_ready": Writers.GROUP,
    "renormed": Writers.SELF,
    "race_part_ready": Writers.SELF,
    "race_ready": Writers.GROUP,
    "q_candidate_logits_ready": Writers.GROUP,
}
PUSHED_FLAGS = tuple(
    name for name, writer in FLAG_WRITERS.items() if writer == Writers.GROUP
)
#: A slot tile's waves the tile statistics may share it over
#: (``softmax_tile_stats_from_logits.slices_per_tile``: a slice a wave64),
#: the most first (``stats_plan``).
STATS_WAVES_PER_TILE = (4, 2, 1)

#: The verify's arguments past the head's (``common.HEAD_ARGS``), by the verify
#: kernels' names for them (``renorm.kernel_args``, the chain's
#: ``CHAIN_ARGS``), in the order its stages first read them
#: (``kernargs.stage_args``): the step's filters and its requests' spans
#: (the tile statistics); ``scratch``, this rank's own work
#: (``scratch_layout``: its regions at offsets the build fixes); its drafts
#: and the drafter's stored q (the renorm, ``RatioVerifyInputs``); the
#: verify's outputs (``IdVerifier.out``, ``spec_status``) and noise (the
#: chain). A nonzero ``race_row_base`` points to the staged Race rows.
ARGS = (
    "top_k_ptr",
    "top_k_val",
    "top_p_ptr",
    "top_p_val",
    "cu_num_draft_tokens",
    "scratch",
    "input_ids",
    "q_row_base",
    "q_ids",
    "q_probs",
    "q_meta",
    "output_token_ids",
    "verify_outcome",
    "noise_stream_ids",
    "step",
    "race_row_base",
    "race_logits",
    "race_stats",
)
#: ``RenormedProbs``' fields this rank's own work holds: all but the one
#: every rank pushes into (``plain_regions``' SURVIVOR_MASS).
RENORM_SCRATCH_FIELDS = tuple(
    name for name in RenormedProbs._fields if name != "survivor_mass"
)
#: ``FloorWork``'s fields this rank's own work holds, by the renorm kernel's
#: names for them: a slot's CTA finishes its pending token itself, no queue,
#: and the coarse bins are every rank's (``plain_regions``).
FLOOR_SCRATCH_REGIONS = {
    "record": "pending_record",
    "floor_bin": "floor_bin_ptr",
    "n_above": "n_above_ptr",
    "mass_above": "mass_above_ptr",
}
#: This rank's own work's regions (``scratch_layout``), each by the renorm
#: kernel's name for it: a ``RENORM_SCRATCH_FIELDS`` field's
#: ``<field>_out``, then ``FLOOR_SCRATCH_REGIONS``.
SCRATCH_REGIONS = (
    *(f"{name}_out" for name in RENORM_SCRATCH_FIELDS),
    *FLOOR_SCRATCH_REGIONS.values(),
)
#: The verify stages' arguments that are this rank's copy of a plain region
#: (``plain_regions``), by the renorm's and the chain's names
#: (``RENORM_NAMES``) -> the region.
PLAIN_ARGS = {
    "tile_max_ptr": "tile_max",
    "tile_argmax_ptr": "tile_argmax",
    "tile_exp_sum_ptr": "tile_exp_sum",
    "counts_ptr": "counts",
    "survivor_mass_out": "survivor_mass",
    RENORM_NAMES["survivor_mass_out"]: "survivor_mass",
}


@dataclass(frozen=True)
class RatioVerifyBuild:
    """What a ratio build's verify is built for: a request's
    ``slots_per_req`` tokens (its drafts and its bonus), its stored q's
    ``num_q_candidates`` entries a row, the step's filter variant
    (``filter_variant``: ``filtered``, ``has_per_req_top_k``,
    ``has_per_req_top_p``) and whether a sampled request verifies its drafts
    as one block (``block_verification``, ``RatioVerifyInputs.block``). Its
    logits are the head's (``LOGIT_FORMAT``), its input ids the runner's
    (``INPUT_ID_WORDS``)."""

    slots_per_req: int
    num_q_candidates: int
    filtered: bool
    has_per_req_top_k: bool
    has_per_req_top_p: bool
    block_verification: bool
    # Conditional per-position acceptance rates, fp32-rounded by the sampler.
    synthetic_rates: tuple[float, ...] | None = None
    race: RaceMode = RaceMode.CHAIN

    def __post_init__(self):
        if self.synthetic_rates is not None:
            assert len(self.synthetic_rates) == self.slots_per_req - 1

    @classmethod
    def of(
        cls,
        filters: RequestFilters,
        slots_per_req: int,
        num_q_candidates: int,
        block_verification: bool,
        synthetic_rates: tuple[float, ...] | None = None,
        *,
        race: RaceMode = RaceMode.CHAIN,
    ) -> "RatioVerifyBuild":
        """The build of a step whose filters are ``filters``
        (``request_filters``)."""
        return cls(
            slots_per_req,
            num_q_candidates,
            filters.filtered,
            filters.has_per_req_top_k,
            filters.has_per_req_top_p,
            block_verification,
            synthetic_rates,
            race,
        )

    @property
    def filters(self) -> RequestFilters:
        """Its filter variant (``filter_variant``: no values)."""
        return RequestFilters(
            None, self.has_per_req_top_k, self.has_per_req_top_p, self.filtered
        )

    def window_read(self, arch: str, shards: LogitShards) -> WindowRead:
        """Use a measured alignment for filtered logits on a matching layout."""
        if not self.filtered:
            return WindowRead.TILE_MAX
        return _WINDOW_READS.get(
            (arch, shards, self.has_per_req_top_k), WindowRead.TILE_MAX
        )

    def renorm_params(self, shards: LogitShards) -> RenormBuildParams:
        """Its renorm's constants (``ratio``'s stages C and C') over a
        token's logits cut as ``shards`` (``geometry``)."""
        return renorm_build_params(
            self.slots_per_req,
            shards,
            self.num_q_candidates,
            self.filtered,
            self.has_per_req_top_k,
            self.has_per_req_top_p,
            INPUT_ID_WORDS,
            LOGIT_FORMAT,
        )

    def chain_build(self, shards: LogitShards) -> ChainBuild:
        """Its chain's constants (``ratio``'s stage D) over a token's logits
        cut as ``shards``: no slot left pending, each finished by its slot's
        CTA before the chain reads it."""
        return ChainBuild(
            self.slots_per_req,
            shards,
            self.num_q_candidates,
            self.block_verification,
            LOGIT_FORMAT,
            None,
            synthetic_rates=self.synthetic_rates,
        )


def filter_variant_builds(
    slots_per_req: int,
    num_q_candidates: int,
    block_verification: bool,
    synthetic_rates: tuple[float, ...] | None = None,
    *,
    race: RaceMode = RaceMode.CHAIN,
) -> list[RatioVerifyBuild]:
    """A build of each filter variant a step can launch (``warmup_forms``)."""
    return [
        RatioVerifyBuild.of(
            filter_variant(request_filters(top_ks, top_ps, 1)),
            slots_per_req,
            num_q_candidates,
            block_verification,
            synthetic_rates,
            race=race,
        )
        for top_ks, top_ps in warmup_forms(1, "cpu")
    ]


def ratio_verify_builds(
    spec: RatioVerifySpec | None, num_tokens_per_req: int, vocab_size: int, tp_size: int
) -> tuple[RatioVerifyBuild, ...]:
    """Fused verify requires identical q rows and returns ids without a broadcast.
    Gathered drafts retain the logits verify and its broadcast."""
    if spec is None or not spec.ids_agree:
        return ()
    return tuple(
        filter_variant_builds(
            num_tokens_per_req,
            num_q_candidates_for(vocab_size),
            spec.block,
            spec.synthetic_rates,
            race=race_mode(
                spec.race_armed, vocab_size // tp_size, tp_size, num_tokens_per_req
            ),
        )
    )


def geometry(vocab_shard_size: int, tp_size: int) -> LogitShards:
    """A token's logits over the ``tp_size`` ranks' vocab shards of
    ``vocab_shard_size`` ids, each shard cut into tiles on its own."""
    return LogitShards(tp_size, vocab_shard_size, TILE)


def num_tiles(vocab_shard_size: int, tp_size: int) -> int:
    """Tiles a token's logits (``geometry``)."""
    return geometry(vocab_shard_size, tp_size).num_tiles


class StatsPlan(NamedTuple):
    """How a ratio build's launch spreads its slot tiles' statistics (a
    token's tiles of this rank's shard, ``ratio``'s stage B) over its CTAs:
    ``waves_per_tile`` waves a slot tile, ``tiles_per_cta`` a CTA's (one a group of
    ``waves_per_tile`` waves), CTAs ``0 .. num_ctas - 1`` each ``rounds`` times."""

    waves_per_tile: int
    tiles_per_cta: int
    num_ctas: int
    rounds: int


def stats_plan(num_tokens: int, tiles_per_shard: int, tasks: int) -> StatsPlan:
    """The ``StatsPlan`` of ``num_tokens`` tokens of ``tiles_per_shard``
    tiles each over the launch's ``tasks`` CTAs of ``WAVES`` waves: the
    widest share (``STATS_WAVES_PER_TILE``, the shortest wave) whose slot tiles take
    one round of CTAs each holding one token's tiles -- a shared tile's waves
    meet at CTA barriers, so a CTA's groups all run or none, as its token
    is live or not; else one wave a slot tile, over as many rounds as it
    takes."""
    slot_tiles = num_tokens * tiles_per_shard
    for waves_per_tile in STATS_WAVES_PER_TILE:
        tiles_per_cta = WAVES // waves_per_tile
        num_ctas = -(-slot_tiles // tiles_per_cta)
        one_token = waves_per_tile == 1 or tiles_per_shard % tiles_per_cta == 0
        if one_token and num_ctas <= tasks:
            return StatsPlan(waves_per_tile, tiles_per_cta, num_ctas, 1)
    return StatsPlan(1, WAVES, tasks, -(-slot_tiles // (WAVES * tasks)))


#: The most tokens a hand-over host takes, all at once: a token a group of
#: the verify stages' `layout.THREADS` threads, of the CTA's ``THREADS`` (a
#: launch whose hosts take more is refused, ``ratio.launch_ctas``).
HAND_OVER_GROUPS = THREADS // VERIFY_THREADS


class CtaPlan(NamedTuple):
    """Which of a ratio launch's ``grid`` CTAs run its stages (``ratio``'s
    module doc): A on the first ``tasks``, B on ``stats``' (CTAs from 0),
    token s's C, C' and D on CTA ``grid - 1 - s``. The sharded head
    hands off stored q logits on CTAs without B. The first num_idle_hosts
    hosts sit below the slot CTAs, in descending CTA order. The remaining
    hosts run on the slot CTAs before C, starting at the last CTA. Each
    host serves up to num_tokens_per_host tokens from first_token(host).
    Fused E uses the first num_tokens * ctas_per_slot CTAs."""

    stats: StatsPlan
    grid: int
    num_tokens: int
    num_tokens_per_host: int
    num_idle_hosts: int
    num_slot_hosts: int

    @property
    def ctas_per_slot(self) -> int:
        """Stage E CTAs per token when fused, four scan waves per CTA."""
        return ctas_per_slot(self.grid, self.num_tokens)

    def first_token(self, host):
        """Host ``host``'s first token (``host`` an int or a traced index)."""
        if self.num_tokens_per_host == 1:
            return host
        return host * self.num_tokens_per_host

    def host_tokens(self, host: int) -> tuple:
        """Host ``host``'s tokens: its first and how many."""
        first = self.first_token(host)
        return first, min(self.num_tokens_per_host, self.num_tokens - first)


def cta_plan(num_tokens: int, tiles_per_shard: int, tasks: int):
    """Assign tile statistics, q-logit hand-offs and slot CTAs.

    Hand-off hosts avoid stage B so a long tile does not stall renorm
    across ranks. Use idle CTAs first, then slot CTAs before their waits.
    Distribute tokens evenly among hosts within the resident grid.
    """
    stats = stats_plan(num_tokens, tiles_per_shard, tasks)
    # A wider wave group per tile can crowd out the q hand-offs even
    # when a narrower group covers the same tiles in one round.
    min_hosts = -(-num_tokens // HAND_OVER_GROUPS)
    budget = BLOCKS - min_hosts
    if stats.num_ctas > budget and num_tokens * tiles_per_shard <= budget * WAVES:
        stats = stats_plan(num_tokens, tiles_per_shard, budget)
    grid = max(tasks, min(BLOCKS, stats.num_ctas + 2 * num_tokens))
    if grid <= stats.num_ctas:
        raise MonoUnsupported("no CTA left to hand over stored q logits")
    num_tokens_per_host = -(-num_tokens // (grid - stats.num_ctas))
    num_hosts = -(-num_tokens // num_tokens_per_host)
    below_slots = max(0, grid - num_tokens - stats.num_ctas)
    num_idle_hosts = min(num_hosts, below_slots)
    return CtaPlan(
        stats,
        grid,
        num_tokens,
        num_tokens_per_host,
        num_idle_hosts,
        num_hosts - num_idle_hosts,
    )


def peer_regions(
    max_num_tokens: int, tasks: int, num_tiles: int, tp_size: int, race: RaceMode
) -> list:
    """The ready flags' regions (region, pairs, writers) past the head's
    other ones (``common.peer_layout``), in ``FLAG_WRITERS``' order, of a
    head of ``tasks`` CTAs a launch over ``tp_size`` ranks, a token
    ``num_tiles`` tiles over them: this rank's own LG_READY
    [task]; TSTAT_READY [copy][token][tile], pushed by the tile's rank;
    COARSE_READY and FINE_READY [copy][source rank][token], pushed by every
    rank; this rank's own RENORMED [token]; Q_CANDIDATE_LOGITS_READY
    [copy][source rank][token], pushed by every rank. Only FUSED uses
    RACE_PART_READY [token][stripe][word] locally and RACE_READY
    [copy][token][rank][word] across peers. Each record has RACE_WORDS
    tagged words. Both have zero size for other Race modes."""
    every_rank = tp_size * max_num_tokens
    race_words = RACE_WORDS if race is RaceMode.FUSED else 0
    pairs = {
        "lg_ready": tasks,
        "tstat_ready": max_num_tokens * num_tiles,
        "coarse_ready": every_rank,
        "fine_ready": every_rank,
        "renormed": max_num_tokens,
        "race_part_ready": max_num_tokens * RACE_STRIPES * race_words,
        "race_ready": every_rank * race_words,
        "q_candidate_logits_ready": every_rank,
    }
    return [
        (name, pairs[name] * (2 if name in PUSHED_FLAGS else 1), writer)
        for name, writer in FLAG_WRITERS.items()
    ]


def plain_regions(
    max_num_tokens: int, vocab_shard_size: int, tp_size: int, num_q_candidates: int
) -> list:
    """The plain regions (region, bytes), each its two copies (module doc)."""
    slot_tiles = max_num_tokens * num_tiles(vocab_shard_size, tp_size)
    coarse_bins = tp_size * max_num_tokens * BINS
    copy_bytes = {
        "lg": max_num_tokens * vocab_shard_size * LOGIT_FORMAT.bytes,
        "tile_max": slot_tiles * WORD_BYTES,
        "tile_argmax": slot_tiles * WORD_BYTES,
        "tile_exp_sum": slot_tiles * WORD_BYTES,
        "counts": slot_tiles * WINDOW * COUNT_BYTES,
        "coarse_bins": coarse_bins * COARSE_BIN_WORDS * WORD_BYTES,
        "survivor_mass": slot_tiles * WORD_BYTES,
        "q_candidate_logits": max_num_tokens * num_q_candidates * WORD_BYTES,
    }
    return [(name, 2 * nbytes) for name, nbytes in copy_bytes.items()]


def plain_layout(
    max_num_tokens: int, vocab_shard_size: int, tp_size: int, num_q_candidates: int
) -> dict:
    """``plain_regions`` laid out from the plain part's start: region ->
    (byte offset, bytes), each from a ``SCRATCH_ALIGN`` boundary."""
    regions = plain_regions(max_num_tokens, vocab_shard_size, tp_size, num_q_candidates)
    return byte_layout(regions, align=SCRATCH_ALIGN)


def scratch_regions(
    max_num_tokens: int, vocab_shard_size: int, tp_size: int, num_q_candidates: int
) -> list:
    """This rank's own work (region, bytes) in ``SCRATCH_REGIONS``' order, a
    token a slot: its renormed probabilities (``RenormedProbs``'
    ``RENORM_SCRATCH_FIELDS``) and a pending token's record and floor
    (``FloorWork``'s ``FLOOR_SCRATCH_REGIONS``)."""
    tiles = num_tiles(vocab_shard_size, tp_size)
    renorm = renormed_probs(max_num_tokens, tiles, num_q_candidates)
    floor = floor_work(max_num_tokens, num_q_candidates, target.wave_size())
    regions = [
        *(getattr(renorm, field) for field in RENORM_SCRATCH_FIELDS),
        *(getattr(floor, field) for field in FLOOR_SCRATCH_REGIONS),
    ]
    return [(name, region.nbytes) for name, region in zip(SCRATCH_REGIONS, regions)]


def scratch_layout(
    max_num_tokens: int, vocab_shard_size: int, tp_size: int, num_q_candidates: int
) -> dict:
    """``scratch_regions`` laid out from the ``scratch`` argument's address:
    region -> (byte offset, bytes), each from a ``SCRATCH_ALIGN`` boundary."""
    regions = scratch_regions(
        max_num_tokens, vocab_shard_size, tp_size, num_q_candidates
    )
    return byte_layout(regions, align=SCRATCH_ALIGN)


def ratio_layout_bytes(layout: dict) -> int:
    """A ``byte_layout``'s bytes: past its last region, in whole
    ``SCRATCH_ALIGN`` units."""
    end = max(off + n for off, n in layout.values())
    return -(-end // SCRATCH_ALIGN) * SCRATCH_ALIGN
