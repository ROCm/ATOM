# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every build a lossless sampling deployment requests, compiled for each GPU
its kernels are written for (`targets.IMPLEMENTED_ARCHS`) and held to the mono
build gate there (`code_objects.launcher_refusal`: no scratch). No GPU.

A target's builds compile in processes of their own, this file run as a
script for the target (``ARCH`` / ``FLYDSL_GPU_ARCH`` / ``GPU_ARCHS``, compile
only, as ``aot_preload._spawn_build`` builds): a builder is cached by its key
alone and reads the target's wave and LDS as it builds, so one process builds
for one target. The keys, each listed where it builds, from the target's own
sizes:

- the ratio verify's, of a bf16 LM head (`ratio_verify.supports_logits_dtype`)
  at DeepSeek-V4.1's and MiniMax-M3.1's slots and vocab, whole and over a DP8 head's
  shards (`embed_head.lm_head_vocab_shard_counts`): every filter variant
  (`warmup_forms`), the tile statistics at every share
  (`SLICES_PER_TILE_CHOICES`), the renorm, the chain by token and by block;
- standalone dense Race on `RACE_ARCHS`, including a rank group that spans
  a wave32 and positions spanning two waves of lanes;
- the DSpark draft's, of int32 ids (the proposer's ``anchor_ids``) and bf16
  logits and Markov tables, for each drafter (DeepSeek-V4.1, Kimi-K3,
  Kimi-K3.1, MiniMax-M3.1; GLM-5.x MTP, DeepSeek-V3 MTP): the Markov planes at
  every CTA width the target's LDS holds (`_fitting_wave_counts`), with and without run maxima; on one GPU the
  ``fused`` sampling and the ``split`` one at each width a power-of-two
  token count up to a 16K-token step takes (`shard_bits`,
  `fits_one_launch`), and, for a drafter of a Markov rank the ``survivors``
  form takes (`SURVIVORS_MIN_TOKENS`), that form's where the target takes
  it (`SURVIVORS_ARCHS`): the Markov statistics without planes and
  `markov_survivors` at each CTA width (`cta_grid`) of the batches the
  dispatch sends to the form (`batch_takes_survivors`),
  `markov_candidate_tiles` and `survivor_select_and_sample`; over TP 2 / 4
  / 8 the sampling across ranks.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from atom.model_ops.spec_sampling.draft import markov_logits_and_tile_stats as planes
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    candidate_tiles_launcher,
)
from atom.model_ops.spec_sampling.draft.markov_sample_across_ranks import (
    build_across_ranks,
)
from atom.model_ops.spec_sampling.draft.markov_sample_plan import (
    SURVIVORS_MIN_TOKENS,
    batch_takes_survivors,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    SURVIVORS_ARCHS,
    survivors_launcher,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import TABLE_DTYPES
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    FUSED_SEGMENT_KEYS,
    MAX_BLOCKS,
    head_block_limit,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    build_stage,
    fits_one_launch,
)
from atom.model_ops.spec_sampling.draft.survivor_select_and_sample import (
    survivor_sample_launcher,
)
from atom.model_ops.spec_sampling.draft.unit_plan import keys_per_thread, shard_bits
from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.targets import (
    IMPLEMENTED_ARCHS,
    RACE_ARCHS,
    RACE_REF_SHARD,
)
from atom.model_ops.spec_sampling.verify import (
    chain_speculative_sampling_from_renorm,
    race_launch,
)
from atom.model_ops.spec_sampling.verify import softmax_tile_stats_from_logits as stats
from atom.model_ops.spec_sampling.verify.layout import TILE, logit_format
from atom.model_ops.spec_sampling.verify.logits import LogitShards
from atom.model_ops.spec_sampling.verify.race_plan import MAX_CTAS, cta_counts
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    filter_variant,
    warmup_forms,
)
from atom.model_ops.spec_sampling.verify.renorm import (
    top_k_top_p_renorm_from_tile_stats as renorm,
)
from atom.mono.device import target
from atom.mono.runtime.abi import KernelAbi, python_signature
from atom.mono.runtime.code_objects import (
    kernel_names,
    launcher_code_objects,
    launcher_refusal,
    launcher_resources,
)

#: A deployment's LM head logits: the verify takes bf16 alone.
LOGIT_FORMAT = logit_format(torch.bfloat16)
#: The block-verified drafters' (vocab_size, slots a request): DeepSeek-V4.1's
#: DSpark 5, MiniMax-M3.1's DSpark 7.
VERIFIES = ((129280, 6), (200064, 8))
#: A token's logits whole, and over a DP8 head's vocab shards.
VOCAB_SHARD_COUNTS = (1, 8)
#: Words an input id (int32).
NUM_INDEX_ENTRY_WORDS = 1
#: The drafters' (vocab_size, markov_rank): DeepSeek-V4.1, Kimi-K3, Kimi-K3.1,
#: MiniMax-M3.1.
DRAFTERS = ((129280, 256), (163840, 256), (163840, 512), (200064, 256))
#: The MTP drafts' (zero tables): GLM-5.x, DeepSeek-V3.
DRAFTERS += ((154880, 64), (129280, 64))
#: The Markov tables' rows, contiguous (`row_layout`), and their dtype.
ROW_LAYOUT = "c"
TABLE_DTYPE = TABLE_DTYPES[torch.bfloat16]
#: The TP sizes a sharded draft head samples across.
ACROSS_TP_SIZES = (2, 4, 8)
#: A draft step's tokens: the powers of two up to a 16K-token step.
DRAFT_NUM_TOKENS = tuple(1 << i for i in range(15))
#: The compute units a compile-only process is told (``CU_NUM``).
NUM_COMPUTE_UNITS = 256
#: The groups of the one-GPU ``survivors`` form, and the targets they build
#: on: those whose CTAs walk its batches' tokens on shared rows
#: (`shares_rows`: the 16-byte global LDS DMA, the blocks in a CU's LDS);
#: none elsewhere, where the batches take another form.
SURVIVORS_GROUPS = ("survivors", "survivor_sample")


def test_markov_planes_bind_zero_stride_for_one_previous_id(monkeypatch):
    monkeypatch.setattr(planes, "compute_units", lambda _: NUM_COMPUTE_UNITS)
    monkeypatch.setattr(planes, "balanced_cta_grid", lambda *args, **kwargs: (1, 1, 1))
    vocab_size = 64
    base = torch.empty((1, vocab_size), dtype=torch.bfloat16)
    prev_ids = torch.empty_strided((1,), (2**32,), dtype=torch.int32)
    weights = torch.empty((vocab_size, 128), dtype=torch.bfloat16)
    temperatures = torch.empty((1,), dtype=torch.float32)
    keys = torch.empty((1, planes.plane_ids(vocab_size)), dtype=torch.int16)
    lows = torch.empty_like(keys)
    stats_out = torch.empty((1, planes.tile_count(vocab_size), planes.STAT_WORDS))

    launcher, *args = planes.launch_args(
        base, prev_ids, weights, weights, temperatures, keys, lows, None, stats_out
    )
    bound = python_signature(launcher).bind(*args).arguments
    assert bound["prev_ids"] == prev_ids.data_ptr()
    assert bound["prev_ids_stride"] == 0


def _geometries():
    """Each of `VERIFIES`' (slots a request, a verified token's logits at each
    of `VOCAB_SHARD_COUNTS`)."""
    for vocab_size, slots_per_req in VERIFIES:
        for num_vocab_shards in VOCAB_SHARD_COUNTS:
            shard_size = vocab_size // num_vocab_shards
            yield slots_per_req, LogitShards(num_vocab_shards, shard_size, TILE)


def _renorm_key(slots_per_req, geometry, filters):
    """The renorm build key of a verify's slots, logits and filter variant."""
    return renorm.renorm_build_params(
        slots_per_req,
        geometry,
        num_q_candidates_for(geometry.num_vocab_shards * geometry.vocab_shard_size),
        *filters,
        NUM_INDEX_ENTRY_WORDS,
        LOGIT_FORMAT,
    )


def _stats_builds(*filters):
    """The tile statistics' launchers of a filter variant, at every share."""
    for slots_per_req, geometry in _geometries():
        for share in stats.SLICES_PER_TILE_CHOICES:
            yield stats._build_stats(
                slots_per_req, *filters, geometry, share, LOGIT_FORMAT
            )


def _renorm_builds(*filters):
    """The renorm's launchers of a filter variant."""
    for slots_per_req, geometry in _geometries():
        yield renorm._build(_renorm_key(slots_per_req, geometry, filters))


def _chain_builds(*filters):
    """The chain's launchers of a filter variant, by token and by block; its
    finish the renorm build's past the chain's own key, none unfiltered (as
    `chain_speculative_sampling_from_renorm` keys it)."""
    for slots_per_req, geometry in _geometries():
        key = _renorm_key(slots_per_req, geometry, filters)
        finish = (False, False, False, 0)
        if key.filtered:
            finish = (*filters, key.num_index_entry_words)
        for block_verification in (False, True):
            yield chain_speculative_sampling_from_renorm._build(
                slots_per_req,
                geometry,
                key.num_q_candidates,
                block_verification,
                LOGIT_FORMAT,
                *finish,
            )


def _race_builds():
    if target.arch() not in RACE_ARCHS:
        return
    tp_size = max(ACROSS_TP_SIZES)
    raced = [
        (vocab_size // tp_size, slots_per_req)
        for vocab_size, slots_per_req in VERIFIES
        if vocab_size // tp_size <= RACE_REF_SHARD
    ]
    for vocab_shard_size, own_slots_per_req in raced:
        yield from _race_shard_builds(tp_size, vocab_shard_size, own_slots_per_req)


def _race_shard_builds(tp_size, vocab_shard_size, own_slots_per_req):
    """The race's builds over a ``vocab_shard_size``-id shard, at a drafter's
    ``own_slots_per_req`` slots a request and at others."""
    for slots_per_req in (4, own_slots_per_req, 9, 33, 64):
        for ctas_per_slot in cta_counts(MAX_CTAS, slots_per_req):
            for block_verification in (False, True):
                for forced_acceptance in (False, True):
                    yield race_launch.build(
                        tp_size,
                        vocab_shard_size,
                        slots_per_req,
                        ctas_per_slot,
                        block_verification,
                        forced_acceptance,
                    )


def _compile_planes(arch, markov_rank):
    """Compile the Markov planes and check the LDS and copy instruction paths."""
    count = 0
    num_copy_checks = 0
    for num_waves in planes._fitting_wave_counts(
        markov_rank, ROW_LAYOUT, LOGIT_FORMAT, use_async_copy=arch == "gfx1250"
    ):
        for has_run_maxima in (False, True):
            launcher = planes.build_tile_stats(
                markov_rank,
                False,
                ROW_LAYOUT,
                LOGIT_FORMAT,
                TABLE_DTYPE,
                False,
                num_waves,
                has_run_maxima,
                True,
                use_async_copy=arch == "gfx1250",
            )
            _compile_launcher(launcher)
            _check_plane_staging(launcher, arch, markov_rank, num_waves)
            if (
                markov_rank == 256
                and num_waves == planes.max_cta_waves(markov_rank)
                and not has_run_maxima
            ):
                _check_plane_copy_instructions(launcher, arch, num_waves)
                num_copy_checks += 1
            count += 1
    assert count, markov_rank
    if markov_rank == 256:
        assert num_copy_checks == 1, arch
    if markov_rank == 256 or arch == "gfx1250":
        _check_singleton_dispatch(arch, markov_rank)


def _check_singleton_dispatch(arch, rank):
    """Check the launch selector and emitted code with a CTA on every CU."""
    num_waves = planes.max_cta_waves(rank)
    vocab_size = NUM_COMPUTE_UNITS * num_waves * planes.tile_ids()
    weights = torch.empty((vocab_size, rank), dtype=torch.bfloat16, device="meta")
    cases = (1, 2) if arch == "gfx1250" and rank == 256 else (1,)
    balanced_cta_grid = planes.balanced_cta_grid
    routes = []

    def record_grid(*args, **kwargs):
        routes.append(kwargs["use_async_copy"])
        return balanced_cta_grid(*args, **kwargs)

    for num_tokens in cases:
        direct_singleton = arch == "gfx1250" and rank == 256 and num_tokens == 1
        use_async_copy = arch == "gfx1250" and not direct_singleton
        base = torch.empty(
            (num_tokens, vocab_size), dtype=torch.bfloat16, device="meta"
        )
        ids = torch.empty(num_tokens, dtype=torch.int32, device="meta")
        temperatures = torch.empty(num_tokens, dtype=torch.float32, device="meta")
        keys = torch.empty(
            (num_tokens, planes.plane_ids(vocab_size)), dtype=torch.int16, device="meta"
        )
        lows = torch.empty_like(keys)
        stats_out = torch.empty(
            (num_tokens, planes.tile_count(vocab_size), planes.STAT_WORDS),
            device="meta",
        )
        routes.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(planes, "compute_units", lambda _: NUM_COMPUTE_UNITS)
            patch.setattr(planes, "balanced_cta_grid", record_grid)
            launch, *_ = planes.launch_args(
                base, ids, weights, weights, temperatures, keys, lows, None, stats_out
            )
        assert routes == [use_async_copy]
        _compile_launcher(launch)
        (symbol,) = kernel_names(launch)
        assert ("_direct_singleton1" in symbol) == direct_singleton, symbol
        _check_plane_staging(
            launch, arch, rank, num_waves, direct_singleton=direct_singleton
        )
        if arch == "gfx1250" and rank == 256:
            _check_plane_copy_instructions(
                launch, arch, num_waves, direct_singleton=direct_singleton
            )


def _check_plane_staging(
    launcher, arch, markov_rank, num_waves, *, direct_singleton=False
):
    """Check the compiled LDS allocation for the staged and direct epilogues."""
    embedding_words, base_words = planes._buffer_words(
        markov_rank, ROW_LAYOUT, LOGIT_FORMAT, num_waves
    )
    temperature_words = 2 * target.wave_size()
    input_buffers = (
        max(2 * embedding_words, 1),
        2 * base_words,
        temperature_words,
        num_waves * temperature_words if embedding_words else 1,
    )
    input_bytes = sum(16 * ((words + 3) // 4) for words in input_buffers)
    (resources,) = launcher_resources(launcher)
    layout = planes._lds_layout(
        markov_rank,
        ROW_LAYOUT,
        LOGIT_FORMAT,
        num_waves,
        arch == "gfx1250" and not direct_singleton,
    )
    declared_bytes = planes.lds_bytes(layout)
    emitted_bytes = resources["lds"]
    if (
        arch == "gfx1250"
        and not direct_singleton
        and num_waves == planes.max_cta_waves(markov_rank)
    ):
        # The expected layout is independent of the staging gate.
        expected_bytes = input_bytes + 8 * planes._stage_words(num_waves)
        assert declared_bytes == expected_bytes, (
            num_waves,
            declared_bytes,
            expected_bytes,
        )
        assert emitted_bytes == expected_bytes, (
            num_waves,
            emitted_bytes,
            expected_bytes,
        )
    else:
        assert declared_bytes == input_bytes, (num_waves, declared_bytes, input_bytes)
        assert emitted_bytes == input_bytes, (num_waves, emitted_bytes, input_bytes)


def _check_plane_copy_instructions(
    launcher, arch, num_waves, *, direct_singleton=False
):
    """Check the widest production rank-256 build's input-copy routes."""
    assert num_waves == 8
    (code_object,) = launcher_code_objects(launcher)
    rocm = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "markov.hsaco"
        binary.write_bytes(code_object)
        asm = subprocess.check_output(
            [rocm / "llvm/bin/llvm-objdump", "-d", f"--mcpu={arch}", binary],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
    if arch == "gfx1250":
        if direct_singleton:
            assert "global_load_async_to_lds_" not in asm
        else:
            # Prologue, first prefetch, and trip-loop prefetch each emit one
            # base-logit quad and six dword copies: four W1, one ID, one temperature.
            assert asm.count("global_load_async_to_lds_b128") >= 3, asm.count(
                "global_load_async_to_lds_b128"
            )
            assert asm.count("global_load_async_to_lds_b32") >= 18, asm.count(
                "global_load_async_to_lds_b32"
            )
            assert asm.count("s_wait_asynccnt") >= 2
        # Buffer copies load through a descriptor into VGPRs, then store
        # those same registers to LDS.
        assert re.search(
            r"\bbuffer_load_b128\s+(v\[\d+:\d+\]),[^\n]*\n"
            r"(?:[^\n]*\n){0,4}\s*ds_store_b128\s+[^,\n]+,\s*\1(?=\s)",
            asm,
        )
    else:
        assert "global_load_async_to_lds_" not in asm
        assert re.search(r"\bbuffer_load_dword(?:x4)?\b[^\n]*\blds\b", asm)


def _fused_builds(vocab_size):
    """The one-GPU ``fused`` sampling's launcher of a drafter of
    ``vocab_size`` ids, as `markov_sample_plan._fused_build` keys it."""
    max_head_blocks = head_block_limit(planes.tile_count(vocab_size))
    keys = FUSED_SEGMENT_KEYS
    if max_head_blocks == MAX_BLOCKS:
        keys = keys_per_thread(planes.plane_ids(vocab_size) // planes.RUN_IDS)
    yield build_stage("fused", False, keys, max_head_blocks)


def _split_builds(vocab_size):
    """The one-GPU ``split`` sampling's launchers of a drafter of
    ``vocab_size`` ids, at each `DRAFT_NUM_TOKENS` step that takes one
    (`one_gpu_sample_args`)."""
    num_plane_ids = planes.plane_ids(vocab_size)
    split_keys = set()
    for num_tokens in DRAFT_NUM_TOKENS:
        bits = shard_bits(num_tokens, num_plane_ids, NUM_COMPUTE_UNITS)
        if not bits:
            continue
        keys = keys_per_thread(-(-num_plane_ids >> bits))
        if fits_one_launch(1 << bits, (keys // 8) << bits):
            split_keys.add(keys)
    for keys in sorted(split_keys):
        yield build_stage("split", False, keys)


def _across_builds(vocab_size):
    """The sampling across `ACROSS_TP_SIZES` ranks' launchers of a drafter of
    ``vocab_size`` ids, each rank's shard of its vocab (`across_ranks_args`)."""
    for tp_size in ACROSS_TP_SIZES:
        keys = keys_per_thread(planes.plane_ids(vocab_size // tp_size))
        yield build_across_ranks(False, keys, tp_size)
        # a small batch's (`sample_peer_buffer.replicated_tokens`)
        yield build_across_ranks(False, keys, tp_size, True)


def _survivors_wave_counts(markov_rank):
    """The CTA widths a ``survivors`` batch of a drafter of ``markov_rank``
    takes on the target, widest first: `cta_grid`'s at each `DRAFT_NUM_TOKENS`
    step of each such drafter that the dispatch's rule sends to the form
    (the common batch rule `batch_takes_survivors`; its tables and
    logits bf16)."""
    tables = {
        vocab_size: torch.empty(
            vocab_size, markov_rank, dtype=torch.bfloat16, device="meta"
        )
        for vocab_size, rank in DRAFTERS
        if rank == markov_rank
    }
    wave_counts = {
        planes.cta_grid(
            num_tokens,
            planes.tile_count(vocab_size),
            markov_rank,
            NUM_COMPUTE_UNITS,
            LOGIT_FORMAT,
            ROW_LAYOUT,
        )[1]
        for vocab_size, table in tables.items()
        for num_tokens in DRAFT_NUM_TOKENS
        if batch_takes_survivors(
            num_tokens, vocab_size, table, table, torch.bfloat16, NUM_COMPUTE_UNITS
        )
    }
    return sorted(wave_counts, reverse=True)


def _survivors_builds(markov_rank):
    """The one-GPU ``survivors`` form's GEMV launchers of a drafter of
    ``markov_rank``, at each CTA width its batches take
    (`_survivors_wave_counts`): the Markov statistics storing no planes, and
    `markov_survivors`."""
    tables = [
        torch.empty(vocab, rank, dtype=torch.bfloat16, device="meta")
        for vocab, rank in DRAFTERS
        if rank == markov_rank
    ]
    stats = set()
    for table in tables:
        vocab = table.shape[0]
        for n in DRAFT_NUM_TOKENS:
            if not batch_takes_survivors(
                n, vocab, table, table, torch.bfloat16, NUM_COMPUTE_UNITS
            ):
                continue
            shape = (
                n,
                planes.tile_count(vocab),
                markov_rank,
                NUM_COMPUTE_UNITS,
                LOGIT_FORMAT,
                ROW_LAYOUT,
            )
            widest = planes.cta_grid(*shape)[1]
            stats.add(widest)

            # Minimum occupancy at the widest width. Decline each narrower
            # candidate to visit every width the planner could query.
            def occupancy(waves, widest=widest):
                stats.add(waves)
                return int(waves == widest)

            planes.balanced_cta_grid(*shape, occupancy)
    for waves in sorted(stats):
        yield planes.tile_stats_launcher(
            tables[0], tables[0], torch.int32, LOGIT_FORMAT, waves, False, False
        )
    for num_waves in _survivors_wave_counts(markov_rank):
        yield survivors_launcher(tables[0], torch.int32, LOGIT_FORMAT, num_waves)


def _survivor_sample_builds(vocab_size):
    """The one-GPU ``survivors`` form's launchers past its GEMVs of a drafter
    of ``vocab_size`` ids, as `markov_sample_launch.survivors_args` keys them,
    where a drafter of them takes the form on the target
    (`_survivors_builds`): `markov_candidate_tiles` and
    `survivor_select_and_sample`."""
    if not any(
        _survivors_wave_counts(rank) for size, rank in DRAFTERS if size == vocab_size
    ):
        return
    num_tiles = planes.tile_count(vocab_size)
    yield candidate_tiles_launcher(num_tiles)
    yield survivor_sample_launcher(num_tiles, torch.int32)


#: Each process's launchers, by the name its group leads with.
BUILDS = {
    "race": _race_builds,
    "stats": _stats_builds,
    "renorm": _renorm_builds,
    "chain": _chain_builds,
    "fused": _fused_builds,
    "split": _split_builds,
    "across": _across_builds,
    "survivors": _survivors_builds,
    "survivor_sample": _survivor_sample_builds,
}


def _groups():
    """Each process's builds, ``(BUILDS name, its arguments)``: a verify
    kernel and filter variant, a drafter's Markov rank, a drafter's vocab."""
    variants = {
        filter_variant(request_filters(top_ks, top_ps, 1))
        for top_ks, top_ps in warmup_forms(1, "cpu")
    }
    groups = [
        (name, f.filtered, f.has_per_req_top_k, f.has_per_req_top_p)
        for name in ("stats", "renorm", "chain")
        for f in sorted(variants)
    ]
    groups.append(("race",))
    groups += [("planes", rank) for rank in sorted({r for _, r in DRAFTERS})]
    groups += [
        (name, vocab_size)
        for name in ("fused", "split", "across")
        for vocab_size in sorted({v for v, _ in DRAFTERS})
    ]
    # the survivors form's: the drafters of a Markov rank it takes alone
    survivors_drafters = [d for d in DRAFTERS if d[1] in SURVIVORS_MIN_TOKENS]
    groups += [
        ("survivors", rank) for rank in sorted({r for _, r in survivors_drafters})
    ]
    groups += [
        ("survivor_sample", vocab_size)
        for vocab_size in sorted({v for v, _ in survivors_drafters})
    ]
    return groups


def _compile_launcher(launcher):
    refusal = launcher_refusal(launcher, KernelAbi.of_launcher(launcher))
    assert refusal is None, (kernel_names(launcher), refusal)
    print("BUILT " + ",".join(kernel_names(launcher)), flush=True)


def _compile_group(arch, name, *args):
    """This process's builds (``BUILDS[name](*args)``) for the target
    ``arch``, each compiled and held to the build gate; a line a build."""
    assert target.arch() == arch, (target.arch(), arch)
    count = 0
    for launcher in BUILDS[name](*args):
        _compile_launcher(launcher)
        count += 1
    assert count or name in SURVIVORS_GROUPS or name == "race", (name, args)


@pytest.mark.parametrize("arch", IMPLEMENTED_ARCHS)
@pytest.mark.parametrize("group", _groups(), ids=lambda g: "-".join(map(str, g)))
def test_every_deployed_build_compiles_on_each_target(arch, group):
    env = dict(
        os.environ,
        COMPILE_ONLY="1",
        AITER_AOT_REPLAY="1",
        GPU_ARCHS=arch,
        FLYDSL_GPU_ARCH=arch,
        ARCH=arch,
        CU_NUM=str(NUM_COMPUTE_UNITS),
    )
    out = subprocess.run(
        [sys.executable, __file__, json.dumps([arch, *group])],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=900,
    )
    built = [line for line in out.stdout.splitlines() if line.startswith("BUILT ")]
    assert out.returncode == 0, out.stderr[-4000:]
    is_built = group[0] not in SURVIVORS_GROUPS or arch in SURVIVORS_ARCHS
    if group[0] == "race":
        is_built = arch in RACE_ARCHS
    assert bool(built) == is_built, (arch, group, built)


if __name__ == "__main__":
    arch, name, *args = json.loads(sys.argv[1])
    assert target.arch() == arch, (target.arch(), arch)
    if name == "planes":
        _compile_planes(arch, *args)
    else:
        _compile_group(arch, name, *args)
