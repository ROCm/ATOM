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
  at DSpark 5's slots and DeepSeek-V4.1's vocab, whole and over a DP8 head's
  shards (`embed_head.lm_head_vocab_shard_counts`): every filter variant
  (`warmup_forms`), the tile statistics at every share
  (`SLICES_PER_TILE_CHOICES`), the renorm, the chain by token and by block;
- the DSpark draft's, of int32 ids (the proposer's ``anchor_ids``) and bf16
  logits and Markov tables, for each drafter (DeepSeek-V4.1, Kimi-K3,
  Kimi-K3.1): the Markov planes at every CTA width the target's LDS holds
  (`_fitting_wave_counts`), with and without run maxima; on one GPU the
  ``fused`` sampling and the ``split`` one at each width a power-of-two
  token count up to a 16K-token step takes (`shard_bits`,
  `fits_one_launch`); over TP 2 / 4 / 8 the sampling across ranks.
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
from atom.model_ops.spec_sampling.draft.markov_sample_across_ranks import (
    build_across_ranks,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    MAX_BLOCKS,
    head_block_tiles,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    FUSED_SEGMENT_KEYS,
    build_stage,
    fits_one_launch,
    head_block_limit,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import keys_per_thread
from atom.model_ops.spec_sampling.draft.unit_plan import shard_bits
from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from atom.model_ops.spec_sampling.verify import chain_speculative_sampling_from_renorm
from atom.model_ops.spec_sampling.verify import softmax_tile_stats_from_logits as stats
from atom.model_ops.spec_sampling.verify.layout import TILE, logit_format
from atom.model_ops.spec_sampling.verify.logits import LogitShards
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
#: The verify's vocab (DeepSeek-V4.1) and its slots a request (DSpark 5).
VERIFY_VOCAB_SIZE = 129280
SLOTS_PER_REQ = 6
#: A token's logits whole, and over a DP8 head's vocab shards.
VOCAB_SHARD_COUNTS = (1, 8)
#: Words an input id (int32).
NUM_INDEX_ENTRY_WORDS = 1
#: The drafters' (vocab_size, markov_rank): DeepSeek-V4.1, Kimi-K3, Kimi-K3.1.
DRAFTERS = ((129280, 256), (163840, 256), (163840, 512))
#: The Markov tables' rows, contiguous (`row_layout`), and their dtype.
ROW_LAYOUT = "c"
TABLE_DTYPE = planes.TABLE_DTYPES[torch.bfloat16]
#: The TP sizes a sharded draft head samples across.
ACROSS_TP_SIZES = (2, 4, 8)
#: A draft step's tokens: the powers of two up to a 16K-token step.
DRAFT_NUM_TOKENS = tuple(1 << i for i in range(15))
#: The compute units a compile-only process is told (``CU_NUM``).
NUM_COMPUTE_UNITS = 256


def test_markov_planes_bind_zero_stride_for_one_previous_id(monkeypatch):
    monkeypatch.setattr(planes, "compute_units", lambda _: NUM_COMPUTE_UNITS)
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
    """A verified token's logits at each of `VOCAB_SHARD_COUNTS`."""
    for num_vocab_shards in VOCAB_SHARD_COUNTS:
        yield LogitShards(num_vocab_shards, VERIFY_VOCAB_SIZE // num_vocab_shards, TILE)


def _renorm_key(geometry, filters):
    """The renorm build key of a verify's logits and filter variant."""
    return renorm.renorm_build_params(
        SLOTS_PER_REQ,
        geometry,
        num_q_candidates_for(VERIFY_VOCAB_SIZE),
        *filters,
        NUM_INDEX_ENTRY_WORDS,
        LOGIT_FORMAT,
    )


def _stats_builds(*filters):
    """The tile statistics' launchers of a filter variant, at every share."""
    for geometry in _geometries():
        for share in stats.SLICES_PER_TILE_CHOICES:
            yield stats._build_stats(
                SLOTS_PER_REQ, *filters, geometry, share, LOGIT_FORMAT
            )


def _renorm_builds(*filters):
    """The renorm's launchers of a filter variant."""
    for geometry in _geometries():
        yield renorm._build(_renorm_key(geometry, filters))


def _chain_builds(*filters):
    """The chain's launchers of a filter variant, by token and by block; its
    finish the renorm build's past the chain's own key, none unfiltered (as
    `chain_speculative_sampling_from_renorm` keys it)."""
    for geometry in _geometries():
        key = _renorm_key(geometry, filters)
        finish = (False, False, False, 0)
        if key.filtered:
            finish = (*filters, key.num_index_entry_words)
        for block_verification in (False, True):
            yield chain_speculative_sampling_from_renorm._build(
                SLOTS_PER_REQ,
                geometry,
                key.num_q_candidates,
                block_verification,
                LOGIT_FORMAT,
                *finish,
            )


def _compile_planes(arch, markov_rank):
    """Compile the Markov planes and check the LDS and copy instruction paths."""
    count = 0
    num_copy_checks = 0
    for num_waves in planes._fitting_wave_counts(markov_rank, ROW_LAYOUT, LOGIT_FORMAT):
        for has_run_maxima in (False, True):
            launcher = planes._build(
                markov_rank,
                False,
                ROW_LAYOUT,
                LOGIT_FORMAT,
                TABLE_DTYPE,
                False,
                num_waves,
                has_run_maxima,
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


def _check_plane_staging(launcher, arch, markov_rank, num_waves):
    """Check the compiled LDS allocation for the staged and direct epilogues."""
    embedding_words, base_words = planes._buffer_words(
        markov_rank, ROW_LAYOUT, LOGIT_FORMAT, num_waves
    )
    wave_words = 2 * num_waves * target.wave_size()
    input_buffers = (
        max(2 * embedding_words, 1),
        2 * base_words,
        wave_words,
        wave_words if embedding_words else 1,
    )
    input_bytes = sum(16 * ((words + 3) // 4) for words in input_buffers)
    (resources,) = launcher_resources(launcher)
    if arch == "gfx1250" and num_waves == planes.max_cta_waves(markov_rank):
        # Two groups of staged rows, four bytes per word. The expectation
        # is independent of _is_staged, so disabling the route fails here.
        assert resources["lds"] == input_bytes + 8 * planes._stage_words(num_waves)
    else:
        # The direct build can keep an aligned slot for the unused field.
        assert resources["lds"] <= input_bytes + 16


def _check_plane_copy_instructions(launcher, arch, num_waves):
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
        # Prologue, first prefetch, and trip-loop prefetch each emit one
        # base-logit quad and six dword copies: four W1, one ID, one temperature.
        assert asm.count("global_load_async_to_lds_b128") >= 3
        assert asm.count("global_load_async_to_lds_b32") >= 18
        assert asm.count("s_wait_asynccnt") >= 2
        # The out-of-bounds route loads through a descriptor into VGPRs,
        # then stores those same registers to LDS.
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
    ``vocab_size`` ids, as `dspark_markov_sample._fused_build` keys it."""
    max_head_blocks = head_block_limit(
        -(-planes.tile_count(vocab_size) // head_block_tiles())
    )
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
        keys = keys_per_thread(-(-num_plane_ids >> bits))
        if bits and fits_one_launch(1 << bits, (keys // 8) << bits):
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


#: Each process's launchers, by the name its group leads with.
BUILDS = {
    "stats": _stats_builds,
    "renorm": _renorm_builds,
    "chain": _chain_builds,
    "fused": _fused_builds,
    "split": _split_builds,
    "across": _across_builds,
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
    groups += [("planes", rank) for rank in sorted({r for _, r in DRAFTERS})]
    groups += [
        (name, vocab_size)
        for name in ("fused", "split", "across")
        for vocab_size in sorted({v for v, _ in DRAFTERS})
    ]
    return groups


def _compile_launcher(launcher):
    refusal = launcher_refusal(launcher, KernelAbi.of_launcher(launcher))
    assert refusal is None, (kernel_names(launcher), refusal)
    print("BUILT " + ",".join(kernel_names(launcher)), flush=True)


def _compile_group(name, *args):
    """Compile a group of verify or sampling kernels and run the build gate."""
    count = 0
    for launcher in BUILDS[name](*args):
        _compile_launcher(launcher)
        count += 1
    assert count, (name, args)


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
    assert out.returncode == 0 and built, out.stderr[-4000:]


if __name__ == "__main__":
    arch, name, *args = json.loads(sys.argv[1])
    assert target.arch() == arch, (target.arch(), arch)
    if name == "planes":
        _compile_planes(arch, *args)
    else:
        _compile_group(name, *args)
