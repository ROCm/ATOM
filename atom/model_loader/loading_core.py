# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""Checkpoint -> parameter loading, with no GPU or AITER dependency.

`load_model` in `loader.py` is a thin wrapper that binds the host-specific
callables below and then runs post-processing; everything that decides *which*
checkpoint tensor lands in *which* parameter lives here.  The split exists so
this logic is unit-testable on a plain CPU runner — the CPU unit suite has no
AITER build, and `loader.py` imports AITER at module level.
"""

import concurrent.futures
import contextlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers import AutoConfig
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from atom.model_loader.expert_staging import ExpertStagingPool
from atom.model_loader.weight_dispatch import LoadedWeightsRecord, WeightDispatcher
from atom.model_loader.weight_names import (
    CheckpointNameRewriter,
    WeightsMapper,
)
from atom.utils import envs
from atom.utils.omp_threads import one_omp_thread

if TYPE_CHECKING:
    from atom.model_loader.online_quant_streaming import OnlineQuantStreamer

logger = logging.getLogger("atom")

# Parameters derived after the load (FusedMoE shuffle output buffers,
# weight_scale params merged from several checkpoint scales): no checkpoint
# tensor names them, so a coverage check does not ask for them.
POST_LOAD_PARAM_SUFFIXES = ("_shuffled", "_packed", "_meta_for_quant")


def rank_tag() -> str:
    """`rank_N` for log lines, or `rank_?` before the process group exists.

    Mirrors how `weight_iterator` reads the rank: diagnostics must never be the
    thing that breaks a load, and single-process tools have no group at all.
    """
    with contextlib.suppress(Exception):
        if torch.distributed.is_initialized():
            return f"rank_{torch.distributed.get_rank()}"
    return "rank_?"


def verify_shard_files_present(model_name_or_path: str) -> None:
    """Fail early when the shard index references files that are not on disk.

    An interrupted download leaves a complete ``model.safetensors.index.json``
    next to an incomplete set of shards. Without this check the load happily
    skips every tensor those shards held, and the first symptom is the far
    downstream "MoE parameter(s) did not receive every routed expert" report --
    which reads like a loader or quantization bug rather than a missing file.
    Naming the absent shards here turns that into a one-line diagnosis.

    No-op for single-file checkpoints, for a bare HF repo id (nothing to stat),
    and for an unreadable index (the existing load path already reports that).
    """
    index_path = os.path.join(model_name_or_path, SAFE_WEIGHTS_INDEX_NAME)
    if not os.path.isfile(index_path):
        return
    try:
        with open(index_path) as f:
            weight_map = json.load(f).get("weight_map", {})
    except (OSError, ValueError):
        return
    shards = sorted(set(weight_map.values()))
    missing = [
        s for s in shards if not os.path.isfile(os.path.join(model_name_or_path, s))
    ]
    if not missing:
        return
    shown = "\n  ".join(missing[:20])
    elided = f"\n  ... and {len(missing) - 20} more" if len(missing) > 20 else ""
    raise FileNotFoundError(
        f"Checkpoint at {model_name_or_path} is incomplete: "
        f"{SAFE_WEIGHTS_INDEX_NAME} references {len(shards)} shard file(s), "
        f"but {len(missing)} of them are absent:\n  {shown}{elided}\n"
        "Re-download the checkpoint -- an interrupted `hf download` is the "
        "usual cause, and re-running it resumes the missing files."
    )


def _release_pinned_staging() -> None:
    """Return torch's unused cached pinned host blocks to the OS.

    `ExpertStagingPool` stages the batched MoE load in pinned host memory,
    which torch's caching host allocator keeps once the pool drops it, for the
    life of the process. GTT-backed blocks consume the system-wide TTM
    budget. With userptr backing, page migration can evict all of the
    process's GPU queues. Called once the whole load is written.

    `torch._C._host_emptyCache()` frees every unused cached pinned block in the
    process, not only the loader's (blocks still in use are untouched). It is
    the private call because `torch.accelerator.empty_host_cache` is not in the
    torch the release image pins. No `suppress`: a release that fails silently
    would hide a leak of tens of GiB a rank.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch._C._host_emptyCache()


def benign_checkpoint_drop(*names: str) -> bool:
    """Non-parameter metadata some checkpoints carry alongside weights."""
    return any(
        key in name
        for name in names
        for key in ("output_scale", "kv_scale", "inv_freq")
    )


def make_checkpoint_writer(
    model: nn.Module,
    hf_config: AutoConfig,
    *,
    submit: Callable[..., None],
    staging_pool: ExpertStagingPool,
    batching_enabled: bool,
    default_weight_loader: Callable,
    fuse_shared_expert: Callable[[str, str], bool],
    spec_decode: bool = False,
    prefix: str = "",
    weights_mapper: WeightsMapper | None = None,
    load_fused_expert_weights_fn=None,
    batching_excluded: Callable[[nn.Parameter], bool] | None = None,
    on_fused_param: Callable[[nn.Parameter], None] | None = None,
) -> tuple[CheckpointNameRewriter, WeightDispatcher]:
    """The checkpoint-name rewriter and the parameter dispatcher for `model`.

    One construction for the initial load and for a checkpoint-format weight
    sync (`atom.rollout.checkpoint_sync`), so a synced tensor lands in the
    parameter, TP shard and expert slot the load put it in. The dispatcher's
    `params_dict` is taken from the model as it is now.
    """

    def _n_routed_experts() -> int | None:
        return (
            getattr(hf_config, "n_routed_experts", None)
            or getattr(hf_config, "num_local_experts", None)
            or getattr(hf_config, "num_experts", None)
        )

    # Auto-detect weight mapper from model if not provided explicitly
    if weights_mapper is None:
        model_mapper = getattr(model, "hf_to_atom_mapper", None)
        if isinstance(model_mapper, dict):
            weights_mapper = WeightsMapper(orig_to_new_prefix=model_mapper)
        elif isinstance(model_mapper, WeightsMapper):
            weights_mapper = model_mapper

    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    weights_mapping = getattr(model, "weights_mapping", {})
    skip_weight_prefixes = getattr(model, "skip_weight_prefixes", [])
    mtp_remap = getattr(model, "remap_mtp_weight_name", None)
    # Models can also expose a `weights_mapper` (WeightsMapper instance) for
    # precise prefix/suffix-anchored renames that the dumb substring-substitution
    # `weights_mapping` dict cannot express safely. If both are set they are
    # composed: weights_mapper applies first, then the legacy substring map.
    if weights_mapper is None:
        weights_mapper = getattr(model, "weights_mapper", None)
    rewriter = CheckpointNameRewriter(
        weights_mapper=weights_mapper,
        weights_mapping=weights_mapping,
        skip_weight_prefixes=skip_weight_prefixes,
        mtp_remap=mtp_remap,
        spec_decode=spec_decode,
        num_hidden_layers=hf_config.num_hidden_layers,
        n_routed_experts=_n_routed_experts(),
        fuse_shared_expert=fuse_shared_expert,
        # Stays False for models without the attribute (GLM4 etc.), so their
        # fused-shared path is unchanged.
        disable_fused_shared_loading=getattr(
            model, "disable_fused_shared_loading", False
        ),
    )
    # Pre-index expert_mapping by weight_name_part for O(1) lookup.
    # Original code does O(N) scan of expert_mapping (768 entries) per tensor,
    # causing ~19s of CPU time for 90k expert tensors. This reduces it to O(1).
    has_expert_mapping = hasattr(model, "get_expert_mapping")
    expert_index = {}  # {weight_name_part: (param_name_part, expert_id, shard_id)}
    expert_weight_prefixes = []  # sorted longest-first for prefix matching
    if has_expert_mapping:
        for (
            param_name_part,
            weight_name_part,
            expert_id,
            shard_id,
        ) in model.get_expert_mapping():
            expert_index[weight_name_part] = (param_name_part, expert_id, shard_id)
        # Sort by length descending so longer (more specific) prefixes match first
        expert_weight_prefixes = sorted(expert_index.keys(), key=len, reverse=True)

    dispatcher = WeightDispatcher(
        model=model,
        params_dict=dict(model.named_parameters()),
        hf_config=hf_config,
        prefix=prefix,
        spec_decode=spec_decode,
        submit=submit,
        staging_pool=staging_pool,
        batching_enabled=batching_enabled,
        batching_excluded=batching_excluded,
        default_weight_loader=default_weight_loader,
        packed_modules_mapping=packed_modules_mapping,
        expert_index=expert_index,
        expert_weight_prefixes=expert_weight_prefixes,
        has_expert_mapping=has_expert_mapping,
        detect_fused_expert_fn=getattr(model, "detect_fused_expert_format", None),
        get_fused_expert_mapping_fn=getattr(model, "get_fused_expert_mapping", None),
        load_fused_expert_weights_fn=load_fused_expert_weights_fn,
        on_fused_param=on_fused_param,
    )
    return rewriter, dispatcher


def load_weights_into_model(
    model: nn.Module,
    model_name_or_path: str,
    hf_config: AutoConfig,
    load_dummy: str | None = None,
    spec_decode: bool = False,
    prefix: str = "",
    weights_mapper: WeightsMapper | None = None,
    load_fused_expert_weights_fn=None,
    *,
    default_weight_loader: Callable,
    fuse_shared_expert: Callable[[str, str], bool],
    is_rank0: Callable[[], bool],
    weights_iterator: Callable[..., Iterable[tuple[str, torch.Tensor]]],
    online_quant_streamer: "OnlineQuantStreamer | None" = None,
    groups: Iterable[tuple[Callable[[str], bool], Callable[[], None]]] | None = None,
    kept: Callable[[str], bool] | None = None,
) -> set[str]:
    """Copy every checkpoint tensor into the model parameter it belongs to.

    ``groups`` loads a group of parameters at a time instead: each item is
    ``(takes, loaded)``, where ``takes(name)`` says whether a tensor (by its
    name in the model) is the group's, and ``loaded()`` is called once all of
    them are written. The iterable is advanced right before a group is read,
    so a generator can ready its parameters there. `kept(name)` then says a
    parameter is of no group (left as it is): no coverage warning names it.

    The four keyword-only callables are the host environment this module
    refuses to import itself:

    - ``default_weight_loader``  fallback copy for params without their own
    - ``fuse_shared_expert``     ``(shared_prefix, routed_prefix) -> fuse?``
    - ``is_rank0``               suppress duplicate diagnostics off rank 0
    - ``weights_iterator``       ``(path, disable_mmap, wants) -> (name, tensor)``

    ``online_quant_streamer`` tracks module completion during loading.
    """

    # Get fused expert mapping from model if it provides one
    moe_module_cache: dict = {}

    def _lookup_moe_module(full_param_name: str):
        module_path = full_param_name.rsplit(".", 1)[0]
        if module_path not in moe_module_cache:
            moe_module_cache[module_path] = (
                model.get_submodule(module_path) if "." in full_param_name else None
            )
        return moe_module_cache[module_path]

    staging_pool = ExpertStagingPool(_lookup_moe_module)

    num_threads = envs.ATOM_LOADER_NUM_THREADS
    if online_quant_streamer is not None:
        num_threads = online_quant_streamer.resolve_num_threads(num_threads)
        online_quant_streamer.setup_online_quant_pool()
    # Each loader thread copies one tensor at a time. Left at torch's default
    # (the machine's size; 4 in a multi-worker model runner since
    # numa_utils.cap_worker_threads), every one of them gets its own OpenMP
    # team: at the machine's size, 16 threads x 8 TP ranks became ~17k OS
    # threads on 256 cores, and the scheduling cost, not the copies, set the
    # load time. OpenMP's thread count is the calling thread's own;
    # ``torch.set_num_threads`` here would also set the default every thread
    # started during the load inherits (the online-quant pool, the checkpoint
    # prefetch).
    if num_threads > 1:
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=num_threads, initializer=one_omp_thread
        )
    else:
        executor = None
    futures = []

    def _submit(fn, *args):
        # All streamed writes pass through `run` for completion tracking.
        if online_quant_streamer is not None:
            if executor is None:
                online_quant_streamer.run(fn, args)
            else:
                futures.append(executor.submit(online_quant_streamer.run, fn, args))
        elif executor is not None:
            futures.append(executor.submit(fn, *args))
        else:
            fn(*args)

    batching_excluded = None
    if online_quant_streamer is not None:
        batching_excluded = online_quant_streamer.manages_param

    rewriter, dispatcher = make_checkpoint_writer(
        model,
        hf_config,
        submit=_submit,
        staging_pool=staging_pool,
        # The streamer and ExpertStagingPool own disjoint parameters. Streamed
        # parameters use the streamer's host staging so they can be quantized
        # and released as soon as their module completes. Non-streamed expert
        # parameters still need ExpertStagingPool; globally disabling it when a
        # streamer exists turns large per-expert checkpoints into tens of
        # thousands of small loader/H2D operations.
        batching_enabled=executor is not None,
        batching_excluded=batching_excluded,
        default_weight_loader=default_weight_loader,
        fuse_shared_expert=fuse_shared_expert,
        spec_decode=spec_decode,
        prefix=prefix,
        weights_mapper=weights_mapper,
        load_fused_expert_weights_fn=load_fused_expert_weights_fn,
        on_fused_param=(
            None
            if online_quant_streamer is None
            else online_quant_streamer.materialize_fused_param
        ),
    )
    params_dict = dispatcher.params_dict
    if online_quant_streamer is not None:
        online_quant_streamer.bind_params_dict(params_dict)

    # Rewriting a name is the same question as "is this tensor wanted", and the
    # iterator asks it before materializing anything -- so answer it once and
    # keep the answer. On a target-model load nearly every tensor is wanted, and
    # rewriting is a dozen substring scans plus a regex per tensor.
    rewritten: dict[str, str | None] = {}

    def _wanted(ckpt_name: str) -> bool:
        if ckpt_name not in rewritten:
            rewritten[ckpt_name] = rewriter.rewrite(ckpt_name)
        return rewritten[ckpt_name] is not None

    # Cheap stat-only preflight: an incomplete download otherwise surfaces as a
    # confusing partial-expert-coverage error thousands of tensors later.
    # Skipped under --load_dummy, which never touches the checkpoint.
    if not load_dummy:
        verify_shard_files_present(model_name_or_path)

    # Phase timings. The caller reports one aggregate number for the whole load,
    # which cannot tell "the disk is slow" from "the per-tensor dispatch is
    # slow" -- and those have opposite fixes. With a thread pool the read loop
    # races ahead of the work it queues, so a small `read+queue` next to a large
    # `drain` locates the cost in the workers rather than in the read.
    num_tensors = 0
    t_read = t_drain = t_quant_drain = t_flush = 0.0

    disable_mmap = envs.ATOM_DISABLE_MMAP

    def _load(wants) -> None:
        """Write the wanted checkpoint tensors, and wait until they are."""
        nonlocal num_tensors, t_read, t_drain, t_quant_drain, t_flush
        # Reject by name before the tensor is materialized. A drafter load reads
        # the whole target checkpoint to pick out the MTP block, so most shards
        # can be skipped without being read at all. Under `--load_dummy` nothing
        # is loaded, so nothing is wanted -- and the rewriter, which is allowed
        # to raise on a checkpoint it cannot map, is never consulted.
        _t0 = time.perf_counter()
        for name, weight_tensor in weights_iterator(
            model_name_or_path,
            disable_mmap,
            (lambda _: False) if load_dummy else wants,
        ):
            if load_dummy:
                continue
            _orig_ckpt_name = name  # preserve for ckpt-side coverage report
            # Normally a cache hit: the iterator just asked. Recomputed only if
            # a caller supplied an iterator that ignores the predicate.
            name = rewritten[name] if name in rewritten else rewriter.rewrite(name)
            if name is None:
                continue
            dispatcher.dispatch(_orig_ckpt_name, name, weight_tensor)
            num_tensors += 1
        t_read += time.perf_counter() - _t0

        _t0 = time.perf_counter()
        if executor is not None:
            # Drain all tasks (surfacing errors) before the safety flush.
            for future in concurrent.futures.as_completed(futures):
                future.result()
            futures.clear()
        t_drain += time.perf_counter() - _t0

        # Measure the non-overlapped streaming tail.
        if online_quant_streamer is not None:
            _t0 = time.perf_counter()
            online_quant_streamer.drain()
            t_quant_drain += time.perf_counter() - _t0

        # Whatever the pool still holds is written back here; anything short of
        # its expected region count means the checkpoint never delivered some
        # routed base experts. The per-parameter check further down is too
        # coarse to see this -- it only knows whether a parameter was touched
        # at all -- so report it while the (slot, shard) detail is still around.
        _t0 = time.perf_counter()
        staging_report = staging_pool.flush_pending()
        t_flush += time.perf_counter() - _t0
        if staging_report.incomplete:
            detail = "\n  ".join(staging_report.incomplete)
            message = (
                f"Batched loader: {len(staging_report.incomplete)} MoE "
                f"parameter(s) did not receive every routed expert from the "
                f"checkpoint:\n  {detail}"
            )
            if envs.ATOM_LOADER_STRICT_COVERAGE:
                raise RuntimeError(
                    f"{message}\nSet ATOM_LOADER_STRICT_COVERAGE=false to load "
                    "anyway, leaving those expert slots at their init values."
                )
            logger.warning("%s\nLoading anyway (strict coverage disabled).", message)

    try:
        if groups is None:
            _load(_wanted)
        else:
            for takes, loaded in groups:
                _load(lambda n, takes=takes: _wanted(n) and takes(rewritten[n]))
                loaded()
        # Only now, after the last group: `_load` runs once per group, and a
        # release there would just pin the next group's staging again.
        _release_pinned_staging()
        # The parameters written: the plugin hosts' load check and the
        # runner's `_checkpoint_param_names` read them.
        loaded_weights_record = dispatcher.loaded_weights_record
        dropped_ckpt_keys = dispatcher.dropped_ckpt_keys
        dtype_mismatches = dispatcher.dtype_mismatches
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if online_quant_streamer is not None:
            online_quant_streamer.shutdown()

    # Every rank logs its own line: the spread between ranks is itself one of
    # the things these numbers exist to explain.
    if online_quant_streamer is not None:
        logger.info(
            "[%s] weight load phases (including streaming online quant): "
            "read+queue %.2fs (%d tensors) | drain %.2fs | quant drain %.2fs | "
            "staging flush %.2fs | threads %d",
            rank_tag(),
            t_read,
            num_tensors,
            t_drain,
            t_quant_drain,
            t_flush,
            num_threads,
        )
    else:
        logger.info(
            "[%s] weight load phases: read+queue %.2fs (%d tensors) | "
            "drain %.2fs | staging flush %.2fs | threads %d",
            rank_tag(),
            t_read,
            num_tensors,
            t_drain,
            t_flush,
            num_threads,
        )

    _report_coverage(
        loaded_weights_record=loaded_weights_record,
        params_dict=params_dict,
        dropped_ckpt_keys=dropped_ckpt_keys,
        prefix=prefix,
        is_rank0=is_rank0,
        kept=kept,
    )
    if dtype_mismatches and is_rank0():
        sample = ", ".join(
            f"{name} ({stored} -> {param})"
            for name, stored, param in dtype_mismatches[:8]
        )
        logger.warning(
            "load_model: %d checkpoint tensors load into a parameter of another "
            "float dtype and are converted: %s",
            len(dtype_mismatches),
            sample,
        )

    # Avoid holding stale Parameter refs that prevent storage release.
    if online_quant_streamer is not None:
        online_quant_streamer.release_params_dict()
    del params_dict

    return loaded_weights_record


def unloaded_param_names(
    expected_param_names: Iterable[str], loaded_param_names: set[str]
) -> list[str]:
    """The parameters among `expected_param_names` that no checkpoint tensor
    wrote, and the packed ones a checkpoint wrote shard by shard but for a
    shard, sorted: the loader's coverage check. `_report_coverage` warns about
    them; a model that must not serve such a parameter can refuse them
    instead. Both sets name a parameter as the model does (``qkv_proj``, not
    ``k_proj``); a missing shard is named after it,
    ``layers.0.self_attn.qkv_proj.weight (shard k missing)``, from the load's
    `LoadedWeightsRecord.missing_shards`. Known-OK skips are left out: a
    parameter derived after the load, anything ending in one of
    `POST_LOAD_PARAM_SUFFIXES`."""
    expected = {
        name
        for name in expected_param_names
        if not name.endswith(POST_LOAD_PARAM_SUFFIXES)
    }
    missing_shards = (
        loaded_param_names.missing_shards
        if isinstance(loaded_param_names, LoadedWeightsRecord)
        else {}
    )
    return sorted(
        list(expected - loaded_param_names)
        + [
            _missing_shards_entry(name, shard_ids)
            for name, shard_ids in missing_shards.items()
            if name in expected
        ]
    )


def _missing_shards_entry(param_name: str, shard_ids: set) -> str:
    plural = "s" if len(shard_ids) > 1 else ""
    named = ", ".join(sorted(str(shard_id) for shard_id in shard_ids))
    return f"{param_name} (shard{plural} {named} missing)"


def _report_coverage(
    *,
    loaded_weights_record: LoadedWeightsRecord,
    params_dict: dict,
    dropped_ckpt_keys: list[tuple[str, str]],
    prefix: str,
    is_rank0: Callable[[], bool],
    kept: Callable[[str], bool] | None,
) -> None:
    """Warn about parameters nothing wrote, and checkpoint tensors nothing took.

    Both directions point at the same bug class -- a name-rewrite rule that
    produces a name the model does not have -- and both are silent otherwise:
    the destination keeps its init value (all-ones for RMSNorm, whatever
    `torch.empty` left elsewhere) and the forward pass is quietly wrong.
    """
    # Verify every model parameter actually got loaded from the checkpoint.
    # Without this check, weights_mapping bugs (e.g. a substring rule
    # accidentally rewriting `attn_norm.weight` → `attn_model.norm.weight`)
    # silently leave the destination parameter at its init value (all-ones for
    # RMSNorm, all-zeros for newly-allocated buffers), corrupting forward
    # outputs in ways that are extremely hard to diagnose. WARN loudly here
    # so the failure surfaces at load time instead of at generation time.
    loaded_param_names = loaded_weights_record.without_prefix(prefix)
    expected_param_names = {n for n in params_dict if kept is None or not kept(n)}
    truly_unloaded = unloaded_param_names(expected_param_names, loaded_param_names)
    # Only report from rank 0 (other ranks have the same view).
    if truly_unloaded and is_rank0():
        sample = truly_unloaded[:20]
        logger.warning(
            "load_model: %d/%d model parameters were NOT loaded from "
            "checkpoint (or only some of their shards were) and keep the "
            "values they had (their init values, or "
            "those of the weights it was loaded into). This is almost "
            "always a bug (typically a `weights_mapping` substring rule "
            "that accidentally renames a param to something the model "
            "doesn't have). Fix the mapping or the on-disk → param name "
            "translation. First %d unloaded names: %s",
            len(truly_unloaded),
            len(expected_param_names),
            len(sample),
            sample,
        )

    # Reverse direction: ckpt names that were silently dropped by
    # `get_parameter` AttributeError. These are the actionable bug class —
    # the mapping rewrote the ckpt name to something the model has no slot for,
    # so legitimate ckpt data was thrown away. Filter known-benign families
    # (output_scale, kv_scale, etc.) so the warning is signal, not noise.
    if dropped_ckpt_keys:
        actionable_drops = [
            (orig, mapped)
            for orig, mapped in dropped_ckpt_keys
            if not benign_checkpoint_drop(orig, mapped)
        ]
        if actionable_drops and is_rank0():
            sample = actionable_drops[:20]
            logger.warning(
                "load_model: %d checkpoint tensors were silently dropped "
                "because the rewritten name has no matching model parameter. "
                "This is a `weights_mapping` / `WeightsMapper` bug — real "
                "ckpt data is being thrown away. Fix the rewrite rule. "
                "First %d (orig_ckpt_name → rewritten_name): %s",
                len(actionable_drops),
                len(sample),
                sample,
            )
