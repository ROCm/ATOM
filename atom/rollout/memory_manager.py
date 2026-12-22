# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import os
import time

import torch
import torch.distributed as dist
from torch import nn

from atom.distributed.group_agreement import group_max_each
from atom.model_ops.lora import carries_adapters
from atom.process_env import expandable_segments
from atom.rollout.weight_sync_record import is_calibrated
from atom.utils.forward_context import reset_forward_context, set_kv_cache_data
from atom.utils.graph_holders import release_registered_graphs

logger = logging.getLogger("atom")

# Every name a binder may have set to a view of the KV pool. Not just the cache
# ones: the pool is a single buffer now, so one surviving scale plane or
# indexer slice pins all of it -- what used to leak a scale tensor leaks the
# whole pool.
_POOL_VIEW_ATTRS = (
    "k_cache",
    "v_cache",
    "kv_cache",
    "kpool_tail_cache",
    "k_scale",
    "v_scale",
    "index_cache",
    "kv_cache_scale",
)


# The largest pinned chunk `_reserve_kept_host_memory` allocates at once.
_KEPT_HOST_CHUNK_BYTES = 4 << 30


def kv_pool_owners(runner) -> tuple:
    """The attention builders whose KV pools *runner*'s sleep releases."""
    return tuple(
        owner
        for owner in (
            getattr(runner, "attn_metadata_builder", None),
            getattr(runner, "draft_kv_builder", None),
        )
        if owner is not None
    )


def holds_kv_cache(runner) -> bool:
    """Whether *runner* has a KV cache allocated: its paged pool, or pools a
    builder allocated itself, as DeepSeek-V4.1's attention does."""
    if getattr(runner, "kv_cache", None) is not None:
        return True
    return any(_builder_holds_pools(owner) for owner in kv_pool_owners(runner))


def _builder_holds_pools(owner) -> bool:
    holds = getattr(owner, "holds_kv_pools", None)
    if callable(holds):
        return holds()
    return bool(getattr(owner, "has_private_kv_pools", False))


def allocates_weights_on_sync(runner) -> bool:
    """Whether *runner*'s wake leaves the discarded weights for the sync to
    allocate (`Config.allocate_weights_on_sync`)."""
    return bool(
        getattr(getattr(runner, "config", None), "allocate_weights_on_sync", False)
    )


def sleep_keeps_kv_cache(runner) -> bool:
    """Whether *runner*'s sleeps leave its KV pool allocated
    (`Config.sleep_keeps_kv_cache`), or everything
    (`sleep_keeps_memory_resident`)."""
    return sleep_keeps_memory_resident(runner) or bool(
        getattr(getattr(runner, "config", None), "sleep_keeps_kv_cache", False)
    )


def sleep_keeps_memory_resident(runner) -> bool:
    """Whether sleep should leave *runner*'s weights and KV pool allocated.

    Keeping them costs the whole footprint the caller went to sleep to
    reclaim, so it is opt-in (`Config.sleep_keeps_memory_resident`) rather
    than the default for every non-eager deployment. What it buys is that
    nothing a decode graph captured moves, so nothing has to be recaptured --
    recapture is what faults under expandable segments.

    Both reads go through `getattr`, and `enforce_eager` defaults to True,
    i.e. to releasing: a host that defines neither gets the behaviour every
    caller had before this option existed.
    """
    if getattr(runner, "enforce_eager", True):
        return False
    return bool(
        getattr(getattr(runner, "config", None), "sleep_keeps_memory_resident", False)
    )


def kv_release_refusal(runner) -> str | None:
    """Why this runner must refuse a KV release before it touches storage."""
    if sleep_keeps_kv_cache(runner):
        return None
    if runner.config.kv_transfer_config:
        return "a KV connector holds registrations for the pool"
    return runner.attn_metadata_builder.kv_release_refusal


def weight_release_refusal(runner) -> str | None:
    """Why *runner* must refuse a weight release before it touches storage. A
    sleep that keeps the weights resident releases none, and a runner whose
    wake writes them back itself says so in `restores_released_weights`."""
    model = getattr(runner, "model", None)
    if model is None or sleep_keeps_memory_resident(runner):
        return None
    if getattr(runner, "restores_released_weights", False):
        return None
    if not carries_adapters(model):
        return None
    return (
        "a weight sync of a model with LoRA adapters writes the adapters alone, so "
        "its base has to stay as loaded. Keep the weights resident "
        "(Config.sleep_keeps_memory_resident, with CUDA graphs) or release only the "
        "KV cache"
    )


def _world_cpu_group():
    """The CPU group of every rank `allocate_kv_cache`'s barrier spans; None
    for a single rank."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return None
    from aiter.dist.parallel_state import get_world_group

    return get_world_group().cpu_group


def guards_recaptures(config) -> bool:
    """Whether a rollout runner guards its recaptures after a sleep against what
    they leave on the device: one capture stream, RCCL's MSCCL off, and torch's
    BLAS workspaces and custom all-reduce's graph buffers freed with the graphs.
    On DeepSeek-V4.1, where each of those leaks was measured, and under any of
    the switches for sleeps beside a co-located trainer (`sleep_keep_params`,
    `allocate_weights_on_sync`, `sleep_keeps_kv_cache`); any other run
    recaptures as before."""
    if any(
        getattr(config, name, None)
        for name in (
            "sleep_keep_params",
            "allocate_weights_on_sync",
            "sleep_keeps_kv_cache",
        )
    ):
        return True
    hf = getattr(config, "hf_config", None)
    if hf is None:
        return False
    from atom.utils import get_hf_text_config
    from atom.utils.selector import Family, attn_family

    return attn_family(get_hf_text_config(hf)) is Family.CSA2


def release_cudagraphs(runner) -> None:
    """Drop every captured graph *runner* holds, and mark them for recapture.

    A graph replays the addresses it captured: every weight, and the base of
    the KV pool. Whichever of the two a release frees, the graphs that
    captured it can no longer be replayed, so both release paths come through
    here. Releasing the KV pool alone -- what `AsyncLLMEngine.sleep(level=1)`
    does, and the default level -- used to leave the graphs in place to be
    replayed against a pool that had since been freed and reallocated.

    The graphs sit in more than one store, and not all in the one the default
    configuration fills: under TR_HYBRID the graphs are the model's token
    graphs and `runner.req_graph` stays empty however much was
    captured. So each store is asked separately and the answers are OR-ed --
    "was anything captured" is not a question one store can answer. Gating the
    whole function on one, which is what this used to do, made the release a
    no-op on precisely the configuration whose fault it exists to prevent.
    """
    if getattr(runner, "enforce_eager", True):
        return
    released = _release_draft_graphs(runner)
    released |= _release_manual_graphs(runner)
    released |= _release_token_graphs(runner)
    if not released:
        return
    # What `_recapture_cudagraphs_if_needed` gates on. Not `_graphs_backup_keys`:
    # that list belongs to the manual store and is empty under TR_HYBRID, which
    # is how the recapture came to be skipped there along with the release.
    runner._graphs_released_for_sleep = True
    logger.info(f"{runner.label}: CUDA graphs released for sleep")
    if guards_recaptures(getattr(runner, "config", None)):
        _clear_blas_workspaces()
        _close_graph_buffer_handles()
    _warn_if_recapture_will_fault(runner)


def _tp_device_communicator():
    """The TP group's device communicator, or None."""
    try:
        from aiter.dist.parallel_state import get_tp_group

        group = get_tp_group()
    except (ImportError, AssertionError):
        return None
    return getattr(group, "device_communicator", None)


def _close_graph_buffer_handles() -> None:
    """Close the IPC handles custom all-reduce opened for the released graphs.

    Each capture opens the peers' graph buffers, and a peer's open handle keeps
    a buffer allocated after its owner frees it, recapture after recapture:
    0.18 GiB each on DeepSeek-V4.1 at TP8 with decode graphs to 64, 1.97 GiB at
    TP4 with decode graphs to 512 and prefill token graphs. An aiter that can
    close them alone offers `release_graph_buffers`. Otherwise only closing the
    communicator closes them, so it is closed and built again -- a collective,
    which every TP rank reaches here at once."""
    comm = _tp_device_communicator()
    old = getattr(comm, "ca_comm", None)
    if old is None or getattr(old, "disabled", True):
        return
    release = getattr(old, "release_graph_buffers", None)
    if release is not None:
        release()
        return
    start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    old.close()
    new = type(old)(group=comm.cpu_group, device=comm.device)
    # Set once per process by `set_custom_all_reduce_recapture`.
    if not getattr(old, "enable_register_for_capturing", True):
        new.enable_register_for_capturing = False
    for holder in _communicators_holding(old, _aiter_groups()) + [comm]:
        holder.ca_comm = new
    logger.info(
        f"custom all-reduce rebuilt to close its graph buffers' IPC handles "
        f"in {time.perf_counter() - start:.2f} s"
    )


def _aiter_groups() -> list:
    """Every live aiter process group."""
    try:
        from aiter.dist import parallel_state
    except ImportError:
        return []
    groups = (ref() for ref in list(getattr(parallel_state, "_groups", {}).values()))
    return [group for group in groups if group is not None]


def _communicators_holding(ca, groups) -> list:
    """The device communicators of *groups* that hold *ca*: a group built with
    `reuse_from` shares its source's. Looked up through the groups, not the
    garbage collector: ATOM freezes it after start-up, and the referrers of a
    frozen object are out of its sight."""
    comms = (getattr(group, "device_communicator", None) for group in groups)
    return [comm for comm in comms if getattr(comm, "ca_comm", None) is ca]


def _clear_blas_workspaces() -> None:
    """Free the cuBLAS / hipBLASLt workspaces torch keeps: one for every stream a
    GEMM ran on, never freed, 76 MiB each on MI355X. A sleep hands that memory
    back with the graphs; the next GEMM on a stream allocates its workspace
    again."""
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is None:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    clear()


def _release_draft_graphs(runner) -> bool:
    """The drafter's recordings, one per captured batch.

    Walked rather than registered, because this store is reachable from here. A
    draft pass writes the KV it attends, so its recording holds the base of the
    pool the way a decode graph does, and `ATOM_DRAFT_CUDAGRAPH` is on by
    default. Wake recaptures them: `capture_cudagraph` ends in
    `warmup_draft_graphs` with request graphs and token graphs alike.
    """
    drafter = getattr(runner, "drafter", None)
    released = False
    for pass_ in getattr(drafter, "draft_graphs", None) or ():
        released |= bool(pass_.release_graphs())
    release_context_kv = getattr(drafter, "release_context_kv_graphs", None)
    if release_context_kv is not None:
        released |= bool(release_context_kv())
    if released:
        logger.info(f"{runner.label}: draft CUDA graphs released for sleep")
    return released


def _release_manual_graphs(runner) -> bool:
    """The whole-forward store a FULL capture fills: its request buckets
    (`ReqGraph`, which holds the logits it recorded only weakly), and the
    post-target verify-head graphs reading the same output buffer."""
    released = False
    lm_graphs = getattr(runner, "_lm_head_graphs", None)
    if lm_graphs is not None and lm_graphs.keys():
        released |= bool(lm_graphs.release_graphs())
    req_graph = runner.req_graph
    if req_graph is None or not req_graph.keys():
        return released
    runner._graphs_backup_keys = list(req_graph.keys())
    req_graph.release_graphs()
    return True


def _release_token_graphs(runner) -> bool:
    """The token buckets, which their modules' `TokenGraph`s hold,
    registered. The buckets go with their recordings (`TokenGraph.captured_sizes`),
    so no step pads to one until the recapture records it anew -- one that
    did would replay a graph holding the pool this release frees."""
    dropped = release_registered_graphs()
    if dropped:
        logger.info(f"{runner.label}: {dropped} token graphs released for sleep")
    return bool(dropped)


def _warn_if_recapture_will_fault(runner) -> None:
    """Warn before recapture can fail under `expandable_segments`.

    A single runner can fall back to eager execution. A distributed
    recapture failure requires an engine restart.
    """
    if not expandable_segments():
        return
    if getattr(getattr(runner, "config", None), "sleep_keeps_memory_resident", False):
        return
    logger.warning(
        f"{runner.label}: released CUDA graphs for sleep with the caching "
        f"allocator on expandable_segments. Recapture on wake "
        f"is what faults under expandable segments; set "
        f"Config.sleep_keeps_memory_resident=True to keep the weights and the "
        f"KV pool -- and so the graphs -- valid across sleep instead."
    )


class MemoryManagerMixin:
    """Mixin providing GPU memory lifecycle management for ModelRunner.

    Host class must provide:
      - self.model (nn.Module)
      - self.device (torch.device)
      - self.config (Config) — with num_kvcache_blocks, kv_transfer_config
        and sleep_keeps_memory_resident
      - self.attn_metadata_builder — owns any private pools in addition to
        the optional shared paged tensor (self.kv_cache)
      - self.enforce_eager (bool)
      - self.label (str)
      - self.h2d_owner — PublicationOwner for the current staging slot
      - self.tokenID_processor — tokenIDProcessor instance
      - self.req_graph — the decode `ReqGraph` (CUDA graph state)
      - self.allocate_kv_cache(num_blocks, barrier=True) — method
      - self.capture_cudagraph() — method
      - self._cap_torch_allocator(primed_cache) — method, and
        self.primed_cache_bytes (the torch cap a failed recapture sets again)
      - self.get_num_blocks() — method
      - self._params_a_full_sync_rewrites() — from WeightUpdaterMixin

    and calls ``_init_memory_manager()`` before any release.

    A model module holding weight memory outside its parameters, or handing
    its kernels their addresses, defines ``release_weight_memory()`` and
    ``resume_weight_memory()``, called after the parameters are discarded and
    reallocated (before the graphs are recaptured).
    """

    # None once parameters and module-owned storage are both ready. An
    # empty dict still owes the module hooks if a previous wake failed.
    _released_weight_meta: dict[torch.nn.Parameter, torch.Size] | None = None

    @property
    def _weights_discarded(self) -> bool:
        return self._released_weight_meta is not None

    def _init_memory_manager(self) -> None:
        # Only a release that dropped the pool leaves work for a KV wake.
        self._kv_cache_num_blocks: int | None = None
        # Discarded parameters a wake left for the sync to allocate
        # (`Config.allocate_weights_on_sync`): name -> (shape, dtype); and the
        # kept parameters still in host memory.
        self._weight_placeholders = {}
        self._kept_waiting = []
        self._weights_kept_on_host = []
        self._weights_kept_whole = set()
        self._placeholder_seconds = 0.0

    def _reserve_kept_host_memory(self) -> None:
        """Pinned host buffers for the parameters a weight-discarding sleep
        keeps (`Config.sleep_keep_params`): allocated once, in a few large
        chunks, and reused by every sleep. Page-locking each parameter at
        every sleep took minutes on a host a trainer had pinned already."""
        self._kept_host = {}
        keep = tuple(
            getattr(getattr(self, "config", None), "sleep_keep_params", None) or ()
        )
        if not keep or getattr(self, "model", None) is None:
            return
        kept = [
            (name, param, -(-param.numel() * param.element_size() // 256) * 256)
            for name, param in self.model.named_parameters()
            if any(pattern in name for pattern in keep)
        ]
        remaining = sum(size for _, _, size in kept)
        chunk, used = None, 0
        for name, param, size in kept:
            if chunk is None or used + size > chunk.numel():
                chunk = torch.empty(
                    max(size, min(remaining, _KEPT_HOST_CHUNK_BYTES)),
                    dtype=torch.uint8,
                    pin_memory=torch.cuda.is_available(),
                )
                used = 0
            nbytes = param.numel() * param.element_size()
            view = chunk[used : used + nbytes].view(param.dtype).view(param.shape)
            self._kept_host[name] = view
            used += size
            remaining -= size

    def _weight_memory_modules(self):
        return (m for m in self.model.modules() if hasattr(m, "resume_weight_memory"))

    def clear_kv_cache(self) -> bool:
        # A builder can own its pools without a shared paged buffer. Its
        # state may need non-zero initial values, as after graph capture.
        builder = self.attn_metadata_builder
        private = builder.has_private_kv_pools
        if private:
            builder.clear_private_kv_pools()
        # Absent where every builder allocates its own pool (DeepSeek-V4.1):
        # the runner then has no shared one to set.
        kv = getattr(self, "kv_cache", None)
        if kv is None:
            kv = getattr(self, "_kv_cache_backup", None)
        if kv is not None:
            kv.zero_()
        if kv is not None or private:
            torch.cuda.synchronize()
        logger.debug(f"{self.label}: KV cache cleared")
        return True

    def release_memory(self, tags: list[str] | None = None) -> dict:
        """Release the memory *tags* name; whether the weights' contents were
        discarded, which no resume brings back."""
        if tags is None:
            tags = ["weights", "kv_cache"]

        # Registrations (including transfer callbacks) outlive the forward
        # registry. Refuse before discarding even the weights on a joint release.
        if "kv_cache" in tags:
            reason = kv_release_refusal(self)
            if reason is not None:
                raise RuntimeError(f"cannot release KV memory: {reason}")

        if "weights" in tags:
            reason = weight_release_refusal(self)
            if reason is not None:
                raise RuntimeError(f"cannot release the weights: {reason}")

        # Synchronize ALL GPU streams before releasing memory to prevent
        # use-after-free: the tokenIDProcessor.async_copy_stream may have
        # pending async D2H copies, and clear_kv_cache's zero_() kernel
        # may still be running on the default stream.
        torch.cuda.synchronize()

        # Clean up tokenIDProcessor deferred output state to remove
        # stale GPU tensor references (prev_token_ids, etc.)
        if hasattr(self, "tokenID_processor"):
            self.tokenID_processor.clean()

        if "kv_cache" in tags:
            self._release_kv_cache()

        if "weights" in tags:
            self._release_weights()

        # Synchronize again and empty CUDA cache to return freed blocks
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        held = ""
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            held = (
                f"; {torch.cuda.memory_allocated() / (1 << 30):.1f} GiB still "
                f"allocated, {torch.cuda.memory_reserved() / (1 << 30):.1f} GiB "
                f"reserved, {free / (1 << 30):.1f} of {total / (1 << 30):.1f} GiB "
                f"free on the device"
            )
        logger.info(f"{self.label}: GPU memory released, tags={tags}{held}")
        return {"weights_discarded": self._weights_discarded}

    def resume_memory(self, tags: list[str] | None = None) -> bool | dict[str, bool]:
        """Resume released GPU memory and recapture CUDA graphs if needed.

        Returns ``True`` on the mixin; ``RLHFModelRunner.resume_memory``
        overrides this to return ``{"graphs_failed": bool}`` so the engine
        utility handler knows whether wake restored CUDA graphs.
        """

        if tags is None:
            tags = ["weights", "kv_cache"]

        saved_blocks = self._kv_cache_num_blocks if "kv_cache" in tags else None
        graphs_released = getattr(self, "_graphs_released_for_sleep", False)
        resumed = False
        try:
            if "weights" in tags:
                self._resume_weights()
            if saved_blocks is not None:
                self._resume_kv_cache(saved_blocks)
            if "kv_cache" in tags:
                # Nothing runs on a parameter no sync has allocated yet.
                self.allocate_weight_placeholders()
            resumed = True
        finally:
            # One vote, including ranks that failed to restore weights or
            # never released KV. Capture runs collective warmup forwards, so
            # it must wait for every rank even when wake is split by tag.
            # With the pool kept through the sleep, waking the weights alone
            # finds both on the device, but a co-located trainer still holds its
            # memory then; capturing on what was left hung in the driver. The KV
            # wake comes once the trainer has let go.
            pending = self._weights_discarded or (
                "kv_cache" not in tags
                and (
                    self._kv_cache_num_blocks is not None or sleep_keeps_kv_cache(self)
                )
            )
            group = _world_cpu_group()
            try:
                failed, pending, recapture = group_max_each(
                    (not resumed, pending, graphs_released), group
                )
            except BaseException:
                if group is not None:
                    # Peers may still be voting or already entering capture.
                    logger.exception(
                        f"{self.label}: wake vote failed. Restart the engine."
                    )
                    os._exit(1)
                raise
            if failed and saved_blocks is not None:
                # Roll back even a partially published pool. A pool that
                # never slept can still have live connector registrations.
                self._drop_kv_cache()
        if failed:
            raise RuntimeError(f"{self.label}: wake failed on another rank")
        if saved_blocks is not None:
            self._kv_cache_num_blocks = None

        if recapture and not pending:
            self._recapture_cudagraphs_if_needed(
                replace_live_graphs=not graphs_released
            )

        logger.info(f"{self.label}: GPU memory resumed, tags={tags}")
        return True

    def _release_weights(self) -> None:
        if not hasattr(self, "model") or self.model is None:
            return
        if sleep_keeps_memory_resident(self):
            logger.info(
                f"{self.label}: sleep keeps the weights and the CUDA graphs "
                f"resident (Config.sleep_keeps_memory_resident)"
            )
            return
        # Release CUDA graphs first — they hold references to weight memory
        # and prevent freeing GPU memory.
        release_cudagraphs(self)
        # Keep what a full sync may leave unwritten, including calibrated
        # scales. Graph warmup also needs integer indices before the sync.
        # What no sync sends though it was loaded (`Config.sleep_keep_params`)
        # waits in pinned host memory.
        if getattr(self, "_kept_host", None) is None:
            self._reserve_kept_host_memory()
        self._weights_kept_whole = set()
        self._weights_kept_on_host = []
        self._kept_waiting = []
        # A wake no sync followed left these unallocated: their shapes are here.
        pending = getattr(self, "_weight_placeholders", None) or {}
        self._weight_placeholders = {}
        kept, unallocated = set(), {}
        for name, param in self.model.named_parameters():
            if name in pending:
                unallocated[param] = pending[name][0]
            host = self._kept_host.get(name)
            if host is None:
                continue
            if param.data_ptr() != host.data_ptr():
                host.copy_(param.data)
                param.data = host
            kept.add(param)
            self._weights_kept_on_host.append(param)
        params = self._params_a_full_sync_rewrites()
        if self._released_weight_meta is None:
            self._released_weight_meta = {}
        for name, param in params.items():
            if param in kept or is_calibrated(name) or param.dtype == torch.int64:
                continue
            if param in self._released_weight_meta:
                continue
            self._released_weight_meta[param] = unallocated.get(param, param.shape)
            param.data = torch.empty(0, dtype=param.dtype, device="cpu")
        for module in self._weight_memory_modules():
            module.release_weight_memory()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        logger.info(f"{self.label}: Weights discarded")

    def _resume_weights(self) -> None:
        if not hasattr(self, "model") or self.model is None:
            return
        if sleep_keeps_memory_resident(self) and not self._weights_discarded:
            # Nothing was released, so there is nothing to restore -- and the
            # point of the option is that no parameter moves.
            return
        if self._released_weight_meta is not None:
            # Weights were discarded — allocate empty GPU tensors with the
            # correct shape so that weight sync (SHM or IPC) can copy_ into
            # them.  This avoids the CPU→GPU round-trip entirely. Or leave
            # them to the sync, unless a module reads its weights on waking.
            meta = self._released_weight_meta
            kept = self._weights_kept_on_host
            count, held = len(meta), len(kept)
            gib = sum(s.numel() * p.dtype.itemsize for p, s in meta.items()) / (1 << 30)
            start = time.perf_counter()
            # Whole as they were: the sync that makes the rest whole owes none.
            self._weights_kept_whole |= {id(param) for param in kept}
            if allocates_weights_on_sync(self) and not any(
                True for _ in self._weight_memory_modules()
            ):
                # The kept ones too: copying them back allocates as much.
                self._defer_weight_allocation(
                    {
                        name: (meta[param], param.dtype)
                        for name, param in self.model.named_parameters()
                        if param in meta
                    }
                )
                self._kept_waiting = list(kept)
                self._weights_kept_on_host = []
                meta.clear()
                placed = (
                    f"{count} weights ({gib:.1f} GiB) left for the sync, "
                    f"{held} kept ones waiting in host memory"
                )
            else:
                # One at a time, so that a wake which failed part way resumes.
                for param, shape in list(meta.items()):
                    param.data = torch.empty(
                        shape, dtype=param.dtype, device=self.device
                    )
                    del meta[param]
                while kept:
                    kept[-1].data = kept[-1].data.to(self.device)
                    kept.pop()
                placed = (
                    f"{count} weight placeholders ({gib:.1f} GiB) allocated, "
                    f"{held} kept ones back from host memory"
                )
            torch.cuda.synchronize()
            logger.info(
                f"{self.label}: {placed} on {self.device}, in "
                f"{time.perf_counter() - start:.2f}s"
            )
        else:
            for param in self.model.parameters():
                param.data = param.data.to(self.device, non_blocking=False)
            torch.cuda.synchronize()
            logger.info(f"{self.label}: Weights restored to {self.device}")
        for module in self._weight_memory_modules():
            module.resume_weight_memory()
        self._released_weight_meta = None

    def _defer_weight_allocation(self, meta: dict) -> None:
        """Leave the parameters *meta* describes for the sync to allocate, and
        index them by every module that encloses them."""
        self._weight_placeholders = dict(meta)
        self._placeholder_seconds = 0.0
        self._placeholder_params = {n for n, _ in self.model.named_parameters()}
        self._placeholder_containers = {
            n
            for n, m in self.model.named_modules()
            if isinstance(m, (nn.ModuleList, nn.ModuleDict))
        }
        index = {}
        for name in meta:
            parts = name.split(".")
            for depth in range(1, len(parts)):
                index.setdefault(".".join(parts[:depth]), []).append(name)
        self._placeholder_index = index

    def allocate_weight_placeholders(self, names=None) -> None:
        """Allocate the weights a wake left unallocated
        (`Config.allocate_weights_on_sync`): those a sync batch naming *names*
        writes, or all of them and the kept ones waiting in host memory.

        A name is a parameter's own, or one the sync resolves to a parameter it
        does not name -- a shard of a fused projection, one expert of a stacked
        buffer. For those the batch allocates what the nearest enclosing module
        with a pending parameter holds, never a container of layers.
        """
        pending = getattr(self, "_weight_placeholders", None) or {}
        waiting = getattr(self, "_kept_waiting", None) or []
        if not pending and not waiting:
            return
        if names is None:
            wanted = set(pending)
        else:
            wanted = set()
            for name in names:
                if name in pending:
                    wanted.add(name)
                    continue
                if name in self._placeholder_params:
                    continue
                parts = name.split(".")[:-1]
                while parts:
                    prefix = ".".join(parts)
                    if prefix in self._placeholder_containers:
                        break
                    under = [
                        n
                        for n in self._placeholder_index.get(prefix, ())
                        if n in pending
                    ]
                    if under:
                        wanted.update(under)
                        break
                    parts.pop()
        start = time.perf_counter()
        if wanted:
            for name, param in self.model.named_parameters():
                if name in wanted:
                    shape, dtype = pending.pop(name)
                    param.data = torch.empty(shape, dtype=dtype, device=self.device)
        self._placeholder_seconds += time.perf_counter() - start
        if names is None:
            # Apart: a slow allocation waits on memory just freed, a slow copy
            # on the host link.
            start = time.perf_counter()
            moved = [torch.empty_like(p.data, device=self.device) for p in waiting]
            allocated = time.perf_counter() - start
            for param, device_copy in zip(waiting, moved):
                device_copy.copy_(param.data)
                param.data = device_copy
            torch.cuda.synchronize()
            copied = time.perf_counter() - start - allocated
            self._kept_waiting = []
            logger.info(
                f"{self.label}: the sync allocated the discarded weights in "
                f"{self._placeholder_seconds:.2f}s; the {len(waiting)} kept ones "
                f"took {allocated:.2f}s to allocate and {copied:.2f}s to copy back"
            )

    def _release_kv_cache(self) -> None:
        if not holds_kv_cache(self):
            return
        if sleep_keeps_kv_cache(self):
            self.clear_kv_cache()
            logger.info(
                f"{self.label}: sleep keeps the KV pool resident "
                f"(Config.sleep_keeps_memory_resident / sleep_keeps_kv_cache); "
                f"contents cleared"
            )
            return
        # The graphs captured the base of the pool this is about to free.
        release_cudagraphs(self)
        self._kv_cache_num_blocks = self.config.num_kvcache_blocks
        self._drop_kv_cache()

    def _drop_kv_cache(self) -> None:
        """Detach a sleeping pool or whatever a failed wake has published."""
        # Clear per-module KV cache views that share the underlying storage.
        # Without this, del self.kv_cache alone cannot free GPU memory.
        #
        # On the value and not the name: these names are not unique, and
        # `MiMoV2Attention.v_scale` is a float multiplier on V rather than a
        # dequant plane, which blanking would silently stop applying. Gating on
        # a sibling name instead would answer the wrong question -- and did:
        # `index_cache` lives on the `impl` that never holds a `k_cache`.
        for model_obj in self._get_models_with_kv():
            for module in model_obj.modules():
                for attr in _POOL_VIEW_ATTRS:
                    # Derived properties (V4 Indexer.index_cache) read the
                    # views we are detaching, and have no storage of their own.
                    if isinstance(getattr(type(module), attr, None), property):
                        continue
                    if isinstance(getattr(module, attr, None), torch.Tensor):
                        setattr(module, attr, None)
                # `DeepseekV32IndexerCache` holds its slice in a one-element
                # list the binder assigns *into*. Emptying the element and not
                # the list: waking rebinds with `kv_cache[0] = ...`, which
                # needs a list to still be there.
                if isinstance(getattr(module, "kv_cache", None), list):
                    module.kv_cache = [torch.tensor([])]
                # State a module derived from the pool (a launch plan holding
                # its views) that none of the names above covers.
                release_refs = getattr(module, "release_kv_pool_refs", None)
                if callable(release_refs):
                    release_refs()

        set_kv_cache_data({})

        # A builder's pools hold views of the same buffer, so dropping only the
        # runner's reference frees nothing.
        for owner in kv_pool_owners(self):
            owner.release_kv_pools()

        self.kv_cache = None
        # A builder may already have removed its own views (DeepSeek-V4).
        for name in vars(self).pop("_per_req_state_names", ()):
            vars(self).pop(name, None)
        vars(self).pop("_kv_cache_backup", None)
        torch.cuda.empty_cache()
        logger.info(f"{self.label}: KV cache released (GPU memory freed)")

    def _get_models_with_kv(self):
        models = [self.model]
        if hasattr(self, "drafter") and hasattr(self.drafter, "model"):
            models.append(self.drafter.model)
        return models

    def _resume_kv_cache(self, saved_blocks: int) -> None:
        torch.cuda.empty_cache()
        # The size the pool slept at, not a fresh reading: `BlockManager`'s
        # `BlockPool` is sized in the engine process from the startup count and
        # nothing carries a wake-time one back, and the decode graphs were
        # captured against the original pool.
        free, total = torch.cuda.mem_get_info()
        logger.info(
            f"{self.label}: re-allocating {saved_blocks} KV blocks "
            f"({free / (1 << 30):.2f}GB free of {total / (1 << 30):.2f}GB)"
        )
        # resume_memory's vote replaces the barrier a failed rank would miss.
        self.allocate_kv_cache(saved_blocks, barrier=False)
        logger.info(
            f"{self.label}: KV cache re-allocated and bound ({saved_blocks} blocks)"
        )

    def _recapture_cudagraphs_if_needed(self, *, replace_live_graphs=False) -> None:
        """Recapture CUDA graphs if they were released during sleep.

        CUDA graphs capture GPU memory addresses at capture time.  After
        sleep/wake, weight and KV-cache tensors are at new addresses, so the
        old graphs are invalid and must be recaptured.

        We only recapture when **both** weights and KV cache are on GPU
        (i.e., the model is fully ready for inference).

        Nothing to do under `sleep_keeps_memory_resident`: nothing was
        released, so the flag `release_cudagraphs` sets is absent and this
        returns below. That flag, and not `_graphs_backup_keys`, because the
        manual store is empty under TR_HYBRID whatever was captured -- keying on
        it left the default configuration releasing nothing and, when the
        release was fixed, would have left it recapturing nothing.
        """
        if getattr(self, "enforce_eager", True):
            return
        try:
            if replace_live_graphs:
                # A peer dropped its graphs before this rank failed to sleep.
                release_cudagraphs(self)
            elif not getattr(self, "_graphs_released_for_sleep", False):
                return
            # Only a successful wake clears the saved size, including for
            # builder-owned pools with no shared paged buffer.
            if self._kv_cache_num_blocks is not None or not any(
                p.is_cuda for p in self.model.parameters()
            ):
                return
            logger.info(f"{self.label}: Recapturing CUDA graphs after sleep/wake cycle")
            self.capture_cudagraph()
            self._graphs_released_for_sleep = False
            # Absent when only the token-graph store had anything in it.
            if hasattr(self, "_graphs_backup_keys"):
                del self._graphs_backup_keys
            logger.info(f"{self.label}: CUDA graph recapture completed")
        except BaseException as exc:
            if _world_cpu_group() is not None:
                # Peers can already be blocked in a capture collective. GPU
                # cleanup can wait on that group too. Exit so the worker
                # monitor marks the engine unhealthy and stops its workers.
                logger.exception(
                    f"{self.label}: distributed CUDA graph recapture failed. "
                    "Restart the engine."
                )
                os._exit(1)
            # A failed warmup can leave the active context holding KV views
            # past the next sleep, even after the registry is cleared.
            reset_forward_context()
            if not isinstance(exc, Exception):
                raise
            if not self.h2d_owner.can_begin:
                # An open or failed publication also blocks eager forwards.
                raise RuntimeError(
                    f"{self.label}: H2D publication incomplete after graph recapture. "
                    "Restart the engine."
                ) from exc
            # A later warmup may fail after recording a draft or token bucket.
            # Eager sleep would skip graph cleanup and free its captured pool.
            release_cudagraphs(self)
            self.attn_metadata_builder.reset_cache_after_capture()
            logger.exception(f"{self.label}: CUDA graph recapture failed")
            # The capture lifted the torch cap (ATOM_TORCH_CAP_HEADROOM_GIB);
            # eager serving must not run without it. Its primed cache, if any,
            # counts toward the peak (`apply` bounds it by what is still free).
            self._cap_torch_allocator(self.primed_cache_bytes)
            # Fall back to eager mode rather than crashing
            self.enforce_eager = True
            self.req_graph = None
            # Drop any of the extra graph stores a partial capture published;
            # `FixedGraph` is also a registered holder, cleared as a backstop.
            lm_graphs = getattr(self, "_lm_head_graphs", None)
            if lm_graphs is not None:
                lm_graphs.release_graphs()
            self._lm_head_graphs = None
            drafter = getattr(self, "drafter", None)
            release_context_kv = getattr(drafter, "release_context_kv_graphs", None)
            if release_context_kv is not None:
                release_context_kv()
            self._graphs_released_for_sleep = False
            if hasattr(self, "_graphs_backup_keys"):
                del self._graphs_backup_keys
            logger.warning(f"{self.label}: Falling back to enforce_eager=True")
            # `sleep_keeps_memory_resident` reads `enforce_eager` first and
            # answers False for an eager runner, which is right -- there are no
            # graphs left to keep valid -- but it means an operator who set the
            # option now silently gets the release-and-restore behaviour it was
            # set to avoid. Say which of the two states we are in, because from
            # here the option's log lines never appear again.
            if getattr(
                getattr(self, "config", None), "sleep_keeps_memory_resident", False
            ):
                logger.warning(
                    f"{self.label}: Config.sleep_keeps_memory_resident is set "
                    f"but now inert: with no captured graphs there is nothing "
                    f"to keep valid, so sleep releases and restores the "
                    f"weights and the KV pool as it would without the option. "
                    f"Restart to recapture."
                )
