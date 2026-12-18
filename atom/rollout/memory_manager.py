# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import os

import torch
import torch.distributed as dist

from atom.distributed.group_agreement import group_agree
from atom.utils.forward_context import set_kv_cache_data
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
)


def sleep_keeps_memory_resident(runner) -> bool:
    """Whether sleep should leave *runner*'s weights and KV pool allocated.

    Keeping them costs the whole footprint the caller went to sleep to
    reclaim, so it is opt-in (`Config.sleep_keeps_memory_resident`) rather
    than the default for every non-eager deployment. What it buys is that
    nothing a decode graph captured moves, so nothing has to be recaptured --
    recapture is what faults under
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments.

    Both reads go through `getattr`, and `enforce_eager` defaults to True,
    i.e. to releasing: a host that defines neither gets the behaviour every
    caller had before this option existed.
    """
    if getattr(runner, "enforce_eager", True):
        return False
    return bool(
        getattr(getattr(runner, "config", None), "sleep_keeps_memory_resident", False)
    )


def _world_cpu_group():
    """The CPU group of every rank `allocate_kv_cache`'s barrier spans; None
    for a single rank."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return None
    from aiter.dist.parallel_state import get_world_group

    return get_world_group().cpu_group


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
    _warn_if_recapture_will_fault(runner)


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
    if released:
        logger.info(f"{runner.label}: draft CUDA graphs released for sleep")
    return released


def _release_manual_graphs(runner) -> bool:
    """The whole-forward store a FULL capture fills: its request buckets
    (`ReqGraph`, which holds the logits it recorded only weakly)."""
    req_graph = runner.req_graph
    if req_graph is None or not req_graph.keys():
        return False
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
    """Say so before the fault, not after.

    `expandable_segments` is what makes a recapture fault, and
    `sleep_keeps_memory_resident` is the way out -- but it is opt-in, so the
    default configuration walks into it. The failure handler in
    `_recapture_cudagraphs_if_needed` only gets to speak once the recapture has
    already gone wrong, and by then it has pinned the runner to eager.
    """
    if "expandable_segments" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        return
    if getattr(getattr(runner, "config", None), "sleep_keeps_memory_resident", False):
        return
    logger.warning(
        f"{runner.label}: released CUDA graphs for sleep with "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments set. Recapture on wake "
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
      - self.tokenID_processor — tokenIDProcessor instance
      - self.req_graph — the decode `ReqGraph` (CUDA graph state)
      - self.allocate_kv_cache(num_blocks, barrier=True) — method
      - self.capture_cudagraph() — method
      - self._cap_torch_allocator(primed_cache) — method, and
        self.primed_cache_bytes (the torch cap a failed recapture sets again)
      - self.get_num_blocks() — method

    and calls ``_init_memory_manager()`` before any release.

    A model module holding weight memory outside its parameters, or handing
    its kernels their addresses, defines ``release_weight_memory()`` and
    ``resume_weight_memory()``, called after the parameters are discarded and
    reallocated (before the graphs are recaptured).
    """

    def _init_memory_manager(self) -> None:
        # Whether a release discarded the weights' contents and no resume has
        # allocated them again.
        self._weights_discarded = False

    def _weight_memory_modules(self):
        return (m for m in self.model.modules() if hasattr(m, "resume_weight_memory"))

    def clear_kv_cache(self) -> bool:
        # A builder can own its pools without a shared paged buffer. Its
        # state may need non-zero initial values, as after graph capture.
        builder = self.attn_metadata_builder
        private = builder.has_private_kv_pools
        if private:
            builder.clear_private_kv_pools()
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
        if (
            "kv_cache" in tags
            and self.config.kv_transfer_config
            and not sleep_keeps_memory_resident(self)
        ):
            raise RuntimeError(
                "Cannot release KV memory with a KV connector registered; "
                "use sleep_keeps_memory_resident with CUDA graphs"
            )

        # Synchronize ALL GPU streams before releasing memory to prevent
        # use-after-free: the tokenIDProcessor.async_copy_stream may have
        # pending async D2H copies, and clear_kv_cache's zero_() kernel
        # may still be running on the default stream.
        torch.cuda.synchronize()

        # Clean up tokenIDProcessor deferred output state to remove
        # stale GPU tensor references (prev_token_ids, etc.)
        if hasattr(self, "tokenID_processor"):
            self.tokenID_processor.clean()

        if "weights" in tags:
            self._release_weights()

        if "kv_cache" in tags:
            self._release_kv_cache()

        # Synchronize again and empty CUDA cache to return freed blocks
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        logger.info(f"{self.label}: GPU memory released, tags={tags}")
        return {"weights_discarded": self._weights_discarded}

    def resume_memory(self, tags: list[str] | None = None) -> bool:

        if tags is None:
            tags = ["weights", "kv_cache"]

        if "weights" in tags:
            self._resume_weights()

        if "kv_cache" in tags:
            self._resume_kv_cache()

        self._recapture_cudagraphs_if_needed()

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
        # Discard GPU weight data but keep shape/dtype metadata so that
        # weight sync (SHM or IPC) can do param.data.copy_() later.
        # The weights are always overwritten after resume, so offloading
        # to CPU wastes RAM.
        self._released_weight_meta = {}
        for name, param in self.model.named_parameters():
            self._released_weight_meta[name] = (param.shape, param.dtype)
            param.data = torch.empty(0, dtype=param.dtype, device="cpu")
        for module in self._weight_memory_modules():
            module.release_weight_memory()
        self._weights_discarded = True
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
        if self._weights_discarded:
            # Weights were discarded — allocate empty GPU tensors with the
            # correct shape so that weight sync (SHM or IPC) can copy_ into
            # them.  This avoids the CPU→GPU round-trip entirely.
            for name, param in self.model.named_parameters():
                if name in self._released_weight_meta:
                    shape, dtype = self._released_weight_meta[name]
                    param.data = torch.empty(shape, dtype=dtype, device=self.device)
            self._weights_discarded = False
            self._released_weight_meta = {}
            torch.cuda.synchronize()
            logger.info(f"{self.label}: Weight placeholders allocated on {self.device}")
        else:
            for param in self.model.parameters():
                param.data = param.data.to(self.device, non_blocking=False)
            torch.cuda.synchronize()
            logger.info(f"{self.label}: Weights restored to {self.device}")
        for module in self._weight_memory_modules():
            module.resume_weight_memory()

    def _release_kv_cache(self) -> None:
        if (
            getattr(self, "kv_cache", None) is None
            and not self.attn_metadata_builder.has_private_kv_pools
        ):
            return
        if sleep_keeps_memory_resident(self):
            self.clear_kv_cache()
            logger.info(
                f"{self.label}: sleep keeps the KV pool resident "
                f"(Config.sleep_keeps_memory_resident); contents cleared"
            )
            return
        # The graphs captured the base of the pool this is about to free.
        release_cudagraphs(self)
        self._kv_cache_num_blocks = self.config.num_kvcache_blocks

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
        self.attn_metadata_builder.release_kv_pools()
        if hasattr(self, "draft_kv_builder"):
            self.draft_kv_builder.release_kv_pools()

        if hasattr(self, "kv_cache"):
            self.kv_cache = None
        for attr in (
            "mamba_k_cache",
            "mamba_v_cache",
            "kpool_tail_cache",
            "_kv_cache_backup",
        ):
            if hasattr(self, attr) and getattr(self, attr) is not None:
                delattr(self, attr)
        torch.cuda.empty_cache()
        logger.info(f"{self.label}: KV cache released (GPU memory freed)")

    def _get_models_with_kv(self):
        models = [self.model]
        if hasattr(self, "drafter") and hasattr(self.drafter, "model"):
            models.append(self.drafter.model)
        return models

    def _resume_kv_cache(self) -> None:
        # The matching half of the release guard: the pool was never freed, so
        # there is nothing to re-allocate and rebind.
        if sleep_keeps_memory_resident(self) and (
            getattr(self, "kv_cache", None) is not None
            or self.attn_metadata_builder.has_private_kv_pools
        ):
            return

        if (
            not hasattr(self, "_kv_cache_num_blocks")
            or self._kv_cache_num_blocks is None
        ):
            logger.warning(f"{self.label}: No KV cache num_blocks to resume from")
            return
        saved_blocks = self._kv_cache_num_blocks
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
        # The ranks agree in place of the allocation's barrier, which a rank
        # that raised would never reach.
        failure = None
        try:
            self.allocate_kv_cache(saved_blocks, barrier=False)
        except Exception as exc:  # noqa: BLE001 - raised after the ranks agree
            failure = exc
        if not group_agree(failure is None, _world_cpu_group()):
            # Free what was built, so a retry needs room for one pool. The
            # release records the size again: clearing it would make the next
            # wake take the guard above and report success with no pool.
            self._release_kv_cache()
            if failure is not None:
                raise failure
            raise RuntimeError(
                f"{self.label}: KV wake failed on another rank; "
                f"this rank's pool was released"
            )
        self._kv_cache_num_blocks = None
        logger.info(
            f"{self.label}: KV cache re-allocated and bound ({saved_blocks} blocks)"
        )

    def _recapture_cudagraphs_if_needed(self) -> None:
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
        if not getattr(self, "_graphs_released_for_sleep", False):
            return
        # Only recapture if both weights and KV cache are on GPU
        has_weights_on_gpu = any(p.is_cuda for p in self.model.parameters())
        # Pending is what `_release_kv_cache` leaves and a successful
        # `_resume_kv_cache` clears. The shared paged buffer alone does not
        # tell us whether builder-owned pools are ready.
        kv_cache_pending = getattr(self, "_kv_cache_num_blocks", None) is not None
        if not has_weights_on_gpu or kv_cache_pending:
            return
        logger.info(f"{self.label}: Recapturing CUDA graphs after sleep/wake cycle")
        try:
            self.capture_cudagraph()
            self._graphs_released_for_sleep = False
            # Absent when only the token-graph store had anything in it.
            if hasattr(self, "_graphs_backup_keys"):
                del self._graphs_backup_keys
            logger.info(f"{self.label}: CUDA graph recapture completed")
        except Exception:
            logger.exception(f"{self.label}: CUDA graph recapture failed")
            # The capture lifted the torch cap (ATOM_TORCH_CAP_HEADROOM_GIB);
            # eager serving must not run without it. Its primed cache, if any,
            # counts toward the peak (`apply` bounds it by what is still free).
            self._cap_torch_allocator(self.primed_cache_bytes)
            # Fall back to eager mode rather than crashing
            self.enforce_eager = True
            self.req_graph = None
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
