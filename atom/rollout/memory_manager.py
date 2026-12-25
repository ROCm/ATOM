# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import os

import torch
import torch.distributed as dist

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
    if sleep_keeps_memory_resident(runner):
        return None
    if runner.config.kv_transfer_config:
        return "a KV connector holds registrations for the pool"
    return runner.attn_metadata_builder.kv_release_refusal


def weight_release_refusal(runner) -> str | None:
    """Why *runner* must refuse a weight release before it touches storage. A
    sleep that keeps the weights resident releases none."""
    model = getattr(runner, "model", None)
    if model is None or sleep_keeps_memory_resident(runner):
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

    def _weight_memory_modules(self):
        return (m for m in self.model.modules() if hasattr(m, "resume_weight_memory"))

    def clear_kv_cache(self) -> bool:
        # A builder can own its pools without a shared paged buffer. Its
        # state may need non-zero initial values, as after graph capture.
        builder = self.attn_metadata_builder
        private = builder.has_private_kv_pools
        if private:
            builder.clear_private_kv_pools()
        kv = self.kv_cache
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

        logger.info(f"{self.label}: GPU memory released, tags={tags}")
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
            resumed = True
        finally:
            # One vote, including ranks that failed to restore weights or
            # never released KV. Capture runs collective warmup forwards, so
            # it must wait for every rank even when wake is split by tag.
            pending = self._weights_discarded or (
                "kv_cache" not in tags and self._kv_cache_num_blocks is not None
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
        params = self._params_a_full_sync_rewrites()
        if self._released_weight_meta is None:
            self._released_weight_meta = {}
        for name, param in params.items():
            if is_calibrated(name) or param.dtype == torch.int64:
                continue
            if param in self._released_weight_meta:
                continue
            self._released_weight_meta[param] = param.shape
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
            # them.  This avoids the CPU→GPU round-trip entirely.
            for param, shape in list(self._released_weight_meta.items()):
                param.data = torch.empty(shape, dtype=param.dtype, device=self.device)
                del self._released_weight_meta[param]
            torch.cuda.synchronize()
            logger.info(f"{self.label}: Weight placeholders allocated on {self.device}")
        else:
            for param in self.model.parameters():
                param.data = param.data.to(self.device, non_blocking=False)
            torch.cuda.synchronize()
            logger.info(f"{self.label}: Weights restored to {self.device}")
        for module in self._weight_memory_modules():
            module.resume_weight_memory()
        self._released_weight_meta = None

    def _release_kv_cache(self) -> None:
        if (
            self.kv_cache is None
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
        self.attn_metadata_builder.release_kv_pools()
        if hasattr(self, "draft_kv_builder"):
            self.draft_kv_builder.release_kv_pools()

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
