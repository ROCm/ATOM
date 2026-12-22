# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import contextlib
import itertools
import logging
import time
from collections import Counter
from dataclasses import fields, replace
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerFast

from atom.config import Config
from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role
from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
from atom.model_engine.engine_utility import DEFAULT_CAPTURE_TIMEOUT_S, RECAPTURE_CMD
from atom.model_engine.pd_recapture import PDHold
from atom.model_engine.per_request_state import holds_per_request_state
from atom.model_engine.prefix_block_hashes import TokenPrefixChains
from atom.model_engine.prefix_hash import hash_block_size_for, ship_prompt_hash_chain
from atom.model_engine.segment_tokenizer import PrefixEncoding, SegmentTokenizer
from atom.model_engine.sequence import Sequence, leaves_media_on_prefill
from atom.model_loader.weight_cache import session as weight_session
from atom.multimodal.registry import get_mrope_input_positions
from atom.sampling_params import RequiredChannel, SamplingParams, is_greedy
from atom.structured_output import is_structured
from atom.structured_output.validation import (
    WorkerGrammarPreflight,
    require_available,
    validate_execution_options,
)
from atom.utils import envs

logger = logging.getLogger("atom")


def load_tokenizer(model: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        model, use_fast=True, trust_remote_code=trust_remote_code
    )
    probe = "Hello world 你好"
    if tokenizer.decode(tokenizer.encode(probe), skip_special_tokens=True) != probe:
        logger.warning(
            "AutoTokenizer round-trip failed, falling back to PreTrainedTokenizerFast"
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model)
    return tokenizer


def prepare_config(model, tokenizer=None, **kwargs):
    """The Config an engine's processes run with, and its tokenizer."""
    config_fields = {field.name for field in fields(Config)}
    config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
    data_parallel_size = kwargs.get("data_parallel_size", 1)
    data_parallel_master_port = kwargs.get("data_parallel_master_port", None)
    config = Config(model, **config_kwargs)
    tokenizer = tokenizer or load_tokenizer(config.model, config.trust_remote_code)
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    stop_token_ids = set(config.stop_token_ids)
    # separate eos_token_id from stop_token_ids
    stop_token_ids.discard(config.eos_token_id)
    config.stop_token_ids = list(stop_token_ids)
    # Legacy path only: callers that pass DP topology as loose kwargs
    # instead of a ParallelConfig. When a parallel_config was supplied it
    # is already authoritative, and overwriting it here would reset a
    # multi-node topology back to a single local rank.
    if "parallel_config" not in config_kwargs:
        config.parallel_config.data_parallel_size = data_parallel_size
        if config.enable_dwdp:
            # `ParallelConfig` resolved the local size from the default DP of
            # 1; DWDP runs every engine on this node.
            config.parallel_config.data_parallel_size_local = data_parallel_size
        if data_parallel_master_port is not None:
            config.parallel_config.data_parallel_master_port = data_parallel_master_port
    # Config validated SP before the legacy DP kwargs above landed.
    if (
        config.sequence_parallel_size > 1
        and config.parallel_config.data_parallel_size != 1
    ):
        raise ValueError("Ulysses SP currently requires data_parallel_size=1")
    # After the legacy DP kwargs: DWDP's checks read the final DP topology.
    if config.enable_dwdp:
        config._init_dwdp()
    # PCP and DP-attention together are unverified. The refusal's original
    # cause, a DP all-gather of the hash-routing input ids sized for the
    # un-split token count, is gone: the MoE now routes before its DP
    # gather, on rank-local ids.
    if config.enable_dp_attention and config.pipeline_parallel_size > 1:
        raise ValueError(
            "--enable-dp-attention and pipeline-parallel (pp>1) "
            "cannot be used together."
        )
    if config.prefill_context_parallel_size > 1 and config.enable_dp_attention:
        raise ValueError(
            "prefill_context_parallel_size > 1 (-pcp) combined with "
            "--enable-dp-attention is not supported yet (may be supported "
            "in a future release): the combination is unverified. For "
            "now, disable one of them (use -tp N -pcp M without "
            "DP-attention, or -dp N --enable-dp-attention without -pcp)."
        )
    return config, tokenizer


class LLMEngine:

    def __init__(self, model, tokenizer=None, **kwargs):
        config, self.tokenizer = prepare_config(model, tokenizer, **kwargs)
        self.config = config
        # Holds the drain scope of a recapture that left the engines wedged: the hold stays.
        self._wedged_scope = None
        self.pd_hold = PDHold(disaggregated_kv_role(config))
        # Whether this engine's launch uses a weight cache daemon: asked once,
        # before its engines start, whose ranks then map that daemon's weights.
        self._weight_session = (
            envs.ATOM_PRELOAD == "server"
            and weight_session.open_session(config, model, kwargs)
        )
        if envs.ATOM_PRELOAD == "daemon":
            logger.warning(
                "ATOM_PRELOAD=daemon starts a weight cache daemon only from the "
                "API server: this engine runs as without it"
            )
        try:
            self._start(config, kwargs)
        except BaseException:
            # No engine came of it: what it started is closed, and its session
            # is not left for the next one of this process to find taken.
            self.close()
            raise

    def _start(self, config, kwargs) -> None:
        """The rest of `__init__`, once the weight cache session is asked."""
        self.io_processor = InputOutputProcessor(
            config, self.tokenizer, config.kv_cache_block_size
        )
        if config.enable_rapidserve:
            self.core_mgr = DisaggCoreManager(config)
        else:
            self.core_mgr = CoreManager(config)
        # CoreManager.__init__ calls layout_engines(config), which folds TP into
        # data_parallel_size under --enable-dp-attention.
        self.data_parallel_size = config.parallel_config.data_parallel_size
        if self._weight_session:
            # The daemon's `stop`, `load` and `restore` reach the engines from
            # here on, unless the session is no longer this engine's.
            self._weight_session = weight_session.serve_notices(
                self.core_mgr.broadcast_utility_command_sync
            )
        self._structured_preflight = WorkerGrammarPreflight(
            self, self.tokenizer, config
        )
        self.io_processor.structured_admission = self.prepare_structured_request
        self.core_mgr.structured_request_prepare = self.bind_structured_requests
        self._step_lock = None
        self._pending_results = {}
        import json

        kv_config_str = kwargs.get("kv_transfer_config", "{}")
        try:
            config.kv_transfer_config = json.loads(kv_config_str)
            logger.info(f"KV transfer config loaded: {config.kv_transfer_config}")
        except json.JSONDecodeError:
            config.kv_transfer_config = {}
        logger.info(
            f"LLMEngine init with {self.data_parallel_size} data parallel ranks"
        )
        logger.info(
            f"LLMEngine init with {self.data_parallel_size} data parallel ranks"
        )

    def close(self):
        """Shut down engine and release all GPU resources."""
        if self._weight_session:
            # Its daemon counts this launch among its servers no more.
            weight_session.close_session()
            self._weight_session = False  # a later engine's is not this one's
        if getattr(self, "_structured_preflight", None) is not None:
            self._structured_preflight.close()
        if hasattr(self, "core_mgr"):
            self.core_mgr.close()

    def prepare_structured_request(self, params, kv_transfer=None, multimodal=False):
        if not is_structured(params):
            return
        require_available()
        validate_execution_options(
            self.config,
            params,
            kv_transfer=kv_transfer,
            multimodal=multimodal,
            relaxed_mtp=envs.ATOM_ENABLE_RELAXED_MTP,
        )
        preflight = self._structured_preflight
        key = (
            params.json_schema,
            params.structured_tool_format,
            params.structured_reasoning_end,
        )
        preflight.submit(*key).result()

    def bind_structured_requests(self, seqs):
        # Called by CoreManager only after frontend context validation, at the
        # actual submission boundary. No worker matcher belongs to preprocessing.
        groups = {}
        for seq in seqs:
            key = (
                seq.json_schema,
                seq.structured_tool_format,
                seq.structured_reasoning_end,
            )
            groups.setdefault(key, []).append(seq.id)
        for key, request_ids in groups.items():
            self._structured_preflight.prepare_requests(key, tuple(request_ids))

    def add_request(
        self,
        prompt_or_tokens_list: list[str | list[int]],
        sampling_params_list: SamplingParams | list[SamplingParams],
        stream_callback=None,
        multimodal_data_list: list[dict] | None = None,
        request_ids: list[str] | None = None,
    ):
        """Submit one batch of prompts.

        ``SamplingParams.n > 1`` fans out: a prompt becomes ``n`` sibling
        sequences, and the batch handed to the scheduler is prompt-major --
        prompt 0's siblings in order, then prompt 1's. Sequence ids are assigned
        in that same order, which is what makes :meth:`generate`'s flat list
        line up with a prompt list expanded by ``n``. It is one request per
        sibling from here on; nothing downstream reassembles them.

        This used to reach ``io_processor.preprocess``, which returns a single
        sequence and refuses ``n > 1`` outright, so offline ``n > 1`` raised
        before a token was generated. That guard is still there and still right
        for a caller that expects one sequence back -- the two entry points
        differ in whether the caller is prepared for siblings, not in what they
        support.
        """
        # if sampling params is not list, use it for all prompts
        if not isinstance(sampling_params_list, list):
            sampling_params_iter = itertools.repeat(sampling_params_list)
        else:
            # otherwise check num elements first
            if len(prompt_or_tokens_list) != len(sampling_params_list):
                raise ValueError(
                    f"number of elements in prompt_or_tokens_list and sampling_params_list is different: "
                    f"{len(prompt_or_tokens_list)=} vs {len(sampling_params_list)=}"
                )
            sampling_params_iter = sampling_params_list

        # Handle stream_callback
        if stream_callback is not None and not isinstance(stream_callback, list):
            stream_callback_iter = itertools.repeat(stream_callback)
        elif isinstance(stream_callback, list):
            if len(stream_callback) != len(prompt_or_tokens_list):
                raise ValueError(
                    f"number of elements in prompt_or_tokens_list and stream_callback is different: "
                    f"{len(prompt_or_tokens_list)=} vs {len(stream_callback)=}"
                )
            stream_callback_iter = stream_callback
        else:
            stream_callback_iter = itertools.repeat(None)

        # Handle multimodal data
        if multimodal_data_list is not None:
            if len(prompt_or_tokens_list) != len(multimodal_data_list):
                raise ValueError(
                    f"number of elements in prompt_or_tokens_list and multimodal_data_list is different: "
                    f"{len(prompt_or_tokens_list)=} vs {len(multimodal_data_list)=}"
                )
            mm_data_iter = multimodal_data_list
        else:
            mm_data_iter = itertools.repeat(None)

        # Handle request_ids
        if request_ids is not None:
            if len(request_ids) != len(prompt_or_tokens_list):
                raise ValueError(
                    "number of elements in prompt_or_tokens_list and request_ids is different: "
                    f"{len(prompt_or_tokens_list)=} vs {len(request_ids)=}"
                )
            request_id_iter = iter(request_ids)
        else:
            request_id_iter = itertools.repeat(None)

        reqs = []
        for prompt, sampling_param, callback, mm_data, request_id in zip(
            prompt_or_tokens_list,
            sampling_params_iter,
            stream_callback_iter,
            mm_data_iter,
            request_id_iter,
        ):
            fanout = self.io_processor.preprocess_fanout(
                prompt,
                sampling_param,
                stream_callback=callback,
                multimodal_data=mm_data,
                parent_request_id=request_id,
            )
            reqs.extend(fanout)
        self.core_mgr.keep_finished_outputs = True
        self.core_mgr.add_request(reqs)

    def step(self) -> list[Sequence]:
        seqs = self.core_mgr.get_output()
        return seqs

    def is_finished(self):
        return not self.io_processor.has_pending_requests()

    def _engine_count(self) -> int:
        sockets = getattr(self.core_mgr, "control_sockets", None)
        return len(sockets) if sockets else self.data_parallel_size

    def graph_faults(self) -> list[str]:
        """What each engine's last recapture left it with, as it pushed it
        (`EngineUtilityHandler.graphs_fault`): "failed", "blocked", "wedged" or "". A
        recapture that left the hold in place (`_wedged_scope`) holds every engine, and
        one that is stuck cannot push anything: they all count as wedged."""
        if self._wedged_scope is not None:
            return ["wedged"] * self._engine_count()
        return [
            s.get("graphs_fault", "")
            for s in self.core_mgr.latest_metrics.copy().values()
        ]

    def recapture(
        self,
        timeout: float = 300.0,
        capture_timeout: float = DEFAULT_CAPTURE_TIMEOUT_S,
        *,
        _held: bool = False,
    ) -> dict:
        """Drain the engines (`CoreManager.drained`), record their CUDA graphs again over
        the KV pool they hold, and let the requests they held run.

        For when what a graph replays has to be read again with nothing else changed
        (the runner changed what it calls, the weights were rewritten in place, an
        operator wants the graphs refreshed), and the retry of a capture that failed. The
        running requests finish and new ones are held until the capture is done, for at
        most *timeout* seconds. The prefix index is dropped (the capture may zero the
        pool). *capture_timeout* bounds the capture itself, apart from the drain's: a rank
        that has not answered by then is stuck in a collective (its peer failed), and
        nothing in process can release it.

        Returns ``{"recaptured": bool, "restart_required": bool, "phases": {...seconds},
        "engines": [{"engine", "status", "graphs", "capture_s", "error",
        "restart_required"}]}`` (`EngineUtilityHandler._handle_recapture` says what the
        statuses are). ``recaptured`` is False when an engine's status is not ``"ok"``:
        every engine serves eagerly together (``atom:cudagraph_degraded_engines``) and the
        next call records the graphs again, unless ``restart_required``: the capture never
        ended on a rank or a peer (``"wedged"``, `/health` is unhealthy and the hold is
        **not** lifted), or no capture can succeed in this process.

        Raises ``RuntimeError`` with the reason, nothing changed, when an engine cannot
        (held already, pipeline parallelism, a P/D instance), a rank is not ready to
        capture, or a restart is required already, and ``TimeoutError`` when the drain
        missed its deadline (nothing changed).
        """
        if _held and not (self.pd_hold.owner and self.pd_hold.lock.locked()):
            raise RuntimeError("PD recapture requires a held transaction")
        if {"wedged", "blocked"} & set(self.graph_faults()):
            raise RuntimeError(
                "restart required: an earlier recapture left an engine wedged or "
                "unable to capture"
            )
        started = time.perf_counter()
        with contextlib.ExitStack() as scope:
            # Raises (admission reopened) when the running requests do not finish in time,
            # and when an engine cannot (held, P/D, pipeline parallelism).
            if not _held:
                scope.enter_context(self.core_mgr.drained(timeout))
            drained = time.perf_counter()
            # Every DP engine runs it in the same round of its loop: the capture runs the
            # model's collectives. `capture_timeout` is the command's timeout: each engine
            # gives its ranks what is left of it (a little less than this wait,
            # `engine_budget`), so a stuck rank is answered for, not waited out. A reply
            # that is an error (a refusal) raises, and so does a wait for an earlier
            # `dp_sync` command (nothing sent).
            try:
                replies = self.core_mgr.broadcast_utility_command_sync(
                    RECAPTURE_CMD,
                    timeout=capture_timeout,
                    dp_sync=True,
                    **({"pd": self.pd_hold.owner} if _held else {}),
                )
                engines = [
                    {"engine": i, **reply["result"]} for i, reply in enumerate(replies)
                ]
            except TimeoutError as exc:
                # An engine that was sent the command never answered, past its own
                # watchdog: it is stuck, whatever it was doing.
                engines = [
                    {
                        "engine": i,
                        "status": "wedged",
                        "graphs": "failed",
                        "capture_s": time.perf_counter() - drained,
                        "error": f"no engine answered: {exc}",
                        "restart_required": True,
                    }
                    for i in range(self._engine_count())
                ]
            if any(e["status"] == "wedged" for e in engines):
                # The engines are stuck inside the capture: leaving the scope would reopen
                # admission on them. It is not left, and not dropped (that closes the
                # generator behind it): the hold stays and the process is restarted.
                self._wedged_scope = scope.pop_all()
        return {
            "recaptured": all(e["status"] == "ok" for e in engines),
            "restart_required": any(e["restart_required"] for e in engines),
            "phases": {
                "drain_s": drained - started,
                "capture_s": max(e["capture_s"] for e in engines),
                "total_s": time.perf_counter() - started,
            },
            "engines": engines,
        }

    def reset_prefix_cache(self) -> bool:
        """Drop all rank-local KV/prefix-cache state.

        The collective is an engine implementation detail.  Exposing the
        operation here keeps integrations from reaching through ``core_mgr``
        or inventing their own worker RPC for a cache reset.
        """
        self.core_mgr.broadcast_utility_command_sync("clear_kv_cache")
        return True

    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | list[SamplingParams],
        request_ids: list[str] | None = None,
    ) -> list[str]:
        """Complete every prompt and return the outputs as ONE flat list.

        Not one entry per prompt: ``SamplingParams.n`` of them, prompt-major
        (see :meth:`add_request`), because the sort below is over sequence ids
        and those are assigned in fan-out order. A caller pairing prompts with
        outputs has to expand its own list by ``n`` to do it -- with ``n = 1``,
        the usual case, that is the identity and the list is 1:1 as before.
        """
        # Reset DP routing state (round-robin cursor + in-flight load) so a
        # fresh batch gets deterministic DP assignment and no leaked counts.
        self.core_mgr.reset_dp_router()

        # Backpressure admission is offline-only. The flag covers this add,
        # not the collect loop; refills of the pool do not consult it.
        with self.core_mgr.offline_backpressure_batch():
            self.add_request(prompts, sampling_params, request_ids=request_ids)
        outputs = {}
        while not self.is_finished() and (
            self.core_mgr.is_alive() or self.core_mgr.is_rest()
        ):
            seqs = self.step()
            outs = self.io_processor.postprocess(seqs)
            outputs.update(outs)

        outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        return outputs

    def generate_multimodal(
        self,
        token_ids_list: list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        multimodal_data_list: list[dict],
    ) -> list[dict]:
        """Generate completions for multimodal inputs (token IDs + vision data)."""
        self.core_mgr.reset_dp_router()
        with self.core_mgr.offline_backpressure_batch():
            self.add_request(
                token_ids_list,
                sampling_params,
                multimodal_data_list=multimodal_data_list,
            )
        outputs = {}
        while not self.is_finished() and (
            self.core_mgr.is_alive() or self.core_mgr.is_rest()
        ):
            seqs = self.step()
            outs = self.io_processor.postprocess(seqs)
            outputs.update(outs)

        outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        return outputs

    def start_profile(self):
        self.core_mgr.broadcast_utility_command_sync("start_profile")
        logger.info("Profiling started")

    def stop_profile(self) -> list[dict[str, Any]]:
        responses = self.core_mgr.broadcast_utility_command_sync(
            "stop_profile", timeout=envs.ATOM_PROFILER_TIMEOUT
        )
        return [resp.get("result", {}) for resp in responses]

    def set_offload_lookups(self, enabled: bool) -> list[dict[str, Any]]:
        responses = self.core_mgr.broadcast_utility_command_sync(
            "set_offload_lookups", enabled=enabled
        )
        return [resp.get("result", {}) for resp in responses]

    def print_mtp_statistics(self):
        self.core_mgr.send_utility_command("get_mtp_stats")

    def get_mtp_statistics(self, timeout: float = 30.0) -> dict[str, Any]:
        """Return aggregated speculative decoding statistics across DP ranks."""
        responses = self.core_mgr.broadcast_utility_command_sync(
            "get_mtp_statistics", timeout=timeout
        )
        rank_stats = [
            resp.get("result", resp)
            for resp in responses
            if resp.get("result", resp).get("enabled", False)
        ]

        distribution: Counter[int] = Counter()
        for stats in rank_stats:
            distribution.update(
                {
                    int(accepted): int(steps)
                    for accepted, steps in stats.get("distribution", {}).items()
                }
            )

        total_draft_tokens = sum(
            int(stats.get("total_draft_tokens", 0)) for stats in rank_stats
        )
        total_accepted_tokens = sum(
            int(stats.get("total_accepted_tokens", 0)) for stats in rank_stats
        )
        total_steps = sum(distribution.values())

        return {
            "enabled": bool(rank_stats),
            "total_draft_tokens": total_draft_tokens,
            "total_accepted_tokens": total_accepted_tokens,
            "acceptance_rate": (
                total_accepted_tokens / total_draft_tokens
                if total_draft_tokens
                else 0.0
            ),
            "average_tokens_per_forward": (
                1 + total_accepted_tokens / total_steps if total_steps else 0.0
            ),
            "distribution": dict(sorted(distribution.items())),
            "distribution_percent": {
                k: v / total_steps if total_steps else 0.0
                for k, v in sorted(distribution.items())
            },
        }

    def get_cache_statistics(self, timeout: float = 30.0) -> dict[str, Any]:
        """Return aggregated prefix-cache statistics across DP ranks.

        The rates are the ones `[Cache Stats]` and `[Cache Pools]` log,
        recomputed from summed counters rather than averaged: ranks admit
        different numbers of tokens, so the mean of their rates is not the rate
        of their union.

        `cached <= wanted <= compressed <= reusable <= full` by construction,
        which is what makes the differences below meaningful:
          hit                 reuse actually admitted
          compressed_hit      reuse the prefix index held, before the
                              per-request state classes had their say
          lost_to_checkpoint  declined only because no checkpoint existed at
                              that boundary — what a denser ladder recovers
          lost_unrecoverable  declined for a reason no checkpoint touches

        `paged_hit` and `state_hit` split that into one number per pool, so a
        caller can tell which to fix; `hit` alone cannot, since the same value
        arises from a KV pool that lost the prefix and from a state cache that
        refused to resume from it. They multiply back to `hit` exactly.
        """
        responses = self.core_mgr.broadcast_utility_command_sync(
            "get_cache_statistics", timeout=timeout
        )
        rank_stats = [
            resp.get("result", resp)
            for resp in responses
            if resp.get("result", resp).get("enabled", False)
        ]
        totals = {
            key: sum(int(stats.get(key, 0)) for stats in rank_stats)
            for key in (
                "requests",
                "cached_tokens",
                "compressed_tokens",
                "wanted_tokens",
                "reusable_tokens",
                "full_tokens",
                # Reuse served from the CPU offload tier. Every rank reports it
                # in `cache_statistics()`, but it was missing from this sum, so
                # the DP-aggregated snapshot dropped the one counter the offload
                # feature exists to move. Shares the `reusable` denominator with
                # the HBM series but no numerator -- scored separately below.
                "offload_tokens",
                "checkpoints_kept",
                "checkpoints_dropped",
                "checkpoints_evicted",
                # Says the *paged* pool is too small, where `evicted` says the
                # state pool is -- opposite fixes, so it cannot be folded in.
                "checkpoints_orphaned",
                "checkpoints_demoted",
                "demands_recorded",
                "demands_declined_no_room",
                "demands_dropped_at_grid_hit",
                "chunks_cut_for_demand",
                # Both cut counters or neither: their ratio is what separates a
                # placement that converges from one that pays per request, and
                # one of them missing makes the other unreadable.
                "chunks_cut_for_end",
                # Whether the joint state+KV load found a boundary to work
                # with, and what the state leg cost when it did. Summed like
                # the rest: a boundary is per admission and every rank admits
                # the same request.
                "joint_boundaries",
                "state_hbm",
                "state_tier",
                "state_rebuilt",
            )
        }
        # `reusable`, not `full`: a request's trailing block is never a reuse
        # candidate (prefill must forward one block for logits), so `full`
        # charges both pools for tokens neither was offered and caps every
        # rate below 100%. See `EngineStats.total_reusable_tokens`.
        reusable = totals["reusable_tokens"]

        def rate(num: int, den: int = reusable) -> float:
            return num / den if den else 0.0

        compressed = totals["compressed_tokens"]
        chains = self.io_processor.token_prefix_chains
        return {
            "enabled": bool(rank_stats),
            **totals,
            # This frontend's chain work for token-id prompts, not summed over ranks.
            "token_prefix_chains": None if chains is None else chains.stats(),
            "hit": rate(totals["cached_tokens"]),
            "compressed_hit": rate(compressed),
            "lost_to_checkpoint": rate(
                totals["wanted_tokens"] - totals["cached_tokens"]
            ),
            "lost_unrecoverable": rate(compressed - totals["wanted_tokens"]),
            # The state cache's own rate, scored against what the paged pool
            # actually handed it rather than against `reusable` -- otherwise a
            # KV eviction reads as a state-cache miss and points tuning at the
            # wrong pool. `compressed_hit` above is already the paged pool's
            # half of the same split and the two multiply back to `hit`, so a
            # `paged_hit` alias for it was a second name for one number.
            # See `EngineStats.paged_hit_rate` / `state_hit_rate`.
            "state_hit": rate(totals["cached_tokens"], compressed),
            "state_recoverable_loss": rate(
                totals["wanted_tokens"] - totals["cached_tokens"], compressed
            ),
            # CPU-tier reuse against the same `reusable` denominator as `hit`,
            # matching `EngineStats.offload_hit_rate`. Disjoint from the HBM
            # `hit` numerator (the offload tier serves what HBM missed), so it
            # is not part of the `hit`/`compressed_hit` product and stands on
            # its own.
            "offload_hit": rate(totals["offload_tokens"]),
        }

    def get_metrics_statistics(self) -> dict[str, Any]:
        """Return a DP-aggregated snapshot for the Prometheus exporter.

        Reads the snapshots each EngineCore pushes on its own clock, so this is
        a local dict lookup: no round trip, no deadline, and nothing that can
        fail just because the engine is busy.
        """
        latest_metrics = self.core_mgr.latest_metrics.copy()
        rank_stats = [
            stats for stats in latest_metrics.values() if stats.get("enabled", False)
        ]

        def summed(key: str) -> int:
            return sum(int(stats.get(key, 0)) for stats in rank_stats)

        # Queue depths cannot be summed across a P/D pair: one in-flight
        # request sits in the prefill rank's `running` and the decode rank's
        # `prefill_waiting` at once. The decode side's four queues already
        # span the whole lifetime, so it alone is the full picture. Falls back
        # to every rank when no decode rank reported — non-P/D, or before the
        # decode engine's first push, where nothing is duplicated yet.
        queue_stats = [s for s in rank_stats if s.get("role") == "decode"] or rank_stats

        def summed_queues(key: str) -> int:
            return sum(int(stats.get(key, 0)) for stats in queue_stats)

        kv_total = summed("kv_blocks_total")
        kv_used = summed("kv_blocks_used")
        faults = self.graph_faults()

        mtp_rank_stats = [
            stats.get("mtp", {})
            for stats in rank_stats
            if stats.get("mtp", {}).get("enabled", False)
        ]
        mtp_distribution: Counter[int] = Counter()
        for stats in mtp_rank_stats:
            mtp_distribution.update(
                {
                    int(accepted): int(steps)
                    for accepted, steps in stats.get("distribution", {}).items()
                }
            )
        mtp_draft = sum(
            int(stats.get("total_draft_tokens", 0)) for stats in mtp_rank_stats
        )
        mtp_accepted = sum(
            int(stats.get("total_accepted_tokens", 0)) for stats in mtp_rank_stats
        )
        mtp_steps = sum(mtp_distribution.values())

        cache_rank_stats = [
            stats.get("cache", {})
            for stats in rank_stats
            if stats.get("cache", {}).get("enabled", False)
        ]
        cache_keys = (
            "requests",
            "cached_tokens",
            "compressed_tokens",
            "wanted_tokens",
            "full_tokens",
            "checkpoints_kept",
            "checkpoints_dropped",
            "checkpoints_evicted",
            "checkpoints_orphaned",
            "checkpoints_demoted",
            "demands_recorded",
            "demands_declined_no_room",
            "demands_dropped_at_grid_hit",
            "chunks_cut_for_demand",
            "chunks_cut_for_end",
        )
        cache_totals = {
            key: sum(int(stats.get(key, 0)) for stats in cache_rank_stats)
            for key in cache_keys
        }
        # Keep the admitted supplemental reuse population aligned with the HBM
        # and input counters. Missing older snapshots are not a zero tier hit.
        if all("offload_tokens" in stats for stats in cache_rank_stats):
            cache_totals["offload_tokens"] = sum(
                int(stats["offload_tokens"]) for stats in cache_rank_stats
            )
        # NOTE: `full`, while `get_cache_statistics` divides by `reusable`, so
        # this endpoint reads lower for the same engine — `full` counts the
        # trailing block no cache is offered, and that fixed size weighs more
        # on shorter prompts. Pre-existing; don't compare the two endpoints.
        cache_full = cache_totals["full_tokens"]
        offload_rank_stats = [
            stats.get("offload", {}) for stats in rank_stats if stats.get("offload")
        ]
        offload_keys = (
            "load_requests",
            "loaded_tokens",
            "load_failures",
            "save_requests",
            "saved_tokens",
            "loads_pending",
            "saves_pending",
            # Why a waiting request is not costing a tier lookup per step, and
            # whether its one external-tier attempt was already spent. Both are
            # what an operator reads when the engine looks stalled with the
            # GPUs idle; see `OffloadSchedulerMixin._init_tier_hit_memo`.
            "lookups_skipped_by_memo",
            "suppressed_load_retries",
        )
        offload_totals = {
            key: sum(int(stats.get(key, 0)) for stats in offload_rank_stats)
            for key in offload_keys
        }

        return {
            "enabled": bool(rank_stats),
            "requests_running": summed_queues("requests_running"),
            "requests_waiting": summed_queues("requests_waiting"),
            "requests_parked_kv_load": summed("requests_parked_kv_load"),
            "requests_partial_prefill": summed("requests_partial_prefill"),
            "requests_finished": summed("requests_finished"),
            "prompt_tokens": summed("prompt_tokens"),
            "generation_tokens": summed("generation_tokens"),
            "preemptions": summed("preemptions"),
            "requests_deferred_free": summed("requests_deferred_free"),
            "kv_blocks_deferred_free": summed("kv_blocks_deferred_free"),
            "kv_blocks_used": kv_used,
            "kv_blocks_free": summed("kv_blocks_free"),
            "kv_blocks_total": kv_total,
            "kv_blocks_indexed": summed("kv_blocks_indexed"),
            "graphs_degraded_engines": sum(f in ("failed", "blocked") for f in faults),
            "kv_cache_usage_ratio": kv_used / kv_total if kv_total else 0.0,
            "scheduler_metrics": [
                {
                    "dp_rank": rank,
                    "engine_role": stats.get("role") or "default",
                    **stats["scheduler_metrics"],
                    "kv_blocks": (
                        {
                            "used": stats["kv_blocks_used"],
                            "evictable": stats["kv_blocks_evictable"],
                            "vacant": stats["kv_blocks_vacant"],
                            "total": stats["kv_blocks_total"],
                        }
                        if "kv_blocks_total" in stats
                        else {}
                    ),
                }
                for rank, stats in latest_metrics.items()
                if stats.get("enabled") and "scheduler_metrics" in stats
            ],
            "mtp": {
                "enabled": bool(mtp_rank_stats),
                "total_draft_tokens": mtp_draft,
                "total_accepted_tokens": mtp_accepted,
                "acceptance_rate": mtp_accepted / mtp_draft if mtp_draft else 0.0,
                "average_tokens_per_forward": (
                    1 + mtp_accepted / mtp_steps if mtp_steps else 0.0
                ),
                "distribution": dict(sorted(mtp_distribution.items())),
            },
            "cache": {
                "enabled": bool(cache_rank_stats),
                **cache_totals,
                "hit": (
                    cache_totals["cached_tokens"] / cache_full if cache_full else 0.0
                ),
                "compressed_hit": (
                    cache_totals["compressed_tokens"] / cache_full
                    if cache_full
                    else 0.0
                ),
                "lost_to_checkpoint": (
                    (cache_totals["wanted_tokens"] - cache_totals["cached_tokens"])
                    / cache_full
                    if cache_full
                    else 0.0
                ),
                "lost_unrecoverable": (
                    (cache_totals["compressed_tokens"] - cache_totals["wanted_tokens"])
                    / cache_full
                    if cache_full
                    else 0.0
                ),
            },
            "offload": offload_totals,
            "dp_router": self.core_mgr.get_dp_router_statistics(),
        }


def serves_greedy_ids(params: SamplingParams) -> bool:
    """Whether a request can take `ATOM_DP_LM_HEAD_MODE=argmax`'s greedy ids:
    greedy (`is_greedy`), no logprobs, no structured output or required
    channel."""
    return (
        is_greedy(params.temperature)
        and not params.logprobs
        and not is_structured(params)
        and params.required_channel is None
    )


class InputOutputProcessor:
    # Class default: a processor built without `__init__` ships nothing.
    prefix_hash_block_size = 0
    token_prefix_chains: TokenPrefixChains | None = None

    def __init__(self, config, tokenizer, block_size):
        self.config = config
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.structured_admission = None
        self.requests = {}
        # The one channel `tool_choice="required"` holds this engine's requests
        # to (`_engine_channel`): as the server's format named it, and as built
        # from that once with every id this engine stops on held back.
        self._format_channel: RequiredChannel | None = None
        self._required_channel: RequiredChannel | None = None
        self.segment_tokenizer = SegmentTokenizer.maybe_create(
            tokenizer, envs.ATOM_TOKENIZE_CACHE_MB << 20
        )
        # `has_per_req_cache` flags model architectures that need a
        # per-request stateful buffer outside the paged KV pool. Sequences
        # constructed for these models trigger BlockManager to reserve a
        # per-req cache slot. Currently: GDN-based models (Qwen3-Next /
        # Qwen3.5). Future stateful models (DeepseekV4, etc.) extend the set.
        self._external_to_internal: dict[str, int] = {}
        self._internal_to_external: dict[int, str] = {}
        self.has_per_req_cache = False
        self.num_speculative_tokens = 0
        if (
            hasattr(self.config, "speculative_config")
            and self.config.speculative_config is not None
        ):
            self.num_speculative_tokens = (
                self.config.speculative_config.num_speculative_tokens
            )
        if holds_per_request_state(self.config):
            self.has_per_req_cache = True
        # `BlockManager.hash_block_size`, for shipping the prompt hash chain;
        # 0 = no prefix cache. The engine rehashes on a mismatch.
        self.prefix_hash_block_size = 0
        self._reuse_block_hashes = envs.ATOM_TOKENIZE_CACHE_BLOCK_HASHES
        if getattr(config, "enable_prefix_caching", False):
            self.prefix_hash_block_size = hash_block_size_for(
                block_size, config.decode_context_parallel_size
            )
            self.token_prefix_chains = TokenPrefixChains(
                envs.ATOM_TOKENIZE_CACHE_MB << 20,
                self.prefix_hash_block_size,
                self._reuse_block_hashes,
            )

    def preprocess(
        self,
        prompt_or_tokens: str | list[int] | PrefixEncoding,
        sampling_params: SamplingParams,
        stream_callback=None,
        kv_transfer_params=None,
        multimodal_data=None,
        request_id: str | None = None,
        data_parallel_rank: int | None = None,
        dp_session_id: str | None = None,
        dp_parent_session_id: str | None = None,
        stop_token_sequences: list[list[int]] | None = None,
        seq_id: int | None = None,
    ):
        """responsible for:
        1) Tokenize
        2) Create Sequence object

        Single-sequence entry point. Rejects ``sampling_params.n > 1`` so that
        callers which expect exactly one ``Sequence`` back cannot silently
        drop the other siblings. Use :meth:`preprocess_fanout` for n > 1.
        ``seq_id`` is the sequence's id when the caller assigns it.
        """
        if getattr(sampling_params, "n", 1) > 1:
            raise ValueError(
                "preprocess() returns a single Sequence; for SamplingParams.n > 1 "
                "call preprocess_fanout() and manage the returned list."
            )
        seqs = self.preprocess_fanout(
            prompt_or_tokens,
            sampling_params,
            stream_callback=stream_callback,
            kv_transfer_params=kv_transfer_params,
            multimodal_data=multimodal_data,
            parent_request_id=request_id,
            data_parallel_rank=data_parallel_rank,
            dp_session_id=dp_session_id,
            dp_parent_session_id=dp_parent_session_id,
            stop_token_sequences=stop_token_sequences,
            seq_ids=None if seq_id is None else [seq_id],
        )
        return seqs[0]

    def _engine_channel(self, channel: RequiredChannel) -> RequiredChannel:
        """The channel a required request is held to on this engine.

        Hold its opening against every single id this engine ends a sequence
        on (`Scheduler.postprocess` stops on EOS and on `stop_token_ids`), not
        just the ones the tool-call format named. The third way a sequence
        ends, the request's own `stop` strings, is left to end it: the client
        asked for that stop, and a multi-token match is not one logits row's
        mask.

        Built once, from the first required request, and shared by every
        later one. A request naming a different channel is refused here, at
        admission, where it fails alone; the engine loop batches every
        request together and holds one channel.
        """
        if self._required_channel is None:
            held = channel.ending_on(self.config.end_token_ids)
            self._format_channel, self._required_channel = channel, held
        elif channel != self._format_channel and channel != self._required_channel:
            raise ValueError(
                'this engine already holds tool_choice="required" requests to '
                "another channel; a server resolves one tool-call format"
            )
        return self._required_channel

    def encode_prompt(
        self, prompt: str, *, multimodal: bool = False
    ) -> PrefixEncoding | list[int]:
        """Tokenize ``prompt`` the way ``preprocess`` does (segment cache and,
        when enabled, the prompt's block-hash chain). ``preprocess`` takes the
        result in place of the text without tokenizing again."""
        segment_tokenizer = getattr(self, "segment_tokenizer", None)
        if segment_tokenizer is None:
            return self.tokenizer.encode(prompt)
        if (
            getattr(self, "_reuse_block_hashes", False)
            and self.prefix_hash_block_size
            and envs.ATOM_FRONTEND_PREFIX_HASH
            and not multimodal
        ):
            return segment_tokenizer.encode_with_prefix(
                prompt, self.prefix_hash_block_size
            )
        return segment_tokenizer.encode(prompt)

    def preprocess_fanout(
        self,
        prompt_or_tokens: str | list[int] | PrefixEncoding,
        sampling_params: SamplingParams,
        stream_callback=None,
        stream_callbacks: list | None = None,
        kv_transfer_params=None,
        multimodal_data=None,
        parent_request_id: str | None = None,
        data_parallel_rank: int | None = None,
        dp_session_id: str | None = None,
        dp_parent_session_id: str | None = None,
        stop_token_sequences: list[list[int]] | None = None,
        seq_ids: list[int] | None = None,
    ) -> list[Sequence]:
        """Tokenize once and materialize ``sampling_params.n`` Sequences.

        Returns a list of length ``n``. For ``n == 1`` this is functionally
        equivalent to the legacy single-sequence path. For ``n > 1``:

        * The prompt is tokenized a single time and the token list is copied
          into each sibling (``Sequence`` copies internally, so mutations stay
          isolated).
        * Every sibling is marked ``needs_independent_noise=True`` so the
          sampler generates fresh per-row noise instead of reusing the cached
          shared exponential tensor. Without this, siblings with identical
          logits would emit identical tokens.
        * Per-sibling ``stream_callbacks`` can be supplied to route streaming
          deltas to independent queues (one per choice index). Falls back to
          the scalar ``stream_callback`` for every sibling.
        * ``seq_ids``, when given, are the siblings' ids, one each.
        """
        sampling_params.validate_logprob_options(
            self.config,
            kv_transfer=kv_transfer_params,
            multimodal=multimodal_data is not None,
        )
        greedy_only = envs.ATOM_DP_LM_HEAD_MODE == "argmax"
        if greedy_only and not serves_greedy_ids(sampling_params):
            raise ValueError(
                "ATOM_DP_LM_HEAD_MODE=argmax serves greedy requests only: "
                "temperature 0, no logprobs, structured output or required tool"
            )
        if is_structured(sampling_params):
            if sampling_params.required_channel is not None:
                raise ValueError(
                    "A request cannot carry both a structured-output grammar "
                    "(json_schema or structured_tool_format) and a required_channel"
                )
            if self.structured_admission is None:
                raise ValueError("Structured output requires engine admission")
            checked = sampling_params  # stop ids, given for stop strings, count as them
            if any(stop_token_sequences or ()):
                stops = [str(ids) for ids in stop_token_sequences]
                checked = replace(sampling_params, stop_strings=stops)
            self.structured_admission(
                checked, kv_transfer_params, multimodal_data is not None
            )
        # A decode leg whose prefill kept the media (`Sequence`'s own test).
        media_on_prefill = (
            kv_transfer_params is not None
            and multimodal_data is None
            and leaves_media_on_prefill(kv_transfer_params)
        )
        if media_on_prefill and self.config.enable_rapidserve:
            # RapidServe prefills every request on this GPU, with no media.
            raise ValueError(
                "RapidServe cannot serve an image decode leg whose prefill "
                "kept the image"
            )
        request_validator = getattr(self.config.hf_config, "validate_request", None)
        if request_validator is not None:
            request_validator(
                num_draft_tokens=self.num_speculative_tokens,
                multimodal_data=multimodal_data,
                media_on_prefill_instance=media_on_prefill,
                enable_dp_attention=self.config.enable_dp_attention,
            )
        n = max(1, int(getattr(sampling_params, "n", 1)))
        token_prompt = multimodal_data is None and not isinstance(
            prompt_or_tokens, (str, PrefixEncoding)
        )

        if isinstance(prompt_or_tokens, str):
            prompt_or_tokens = self.encode_prompt(
                prompt_or_tokens, multimodal=multimodal_data is not None
            )
        if isinstance(prompt_or_tokens, PrefixEncoding):
            prefix_encoding = prompt_or_tokens
            tokens = prefix_encoding.token_ids
        else:
            prefix_encoding = None
            tokens = prompt_or_tokens
        # Checked on the tokens, not the text: "" encodes to [BOS] on Llama-3,
        # which runs, and to nothing on Qwen3 or gpt-oss.
        if len(tokens) == 0:
            raise ValueError("The decoder prompt cannot be empty")
        if media_on_prefill:
            # An image prompt's positions never run past its text's, so the
            # delta its prefill hands over is at most 0; decode positions then
            # stay in [1, max_model_len).
            delta = kv_transfer_params.get("mrope_position_delta", 0)
            if not 1 - len(tokens) <= delta <= 0:
                raise ValueError(
                    "kv_transfer_params['mrope_position_delta'] must be in "
                    f"[{1 - len(tokens)}, 0] for a {len(tokens)}-token prompt"
                )
        mrope_positions = None
        mrope_position_delta = 0
        if multimodal_data is not None:
            mrope_positions, mrope_position_delta = get_mrope_input_positions(
                self.config,
                tokens,
                multimodal_data,
            )

        if stop_token_sequences is None:  # not given as ids: encode the stop strings
            stops = sampling_params.stop_strings or []
            stops = [stops] if isinstance(stops, str) else stops
            stop_token_sequences = [
                self.tokenizer.encode(stop, add_special_tokens=False) for stop in stops
            ]
        # An empty sequence would match at once, ending the request at its first token.
        stop_token_sequences = [s for s in stop_token_sequences if len(s)]

        if sampling_params.required_channel is not None:
            sampling_params = replace(
                sampling_params,
                required_channel=self._engine_channel(sampling_params.required_channel),
            )
        # forced acceptance (``--spec-decode-acceptance-length``) decides each
        # draft by its configured rates: every row is a greedy pick, whatever
        # the request's sampling, unless the draft samples
        # (`SpeculativeConfig.synthetic_forces_greedy`)
        spec = getattr(self.config, "speculative_config", None)
        if spec is not None and spec.synthetic_forces_greedy():
            sampling_params = replace(
                sampling_params, temperature=0.0, top_k=-1, top_p=1.0
            )

        if stream_callbacks is not None and len(stream_callbacks) != n:
            raise ValueError(
                f"stream_callbacks length {len(stream_callbacks)} does not match n={n}"
            )
        if seq_ids is not None and len(seq_ids) != n:
            raise ValueError(f"seq_ids length {len(seq_ids)} does not match n={n}")

        seqs: list[Sequence] = []
        for i in range(n):
            cb = (
                stream_callbacks[i] if stream_callbacks is not None else stream_callback
            )
            seq = Sequence(
                tokens,
                self.block_size,
                sampling_params,
                stop_token_sequences,
                stream_callback=cb,
                id=None if seq_ids is None else seq_ids[i],
                num_draft_tokens=self.num_speculative_tokens,
                has_per_req_cache=self.has_per_req_cache,
                kv_transfer_params=kv_transfer_params,
                multimodal_data=multimodal_data,
                mrope_positions=mrope_positions,
                mrope_position_delta=mrope_position_delta,
                needs_independent_noise=(n > 1),
                parent_request_id=parent_request_id,
                sibling_index=i,
                request_id=parent_request_id if n == 1 else None,
                data_parallel_rank=data_parallel_rank,
                dp_session_id=dp_session_id,
                dp_parent_session_id=dp_parent_session_id,
            )
            seq.arrive_time = time.time()
            seqs.append(seq)

        for seq in seqs:
            self.requests[seq.id] = seq
            if seq.external_request_id is not None:
                self._external_to_internal[seq.external_request_id] = seq.id
                self._internal_to_external[seq.id] = seq.external_request_id

        # Runs in an executor or submit thread, not the event loop. Siblings
        # share a prompt and seed, so one chain serves them all.
        if self.prefix_hash_block_size:
            block_hashes = (
                None if prefix_encoding is None else prefix_encoding.block_hashes
            )
            chains = self.token_prefix_chains
            if (
                token_prompt
                and chains is not None
                and chains.enabled
                and envs.ATOM_FRONTEND_PREFIX_HASH
            ):
                block_hashes = chains.block_hashes(seqs[0].token_ids)
            ship_prompt_hash_chain(
                seqs[0], self.prefix_hash_block_size, block_hashes=block_hashes
            )
            for seq in seqs[1:]:
                seq.prompt_hash_chain = seqs[0].prompt_hash_chain

        if n == 1:
            logger.info(
                f"Request {seqs[0].id} arrived, input tokens: {len(tokens)}, "
                f"pending requests: {len(self.requests)}"
            )
        else:
            logger.info(
                f"Request {parent_request_id or seqs[0].id} fanned out into "
                f"{n} siblings ({seqs[0].id}..{seqs[-1].id}), "
                f"input tokens: {len(tokens)}, "
                f"pending requests: {len(self.requests)}"
            )
        return seqs

    def postprocess(self, reqs: list[Sequence]):
        """responsible for:
        1) Compute stats for logging
        2) Detokenize"""
        outputs = {}
        for req in reqs:
            self.requests.pop(req.id)
            external_request_id = self._internal_to_external.pop(req.id, None)
            if external_request_id is not None:
                self._external_to_internal.pop(external_request_id, None)
            output_str = self.tokenizer.decode(req.completion_token_ids)
            req.leave_time = time.time()

            # Calculate TTFT (Time To First Token) and TPOT (Time Per Output Token)
            ttft = 0.0
            tpot = 0.0
            if req.first_token_time > 0:
                ttft = req.first_token_time - req.arrive_time
                # Calculate TPOT only if there are multiple output tokens
                if req.num_completion_tokens > 1:
                    tpot = (req.leave_time - req.first_token_time) / (
                        req.num_completion_tokens - 1
                    )

            logger.info(
                f"Request {req.id} finished with reason {req.leave_reason}. "
                f"Input tokens: {req.num_prompt_tokens}, output tokens: {req.num_completion_tokens}, "
                f"latency: {req.leave_time - req.arrive_time:.2f}s, "
                f"TTFT: {ttft:.3f}s, TPOT: {tpot:.3f}s"
            )
            outputs[req.id] = {
                "text": output_str,
                # `list`, not the `array("i")` slice: this is what `generate()`
                # hands a caller, and the storage type is ours to change.
                "token_ids": list(req.completion_token_ids),
                # `list` for the same reason as `token_ids` above.
                "logprobs": list(req.logprobs) if req.return_logprobs else None,
                "latency": req.leave_time - req.arrive_time,
                "finish_reason": req.leave_reason,
                "num_tokens_input": req.num_prompt_tokens,
                "num_tokens_output": req.num_completion_tokens,
                "ttft": ttft,  # Time to first token in seconds
                "tpot": tpot,  # Time per output token in seconds
            }
        return outputs

    def has_pending_requests(self):
        return len(self.requests) > 0
