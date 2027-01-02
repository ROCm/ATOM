# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Attach per-pass EP load snapshots to a runner's torch profiler windows."""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from torch.profiler import record_function

from atom.model_ops.ep_load_format import (
    END,
    FORMAT_VERSION,
    MAP,
    STEP,
    STOP,
    forward_label,
    record_dtype,
)
from atom.model_ops.expert_load_stats import OWN_LAUNCH_LAYERS, ExpertLoadStats
from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
from atom.models.utils import extract_layer_index

try:
    import triton
except ImportError:
    triton = None

logger = logging.getLogger("atom")


class EPLoadUnsupported(ValueError):
    """The runner cannot provide complete and unambiguous target counts."""


class NoEPLayers(EPLoadUnsupported):
    """No EP layer on the target model."""


def _check_runner(runner, mono_decode_installed):
    config = runner.config
    if config.enable_rapidserve:
        raise EPLoadUnsupported("RapidServe replaces the runner forward")
    if config.enable_tbo or config.enable_tbo_decode:
        raise EPLoadUnsupported("TBO may visit a layer twice per step")
    if mono_decode_installed:
        raise EPLoadUnsupported("installed mono-decode wrapper bypasses MoE routing")
    if getattr(runner, "_step_override", None) is not None:
        raise EPLoadUnsupported("StepOverride can bypass the target MoE forward")
    if config.pipeline_parallel_size != 1:
        raise EPLoadUnsupported("pipeline parallelism splits the target layers")
    if config.prefill_context_parallel_size != 1:
        raise EPLoadUnsupported(
            "PCP splits rows and its worker directories need not match EP ranks"
        )
    if config.sequence_parallel_size != 1:
        raise EPLoadUnsupported("Ulysses SP may bypass the expert pass")
    if config.enable_dwdp:
        raise EPLoadUnsupported("DWDP engines do not step together")
    if config.fake_eplb:
        raise EPLoadUnsupported("fake EPLB replaces the router logits")
    if config.parallel_config.data_parallel_size > 1 and not config.enable_dp_attention:
        raise EPLoadUnsupported("independent DP engines do not form one EP group")
    # At this point data_parallel_rank is the worker's rank, even on one node.
    # is_multinode_dp instead expects the node's first rank before expansion.
    parallel = config.parallel_config
    if parallel.data_parallel_size_local != parallel.data_parallel_size:
        raise EPLoadUnsupported("multi-node DP uses node-local profiler directories")
    if config.is_multinode_tp:
        raise EPLoadUnsupported("multi-node TP is not supported")


def _target_layers(model):
    """A model-level router (Muse) owns its inner FusedMoE's recording point."""
    modules = list(model.modules())
    # FusedMoE is a lazy plugin wrapper, so isinstance does not find the built
    # layers. Identify them by the layout they use to interpret dispatch IDs.
    # Muse routes before it expands top-k into top-1 expert rows.
    outer = {}
    for module in modules:
        if hasattr(module, "experts") and (
            hasattr(module, "use_native_slots") or hasattr(module, "ep_load")
        ):
            key = id(module.experts)
            if key in outer:
                raise EPLoadUnsupported("multiple routers share an expert layer")
            outer[key] = module
    layers = {}
    for experts in modules:
        if not hasattr(experts, "expert_layout"):
            continue
        module = outer.pop(id(experts), experts)
        if not experts.use_ep:
            continue
        index = experts.layer_id
        if index is None:
            index = extract_layer_index(experts.prefix)
        if type(index) is not int or index < 0:
            raise EPLoadUnsupported("missing EP layer index")
        if index in layers:
            raise EPLoadUnsupported(f"duplicate EP layer {index}")
        # Same condition as MuseSparkMoE.forward: route_fused has no top-k
        # available before the expert work on a decode step.
        if (
            module is not experts
            and not module.use_native_slots
            and module.k1
            and module.prep_experts
            and module.use_k2_route
            and module.gate.g1_w2 is not None
        ):
            raise EPLoadUnsupported(f"Muse route_fused bypasses layer {index}'s router")
        if getattr(experts, "sp_mega_moe", None) is not None:
            raise EPLoadUnsupported(f"SP MegaMoE bypasses layer {index}'s expert pass")
        layers[index] = module
    if outer:
        raise EPLoadUnsupported("missing inner expert layer for a model router")
    decoder = None
    for module in modules:
        if hasattr(module, "_sp_cfg_reason"):
            # sp_ready caches its answer. Only read the state left by build_all.
            if not getattr(module, "_sp_built", False):
                raise EPLoadUnsupported("Muse row-sharded prefill is undecided")
            if getattr(module, "_sp_ready", None) is not False:
                raise EPLoadUnsupported("Muse row-sharded prefill bypasses the router")
        if getattr(module, "replay", False) is True:
            if (
                decoder is not None
                or not callable(
                    getattr(getattr(module, "decoder", None), "expert_load_rows", None)
                )
                or module.decoder_start > module.last_layer
            ):
                raise EPLoadUnsupported("ambiguous decoder replay boundaries")
            decoder = module
    return dict(sorted(layers.items())), decoder


def _static_mapping(module, experts):
    layout = experts.expert_layout
    if layout.num_redundant or layout.shared_is_routed:
        raise EPLoadUnsupported("missing live placement for a dynamic expert map")
    width = layout.routed_physical_per_rank
    start = experts.ep_rank * width
    expected = [-1] * layout.num_routed
    expected[start : start + width] = range(width)
    if width <= 0 or experts.expert_map[: layout.num_routed].tolist() != expected:
        raise EPLoadUnsupported("unexpected EP expert map")
    if layout.uses_dispatch_remap:
        # Each rank's routed range is followed by its pinned shared slots.
        shared = list(
            range(
                layout.num_routed, layout.num_routed + layout.num_fused_shared_experts
            )
        )
        return [
            logical
            for start in range(0, layout.num_routed, width)
            for logical in (*range(start, start + width), *shared)
        ]
    # Muse permutes router rows along with the weights, leaving expert_map
    # contiguous. Check the inverse permutation against the loader's lookup.
    permutation = getattr(getattr(module, "gate", None), "place_perm", None)
    mapping = list(range(layout.num_routed))
    if permutation is not None:
        if sorted(permutation) != mapping:
            raise EPLoadUnsupported("invalid static expert permutation")
        mapping = np.argsort(permutation).tolist()
    if module is not experts:
        local = sorted(
            (slot, expert)
            for expert in range(layout.num_routed)
            if (slot := experts._map_global_expert_id_to_local_expert_id(expert)) >= 0
        )
        if local != list(enumerate(mapping[start : start + width])):
            raise EPLoadUnsupported("static placement disagrees with expert lookup")
    return mapping


def _before_apply(apply, record):
    # _run_experts passes the physical IDs here on both placement paths.
    # Bind only on a profiled instance so the normal path has no hook check.
    @wraps(apply)
    def counted(*args, **kwargs):
        record(kwargs["topk_ids"])
        return apply(*args, **kwargs)

    return counted


def _after_route(route, record):
    @wraps(route)
    def counted(x):
        scores, ids = route(x)
        record(ids)
        return scores, ids

    return counted


def _write_all(file, data):
    written = file.write(data)
    if written != len(data):
        # A best-effort STOP must be on a record boundary. The file is
        # unbuffered and only this writer advances it.
        if written:
            file.seek(-written, 1)
        raise OSError("short EP load write")


def _slot(stats):
    host = torch.empty_like(stats.counts, device="cpu", pin_memory=True)
    return host, torch.cuda.Event(), None


class EPLoadDump:
    """Two bounded snapshots per rank. One writer serializes counts and map changes."""

    def __init__(self, model, config, manager=None):
        self.active = False
        self.file = self.writer = self.error = self._write_error = None
        self._copy_unconfirmed = False
        self.forward_id = self.map_version = 0
        layers, replay_model = _target_layers(model)
        if not layers:
            raise NoEPLayers("the model has no EP MoE layers")
        if triton is None:
            raise EPLoadUnsupported("Triton is unavailable")
        if config.eplb_enable != (manager is not None):
            raise EPLoadUnsupported("EPLB runtime and configuration disagree")
        if manager is not None and manager.use_async:
            # The schedule polls worker readiness between passes. Profiling
            # can change which pass sees a completed transfer.
            raise EPLoadUnsupported("asynchronous EPLB commits depend on timing")
        placement = manager.target if manager is not None else None
        placed = placement.layers if placement is not None else {}
        unplaced = []
        if manager is not None:
            if not placed or not placed.keys() <= layers.keys():
                raise EPLoadUnsupported("missing or unknown EPLB target layers")
            # A decoder outside the placement may have a different slot count.
            # Only real checkpoint rows of the fused table can be exported.
            unplaced = sorted(layers.keys() - placed.keys())
            layers = {i: layer for i, layer in layers.items() if i in placed}
        self.mapping = placement.meta.physical_to_logical_map if placement else None
        self.placed_ids = set(placed)
        if placement:
            self.stats = placement.monitor.stats
            if self.stats is None or self.stats.counts.shape != self.mapping.shape:
                raise EPLoadUnsupported("missing or inconsistent EPLB pass table")
        first = next(iter(layers.values()))
        first = getattr(first, "experts", first)
        dp_size = config.parallel_config.data_parallel_size
        tp_size = config.tensor_parallel_size
        if (
            first.ep_size != dp_size * tp_size
            or first.ep_size < 2
            or not 0 <= first.ep_rank < first.ep_size
            or first.dp_size != dp_size
            or first.dp_rank != config.parallel_config.data_parallel_rank
            or (dp_size > 1 and (tp_size != 1 or first.ep_rank != first.dp_rank))
        ):
            raise EPLoadUnsupported("need TP-only EP or native DP attention with TP=1")
        metadata = []
        methods = set()
        for index, module in layers.items():
            experts = getattr(module, "experts", module)
            parallel = experts.moe_parallel_config
            layout = experts.expert_layout
            if parallel.dp_logical_ratio != 1:
                raise EPLoadUnsupported("simulated DP repeats gathered rows")
            if (
                parallel.pcp_merge
                or experts.ep_size != first.ep_size
                or experts.ep_rank != first.ep_rank
                or experts.dp_size != dp_size
                or experts.dp_rank != first.dp_rank
                or not 0 < module.top_k <= layout.num_routed
                or layout.physical_per_rank * first.ep_size != layout.num_physical
            ):
                raise EPLoadUnsupported(f"inconsistent EP layout at layer {index}")
            if experts in OWN_LAUNCH_LAYERS:
                raise EPLoadUnsupported(f"an extension's launch runs layer {index}")
            local = dp_size > 1 and not experts.gathers_dp_rows
            if local and not parallel.use_all2all_kernels:
                raise EPLoadUnsupported(f"unknown dispatch at layer {index}")
            if not local and layout.num_redundant:
                raise EPLoadUnsupported(
                    "replicated rows may select different local replicas"
                )
            if id(experts.quant_method) in methods:
                raise EPLoadUnsupported("multiple EP layers share an expert method")
            methods.add(id(experts.quant_method))
            if (
                getattr(module, "ep_load", None) is not None
                or getattr(experts, "ep_load", None) is not None
            ):
                raise EPLoadUnsupported(f"record hook already bound at layer {index}")
            if placement:
                if (
                    placed[index] is not experts
                    or module is not experts
                    or index >= self.stats.counts.shape[0]
                    or layout.num_physical != self.stats.counts.shape[1]
                    or layout.num_logical != placement.meta.num_logical_experts
                ):
                    raise EPLoadUnsupported(
                        f"unrecognized EPLB record at layer {index}"
                    )
                mapping = None
            else:
                mapping = _static_mapping(module, experts)
            stage = "full"
            if replay_model is not None and index >= replay_model.decoder_start:
                stage = "last" if index == replay_model.last_layer else "tail"
            metadata.append(
                {
                    "layer_id": index,
                    "top_k": module.top_k,
                    "row_scope": "local" if local else "replicated",
                    "stage": stage,
                    "placed": index in placed,
                    "num_routed": layout.num_routed,
                    "num_physical": layout.num_physical,
                    "physical_per_rank": layout.physical_per_rank,
                    "shared_mode": layout.mode.name,
                    "num_shared": layout.num_fused_shared_experts,
                    "physical_to_logical": mapping,
                }
            )
        self.pass_rows = (
            replay_model.decoder.expert_load_rows
            if replay_model is not None
            and any(layer["stage"] != "full" for layer in metadata)
            else None
        )
        width = max(layer["num_physical"] for layer in metadata)
        self.header = {
            "format_version": FORMAT_VERSION,
            "ep_rank": first.ep_rank,
            "ep_size": first.ep_size,
            "dp_rank": first.dp_rank,
            "dp_size": dp_size,
            "tp_rank": first.ep_rank % tp_size,
            "tp_size": tp_size,
            "num_layers": len(layers),
            "unplaced_layer_ids": unplaced,
            "num_physical": width,
            "layers": metadata,
        }
        if not placement:
            self.stats = ExpertLoadStats(len(layers), width, first.expert_map.device)
        # Only EPLB's table can have holes from dense checkpoint layers.
        self.indices = list(layers) if placement else slice(None)
        self.slots = [_slot(self.stats) for _ in range(2)]
        self.record = np.zeros(1, dtype=record_dtype(self.header))
        # Bind only after all layers, metadata and buffers have been checked.
        if placement:
            manager.add_commit_listener(self._commit)
        else:
            self._bind_counters(layers, config.compilation_config.traced_files)

    def _bind_counters(self, layers, traced_files):
        hooks = []
        for row, module in enumerate(layers.values()):
            experts = getattr(module, "experts", module)
            layout = experts.expert_layout
            num_columns = module.top_k
            if layout.mode is SharedExpertMode.LOCAL_REPLICA:
                num_columns += layout.num_fused_shared_experts
            record = self.stats.bind_record(
                row, layout.num_physical, num_columns, experts.gathers_dp_rows
            )
            if module is experts:
                method = experts.quant_method
                hooks.append((method, "apply", _before_apply(method.apply, record)))
            else:
                hooks.append((module, "_route", _after_route(module._route, record)))
            hooks.append((module, "ep_load", record))
        for owner, name, hook in hooks:
            setattr(owner, name, hook)
        # Key the compiled graph on the installed hook. Dynamo hashes whole
        # source files, including config.py and the model's file, so keep them
        # unchanged and declare the hook here, even behind an opaque MoE op.
        traced_files.add(__file__)

    def start(self, directory):
        # A stopped window still owns its file and slots until stop_profile.
        if self.writer is not None or self.file is not None:
            return
        file = None
        try:
            self._finish_unconfirmed_copy()
            if self.mapping is not None:
                current = self.mapping.tolist()
                for layer in self.header["layers"]:
                    layer["physical_to_logical"] = current[layer["layer_id"]]
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            path = path / f"ep_load_{time.time_ns()}.bin"
            file = path.open("xb", buffering=0)
            _write_all(file, json.dumps(self.header).encode() + b"\n")
            self.writer = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="ep-load"
            )
            self.file = file
            self.error = self._write_error = None
            self.forward_id = self.map_version = self._submitted = 0
            self.stats.set_profiling(True)
            self.active = True
        except Exception as exc:
            logger.exception("EP expert-load dump could not start")
            if self.writer is not None:
                self.error = (self.forward_id, exc)
                self.close()
            elif file is not None:
                try:
                    file.close()
                    path.unlink()
                except OSError:
                    logger.exception("Failed to remove incomplete EP load header")

    def _finish_unconfirmed_copy(self):
        # Exceptional path only. An event that failed to record cannot fence
        # the issued D2H. Never reuse this window's buffers until it is safe.
        if self._copy_unconfirmed:
            torch.cuda.synchronize(self.stats.counts.device)
            self._copy_unconfirmed = False

    def _write(self, finished, host, kind, forward_id, version, data):
        try:
            try:
                finished.synchronize()
            except Exception:
                self._copy_unconfirmed = True
                raise
            # A producer overflow stops new records, but the accepted prefix
            # must drain in order. Only an earlier write error truncates it.
            if self._write_error is not None:
                return
            record = self.record[0]
            self.record.fill(0)
            record["kind"] = kind
            record["forward_id"] = forward_id
            record["map_version"] = version
            if kind == MAP:
                record["layer_id"] = data
                record["counts"][0] = host[0].numpy()
            else:
                for name, value in data.items():
                    record[name] = value
                record["counts"] = host.numpy()[self.indices]
            _write_all(self.file, self.record.tobytes())
        except Exception as exc:
            self._write_error = self._write_error or (forward_id, exc)
            # Do not issue device operations on the writer thread. The next
            # producer or close() restores the recording flag on its stream.
            self.active = False
            logger.debug(
                "EP load writer failed at forward %d", forward_id, exc_info=True
            )

    def _enqueue(self, kind, data):
        # One ordered queue for both record types. Never read a live CUDA map
        # from the writer: another commit may already have updated it in place.
        index = self._submitted % len(self.slots)
        host, finished, pending = self.slots[index]
        if self._write_error is not None:
            self._stop(*self._write_error)
            return
        if pending is not None and not pending.done():
            self._stop(self.forward_id, BufferError("both EP load slots are busy"))
            return
        try:
            if kind == MAP:
                host[0].copy_(self.mapping[data], non_blocking=True)
                self.map_version += 1
            else:
                host.copy_(self.stats.counts, non_blocking=True)
            finished.record()
            future = self.writer.submit(
                self._write,
                finished,
                host,
                kind,
                self.forward_id,
                self.map_version,
                data,
            )
        except Exception:
            self._copy_unconfirmed = True
            raise
        self.slots[index] = host, finished, future
        self._submitted += 1
        if kind == STEP:
            self.forward_id += 1

    def _commit(self, layer_id):
        if self.active and layer_id in self.placed_ids:
            try:
                self._enqueue(MAP, layer_id)
            except Exception as exc:
                self._stop(self.forward_id, exc)
                logger.debug("Failed to snapshot layer %d", layer_id, exc_info=True)

    def submit(self, step_id, batch, sync):
        if not self.active:
            if self._write_error is not None and self.error is None:
                self._stop(*self._write_error)
            return
        try:
            tokens = int(batch.total_tokens_num)
            tail, last, skipped = (
                self.pass_rows(tokens)
                if self.pass_rows is not None and sync.any_rank_has_prefill
                else (tokens, tokens, False)
            )
            self._enqueue(
                STEP,
                {
                    "step_id": step_id,
                    "tokens": tokens,
                    "prefill": int(batch.total_seqs_num_prefill),
                    "decode": int(batch.total_seqs_num_decode),
                    "dp_tokens": sync.scheduled_tokens_per_dp_rank.copy(),
                    "tail_tokens": tail,
                    "last_tokens": last,
                    "decoder_skipped": skipped,
                },
            )
        except Exception as exc:
            self._stop(self.forward_id, exc)
            logger.debug("Failed to snapshot step %d", step_id, exc_info=True)

    def _stop(self, forward_id, exc):
        # Called by the forward or a migration. Neither can wait for storage.
        self.active = False
        self.error = (forward_id, exc)
        self._cleanup(self.stats.set_profiling, False)

    def _cleanup(self, operation, *args):
        try:
            operation(*args)
        except Exception as exc:
            self.error = self.error or (self.forward_id, exc)
            logger.debug("EP load cleanup failed in %s", operation, exc_info=True)

    def close(self):
        if self.file is None and self.writer is None:
            return
        self.active = False
        self._cleanup(self.stats.set_profiling, False)
        if self.writer is not None:
            # shutdown waits for every accepted copy and write at stop/exit.
            self._cleanup(self.writer.shutdown)
        self._cleanup(self._finish_unconfirmed_copy)
        # An accepted record may have failed before a later overflow.
        self.error = self._write_error or self.error
        if self.file is not None:
            self.record.fill(0)
            for kind in (END, STOP):
                if kind == END and self.error:
                    continue
                self.record["kind"] = kind
                self.record["forward_id"] = (
                    self.error[0] if self.error else self.forward_id
                )
                try:
                    _write_all(self.file, self.record.tobytes())
                    break
                except (OSError, ValueError) as exc:
                    self.error = self.error or (self.forward_id, exc)
            self._cleanup(self.file.close)
        self.file = self.writer = None
        self.slots = [(host, event, None) for host, event, _ in self.slots]
        if self.error is not None:
            logger.error("EP expert-load dump stopped at forward %d: %r", *self.error)


def _recording_run_model(runner, dump):
    run_model = runner.run_model

    @wraps(run_model)
    def wrapper(input_ids, batch=None):
        if batch is None or batch.is_dummy_run:
            return run_model(input_ids, batch)
        if dump.active:
            label = forward_label(
                batch.total_tokens_num,
                batch.total_seqs_num_prefill,
                batch.total_seqs_num_decode,
                dump.stats.step_id,
            )
            with record_function(label):
                dump.stats.on_forward_start()
                result = run_model(input_ids, batch)
        else:
            result = run_model(input_ids, batch)
        dump.stats.on_forward_end(batch, runner.step_dp_sync, dump.submit)
        return result

    return wrapper


def attach_ep_load(runner, manager=None, *, mono_decode_installed=False):
    """Attach target-only snapshots before capture, after EPLB initialized."""
    if runner.config.torch_profiler_dir is None:
        return
    try:
        _check_runner(runner, mono_decode_installed)
        dump = EPLoadDump(runner.model, runner.config, manager)
    except NoEPLayers as exc:
        logger.info("EP expert-load dump off: %s", exc)
        return
    except EPLoadUnsupported as exc:
        logger.warning("EP expert-load dump off: %s", exc)
        return
    except Exception:
        logger.exception("EP expert-load dump off: unable to initialize recording")
        return
    runner.ep_load_dump = dump
    runner.run_model = _recording_run_model(runner, dump)
    logger.info(
        "EP expert-load dump on: EP rank %d, %d recorded layers (%d placed by EPLB); "
        "unplaced layer IDs: %s",
        dump.header["ep_rank"],
        dump.header["num_layers"],
        len(dump.placed_ids),
        dump.header["unplaced_layer_ids"],
    )
