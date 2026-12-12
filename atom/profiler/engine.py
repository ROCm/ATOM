# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""EngineCore profiling: a CPU-only session whose spans exist only while it runs.

Each traced method is wrapped on its instance at start and restored at stop, so
the engine code carries no markers and nothing runs per call outside a capture.
A span is named ``ATOM::engine/<path>.<method>``, ``<path>`` being where the
object hangs off the engine; ``call_func`` adds the RPC name.
"""

from functools import partial, wraps
from pathlib import Path

from torch import profiler

from .session import ProfilerSession

ENGINE_PREFIX = "ATOM::engine/"

# Objects reached from the engine, and the methods traced on each class.
ENGINE_OBJECTS = (
    "",
    "utility_handler",
    "scheduler",
    "scheduler.metrics",
    "scheduler.block_manager",
    "runner_mgr",
    "runner_mgr.outputs_queue",
)
TRACED_METHODS = {
    "EngineCore": (
        "pull_and_process_input_queue",
        "_report_prefill_backlog",
        "_process_engine_step",
        "_poll_kv_transfer_progress",
        "_postprocess",
        "_advance_idle_kv_transfer",
        "_wait_for_input",
    ),
    "DPEngineCoreProc": ("_sync_dp_state", "_execute_dummy_batch"),
    "PrefillEngineCore": ("_apply_pending_assignments",),
    "EngineUtilityHandler": ("process_queue", "push_metrics"),
    "Scheduler": (
        "schedule",
        "compute_detailed_aggregates",
        "postprocess",
        "publish_kv_events",
    ),
    "PrefillScheduler": ("schedule", "publish_kv_events"),
    "SchedulerMetrics": ("record_forward",),
    "BlockManager": ("complete_previous_checkpoint_batch",),
    "AsyncIOProcManager": ("call_func",),
    "Queue": ("get",),
}
NAMED_BY_FIRST_ARG = {"call_func"}


def _traced(func, label, named_by_first_arg):
    if named_by_first_arg:

        @wraps(func)
        def wrapper(name, *args, **kwargs):
            with profiler.record_function(f"{label}/{name}"):
                return func(name, *args, **kwargs)

    else:

        @wraps(func)
        def wrapper(*args, **kwargs):
            with profiler.record_function(label):
                return func(*args, **kwargs)

    return wrapper


def _resolve(root, path):
    obj = root
    for name in filter(None, path.split(".")):
        obj = getattr(obj, name)
    return obj


def traced_methods(obj):
    names = []
    for cls in reversed(type(obj).__mro__):
        names += [n for n in TRACED_METHODS.get(cls.__name__, ()) if n not in names]
    return names


def install_engine_spans(engine):
    """Wrap the engine's traced methods; returns the function that restores them."""
    restore = []

    def remove():
        while restore:
            obj, name, original = restore.pop()
            if original is None:
                delattr(obj, name)
            else:
                setattr(obj, name, original)

    try:
        for path in ENGINE_OBJECTS:
            obj = _resolve(engine, path)
            if obj is None:
                continue
            for name in traced_methods(obj):
                label = ENGINE_PREFIX + (f"{path}.{name}" if path else name)
                restore.append((obj, name, vars(obj).get(name)))
                setattr(
                    obj,
                    name,
                    _traced(getattr(obj, name), label, name in NAMED_BY_FIRST_ARG),
                )
    except BaseException:
        remove()
        raise
    return remove


def engine_profiler_session(engine, config):
    if config.torch_profiler_dir is None:
        return None
    parallel = config.parallel_config
    # Same rule as ModelRunner's `rank_name`: a dp prefix only under DP.
    dp_rank = parallel.data_parallel_rank_local or 0
    if dp_rank == 0 and parallel.data_parallel_size == 1:
        dp_rank = None
    pp_rank = (
        parallel.pipeline_parallel_rank if config.pipeline_parallel_size > 1 else None
    )
    rank_name = "engine" if dp_rank is None else f"dp{dp_rank}_engine"
    if pp_rank is not None:
        rank_name = f"pp{pp_rank}_{rank_name}"
    return ProfilerSession(
        Path(config.torch_profiler_dir) / rank_name,
        "engine",
        [profiler.ProfilerActivity.CPU],
        role="engine",
        dp_rank=dp_rank,
        pp_rank=pp_rank,
        expected_runners=engine.runner_mgr.local_proc_num,
        install_spans=partial(install_engine_spans, engine),
    )
