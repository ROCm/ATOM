# c2048-p-opt-1208: engine-side per-step phase log (diagnostic only; inactive unless ATOM_DIAG_STEPLOG is set).
# Writes <dir>/<role>-eng-dp<rank>-pid<pid>.jsonl, one line per forward RPC (real or DP dummy):
#   t     CLOCK_MONOTONIC ms when the engine sent the forward RPC (same clock as the worker steplog `t`)
#   tr    ms the previous forward RPC returned (so t - tr = engine turnaround between forwards)
#   a     {phase: ms} accumulated since the previous forward returned. Nested phases overlap their parents:
#         hook > {prestart, ship, hold, fresh};  sched > {renew, prefetch, early};  post;  poll;  sync;  inq;  backlog;
#         rpc:<name> = engine-side call_func wait for that worker RPC;  gc0/gc1/gc2 = GC pauses (any thread, this process)
#   nw/nr waiting / running sizes at the forward;  dm 1 for a dummy forward;  f forward RPC wall ms of the previous one
# Worker side: diag_steplog adds `ph` (prepare/run/post/record phases) and gc to the per-forward record.
import collections
import gc
import json
import os
import time

_DIR = os.environ.get("ATOM_DIAG_STEPLOG")
_ST = {"acc": collections.defaultdict(float), "f": None, "tr": None, "fw": None, "gc": {}}


def _now():
    return time.monotonic_ns() / 1e6


def _wrap(owner, name, label):
    orig = getattr(owner, name, None)
    if orig is None or getattr(orig, "_dg_wrapped", False):
        return

    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            _ST["acc"][label] += (time.perf_counter() - t0) * 1e3

    w._dg_wrapped = True
    w.__name__ = getattr(orig, "__name__", name)
    w.__doc__ = getattr(orig, "__doc__", None)
    setattr(owner, name, w)


def _gc_cb(phase, info):
    if phase == "start":
        _ST["gc"]["t0"] = time.perf_counter()
    elif "t0" in _ST["gc"]:
        _ST["acc"]["gc%d" % info.get("generation", 0)] += (time.perf_counter() - _ST["gc"].pop("t0")) * 1e3


def _open(engine):
    try:
        rank = int(getattr(engine, "dp_rank", 0) or 0)
    except Exception:
        rank = -1
    role = "%s-%s" % (os.environ.get("ATOM_DIAG_ROLE", "x"), os.environ.get("ATOM_DP_MASTER_PORT", "0"))
    os.makedirs(_DIR, exist_ok=True)
    return open(os.path.join(_DIR, "%s-eng-dp%d-pid%d.jsonl" % (role, rank, os.getpid())), "a", buffering=1 << 20)


def install_engine(engine_cls, dp_cls=None):
    if not _DIR or getattr(engine_cls, "_dge_installed", False):
        return
    engine_cls._dge_installed = True
    gc.callbacks.append(_gc_cb)
    for name, label in (("pull_and_process_input_queue", "inq"), ("_report_prefill_backlog", "backlog"),
                        ("_poll_kv_transfer_progress", "poll"), ("_postprocess", "post"),
                        ("_advance_idle_kv_transfer", "idlekv"), ("_release_request_resources", "release")):
        _wrap(engine_cls, name, label)
    if dp_cls is not None:
        _wrap(dp_cls, "_sync_dp_state", "sync")
    try:
        from atom.model_engine import scheduler as S

        _wrap(S.Scheduler, "schedule", "sched")
        _wrap(S.Scheduler, "publish_kv_events", "pubkv")
        _wrap(S.Scheduler, "postprocess", "spost")
        _wrap(S.Scheduler, "_prefetch_waiting_lookups", "prefetch")
        _wrap(S.Scheduler, "_early_load_tier_prefixes", "early")
        _wrap(S.Scheduler, "compute_detailed_aggregates", "aggr")
        _wrap(S.Scheduler, "_mark_offload_load_ready", "ready")
        _wrap(S.Scheduler, "_update_from_kv_xfer_finished", "xfer")
    except Exception:
        pass
    try:
        from atom.model_engine import block_manager as BM

        _wrap(BM.BlockManager, "publish_loaded_prefix", "promote")
        _wrap(BM.BlockManager, "allocate", "alloc")
        _wrap(BM.BlockManager, "can_allocate", "canalloc")
    except Exception:
        pass
    try:
        from atom.kv_transfer.offload import load_wait as L

        _wrap(L.OffloadLoadWait, "before_schedule", "hook")
        _wrap(L.OffloadLoadWait, "_wait_for_loads", "hold")
        _wrap(L.OffloadLoadWait, "_fetch_fresh_answer", "fresh")
        _wrap(L.OffloadLoadWait, "_ship_connector_meta", "ship")
        _wrap(L, "prestart_tier_loads", "prestart")
    except Exception:
        pass
    try:
        from atom.kv_transfer.offload.mooncake_store import scheduler as M

        _wrap(M.MooncakeStoreOffloadScheduler, "_renew_before_load", "renew")
        _wrap(M._StoreLookup, "lookup", "lookup")
    except Exception:
        pass
    try:
        from atom.kv_transfer.offload import chunked_scheduler as C

        _wrap(C.ChunkedOffloadSchedulerBase, "build_connector_meta", "meta")
    except Exception:
        pass
    try:
        from atom.model_engine import async_proc as A

        orig = A.AsyncIOProcManager.call_func

        def call_func(self, func_name, *args, wait_out=False):
            fwd = func_name in ("forward", "dummy_execution")
            t0 = _now()
            if fwd:
                eng = _ST.get("eng")
                rec = {"t": round(t0, 3), "tr": _ST["tr"] and round(_ST["tr"], 3), "f": _ST["fw"] and round(_ST["fw"], 2),
                       "dm": int(func_name == "dummy_execution"),
                       "a": {k: round(v, 2) for k, v in _ST["acc"].items() if v >= 0.005}}
                if eng is not None:
                    try:
                        rec["nw"] = len(eng.scheduler.waiting)
                        rec["nr"] = len(eng.scheduler.running)
                        rec["nh"] = len(getattr(eng.scheduler, "_inflight_token_block", ()) or ())
                        rec["nk"] = int(getattr(eng.scheduler, "_num_parked_remote_kv", 0) or 0)
                    except Exception:
                        pass
                    if _ST["f"] is None:
                        _ST["f"] = _open(eng)
                if _ST["f"] is not None:
                    _ST["f"].write(json.dumps(rec, separators=(",", ":")) + "\n")
                    if t0 - _ST.get("lf", 0) > 5000:
                        _ST["lf"] = t0
                        _ST["f"].flush()
                _ST["acc"].clear()
            try:
                return orig(self, func_name, *args, wait_out=wait_out)
            finally:
                t1 = _now()
                if fwd:
                    _ST["tr"] = t1
                    _ST["fw"] = t1 - t0
                elif wait_out:
                    _ST["acc"]["rpc:" + func_name] += t1 - t0
                else:
                    _ST["acc"]["send:" + func_name] += t1 - t0

        A.AsyncIOProcManager.call_func = call_func
        _wrap(A.AsyncIOProcManager, "call_func_with_aggregation", "agg")
    except Exception:
        pass
    orig_init = engine_cls.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        _ST["eng"] = self

    engine_cls.__init__ = __init__
