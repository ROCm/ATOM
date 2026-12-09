# c2048-d-overhead-1208: per-step, per-rank step log for ModelRunner.forward (diagnostic only).
# Enabled by ATOM_DIAG_STEPLOG=<dir>; writes <dir>/<role>-dp<rank>-pid<pid>.jsonl, one line per forward:
#   t   host CLOCK_MONOTONIC ms at forward entry (comparable across processes on one host)
#   h   host ms inside forward()
#   g   GPU ms from an event recorded at forward entry to one at forward exit (stream span, incl. collective waits)
#   gi  GPU idle ms between the previous forward's exit event and this forward's entry event
#   bs/nd/np/tok  scheduled seqs / decode seqs / prefill seqs / scheduled tokens on this rank
#   rbs/rtok      DP-unified padded graph batch / running tokens (MoE height); dp = every rank's scheduled tokens
#   ctx  sum of context lengths of this rank's seqs; cmax max context; fd = first decodes (KV admissions) this step
#   dm   dummy (DP-sync) forward; cg = cudagraph replay
import collections
import json
import os
import time

import torch

_DIR = os.environ.get("ATOM_DIAG_STEPLOG")
# c2048-p-opt-1208 additions: `ph` = host ms of phases inside this forward (gs staging gate, pm prepare_model,
# rm run_model launch, ka kv_after_forward, lm lm_head, pp postprocess incl. the sampled-token sync, rk record_kv_ready,
# gc GC pauses); `x` = host ms of worker RPCs run between the previous forward and this one (kvo
# process_kvconnector_output, apa async_proc_aggregation, gc).
import gc as _gc
import time as _time

_ACC = collections.defaultdict(float)
_GC = {}


def _gc_cb(phase, info):
    if phase == "start":
        _GC["t0"] = _time.perf_counter()
    elif "t0" in _GC:
        _ACC["gc"] += (_time.perf_counter() - _GC.pop("t0")) * 1e3


def _wrap(cls, name, label):
    orig = getattr(cls, name, None)
    if orig is None:
        return

    def w(*a, **k):
        t0 = _time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            _ACC[label] += (_time.perf_counter() - t0) * 1e3

    w.__name__ = getattr(orig, "__name__", name)
    setattr(cls, name, w)


def install(cls):
    if not _DIR or getattr(cls, "_dg_installed", False):
        return
    cls._dg_installed = True
    _gc.callbacks.append(_gc_cb)
    for n, l in (("_gate_staging_reuse", "gs"), ("prepare_model", "pm"), ("_kv_after_forward", "ka"), ("run_lm_head", "lm"),
                 ("postprocess", "pp"), ("_record_kv_cache_ready", "rk"), ("process_kvconnector_output", "kvo"),
                 ("async_proc_aggregation", "apa")):
        _wrap(cls, n, l)
    orig_forward = cls.forward
    orig_run_model = cls.run_model

    def run_model(self, input_ids, batch=None):
        try:
            from atom.utils.forward_context import get_forward_context

            self._dg_fm = get_forward_context().context.forward_mode
        except Exception:
            self._dg_fm = None
        t0 = _time.perf_counter()
        try:
            return orig_run_model(self, input_ids, batch)
        finally:
            _ACC["rm"] += (_time.perf_counter() - t0) * 1e3

    def forward(self, batch):
        st = getattr(self, "_dg_st", None)
        if st is None:
            try:
                rank = int(self.config.parallel_config.data_parallel_rank)
            except Exception:
                rank = -1
            role = "%s-%s" % (os.environ.get("ATOM_DIAG_ROLE", "x"), os.environ.get("ATOM_DP_MASTER_PORT", "0"))
            os.makedirs(_DIR, exist_ok=True)
            f = open(os.path.join(_DIR, "%s-dp%d-pid%d.jsonl" % (role, rank, os.getpid())), "a", buffering=1 << 20)
            st = self._dg_st = {"f": f, "pend": collections.deque(), "last_end": None, "n": 0}
        t0 = time.monotonic_ns()
        between = {k: round(v, 2) for k, v in _ACC.items() if v >= 0.005}
        _ACC.clear()
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        self._dg_fm = None
        out = orig_forward(self, batch)
        e1 = torch.cuda.Event(enable_timing=True)
        e1.record()
        t1 = time.monotonic_ns()
        rec = {"t": round(t0 / 1e6, 3), "h": round((t1 - t0) / 1e6, 3)}
        rec["ph"] = {k: round(v, 2) for k, v in _ACC.items() if v >= 0.005}
        _ACC.clear()
        if between:
            rec["x"] = between
        try:
            rec["bs"] = int(batch.total_seqs_num)
            rec["nd"] = int(batch.total_seqs_num_decode)
            rec["np"] = int(batch.total_seqs_num_prefill)
            rec["tok"] = int(batch.total_tokens_num)
            rec["dm"] = int(bool(batch.is_dummy_run))
            cl = getattr(batch, "context_lens", None)
            if cl is not None and len(cl):
                rec["ctx"] = int(cl.sum())
                rec["cmax"] = int(cl.max())
            fd = getattr(batch, "is_first_decode_without_local_prefill", None)
            if fd:
                rec["fd"] = int(sum(1 for x in fd if x))
        except Exception:
            pass
        fm = getattr(self, "_dg_fm", None)
        if fm is not None:
            try:
                rec["rbs"] = int(fm.running_bs)
                rec["rtok"] = int(fm.running_tokens)
                rec["cg"] = int(bool(fm.use_cudagraph))
                rec["dp"] = [int(x) for x in fm.sync.scheduled_tokens_per_dp_rank.tolist()]
            except Exception:
                pass
        pend = st["pend"]
        pend.append((rec, e0, e1, st["last_end"]))
        st["last_end"] = e1
        # flush records whose end event completed (non-blocking)
        while pend and pend[0][2].query():
            r, a, b, prev = pend.popleft()
            r["g"] = round(a.elapsed_time(b), 3)
            if prev is not None:
                try:
                    r["gi"] = round(prev.elapsed_time(a), 3)
                except Exception:
                    pass
            st["f"].write(json.dumps(r, separators=(",", ":")) + "\n")
        st["n"] += 1
        if t1 - st.get("lf", 0) > 5_000_000_000:
            st["lf"] = t1
            st["f"].flush()
        return out

    cls.forward = forward
    cls.run_model = run_model
