# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KL=0 evidence hook for the 25- and 100-step judges (long/j25.py, long/j100.py), training processes only.

run_kl0.sh puts this directory first on PYTHONPATH when EVID=1 (and sets KL_C37_EVID / KL_C37_LOG to <run dir>/evid).
It is a timing-neutral observer of the training workers; nothing is written into the model or its gradients:
1. Chains the next sitecustomize.py on sys.path (the image's own, if any).
2. When atomrl.kl_trace loads (training workers only, KL_TRACE set), wraps Observer.__init__ and Observer.finish:
   - first Observer.__init__ in a process: the file each KL=0 training module was loaded from (kl_dual, slot_vjp,
     kl_adapter, atomrl.kl_window, kernels_packed, ep_packed), the bindings the training code actually calls
     (stage_packed.Dual / qkv / Window / kernels, kernels_packed.Adapter, ep_packed.Slot.backward, the route8 wrapper)
     and the switches (C1, C3, C4, C5, side streams, X74; WARM 1 / SERIAL 0 / HOSTSERIAL 0). Prints
     `C37_MODULES rank=<r> ok=<0|1> ...` and writes <dir>/modules-rank<r>-<pid>.json;
   - after every Observer.finish (after the optimizer step): an integer checksum of every trainable parameter's bytes
     (two int64 sums over the int32 words, plain and position-weighted; order free, so deterministic), the C1
     launch / backward counters and the expert backward's statistics (slot_vjp.STATS after flush()). Prints
     `C37_PARAMS step=<s> rank=<r> ...` and writes <dir>/params-step<s>-rank<r>.json.
The judges read these lines and files (j25.py / j100.py: 8 x `C37_MODULES ok=1`, params files with success and x74
fp_ok for every step and rank, x items and C1 launches growing every step, C1 late 0).
Same checks as the hook of the original runs; the expected module files are this repository's (kl0/runtime and the
atomrl package) instead of the run's overlay directories, and only the KL=0 configuration (arm K) is kept.
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_RUNTIME = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "runtime")
_TARGET = "atomrl.kl_trace"
FLAGS = {"C1": True, "C3": True, "C4": True, "C5": True, "streams": 8, "X74": True}


def expected_files():
    import atomrl

    rt = {
        m: os.path.join(_RUNTIME, m + ".py")
        for m in ("kl_dual", "slot_vjp", "kl_adapter", "kernels_packed", "ep_packed")
    }
    rt["atomrl.kl_window"] = os.path.join(
        os.path.dirname(atomrl.__file__), "kl_window.py"
    )
    return rt


def switches():
    """(KL_SLOT34C_WARM, _SERIAL, _HOSTSERIAL) must be (1, 0, 0) and HIP_FORCE_DEV_KERNARG not 0."""
    want = ("1", "0", "0")
    got = tuple(
        os.environ.get(k)
        for k in ("KL_SLOT34C_WARM", "KL_SLOT34C_SERIAL", "KL_SLOT34C_HOSTSERIAL")
    )
    kern = os.environ.get("HIP_FORCE_DEV_KERNARG")
    return {
        "ok": got == want and kern != "0",
        "want": want,
        "got": got,
        "kernarg": kern,
    }


def _chain():
    entries = [os.path.abspath(p or os.getcwd()) for p in sys.path]
    start = entries.index(_HERE) + 1 if _HERE in entries else 0
    for d in entries[start:]:
        f = os.path.join(d, "sitecustomize.py")
        if os.path.isfile(f) and d != _HERE:
            # runs the next sitecustomize on sys.path (S102)
            exec(  # noqa: S102
                # one-shot open, closed as the expression ends (SIM115)
                compile(open(f).read(), f, "exec"),  # noqa: SIM115
                {"__name__": "sitecustomize_chained_evid", "__file__": f},
            )
            return f
    return None


C37_EVID_CHAINED = _chain()


def _write(name, obj):
    d = os.environ.get("KL_C37_EVID")
    if not d:
        return
    p = os.path.join(d, name)
    with open(p + ".partial", "w") as f:
        json.dump(obj, f, sort_keys=True)
    os.replace(p + ".partial", p)


def modules_report(rank):
    m = sys.modules
    exp = expected_files()
    files = {
        k: (
            os.path.realpath(m[k].__file__)
            if k in m and getattr(m[k], "__file__", None)
            else None
        )
        for k in exp
    }
    sp, ep, kd, sv = (
        m.get("stage_packed"),
        m.get("ep_packed"),
        m.get("kl_dual"),
        m.get("slot_vjp"),
    )
    ad, kw, kp = m.get("kl_adapter"), m.get("atomrl.kl_window"), m.get("kernels_packed")
    bind = {}
    try:
        bind = {
            "stage_packed.Dual": sp.Dual is kd.Dual,
            "stage_packed.qkv": sp.qkv is ad.qkv,
            "stage_packed.Window": sp.Window is kw.Window,
            "stage_packed.kernels": sp.kernels is kp,
            "kernels_packed.Adapter": kp.Adapter is ad.Adapter,
            "ep_packed.Slot.backward": ep.Slot.backward is sv.backward,
        }
    # evidence hook: never stops the run (BLE001)
    except Exception as e:  # noqa: BLE001
        bind = {"error": repr(e)}
    flags = {
        "C1": getattr(kd, "C1", None),
        "C3": getattr(ad, "C3", None),
        "C4": getattr(ad, "C4", None),
        "C5": getattr(kw, "C5", None),
        "streams": getattr(sv, "STREAMS", None),
        "X74": getattr(sv, "X74", None),
    }
    defer = os.environ.get("KL_C1_DEFER") == "1"
    r8 = getattr(sp, "route8", None)
    bind["stage_packed.route8 wrapped iff KL_C1_DEFER"] = (
        hasattr(r8, "c37_wrapped") == defer
    ) and getattr(kd, "_C1_DEFER", False) == defer
    sw = switches()
    ok = (
        all(files[k] == os.path.realpath(v) for k, v in exp.items())
        and bind
        and all(v is True for v in bind.values())
        and flags == FLAGS
        and sw["ok"]
    )
    env_keys = (
        "KL_C1",
        "KL_C1_PRIO",
        "KL_C1_DEFER",
        "KL_C36",
        "KL_SLOT34_STREAMS",
        "KL_SLOT34C_SO",
        "GPU_MAX_HW_QUEUES",
        "KL_SLOT34C_WARM",
        "KL_SLOT34C_SERIAL",
        "KL_SLOT34C_HOSTSERIAL",
        "HIP_FORCE_DEV_KERNARG",
        "KL_X74_FP",
    )
    rep = {
        "rank": rank,
        "pid": os.getpid(),
        "arm": "K",
        "ok": bool(ok),
        "files": files,
        "bindings": bind,
        "flags": flags,
        "switches": sw,
        "env": {k: os.environ.get(k) for k in env_keys},
        "chained": C37_EVID_CHAINED,
        "t": time.time(),
    }
    print(
        f"C37_MODULES rank={rank} ok={int(bool(ok))} arm=K "
        + json.dumps(
            {"files": files, "bindings": bind, "flags": flags}, sort_keys=True
        ),
        flush=True,
    )
    _write(f"modules-rank{rank:02d}-{os.getpid()}.json", rep)
    return ok


def param_checksum(module):
    import torch

    words, s1, s2, n, dev = 0, None, None, 0, None
    buf = []
    size = 0

    def flush():
        nonlocal words, s1, s2, buf, size
        if not buf:
            return
        u = torch.cat(buf)
        pad = (-u.numel()) % 4
        if pad:
            u = torch.cat([u, u.new_zeros(pad)])
        w = u.view(torch.int32).to(torch.int64)
        pos = (
            torch.arange(words, words + w.numel(), device=w.device, dtype=torch.int64)
            % 1000003
        ) + 1
        a, b = w.sum(), (w * pos).sum()
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        words += w.numel()
        buf, size = [], 0

    with torch.no_grad():
        for _, p in module.named_parameters():
            if not p.requires_grad:
                continue
            n += 1
            dev = p.device
            buf.append(p.detach().contiguous().view(-1).view(torch.uint8))
            size += buf[-1].numel()
            if size >= (256 << 20):
                flush()
        flush()
        return {
            "params": n,
            "words": words,
            "s1": int(s1.item()) if s1 is not None else 0,
            "s2": int(s2.item()) if s2 is not None else 0,
            "device": str(dev),
        }


def patch(mod):
    cls = mod.Observer
    init0, finish0 = cls.__init__, cls.finish
    state = {"checked": False}

    def __init__(self, engine, plan, step):
        init0(self, engine, plan, step)
        self._c37_engine = engine
        if not state["checked"]:
            state["checked"] = True
            try:
                modules_report(self.rank)
            # evidence hook: never stops the run (BLE001)
            except Exception as e:  # noqa: BLE001
                print(f"C37_MODULES rank={self.rank} ok=0 error={e!r}", flush=True)

    def finish(self, success, grad_norm):
        r = finish0(self, success, grad_norm)
        try:
            cs = param_checksum(self._c37_engine.module)
            kd = sys.modules.get("kl_dual")
            st = getattr(kd, "_C1_STATE", None)
            c1 = (
                None
                if st is None
                else {k: st[k] for k in ("fwd", "launched", "late", "bwd")}
            )
            x74 = sys.modules.get("slot_vjp")
            if getattr(x74, "X74", None) is True:
                x74.flush()
                x74 = dict(x74.STATS)
            else:
                x74 = None
            rec = dict(
                step=self.step,
                rank=self.rank,
                grad_norm=float(grad_norm),
                success=bool(success),
                c1=c1,
                b2=None,
                x74=x74,
                **cs,
            )
            print(
                f"C37_PARAMS step={self.step} rank={self.rank} params={cs['params']} words={cs['words']} "
                f"s1={cs['s1']} s2={cs['s2']} c1={c1}",
                flush=True,
            )
            _write(f"params-step{self.step:02d}-rank{self.rank:02d}.json", rec)
        # evidence hook: never stops the run (BLE001)
        except Exception as e:  # noqa: BLE001
            print(
                f"C37_PARAMS step={self.step} rank={self.rank} error={e!r}", flush=True
            )
        return r

    cls.__init__, cls.finish = __init__, finish


if os.environ.get("KL_C37_EVID"):

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module)

            spec.loader.exec_module = exec_module
            sys.meta_path.remove(self)
            return spec

    sys.meta_path.insert(0, _Finder())
