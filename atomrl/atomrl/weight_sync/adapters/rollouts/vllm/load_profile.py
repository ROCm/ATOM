# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where an online-quantization sync spends its ``load_s`` (``ATOMRL_WS_PROFILE_LOAD=1``).

Wraps, for one checkpoint load: vLLM's per-layer reload steps (``_layerwise_process`` and,
inside it, ``materialize_layer`` and ``_copy_and_restore_kernel_tensors``) and every
quant method's ``process_weights_after_loading`` and ``_setup_kernel``. Each wrapped region
synchronizes the device on entry and exit, so the times add up but the load runs slower
than unprofiled. Prints one ``ATOMRL_WS_LOAD_PROFILE`` line per sync.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from functools import wraps

import torch

_MISSING = object()


def enabled() -> bool:
    return os.environ.get("ATOMRL_WS_PROFILE_LOAD", "0") == "1"


_SYNCS = [0]


class LoadProfile:
    def __init__(self, model) -> None:
        self.model = model
        self.t = defaultdict(float)
        self.n = defaultdict(int)
        self.tmax = defaultdict(float)
        self.by_cls: dict[str, list] = defaultdict(lambda: [0.0, 0])
        self.slow: list[tuple[float, str, str]] = []
        self._names = {id(m): n for n, m in model.named_modules()} if model else {}
        self._undo: list = []
        _SYNCS[0] += 1
        self.sync = _SYNCS[0]

    def _cprofiled(self, lin, fn):
        """Under cProfile, the first call of a sync; its top entries are printed when it
        takes over ``ATOMRL_WS_PROFILE_LOAD_CPROFILE_S`` (0.5 s)."""
        limit = float(os.environ.get("ATOMRL_WS_PROFILE_LOAD_CPROFILE_S", "0.5"))
        done = [False]

        @wraps(fn)
        def run(layer, *a, **k):
            if done[0] or self.t["fp8_linear_pwal"] > 0:
                return fn(layer, *a, **k)
            done[0] = True
            import cProfile
            import io
            import pstats

            pr = cProfile.Profile()
            t = time.perf_counter()
            try:
                return pr.runcall(fn, layer, *a, **k)
            finally:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
                if dt > limit:
                    buf = io.StringIO()
                    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(
                        14
                    )
                    name = self._names.get(id(layer), "?")
                    print(
                        f"ATOMRL_WS_LOAD_PROFILE_CPROFILE sync={self.sync} layer={name} "
                        f"kernel={type(lin).__name__} seconds={dt:.4g}\n"
                        + buf.getvalue(),
                        flush=True,
                    )

        return run

    def _timed_pwal(self, qm, fn):
        cls = type(qm).__name__
        kind = "moe" if "MoE" in cls else "other"

        @wraps(fn)
        def run(layer, *a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                return fn(layer, *a, **k)
            finally:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
                self.t[f"pwal_{kind}"] += dt
                self.n[f"pwal_{kind}"] += 1
                self.by_cls[cls][0] += dt
                self.by_cls[cls][1] += 1
                self.slow.append((dt, self._names.get(id(layer), "?"), cls))

        return run

    def _timed(self, key: str, fn):
        @wraps(fn)
        def run(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t
                self.t[key] += dt
                self.n[key] += 1
                self.tmax[key] = max(self.tmax[key], dt)

        return run

    def _patch(self, obj, name: str, key: str) -> None:
        """Wrap ``obj.name``; a module global or an instance attribute shadowing the
        class's method, which ``stop`` removes again."""
        fn = getattr(obj, name, None)
        if fn is None:
            return
        own = vars(obj).get(name, _MISSING)
        setattr(obj, name, self._timed(key, fn))
        self._undo.append((obj, name, own))

    def start(self) -> None:
        from vllm.model_executor.layers.quantization.online.moe_base import (
            OnlineMoEMethodBase,
        )
        from vllm.model_executor.model_loader.reload import layerwise

        for name, key in (
            ("_layerwise_process", "layer_total"),
            ("materialize_layer", "materialize"),
            ("_copy_and_restore_kernel_tensors", "copy_back"),
        ):
            self._patch(layerwise, name, key)
        seen = set()
        for m in self.model.modules():
            qm = getattr(m, "quant_method", None)
            if qm is None or id(qm) in seen:
                continue
            seen.add(id(qm))
            kind = "moe" if isinstance(qm, OnlineMoEMethodBase) else "other"
            fn = getattr(qm, "process_weights_after_loading", None)
            if fn is not None:
                own = vars(qm).get("process_weights_after_loading", _MISSING)
                qm.process_weights_after_loading = self._timed_pwal(qm, fn)
                self._undo.append((qm, "process_weights_after_loading", own))
            self._patch(qm, "_setup_kernel", f"setup_kernel_{kind}")
            lin = getattr(qm, "fp8_linear", None)
            if lin is not None:
                self._patch(lin, "process_weights_after_loading", "fp8_linear_pwal")
                fn = lin.process_weights_after_loading
                lin.process_weights_after_loading = self._cprofiled(lin, fn)
        from vllm.model_executor.layers.quantization.online import fp8 as online_fp8

        self._patch(online_fp8, "per_block_cast_to_fp8", "cast")
        self._patch(online_fp8, "replace_parameter", "replace_parameter")

    def stop(self, load_s: float) -> None:
        for obj, name, own in reversed(self._undo):
            if own is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, own)
        self._undo.clear()
        t, n = self.t, self.n
        pwal = t["pwal_moe"] + t["pwal_other"]
        replay = t["layer_total"] - t["materialize"] - t["copy_back"] - pwal
        outside = load_s - t["layer_total"]
        parts = {
            "load_s": load_s,
            "outside_layer_process_s": outside,
            "layer_process_s": t["layer_total"],
            "materialize_s": t["materialize"],
            "replay_loaders_s": replay,
            "pwal_moe_s": t["pwal_moe"],
            "setup_kernel_moe_s": t["setup_kernel_moe"],
            "pwal_other_s": t["pwal_other"],
            "copy_back_s": t["copy_back"],
            "finalize_s": t["finalize"],
            "cast_s": t["cast"],
            "cast_max_s": self.tmax["cast"],
            "replace_parameter_s": t["replace_parameter"],
            "replace_parameter_max_s": self.tmax["replace_parameter"],
            "fp8_linear_pwal_s": t["fp8_linear_pwal"],
            "fp8_linear_pwal_max_s": self.tmax["fp8_linear_pwal"],
            "layers": n["layer_total"],
            "moe_layers": n["pwal_moe"],
        }
        print(
            f"ATOMRL_WS_LOAD_PROFILE sync={self.sync} "
            + " ".join(f"{k}={v:.4g}" for k, v in parts.items()),
            flush=True,
        )
        for cls, (sec, count) in sorted(self.by_cls.items(), key=lambda kv: -kv[1][0]):
            print(
                f"ATOMRL_WS_LOAD_PROFILE_CLASS sync={self.sync} class={cls} "
                f"seconds={sec:.4g} calls={count} per_call_ms={sec / count * 1e3:.3g}",
                flush=True,
            )
        for sec, name, cls in sorted(self.slow, reverse=True)[:6]:
            print(
                f"ATOMRL_WS_LOAD_PROFILE_SLOW sync={self.sync} seconds={sec:.4g} "
                f"layer={name} class={cls}",
                flush=True,
            )
