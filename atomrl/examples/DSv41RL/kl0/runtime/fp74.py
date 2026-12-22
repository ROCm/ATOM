# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cheap fingerprint of what decides which hipBLASLt solution a bf16 GEMM selects, besides the GPU and the
shapes: the hipBLASLt library files and the BLAS-related environment. Used twice:
  - selfcheck/selfcheck74.py (on every card of the node, same image): after the full solution map passed, writes
    fingerprint() to the self-check's fingerprint file together with the map's verdict;
  - slot_vjp.py at import in every KL=0 training process: recomputes fingerprint() and refuses to load
    (RuntimeError) if it differs from that file, or if the file is missing or its verdict is not OK.
Content: for every file matching LIB_GLOBS (realpath, deduplicated): name, size, mtime (ns), as one sha256 over the
sorted listing (no file content is read: a different library build has different sizes / mtimes in practice; a
same-size same-mtime replacement would not be seen), the file count, and every environment variable whose name
starts with one of ENV_PREFIXES (hipBLASLt's own logging switches excepted). Same image => same files; run_kl0.sh
runs the self-check before every run. No torch import needed."""

import glob
import hashlib
import json
import os

LIB_GLOBS = (
    "/opt/rocm/lib/libhipblaslt.so*",
    "/opt/rocm/lib/hipblaslt/library/*",
    "/opt/rocm/lib/libhipblas.so*",
    "/opt/rocm/lib/librocblas.so*",
)
ENV_PREFIXES = (
    "HIPBLASLT_",
    "TENSILE_",
    "ROCBLAS_",
    "HIPBLAS_",
    "PYTORCH_TUNABLEOP",
    "TORCH_BLAS",
    "CUBLASLT_",
    "CUBLAS_",
)
ENV_IGNORE = ("HIPBLASLT_LOG_MASK", "HIPBLASLT_LOG_FILE", "HIPBLASLT_LOG_LEVEL")


def _torch_lib():
    import importlib.util

    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    # one search location (RUF015)
    return os.path.join(list(spec.submodule_search_locations)[0], "lib")  # noqa: RUF015


def fingerprint():
    globs = list(LIB_GLOBS)
    tl = _torch_lib()
    if tl:
        globs += [
            os.path.join(tl, "libhipblaslt*.so*"),
            os.path.join(tl, "hipblaslt/library/*"),
        ]
    files = sorted({os.path.realpath(p) for g in globs for p in glob.glob(g)})
    h = hashlib.sha256()
    n = 0
    for p in files:
        try:
            st = os.stat(p)
        except OSError:
            continue
        h.update(f"{p} {st.st_size} {st.st_mtime_ns}\n".encode())
        n += 1
    env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(ENV_PREFIXES) and k not in ENV_IGNORE
    }
    return {"files": n, "listing_sha256": h.hexdigest(), "env": env}


def loaded_hipblaslt():
    """Path of the libhipblaslt this process has mapped (None if not loaded yet); reported only."""
    try:
        # one-shot open, closed as the expression ends (SIM115)
        for line in open("/proc/self/maps"):  # noqa: SIM115
            p = line.split()[-1]
            if "libhipblaslt" in os.path.basename(p):
                return os.path.realpath(p)
    except OSError:
        pass
    return None


def check(path):
    """(ok, why): the self-check file exists, says verdict OK, and its fingerprint equals this process's."""
    if not path:
        return False, "KL_X74_FP unset"
    try:
        # one-shot open, closed as the expression ends (SIM115)
        rec = json.load(open(path))  # noqa: SIM115
    except (OSError, ValueError) as e:
        return False, f"self-check file {path}: {e!r}"
    if rec.get("verdict") != "SELF74_OK":
        return False, f"self-check verdict {rec.get('verdict')!r}"
    got = fingerprint()
    if rec.get("fp") != got:
        return False, f"fingerprint differs: self-check {rec.get('fp')} here {got}"
    return True, "ok"
