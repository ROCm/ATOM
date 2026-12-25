# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""mhc30: the seam kernel the overlay mhc_pre_delayed uses when KL_MHC_K12=1 and
fixed == 8, 1 <= rows <= 512, H == 5120, hc_mult == 4: k12.mega_mhc_k12 with the compile-time
split-8 K1 (byte-equal to aiter's generic split 8, checked byte for byte). Same arguments and return
value as aiter's mega_mhc. With KL_MHC_K12_LOG=<dir>, each process logs its first call per
(T, output, post, eager/graph) and the totals at exit to <dir>/mhc30-k12-<pid>.log."""

# import order kept as in the measured runs (I001)
import atexit  # noqa: I001
import json
import os
import time

import torch

import k12

_DIR = os.environ.get("KL_MHC_K12_LOG")
_count = {}


def _log(msg):
    if _DIR:
        with open(os.path.join(_DIR, f"mhc30-k12-{os.getpid()}.log"), "a") as f:
            f.write(f"{time.time():.3f} {msg}\n")


def seam(*args, **kw):
    mode = "graph" if torch.cuda.is_current_stream_capturing() else "eager"
    post = "post" if kw.get("sublayer_out") is not None else "nopost"
    key = f"T{args[0].shape[0]}/{kw.get('out_dtype', 'bf16')}/{post}/{mode}"
    if key not in _count:
        _log(f"first {key}")
    _count[key] = _count.get(key, 0) + 1
    return k12.mega_mhc_k12(*args, fixed=8, **kw)


atexit.register(lambda: _count and _log("calls " + json.dumps(_count, sort_keys=True)))
_log(f"loaded pid={os.getpid()} k12={k12.__file__}")
