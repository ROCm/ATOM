# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""pf29: with KL_CSA_PF=1, a call of `paged_2src._sparse_attn_v4_paged_2src_triton` made while
the current stream is capturing a CUDA graph goes to csa28's `split_csa.csa_prefetch(variant="pf")`
(the same tiles, order and arithmetic as `_sparse_attn_v4_paged_2src_csa_kernel`; the next
block's slot list loaded one iteration ahead; byte-equal on csa28's real decode inputs).

Only the decode request graphs are captured in this harness; prefill, warmup and any trainer
forward run eagerly and keep the original kernel. The switch is an environment variable read in
the container, so a process without it (e.g. the AtomRL trainer) is untouched.
"""

import atexit
import json
import os
import time
from pathlib import Path

import torch

LOG = os.environ.get("KL_CSA_PF_LOG")
LOG = Path(LOG) / f"pf29-hook-{os.getpid()}.log" if LOG else None
_count = {}


def _log(msg):
    if LOG is None:
        return
    with open(LOG, "a") as f:
        f.write(f"{time.time():.3f} {msg}\n")


def install(mod):
    import split_csa

    orig = mod._sparse_attn_v4_paged_2src_triton
    assert (
        os.environ.get("KL_CSA_SPLITS") == "1"
    ), "pf only replaces the KL_CSA_SPLITS=1 kernel"

    def wrapped(q, unified_kv, ip, pp, kv, ie, pe, sink, scale, out=None):
        if not torch.cuda.is_current_stream_capturing():
            return orig(q, unified_kv, ip, pp, kv, ie, pe, sink, scale, out=out)
        T = int(q.shape[0])
        if T not in _count:
            _log(
                f"swap first T={T} qstride={tuple(q.stride())} out={None if out is None else tuple(out.stride())}"
            )
        _count[T] = _count.get(T, 0) + 1
        ip, pp, ie, pe = (x.to(torch.int32).contiguous() for x in (ip, pp, ie, pe))
        return split_csa.csa_prefetch(
            q, unified_kv, ip, pp, kv, ie, pe, sink, scale, out=out, variant="pf"
        )

    mod._sparse_attn_v4_paged_2src_triton = wrapped
    atexit.register(lambda: _log(f"swapped {json.dumps(_count, sort_keys=True)}"))
    _log(
        f"installed pf pid={os.getpid()} module={mod.__file__} split_csa={split_csa.__file__}"
    )
