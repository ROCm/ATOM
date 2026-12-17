# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 index buffers, one set a deployment: the standalone indexer's
(``indexer.MonoIndexer``) on the native layers' steps, and views of them for
the mono layers' runner (``runner.V41MonoDecodeRunner``) on theirs -- a step
runs one path or the other, and both scratches live within a step.

Allocated at model installation, before warmup and KV sizing, so both PyTorch
and uncached allocations are included in the measured non-KV footprint. Sized
by the deployment's ``KeyPlan`` (``indexer_plan``): ``rows`` the widest step
(``build.MAX_ROWS`` 384, a DP attention rank's ``build.DP_MAX_ROWS`` 192).
``ilog`` (fp32, a row's every key) is the large one: ``rows`` x
``max_model_len`` x 4 bytes (~1.6 GB at 384 rows and a 1M context, ~0.8 GB at
192), ``ibmax`` an eighth of it.
"""

import torch

from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono.dsa_indexer import build
from atom.mono.dsa_indexer import plan as ip
from atom.mono.runtime.uncached import uncached_bytes


class IndexerWorkspace:
    def __init__(self, model, plan: KeyPlan):
        rows, width = plan.rows, plan.bound_max
        self.rows = rows
        dev = torch.device("cuda", torch.cuda.current_device())

        def scratch(kind):
            # the widest step's build of ``kind``, as the indexer keys it
            return uncached_bytes(build.scratch_bytes(plan.kind_key(kind, rows)), dev)

        kinds = plan.kinds()
        self.scratch = scratch("indexer")
        self.local_scratch = scratch("reindex") if "reindex" in kinds else None
        self.full_scratch = scratch("full") if "full" in kinds else None
        self.ilog = torch.empty(rows, width, device=dev, dtype=torch.float32)
        self.ibmax = torch.empty(
            rows, ip.blocks(width), device=dev, dtype=torch.float32
        )
        self.selected = {
            b.attn.indexer.spec.layer_id: torch.empty(
                rows, ip.TOPK, device=dev, dtype=torch.int32
            )
            for b in model.layers
            if b.attn.indexer is not None
        }
        self.iq = uncached_bytes(rows * ip.HEADS * ip.DIM // 2, dev).view(
            rows, ip.HEADS, ip.DIM // 2
        )
        self.iqs = uncached_bytes(rows * ip.QS_BYTES, dev).view(rows, ip.QS_BYTES)
        self.iw = (
            uncached_bytes(rows * ip.HEADS * 4, dev)
            .view(torch.float32)
            .view(rows, ip.HEADS)
        )

    def logits(self, rows: int, width: int):
        """The first ``rows`` rows of the logits and block maxima, for a
        runner of ``width``-column rows (the mono layers': the same width)."""
        assert rows <= self.rows and width == self.ilog.shape[1], (rows, width)
        return self.ilog[:rows], self.ibmax[:rows]
