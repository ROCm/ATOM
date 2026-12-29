# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The verify's second launch: each slot's top-k / top-p renormalized p_f
from its tiles' statistics.

- `top_k_top_p_renorm_from_tile_stats`: the renorm launch, a slot CTA a
  slot (`renorm_slot`), and a pending slot's finish from its record and
  floor counts (`finish_pending_slot`).
- `pending_floor_helper_ctas`: the chain launch's helper CTAs, past its
  request CTAs, that count the queued slots' floors and finish them.
- `q_candidates`: a draft slot's q candidates, their logits read ahead of
  the slot's statistics, then p_f at each of them.
- `kernel_args`: the renorm kernel's arguments as tables, one for each part
  of a CTA that reads them.
"""
