# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Defaults of the KV-store save admission budget.

Internal tuning constants, deliberately not environment variables: a save that
has been emitted pins its source blocks (a refcount lease taken when the
request finishes, or a late-save re-acquire) until every TP rank has copied
them. The store drains saves far slower than a busy long-turn workload produces
them, so without a bound the queued saves pin most of the KV pool and decode
cannot append a page (`blocked_by_pinned_save`).
"""

# Largest share of the KV pool that unfinished saves may pin at once. A save
# that would push the total over it is held back (its watermark does not
# advance, so it is emitted later or taken over by the late save of the
# finished request). A single save larger than the whole budget is still
# emitted, but only while nothing else is pinned. Lazy saves have bounds of their own
# instead (`mooncake_store.lazy_save`).
SAVE_PIN_FRACTION = 0.20
# A budget below this many blocks (16k tokens of 64) is meaningless: smaller
# than one prefill chunk's save. It also keeps toy pools out of the rule.
SAVE_PIN_MIN_BLOCKS = 256
# Saves in flight at once (one per request at most). None: unbounded; the pin
# budget alone limits them.
MAX_PENDING_SAVES = None
# A finished request's unsaved tail that stayed over budget this long is
# dropped (its blocks are most likely evicted by then anyway), so a backlog of
# held-back tails never grows without bound.
STALE_HELD_SAVE_S = 120.0
