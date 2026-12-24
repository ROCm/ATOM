# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in byte check of every registered region for DeepSeek-V4.1 PD on the SGLang
plugin.

``ATOM_V41_PD_VERIFY_DIR`` must name the same local directory on P and D and
the check runs for the requests that arrive while ``<dir>/ENABLE`` exists (so one
server start can serve checked and unchecked requests). Per request and rank each
side writes ``<room>.tp<rank>.<role>.json`` with a SHA-256 per registered region
(a page region over the request's pages, a slot region over its STATE slot).
``ATOM_V41_PD_VERIFY_MODE``:

- ``sync`` (default): the prefill side hashes before its last send, after a device
  sync; the decode side hashes after the transfer completed and before the first
  decode, and compares at once. The sync orders the send, so this mode does not
  test the ordering of the transfer against the forward.
- ``late``: no sync before the send. The prefill side records the request's page
  ids and slot at the send and hashes at transfer completion; the decode side
  hashes on receipt; the two sets of files are compared offline (same room and
  rank). A send that raced the forward shows as a mismatch.

The check synchronizes and copies to the host: never for performance runs.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from pathlib import Path

from atom.plugin.sglang.deepseek_v41_pd import pd_regions

logger = logging.getLogger("atom")

PD_VERIFY_ENV = "ATOM_V41_PD_VERIFY_DIR"
PD_VERIFY_MODE_ENV = "ATOM_V41_PD_VERIFY_MODE"


def _hash_rows(tensor, rows):
    import torch

    selected = tensor.index_select(0, rows.to(tensor.device)).contiguous()
    raw = selected.view(torch.uint8).cpu().numpy().tobytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def region_records(pool, pages, slot):
    """Per registered region, the hash of this request's rows: its pages for a
    page region, its STATE slot for a slot region."""
    import torch

    kv, state = pd_regions(pool.atom_cache)
    page_rows = pages.to(torch.int64)
    slot_rows = torch.tensor([int(slot)], dtype=torch.int64)
    records = {}
    for name, t in kv:
        records[name] = _hash_rows(t, page_rows)
    for name, t in state:
        records[f"slot.{name}"] = _hash_rows(t, slot_rows)
    return records


def verify_enabled() -> bool:
    """The byte check runs while ``<ATOM_V41_PD_VERIFY_DIR>/ENABLE`` exists, so one
    server start can serve checked and unchecked requests (create or remove the
    file; a request is checked on both sides only if it was on the prefill side)."""
    root = os.environ.get(PD_VERIFY_ENV)
    return bool(root) and os.path.exists(os.path.join(root, "ENABLE"))


def verify_mode() -> str:
    mode = os.environ.get(PD_VERIFY_MODE_ENV, "sync")
    if mode not in ("sync", "late"):
        raise ValueError(f"{PD_VERIFY_MODE_ENV} must be sync or late, got {mode!r}")
    return mode


def write_record(root, role, room, rank, tokens, pages, slot, records, **extra) -> dict:
    """One request's hashes on one side of one rank, as ``<room>.tp<rank>.<role>.json``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    result = {
        "bootstrap_room": int(room),
        "rank": int(rank),
        "role": role,
        "prompt_tokens": int(tokens),
        "pages": [int(x) for x in pages],
        "slot": int(slot),
        "records": records,
        **extra,
    }
    destination = root / f"{int(room)}.tp{int(rank)}.{role}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1) + "\n")
    temporary.replace(destination)
    return result


def verify_request(scheduler, req, role):
    """Hash this request's regions and write them (see ``write_record``).

    sync mode, prefill side: before the send, after a device sync. Decode side,
    either mode: after the transfer completed and before the first decode (the
    sync waits for the destination writes). In sync mode the decode side also
    compares with the prefill side's file at once."""
    import torch
    from sglang.srt.disaggregation.checksum import (
        is_health_check_req,
        page_indices_for_request,
    )
    from sglang.srt.disaggregation.utils import _is_fake_transfer
    from sglang.srt.runtime_context import get_parallel

    if is_health_check_req(req) or _is_fake_transfer(req):
        return
    mode = verify_mode()
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    pages = page_indices_for_request(scheduler, req, len(req.origin_input_ids))
    torch.cuda.synchronize()
    records = region_records(pool, pages, req.kv.req_pool_idx)
    rank = get_parallel().tp_rank
    root = os.environ[PD_VERIFY_ENV]
    extra = {}
    if role == "decode" and mode == "sync":
        recorded = Path(root) / f"{int(req.bootstrap_room)}.tp{rank}.prefill.json"
        if not recorded.exists():
            return  # the prefill side did not check this request
        expected = json.loads(recorded.read_text())
        extra["mismatches"] = [
            k for k in records if records[k] != expected["records"].get(k)
        ]
        extra["matched"] = records == expected["records"]
    result = write_record(
        root,
        role,
        req.bootstrap_room,
        rank,
        len(req.origin_input_ids),
        pages.cpu().tolist(),
        req.kv.req_pool_idx,
        records,
        mode=mode,
        **extra,
    )
    if role == "decode" and mode == "sync":
        if not result["matched"]:
            # Reported, not raised: the run goes on and the files name the regions.
            logger.error(
                "ATOM V4.1 PD byte MISMATCH room=%s rank=%s regions=%s",
                req.bootstrap_room,
                rank,
                result["mismatches"],
            )
        else:
            logger.info(
                "ATOM V4.1 PD byte check ok: room=%s rank=%s regions=%d bytes=%d",
                req.bootstrap_room,
                rank,
                len(records),
                sum(x["bytes"] for x in records.values()),
            )


def compare_records(root, since=0.0) -> dict:
    """Pair the prefill and decode files of ``root`` by (room, rank) and compare
    their region hashes (the offline comparison of the late mode; sync mode
    already compared on the decode side). ``since``: only files modified at or
    after that epoch time. Returns the counts and the mismatching pairs."""
    root = Path(root)
    records = {}
    for role in ("prefill", "decode"):
        found = {}
        for f in root.glob(f"*.{role}.json"):
            if f.stat().st_mtime < since:
                continue
            j = json.loads(f.read_text())
            found[(j["bootstrap_room"], j["rank"])] = j
        records[role] = found
    prefill, decode = records["prefill"], records["decode"]
    mismatching = []
    for key in sorted(set(prefill) & set(decode)):
        a, b = prefill[key]["records"], decode[key]["records"]
        bad = sorted(r for r in set(a) | set(b) if a.get(r) != b.get(r))
        if bad:
            mismatching.append(
                {
                    "room": key[0],
                    "rank": key[1],
                    "tokens": prefill[key]["prompt_tokens"],
                    "regions": bad,
                }
            )
    return {
        "prefill": len(prefill),
        "decode": len(decode),
        "pairs": len(set(prefill) & set(decode)),
        "mismatching": mismatching,
        "unpaired_prefill": sorted(set(prefill) - set(decode)),
        "unpaired_decode": sorted(set(decode) - set(prefill)),
    }


# prefill side: per request id, what the late check needs
_LATE = {}


def note_send(scheduler, req) -> None:
    """At the last chunk's send. Late mode: remember the pages and slot (device
    index ops queued behind the forward, no sync, the send is not delayed)."""
    from sglang.srt.disaggregation.checksum import (
        is_health_check_req,
        page_indices_for_request,
    )
    from sglang.srt.disaggregation.utils import _is_fake_transfer

    if is_health_check_req(req) or _is_fake_transfer(req):
        return
    tokens = len(req.origin_input_ids)
    if verify_enabled() and verify_mode() == "late":
        pages = page_indices_for_request(scheduler, req, tokens)
        _LATE[req.rid] = (
            int(req.bootstrap_room),
            tokens,
            pages,
            int(req.kv.req_pool_idx),
        )


def flush_done(scheduler, done_reqs) -> None:
    """After the inflight queue returned the requests whose transfer finished:
    late mode hashes and writes their regions (the pages are still intact: no
    forward has run since they were released)."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    rank = get_parallel().tp_rank
    late = [r for r in done_reqs if r.rid in _LATE]
    if late:
        torch.cuda.synchronize()
        pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
        for r in late:
            room, tokens, pages, slot = _LATE.pop(r.rid)
            records = region_records(pool, pages, slot)
            write_record(
                os.environ[PD_VERIFY_ENV],
                "prefill",
                room,
                rank,
                tokens,
                pages.cpu().tolist(),
                slot,
                records,
                mode="late",
            )


def install_verify_hooks() -> None:
    """The prefill and decode scheduler hooks of the byte check."""
    if not os.environ.get(PD_VERIFY_ENV):
        return
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    original_send = SchedulerDisaggregationPrefillMixin.send_kv_chunk
    if getattr(original_send, "_atom_v41_hooks", False):
        return
    original_poll = (
        SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue
    )
    original_verify = getattr(
        SchedulerDisaggregationDecodeMixin, "_verify_kv_checksums", None
    )
    verify_mode()
    if original_verify is None:
        raise RuntimeError(
            f"{PD_VERIFY_ENV} needs SGLang's _verify_kv_checksums hook, which "
            "this SGLang lacks; unset it"
        )

    @functools.wraps(original_send)
    def send(self, req, last_chunk=False, end_idx=None):
        if last_chunk:
            if verify_enabled() and verify_mode() == "sync":
                verify_request(self, req, "prefill")
            note_send(self, req)
        return original_send(self, req, last_chunk=last_chunk, end_idx=end_idx)

    @functools.wraps(original_poll)
    def poll(self, rids_to_check=None):
        done = original_poll(self, rids_to_check)
        if done:
            flush_done(self, done)
        return done

    send._atom_v41_hooks = True
    SchedulerDisaggregationPrefillMixin.send_kv_chunk = send
    SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue = poll

    @functools.wraps(original_verify)
    def verify(self, batch):
        original_verify(self, batch)
        if verify_enabled():
            for req in batch.reqs:
                verify_request(self, req, "decode")

    SchedulerDisaggregationDecodeMixin._verify_kv_checksums = verify


if __name__ == "__main__":
    import sys

    result = compare_records(sys.argv[1])
    print(
        json.dumps(
            {k: v if k != "mismatching" else v[:5] for k, v in result.items()}, indent=1
        )
    )
    sys.exit(
        0
        if result["pairs"]
        and not result["mismatching"]
        and not result["unpaired_prefill"]
        and not result["unpaired_decode"]
        else 1
    )
