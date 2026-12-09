# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoriIO connector hooks for non-DCP MLA to interleave-one decode.

The connector retains WRITE_DONE/RELEASE and source readiness. This adapter
negotiates every producer stage, prepares token sends, and delays its receive
reports until the shared landing receiver has finished scattering.
"""

from __future__ import annotations

import logging
import queue
import secrets
import time
from contextlib import nullcontext

import msgpack
import torch

from atom.kv_transfer.disaggregation.mooncake.landing import (
    LANDING_POOL_SLOTS,
    LANDING_SLOT_BYTES,
    MSG_LANDING_CREDIT,
    MSG_LANDING_READY,
    LandingCredits,
    LandingReceiver,
)
from atom.kv_transfer.disaggregation.moriio.landing_sender import LandingSender
from atom.kv_transfer.disaggregation.moriio.landing_transport import (
    RegisteredLanding,
    RegisteredStaging,
)
from atom.kv_transfer.disaggregation.moriio.token_relayout import (
    build_token_relayout_plan,
    destination_token_indices,
)
from atom.kv_transfer.disaggregation.staging_config import mla_landing_table_segments
from atom.kv_transfer.disaggregation.transfer_plan import RegionLayout
from atom.utils import envs, get_hf_text_config
from atom.utils.selector import attn_family

logger = logging.getLogger("atom")
TOKEN_LAYOUT_VERSION = 1
STAGING_SLOTS = 4


def token_landing_role(config) -> str | None:
    """Admit MLA rows, including K3 whose SLOT state uses the existing path."""
    transfer = config.kv_transfer_config
    hf_config = getattr(config, "hf_config", None)
    if (
        str(envs.ATOM_MORIIO_MODE or transfer.get("moriio_mode", "read")).lower()
        != "write"
        or transfer.get("moriio_backend", "rdma") != "fabric"
        or hf_config is None
        or not attn_family(get_hf_text_config(hf_config)).is_mla
    ):
        return None
    dcp = int(getattr(config, "decode_context_parallel_size", 1) or 1)
    if transfer.get("kv_role", "kv_producer") == "kv_producer":
        return "producer" if dcp == 1 and envs.ATOM_PD_MLA_STAGING else None
    interleave = int(getattr(getattr(config, "dcp_config", None), "interleave_size", 1))
    if dcp > 1 and interleave == 1 and envs.ATOM_PD_MLA_LANDING:
        return "consumer"
    return None


def token_landing_reserve_bytes(config) -> int:
    role = token_landing_role(config)
    if role == "producer":
        return STAGING_SLOTS * LANDING_SLOT_BYTES
    if role == "consumer":
        return (
            LANDING_POOL_SLOTS * LANDING_SLOT_BYTES
            + 24 * mla_landing_table_segments(config)
        )
    return 0


class TokenLanding:
    """One connector's token data path; no independent worker or scheduler."""

    def __init__(self, connector, metadata):
        self.connector = connector
        self.sender = self.receiver = self.registered = None
        self._waiting = {}
        self._peers = {}
        self._approved = set()
        self._active = {}
        self._finished = {}
        self._outgoing = queue.SimpleQueue()
        role = token_landing_role(connector._config)
        if role is None:
            return
        views = connector._page_views
        if not views or any(not view.is_contiguous() for view in views):
            raise ValueError("MoriIO token landing requires contiguous MLA PAGE views")
        device = views[0].device
        # Normal torch allocations do not necessarily export a fabric handle.
        from atom.kv_transfer.disaggregation.moriio.fabric import (
            desc_fabric_info,
            fabric_state_pool,
        )

        context = fabric_state_pool() if connector.use_fabric else nullcontext()
        with context:
            if role == "producer":
                pool = torch.empty(
                    STAGING_SLOTS * LANDING_SLOT_BYTES, dtype=torch.uint8, device=device
                )
                staging = RegisteredStaging(connector.moriio_wrapper, pool)
                self.sender = LandingSender(
                    staging, LANDING_SLOT_BYTES, LandingCredits()
                )
                descriptor = staging.descriptor
            else:
                identity = {
                    "decode_host": connector.local_ip,
                    "decode_handshake_port": connector.base_handshake_port,
                    "decode_tp_rank": connector.tp_rank,
                    "decode_dp_rank": connector.dp_rank,
                }
                self.receiver = LandingReceiver(
                    device=device.index,
                    pool_slots=LANDING_POOL_SLOTS,
                    slot_bytes=LANDING_SLOT_BYTES,
                    units_per_page=connector.kv_cache_block_size,
                    consumer_key=connector._write_engine_id(identity),
                    region_bases=[r.base for r in connector._page_regions],
                    region_block_bytes=[r.unit for r in connector._page_regions],
                    region_indices=list(range(len(views))),
                    send=self._send,
                    finish=self._finish_receive,
                    table_segments=mla_landing_table_segments(connector._config),
                )
                self.registered = RegisteredLanding(
                    connector.moriio_wrapper, self.receiver
                )
                descriptor = self.registered.descriptor
        if connector.use_fabric and not desc_fabric_info(descriptor)[0]:
            raise RuntimeError("MoriIO token pool has no fabric handle")
        metadata.token_layout_version = TOKEN_LAYOUT_VERSION
        metadata.dcp_size = connector.dcp_size
        if self.receiver is not None:
            metadata.landing_desc = descriptor
            metadata.landing_epoch = self.receiver.epoch
            metadata.landing_slot_bytes = LANDING_SLOT_BYTES
            metadata.landing_pool_slots = LANDING_POOL_SLOTS
            self.receiver.start()

    def _send(self, address: str, parts: list):
        # Receiver callbacks run on its scatter and listener threads. The
        # connector worker owns these sends and the wrapper's socket cache.
        self._outgoing.put((address, parts))

    def defer(self, req_id, meta) -> bool:
        """Preflight every PP producer before issuing any token WRITE_REQ."""
        if self.receiver is None:
            return False
        if req_id in self._approved:
            self._approved.remove(req_id)
            return False
        c = self.connector
        stages = max(1, int(getattr(meta, "remote_pp_size", 1) or 1))
        tp_size = int(meta.tp_size or 0) or c.tp_size
        rank = c._peer_tp_rank(tp_size)
        peers = []
        for stage in range(stages):
            host, port = c._producer_stage_address(meta, stage, stages, rank, tp_size)
            key = f"{host}:{port}:token"
            future = self._peers.get(key)
            if future is None:
                # port already includes DP/TP/PP offsets; add no second offset.
                future = c._handshake_executor.submit(
                    c._execute_handshake, host, port, tp_size, key, 0, 0
                )
                self._peers[key] = future
            peers.append((key, future))
        self._waiting[req_id] = (meta, peers, time.monotonic() + c._handshake_timeout_s)
        return True

    def poll(self):
        c = self.connector
        outgoing = []
        while True:
            try:
                outgoing.append(self._outgoing.get_nowait())
            except queue.Empty:
                break
        for address, parts in outgoing:
            host, port = address.rsplit(":", 1)
            try:
                c.moriio_wrapper.send_message(parts, host, int(port))
            except Exception:
                # Delivery can be uncertain. A repeated credit could free a
                # later lease of the same slot; retain capacity loss instead.
                logger.exception("MoriIO token CREDIT delivery is uncertain")
        for req_id, (meta, peers, deadline) in list(self._waiting.items()):
            if not all(f.done() for _, f in peers) and time.monotonic() < deadline:
                continue
            del self._waiting[req_id]
            try:
                for key, future in peers:
                    if not future.done():
                        raise TimeoutError("token-layout producer preflight timed out")
                    future.result()
                    peer = c.remote_moriio_metadata[key]
                    if (
                        peer.token_layout_version != TOKEN_LAYOUT_VERSION
                        or peer.dcp_size != 1
                    ):
                        raise ValueError(
                            f"producer {key} does not support token-row landing"
                        )
            except Exception:
                logger.exception("req %s: token-layout preflight failed", req_id)
                for key, future in peers:
                    if future.done():
                        self._peers.pop(key, None)
                c._fail_before_transfer(req_id, meta)
                continue
            self._approved.add(req_id)
            c._request_write(req_id, meta)
        if self.receiver is not None:
            self.receiver.sweep()

    def begin(self, req_id, src, dst, stage_addresses):
        """All offers precede begin, and begin precedes the first WRITE_REQ."""
        offers = {
            stage: self.registered.offer(address, len(stage_addresses))
            for stage, address in stage_addresses.items()
        }
        if any(offer is None for offer in offers.values()):
            raise ValueError("Every producer stage needs a token landing partition")
        c = self.connector
        nonce = secrets.randbits(56)
        fields = {
            "token_layout_version": TOKEN_LAYOUT_VERSION,
            "decode_dcp_size": c.dcp_size,
            "decode_dcp_rank": c.dcp_rank,
            "decode_dcp_interleave": c.dcp_interleave,
            "write_nonce": nonce,
        }
        plan = build_token_relayout_plan(
            {**fields, "src_block_ids": src, "dst_block_ids": dst},
            [],
            c.kv_cache_block_size,
            source_dcp_size=1,
        )
        active = {
            "nonce": nonce,
            "plan": plan,
            "stages": tuple(stage_addresses),
            "reports": {},
        }
        self.receiver.begin(req_id, nonce, dst, stage_addresses)
        self._active[req_id] = active
        return fields, offers

    def write(self, request, engine_id):
        c = self.connector
        if (
            self.sender is None
            or request.get("token_layout_version") != TOKEN_LAYOUT_VERSION
        ):
            raise ValueError("Token request reached a producer without token landing")
        peer = c.remote_moriio_metadata[engine_id]
        offer = request["token_landing"]
        if (
            peer.token_layout_version != TOKEN_LAYOUT_VERSION
            or offer["descriptor"] != peer.landing_desc
            or offer["epoch"] != peer.landing_epoch
            or offer["slot_bytes"] != peer.landing_slot_bytes
            or offer["pool_slots"] != peer.landing_pool_slots
        ):
            raise ValueError("Token offer differs from the consumer handshake")
        remote = c._remote_regions(engine_id, c._page_regions, c._page_consumer_indices)
        if len(set(request["dst_block_ids"])) != len(request["dst_block_ids"]):
            raise ValueError("Token landing destination pages overlap")
        for local, other in zip(c._page_regions, remote):
            for block in request["src_block_ids"]:
                local.offset(int(block))
            for block in request["dst_block_ids"]:
                other.offset(int(block))
        targets = c._page_consumer_indices
        layouts = [
            RegionLayout(
                i, i if targets is None else targets[i], 0, local.unit, other.unit
            )
            for i, (local, other) in enumerate(zip(c._page_regions, remote))
        ]
        plan = build_token_relayout_plan(
            request, layouts, c.kv_cache_block_size, source_dcp_size=c.dcp_size
        )
        source = {
            i: view.view(torch.uint8).reshape(-1)
            for i, view in enumerate(c._page_views)
        }
        indices = torch.as_tensor(plan.source_units, device=c._page_views[0].device)
        if c._verify_kv:
            request["token_page_digest"] = self._digests(
                plan, source, indices, source=True
            )
        port = int(request["decode_handshake_port"]) + (
            int(request.get("decode_dp_rank", 0)) * int(request["decode_tp_size"])
            + int(request["decode_tp_rank"])
        )

        def send_ready(data):
            c.moriio_wrapper.send_message(
                [MSG_LANDING_READY, msgpack.dumps(data)], request["decode_host"], port
            )

        status = self.sender.submit(
            peer=engine_id,
            offer=offer,
            decode_req_id=request["decode_req_id"],
            write_nonce=request["write_nonce"],
            pp_rank=c.pp_rank,
            plan=plan,
            source_regions=source,
            source_indices=indices,
            send_ready=send_ready,
            deadline=request.get("deadline"),
        )
        request["_token_send"] = status
        request["_token_plan"] = plan
        return [status]

    def _digests(self, plan, views, indices, *, source):
        c = self.connector
        terms = {}
        for region in plan.regions:
            rid = region.source_region if source else region.target_region
            rows = views[rid].view(torch.uint8).reshape(-1, region.gather.unit_bytes)
            terms[str(region.target_region)] = int(c._token_select_sum(rows, indices))
        return {"rows": int(indices.numel()), "regions": terms}

    def report(self, request, report):
        if "token_layout_version" not in request:
            return
        status = request.get("_token_send")
        report.update(
            token_layout_version=TOKEN_LAYOUT_VERSION,
            write_nonce=request["write_nonce"],
            landed_slots=[] if status is None else status.landed_slots,
            started_writes=bool(request.get("_state_writes_started"))
            or (False if status is None else status.started_writes),
        )
        if report["ok"] and "token_page_digest" in request:
            report["token_page_digest"] = request["token_page_digest"]

    def on_done(self, report) -> bool:
        req_id = report["decode_req_id"]
        active = self._active.get(req_id)
        if active is None:
            if report.get("token_layout_version") != TOKEN_LAYOUT_VERSION:
                return False
            if self.receiver is not None:
                self.receiver.stage_done(
                    req_id,
                    int(report.get("pp_rank", 0)),
                    report.get("write_nonce"),
                    bool(report["ok"]),
                    report.get("landed_slots", []),
                    bool(report.get("started_writes", True)),
                )
            return True
        nonce, stage = report.get("write_nonce"), int(report.get("pp_rank", 0))
        if nonce != active["nonce"] or stage not in active["stages"]:
            return True
        active["reports"].setdefault(stage, report)
        self.receiver.stage_done(
            req_id,
            stage,
            nonce,
            bool(report["ok"]),
            report.get("landed_slots", []),
            bool(report.get("started_writes", True)),
        )
        return True

    def unasked(self, req_id, stage):
        active = self._active[req_id]
        self.on_done(
            {
                "decode_req_id": req_id,
                "pp_rank": stage,
                "write_nonce": active["nonce"],
                "ok": False,
                "landed_slots": [],
                "started_writes": False,
            }
        )

    def _finish_receive(self, req_id, failed, started_writes):
        active = self._active.pop(req_id, None)
        if active is None:
            return
        self._finished[req_id] = active
        for stage in active["stages"]:
            report = active["reports"].get(stage, {})
            self.connector._record_write_report(
                req_id,
                not failed and bool(report.get("ok")),
                report.get("state_digest"),
                stage=stage,
            )

    def expire(self, req_id) -> bool:
        active = self._active.get(req_id)
        if active is None:
            return False
        # Called only after the connector's deadline plus failed-write hold.
        # It keeps ownership of direct KDA writes and applies its failure
        # hold again to the failed report. This gate additionally drains KV
        # scatter and prevents a late READY from touching recycled pages.
        self.receiver.cancel(req_id, active["nonce"])
        return True

    def dispatch(self, message, data) -> bool:
        if message == MSG_LANDING_READY and self.receiver is not None:
            self.receiver.on_ready(data)
            return True
        if message == MSG_LANDING_CREDIT and self.sender is not None:
            self.sender.credits.release(data["consumer"], data["epoch"], data["slots"])
            return True
        return False

    def verify(self, req_id) -> bool:
        active = self._finished.pop(req_id, None)
        if active is None:
            return False
        c = self.connector
        plan = active["plan"]
        indices = torch.as_tensor(
            destination_token_indices(plan), device=c._page_views[0].device
        )
        expected, duplicate, wrong_rows = {}, set(), False
        for report in active["reports"].values():
            digest = report.get("token_page_digest", {})
            wrong_rows |= digest.get("rows") != indices.numel()
            for rid, value in digest.get("regions", {}).items():
                rid = int(rid)
                if rid in expected:
                    duplicate.add(rid)
                expected[rid] = int(value)
        actual = {}
        for rid, view in enumerate(c._page_views):
            width = c._page_regions[rid].unit // c.kv_cache_block_size
            actual[rid] = int(
                c._token_select_sum(view.view(torch.uint8).reshape(-1, width), indices)
            )
        mismatch = [rid for rid, value in actual.items() if expected.get(rid) != value]
        extra = set(expected) - set(actual)
        if mismatch or extra or duplicate or wrong_rows:
            logger.error(
                "[moriio-verify] req %s token PAGE mismatch/missing=%s extra=%s duplicate=%s row_count=%s",
                req_id,
                mismatch,
                sorted(extra),
                sorted(duplicate),
                not wrong_rows,
            )
        else:
            logger.info(
                "[moriio-verify] req %s: all %d token PAGE regions and %d transferred rows match",
                req_id,
                len(actual),
                indices.numel(),
            )
        return True

    def forget(self, req_id):
        self._finished.pop(req_id, None)
