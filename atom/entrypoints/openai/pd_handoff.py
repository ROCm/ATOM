# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D worker's side of the Atomesh router's handoff, for every frontend
that serves one: the OpenAI server (`api_server.py`) and the Rust frontend's
`TokenBridge`.

* `kv_transfer_info` / `server_info`: what the router reads of a worker at
  registration (its role, TP and DP sizes, chunked transfer's endpoint, the
  chunked receive it declares, and early handoff where its frontend offers
  it).
* `chunked_receive_refusal` / `check_media_handoff` (`protocol.py`): what a
  request's `kv_transfer_params` asks that this worker cannot serve, refused
  before it is enqueued.
"""

from __future__ import annotations

from typing import Any

from atom.kv_transfer.disaggregation.chunked_prefill import chunked_topology_supported
from atom.kv_transfer.disaggregation.mooncake.endpoint import (
    DEFAULT_HANDSHAKE_PORT,
    producer_endpoint,
)
from atom.model_engine.llm_engine import InputOutputProcessor

# Wire version of `early_handoff` / `chunked_receive`.
EARLY_HANDOFF_VERSION = 1


def is_chunked_receive(params: dict[str, Any] | None) -> bool:
    """A decode leg that receives its KV while its prefill still runs."""
    return bool(
        params and params.get("chunked_transfer") and params.get("do_remote_prefill")
    )


def chunked_receive_refusal(params: dict[str, Any], config: Any) -> str | None:
    """Why this decode cannot take a chunked receive, or None.

    Checked per request: chunked transfer is P's setting, and P learns D's
    DCP only from a request. A refusal must reach the router as an HTTP error
    before admission, so it cancels the waiting P request.
    """
    if not chunked_topology_supported(
        params.get("remote_tp_size", 1),
        config.tensor_parallel_size,
        config.pipeline_parallel_size,
    ):
        return "Chunked P/D requires D PP=1 and D TP a multiple of positive P TP"
    # D declares this clause in /kv_transfer_info through the same predicate
    # (`chunked_receive_capability`), so a negotiating router never sends it.
    if per_request_state_under_dcp(config):
        return "Chunked P/D does not send per-request state to a DCP decode"
    return None


def per_request_state_under_dcp(config: Any) -> bool:
    # Not checkable at startup on P: P learns D's DCP only from a request.
    return (
        config.decode_context_parallel_size > 1
        and config.hf_config.model_type
        in InputOutputProcessor._per_req_cache_model_types()
    )


def mooncake_connector(config: Any, role: str) -> dict[str, Any] | None:
    """This server's Mooncake connector config of `role`, or None."""
    from atom.kv_transfer.disaggregation.pd_producer import iter_connector_configs

    for sub, _ in iter_connector_configs(config.kv_transfer_config or {}):
        if (
            sub.get("kv_connector") == "mooncake"
            and sub.get("kv_role", "kv_producer") == role
        ):
            return sub
    return None


def mooncake_producer_endpoint(config: Any, sub: dict[str, Any]) -> dict[str, Any]:
    from atom.utils.network import get_ip

    return producer_endpoint(
        host=get_ip(),
        handshake_port=sub.get("handshake_port", DEFAULT_HANDSHAKE_PORT),
        pp_size=config.pipeline_parallel_size,
        block_size=config.kv_cache_block_size,
        dcp_size=config.decode_context_parallel_size,
    )


def chunked_receive_capability(config: Any) -> dict[str, Any]:
    """What this server declares it can receive as a chunked-transfer D.

    `accepts` covers the constraints that depend on D alone; the router adds
    the one that depends on the pair (D TP a multiple of P TP). Only the DCP
    clause is shared with the receive's own refusal
    (`per_request_state_under_dcp`, in `chunked_receive_refusal`); the PP
    rule is checked there in `chunked_topology_supported`'s form and the TP
    rule is restated in the router (`atom.rs`), so those are kept alike by
    hand.
    """
    reason = None
    if mooncake_connector(config, "kv_consumer") is None:
        reason = "no Mooncake consumer connector"
    elif config.pipeline_parallel_size != 1:
        reason = "chunked P/D requires D PP=1"
    elif per_request_state_under_dcp(config):
        reason = "chunked P/D does not send per-request state to a DCP decode"
    return {
        "version": EARLY_HANDOFF_VERSION,
        "accepts": reason is None,
        "tp_size": config.tensor_parallel_size,
        "pp_size": config.pipeline_parallel_size,
        "dcp_size": config.decode_context_parallel_size,
        "reason": reason,
    }


def resolve_kv_transfer_role(kv_cfg: dict) -> tuple[str | None, int]:
    kv_role = kv_cfg.get("kv_role")
    handshake_port = kv_cfg.get("handshake_port", DEFAULT_HANDSHAKE_PORT)
    if kv_role is not None or kv_cfg.get("kv_connector") != "multi":
        return kv_role, handshake_port

    # MultiConnector wraps the real transfer connector. Surface the producer
    # role so a P/D proxy can recognize multi[mooncake-producer + offload] as a
    # prefill node.
    fallback_role = None
    fallback_port = handshake_port
    for sub_cfg in kv_cfg.get("connectors", []):
        sub_role = sub_cfg.get("kv_role")
        if sub_role is None:
            continue
        if fallback_role is None:
            fallback_role = sub_role
            fallback_port = sub_cfg.get("handshake_port", handshake_port)
        if sub_role == "kv_producer":
            return sub_role, sub_cfg.get("handshake_port", handshake_port)
    return fallback_role, fallback_port


def kv_transfer_info(config: Any, *, offers_early_handoff: bool) -> dict[str, Any]:
    """`GET /kv_transfer_info`. `offers_early_handoff`: this frontend can
    answer a prefill at DP dispatch (the OpenAI server's NDJSON answer); the
    router asks for it per request only where it is offered."""
    kv_cfg = config.kv_transfer_config or {}
    kv_role, handshake_port = resolve_kv_transfer_role(kv_cfg)
    info = {
        "tp_size": config.tensor_parallel_size,
        "dp_size": config.parallel_config.data_parallel_size,
        "kv_role": kv_role,
        "handshake_port": handshake_port,
    }
    producer = mooncake_connector(config, "kv_producer")
    if producer is not None and producer.get("enable_chunked_transfer", False):
        # Router-chunked mode: the router dispatches P and D concurrently.
        info["chunked_transfer"] = mooncake_producer_endpoint(config, producer)
    elif offers_early_handoff:
        # Router-chunked mode takes precedence; otherwise the router may ask
        # this P for early handoff per request, for a D that can receive it.
        info["early_handoff"] = {"version": EARLY_HANDOFF_VERSION}
    if kv_role == "kv_consumer":
        info["chunked_receive"] = chunked_receive_capability(config)
    return info


def server_info(config: Any, model_name: str) -> dict[str, Any]:
    """`GET /server_info`: the router's dp-aware discovery reads ``dp_size``
    here to expand the per-DP-rank worker set."""
    return {
        "model_id": model_name,
        "served_model_name": model_name,
        "tp_size": config.tensor_parallel_size,
        "dp_size": config.parallel_config.data_parallel_size,
    }
