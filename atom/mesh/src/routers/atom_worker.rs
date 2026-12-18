// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What every way to an ATOM worker shares. The token bridge to a Python-owned
//! engine (`atom_bridge`, the `python` feature) and ATOM workers over gRPC
//! (`grpc::engine::atom`) read a request's session from the same headers, refuse
//! the same requests and name the engine's finish reasons alike. It lives
//! outside the bridge so that a build without the bridge has it.

use axum::http::HeaderMap;

use crate::routers::{
    prepare::generation_payload::GenerationPayload, token_handle::token_chunk::FinishReason,
};

/// The session headers, in the OpenAI server's order of preference.
const SESSION_HEADERS: [&str; 3] = ["x-dynamo-session-id", "x-session-id", "x-correlation-id"];

/// A request's DP session and parent session ids from its headers.
pub(crate) fn session_ids(headers: &HeaderMap) -> (Option<String>, Option<String>) {
    let parent = crate::routers::comm::header_utils::extract_parent_session_id(Some(headers));
    (
        dp_session_id(Some(headers)).map(str::to_string),
        parent.map(str::to_string),
    )
}

/// A request's DP session id: its first non-empty session header.
pub(crate) fn dp_session_id(headers: Option<&HeaderMap>) -> Option<&str> {
    let headers = headers?;
    SESSION_HEADERS.iter().find_map(|name| {
        headers
            .get(*name)
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty())
    })
}

/// Why an ATOM worker cannot serve `payload`, over the bridge or gRPC alike, rather
/// than drop what it asks for.
pub(crate) fn unserved(payload: &GenerationPayload) -> Option<&'static str> {
    let logprob = &payload.logprob;
    let refused = [
        (
            logprob.return_logprob
                || logprob.logprob_start_len >= 0
                || logprob.top_logprobs_num > 0
                || !logprob.token_ids_logprob.is_empty(),
            "logprobs are not served by ATOM workers yet",
        ),
        (
            (payload.stop.stop_token_ids.as_ref()).is_some_and(|ids| !ids.is_empty()),
            "stop_token_ids is not supported by ATOM workers",
        ),
        (
            payload.tool_constraints.is_some(),
            "tool_choice that constrains the output is not supported by ATOM workers yet",
        ),
        (
            payload.return_hidden_states,
            "return_hidden_states is not supported by ATOM workers",
        ),
    ];
    (refused.into_iter()).find_map(|(refuse, reason)| refuse.then_some(reason))
}

/// The engine's reason (`Sequence.leave_reason`) in OpenAI's terms, as the
/// Python server's `openai_stop_reason` maps it: a length cap is `length`,
/// and every other end -- `eos`, `stop_sequence`, `stop_<token_id>` (a model
/// with more than one EOS), `aborted`, `rejected`, `unschedulable: ...`, or
/// none -- is `stop`. Passing an unknown reason through would reach the
/// client as a `finish_reason` it does not know, and the render upgrades
/// only `stop` to `tool_calls` when the reply called a tool.
pub(crate) fn finish_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("max_tokens" | "max_new_tokens" | "length") => FinishReason::Length,
        _ => FinishReason::Stop,
    }
}
