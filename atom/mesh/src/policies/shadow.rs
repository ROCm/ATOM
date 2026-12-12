// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A shadow policy: a second policy that is asked for its pick on every selection
//! of a pool's live policy and decides nothing.
//!
//! It answers "on the real state, whom would another policy have chosen", so a
//! policy can be compared with the live one before it serves a request. It does not
//! answer what the state would have become under it: every request still goes where
//! the live policy sends it.
//!
//! [`ShadowedPolicy`] stands in the pool's place for the live policy:
//!
//! - **Same question.** The shadow is asked through
//!   [`LoadBalancingPolicy::evaluate`] with the candidates and the
//!   [`SelectWorkerInfo`] the live policy gets (loads, session headers), before the
//!   live policy selects: both see the state as that selection finds it. Its routing
//!   text and tokens are the live policies': nothing is prepared for the shadow
//!   alone, so a request costs what it costs without one. Where the live policies
//!   have no input the shadow routes by, or tokens encoded another way
//!   ([`ShadowInputs`]), it is asked without, and the pick says so
//!   ([`ShadowPick::without`]).
//! - **No side effect.** `evaluate` writes nothing: no load is charged, no session
//!   bound, nothing predicted in the KV event index, no round-robin step, no tree
//!   insertion, no worker or metric counted. What the live policies are given is
//!   their own ask alone ([`ShadowedPolicy::needs_request_text`] and the token hooks
//!   answer for the live policy), so they size and charge a prompt as without a
//!   shadow.
//! - **Its state follows the real placement.** The shadow is a policy instance of
//!   its own, built as the live policy of its name would be. It hears every live
//!   selection ([`LoadBalancingPolicy::follow_selection`]), dispatch
//!   ([`LoadBalancingPolicy::follow_dispatch`]), failure and completion, and takes
//!   the live placement for its own: a session table binds the session where the
//!   live policy placed it, a tree learns the text on the worker that got it, a
//!   round-robin position moves on. Only its own state changes by that.
//!
//! The pick comes back in [`RouteDecision::shadow`], where the placement layer
//! counts it against the live one. While the request's decisions are recorded, so
//! that the live policy is given a [`CandidateSink`], the shadow weighs into a sink
//! of its own, and the pick carries each policy's cost of the worker it chose.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;

use super::{
    CandidateSink, LoadBalancingPolicy, RouteDecision, SelectWorkerInfo, ShadowInputs, ShadowPick,
};
use crate::core::Worker;

/// The live policy of a pool, with a shadow policy beside it (see the module docs).
/// It reports itself as the live policy: its name, what it needs of a request, and
/// what it downcasts to.
#[derive(Debug)]
pub struct ShadowedPolicy {
    live: Arc<dyn LoadBalancingPolicy>,
    shadow: Arc<dyn LoadBalancingPolicy>,
}

impl ShadowedPolicy {
    pub fn new(live: Arc<dyn LoadBalancingPolicy>, shadow: Arc<dyn LoadBalancingPolicy>) -> Self {
        Self { live, shadow }
    }
}

#[async_trait]
impl LoadBalancingPolicy for ShadowedPolicy {
    async fn select_with_decision(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        // The shadow's request: the live policy's, without the tokens where they are
        // not encoded as the shadow routes by them, and with a sink of its own for the
        // candidates it weighs while the live policy has one (none while nothing is
        // recorded).
        let weighed = info.candidates.map(|_| CandidateSink::default());
        let tokens = info.tokens.filter(|_| !info.shadow.other_encoding);
        let by_tokens = self.shadow.needs_tokens() || self.shadow.wants_tokens();
        let without = if by_tokens && tokens.is_none_or(<[u32]>::is_empty) {
            Some("tokens")
        } else if self.shadow.needs_request_text() && info.request_text.is_none_or(str::is_empty) {
            Some("text")
        } else {
            None
        };
        let given = SelectWorkerInfo {
            tokens,
            candidates: weighed.as_ref(),
            shadow: ShadowInputs::default(),
            ..info.clone()
        };
        // Before the live policy selects, so that the shadow sees what it sees and not
        // what its selection leaves (a prediction of this very prompt, for one).
        let (chosen, evaluated) = self.shadow.evaluate(workers, &given).await;
        let (selected, mut decision) = self.live.select_with_decision(workers, info).await;
        if let Some(selected) = selected {
            self.shadow.follow_selection(workers, &given, selected);
        }
        let cost = |sink: Option<&CandidateSink>, picked: Option<usize>| {
            sink?.cost_of(workers.get(picked?)?.as_ref())
        };
        decision.shadow = Some(ShadowPick {
            policy: self.shadow.name(),
            chosen,
            branch: evaluated.branch,
            cost_live: cost(info.candidates, selected),
            cost_shadow: cost(weighed.as_ref(), chosen),
            without,
        });
        (selected, decision)
    }

    async fn evaluate(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> (Option<usize>, RouteDecision) {
        self.live.evaluate(workers, info).await
    }

    fn on_request_complete(&self, worker_url: &str, success: bool) {
        self.live.on_request_complete(worker_url, success);
        self.shadow.on_request_complete(worker_url, success);
    }

    fn on_dispatch(
        &self,
        pool: &'static str,
        headers: Option<&http::HeaderMap>,
        worker: &Arc<dyn Worker>,
    ) {
        self.live.on_dispatch(pool, headers, worker);
        self.shadow.follow_dispatch(pool, headers, worker);
    }

    fn on_dispatch_failed(&self, headers: Option<&http::HeaderMap>, worker: &Arc<dyn Worker>) {
        self.live.on_dispatch_failed(headers, worker);
        self.shadow.on_dispatch_failed(headers, worker);
    }

    fn name(&self) -> &'static str {
        self.live.name()
    }

    fn needs_request_text(&self) -> bool {
        self.live.needs_request_text()
    }

    fn needs_tokens(&self) -> bool {
        self.live.needs_tokens()
    }

    fn wants_tokens(&self) -> bool {
        self.live.wants_tokens()
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        self.live.update_loads(loads);
        self.shadow.update_loads(loads);
    }

    fn reset(&self) {
        self.live.reset();
        self.shadow.reset();
    }

    /// The live policy's: whoever downcasts a pool's policy means the one that routes.
    fn as_any(&self) -> &dyn std::any::Any {
        self.live.as_any()
    }
}

#[cfg(test)]
mod tests;
