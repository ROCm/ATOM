// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! A captured request: what its rows share, and the task-local the placement layer
//! and the routers reach it through, as they reach the route trace. A request that
//! is not captured has no such task-local, so each of these hooks is one read of it
//! that finds nothing.

use std::{
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    extract::{Request, State},
    http::Method,
    middleware::Next,
    response::Response,
};
use parking_lot::Mutex;

use super::{
    candidates::{list, Candidate},
    now_ms, Decision, DecisionRecorder, End, PromptBlocks, Row, SessionHash, Shadow,
};
use crate::{
    core::{Worker, UNKNOWN_MODEL_ID},
    kv_events::KvEventMonitor,
    middleware::RequestId,
    observability::metrics::{metrics_labels, schema::names},
    policies::{prompt_tokens, CandidateDetail, RouteDecision, SelectWorkerInfo},
    routers::{
        comm::header_utils::{extract_parent_session_id, extract_sticky_routing_key},
        ingress::EndpointSpec,
    },
};

tokio::task_local! {
    static CAPTURE: Arc<Capture>;
}

/// What the rows of one captured request share, and its decisions until the router
/// dispatches them.
pub(crate) struct Capture {
    recorder: Arc<DecisionRecorder>,
    request_id: String,
    session: Option<SessionHash>,
    parent_session: Option<SessionHash>,
    /// When the request entered the router.
    entered: Instant,
    progress: Mutex<Progress>,
}

/// How far a captured request got.
#[derive(Default)]
struct Progress {
    attempt: u32,
    blocks: Option<PromptBlocks>,
    /// The tokens of the prompt, if the record hashed them.
    tokens: Option<u64>,
    /// Whether the record's own threads are still to tokenize the prompt, and the
    /// rows the request offered meanwhile, which are written once they have.
    awaited: bool,
    held: Vec<Row>,
    /// The attempt's latest selection in each pool, until its leg is dispatched.
    selected: Vec<Decision>,
    /// From the request's entry to the attempt's first dispatch.
    dispatched: Option<Duration>,
    /// The status of the attempt's response, and when the router had it.
    ended: Option<(u16, u64)>,
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

/// Captures the inference requests `recorder` samples. Layered inside the request ID
/// middleware, whose ID joins a request's rows with the client's and the engines'.
pub(crate) async fn scope(
    State(recorder): State<Arc<DecisionRecorder>>,
    request: Request,
    next: Next,
) -> Response {
    match Capture::of(&recorder, &request) {
        Some(capture) => CAPTURE.scope(Arc::new(capture), next.run(request)).await,
        None => next.run(request).await,
    }
}

/// Runs `run` as the request `request_id` of `session`, if `recorder` samples it.
#[cfg(test)]
pub(super) async fn captured<F: Future>(
    recorder: &Arc<DecisionRecorder>,
    request_id: &str,
    session: Option<&str>,
    run: F,
) -> F::Output {
    let mut request = Request::post("/v1/chat/completions");
    if let Some(session) = session {
        request = request.header("x-session-id", session);
    }
    let mut request = request.body(axum::body::Body::empty()).unwrap();
    let request_id = RequestId(request_id.to_string());
    request.extensions_mut().insert(request_id);
    match Capture::of(recorder, &request) {
        Some(capture) => CAPTURE.scope(Arc::new(capture), run).await,
        None => run.await,
    }
}

/// The capture of the request this task serves, if it is captured.
pub(crate) fn current() -> Option<Arc<Capture>> {
    CAPTURE.try_with(Arc::clone).ok()
}

/// Runs `future` as part of the request this task serves, wherever it is spawned.
pub(crate) fn carry<F: Future>(future: F) -> impl Future<Output = F::Output> {
    let capture = current();
    async move {
        match capture {
            Some(capture) => CAPTURE.scope(capture, future).await,
            None => future.await,
        }
    }
}

/// Runs one attempt of the request this task serves: its rows carry `attempt`, and
/// the attempt before it, which the router retries, gets its `end` row.
pub(crate) async fn attempt<F: Future<Output = Response>>(attempt: u32, send: F) -> Response {
    let Some(capture) = current() else {
        return send.await;
    };
    {
        let mut state = capture.progress.lock();
        let retried = (attempt > 0).then(|| {
            let (status, ts_ms) = state.ended.unwrap_or((0, now_ms()));
            let row = capture.end_row(&state, status);
            End { ts_ms, ..row }
        });
        *state = Progress {
            attempt,
            blocks: state.blocks.take(),
            tokens: state.tokens,
            awaited: state.awaited,
            held: std::mem::take(&mut state.held),
            ..Progress::default()
        };
        if let Some(row) = retried {
            capture.offer(&mut state, Row::End(row));
        }
    };
    let response = send.await;
    capture.progress.lock().ended = Some((response.status().as_u16(), now_ms()));
    response
}

/// The capture of the selection a policy is about to make in `pool` for the request
/// this task serves, if the record writes the pool's legs.
pub(crate) fn selection(pool: &'static str) -> Option<Arc<Capture>> {
    use metrics_labels::{WORKER_DECODE, WORKER_PREFILL, WORKER_REGULAR};
    matches!(pool, WORKER_REGULAR | WORKER_PREFILL | WORKER_DECODE)
        .then(current)
        .flatten()
}

/// Writes the `decision` row of the leg in `pool` that the router is about to send to
/// `worker`, for the request this task serves.
pub(crate) fn dispatched(pool: &'static str, worker: &Arc<dyn Worker>) {
    let _ = CAPTURE.try_with(|capture| capture.dispatch(pool, worker.as_ref()));
}

impl Decision {
    /// Sizes the prompt by the `hashed` tokens of a request whose policies had none,
    /// and the estimate of its reuse by that size.
    fn size(&mut self, hashed: Option<u64>) {
        if self.prompt_tokens.is_none() && hashed.is_some() {
            self.prompt_tokens = hashed;
            self.prompt_tokens_est = None;
        }
        let sized = self.prompt_tokens.or(self.prompt_tokens_est);
        let reused = self.hit_ratio.zip(sized);
        self.est_cached_tokens =
            reused.map(|(ratio, tokens)| (ratio * tokens as f64).round() as u64);
    }

    /// Lists the unit the leg is sent to, if the cut left it out: as the policy
    /// weighed it, in place of the last candidate the cut let in for its rank.
    fn list_dispatched(&mut self, worker: &dyn Worker, cap: usize) {
        let listed = |candidate: &Candidate| candidate.unit == self.dispatched;
        if self.candidates_total.is_none() || self.candidates.iter().any(listed) {
            return;
        }
        let at = CandidateDetail::address(worker);
        let weighed = self.weighed.iter().find(|weighed| weighed.worker == at);
        // A unit the policy was not given has its load alone.
        let weighed = weighed.map_or_else(|| CandidateDetail::of(0, worker), |weighed| *weighed);
        if let Some(spare) = self.spare.take().filter(|_| self.candidates.len() >= cap) {
            self.candidates.remove(spare);
        }
        self.candidates.push(Candidate::of(worker, &weighed));
    }
}

impl Capture {
    fn of(recorder: &Arc<DecisionRecorder>, request: &Request) -> Option<Self> {
        let inference =
            request.method() == Method::POST && EndpointSpec::find(request.uri().path()).is_some();
        if !inference || !recorder.is_capturing() {
            return None;
        }
        let request_id = &request.extensions().get::<RequestId>()?.0;
        let headers = Some(request.headers());
        let session = extract_sticky_routing_key(headers);
        if !recorder.samples(session.unwrap_or(request_id)) {
            return None;
        }
        let hash = |key| recorder.session_hash(key);
        Some(Self {
            recorder: recorder.clone(),
            request_id: request_id.clone(),
            session: session.map(hash),
            parent_session: extract_parent_session_id(headers).map(hash),
            entered: Instant::now(),
            progress: Mutex::default(),
        })
    }

    /// The index of the workers' KV events, if the router follows them.
    pub(crate) fn kv_events(&self) -> Option<&KvEventMonitor> {
        self.recorder.kv_events.as_deref()
    }

    /// Has the record's own threads `tokenize` the request's prompt, which its
    /// policies route without tokens of, into the number of its tokens and their
    /// block hashes. The request goes on at once; the rows it offers meanwhile are
    /// written when the hashes are there, or when it is known that they will not
    /// be: `tokenize` has none, it panics, or the threads are too far behind to
    /// take the request. The request is then recorded without its chain and counted.
    pub(crate) fn tokenize_aside(
        self: &Arc<Self>,
        tokenize: impl FnOnce(&Capture) -> Option<(usize, PromptBlocks)> + Send + 'static,
    ) {
        self.progress.lock().awaited = true;
        // Dropped unrun or in a panic, the job settles the request without a chain.
        let awaited = Awaited(self.clone());
        self.recorder.aside(Box::new(move || {
            let hashed = tokenize(&awaited.0);
            awaited.0.settle(hashed);
        }));
    }

    /// Ends the wait for the request's tokens, with the `hashed` if there are any,
    /// and offers the rows that waited for them.
    fn settle(&self, hashed: Option<(usize, PromptBlocks)>) {
        let mut state = self.progress.lock();
        if !std::mem::take(&mut state.awaited) {
            return;
        }
        match hashed {
            Some((tokens, blocks)) => {
                state.blocks = Some(blocks);
                state.tokens = Some(tokens as u64);
            }
            None => metrics::counter!(names::DECISION_RECORD_ROWS_TOTAL, "result" => "untokenized")
                .increment(1),
        }
        for mut row in std::mem::take(&mut state.held) {
            if let Row::Decision(row) = &mut row {
                row.size(state.tokens);
                row.blocks = state.blocks.clone();
            }
            self.recorder.offer(row);
        }
    }

    /// Offers `row` to the writer, after the rows that wait for the request's tokens.
    /// Under the lock of the request's `state`, so that its rows keep their order.
    fn offer(&self, state: &mut Progress, row: Row) {
        match state.awaited {
            true => state.held.push(row),
            false => self.recorder.offer(row),
        }
    }

    /// Keeps the block hashes of the request's prompt for its `decision` rows, and
    /// the number of `tokens` they were hashed from.
    pub(crate) fn set_blocks(&self, tokens: usize, blocks: PromptBlocks) {
        let mut state = self.progress.lock();
        state.blocks = Some(blocks);
        state.tokens = Some(tokens as u64);
    }

    /// Keeps what `policy` decided in `pool` until the router dispatches the leg: the
    /// `candidates` as the policy weighed them if it left that in `info`, else with
    /// their load alone, and of a large pool at most the record's cap. `keep` are
    /// the candidates the row lists whatever the cap, by their index among
    /// `candidates`: the policy's pick first, then whichever else is to stand beside
    /// it (the pick of a shadow policy).
    pub(crate) fn selected(
        &self,
        pool: &'static str,
        policy: &'static str,
        candidates: &[Arc<dyn Worker>],
        keep: &[usize],
        decision: &RouteDecision,
        info: &SelectWorkerInfo<'_>,
    ) {
        let Some(chosen) = keep.first().and_then(|&chosen| candidates.get(chosen)) else {
            return;
        };
        // The prompt's tokens, if the policies placed by them; else the estimate the
        // policies sized the prompt by, its routing text's, which gives way to the
        // tokens the record hashed, if it has them when the leg is dispatched.
        let tokens = info.tokens.map(|tokens| tokens.len() as u64);
        let sized = tokens.or_else(|| prompt_tokens(info).map(|tokens| tokens as u64));
        let weighed = info.candidates.map(|sink| sink.take_among(candidates));
        let weighed = weighed.unwrap_or_default();
        let listed = list(candidates, &weighed, keep, self.recorder.max_candidates);
        // The pick of the pool's shadow policy, by the unit of the candidate it names.
        let shadow = decision.shadow.map(|pick| {
            let unit = |index: usize| Some(candidates.get(index)?.url().to_string());
            Shadow {
                policy: pick.policy,
                chosen: pick.chosen.and_then(unit),
                branch: pick.branch,
                cost_live: pick.cost_live,
                cost_shadow: pick.cost_shadow,
            }
        });
        let row = Decision {
            ts_ms: now_ms(),
            request_id: self.request_id.clone(),
            attempt: 0,
            session: self.session,
            parent_session: self.parent_session,
            model: None,
            pool,
            policy,
            branch: decision.branch,
            prompt_tokens: tokens,
            prompt_tokens_est: sized.filter(|_| tokens.is_none()),
            blocks: None,
            candidates: listed.candidates,
            candidates_total: listed.total,
            weighed: listed.total.map(|_| weighed).unwrap_or_default(),
            spare: listed.spare,
            chosen: chosen.url().to_string(),
            dispatched: String::new(),
            hit_ratio: decision.estimated_hit_ratio,
            est_cached_tokens: None,
            shadow,
        };
        let mut state = self.progress.lock();
        // A selection the router made again replaces the one it did not dispatch.
        state.selected.retain(|selected| selected.pool != pool);
        state.selected.push(row);
    }

    fn dispatch(&self, pool: &'static str, worker: &dyn Worker) {
        let mut state = self.progress.lock();
        let selected = state.selected.iter().position(|row| row.pool == pool);
        let Some(mut row) = selected.map(|selected| state.selected.swap_remove(selected)) else {
            return;
        };
        let entered = self.entered;
        state.dispatched.get_or_insert_with(|| entered.elapsed());
        row.attempt = state.attempt;
        row.blocks = state.blocks.clone();
        let model = Some(worker.model_id()).filter(|model| *model != UNKNOWN_MODEL_ID);
        row.model = model.map(str::to_string);
        row.dispatched = worker.url().to_string();
        // DP ranks keep separate KV caches: the estimate was the chosen rank's.
        if row.dispatched != row.chosen {
            row.hit_ratio = None;
            row.list_dispatched(worker, self.recorder.max_candidates);
        }
        row.size(state.tokens);
        row.weighed = Vec::new();
        self.offer(&mut state, Row::Decision(Box::new(row)));
    }

    /// Writes the request's `end` row: the `status` the client got (0 if it went
    /// away), the prompt tokens and the cached tokens that the engine which computed
    /// the prompt reported, and when the first byte of the response left the router.
    pub(crate) fn end(
        &self,
        status: u16,
        prompt_tokens: Option<u64>,
        cached_tokens: Option<u64>,
        first_byte: Option<Instant>,
    ) {
        let mut state = self.progress.lock();
        let mut row = self.end_row(&state, status);
        row.engine_cached_tokens = cached_tokens;
        row.engine_prompt_tokens = prompt_tokens;
        row.t_first_byte_ms = first_byte.map(|at| ms(at.saturating_duration_since(self.entered)));
        self.offer(&mut state, Row::End(row));
    }

    /// The `end` row of the attempt `state` is in, which ended with `status`.
    fn end_row(&self, state: &Progress, status: u16) -> End {
        End {
            ts_ms: now_ms(),
            request_id: self.request_id.clone(),
            attempt: state.attempt,
            status,
            engine_cached_tokens: None,
            engine_prompt_tokens: None,
            t_dispatch_ms: state.dispatched.map(ms),
            t_first_byte_ms: None,
        }
    }
}

/// A request whose tokens the record's own threads are to hash. However the job
/// that holds it ends, the rows that wait for the tokens are offered.
struct Awaited(Arc<Capture>);

impl Drop for Awaited {
    fn drop(&mut self) {
        self.0.settle(None);
    }
}
