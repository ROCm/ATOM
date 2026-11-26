//! The token bridge: requests go to Python's `TokenBridge`
//! (`atom/entrypoints/atomesh/token_bridge.py`), which hands their token ids
//! to LLMEngine / CoreManager; each engine step comes back in one
//! `StepSink.push`.

use std::sync::Arc;

use async_trait::async_trait;
use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use tokio::sync::oneshot;
use tracing::{debug, warn};
use xxhash_rust::xxh64::xxh64;

use super::{
    events::{
        submitted, Aborter, Admission, EventRegistry, SeqEvent, SeqEventSource, SeqFinish, Stage,
    },
    RequestExtras,
};
use crate::{
    core::placement::types::PlacementPlan,
    protocols::common::StringOrArray,
    routers::{
        grpc::engine::{DispatchContext, Dispatcher},
        prepare::generation_payload::GenerationPayload,
        token_handle::{
            engine_error::EngineError,
            token_chunk::{TokenLogprob, TokenLogprobs},
            token_handle::TokenHandle,
        },
    },
};

/// One sequence's share of an engine step, as `TokenBridge` pushes it:
/// `(key, sibling_index, new_token_ids, finished, finish_reason,
/// num_cached_tokens, handoff, logprobs)`: `handoff` a finished prefill's
/// `kv_transfer_params` as JSON, `logprobs` the engine's record of each new
/// token where the request asked for them (`EngineLogprob`).
type StepOutput = (
    u64,
    u32,
    Vec<u32>,
    bool,
    Option<String>,
    u32,
    Option<String>,
    Option<Vec<EngineLogprob>>,
);

/// A token's record as the engine writes it (`token_logprobs.TokenLogprob`):
/// `(logprob, rank, top_id_0, top_logprob_0, top_id_1, ...)`.
type EngineLogprob = Vec<f64>;

/// The rank past which the OpenAI server writes a token's logprob as
/// -9999 (`LogprobsProcessor.take_ranges`): it does not trust it as a value.
const TRUSTED_RANK: f64 = 20.0;

/// A step's records as the render reads them, each token's top candidates
/// in the engine's order.
fn token_logprobs(token_ids: &[u32], records: Vec<EngineLogprob>) -> TokenLogprobs {
    let items = token_ids
        .iter()
        .zip(records)
        .map(|(&token_id, record)| {
            let (logprob, rank) = (record.first().copied(), record.get(1).copied());
            let logprob = match (logprob, rank) {
                (Some(_), Some(rank)) if rank > TRUSTED_RANK => -9999.0,
                (Some(logprob), _) => logprob as f32,
                (None, _) => f32::NAN,
            };
            let top = record
                .get(2..)
                .unwrap_or_default()
                .chunks_exact(2)
                .filter(|pair| pair[0] >= 0.0)
                .map(|pair| (pair[0] as u32, pair[1] as f32, None))
                .collect();
            TokenLogprob {
                token_id,
                logprob,
                decoded_text: None,
                top,
            }
        })
        .collect();
    TokenLogprobs { items }
}

/// Where the engine's steps arrive. Python builds one, gives it to its
/// `TokenBridge`, and Rust finds it there (`AtomBridgeRuntime`).
#[pyclass(name = "StepSink", frozen)]
pub struct StepSink {
    pub(crate) registry: Arc<EventRegistry>,
}

#[pymethods]
impl StepSink {
    #[new]
    pub(crate) fn new() -> Self {
        Self {
            registry: Arc::new(EventRegistry::default()),
        }
    }

    /// One engine step: a `StepOutput` per request that moved.
    fn push(&self, outputs: Vec<StepOutput>) {
        for (key, index, token_ids, finished, reason, cached_tokens, handoff, records) in outputs {
            let finish = finished.then_some(SeqFinish {
                reason,
                cached_tokens,
                handoff,
            });
            let logprobs = records.map(|records| token_logprobs(&token_ids, records));
            self.registry.deliver(
                key,
                SeqEvent::Step {
                    index,
                    token_ids,
                    logprobs,
                    finish,
                },
            );
        }
    }

    /// End every open stream with an error (the engine is gone).
    fn fail_all(&self, message: &str) {
        self.registry.fail_all(message);
    }

    /// End these requests' streams with an error: a step of theirs was lost.
    fn fail(&self, keys: Vec<u64>, message: &str) {
        for key in keys {
            self.registry
                .deliver(key, SeqEvent::Failed(message.to_string()));
        }
    }
}

/// What the bridge submits besides the prompt's token ids. Fields the engine
/// has no use for (penalties, `min_p`) are dropped, as the OpenAI server
/// drops them; ones it cannot honour yet are refused (`from_payload`).
#[derive(Debug, Clone)]
pub(crate) struct BridgeRequest {
    pub request_id: String,
    pub token_ids: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub n: i32,
    pub max_tokens: Option<i32>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    /// Streamed: its inter-token latency is recorded too.
    pub stream: bool,
    /// Each output token's logprob, and its `top_logprobs` best candidates.
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub extras: RequestExtras,
}

impl BridgeRequest {
    pub(crate) fn from_payload(
        payload: &GenerationPayload,
        extras: &RequestExtras,
    ) -> Result<Self, String> {
        // A pre-tokenized prompt runs as sent, not the render of the request:
        // a decode runs the prompt its prefill ran.
        let token_ids = match &extras.prompt_token_ids {
            Some(ids) => {
                if **ids != payload.token_ids {
                    debug!(
                        request_id = %payload.request_id,
                        sent = ids.len(),
                        rendered = payload.token_ids.len(),
                        "submits the prompt ids it was sent, which differ from its own render"
                    );
                }
                ids.to_vec()
            }
            None => payload.token_ids.clone(),
        };
        let refused = [
            // The prompt the engine runs: an empty text sent with its ids is
            // not an empty prompt.
            (token_ids.is_empty(), "the prompt is empty"),
            (
                payload.stream && payload.sampling.n > 1 && !extras.is_chat,
                "streaming with n > 1 is served on /v1/chat/completions only by the ATOM Rust \
                 frontend",
            ),
            (
                payload.logprob.logprob_start_len >= 0
                    || !payload.logprob.token_ids_logprob.is_empty(),
                "prompt logprobs (logprob_start_len, token_ids_logprob) are not supported by the \
                 ATOM engine",
            ),
            (
                payload.logprob.return_logprob
                    && payload.logprob.top_logprobs_num > 0
                    && !extras.is_chat,
                "top_logprobs_num is not rendered by /generate; use /v1/chat/completions",
            ),
        ];
        let frontend = refused
            .into_iter()
            .find_map(|(refuse, why)| refuse.then_some(why));
        if let Some(reason) = frontend.or_else(|| super::unserved_besides_logprobs(payload)) {
            return Err(reason.to_string());
        }
        let stop = match &payload.stop.stop {
            None => Vec::new(),
            Some(StringOrArray::String(s)) => vec![s.clone()],
            Some(StringOrArray::Array(v)) => v.clone(),
        };
        Ok(Self {
            request_id: payload.request_id.clone(),
            token_ids,
            temperature: payload.sampling.temperature,
            top_p: payload.sampling.top_p,
            top_k: payload.sampling.top_k,
            n: payload.sampling.n,
            max_tokens: payload.sampling.max_new_tokens,
            stop,
            ignore_eos: payload.sampling.ignore_eos,
            stream: payload.stream,
            logprobs: payload.logprob.return_logprob,
            top_logprobs: payload.logprob.top_logprobs_num,
            extras: extras.clone(),
        })
    }

    /// Whether `TokenBridge` may hold its output to a grammar, which waits
    /// on the workers: a chat it reads (`chat_json`: one with a response
    /// format, or any chat where tool calls may be held) or a `json_schema`.
    fn may_be_held(&self) -> bool {
        self.extras.chat_json.is_some() || self.extras.json_schema.is_some()
    }

    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let params = PyDict::new(py);
        let extras = &self.extras;
        params.set_item("request_id", &self.request_id)?;
        params.set_item("temperature", self.temperature)?;
        params.set_item("top_p", self.top_p)?;
        params.set_item("top_k", self.top_k)?;
        params.set_item("n", self.n)?;
        params.set_item("max_tokens", self.max_tokens)?;
        params.set_item("stop", PyList::new(py, &self.stop)?)?;
        params.set_item("ignore_eos", self.ignore_eos)?;
        params.set_item("stream", self.stream)?;
        params.set_item(
            "seconds_since_arrival",
            extras.arrived_at.map(|at| at.elapsed().as_secs_f64()),
        )?;
        params.set_item("logprobs", self.logprobs)?;
        params.set_item("top_logprobs", self.top_logprobs)?;
        params.set_item("chat_logprobs", extras.is_chat && self.logprobs)?;
        params.set_item("data_parallel_rank", extras.data_parallel_rank)?;
        params.set_item("tool_choice_required", extras.tool_choice_required)?;
        params.set_item("dp_session_id", &extras.dp_session_id)?;
        params.set_item("dp_parent_session_id", &extras.dp_parent_session_id)?;
        params.set_item("chat", &extras.chat_json)?;
        params.set_item("json_schema", &extras.json_schema)?;
        params.set_item("thinking_switched_off", extras.thinking_switched_off)?;
        params.set_item("kv_transfer_params", &extras.kv_transfer_params)?;
        Ok(params)
    }
}

/// Stops a request through `TokenBridge.abort`, off the async workers.
struct PyAborter {
    bridge: Arc<Py<PyAny>>,
}

impl Aborter for PyAborter {
    fn abort(&self, key: u64) {
        let bridge = Arc::clone(&self.bridge);
        let abort = move || call_abort(&bridge, &[key]);
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn_blocking(abort);
            }
            Err(_) => abort(),
        }
    }
}

fn call_abort(bridge: &Py<PyAny>, keys: &[u64]) {
    Python::attach(|py| {
        let aborted =
            PyList::new(py, keys).and_then(|list| bridge.bind(py).call_method1("abort", (list,)));
        if let Err(e) = aborted {
            warn!(?keys, error = %e, "TokenBridge.abort failed");
        }
    });
}

/// `Dispatcher` over the token bridge. Placement is ignored: there is one
/// engine, and CoreManager places requests on its DP ranks itself.
pub(crate) struct BridgeDispatcher {
    bridge: Arc<Py<PyAny>>,
    registry: Arc<EventRegistry>,
    submits: Sender<Submission>,
    /// `TokenBridge.prompt_hash_block_size`; 0 hashes no prompt.
    prompt_hash_block_size: usize,
}

impl BridgeDispatcher {
    /// Starts the thread that submits to Python (`run_submits`); it ends
    /// when the dispatcher is dropped.
    pub(crate) fn new(
        bridge: Arc<Py<PyAny>>,
        registry: Arc<EventRegistry>,
        prompt_hash_block_size: usize,
    ) -> std::io::Result<Self> {
        let (submits, queue) = crossbeam_channel::unbounded();
        let submitter = Arc::clone(&bridge);
        std::thread::Builder::new()
            .name("atom-bridge-submit".to_string())
            .spawn(move || run_submits(&submitter, &queue))?;
        Ok(Self {
            bridge,
            registry,
            submits,
            prompt_hash_block_size,
        })
    }
}

#[async_trait]
impl Dispatcher for BridgeDispatcher {
    async fn dispatch(
        &self,
        _placement: &PlacementPlan,
        payload: &mut GenerationPayload,
        _ctx: DispatchContext<'_>,
    ) -> Result<TokenHandle, EngineError> {
        let started_at = std::time::Instant::now();
        let request = BridgeRequest::from_payload(payload, &RequestExtras::current())
            .map_err(EngineError::RequestBuildFailed)?;
        let (key, events) = self.registry.register();
        let admission = Admission::new(
            key,
            Arc::clone(&self.registry),
            Arc::new(PyAborter {
                bridge: Arc::clone(&self.bridge),
            }),
        );
        let request_id = request.request_id.clone();
        let prompt_tokens = request.token_ids.len() as u32;
        let returned = request.extras.returned.clone();
        let top_logprobs = request.top_logprobs as usize;
        let streamed = payload.stream;
        if let Some(returned) = returned.as_ref() {
            let _ = returned.prompt_tokens.set(request.token_ids.len());
            if returned.wants_prompt_token_ids() {
                let _ = returned.prompt_token_ids.set(request.token_ids.clone());
            }
        }
        let block_hashes = (self.prompt_hash_block_size > 0)
            .then(|| prompt_block_hashes(&request.token_ids, self.prompt_hash_block_size));

        let (done, outcome) = oneshot::channel();
        let held = request.may_be_held();
        let submission = Submission {
            key,
            request,
            block_hashes,
            stage: admission.stage(),
            done,
        };
        if held {
            // Holding it to a grammar waits on the workers (preparing the
            // grammar, binding it): on a thread of its own, not the one
            // every other request is submitted from.
            let bridge = Arc::clone(&self.bridge);
            tokio::task::spawn_blocking(move || submit_batch(&bridge, vec![submission]));
        } else {
            self.submits.send(submission).map_err(|_| {
                EngineError::Transport(tonic::Status::unavailable(
                    "the token bridge's submit thread has stopped",
                ))
            })?;
        }
        let siblings = outcome.await.map_err(|_| {
            EngineError::Transport(tonic::Status::internal(
                "the token bridge's submit thread dropped the request",
            ))
        })??;

        debug!(key, %request_id, prompt_tokens, siblings, "Submitted to the token bridge");
        Ok(TokenHandle::new(
            SeqEventSource::new(
                events,
                admission,
                request_id,
                prompt_tokens,
                siblings,
                started_at,
            )
            .returning(returned)
            .keeping_top_logprobs(top_logprobs)
            .streaming(streamed),
        ))
    }
}

/// The most requests one `TokenBridge.submit_batch` takes. The call holds
/// the GIL throughout, so the first request it admits reaches the engine
/// after the rest are admitted too (some 0.15 ms each); a few dozen already
/// spread the call's own cost thin.
const MAX_SUBMIT_BATCH: usize = 32;

/// A request on its way to `TokenBridge.submit_batch`, and where its outcome
/// goes: how many sequences Python made of it (`n`, or 1 where greedy
/// sampling collapsed `n`), or why it was refused.
struct Submission {
    key: u64,
    request: BridgeRequest,
    /// `prompt_block_hashes` of its prompt.
    block_hashes: Option<Vec<u8>>,
    stage: Arc<Mutex<Stage>>,
    done: oneshot::Sender<Result<usize, EngineError>>,
}

impl Submission {
    /// `(key, token_ids, params, block_hashes)`, as `submit_batch` takes it.
    /// The token ids go as their native-endian bytes, which Python reads into
    /// the `array("i")` its sequences keep: one copy, where a `list` would be
    /// a Python int per token built here and unboxed again there.
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let token_bytes: &[u8] = bytemuck::cast_slice(&self.request.token_ids);
        let block_hashes = self
            .block_hashes
            .as_deref()
            .map(|hashes| PyBytes::new(py, hashes));
        (
            self.key,
            PyBytes::new(py, token_bytes),
            self.request.params(py)?,
            block_hashes,
        )
            .into_pyobject(py)
            .map(Bound::into_any)
    }
}

/// The submit thread: whatever has queued, up to `MAX_SUBMIT_BATCH`, goes to
/// Python in one call. Every request's time under the process's one GIL
/// bounds the frontend's throughput, and a blocking thread per request spent
/// much of it handing the GIL from thread to thread.
fn run_submits(bridge: &Py<PyAny>, queue: &Receiver<Submission>) {
    while let Ok(first) = queue.recv() {
        let mut batch = vec![first];
        batch.extend(queue.try_iter().take(MAX_SUBMIT_BATCH - 1));
        submit_batch(bridge, batch);
    }
}

fn submit_batch(bridge: &Py<PyAny>, mut batch: Vec<Submission>) {
    // Nobody is left waiting on a request whose client went away in the queue.
    batch.retain(|submission| *submission.stage.lock() != Stage::Cancelled);
    if batch.is_empty() {
        return;
    }
    let outcomes = Python::attach(|py| call_submit_batch(py, bridge, &batch));
    let mut left = Vec::new();
    for (submission, outcome) in batch.into_iter().zip(outcomes) {
        if outcome.is_ok() && submitted(&submission.stage) {
            // The client left while Python was admitting it.
            left.push(submission.key);
        }
        let _ = submission.done.send(outcome);
    }
    if !left.is_empty() {
        call_abort(bridge, &left);
    }
}

/// One outcome per submission, in order. Called holding the GIL.
fn call_submit_batch(
    py: Python<'_>,
    bridge: &Py<PyAny>,
    batch: &[Submission],
) -> Vec<Result<usize, EngineError>> {
    let outcomes = batch
        .iter()
        .map(|submission| submission.to_python(py))
        .collect::<PyResult<Vec<_>>>()
        .and_then(|requests| {
            bridge
                .bind(py)
                .call_method1("submit_batch", (PyList::new(py, requests)?,))
        })
        .and_then(|results| {
            results
                .try_iter()?
                .map(|result| {
                    let result = result?;
                    Ok(match result.extract::<usize>() {
                        Ok(siblings) => Ok(siblings),
                        Err(_) => Err(py_err_to_engine(py, &PyErr::from_value(result))),
                    })
                })
                .collect::<PyResult<Vec<_>>>()
        });
    match outcomes {
        Ok(outcomes) if outcomes.len() == batch.len() => outcomes,
        Ok(outcomes) => {
            let message = format!(
                "TokenBridge.submit_batch answered {} of {} requests",
                outcomes.len(),
                batch.len()
            );
            batch
                .iter()
                .map(|_| {
                    Err(EngineError::Transport(tonic::Status::internal(
                        message.clone(),
                    )))
                })
                .collect()
        }
        Err(error) => batch
            .iter()
            .map(|_| Err(py_err_to_engine(py, &error)))
            .collect(),
    }
}

/// The prompt's hash chain as the prefix cache keys it
/// (`prefix_hash.chained_block_hashes` of its complete blocks, seed -1), as
/// little-endian u64s: each block's xxh64 over its parent's hash (none for
/// the first block) and its tokens as little-endian i64s. Hashed here, off
/// the GIL, rather than by preprocessing under it.
fn prompt_block_hashes(token_ids: &[u32], block_size: usize) -> Vec<u8> {
    let mut hashes = Vec::with_capacity(token_ids.len() / block_size * 8);
    let mut block = Vec::with_capacity(8 + block_size * 8);
    let mut parent = None;
    for tokens in token_ids.chunks_exact(block_size) {
        block.clear();
        if let Some(parent) = parent {
            block.extend_from_slice(&u64::to_le_bytes(parent));
        }
        for &token in tokens {
            block.extend_from_slice(&i64::from(token).to_le_bytes());
        }
        let hash = xxh64(&block, 0);
        hashes.extend_from_slice(&hash.to_le_bytes());
        parent = Some(hash);
    }
    hashes
}

/// As the OpenAI server answers an exception: a `ValueError` is the
/// request's fault (400), a `ContextLengthError` with OpenAI's
/// `context_length_exceeded` code; anything else, the server's (500).
/// Called holding the GIL.
fn py_err_to_engine(py: Python<'_>, error: &PyErr) -> EngineError {
    let message = error.value(py).to_string();
    let context_length = py
        .import("atom.entrypoints.openai.api_server")
        .and_then(|module| module.getattr("ContextLengthError"))
        .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false));
    if context_length {
        EngineError::ContextLengthExceeded(message)
    } else if error.is_instance_of::<PyValueError>(py) {
        EngineError::RequestBuildFailed(message)
    } else {
        EngineError::Internal(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routers::prepare::generation_payload::{LogprobConfig, SamplingParams, StopConfig};

    /// A completion's payload whose text rendered to `token_ids`.
    fn payload(token_ids: Vec<u32>) -> GenerationPayload {
        GenerationPayload {
            request_id: "req-1".to_string(),
            text: String::new(),
            token_ids,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: -1,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                max_new_tokens: Some(8),
                min_new_tokens: 0,
                n: 1,
                ignore_eos: false,
            },
            stop: StopConfig {
                stop: None,
                stop_token_ids: None,
                skip_special_tokens: true,
                no_stop_trim: false,
            },
            logprob: LogprobConfig {
                return_logprob: false,
                top_logprobs_num: 0,
                logprob_start_len: -1,
                token_ids_logprob: Vec::new(),
                input_logprobs: false,
            },
            tool_constraints: None,
            pd_metadata: None,
            stream: false,
            return_hidden_states: false,
            log_metrics: false,
        }
    }

    /// The empty-prompt refusal reads the ids the engine runs: an empty text
    /// sent with its prompt ids (top-level, or a decode leg's in
    /// `kv_transfer_params`) runs those ids, and only a request with neither
    /// is refused.
    #[tokio::test]
    async fn an_empty_text_sent_with_its_prompt_ids_runs_them() {
        use super::super::tests::{app, extras};
        use serde_json::json;
        let (_pool, app) = app().await;
        let path = "/v1/completions";
        let top_level = json!({"model": "m", "prompt": "", "prompt_token_ids": [5, 6]});
        let kv_carried = json!({
            "model": "m",
            "prompt": "",
            "kv_transfer_params": {"do_remote_prefill": true, "prompt_token_ids": [7, 8]},
        });
        for (body, ids) in [(top_level, [5, 6]), (kv_carried, [7, 8])] {
            let extras = extras(&app, path, body).await.unwrap();
            let request = BridgeRequest::from_payload(&payload(Vec::new()), &extras).unwrap();
            assert_eq!(request.token_ids, ids);
        }
        let neither = extras(&app, path, json!({"model": "m", "prompt": ""}))
            .await
            .unwrap();
        assert_eq!(
            BridgeRequest::from_payload(&payload(Vec::new()), &neither).unwrap_err(),
            "the prompt is empty"
        );
        let rendered = BridgeRequest::from_payload(&payload(vec![1, 2]), &neither).unwrap();
        assert_eq!(rendered.token_ids, [1, 2]);
    }

    fn chain(token_ids: &[u32]) -> Vec<u64> {
        prompt_block_hashes(token_ids, 16)
            .chunks_exact(8)
            .map(|hash| u64::from_le_bytes(hash.try_into().unwrap()))
            .collect()
    }

    /// The expected hashes are `prefix_hash.chained_block_hashes(tokens, 16,
    /// 0, len(tokens) // 16, -1)` of the same tokens, as Python computes them.
    #[test]
    fn the_prompt_chain_is_pythons_and_skips_the_partial_block() {
        let counting: Vec<u32> = (0..50).map(|i| (i * 7919) % 151_936).collect();
        assert_eq!(
            chain(&counting),
            [0x3131c3e40967a98c, 0xd8bbf61ac1972059, 0xd4358361540138e4]
        );
        let mut edges: Vec<u32> = [0, 1, 151_645, (1 << 31) - 1].repeat(8);
        edges.extend([5, 6, 7]);
        assert_eq!(chain(&edges), [0x8c6fe29d37cbc9a1, 0x19fd50204d35ff74]);
        assert!(chain(&counting[..15]).is_empty());
    }

    #[test]
    fn engine_records_read_as_the_openai_server_reads_them() {
        let logprobs = token_logprobs(
            &[5, 6],
            vec![vec![-0.5, 1.0, 5.0, -0.5, 7.0, -1.25], vec![-30.0, 21.0]],
        );
        assert_eq!(logprobs.items[0].logprob, -0.5);
        assert_eq!(logprobs.items[0].top, [(5, -0.5, None), (7, -1.25, None)]);
        // Past rank 20, the value is not trusted.
        assert_eq!(logprobs.items[1].logprob, -9999.0);
    }
}
