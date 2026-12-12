// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The engine of a virtual worker in cache mode: the cache model of its units, which are
//! its DP ranks, what each request reuses of it, the KV events its changes are published
//! as, and, with a service-time model, the time each request takes. A unit serves a
//! request whole, or one leg of it in a P/D pair: the prompt, or the answer from the
//! blocks a prefill unit computed.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use futures_util::future::BoxFuture;
use mesh::kv_events::KvEventSource;
use serde::Serialize;
use tokio::{
    sync::{mpsc, oneshot, watch, Semaphore},
    time::Instant,
};
use zeromq::ZmqResult;

use super::{
    kv_publisher::{self, KvEventConfig, KvPublisher},
    metrics::EngineMetrics,
};
use crate::{
    cache_model::{self, BlockHash, CacheModel, Change, RequestId, UnitConfig},
    service_model::{self, Calibration, Fingerprint},
};

/// The ids an answer's tokens are drawn from.
const ANSWER_VOCAB: u64 = 32_000;

/// The context length of a worker that is given none: that of a model with a context of
/// 2^20 tokens, so that the sessions of a recorded run fit.
pub const DEFAULT_CONTEXT_LENGTH: usize = 1 << 20;

/// The prefills an engine remembers the end of, for the decode units that wait for it.
const TRANSFERS_KEPT: usize = 1 << 16;

/// The serving engine a worker stands for, where engines differ: in what the legs of a
/// P/D pair are told and report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Backend {
    /// No P/D pair is modelled: every request is served whole.
    #[default]
    Sglang,
    Vllm,
    Atom,
}

/// A worker's part in a P/D pair, which an ATOM server tells the router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdRole {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    /// Tokens per block.
    pub block_tokens: usize,
    /// Blocks the device tier of each unit holds; None for no bound.
    pub capacity_blocks: Option<usize>,
    /// Blocks of the worker's lower tier, which takes what its units evict and which all
    /// of them read; None for no lower tier.
    pub lower_capacity_blocks: Option<usize>,
    /// The worker's units: its DP ranks.
    pub dp_size: usize,
    /// Whether the units are one group, each seeing the device tiers of the others.
    pub shared_group: bool,
    /// Tokens of the answer to a request that asks for no number of them.
    pub output_tokens: usize,
    /// Tokens of a prompt and its answer at most, reported as `context_length`: a worker
    /// refuses a longer prompt and ends an answer there.
    pub context_length: usize,
    /// The `tokenizer.json`, or the directory of one, the worker names to the router: both
    /// encode with it the prompts sent as text and render the chats with its template.
    pub tokenizer: Option<PathBuf>,
    /// The chat template file the router is started with (`--chat-template`), which takes
    /// the place of the tokenizer's own.
    pub chat_template: Option<PathBuf>,
    /// Publishes every change of a unit's device tier as a KV event when set.
    pub kv_events: Option<KvEventConfig>,
    /// Times every request with the service-time model when set; without it a request
    /// takes no time.
    pub service: Option<ServiceConfig>,
    /// The engine the worker stands for in a P/D pair.
    pub backend: Backend,
    /// The worker's part in a P/D pair, for an ATOM server's `/kv_transfer_info`.
    pub role: Option<PdRole>,
    /// The units a DP rank steps together with: rank `r` steps in `step_groups[r]`, with
    /// every unit, of this engine or another, that was given the same group. A rank past
    /// the list steps on its own.
    pub step_groups: Vec<StepGroup>,
}

/// The service-time model of an engine's units.
#[derive(Debug, Clone, PartialEq)]
pub struct ServiceConfig {
    /// The times of a unit's work.
    pub table: Calibration,
    /// The serving configuration the worker stands for, which must be the one the table
    /// was measured on.
    pub serving: Fingerprint,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            block_tokens: 16,
            capacity_blocks: None,
            lower_capacity_blocks: None,
            dp_size: 1,
            shared_group: false,
            output_tokens: 16,
            context_length: DEFAULT_CONTEXT_LENGTH,
            tokenizer: None,
            chat_template: None,
            kv_events: None,
            service: None,
            backend: Backend::default(),
            role: None,
            step_groups: Vec::new(),
        }
    }
}

/// What a unit served, and what it holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct UnitStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    /// Prompt tokens the unit held, whatever tier of its own they came from.
    pub cached_tokens: u64,
    /// Prompt tokens whose blocks a decode unit received from a prefill unit.
    pub received_tokens: u64,
    pub device_blocks: usize,
    pub lower_blocks: usize,
}

impl UnitStats {
    fn count(&mut self, prompt_tokens: usize, cached_tokens: usize, received_tokens: usize) {
        self.requests += 1;
        self.prompt_tokens += prompt_tokens as u64;
        self.cached_tokens += cached_tokens as u64;
        self.received_tokens += received_tokens as u64;
    }
}

/// A request as a unit served it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Served {
    /// The DP rank that served it.
    pub rank: usize,
    pub prompt_tokens: usize,
    /// Prompt tokens the unit held and so did not compute.
    pub cached_tokens: usize,
    /// Prompt tokens whose blocks the unit, a decode unit, received from a prefill unit.
    pub received_tokens: usize,
    /// The answer's token ids.
    pub output_ids: Vec<u32>,
    /// Under the service-time model, how long the request waited in the engine: from the
    /// time the engine saw its prompt to the first step that computed tokens of it; a
    /// decode leg's, to the time it had its blocks and a slot.
    pub queued: Duration,
    /// From then to the end of its prefill; a decode leg's first decode step.
    pub prefilled: Duration,
}

/// A request as an engine gets it: a prompt and the answer the unit gives.
pub struct Request {
    /// The tokens of the prompt and of the answer, which a unit's events carry; none
    /// where only the prompt's blocks are known.
    tokens: Vec<u32>,
    /// The hashes of the blocks the request's tokens fill.
    chain: Vec<BlockHash>,
    prompt_tokens: usize,
    answer_tokens: usize,
    spent: Duration,
}

impl Request {
    /// A request for the tokens of `prompt`, answered with `output`, in blocks of `block`
    /// tokens.
    pub fn of_tokens(prompt: &[u32], output: Vec<u32>, block: usize) -> Self {
        let answer_tokens = output.len();
        let tokens: Vec<u32> = prompt.iter().copied().chain(output).collect();
        Self {
            chain: cache_model::chain(&tokens, block),
            tokens,
            prompt_tokens: prompt.len(),
            answer_tokens,
            spent: Duration::ZERO,
        }
    }

    /// A request for a prompt of which only the hashes of its blocks are known, as a
    /// recorded run gives them, answered with `answer_tokens` tokens: the prompt is taken
    /// to fill the blocks, and the answer's blocks are never stored. A unit publishes no
    /// event for it.
    pub fn of_blocks(prompt: Vec<BlockHash>, answer_tokens: usize, block: usize) -> Self {
        Self {
            tokens: Vec::new(),
            prompt_tokens: prompt.len() * block,
            chain: prompt,
            answer_tokens,
            spent: Duration::ZERO,
        }
    }

    /// The time the worker has spent on the request already, as on tokenizing it: under
    /// the service-time model it counts as part of reading the request.
    pub fn spent(mut self, spent: Duration) -> Self {
        self.spent = spent;
        self
    }
}

/// What a unit does of a request.
pub enum Leg {
    /// All of it: an aggregated unit prefills the prompt and decodes the answer.
    Whole,
    /// The prompt, which a decode unit answers from the blocks the unit computes; the unit
    /// itself answers with one token. A decode unit that waits for the blocks hears of the
    /// prefill's end under the id of the `transfer`.
    Prefill { transfer: Option<String> },
    /// The answer, from the blocks a prefill unit computed: the unit computes none of the
    /// prompt.
    Decode(Handoff),
}

/// How a decode unit comes by the blocks of a prompt.
pub struct Handoff {
    /// Ends when the prefill unit has computed the blocks; an error ends the request.
    pub prefilled: BoxFuture<'static, Result<(), String>>,
    /// Whether the unit receives only the blocks it does not hold, as a vLLM engine does,
    /// or every block of the prompt, as an ATOM engine does.
    pub reuses_own: bool,
}

impl Handoff {
    /// The hand-off of blocks that are computed already.
    pub fn ready(reuses_own: bool) -> Self {
        Self {
            prefilled: Box::pin(std::future::ready(Ok(()))),
            reuses_own,
        }
    }
}

/// The tokens whose blocks a decode unit receives, of a prompt of `prompt` tokens it holds
/// `held` of. An engine that reuses its own blocks computes the last token itself.
fn received(reuses_own: bool, prompt: usize, held: usize) -> usize {
    match reuses_own {
        true => prompt.saturating_sub(held + 1),
        false => prompt,
    }
}

/// What a request holds of its unit's cache until it ends. A request that is dropped on
/// its way, as one whose caller went away, gives it back as a finished request does: the
/// blocks stay in the cache, free to be evicted, and what the unit then evicts is
/// published.
struct Holding<'a> {
    engine: &'a VirtualEngine,
    rank: usize,
    request: RequestId,
    tokens: &'a [u32],
}

impl Drop for Holding<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.engine.state.lock() {
            let changes = state.0.finish(self.request);
            self.engine.publish(self.rank, &changes, self.tokens);
        }
    }
}

/// The prefills of an engine by the id of their transfer, each with whether it has ended.
#[derive(Default)]
struct Transfers {
    ended: HashMap<String, watch::Sender<bool>>,
    /// The ids in the order they were first named: the oldest is forgotten first.
    named: VecDeque<String>,
}

impl Transfers {
    fn of(&mut self, transfer: &str) -> &watch::Sender<bool> {
        if !self.ended.contains_key(transfer) {
            if self.named.len() == TRANSFERS_KEPT {
                if let Some(oldest) = self.named.pop_front() {
                    self.ended.remove(&oldest);
                }
            }
            self.named.push_back(transfer.to_string());
            let (ended, _) = watch::channel(false);
            self.ended.insert(transfer.to_string(), ended);
        }
        &self.ended[transfer]
    }
}

/// A request an engine is answering: its first token is out, and the rest follows.
pub enum Answering {
    Served(Served),
    Serving(oneshot::Receiver<Served>),
}

impl Answering {
    /// The request as it was served, once its last token is out.
    pub async fn finish(self) -> Served {
        match self {
            Self::Served(served) => served,
            Self::Serving(served) => served.await.expect("an engine serves what it started"),
        }
    }
}

/// The work of a unit under the service-time model.
struct UnitService {
    /// A permit for each request the unit runs at once; the others wait in the order they
    /// came.
    slots: Arc<Semaphore>,
    /// The unit's place in the loop that steps it, to which the prompts of its running
    /// requests go.
    unit: usize,
    steps: mpsc::UnboundedSender<Stepped>,
}

/// Units that step together, as the DP ranks of an engine that run every step in
/// lockstep. One loop steps them all, each with a batch of its own requests, and a step
/// lasts as long as the longest of the units' batches takes: a unit with a short batch,
/// or with none, waits for the others, and a request that comes to it meanwhile waits for
/// the step's end.
#[derive(Clone, Default)]
pub struct StepGroup {
    /// The way to the group's loop, which starts when the first unit joins.
    steps: Arc<Mutex<Option<mpsc::UnboundedSender<Stepped>>>>,
    units: Arc<AtomicUsize>,
}

impl std::fmt::Debug for StepGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let units = self.units.load(Ordering::Relaxed);
        f.debug_struct("StepGroup").field("units", &units).finish()
    }
}

/// Two groups are the same when they are one loop.
impl PartialEq for StepGroup {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.steps, &other.steps)
    }
}

impl StepGroup {
    /// Joins a unit that serves with `table` and runs the requests that hold its `slots`.
    fn join(&self, table: &Calibration, slots: Arc<Semaphore>) -> UnitService {
        let mut steps = self.steps.lock().unwrap();
        let steps = steps.get_or_insert_with(|| {
            let (steps, told) = mpsc::unbounded_channel();
            tokio::spawn(self::steps(told));
            steps
        });
        // The loop hears of the units in the order of their numbers.
        let unit = self.units.fetch_add(1, Ordering::Relaxed);
        let joined = Stepped::Joined {
            table: table.clone(),
            slots: slots.clone(),
        };
        let _ = steps.send(joined);
        UnitService {
            slots,
            unit,
            steps: steps.clone(),
        }
    }
}

/// What the loop of a group is told: a unit has joined, or a request of the unit of a
/// number has a prompt to prefill.
enum Stepped {
    Joined {
        table: Calibration,
        slots: Arc<Semaphore>,
    },
    Prefill(usize, Prefill),
}

/// A unit in the loop that steps it.
struct Stepping {
    table: Calibration,
    slots: Arc<Semaphore>,
    prefills: Vec<Prefill>,
}

/// The prompt tokens a running request has left to prefill, and where it hears of its
/// progress.
struct Prefill {
    left: usize,
    done: usize,
    /// Of `left`, the tokens in the step that runs and in the step scheduled behind it.
    running: usize,
    ahead: usize,
    /// Whether a step was scheduled for it yet.
    scheduled: bool,
    progress: mpsc::UnboundedSender<Progress>,
}

impl Prefill {
    fn of(left: usize, progress: mpsc::UnboundedSender<Progress>) -> Self {
        Self {
            left,
            done: 0,
            running: 0,
            ahead: 0,
            scheduled: false,
            progress,
        }
    }
}

/// Schedules a step: gives at most the step's budget of tokens to the requests in the
/// order they were admitted, of the tokens no step has yet, as the step that runs now or
/// as the one `ahead` of it. Where the engine bounds what one prompt gets of a step, a
/// request gets no more than that, unless it is the only one the unit has: then the step
/// is its own. A request hears of the first step scheduled for it.
fn schedule(prefills: &mut [Prefill], serving: &Fingerprint, ahead: bool) {
    let most = match (serving.long_prefill_token_threshold, prefills.len()) {
        (0, _) | (_, 1) => usize::MAX,
        (most, _) => most,
    };
    let unscheduled =
        |prefill: &Prefill| (prefill.left - prefill.running - prefill.ahead).min(most);
    let unscheduled: Vec<usize> = prefills.iter().map(unscheduled).collect();
    let batch = service_model::batch(&unscheduled, serving.max_num_batched_tokens);
    for (prefill, tokens) in prefills.iter_mut().zip(batch) {
        if tokens > 0 && !prefill.scheduled {
            prefill.scheduled = true;
            let _ = prefill.progress.send(Progress::Scheduled);
        }
        match ahead {
            true => prefill.ahead = tokens,
            false => prefill.running = tokens,
        }
    }
}

/// What a request hears of its prefill.
enum Progress {
    /// The first step that computes tokens of it begins.
    Scheduled,
    /// A step is over: so many of its tokens are computed.
    Done(usize),
}

impl UnitService {
    /// A unit that serves with `table`, in the `group` it steps with or on its own.
    fn start(table: &Calibration, group: Option<&StepGroup>) -> Self {
        let slots = Arc::new(Semaphore::new(table.fingerprint.max_num_seqs));
        match group {
            Some(group) => group.join(table, slots),
            None => StepGroup::default().join(table, slots),
        }
    }

    /// Hands the prompt of a running request to the unit's steps.
    fn prefill(&self, prefill: Prefill) {
        let _ = self.steps.send(Stepped::Prefill(self.unit, prefill));
    }
}

/// The steps of the units of a group, until their engines are gone. In a step each unit
/// prefills a batch of the prompts of its running requests, at most `max_num_batched_tokens`
/// tokens taken in the order the requests were admitted, and the step takes the longest of
/// the times the units' tables give for their batches.
///
/// A unit whose table says so schedules its next step when a step begins to run, from
/// what is known then, as an engine with a queue of two batches does: a request that
/// comes while a step runs and another is scheduled is put into the step after those.
async fn steps(mut told: mpsc::UnboundedReceiver<Stepped>) {
    let mut units: Vec<Stepping> = Vec::new();
    let take = |units: &mut Vec<Stepping>, stepped: Stepped| match stepped {
        Stepped::Joined { table, slots } => units.push(Stepping {
            table,
            slots,
            prefills: Vec::new(),
        }),
        Stepped::Prefill(unit, prefill) => units[unit].prefills.push(prefill),
    };
    loop {
        if units.iter().all(|unit| unit.prefills.is_empty()) {
            match told.recv().await {
                Some(stepped) => take(&mut units, stepped),
                None => return,
            }
        }
        while let Ok(stepped) = told.try_recv() {
            take(&mut units, stepped);
        }
        let mut longest = Duration::ZERO;
        for unit in &mut units {
            // A request that was aborted hears of no progress any more.
            unit.prefills
                .retain(|prefill| !prefill.progress.is_closed());
            if unit.prefills.is_empty() {
                continue;
            }
            let serving = &unit.table.fingerprint;
            // The step that was scheduled ahead runs now; without one, a step of what waits.
            for prefill in &mut unit.prefills {
                prefill.running = std::mem::take(&mut prefill.ahead);
            }
            if unit.prefills.iter().all(|prefill| prefill.running == 0) {
                schedule(&mut unit.prefills, serving, false);
            }
            if unit.table.schedules_ahead {
                schedule(&mut unit.prefills, serving, true);
            }
            let tokens = unit.prefills.iter().map(|prefill| prefill.running).sum();
            // The requests the engine ran when it scheduled this step, which is what its
            // step logs count and what a table's `per_request_ms` is for: those of this
            // step and of the one before it, and those past their prefill. Not a request
            // that waits for its first step, which holds a slot of the unit here and is
            // in an engine's queue; nor one whose first step is the one scheduled ahead
            // just now, which the engine did not run yet when it scheduled this one.
            let later = |prefill: &&Prefill| prefill.running == 0 && prefill.done == 0;
            let held = serving.max_num_seqs - unit.slots.available_permits();
            let running = held.saturating_sub(unit.prefills.iter().filter(later).count());
            longest = longest.max(unit.table.step(tokens, running));
        }
        tokio::time::sleep(longest).await;
        for unit in &mut units {
            for prefill in &mut unit.prefills {
                let tokens = std::mem::take(&mut prefill.running);
                prefill.left -= tokens;
                prefill.done += tokens;
                if tokens > 0 {
                    let _ = prefill.progress.send(Progress::Done(prefill.done));
                }
            }
            unit.prefills.retain(|prefill| prefill.left > 0);
        }
    }
}

pub struct VirtualEngine {
    config: EngineConfig,
    /// Locked while a change is queued for publishing, so that the batches of a unit are
    /// in the order of its changes.
    state: Mutex<(CacheModel, Vec<UnitStats>)>,
    /// Each unit's publisher, by DP rank; none when KV events are off.
    publishers: Vec<KvPublisher>,
    /// Each unit's work under the service-time model, by DP rank; none without the model.
    services: Vec<UnitService>,
    /// What the units did, as the worker's `/metrics` states it.
    metrics: Arc<EngineMetrics>,
    transfers: Mutex<Transfers>,
    next_rank: AtomicUsize,
}

impl std::fmt::Debug for VirtualEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut engine = f.debug_struct("VirtualEngine");
        engine.field("config", &self.config).finish_non_exhaustive()
    }
}

impl VirtualEngine {
    pub fn start(config: EngineConfig) -> Result<Self, Box<dyn std::error::Error>> {
        if config.block_tokens == 0 || config.dp_size == 0 || config.capacity_blocks == Some(0) {
            return Err(
                "a virtual engine needs units, and room in each for blocks of tokens".into(),
            );
        }
        let unit = UnitConfig {
            capacity: config.capacity_blocks,
            group: config.shared_group.then_some(0),
            lower: config.lower_capacity_blocks.map(|_| 0),
        };
        let lower_tiers = config.lower_capacity_blocks.map(Some);
        let model = CacheModel::new(
            vec![unit; config.dp_size],
            lower_tiers.into_iter().collect(),
        );
        let (units, stats) = (config.dp_size, vec![UnitStats::default(); config.dp_size]);
        let mut services = Vec::new();
        if let Some(ServiceConfig { table, serving }) = &config.service {
            table.check(serving)?;
            if serving.block_tokens != config.block_tokens
                || serving.max_num_seqs == 0
                || serving.max_num_batched_tokens == 0
            {
                return Err(format!(
                    "{serving:?} cannot serve: a unit needs room for a request and for a \
                     token of a step, in blocks of the engine's {} tokens",
                    config.block_tokens
                )
                .into());
            }
            let unit = |rank| UnitService::start(table, config.step_groups.get(rank));
            services.extend((0..config.dp_size).map(unit));
        }
        Ok(Self {
            config,
            state: Mutex::new((model, stats)),
            publishers: Vec::new(),
            services,
            metrics: EngineMetrics::new(units),
            transfers: Mutex::default(),
            next_rank: AtomicUsize::new(0),
        })
    }

    /// With KV events on, binds a publisher for each unit on `host`.
    pub async fn publish_at(mut self, host: &str) -> ZmqResult<Self> {
        if let Some(config) = self.config.kv_events {
            for rank in 0..self.config.dp_size {
                let publisher = KvPublisher::bind(host, rank as u32, config).await?;
                self.publishers.push(publisher);
            }
        }
        Ok(self)
    }

    /// Where each unit publishes its KV events, by DP rank, as an ATOM worker reports it
    /// at `/kv_event_sources`: nothing when KV events are off.
    pub fn kv_event_sources(&self) -> BTreeMap<String, KvEventSource> {
        let source = |(rank, publisher): (usize, &KvPublisher)| {
            let source = KvEventSource {
                endpoint: publisher.endpoint().into(),
                block_size: self.config.block_tokens as u32,
                replay_endpoint: Some(publisher.replay_endpoint().into()),
                ..Default::default()
            };
            (rank.to_string(), source)
        };
        self.publishers.iter().enumerate().map(source).collect()
    }

    /// Queues the changes of the unit of `rank`, made for a request of `tokens`, as the
    /// unit's next batch: a stored block with its tokens, as an engine publishes it. A
    /// request whose tokens are not known publishes nothing.
    fn publish(&self, rank: usize, changes: &[Change], tokens: &[u32]) {
        let Some(publisher) = self.publishers.get(rank).filter(|_| !tokens.is_empty()) else {
            return;
        };
        let block = self.config.block_tokens;
        let event = |change: &Change| match change {
            Change::Stored {
                first,
                parent,
                hashes,
            } => {
                let from = first * block;
                let stored = &tokens[from..from + hashes.len() * block];
                kv_publisher::stored(*parent, hashes, stored, block as u32, from)
            }
            Change::Removed { hashes } => kv_publisher::removed(hashes),
        };
        publisher.publish(changes.iter().map(event).collect());
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn metrics(&self) -> &EngineMetrics {
        &self.metrics
    }

    #[cfg(test)]
    pub(crate) fn publishers(&self) -> Vec<&KvPublisher> {
        self.publishers.iter().collect()
    }

    /// The unit of the DP rank a request names or, if it names none the engine has, the
    /// next in turn. The workers refuse a request that names a rank the engine does not
    /// have before it comes here.
    fn unit(&self, rank: Option<usize>) -> usize {
        let units = self.config.dp_size;
        let next = || self.next_rank.fetch_add(1, Ordering::Relaxed) % units;
        rank.filter(|rank| *rank < units).unwrap_or_else(next)
    }

    /// Starts to answer a request for `prompt` with `output`, and returns when the first
    /// token of the answer is out: at once as `serve` without a service-time model, else
    /// after the time its unit takes to get to the request and to prefill what it missed.
    pub async fn answer(
        self: &Arc<Self>,
        rank: Option<usize>,
        prompt: &[u32],
        output: Vec<u32>,
    ) -> Answering {
        let answering = self.run(rank, prompt, output, Leg::Whole).await;
        answering.expect("a unit that prefills waits for no other")
    }

    /// Starts to serve the `leg` of a request for `prompt` that the unit answers with
    /// `output`, and returns when the first token of that answer is out. A decode leg whose
    /// blocks do not come is an error.
    pub async fn run(
        self: &Arc<Self>,
        rank: Option<usize>,
        prompt: &[u32],
        output: Vec<u32>,
        leg: Leg,
    ) -> Result<Answering, String> {
        let request = Request::of_tokens(prompt, output, self.config.block_tokens);
        self.run_request(rank, request, leg).await
    }

    /// As `run`, for a request made by the caller.
    pub async fn run_request(
        self: &Arc<Self>,
        rank: Option<usize>,
        request: Request,
        leg: Leg,
    ) -> Result<Answering, String> {
        if self.services.is_empty() {
            let served = match leg {
                Leg::Whole => self.serve_as(rank, &request, None),
                Leg::Prefill { transfer } => {
                    let served = self.serve_as(rank, &request, None);
                    self.end_transfer(transfer.as_deref());
                    served
                }
                Leg::Decode(handoff) => {
                    handoff.prefilled.await?;
                    self.serve_as(rank, &request, Some(handoff.reuses_own))
                }
            };
            return Ok(Answering::Served(served));
        }
        let (first, first_out) = oneshot::channel();
        let (mut done, served) = oneshot::channel();
        let engine = Arc::clone(self);
        tokio::spawn(async move {
            // A caller that goes away, as a worker whose client closed the connection,
            // drops what it waits for the request with: the request is aborted where it is.
            let request = tokio::select! {
                request = engine.serve_in_time(rank, request, leg, first) => request,
                _ = done.closed() => None,
            };
            if let Some(request) = request {
                let _ = done.send(request);
            }
        });
        match first_out.await {
            Ok(Ok(())) => Ok(Answering::Serving(served)),
            Ok(Err(reason)) => Err(reason),
            Err(_) => Err("the request was dropped before its first token".into()),
        }
    }

    /// Tells the decode unit that waits for the prefill of `transfer`, now or later, that
    /// it has ended.
    fn end_transfer(&self, transfer: Option<&str>) {
        if let Some(transfer) = transfer {
            let mut transfers = self.transfers.lock().unwrap();
            transfers.of(transfer).send_replace(true);
        }
    }

    /// Waits for the end of the prefill of `transfer`, which a unit of this engine serves,
    /// has served or is still to get. False when the engine has forgotten the transfer.
    pub async fn prefilled(&self, transfer: &str) -> bool {
        let mut ended = self.transfers.lock().unwrap().of(transfer).subscribe();
        let ended = ended.wait_for(|ended| *ended).await;
        ended.is_ok()
    }

    /// Serves the `leg` of a request in the time its unit takes, and tells `first` when
    /// the first token is out.
    ///
    /// The request is read first, which takes no slot of the unit; what its worker spent
    /// on it already counts as part of that. A unit that prefills then gives the request
    /// a free slot, for which the request waits. The request reuses what the unit holds
    /// when it gets the slot; what it misses enters the cache as it is computed: the
    /// prompt in the unit's steps, then the answer token by token. A prefill leg ends
    /// with the prompt, a whole request goes on to decode.
    ///
    /// A decode leg holds what the unit has of the prompt from its arrival, is read while
    /// it waits for the prefill unit to compute the prompt, takes the hand-off of the
    /// blocks it receives, and only then a slot, to decode. If the blocks do not come it
    /// ends, `first` is told why, and nothing is returned.
    ///
    /// Dropped on its way, the request is aborted: it gives back its slot and what it
    /// holds of the cache, and the unit's steps compute no more of its prompt.
    async fn serve_in_time(
        &self,
        rank: Option<usize>,
        request: Request,
        leg: Leg,
        first: oneshot::Sender<Result<(), String>>,
    ) -> Option<Served> {
        let Request {
            tokens,
            chain,
            prompt_tokens: prompt,
            answer_tokens: answer,
            spent,
        } = request;
        let (block, rank) = (self.config.block_tokens, self.unit(rank));
        let table = &self.config.service.as_ref().expect("a timed engine").table;
        let unit = &self.services[rank];
        let mut serving = self.metrics.arrive(rank);
        let free_slot = || async {
            let slot = unit.slots.acquire().await;
            slot.expect("a unit's slots stay open")
        };
        // When the engine sees the prompt: the request has been read.
        let seen = Instant::now() + table.read().saturating_sub(spent);
        let (whole, transfer) = match &leg {
            Leg::Whole => (true, None),
            Leg::Prefill { transfer } => (false, transfer.clone()),
            Leg::Decode(_) => (false, None),
        };
        let mut _slot = None;
        if !matches!(leg, Leg::Decode(_)) {
            tokio::time::sleep_until(seen).await;
            _slot = Some(free_slot().await);
            serving.admitted();
        }
        let reusable = prompt.saturating_sub(1) / block;
        let (holding, hit) = {
            let mut state = self.state.lock().unwrap();
            let hit = state.0.lookup(rank, &chain[..reusable.min(chain.len())]);
            let (request, hit, changes) = state.0.start(rank, &chain[..hit.blocks()]);
            self.publish(rank, &changes, &tokens);
            let holding = Holding {
                engine: self,
                rank,
                request,
                tokens: &tokens,
            };
            (holding, hit)
        };
        let request = holding.request;
        let (cached, mut held) = (hit.blocks() * block, hit.blocks());
        serving.reused(prompt, hit, block);
        // The request holds the blocks its first `computed` tokens fill.
        let mut hold = |computed: usize| {
            let filled = (computed / block).min(chain.len());
            if filled > held {
                let mut state = self.state.lock().unwrap();
                let changes = state.0.extend(request, &chain[held..filled]);
                self.publish(rank, &changes, &tokens);
                held = filled;
            }
        };
        let mut received_tokens = 0;
        let scheduled = match leg {
            Leg::Decode(handoff) => {
                serving.received();
                // The request is read while the prefill unit computes the prompt.
                let read = tokio::time::sleep_until(seen);
                let (_, prefilled) = tokio::join!(read, handoff.prefilled);
                if let Err(reason) = prefilled {
                    drop(holding);
                    let _ = first.send(Err(reason));
                    return None;
                }
                received_tokens = received(handoff.reuses_own, prompt, cached);
                tokio::time::sleep(table.handoff(received_tokens)).await;
                _slot = Some(free_slot().await);
                serving.admitted();
                hold(prompt);
                let scheduled = Instant::now();
                tokio::time::sleep(table.first_decode_step()).await;
                scheduled
            }
            Leg::Whole | Leg::Prefill { .. } => {
                tokio::time::sleep(table.restore(hit.store * block)).await;
                let mut scheduled = Instant::now();
                if prompt > cached {
                    let (progress, mut prefilled) = mpsc::unbounded_channel();
                    let prefill = Prefill::of(prompt - cached, progress);
                    unit.prefill(prefill);
                    while let Some(progress) = prefilled.recv().await {
                        match progress {
                            Progress::Scheduled => scheduled = Instant::now(),
                            Progress::Done(done) => {
                                serving.stepped(done);
                                hold(cached + done);
                            }
                        }
                    }
                }
                scheduled
            }
        };
        let prefilled = scheduled.elapsed();
        // The step that ends the prompt gives a prefill unit its one token.
        self.end_transfer(transfer.as_deref());
        if whole {
            tokio::time::sleep(table.first_token()).await;
        }
        let _ = first.send(Ok(()));
        // The tokens after the first, up to the one that fills the next block or the last.
        let mut out = answer.min(1);
        loop {
            hold(prompt + out);
            if out == answer {
                break;
            }
            // A request whose answer fills no block of its own decodes it in one go.
            let fills = match tokens.is_empty() {
                true => answer,
                false => (prompt + out) / block * block + block - prompt,
            };
            let next = fills.min(answer);
            tokio::time::sleep(table.decode(next - out)).await;
            out = next;
        }
        drop(holding);
        let mut state = self.state.lock().unwrap();
        state.1[rank].count(prompt, cached, received_tokens);
        drop(state);
        let queued = scheduled.duration_since(seen);
        serving.served(queued, prefilled);
        Some(Served {
            rank,
            prompt_tokens: prompt,
            cached_tokens: cached,
            received_tokens,
            output_ids: tokens.get(prompt..).unwrap_or_default().to_vec(),
            queued,
            prefilled,
        })
    }

    /// Serves a request for `prompt` that is answered with `output`, in no time, on the DP
    /// rank it names or, if it names none the engine has, on the next in turn.
    pub fn serve(&self, rank: Option<usize>, prompt: &[u32], output: Vec<u32>) -> Served {
        let request = Request::of_tokens(prompt, output, self.config.block_tokens);
        self.serve_as(rank, &request, None)
    }

    /// Serves a request in no time: whole or, with whether the unit `reuses_own` blocks,
    /// its decode leg, which changes the unit's cache as the whole request does and
    /// computes nothing of the prompt.
    fn serve_as(&self, rank: Option<usize>, request: &Request, reuses_own: Option<bool>) -> Served {
        let (block, rank) = (self.config.block_tokens, self.unit(rank));
        let (tokens, chain, prompt) = (&request.tokens, &request.chain, request.prompt_tokens);
        // An engine computes the block of the prompt's last token: it never reuses that one.
        let reusable = (prompt.saturating_sub(1) / block).min(chain.len());
        let mut state = self.state.lock().unwrap();
        let (model, stats) = &mut *state;
        // The prefill's batch: the blocks the prompt fills, the block it ends too.
        let prompt_blocks = (prompt / block).min(chain.len());
        let (held, hit, mut changes) = model.start(rank, &chain[..reusable]);
        let mut serving = self.metrics.arrive(rank);
        serving.admitted();
        serving.reused(prompt, hit, block);
        if reuses_own.is_some() {
            serving.received();
        }
        serving.served(Duration::ZERO, Duration::ZERO);
        changes.extend(model.extend(held, &chain[reusable..prompt_blocks]));
        self.publish(rank, &changes, tokens);
        // Then a batch for each block the answer fills, and one for what the unit evicts
        // once nothing holds the request's blocks.
        for filled in prompt_blocks..chain.len() {
            let changes = model.extend(held, &chain[filled..=filled]);
            self.publish(rank, &changes, tokens);
        }
        self.publish(rank, &model.finish(held), tokens);
        let cached_tokens = hit.blocks() * block;
        let from_prefill = |reuses_own| received(reuses_own, prompt, cached_tokens);
        let received_tokens = reuses_own.map_or(0, from_prefill);
        stats[rank].count(prompt, cached_tokens, received_tokens);
        Served {
            rank,
            prompt_tokens: prompt,
            cached_tokens,
            received_tokens,
            output_ids: tokens.get(prompt..).unwrap_or_default().to_vec(),
            queued: Duration::ZERO,
            prefilled: Duration::ZERO,
        }
    }

    /// Each unit's counts, by DP rank.
    pub fn stats(&self) -> Vec<UnitStats> {
        let state = self.state.lock().unwrap();
        let held = |(rank, stats): (usize, &UnitStats)| UnitStats {
            device_blocks: state.0.device_blocks(rank),
            lower_blocks: state.0.lower_blocks(rank),
            ..*stats
        };
        state.1.iter().enumerate().map(held).collect()
    }
}

/// The answer to `prompt`: `tokens` ids that are a function of the prompt alone, as a
/// greedy engine's are, so that a prompt sent again is answered, and cached, alike.
pub fn answer(prompt: &[u32], tokens: usize) -> Vec<u32> {
    // The prompt's hash as one block seeds a splitmix64 sequence.
    let seed = cache_model::chain(prompt, prompt.len()).first().copied();
    let mut state = seed.unwrap_or(0);
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % ANSWER_VOCAB) as u32
    };
    (0..tokens).map(|_| next()).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Duration;

    use mesh::kv_events::{model::KvEvent, rank_state::Trust, wire, KvEventMonitor, SourceStatus};
    use serde_json::{json, Map, Value};
    use zeromq::{Socket, SocketRecv, SubSocket};

    use super::*;
    use crate::{service_model::tests::table, virtual_workers::kv_publisher::tests::followed};

    /// A `tokenizer.json`, in a directory of its own, of the words `a` to `i` (ids 2 to
    /// 10) and the roles of a chat (`user` 11, `assistant` 12, `system` 13), which as
    /// Llama's puts `<s>`, id 0, before a prompt. Its template writes each message as its
    /// role and its content, and ends on the role that answers.
    pub(crate) fn word_tokenizer(name: &str) -> PathBuf {
        let dir = format!("atomesh-mocker-{}-{name}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let words = [
            "<s>",
            "<unk>",
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "i",
            "user",
            "assistant",
            "system",
        ];
        let ids = words.iter().enumerate();
        let vocab: Map<String, Value> = ids
            .map(|(id, word)| (word.to_string(), json!(id)))
            .collect();
        let special = |id: usize| {
            json!({"id": id, "content": words[id], "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        };
        let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(0), special(1)], "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}});
        let template = "{% for message in messages %}{{ message['role'] }} \
                        {{ message['content'] }} {% endfor %}\
                        {% if add_generation_prompt %}assistant{% endif %}";
        let config = json!({"add_bos_token": true, "bos_token": "<s>", "chat_template": template});
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
        dir.join("tokenizer.json")
    }

    fn engine(capacity: usize, dp_size: usize, shared_group: bool) -> VirtualEngine {
        let config = EngineConfig {
            block_tokens: 4,
            capacity_blocks: Some(capacity),
            dp_size,
            shared_group,
            ..Default::default()
        };
        VirtualEngine::start(config).unwrap()
    }

    /// The next turn of a session reuses the prompt and the answer of the turn before, in
    /// full blocks, but never the block of its own last token.
    #[test]
    fn a_turn_reuses_the_prompt_and_the_answer_of_the_turn_before() {
        let engine = engine(64, 1, false);
        let prompt: Vec<u32> = (100..110).collect();
        let first = engine.serve(None, &prompt, answer(&prompt, 7));
        assert_eq!((first.prompt_tokens, first.cached_tokens), (10, 0));
        assert_eq!(first.output_ids, answer(&prompt, 7));
        // 10 + 7 tokens fill 4 blocks of 4.
        assert_eq!(engine.stats()[0].device_blocks, 4);

        let mut next = [prompt.as_slice(), &first.output_ids, &[7, 8, 9]].concat();
        let second = engine.serve(None, &next, Vec::new());
        assert_eq!((second.prompt_tokens, second.cached_tokens), (20, 16));
        // A prompt that ends at a block's end: the block of its last token is computed.
        next.truncate(16);
        assert_eq!(engine.serve(None, &next, Vec::new()).cached_tokens, 12);
        next.truncate(1);
        assert_eq!(engine.serve(None, &next, Vec::new()).cached_tokens, 0);
        assert_eq!(engine.serve(None, &[], Vec::new()).cached_tokens, 0);
        let stats = engine.stats()[0];
        let counted = (stats.requests, stats.prompt_tokens, stats.cached_tokens);
        assert_eq!(counted, (5, 10 + 20 + 16 + 1, 16 + 12));
    }

    /// A request is served by the rank it names, and one that names none by the next in
    /// turn; each rank has its own cache unless the ranks share one.
    #[test]
    fn each_dp_rank_is_a_unit() {
        let prompt: Vec<u32> = (0..9).collect();
        for shared in [false, true] {
            let engine = engine(8, 2, shared);
            assert_eq!(engine.serve(Some(1), &prompt, Vec::new()).rank, 1);
            let other = engine.serve(Some(0), &prompt, Vec::new());
            assert_eq!(
                (other.rank, other.cached_tokens),
                (0, if shared { 8 } else { 0 })
            );
            assert_eq!(engine.serve(Some(1), &prompt, Vec::new()).cached_tokens, 8);
            let ranks: Vec<usize> = (0..3)
                .map(|_| engine.serve(Some(7), &[], Vec::new()).rank)
                .collect();
            assert_eq!(ranks, [0, 1, 0]);
            assert_eq!(engine.stats()[1].requests, 3);
        }
    }

    /// The events of a request carry, block by block, the tokens of its prompt and its
    /// answer and the hashes the router computes for them, each run after its parent.
    #[tokio::test]
    async fn a_units_events_carry_the_routers_hashes_of_the_tokens() {
        let config = EngineConfig {
            block_tokens: 4,
            kv_events: Some(KvEventConfig::default()),
            ..Default::default()
        };
        let engine = VirtualEngine::start(config).unwrap();
        let engine = engine.publish_at("127.0.0.1").await.unwrap();
        let mut live = SubSocket::new();
        let endpoint = engine.kv_event_sources()["0"].endpoint.clone();
        live.connect(&endpoint).await.unwrap();
        live.subscribe("").await.unwrap();
        // A subscription misses what is published before it arrives.
        let mut subscribed = false;
        for _ in 0..200 {
            engine.publishers()[0].publish(vec![kv_publisher::removed(&[])]);
            let arrived = tokio::time::timeout(Duration::from_millis(50), live.recv());
            subscribed = arrived.await.is_ok();
            if subscribed {
                break;
            }
        }
        assert!(subscribed, "no batch arrived");
        let prompt: Vec<u32> = (100..110).collect();
        let served = engine.serve(None, &prompt, answer(&prompt, 10));
        let tokens = [prompt.as_slice(), &served.output_ids].concat();
        let chain = cache_model::chain(&tokens, 4);
        let (mut hashes, mut stored, mut runs) = (Vec::new(), Vec::new(), 0);
        while hashes.len() < chain.len() {
            let batch = tokio::time::timeout(Duration::from_secs(5), live.recv()).await;
            let batch = batch.unwrap_or_else(|_| panic!("no more batches after {hashes:?}"));
            let payload = batch.unwrap().into_vec().remove(2);
            for event in wire::decode(&payload, 4).unwrap().events {
                let KvEvent::Stored { parent, blocks } = event else {
                    continue;
                };
                assert_eq!(parent.map(|hash| hash.0), hashes.last().copied());
                hashes.extend(blocks.iter().map(|block| block.hash.0));
                stored.extend(blocks.iter().flat_map(|block| block.tokens.to_vec()));
                runs += 1;
            }
        }
        // The prompt's 2 blocks at once, then the block it ends in and 2 of the answer.
        assert_eq!((hashes, runs), (chain, 4));
        assert_eq!(stored, tokens);
    }

    /// The router's monitor, following a unit at the source the engine reports, indexes
    /// what the unit holds: the blocks of the prompts and of the answers, less the evicted.
    #[tokio::test]
    async fn the_router_indexes_the_blocks_a_unit_holds() {
        let config = EngineConfig {
            block_tokens: 4,
            capacity_blocks: Some(4),
            kv_events: Some(KvEventConfig::default()),
            ..Default::default()
        };
        let engine = VirtualEngine::start(config).unwrap();
        let engine = engine.publish_at("127.0.0.1").await.unwrap();
        let monitor = KvEventMonitor::start().unwrap();
        let source = engine.kv_event_sources()["0"].clone();
        monitor.attach("http://127.0.0.1:8000", "model", "regular", 0, source);
        // 10 + 14 tokens fill 6 blocks, 2 more than the unit keeps once the request has
        // finished; the 2 blocks of the next prompt then take the room of 2 more.
        let prompt: Vec<u32> = (100..110).collect();
        engine.serve(None, &prompt, answer(&prompt, 14));
        engine.serve(None, &(1..10).collect::<Vec<u32>>(), Vec::new());
        let publishers = engine.publishers();
        let settled = |sources: &[SourceStatus]| {
            sources[0].stored_blocks == 8 && sources[0].indexed_blocks == Some(4)
        };
        let status = followed(&monitor, &publishers, settled).await.remove(0);
        assert_eq!((status.trust, status.removed_blocks), (Trust::Exact, 4));
        assert!(
            status.dropped_events.is_empty(),
            "{:?}",
            status.dropped_events
        );
        assert_eq!(engine.stats()[0].device_blocks, 4);
    }

    /// An engine that times its requests with the test table: steps of 10 ms per 100
    /// tokens and 1 ms per running request, of 1000 tokens at most, for 2 requests at once.
    fn timed_engine() -> Arc<VirtualEngine> {
        timed_engine_of(None)
    }

    /// A timed engine whose unit holds `capacity` blocks.
    fn timed_engine_of(capacity: Option<usize>) -> Arc<VirtualEngine> {
        let table = table();
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            capacity_blocks: capacity,
            service: Some(service),
            ..Default::default()
        };
        Arc::new(VirtualEngine::start(config).unwrap())
    }

    /// The milliseconds from the arrival of a request's `leg` to the first token of its
    /// answer and to the last, and the leg as the unit served it.
    async fn timed_leg(
        engine: &Arc<VirtualEngine>,
        prompt: Vec<u32>,
        tokens: usize,
        leg: Leg,
    ) -> (f64, f64, Served) {
        let arrived = tokio::time::Instant::now();
        let elapsed = || arrived.elapsed().as_secs_f64() * 1000.0;
        let output = answer(&prompt, tokens);
        let served = async {
            let answering = engine.run(Some(0), &prompt, output, leg).await.unwrap();
            let first = elapsed();
            (first, answering.finish().await)
        };
        // A request that is never served ends the test, on a clock that does not wait.
        let served = tokio::time::timeout(Duration::from_secs(3600), served).await;
        let (first, served) = served.expect("the request is served");
        (first, elapsed(), served)
    }

    /// Waits for the end of the prefill of `transfer`, and not for ever.
    async fn hears(engine: &VirtualEngine, transfer: &str) -> bool {
        let heard = engine.prefilled(transfer);
        let heard = tokio::time::timeout(Duration::from_secs(60), heard).await;
        heard.expect("the prefill ends")
    }

    /// A prefill leg whose end is told under the id of `transfer`.
    fn prefill(transfer: &str) -> Leg {
        Leg::Prefill {
            transfer: Some(transfer.into()),
        }
    }

    /// A decode leg whose prefill ends after `ms` milliseconds.
    fn decode_after(ms: u64, reuses_own: bool) -> Leg {
        let prefilled = async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            Ok(())
        };
        Leg::Decode(Handoff {
            prefilled: Box::pin(prefilled),
            reuses_own,
        })
    }

    /// The milliseconds from a request's arrival to its first token and to its last, and
    /// the prompt tokens it reused.
    async fn timed(
        engine: &Arc<VirtualEngine>,
        prompt: Vec<u32>,
        tokens: usize,
    ) -> (f64, f64, usize) {
        let arrived = tokio::time::Instant::now();
        let elapsed = || arrived.elapsed().as_secs_f64() * 1000.0;
        let answering = engine
            .answer(Some(0), &prompt, answer(&prompt, tokens))
            .await;
        let first = elapsed();
        let served = answering.finish().await;
        (first, elapsed(), served.cached_tokens)
    }

    /// Timers fire on the millisecond after they are due.
    fn near(ms: f64, expected: f64) -> bool {
        (ms - expected).abs() <= 3.0
    }

    /// A request's first token comes after the steps its missed tokens take: three for
    /// 2500 tokens, of 1000, 1000 and 500, and one short step once the unit holds the
    /// prompt but for the block of its last token.
    #[tokio::test(start_paused = true)]
    async fn the_first_token_takes_the_time_of_the_tokens_missed() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..2500).collect();
        let (first, last, cached) = timed(&engine, prompt.clone(), 5).await;
        // Read 2, steps 101 + 101 + 51, first decode step 8; then 4 tokens of 4 ms.
        assert!(near(first, 263.0) && near(last, 279.0), "{first} {last}");
        assert_eq!(cached, 0);
        let (first, last, cached) = timed(&engine, prompt, 5).await;
        assert!(near(first, 11.4) && near(last, 27.4), "{first} {last}");
        assert_eq!(cached, 2496);
        assert_eq!(engine.stats()[0].requests, 2);
    }

    /// What a request misses enters the cache as it is computed, step by step: a request
    /// for the same prompt that starts to run after another's first step, of 1000 tokens,
    /// reuses the 62 blocks of that step and no block the other has yet to compute.
    #[tokio::test(start_paused = true)]
    async fn a_block_is_reused_once_the_step_that_computes_it_is_over() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..2500).collect();
        let later = async {
            tokio::time::sleep(Duration::from_millis(150)).await;
            timed(&engine, prompt.clone(), 1).await
        };
        let (first, second) = tokio::join!(timed(&engine, prompt.clone(), 1), later);
        assert_eq!((first.2, second.2), (0, 62 * 16));
        // Once both have finished, the unit holds the prompt but for its last block.
        assert_eq!(timed(&engine, prompt, 1).await.2, 2496);
    }

    /// A request waits for its share of a step, and for a slot of its unit: of three that
    /// come together, the second prefills after the first, whose prompt fills a step, and
    /// the third starts when the first has finished. Alone it is served in a fifth of
    /// the time.
    #[tokio::test(start_paused = true)]
    async fn a_request_waits_for_a_slot_and_for_its_share_of_a_step() {
        let engine = timed_engine();
        let prompt = |from: u32, tokens: u32| (from..from + tokens).collect::<Vec<u32>>();
        let (one, two, three) = tokio::join!(
            timed(&engine, prompt(10_000, 1000), 1),
            timed(&engine, prompt(20_000, 1000), 1),
            timed(&engine, prompt(30_000, 500), 1),
        );
        // Read 2, a step of 1000 tokens with 2 requests running 102, first decode step 8.
        assert!(near(one.0, 112.0), "{one:?}");
        // The next step is the second request's: 102 more.
        assert!(near(two.0, 214.0), "{two:?}");
        // A slot is free at 112; read 2; a step of 500 tokens, 52, starts at 206.
        assert!(near(three.0, 266.0), "{three:?}");
        let alone = timed(&timed_engine(), prompt(30_000, 500), 1).await;
        assert!(near(alone.0, 61.0), "{alone:?}");
    }

    /// A prefill unit answers when it has computed what it missed of the prompt, with no
    /// decode step after, and whoever waits for the blocks hears of it then: before the
    /// prefill, and at once after it.
    #[tokio::test(start_paused = true)]
    async fn a_prefill_unit_answers_when_it_has_computed_the_prompt() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..2500).collect();
        let heard = || async {
            let asked = tokio::time::Instant::now();
            assert!(hears(&engine, "first").await);
            asked.elapsed().as_secs_f64() * 1000.0
        };
        let leg = timed_leg(&engine, prompt.clone(), 1, prefill("first"));
        let ((first, last, served), waited) = tokio::join!(leg, heard());
        // Read 2, steps 101 + 101 + 51.
        assert!(near(first, 255.0) && near(last, 255.0), "{first} {last}");
        assert!(near(waited, 255.0), "{waited}");
        assert_eq!((served.cached_tokens, served.output_ids.len()), (0, 1));
        assert!(heard().await < 1.0);
        // The unit holds the prompt but for the block of its last token: read 2, a step 1.4.
        let (first, _, served) = timed_leg(&engine, prompt, 1, prefill("second")).await;
        assert!(near(first, 3.4), "{first}");
        assert_eq!((served.cached_tokens, served.received_tokens), (2496, 0));
    }

    /// A decode unit computes nothing of the prompt. It waits for the prefill unit, takes
    /// the hand-off of the blocks it receives, and decodes: all the blocks but the last
    /// token's when it holds none, the few it lacks once it holds the prompt, and all of
    /// them whatever it holds if the engine does not reuse its own.
    #[tokio::test(start_paused = true)]
    async fn a_decode_unit_takes_the_hand_off_and_computes_no_prompt() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..2500).collect();
        // The prefill ends after 255 ms; 2499 tokens are handed off in 3 + 24.99; the first
        // decode step takes 5, and the 4 tokens after the first 16.
        let leg = decode_after(255, true);
        let (first, last, served) = timed_leg(&engine, prompt.clone(), 5, leg).await;
        assert!(near(first, 288.0) && near(last, 304.0), "{first} {last}");
        assert_eq!((served.cached_tokens, served.received_tokens), (0, 2499));
        // Read 2, 3 tokens handed off in 3.03, the first decode step 5.
        let leg = decode_after(0, true);
        let (first, last, served) = timed_leg(&engine, prompt.clone(), 5, leg).await;
        assert!(near(first, 10.0) && near(last, 26.0), "{first} {last}");
        assert_eq!((served.cached_tokens, served.received_tokens), (2496, 3));
        // Read 2, 2500 tokens handed off in 3 + 25, the first decode step 5.
        let leg = decode_after(0, false);
        let (first, _, served) = timed_leg(&engine, prompt, 5, leg).await;
        assert!(near(first, 35.0), "{first}");
        assert_eq!((served.cached_tokens, served.received_tokens), (2496, 2500));
        let stats = engine.stats()[0];
        let counted = (stats.requests, stats.cached_tokens, stats.received_tokens);
        assert_eq!(counted, (3, 2 * 2496, 2499 + 3 + 2500));
    }

    /// The blocks a decode unit receives are in its cache when the hand-off is over,
    /// before its first token is out: a request for the same prompt that comes then holds
    /// them.
    #[tokio::test(start_paused = true)]
    async fn a_decode_unit_holds_the_blocks_it_received_before_its_first_token() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..100).collect();
        // The hand-off is over after 2 + 3.99 ms, and the first token is out at 11.
        let later = async {
            tokio::time::sleep(Duration::from_millis(8)).await;
            timed_leg(&engine, prompt.clone(), 1, decode_after(0, true)).await
        };
        let first = timed_leg(&engine, prompt.clone(), 1, decode_after(0, true));
        let (first, second) = tokio::join!(first, later);
        assert_eq!((first.2.cached_tokens, second.2.cached_tokens), (0, 96));
    }

    /// A decode request takes a slot of its unit when it has its blocks, not while it
    /// waits for them: two that wait do not hold up a third whose blocks come first. With
    /// their blocks, three requests share the unit's two slots.
    #[tokio::test(start_paused = true)]
    async fn a_decode_request_takes_a_slot_once_it_has_its_blocks() {
        let engine = timed_engine();
        let prompt = |from: u32| (from..from + 100).collect::<Vec<u32>>();
        let (slow, slower, quick) = tokio::join!(
            timed_leg(&engine, prompt(1000), 1, decode_after(300, true)),
            timed_leg(&engine, prompt(2000), 1, decode_after(300, true)),
            timed_leg(&engine, prompt(3000), 1, decode_after(10, true)),
        );
        // 99 tokens are handed off in 3.99, and the first decode step takes 5.
        assert!(near(quick.0, 19.0), "{quick:?}");
        assert!(
            near(slow.0, 309.0) && near(slower.0, 309.0),
            "{slow:?} {slower:?}"
        );
        // Read 2, the hand-off 3.99: two decode at 6, the third when a slot is free, at 11.
        let (one, two, three) = tokio::join!(
            timed_leg(&engine, prompt(4000), 1, decode_after(0, true)),
            timed_leg(&engine, prompt(5000), 1, decode_after(0, true)),
            timed_leg(&engine, prompt(6000), 1, decode_after(0, true)),
        );
        assert!(near(one.0, 11.0) && near(two.0, 11.0), "{one:?} {two:?}");
        assert!(near(three.0, 16.0), "{three:?}");
    }

    /// A decode request whose blocks do not come ends with the reason, is not counted, and
    /// lets go of the blocks it held: the unit can evict them for another prompt.
    #[tokio::test(start_paused = true)]
    async fn a_decode_request_whose_blocks_do_not_come_fails() {
        let engine = timed_engine_of(Some(7));
        let held: Vec<u32> = (0..96).collect();
        timed_leg(&engine, held.clone(), 1, Leg::Whole).await;
        let failed = Leg::Decode(Handoff {
            prefilled: Box::pin(async { Err("no prefill".to_string()) }),
            reuses_own: true,
        });
        let refused = engine.run(Some(0), &held, answer(&held, 3), failed).await;
        assert_eq!(refused.err().as_deref(), Some("no prefill"));
        assert_eq!(engine.stats()[0].requests, 1);
        // 7 blocks of another prompt take the room of the 6 blocks the unit held.
        let other: Vec<u32> = (1000..1112).collect();
        timed_leg(&engine, other, 1, Leg::Whole).await;
        assert_eq!(engine.stats()[0].device_blocks, 7);
        let (_, _, again) = timed_leg(&engine, held, 1, Leg::Whole).await;
        assert_eq!(again.cached_tokens, 0);
    }

    /// Without a service-time model the legs of a pair change the caches of its units as
    /// they do with one: the prefill unit holds the prompt, the decode unit the prompt and
    /// the answer, and each reuses of the next turn what it holds itself.
    #[tokio::test]
    async fn the_units_of_a_pair_each_hold_what_they_served() {
        let units = [engine(64, 1, false), engine(64, 1, false)].map(Arc::new);
        let [prefill_unit, decode_unit] = &units;
        async fn served(
            engine: &Arc<VirtualEngine>,
            prompt: &[u32],
            tokens: usize,
            leg: Leg,
        ) -> Served {
            let answering = engine.run(None, prompt, answer(prompt, tokens), leg);
            answering.await.unwrap().finish().await
        }
        let prompt: Vec<u32> = (100..110).collect();
        let first = served(prefill_unit, &prompt, 1, prefill("turn")).await;
        let counted = (first.cached_tokens, first.received_tokens);
        assert_eq!((counted, first.output_ids.len()), ((0, 0), 1));
        assert!(hears(prefill_unit, "turn").await);
        // The 10 tokens and the one of the answer fill 2 blocks of 4; with 7 of an answer, 4.
        assert_eq!(prefill_unit.stats()[0].device_blocks, 2);
        let answered = served(decode_unit, &prompt, 7, Leg::Decode(Handoff::ready(true))).await;
        assert_eq!((answered.cached_tokens, answered.received_tokens), (0, 9));
        assert_eq!(answered.output_ids, answer(&prompt, 7));
        assert_eq!(decode_unit.stats()[0].device_blocks, 4);

        let next = [prompt.as_slice(), &answered.output_ids, &[7, 8, 9]].concat();
        let second = served(prefill_unit, &next, 1, prefill("next")).await;
        assert_eq!((second.cached_tokens, second.received_tokens), (8, 0));
        let own = served(decode_unit, &next, 3, Leg::Decode(Handoff::ready(true))).await;
        assert_eq!((own.cached_tokens, own.received_tokens), (16, 3));
        let all = served(decode_unit, &next, 3, Leg::Decode(Handoff::ready(false))).await;
        assert_eq!((all.cached_tokens, all.received_tokens), (16, 20));
        let stats = decode_unit.stats()[0];
        assert_eq!((stats.cached_tokens, stats.received_tokens), (32, 32));
    }

    /// A timed engine with one slot whose requests take 50 ms to read.
    fn slow_reader() -> Arc<VirtualEngine> {
        let mut table = table();
        table.read_prompt_ms = 50.0;
        table.fingerprint.max_num_seqs = 1;
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        Arc::new(VirtualEngine::start(config).unwrap())
    }

    /// A request is read before it takes a slot of its unit, as a server reads a request
    /// before its engine sees it: of two that come together to a unit with one slot, the
    /// second is read while the first is, and waits only for the first's prefill and
    /// token. The unit says how long each waited in it and how long its prefill took.
    #[tokio::test(start_paused = true)]
    async fn a_request_is_read_before_it_takes_a_slot() {
        let engine = slow_reader();
        let prompt = |from: u32| (from..from + 100).collect::<Vec<u32>>();
        let (one, two) = tokio::join!(
            timed_leg(&engine, prompt(1000), 1, Leg::Whole),
            timed_leg(&engine, prompt(2000), 1, Leg::Whole),
        );
        // Read 50, a step of 100 tokens 11, the first decode step 8; then the same step
        // and token again for the second, which was read meanwhile.
        assert!(near(one.0, 69.0) && near(two.0, 88.0), "{one:?} {two:?}");
        let ms = |time: Duration| time.as_secs_f64() * 1000.0;
        let waits = [one.2.queued, two.2.queued].map(ms);
        assert!(near(waits[0], 0.0) && near(waits[1], 19.0), "{waits:?}");
        let prefills = [one.2.prefilled, two.2.prefilled].map(ms);
        assert!(
            near(prefills[0], 11.0) && near(prefills[1], 11.0),
            "{prefills:?}"
        );

        // A request holds no slot while it is read: one that comes 5 ms later and is read
        // in 10, its worker having spent 40 on it, takes the unit's one slot at 15 ms and
        // has its first token 19 later. The request that came first is read by 50 ms.
        let engine = slow_reader();
        let first_token = |from: u32, comes: u64, spent: u64| {
            let engine = engine.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(comes)).await;
                let prompt = prompt(from);
                let request = Request::of_tokens(&prompt, answer(&prompt, 1), 16);
                let request = request.spent(Duration::from_millis(spent));
                let arrived = tokio::time::Instant::now();
                let answering = engine.run_request(Some(0), request, Leg::Whole).await;
                let first = arrived.elapsed().as_secs_f64() * 1000.0;
                answering.unwrap().finish().await;
                first
            }
        };
        let (came_first, read_first) =
            tokio::join!(first_token(3000, 0, 0), first_token(4000, 5, 40));
        assert!(
            near(read_first, 29.0) && near(came_first, 69.0),
            "{read_first} {came_first}"
        );
    }

    /// What a worker spent on a request before its engine got it, as on tokenizing it,
    /// counts as part of reading it: the request is read for the rest of the time only,
    /// and not at all if more was spent.
    #[tokio::test(start_paused = true)]
    async fn the_time_a_worker_spent_on_a_request_counts_as_reading_it() {
        for (spent, first_token) in [(0, 69.0), (30, 39.0), (80, 19.0)] {
            let engine = slow_reader();
            let prompt: Vec<u32> = (0..100).collect();
            let request = Request::of_tokens(&prompt, answer(&prompt, 1), 16);
            let request = request.spent(Duration::from_millis(spent));
            let arrived = tokio::time::Instant::now();
            engine
                .run_request(Some(0), request, Leg::Whole)
                .await
                .unwrap();
            let first = arrived.elapsed().as_secs_f64() * 1000.0;
            assert!(near(first, first_token), "spent {spent}: {first}");
        }
    }

    /// A decode unit says how long a request waited for its blocks and a slot, from the
    /// time it was read, and how long its first decode step took.
    #[tokio::test(start_paused = true)]
    async fn a_decode_unit_says_how_long_a_request_waited_for_its_blocks() {
        let engine = timed_engine();
        let prompt: Vec<u32> = (0..2500).collect();
        let (_, _, served) = timed_leg(&engine, prompt, 5, decode_after(255, true)).await;
        // Read at 2; the prefill ends at 255 and the hand-off takes 27.99.
        let ms = |time: Duration| time.as_secs_f64() * 1000.0;
        let (queued, first_step) = (ms(served.queued), ms(served.prefilled));
        assert!(
            near(queued, 281.0) && near(first_step, 5.0),
            "{queued} {first_step}"
        );
    }

    /// A request whose caller goes away is aborted where it is: its slot is free again,
    /// the unit's steps compute no more of its prompt, and what it held of the cache is
    /// given back as a finished request's is, so that the unit evicts down to its capacity.
    #[tokio::test(start_paused = true)]
    async fn a_request_whose_caller_goes_away_is_aborted() {
        // A unit of 100 blocks, 1600 tokens; a prompt of 5000 takes five steps of 101 ms.
        let engine = timed_engine_of(Some(100));
        let long: Vec<u32> = (0..5000).collect();
        let serving = engine.run(Some(0), &long, answer(&long, 1), Leg::Whole);
        // The caller goes away in the third step: the request holds the 125 blocks of two.
        let gone = tokio::time::timeout(Duration::from_millis(250), serving).await;
        assert!(gone.is_err());
        let unit = &engine.services[0];
        let state = || {
            (
                unit.slots.available_permits(),
                engine.stats()[0].device_blocks,
            )
        };
        assert_eq!(state(), (1, 125));
        // The engine hears of it, and nothing of the request is left in the unit.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(state(), (2, 100));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(state(), (2, 100));
        // The next request is served as on an idle unit: read 2, a step of 500 tokens
        // 51, the first decode step 8.
        let prompt: Vec<u32> = (30_000..30_500).collect();
        let (first, _, _) = timed(&engine, prompt, 1).await;
        assert!(near(first, 61.0), "{first}");
        // A request that was aborted is not one the unit served.
        assert_eq!(engine.stats()[0].requests, 1);
    }

    /// What a step takes more for a running request is counted for the requests the
    /// engine runs, those a step was scheduled for: a request that waits for its first
    /// step holds a slot of the unit and is in the engine's queue, as its step logs count
    /// it, and a backlog does not slow the steps it waits for.
    #[tokio::test(start_paused = true)]
    async fn a_request_that_waits_for_its_first_step_does_not_slow_the_steps() {
        let mut table = table();
        table.fingerprint.max_num_seqs = 8;
        table.per_request_ms = 10.0;
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        let engine = Arc::new(VirtualEngine::start(config).unwrap());
        // Five prompts of a step's 1000 tokens each, at once: a step carries one of them,
        // 100 ms and 10 for the one request it runs, whatever waits behind it.
        let leg = |request: u32| {
            let prompt: Vec<u32> = (request * 10_000..request * 10_000 + 1000).collect();
            let engine = engine.clone();
            async move { timed_leg(&engine, prompt, 1, prefill(&request.to_string())).await }
        };
        let (a, b, c, d, e) = tokio::join!(leg(1), leg(2), leg(3), leg(4), leg(5));
        let mut prefilled: Vec<f64> = [a, b, c, d, e].iter().map(|leg| leg.0).collect();
        prefilled.sort_by(f64::total_cmp);
        // The first step runs one request, 110 ms. Each later one runs two, 120 ms: its
        // own, and the one before, whose answer is not out when the step begins. With
        // the requests that wait counted, the steps would take 150, 140, 130 ms.
        for (step, first) in prefilled.iter().enumerate() {
            let expected = 112.0 + 120.0 * step as f64;
            assert!(near(*first, expected), "{prefilled:?}");
        }
    }

    /// A unit that schedules ahead puts a request that comes while a step runs behind the
    /// step already scheduled, and counts it as scheduled from then: its prefill is the
    /// scheduled step and its own. A unit that does not schedules it when its own step
    /// begins. Its first token comes at the same time.
    #[tokio::test(start_paused = true)]
    async fn a_unit_that_schedules_ahead_counts_the_step_before_a_requests_as_its_prefill() {
        for (ahead, queued, prefilled) in [(true, 51.0, 154.0), (false, 153.0, 52.0)] {
            let mut table = table();
            table.schedules_ahead = ahead;
            let service = ServiceConfig {
                serving: table.fingerprint.clone(),
                table,
            };
            let config = EngineConfig {
                service: Some(service),
                ..Default::default()
            };
            let engine = Arc::new(VirtualEngine::start(config).unwrap());
            // The first request's two steps of 1000 tokens run from 2 to 103 and to 205 ms.
            let long: Vec<u32> = (0..2000).collect();
            let short: Vec<u32> = (10_000..10_500).collect();
            let later = async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                timed_leg(&engine, short, 1, Leg::Whole).await
            };
            let first = timed_leg(&engine, long, 1, Leg::Whole);
            let (_, (first_token, _, served)) = tokio::join!(first, later);
            let ms = |time: Duration| time.as_secs_f64() * 1000.0;
            let (waited, took) = (ms(served.queued), ms(served.prefilled));
            assert!(
                near(waited, queued) && near(took, prefilled),
                "{ahead} {served:?}"
            );
            // Seen at 52 ms; its step of 52 ms begins at 205; the first decode step 8.
            assert!(near(first_token, 215.0), "{ahead} {first_token}");
        }
    }

    /// Rule 11 of the shared vectors: an answer adds the blocks that prompt and answer
    /// fill together beyond the prompt's own, `(prompt + answer) / block - prompt / block`
    /// and not `answer / block`, for it first completes the block the prompt left partial;
    /// and the next prompt is cut into blocks from the start of prompt and answer. So
    /// without the service-time model and with it, where the blocks enter as they fill.
    #[tokio::test(start_paused = true)]
    async fn an_answer_adds_the_blocks_it_fills_with_the_prompt_beyond_the_prompts_own() {
        // Blocks of 4: a prompt, its answer, and the blocks the unit then holds.
        for (prompt, tokens, blocks) in
            [(10_u32, 7, 4), (9, 3, 3), (8, 3, 2), (3, 1, 1), (10, 1, 2)]
        {
            let engine = engine(64, 1, false);
            let prompt: Vec<u32> = (100..100 + prompt).collect();
            engine.serve(None, &prompt, answer(&prompt, tokens));
            assert_eq!(blocks, (prompt.len() + tokens) / 4);
            assert_eq!(
                engine.stats()[0].device_blocks,
                blocks,
                "{} + {tokens}",
                prompt.len()
            );
        }
        // Blocks of 16, on a timed engine: 2 blocks of the prompt, and 2, 1 and none more.
        for (prompt, tokens, blocks) in [(40_u32, 30, 4), (33, 15, 3), (32, 15, 2)] {
            let engine = timed_engine();
            let prompt: Vec<u32> = (100..100 + prompt).collect();
            timed(&engine, prompt.clone(), tokens).await;
            assert_eq!(blocks, (prompt.len() + tokens) / 16);
            assert_eq!(
                engine.stats()[0].device_blocks,
                blocks,
                "{} + {tokens}",
                prompt.len()
            );
            // The next turn goes on with the answer and 20 tokens: it reuses every block.
            let next = [prompt.as_slice(), &answer(&prompt, tokens), &[7; 20]].concat();
            let (_, _, cached) = timed(&engine, next, 1).await;
            assert_eq!(cached, blocks * 16, "{} + {tokens}", prompt.len());
        }
    }

    /// Where the engine bounds what one prompt gets of a step, a long prompt no longer
    /// holds the step: a short request that comes behind it is computed beside it, in
    /// the rest of the step, and has its first token sooner. The long prompt takes more
    /// steps; the tokens computed are the same. A prompt that is the unit's only request
    /// gets the steps whole.
    #[tokio::test(start_paused = true)]
    async fn a_long_prompt_leaves_the_rest_of_a_step_to_the_requests_behind_it() {
        let engine_of = |bound: usize| {
            let mut table = table();
            table.fingerprint.long_prefill_token_threshold = bound;
            let service = ServiceConfig {
                serving: table.fingerprint.clone(),
                table,
            };
            let config = EngineConfig {
                service: Some(service),
                ..Default::default()
            };
            Arc::new(VirtualEngine::start(config).unwrap())
        };
        let long: Vec<u32> = (0..2000).collect();
        let short: Vec<u32> = (10_000..10_300).collect();
        // Without a bound: steps of 1000 tokens to 103 and 205 ms for the long prompt,
        // then 300 tokens to 237 ms. With 400 a prompt: the first step is the long
        // prompt's own, which is alone; then 400 + 300 tokens to 175 ms, and the 600 left,
        // alone again, to 237 ms.
        for (bound, long_first, short_first) in [(0, 213.0, 195.0), (400, 245.0, 133.0)] {
            let engine = engine_of(bound);
            let behind = async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                timed(&engine, short.clone(), 1).await
            };
            let (ahead, behind) = tokio::join!(timed(&engine, long.clone(), 1), behind);
            assert!(
                near(ahead.0, long_first) && near(behind.0, short_first),
                "a prompt gets {bound}: {ahead:?} {behind:?}"
            );
            let stats = engine.stats()[0];
            let computed = stats.prompt_tokens - stats.cached_tokens;
            assert_eq!((computed, stats.device_blocks), (2300, 125 + 18));
        }
        // Alone, the long prompt has the steps to itself: 1000 and 1000 tokens.
        let (first, _, _) = timed(&engine_of(400), long, 1).await;
        assert!(near(first, 212.0), "{first}");
    }

    /// Units of one group step together: a step lasts as long as the longest of their
    /// batches, so a short prompt on one unit is not done before the long step of the
    /// other, and a request that comes to an idle unit while the other's step runs waits
    /// for the end of that step. Units without a group step on their own.
    #[tokio::test(start_paused = true)]
    async fn units_of_a_group_step_together() {
        let first_token = |engine: &Arc<VirtualEngine>, rank: usize, tokens: u32, comes: u64| {
            let engine = engine.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(comes)).await;
                let prompt: Vec<u32> = (rank as u32 * 100_000..).take(tokens as usize).collect();
                let arrived = tokio::time::Instant::now();
                let output = answer(&prompt, 1);
                let answering = engine.run(Some(rank), &prompt, output, Leg::Whole).await;
                let first = arrived.elapsed().as_secs_f64() * 1000.0;
                answering.unwrap().finish().await;
                first
            }
        };
        // Alone a prompt of 200 tokens is read in 2 ms, computed in a step of 21 and
        // answered 8 later; the other unit's step of 1000 tokens runs from 2 to 103 ms.
        for (together, at_once, later) in [(true, 111.0, 82.0), (false, 31.0, 31.0)] {
            let group = StepGroup::default();
            let engine = |groups: Vec<StepGroup>| {
                let table = table();
                let service = ServiceConfig {
                    serving: table.fingerprint.clone(),
                    table,
                };
                let config = EngineConfig {
                    dp_size: 2,
                    service: Some(service),
                    step_groups: groups,
                    ..Default::default()
                };
                Arc::new(VirtualEngine::start(config).unwrap())
            };
            let groups = match together {
                true => vec![group.clone(), group.clone()],
                false => Vec::new(),
            };
            // The short prompt comes with the long one, and its step is the long one's.
            let ranks = engine(groups.clone());
            let (long, short) = tokio::join!(
                first_token(&ranks, 0, 1000, 0),
                first_token(&ranks, 1, 200, 0)
            );
            assert!(
                near(long, 111.0) && near(short, at_once),
                "{together} {long} {short}"
            );
            // It comes at 50 ms, to a unit with nothing to do: its step begins at 103 ms.
            let ranks = engine(groups);
            let (_, short) = tokio::join!(
                first_token(&ranks, 0, 1000, 0),
                first_token(&ranks, 1, 200, 50)
            );
            assert!(near(short, later), "{together} {short}");
        }
    }

    /// A request of which only the hashes of its blocks are known, as a recorded run
    /// gives them, is served as one of tokens: its prompt fills the blocks, the next
    /// request for them reuses all but the last, and its answer, which fills no block, is
    /// decoded in one go. A unit publishes nothing for it.
    #[tokio::test(start_paused = true)]
    async fn a_request_of_block_hashes_is_served_as_one_of_tokens() {
        let table = table();
        let service = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let config = EngineConfig {
            kv_events: Some(KvEventConfig::default()),
            service: Some(service),
            ..Default::default()
        };
        let engine = VirtualEngine::start(config).unwrap();
        let engine = Arc::new(engine.publish_at("127.0.0.1").await.unwrap());
        let blocks: Vec<u64> = (1..=100).collect();
        for (cached, first_token, last_token) in [(0, 173.0, 189.0), (1584, 11.6, 27.6)] {
            let request = Request::of_blocks(blocks.clone(), 5, 16);
            let arrived = tokio::time::Instant::now();
            let elapsed = || arrived.elapsed().as_secs_f64() * 1000.0;
            let answering = engine.run_request(Some(0), request, Leg::Whole).await;
            let first = elapsed();
            let served = answering.unwrap().finish().await;
            // Read 2, steps of 1000 and 600 tokens 101 + 61 (then one of 16: 2.6), the
            // first decode step 8; the 4 tokens after it 16.
            assert!(near(first, first_token), "{first}");
            assert!(near(elapsed(), last_token), "{}", elapsed());
            assert_eq!((served.prompt_tokens, served.cached_tokens), (1600, cached));
            assert!(served.output_ids.is_empty());
        }
        assert_eq!(engine.stats()[0].device_blocks, 100);
        // Only the clear of the unit's start was ever queued for publishing.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(engine.publishers()[0].published(), 1);
    }

    /// A table measured on another serving configuration is refused.
    #[tokio::test]
    async fn an_engine_refuses_a_table_of_another_serving_configuration() {
        let table = table();
        let serving = Fingerprint {
            parallelism: "TP8".into(),
            ..table.fingerprint.clone()
        };
        let config = |service| EngineConfig {
            service: Some(service),
            ..Default::default()
        };
        let other = ServiceConfig {
            table: table.clone(),
            serving,
        };
        let refused = VirtualEngine::start(config(other)).unwrap_err().to_string();
        assert!(
            refused.contains("TP8") && refused.contains("TP1"),
            "{refused}"
        );
        // Blocks of another size than the engine's are refused too.
        let own = ServiceConfig {
            serving: table.fingerprint.clone(),
            table,
        };
        let blocks = EngineConfig {
            block_tokens: 4,
            ..config(own)
        };
        assert!(VirtualEngine::start(blocks).is_err());
    }

    #[test]
    fn an_answer_is_a_function_of_its_prompt() {
        let (one, other) = (answer(&[1, 2, 3], 64), answer(&[1, 2, 4], 64));
        assert_eq!(one, answer(&[1, 2, 3], 64));
        assert_eq!(one[..8], answer(&[1, 2, 3], 8)[..]);
        assert_ne!(one, other);
        assert!(one.iter().all(|&id| u64::from(id) < ANSWER_VOCAB));
        assert_eq!(answer(&[], 2).len(), 2);
    }
}
