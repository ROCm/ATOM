//! Parallel switch controller: GPU groups that host two ATOM servers, a
//! decode "owner" (e.g. TP4) and a prefill "guest" (e.g. PP4), one serving at
//! a time (`atom/parallel_switch` in the engine). Both are registered workers
//! (decode and prefill); this controller decides which one of each pair
//! serves, from the prefill and decode pressure the router sees, and switches
//! a pair through the engines' `POST /parallel_switch` (drain, stop, move the
//! weights, start).
//!
//! Policy: two bars with hysteresis. A pair goes to prefill when the prefill
//! side is above `high` while decode is below `low` (and back the other way),
//! smoothed with an EWMA, one switch at a time, each pair staying at least
//! `min_dwell_secs` and never leaving a side with no worker.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::core::WorkerRegistry;

/// The engine's `/health` detail while a pair's server is not serving.
pub const STOPPED: &str = "parallel switch: stopped";

/// Whether a `/health` answer is a pair's server that is up but not serving.
pub fn is_stopped_answer(status: Option<reqwest::StatusCode>, body: &str) -> bool {
    status == Some(reqwest::StatusCode::SERVICE_UNAVAILABLE) && body.contains(STOPPED)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SwitchPair {
    /// The decode server (allocates the weight arenas, runs the moves).
    pub owner_url: String,
    /// The prefill server on the same GPUs.
    pub guest_url: String,
    /// More prefill servers on the owner's other GPUs (an owner of 8 GPUs,
    /// two PP4 guests): every guest switches with the owner.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more_guest_urls: Vec<String>,
}

impl SwitchPair {
    /// Every guest of the pair, the first one first.
    pub fn guests(&self) -> Vec<&String> {
        std::iter::once(&self.guest_url)
            .chain(&self.more_guest_urls)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ParallelSwitchConfig {
    pub pairs: Vec<SwitchPair>,
    pub interval_secs: u64,
    pub min_dwell_secs: u64,
    /// Pressure above which a side asks for a group.
    pub high: f64,
    /// Pressure the other side must be below to give one.
    pub low: f64,
    /// Requests queued or running on one prefill worker at pressure 1.
    pub p_capacity_requests: f64,
    /// Requests one decode worker serves at pressure 1.
    pub d_capacity_requests: f64,
    pub ewma_alpha: f64,
    /// Longest wait after a drain for the leaving server's requests to
    /// finish (the router's in-flight count reaching 0).
    pub drain_secs: u64,
    pub request_timeout_secs: u64,
    /// The pairs share one KV pool (`--parallel-switch-share-kv` on the
    /// engines): each side clears its KV index around the move.
    pub shared_kv: bool,
    /// Recent conversations the coming server warms up after its start.
    pub warm: u64,
    /// No switch in the first seconds after the controller starts: a cold
    /// prefix cache looks like a prefill surge that is gone once it warms.
    pub warmup_secs: u64,
    /// Decode pressure 1 at this time per output token of a request (ms):
    /// a decode worker slows down well before its running count reaches any
    /// fixed capacity. 0 = by the running count alone.
    pub d_tpot_target_ms: f64,
    /// Prompt tokens one prefill worker computes per second at pressure 1
    /// (cache hits excluded). A prefill worker whose queue only waits on the
    /// decode side (its KV held for pulls) is not busy; its compute rate
    /// tells. 0 = by the queued and running count.
    pub p_tokens_per_sec: f64,
    /// For tests and measurements: switch pair 0 at these seconds after the
    /// controller starts, to these sides, and on no load of its own.
    pub schedule: Vec<(u64, Side)>,
    /// A decode switching to prefill is evacuated after its step (its streams
    /// go on on other decodes) instead of drained.
    pub evacuate: bool,
    /// How long an evacuating switch waits for the other decodes to pull the
    /// evacuated streams' KV before it moves the weights. Not needed with a
    /// shared pool: the blocks still to pull are handed over locked, and the
    /// stopped decode keeps serving them. Without one, the move would clear
    /// what is not pulled yet, which those streams then recompute.
    pub migrate_wait_ms: u64,
    /// Forecast-guided switching: each tick, predict the output tokens of the
    /// next `forecast_secs` for staying and for each possible switch (from the
    /// measured per-worker capacities, the decode backlog and the switch
    /// cost), and switch when a switch wins by `balance_margin`. Falls back to
    /// the threshold rule until both capacities are measured.
    pub balance: bool,
    pub balance_margin: f64,
    /// No capacity sample for this long after the split changes.
    pub balance_settle_secs: u64,
    /// Nor in the first seconds of the controller (a cold cache).
    pub balance_warmup_secs: u64,
    /// The horizon the switch must pay off in.
    pub forecast_secs: u64,
    /// A switching group serves nothing for this long, then ramps up
    /// linearly over `switch_ramp_secs`.
    pub switch_cost_secs: f64,
    pub switch_ramp_secs: f64,
}

impl Default for ParallelSwitchConfig {
    fn default() -> Self {
        Self {
            pairs: vec![],
            interval_secs: 5,
            min_dwell_secs: 300,
            high: 0.85,
            low: 0.6,
            p_capacity_requests: 24.0,
            d_capacity_requests: 64.0,
            ewma_alpha: 0.3,
            drain_secs: 180,
            request_timeout_secs: 900,
            shared_kv: false,
            warm: 0,
            warmup_secs: 0,
            d_tpot_target_ms: 0.0,
            p_tokens_per_sec: 0.0,
            schedule: vec![],
            evacuate: false,
            migrate_wait_ms: 0,
            balance: false,
            balance_margin: 0.03,
            balance_settle_secs: 30,
            balance_warmup_secs: 300,
            forecast_secs: 60,
            switch_cost_secs: 1.0,
            switch_ramp_secs: 20.0,
        }
    }
}

impl ParallelSwitchConfig {
    /// `SECS:decode|prefill` entries, comma separated, in time order.
    pub fn parse_schedule(arg: &str) -> Result<Vec<(u64, Side)>, String> {
        let mut out: Vec<(u64, Side)> = vec![];
        for e in arg.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let (t, side) = e
                .split_once(':')
                .ok_or_else(|| format!("{e}: want SECS:decode|prefill"))?;
            let t: u64 = t.parse().map_err(|_| format!("{e}: bad seconds"))?;
            let side = match side {
                "decode" => Side::Decode,
                "prefill" => Side::Prefill,
                _ => return Err(format!("{e}: side is decode or prefill")),
            };
            if out.last().is_some_and(|(last, _)| *last > t) {
                return Err(format!("{e}: out of time order"));
            }
            out.push((t, side));
        }
        Ok(out)
    }

    /// `OWNER_URL=GUEST_URL[,GUEST_URL...]` arguments.
    pub fn parse_pairs(args: &[String]) -> Result<Vec<SwitchPair>, String> {
        args.iter()
            .map(|a| {
                let bad = || {
                    format!(
                        "--parallel-switch-pair wants OWNER_URL=GUEST_URL[,GUEST_URL...], got {a}"
                    )
                };
                let (o, g) = a.split_once('=').ok_or_else(bad)?;
                let mut guests = g.split(',').map(str::to_string);
                match guests.next() {
                    Some(first) if !o.is_empty() && !first.is_empty() => {
                        let more: Vec<String> = guests.collect();
                        if more.iter().any(String::is_empty) {
                            return Err(bad());
                        }
                        Ok(SwitchPair {
                            owner_url: o.to_string(),
                            guest_url: first,
                            more_guest_urls: more,
                        })
                    }
                    _ => Err(bad()),
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    /// The owner serves: the group decodes.
    Decode,
    /// The guest serves: the group prefills.
    Prefill,
}

#[derive(Debug, Clone)]
pub struct PairState {
    pub side: Side,
    pub since: Instant,
    /// When the controller started (the warmup guard counts from it).
    pub started: Option<Instant>,
}

/// What the router sees, summed over the serving workers of each side.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadSample {
    pub prefill_requests: f64,
    pub prefill_workers: usize,
    pub decode_requests: f64,
    pub decode_workers: usize,
    /// Output tokens the serving decode workers made so far (a counter).
    pub decode_tokens_total: f64,
    /// Prompt tokens the serving prefill workers computed so far, cache hits
    /// excluded (a counter).
    pub prefill_computed_total: f64,
    /// Requests queued (not running) on the prefill workers.
    pub prefill_waiting: f64,
    /// Prefill workers running a request now.
    pub prefill_busy: usize,
    /// Requests queued (not running) on the decode workers.
    pub decode_waiting: f64,
    /// The fullest decode worker's KV cache usage (0..1).
    pub decode_kv_max: f64,
    /// Requests the decode workers finished so far (a counter).
    pub decode_finished_total: f64,
}

/// Smoothed pressures and the decision rule (pure, for tests).
#[derive(Debug, Default)]
pub struct Policy {
    pub p: Option<f64>,
    pub d: Option<f64>,
    /// The previous sample's decode token counter and time (for the TPOT).
    pub last_tokens: Option<(f64, Instant)>,
    /// The previous sample's prefill computed-token counter and time.
    pub last_prefill: Option<(f64, Instant)>,
}

impl Policy {
    pub fn observe(&mut self, s: &LoadSample, cfg: &ParallelSwitchConfig) -> (f64, f64) {
        let mut p_now =
            s.prefill_requests / (s.prefill_workers.max(1) as f64 * cfg.p_capacity_requests);
        if cfg.p_tokens_per_sec > 0.0 {
            let now = Instant::now();
            if let Some((tokens, at)) = self.last_prefill {
                let secs = now.duration_since(at).as_secs_f64();
                if secs > 0.0 {
                    let rate = (s.prefill_computed_total - tokens).max(0.0) / secs;
                    p_now = rate / (s.prefill_workers.max(1) as f64 * cfg.p_tokens_per_sec);
                }
            }
            self.last_prefill = Some((s.prefill_computed_total, now));
        }
        let mut d_now =
            s.decode_requests / (s.decode_workers.max(1) as f64 * cfg.d_capacity_requests);
        if cfg.d_tpot_target_ms > 0.0 {
            let now = Instant::now();
            if let Some((tokens, at)) = self.last_tokens {
                let made = s.decode_tokens_total - tokens;
                let secs = now.duration_since(at).as_secs_f64();
                // each running request's time per output token over the interval
                if made > 0.0 && secs > 0.0 && s.decode_requests > 0.0 {
                    let tpot_ms = 1000.0 * secs * s.decode_requests / made;
                    d_now = d_now.max(tpot_ms / cfg.d_tpot_target_ms);
                }
            }
            self.last_tokens = Some((s.decode_tokens_total, now));
        }
        let a = cfg.ewma_alpha;
        let p = self.p.map_or(p_now, |v| a * p_now + (1.0 - a) * v);
        let d = self.d.map_or(d_now, |v| a * d_now + (1.0 - a) * v);
        self.p = Some(p);
        self.d = Some(d);
        (p, d)
    }

    /// The pair to switch and the side it goes to, if any.
    pub fn decide(
        &self,
        pairs: &[PairState],
        s: &LoadSample,
        now: Instant,
        cfg: &ParallelSwitchConfig,
    ) -> Option<(usize, Side)> {
        let (p, d) = (self.p?, self.d?);
        let dwell = Duration::from_secs(cfg.min_dwell_secs);
        let warmup = Duration::from_secs(cfg.warmup_secs);
        if pairs
            .iter()
            .any(|st| st.started.is_some_and(|t| now.duration_since(t) < warmup))
        {
            return None;
        }
        let free = |want: Side| {
            pairs
                .iter()
                .enumerate()
                .find(|(_, st)| st.side != want && now.duration_since(st.since) >= dwell)
                .map(|(i, _)| (i, want))
        };
        if p > cfg.high && d < cfg.low && s.decode_workers > 1 {
            return free(Side::Prefill);
        }
        if d > cfg.high && p < cfg.low && s.prefill_workers > 1 {
            return free(Side::Decode);
        }
        None
    }
}

/// Per-worker capacities measured online, in output tokens per second
/// (pure, for tests). Decode's is sampled while it is the bottleneck (its KV
/// nearly full); prefill's otherwise, from the output rate over the
/// fraction of time the prefill workers are busy.
#[derive(Debug, Default)]
pub struct Estimator {
    pub out_rate: Option<f64>,
    pub c_p: Option<f64>,
    pub c_d: Option<f64>,
    /// Mean output tokens per finished request (the decode backlog's size).
    pub out_per_req: Option<f64>,
    p_busy: Option<f64>,
    started: Option<Instant>,
    split: Option<(usize, usize, Instant)>,
    last: Option<(f64, f64, Instant)>,
}

fn ewma(old: Option<f64>, new: f64, a: f64) -> Option<f64> {
    Some(old.map_or(new, |v| a * new + (1.0 - a) * v))
}

impl Estimator {
    pub fn observe(&mut self, s: &LoadSample, now: Instant, cfg: &ParallelSwitchConfig) {
        let (np, nd) = (s.prefill_workers, s.decode_workers);
        if !matches!(self.split, Some((p, d, _)) if p == np && d == nd) {
            self.split = Some((np, nd, now));
            self.last = None;
        }
        let (_, _, since) = self.split.expect("set above");
        let last = self
            .last
            .replace((s.decode_tokens_total, s.decode_finished_total, now));
        if np == 0
            || nd == 0
            || now.duration_since(since) < Duration::from_secs(cfg.balance_settle_secs)
        {
            return;
        }
        let Some((tokens, finished, at)) = last else {
            return;
        };
        let secs = now.duration_since(at).as_secs_f64();
        if secs <= 0.0 {
            return;
        }
        let made = (s.decode_tokens_total - tokens).max(0.0);
        let done = (s.decode_finished_total - finished).max(0.0);
        if done > 0.0 {
            self.out_per_req = ewma(self.out_per_req, made / done, 0.1);
        }
        let rate = made / secs;
        self.out_rate = ewma(self.out_rate, rate, 0.2);
        let out = self.out_rate.expect("set above");
        self.p_busy = ewma(self.p_busy, s.prefill_busy as f64 / np as f64, 0.2);
        if now.duration_since(*self.started.get_or_insert(since))
            < Duration::from_secs(cfg.balance_warmup_secs)
        {
            return;
        }
        // Decode is the bottleneck when its KV is nearly full (its queue also
        // holds requests whose KV is still arriving: not a capacity signal).
        let d_bound = s.decode_kv_max >= 0.9;
        if d_bound {
            self.c_d = ewma(self.c_d, out / nd as f64, 0.1);
        } else if s.prefill_busy > 0 || s.prefill_waiting > 0.0 {
            // Prefill makes what decode takes; busy part of the time, one
            // worker could make out / busy.
            let busy = self.p_busy.unwrap_or(1.0).max(0.2);
            self.c_p = ewma(self.c_p, out / np as f64 / busy, 0.1);
        }
    }

    /// Output tokens over `cfg.forecast_secs` with `np` prefill and `nd`
    /// decode workers, `moving` the side one switching group goes to (it
    /// serves nothing for the switch cost, then ramps up), starting from a
    /// decode backlog of `backlog` output tokens. A fluid model: prefill
    /// feeds decode work at its capacity, decode drains it at its own.
    pub fn forecast(
        &self,
        np: usize,
        nd: usize,
        moving: Option<Side>,
        backlog: f64,
        cfg: &ParallelSwitchConfig,
    ) -> Option<f64> {
        let (c_p, c_d) = (self.c_p?, self.c_d?);
        let mut work = backlog;
        let mut total = 0.0;
        for t in 0..cfg.forecast_secs {
            let t = t as f64 + 0.5;
            let ramp = if t < cfg.switch_cost_secs {
                0.0
            } else if cfg.switch_ramp_secs > 0.0 {
                ((t - cfg.switch_cost_secs) / cfg.switch_ramp_secs).min(1.0)
            } else {
                1.0
            };
            let (p_eff, d_eff) = match moving {
                Some(Side::Prefill) => (np as f64 - 1.0 + ramp, nd as f64),
                Some(Side::Decode) => (np as f64, nd as f64 - 1.0 + ramp),
                None => (np as f64, nd as f64),
            };
            work += p_eff * c_p;
            let out = (d_eff * c_d).min(work);
            work -= out;
            total += out;
        }
        Some(total)
    }

    /// The decode backlog now, in output tokens.
    pub fn backlog(&self, s: &LoadSample) -> f64 {
        s.decode_waiting * self.out_per_req.unwrap_or(1000.0)
    }
}

/// The switch the forecast prefers, if any; `None` from the forecast when a
/// capacity is not measured yet (the caller falls back to the thresholds).
pub fn decide_forecast(
    est: &Estimator,
    pairs: &[PairState],
    s: &LoadSample,
    now: Instant,
    cfg: &ParallelSwitchConfig,
) -> Option<Option<(usize, Side, f64, f64)>> {
    let (np, nd) = (s.prefill_workers, s.decode_workers);
    let backlog = est.backlog(s);
    let stay = est.forecast(np, nd, None, backlog, cfg)?;
    let dwell = Duration::from_secs(cfg.min_dwell_secs);
    let mut best: Option<(usize, Side, f64, f64)> = None;
    for (want, np2, nd2) in [
        (Side::Prefill, np + 1, nd.wrapping_sub(1)),
        (Side::Decode, np.wrapping_sub(1), nd + 1),
    ] {
        if np2 == 0 || nd2 == 0 || np2 > np + nd || nd2 > np + nd {
            continue;
        }
        let Some(i) = pairs
            .iter()
            .position(|st| st.side != want && now.duration_since(st.since) >= dwell)
        else {
            continue;
        };
        let got = est.forecast(np2, nd2, Some(want), backlog, cfg)?;
        if got > stay * (1.0 + cfg.balance_margin) && best.is_none_or(|b| got > b.3) {
            best = Some((i, want, stay, got));
        }
    }
    Some(best)
}

/// The engine calls a switch makes (a trait so tests need no server).
#[async_trait::async_trait]
pub trait EngineClient: Send + Sync {
    async fn post(&self, url: &str, body: Value) -> Result<Value, String>;
    /// Whether the server serves (`/health` 200) or is stopped by a switch;
    /// an error for anything else.
    async fn serving(&self, url: &str) -> Result<bool, String>;
}

pub struct HttpEngineClient {
    pub client: reqwest::Client,
    pub timeout: Duration,
}

#[async_trait::async_trait]
impl EngineClient for HttpEngineClient {
    async fn post(&self, url: &str, body: Value) -> Result<Value, String> {
        let r = self
            .client
            .post(format!("{}/parallel_switch", url.trim_end_matches('/')))
            .timeout(self.timeout)
            .json(&body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let status = r.status();
        let v: Value = r.json().await.unwrap_or(Value::Null);
        if status.is_success() {
            Ok(v)
        } else {
            Err(format!("{url}: {status} {v}"))
        }
    }

    async fn serving(&self, url: &str) -> Result<bool, String> {
        let r = self
            .client
            .get(format!("{}/health", url.trim_end_matches('/')))
            .timeout(self.timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let status = r.status();
        if status.is_success() {
            return Ok(true);
        }
        let body = r.text().await.unwrap_or_default();
        if is_stopped_answer(Some(status), &body) {
            return Ok(false);
        }
        Err(format!("{url}: {status} {body}"))
    }
}

/// The side each pair serves now, from its servers' `/health`; the server
/// that is not serving is marked unhealthy so nothing is routed to it.
pub async fn initial_sides(
    client: &dyn EngineClient,
    registry: Option<&WorkerRegistry>,
    pairs: &[SwitchPair],
) -> Result<Vec<Side>, String> {
    let mut sides = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let owner = client.serving(&pair.owner_url).await?;
        let mut guest = None;
        for g in pair.guests() {
            let serving = client.serving(g).await?;
            if guest.is_some_and(|other| other != serving) {
                return Err(format!(
                    "{}: its guests do not all serve or all stop",
                    pair.owner_url
                ));
            }
            guest = Some(serving);
        }
        let guest = guest.unwrap_or(false);
        if owner == guest {
            return Err(format!(
                "{} and {}: {} serving, want exactly one",
                pair.owner_url,
                pair.guest_url,
                if owner { "both" } else { "neither" }
            ));
        }
        let urls = std::iter::once((&pair.owner_url, owner))
            .chain(pair.guests().into_iter().map(|g| (g, guest)));
        for (url, healthy) in urls {
            if let Some(w) = registry.and_then(|r| r.get_by_url(url)) {
                w.set_healthy(healthy);
            }
        }
        sides.push(if guest { Side::Prefill } else { Side::Decode });
    }
    Ok(sides)
}

/// Warm the KV transfer paths between the serving decodes, and between them
/// and the serving prefills: ask each for its KV endpoint (`kv_endpoint`),
/// then send each decode every other server's and each prefill the decodes'
/// (`connect_peers`; each reads, never writes, the peer's pool in the
/// background), so neither the first D-to-D pull of an evacuated decode's KV
/// nor a decode's first P/D receives pay the first contact. Best effort:
/// errors are logged, nothing fails.
pub async fn connect_kv(client: &dyn EngineClient, decodes: &[String], prefills: &[String]) {
    if decodes.is_empty() || decodes.len() + prefills.len() < 2 {
        return;
    }
    let all: Vec<&String> = decodes.iter().chain(prefills).collect();
    let asked = futures::future::join_all(
        all.iter()
            .map(|u| client.post(u, json!({"action": "kv_endpoint"}))),
    )
    .await;
    let mut endpoints: Vec<(String, bool, Vec<Value>)> = vec![];
    for (i, (u, a)) in all.iter().zip(asked).enumerate() {
        match a {
            Ok(a) => endpoints.push((
                (*u).clone(),
                i < decodes.len(),
                a["endpoints"].as_array().cloned().unwrap_or_default(),
            )),
            Err(e) => warn!("parallel switch: no KV endpoint from {u}: {e}"),
        }
    }
    let told = futures::future::join_all(endpoints.iter().map(|(u, decode, _)| {
        // a decode warms every other server; a prefill only the decodes
        let peers: Vec<Value> = endpoints
            .iter()
            .filter(|(v, d, _)| v != u && (*decode || *d))
            .flat_map(|(_, _, e)| e.iter().cloned())
            .collect();
        client.post(u, json!({"action": "connect_peers", "peers": peers}))
    }))
    .await;
    for ((u, _, _), t) in endpoints.iter().zip(told) {
        if let Err(e) = t {
            warn!("parallel switch: {u} did not take its KV peers: {e}");
        }
    }
    info!(
        "parallel switch: KV paths warmed among {} decode(s) and {} prefill(s)",
        endpoints.iter().filter(|(_, d, _)| *d).count(),
        endpoints.iter().filter(|(_, d, _)| !*d).count()
    );
}

/// `connect_kv` among decodes only.
pub async fn connect_decodes(client: &dyn EngineClient, decodes: &[String]) {
    connect_kv(client, decodes, &[]).await
}

fn serving_prefills(registry: Option<&WorkerRegistry>) -> Vec<String> {
    registry
        .map(|r| r.get_prefill_workers())
        .unwrap_or_default()
        .iter()
        .filter(|w| w.is_healthy())
        .map(|w| w.url().to_string())
        .collect()
}

fn serving_decodes(registry: Option<&WorkerRegistry>) -> Vec<String> {
    registry
        .map(|r| r.get_decode_workers())
        .unwrap_or_default()
        .iter()
        .filter(|w| w.is_healthy())
        .map(|w| w.url().to_string())
        .collect()
}

/// `body` posted to each of `urls` together; their answers, or the first
/// error.
async fn post_each(
    client: &dyn EngineClient,
    urls: &[&String],
    body: Value,
) -> Result<Vec<Value>, String> {
    futures::future::join_all(urls.iter().map(|u| client.post(u, body.clone())))
        .await
        .into_iter()
        .collect()
}

/// A leaving P (a guest) stops after its step: what it had not prefilled
/// goes to another P, and what it prefilled but no decode asked for yet, the
/// decodes now load from the Store. ``coming``: the pair's own servers, not
/// told.
async fn retire_prefill(
    client: &dyn EngineClient,
    registry: Option<&WorkerRegistry>,
    leaving: &str,
    coming: &[&String],
) -> Result<(), String> {
    let t = Instant::now();
    let answer = client.post(leaving, json!({"action": "retire"})).await?;
    info!(
        "parallel switch: {leaving} retired in {:?}: {}",
        t.elapsed(),
        answer["results"]
    );
    if let Some(mut source) = answer.get("source").filter(|s| s.is_object()).cloned() {
        // what P still serves (its save was not done): those decodes
        // keep pulling it instead of loading it from the Store
        let still: Vec<Value> = answer["results"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|r| r["still_served"].as_array())
            .flatten()
            .cloned()
            .collect();
        source["still_served"] = Value::Array(still);
        let decodes: Vec<String> = registry
            .map(|r| r.get_decode_workers())
            .unwrap_or_default()
            .iter()
            .map(|w| w.url().to_string())
            .filter(|u| !coming.iter().any(|c| *c == u))
            .collect();
        let body = json!({"action": "source_retired", "source": source});
        let told =
            futures::future::join_all(decodes.iter().map(|u| client.post(u, body.clone()))).await;
        for (u, r) in decodes.iter().zip(told) {
            match r {
                Ok(a) => info!(
                    "parallel switch: {u} told {leaving} retired: {}",
                    a["results"]
                ),
                Err(e) => {
                    warn!("parallel switch: telling {u} that {leaving} retired failed: {e}")
                }
            }
        }
    }
    Ok(())
}

/// Switch one pair to `to`: the leaving server (or every guest) stops being
/// routed at once (health false) and is drained and stopped, the owner moves
/// the weights, the coming server (or every guest) starts and is routed
/// again.
pub async fn switch_pair(
    client: &dyn EngineClient,
    registry: Option<&WorkerRegistry>,
    pair: &SwitchPair,
    to: Side,
    drain: Duration,
    shared_kv: bool,
    warm: u64,
    // evacuate (instead of drain), waiting this long for the evacuated KV's pulls
    evacuate: Option<Duration>,
) -> Result<(), String> {
    let owner = vec![&pair.owner_url];
    let (leaving, coming, layout) = match to {
        Side::Prefill => (owner, pair.guests(), "guest"),
        Side::Decode => (pair.guests(), owner, "owner"),
    };
    let set = |url: &str, healthy: bool| {
        if let Some(w) = registry.and_then(|r| r.get_by_url(url)) {
            w.set_healthy(healthy);
        }
    };
    for u in &leaving {
        set(u, false);
    }
    if to == Side::Decode {
        let retired = futures::future::join_all(
            leaving
                .iter()
                .map(|u| retire_prefill(client, registry, u, &coming)),
        )
        .await;
        retired.into_iter().collect::<Result<Vec<()>, String>>()?;
    } else if let Some(wait) = evacuate {
        // The leaving decode stops after its step: each stream goes on on
        // another decode from the tokens it made (the router's `Evacuation`).
        let leaving = leaving[0];
        let t = Instant::now();
        let answer = client.post(leaving, json!({"action": "evacuate"})).await?;
        info!(
            "parallel switch: {leaving} evacuated in {:?}: {}",
            t.elapsed(),
            answer["results"]
        );
        // The decodes that carry its streams on pull their KV from it
        // (D-to-D). With a shared pool the move does not wait for that: the
        // blocks still to pull are handed over locked, the stopped decode
        // serves them, and the coming prefill gets each back once pulled.
        let t = Instant::now();
        loop {
            let status = client
                .post(leaving, json!({"action": "evacuated_status"}))
                .await?;
            let pinned = status["pinned"].as_u64().unwrap_or(0);
            if pinned == 0 || t.elapsed() >= wait {
                info!(
                    "parallel switch: {leaving} KV migrated in {:?} ({pinned} left{})",
                    t.elapsed(),
                    if pinned > 0 && shared_kv {
                        ", handed over locked"
                    } else {
                        ""
                    }
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    } else {
        post_each(client, &leaving, json!({"action": "drain"})).await?;
    }
    // its running requests finish (a stopped decode would hold them until
    // it serves again)
    let t0 = Instant::now();
    while evacuate.is_none() && t0.elapsed() < drain {
        let busy: usize = leaving
            .iter()
            .map(|u| {
                registry
                    .and_then(|r| r.get_by_url(u))
                    .map_or(0, |w| w.load())
            })
            .sum();
        if busy == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    info!("parallel switch: {leaving:?} drained in {:?}", t0.elapsed());
    let t = Instant::now();
    post_each(client, &leaving, json!({"action": "stop"})).await?;
    info!("parallel switch: {leaving:?} stopped in {:?}", t.elapsed());
    let t = Instant::now();
    // on failure the leaving server's weights may be half moved: it stays
    // unrouted and nothing starts
    let mv = client.post(&pair.owner_url, json!({"action": "move", "to": layout}));
    let clear = json!({"action": "clear"});
    if shared_kv && to == Side::Prefill {
        // one engine runs one utility command at a time: clear, then move;
        // the coming guests (stopped, their KV transfers ended) drop their
        // stale KV beside the move, which touches only the weights
        let c = client.post(&pair.owner_url, clear.clone()).await?;
        info!(
            "parallel switch: {} cleared: {}",
            pair.owner_url, c["handover"]
        );
        let (m, c) = tokio::join!(mv, post_each(client, &coming, clear));
        m?;
        for (u, c) in coming.iter().zip(c?) {
            info!("parallel switch: {u} cleared: {}", c["handover"]);
        }
    } else if shared_kv {
        // the leaving guests' KV transfers in flight finish beside the
        // owner's move; the coming one drops its stale KV index before it
        // serves
        // (its clear returns at once: what they still use stays locked on
        // the coming side, `kv_handover`)
        let (c, m) = tokio::join!(post_each(client, &leaving, clear.clone()), mv);
        for (u, c) in leaving.iter().zip(c?) {
            info!("parallel switch: {u} cleared: {}", c["handover"]);
        }
        m?;
        let c = client.post(&pair.owner_url, clear).await?;
        info!(
            "parallel switch: {} cleared: {}",
            pair.owner_url, c["handover"]
        );
    } else {
        mv.await?;
    }
    info!(
        "parallel switch: {} moved{} in {:?}",
        pair.owner_url,
        if shared_kv {
            " (with the KV clears)"
        } else {
            ""
        },
        t.elapsed()
    );
    let t = Instant::now();
    post_each(client, &coming, json!({"action": "start", "warm": warm})).await?;
    for u in &coming {
        set(u, true);
    }
    info!("parallel switch: {coming:?} started in {:?}", t.elapsed());
    Ok(())
}

/// The sum of the `atom:<name>` samples (any labels) in a Prometheus text.
pub fn metric_sum(text: &str, name: &str) -> f64 {
    text.lines()
        .filter(|l| {
            l.strip_prefix(name)
                .is_some_and(|rest| rest.starts_with(' ') || rest.starts_with('{'))
        })
        .filter_map(|l| l.rsplit(' ').next()?.parse::<f64>().ok())
        .sum()
}

/// The engines' own load (the router's in-flight counts are not it under
/// P/D: a decode worker holds each request from its dispatch, through its
/// prefill elsewhere): a prefill worker's requests queued or running, a
/// decode worker's requests running.
async fn sample(client: &reqwest::Client, registry: &WorkerRegistry) -> LoadSample {
    async fn scrape(client: &reqwest::Client, url: &str) -> String {
        let r = client
            .get(format!("{}/metrics", url.trim_end_matches('/')))
            .timeout(Duration::from_secs(2))
            .send()
            .await;
        match r {
            Ok(r) => r.text().await.unwrap_or_default(),
            Err(_) => String::new(),
        }
    }
    let mut s = LoadSample::default();
    for w in registry.get_prefill_workers() {
        if w.is_healthy() {
            let m = scrape(client, w.url()).await;
            s.prefill_requests +=
                metric_sum(&m, "atom:requests_waiting") + metric_sum(&m, "atom:requests_running");
            s.prefill_computed_total += metric_sum(&m, "atom:prompt_tokens_total")
                - metric_sum(&m, "atom:prefix_cache_cached_tokens_total")
                - metric_sum(&m, "atom:prefix_cache_offload_tokens_total");
            s.prefill_waiting += metric_sum(&m, "atom:requests_waiting");
            if metric_sum(&m, "atom:requests_running") > 0.0 {
                s.prefill_busy += 1;
            }
            s.prefill_workers += 1;
        }
    }
    for w in registry.get_decode_workers() {
        if w.is_healthy() {
            let m = scrape(client, w.url()).await;
            s.decode_requests += metric_sum(&m, "atom:requests_running");
            s.decode_tokens_total += metric_sum(&m, "atom:generation_tokens_total");
            s.decode_waiting += metric_sum(&m, "atom:requests_waiting");
            s.decode_kv_max = s
                .decode_kv_max
                .max(metric_sum(&m, "atom:kv_cache_usage_ratio"));
            s.decode_finished_total += metric_sum(&m, "atom:requests_finished_total");
            s.decode_workers += 1;
        }
    }
    s
}

/// The controller loop; one switch at a time (the loop awaits it).
pub fn spawn_controller(
    registry: Arc<WorkerRegistry>,
    cfg: ParallelSwitchConfig,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let client = HttpEngineClient {
            client: reqwest::Client::new(),
            timeout: Duration::from_secs(cfg.request_timeout_secs),
        };
        // the pairs' sides at start (e.g. 1 of 4 pairs prefilling); retried
        // while a server is still coming up
        let sides = loop {
            match initial_sides(&client, Some(&registry), &cfg.pairs).await {
                Ok(s) => break s,
                Err(e) => {
                    warn!("parallel switch: waiting for the pairs: {e}");
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        };
        // the decodes' D-to-D transfer paths, warmed beside what follows
        let warm_paths = |client: &HttpEngineClient, registry: &WorkerRegistry| {
            let c = HttpEngineClient {
                client: client.client.clone(),
                timeout: client.timeout,
            };
            let decodes = serving_decodes(Some(registry));
            let prefills = serving_prefills(Some(registry));
            tokio::spawn(async move { connect_kv(&c, &decodes, &prefills).await });
        };
        warm_paths(&client, &registry);
        let start = Instant::now();
        let mut pairs: Vec<PairState> = sides
            .into_iter()
            .map(|side| PairState {
                side,
                since: start,
                started: Some(start),
            })
            .collect();
        let mut policy = Policy::default();
        let mut est = Estimator::default();
        let mut tick = tokio::time::interval(Duration::from_secs(cfg.interval_secs.max(1)));
        info!(
            "parallel switch controller: {} pair(s), sides {:?}",
            cfg.pairs.len(),
            pairs.iter().map(|p| p.side).collect::<Vec<_>>()
        );
        let mut ticks: u64 = 0;
        let mut forced = 0;
        loop {
            tick.tick().await;
            let s = sample(&client.client, &registry).await;
            let (p, d) = policy.observe(&s, &cfg);
            if cfg.balance {
                est.observe(&s, Instant::now(), &cfg);
            }
            ticks += 1;
            if ticks % 12 == 0 {
                // the load the capacities are calibrated from
                info!(
                    "parallel switch: prefill {:.0} requests on {} worker(s), decode {:.0} running on {}; pressure p {p:.2} d {d:.2}",
                    s.prefill_requests, s.prefill_workers, s.decode_requests, s.decode_workers
                );
            }
            let decided = if cfg.schedule.is_empty() && cfg.balance {
                let now = Instant::now();
                let warm = pairs.iter().any(|st| {
                    st.started.is_some_and(|t| {
                        now.duration_since(t) < Duration::from_secs(cfg.warmup_secs)
                    })
                });
                match (warm, decide_forecast(&est, &pairs, &s, now, &cfg)) {
                    (true, _) => None,
                    (false, Some(best)) => {
                        if ticks % 12 == 0 {
                            info!(
                                "parallel switch: forecast c_p {:.0} c_d {:.0} tok/s per worker, out {:.0}, backlog {:.0} tokens",
                                est.c_p.unwrap_or(0.0),
                                est.c_d.unwrap_or(0.0),
                                est.out_rate.unwrap_or(0.0),
                                est.backlog(&s)
                            );
                        }
                        best.map(|(i, side, stay, got)| {
                            info!(
                                "parallel switch: forecast over {}s: stay {stay:.0} tokens, pair {i} -> {side:?} {got:.0}",
                                cfg.forecast_secs
                            );
                            (i, side)
                        })
                    }
                    (false, None) => policy.decide(&pairs, &s, now, &cfg),
                }
            } else if cfg.schedule.is_empty() {
                policy.decide(&pairs, &s, Instant::now(), &cfg)
            } else {
                match cfg.schedule.get(forced) {
                    Some(&(at, side)) if start.elapsed() >= Duration::from_secs(at) => {
                        forced += 1;
                        (pairs[0].side != side).then_some((0, side))
                    }
                    _ => None,
                }
            };
            let Some((i, to)) = decided else {
                continue;
            };
            info!("parallel switch: pair {i} -> {to:?} (prefill pressure {p:.2}, decode {d:.2})");
            let t0 = Instant::now();
            match switch_pair(
                &client,
                Some(&registry),
                &cfg.pairs[i],
                to,
                Duration::from_secs(cfg.drain_secs),
                cfg.shared_kv,
                cfg.warm,
                cfg.evacuate.then(|| {
                    if cfg.shared_kv {
                        Duration::from_millis(cfg.migrate_wait_ms)
                    } else {
                        // the move clears the pool: wait for the pulls
                        Duration::from_secs(cfg.drain_secs)
                    }
                }),
            )
            .await
            {
                Ok(()) => {
                    pairs[i] = PairState {
                        side: to,
                        since: Instant::now(),
                        started: pairs[i].started,
                    };
                    info!("parallel switch: pair {i} switched in {:?}", t0.elapsed());
                    // a server joined: the paths it may pull or be pulled on
                    // (servers warmed already are skipped by each engine)
                    warm_paths(&client, &registry);
                }
                Err(e) => {
                    warn!("parallel switch: pair {i} failed: {e}");
                    // Serve again from the side it was leaving, if its
                    // weights are still in that side's layout (a start
                    // refuses otherwise): a failed switch must not leave
                    // the pair's GPUs idle.
                    let back = &cfg.pairs[i];
                    let leaving = match to {
                        Side::Prefill => vec![&back.owner_url],
                        Side::Decode => back.guests(),
                    };
                    for leaving in leaving {
                        match client.post(leaving, json!({"action": "start"})).await {
                            Ok(_) => {
                                if let Some(w) = registry.get_by_url(leaving) {
                                    w.set_healthy(true);
                                }
                                warn!("parallel switch: pair {i} serves again from {leaving}");
                            }
                            Err(e) => warn!("parallel switch: pair {i} not restarted: {e}"),
                        }
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    fn cfg() -> ParallelSwitchConfig {
        ParallelSwitchConfig {
            pairs: vec![SwitchPair {
                owner_url: "http://o".into(),
                guest_url: "http://g".into(),
                more_guest_urls: vec![],
            }],
            min_dwell_secs: 60,
            ewma_alpha: 1.0,
            p_capacity_requests: 100.0,
            d_capacity_requests: 10.0,
            ..Default::default()
        }
    }

    fn sample(p: f64, np: usize, d: f64, nd: usize) -> LoadSample {
        LoadSample {
            prefill_requests: p,
            prefill_workers: np,
            decode_requests: d,
            decode_workers: nd,
            ..Default::default()
        }
    }

    #[test]
    fn sums_an_engine_metric_over_its_labels() {
        let text = "# HELP atom:requests_running x\natom:requests_running{engine=\"0\"} 3\natom:requests_running{engine=\"1\"} 4.0\natom:requests_running_total 9\natom:requests_waiting 5\n";
        assert_eq!(metric_sum(text, "atom:requests_running"), 7.0);
        assert_eq!(metric_sum(text, "atom:requests_waiting"), 5.0);
    }

    #[test]
    fn parses_a_schedule() {
        assert_eq!(
            ParallelSwitchConfig::parse_schedule("120:decode, 300:prefill").unwrap(),
            [(120, Side::Decode), (300, Side::Prefill)]
        );
        assert!(ParallelSwitchConfig::parse_schedule("300:decode,120:prefill").is_err());
        assert!(ParallelSwitchConfig::parse_schedule("120:sideways").is_err());
        assert!(ParallelSwitchConfig::parse_schedule("").unwrap().is_empty());
    }

    #[test]
    fn parses_pairs() {
        let p = ParallelSwitchConfig::parse_pairs(&["http://a:1=http://b:2".into()]).unwrap();
        assert_eq!(p[0].owner_url, "http://a:1");
        assert_eq!(p[0].guest_url, "http://b:2");
        assert!(ParallelSwitchConfig::parse_pairs(&["nope".into()]).is_err());
        assert!(p[0].more_guest_urls.is_empty());
        // several guests on the owner's GPUs
        let p = ParallelSwitchConfig::parse_pairs(&["http://a=http://b,http://c".into()]).unwrap();
        assert_eq!(
            p[0].guests(),
            [&"http://b".to_string(), &"http://c".to_string()]
        );
        for bad in ["http://a=http://b,", "http://a=,http://c", "=http://b"] {
            assert!(
                ParallelSwitchConfig::parse_pairs(&[bad.into()]).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn switches_only_past_both_bars_and_the_dwell() {
        let c = cfg();
        let t0 = Instant::now();
        let pairs = vec![PairState {
            side: Side::Decode,
            since: t0,
            started: None,
        }];
        let mut pol = Policy::default();
        // prefill hot, decode cool: but the pair has not dwelt long enough
        let s = sample(190.0, 1, 4.0, 2);
        pol.observe(&s, &c);
        assert_eq!(pol.decide(&pairs, &s, t0, &c), None);
        let later = t0 + Duration::from_secs(61);
        assert_eq!(pol.decide(&pairs, &s, later, &c), Some((0, Side::Prefill)));
        // decode not cool enough: no switch (hysteresis)
        let s = sample(190.0, 1, 14.0, 2);
        pol.observe(&s, &c);
        assert_eq!(pol.decide(&pairs, &s, later, &c), None);
        // never leaves decode without a worker
        let s = sample(190.0, 1, 4.0, 1);
        pol.observe(&s, &c);
        assert_eq!(pol.decide(&pairs, &s, later, &c), None);
    }

    #[test]
    fn no_switch_during_the_warmup() {
        let c = ParallelSwitchConfig {
            warmup_secs: 600,
            ..cfg()
        };
        let t0 = Instant::now();
        let pairs = vec![PairState {
            side: Side::Decode,
            since: t0,
            started: Some(t0),
        }];
        let mut pol = Policy::default();
        let s = sample(190.0, 1, 4.0, 2);
        pol.observe(&s, &c);
        // past the dwell, but a cold cache still floods prefill
        assert_eq!(
            pol.decide(&pairs, &s, t0 + Duration::from_secs(61), &c),
            None
        );
        assert_eq!(
            pol.decide(&pairs, &s, t0 + Duration::from_secs(601), &c),
            Some((0, Side::Prefill))
        );
    }

    #[test]
    fn a_slow_decode_is_hot_before_its_running_count_says_so() {
        let c = ParallelSwitchConfig {
            d_tpot_target_ms: 9.0,
            ..cfg()
        };
        let mut pol = Policy::default();
        // 70 running, below a 96-request capacity, at 13 ms a token
        let at = Instant::now() - Duration::from_secs(10);
        pol.last_tokens = Some((0.0, at));
        let c = ParallelSwitchConfig {
            d_capacity_requests: 96.0,
            ..c
        };
        let mut s = sample(0.0, 2, 70.0, 1);
        s.decode_tokens_total = 70.0 * 10.0 / 0.013;
        let (_, d) = pol.observe(&s, &c);
        assert!(d > 1.3 && d < 1.6, "{d}");
    }

    #[test]
    fn a_prefill_queue_waiting_on_decode_is_not_prefill_pressure() {
        let c = ParallelSwitchConfig {
            p_tokens_per_sec: 100_000.0,
            ..cfg()
        };
        let mut pol = Policy::default();
        pol.last_prefill = Some((0.0, Instant::now() - Duration::from_secs(10)));
        // 138 queued on two workers, but they computed 30k tokens/s each
        let mut s = sample(138.0, 2, 70.0, 1);
        s.prefill_computed_total = 2.0 * 30_000.0 * 10.0;
        let (p, _) = pol.observe(&s, &c);
        assert!(p > 0.25 && p < 0.35, "{p}");
    }

    #[test]
    fn goes_back_to_decode_when_decode_is_hot() {
        let c = cfg();
        let t0 = Instant::now();
        let later = t0 + Duration::from_secs(61);
        let pairs = vec![PairState {
            side: Side::Prefill,
            since: t0,
            started: None,
        }];
        let mut pol = Policy::default();
        let s = sample(20.0, 2, 19.0, 1);
        pol.observe(&s, &c);
        assert_eq!(pol.decide(&pairs, &s, later, &c), Some((0, Side::Decode)));
    }

    #[test]
    fn ewma_smooths_a_spike() {
        let c = ParallelSwitchConfig {
            ewma_alpha: 0.2,
            ..cfg()
        };
        let mut pol = Policy::default();
        pol.observe(&sample(10.0, 1, 4.0, 2), &c);
        let (p, _) = pol.observe(&sample(300.0, 1, 4.0, 2), &c);
        assert!(p < c.high, "one spike must not switch: {p}");
    }

    struct Recorder(Mutex<Vec<(String, Value)>>, Option<&'static str>);

    #[async_trait::async_trait]
    impl EngineClient for Recorder {
        async fn post(&self, url: &str, body: Value) -> Result<Value, String> {
            self.0.lock().unwrap().push((url.to_string(), body.clone()));
            if self.1 == Some(body["action"].as_str().unwrap_or("")) {
                return Err("boom".into());
            }
            Ok(json!({}))
        }

        async fn serving(&self, url: &str) -> Result<bool, String> {
            // "g" serves when the failing action is set to "guest serves"
            Ok((url == "http://g") == (self.1 == Some("guest serves")))
        }
    }

    #[tokio::test]
    async fn the_start_sides_come_from_which_server_serves() {
        let pairs = &cfg().pairs;
        let rec = Recorder(Mutex::new(vec![]), None);
        assert_eq!(
            initial_sides(&rec, None, pairs).await.unwrap(),
            [Side::Decode]
        );
        let rec = Recorder(Mutex::new(vec![]), Some("guest serves"));
        assert_eq!(
            initial_sides(&rec, None, pairs).await.unwrap(),
            [Side::Prefill]
        );
    }

    #[test]
    fn a_stopped_answer_is_a_503_naming_the_switch() {
        let unavailable = Some(reqwest::StatusCode::SERVICE_UNAVAILABLE);
        assert!(is_stopped_answer(
            unavailable,
            r#"{"detail":"parallel switch: stopped"}"#
        ));
        assert!(!is_stopped_answer(
            unavailable,
            r#"{"detail":"Engine workers unavailable"}"#
        ));
        assert!(!is_stopped_answer(
            Some(reqwest::StatusCode::BAD_GATEWAY),
            STOPPED
        ));
    }

    #[tokio::test]
    async fn a_switch_drains_stops_moves_and_starts_in_order() {
        let pair = &cfg().pairs[0];
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Prefill,
            Duration::ZERO,
            false,
            0,
            None,
        )
        .await
        .unwrap();
        let calls: Vec<(String, String)> = rec
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(u, b)| (u.clone(), b["action"].as_str().unwrap().to_string()))
            .collect();
        let want = [
            ("http://o", "drain"),
            ("http://o", "stop"),
            ("http://o", "move"),
            ("http://g", "start"),
        ];
        assert_eq!(
            calls,
            want.iter()
                .map(|(u, a)| (u.to_string(), a.to_string()))
                .collect::<Vec<_>>()
        );
        assert_eq!(rec.0.lock().unwrap()[2].1["to"], "guest");
    }

    #[tokio::test]
    async fn a_shared_pool_clears_both_sides_and_warms_up() {
        let pair = &cfg().pairs[0];
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Prefill,
            Duration::ZERO,
            true,
            32,
            None,
        )
        .await
        .unwrap();
        let calls: Vec<(String, String)> = rec
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(u, b)| (u.clone(), b["action"].as_str().unwrap().to_string()))
            .collect();
        // the leaving owner clears, then moves; the coming guest's clear
        // runs beside the move, either order
        assert_eq!(
            calls[..3],
            [
                ("http://o".into(), "drain".into()),
                ("http://o".into(), "stop".into()),
                ("http://o".into(), "clear".into())
            ]
        );
        let mid: std::collections::HashSet<_> = calls[3..5].iter().cloned().collect();
        assert!(mid.contains(&("http://o".to_string(), "move".to_string())));
        assert!(mid.contains(&("http://g".to_string(), "clear".to_string())));
        assert_eq!(calls[5], ("http://g".into(), "start".into()));
        assert_eq!(rec.0.lock().unwrap()[5].1["warm"], 32);
    }

    fn two_guests() -> SwitchPair {
        SwitchPair {
            more_guest_urls: vec!["http://g2".into()],
            ..cfg().pairs[0].clone()
        }
    }

    fn actions(rec: &Recorder) -> Vec<(String, String)> {
        rec.0
            .lock()
            .unwrap()
            .iter()
            .map(|(u, b)| (u.clone(), b["action"].as_str().unwrap().to_string()))
            .collect()
    }

    #[tokio::test]
    async fn two_guests_both_switch_with_the_owner() {
        let pair = &two_guests();
        let at = |calls: &[(String, String)], u: &str, a: &str| {
            calls
                .iter()
                .position(|c| c.0 == u && c.1 == a)
                .unwrap_or_else(|| panic!("no {a} on {u}: {calls:?}"))
        };
        // to prefill: the owner leaves; both guests clear beside the move and
        // start after it
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Prefill,
            Duration::ZERO,
            true,
            8,
            None,
        )
        .await
        .unwrap();
        let calls = actions(&rec);
        assert_eq!(calls.len(), 8, "{calls:?}");
        let mv = at(&calls, "http://o", "move");
        assert!(at(&calls, "http://o", "stop") < at(&calls, "http://o", "clear"));
        assert!(at(&calls, "http://o", "clear") < mv);
        for g in ["http://g", "http://g2"] {
            at(&calls, g, "clear");
            assert!(at(&calls, g, "start") > mv);
        }
        // back to decode: both guests retire and stop before the move, the
        // owner starts after it
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Decode,
            Duration::ZERO,
            false,
            0,
            None,
        )
        .await
        .unwrap();
        let calls = actions(&rec);
        let mv = at(&calls, "http://o", "move");
        for g in ["http://g", "http://g2"] {
            assert!(at(&calls, g, "retire") < at(&calls, g, "stop"));
            assert!(at(&calls, g, "stop") < mv);
        }
        assert!(at(&calls, "http://o", "start") > mv);
        assert_eq!(calls.len(), 6, "{calls:?}");
        // a guest that fails to stop: nothing moves, nothing starts
        let rec = Recorder(Mutex::new(vec![]), Some("stop"));
        assert!(switch_pair(
            &rec,
            None,
            pair,
            Side::Decode,
            Duration::ZERO,
            false,
            0,
            None
        )
        .await
        .is_err());
        assert!(!actions(&rec)
            .iter()
            .any(|c| c.1 == "move" || c.1 == "start"));
    }

    struct Serving(&'static [&'static str]);

    #[async_trait::async_trait]
    impl EngineClient for Serving {
        async fn post(&self, _url: &str, _body: Value) -> Result<Value, String> {
            Ok(json!({}))
        }

        async fn serving(&self, url: &str) -> Result<bool, String> {
            Ok(self.0.contains(&url))
        }
    }

    #[tokio::test]
    async fn two_guests_serve_or_stop_together() {
        let pairs = [two_guests()];
        let both: &'static [&'static str] = &["http://g", "http://g2"];
        let got = initial_sides(&Serving(&["http://o"]), None, &pairs).await;
        assert_eq!(got.unwrap(), [Side::Decode]);
        let got = initial_sides(&Serving(both), None, &pairs).await;
        assert_eq!(got.unwrap(), [Side::Prefill]);
        assert!(initial_sides(&Serving(&["http://g"]), None, &pairs)
            .await
            .is_err());
    }

    struct Endpoints(Mutex<Vec<(String, Value)>>);

    #[async_trait::async_trait]
    impl EngineClient for Endpoints {
        async fn post(&self, url: &str, body: Value) -> Result<Value, String> {
            self.0.lock().unwrap().push((url.to_string(), body.clone()));
            if url == "http://bad" {
                return Err("down".into());
            }
            Ok(json!({"endpoints": [{"host": url, "handshake_port": 1}]}))
        }

        async fn serving(&self, _url: &str) -> Result<bool, String> {
            Ok(true)
        }
    }

    #[tokio::test]
    async fn each_decode_is_told_the_others_kv_endpoints() {
        let rec = Endpoints(Mutex::new(vec![]));
        let urls: Vec<String> = ["http://a", "http://b", "http://bad"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        connect_decodes(&rec, &urls).await;
        let calls = rec.0.lock().unwrap().clone();
        let told: Vec<_> = calls
            .iter()
            .filter(|(_, b)| b["action"] == "connect_peers")
            .collect();
        // the one that did not answer is neither told nor named
        assert_eq!(told.len(), 2);
        for (u, b) in told {
            let peers = b["peers"].as_array().unwrap();
            assert_eq!(peers.len(), 1);
            assert_ne!(peers[0]["host"], json!(u));
        }
        // fewer than two decodes: nothing to warm
        let rec = Endpoints(Mutex::new(vec![]));
        connect_decodes(&rec, &urls[..1]).await;
        assert!(rec.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_prefill_warms_the_decodes_and_each_decode_everyone() {
        let rec = Endpoints(Mutex::new(vec![]));
        let decodes: Vec<String> = ["http://d1", "http://d2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let prefills: Vec<String> = ["http://p1", "http://p2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        connect_kv(&rec, &decodes, &prefills).await;
        let calls = rec.0.lock().unwrap().clone();
        let told: std::collections::HashMap<String, usize> = calls
            .iter()
            .filter(|(_, b)| b["action"] == "connect_peers")
            .map(|(u, b)| (u.clone(), b["peers"].as_array().unwrap().len()))
            .collect();
        // a decode: the other decode and both prefills; a prefill: both decodes
        assert_eq!(told["http://d1"], 3);
        assert_eq!(told["http://d2"], 3);
        assert_eq!(told["http://p1"], 2);
        assert_eq!(told["http://p2"], 2);
        // prefills alone have nothing to warm
        let rec = Endpoints(Mutex::new(vec![]));
        connect_kv(&rec, &[], &prefills).await;
        assert!(rec.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_failed_move_starts_nothing() {
        let pair = &cfg().pairs[0];
        let rec = Recorder(Mutex::new(vec![]), Some("move"));
        assert!(switch_pair(
            &rec,
            None,
            pair,
            Side::Decode,
            Duration::ZERO,
            false,
            0,
            None
        )
        .await
        .is_err());
        let actions: Vec<String> = rec
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(_, b)| b["action"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(actions, ["retire", "stop", "move"]);
    }

    #[tokio::test]
    async fn an_evacuating_switch_to_prefill_does_not_drain() {
        let pair = &cfg().pairs[0];
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Prefill,
            Duration::from_secs(3600),
            false,
            0,
            Some(Duration::from_secs(3600)),
        )
        .await
        .unwrap();
        let actions: Vec<String> = rec
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(_, b)| b["action"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            actions,
            ["evacuate", "evacuated_status", "stop", "move", "start"]
        );
    }

    /// Answers `evacuated_status` with streams still to pull, forever.
    struct Pinned(Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl EngineClient for Pinned {
        async fn post(&self, _url: &str, body: Value) -> Result<Value, String> {
            let action = body["action"].as_str().unwrap_or("").to_string();
            self.0.lock().unwrap().push(action.clone());
            Ok(if action == "evacuated_status" {
                json!({"pinned": 6})
            } else {
                json!({})
            })
        }

        async fn serving(&self, url: &str) -> Result<bool, String> {
            Ok(url == "http://o")
        }
    }

    #[tokio::test]
    async fn a_shared_pool_moves_without_waiting_for_the_evacuated_pulls() {
        let pair = &cfg().pairs[0];
        let rec = Pinned(Mutex::new(vec![]));
        let t = Instant::now();
        switch_pair(
            &rec,
            None,
            pair,
            Side::Prefill,
            Duration::from_secs(3600),
            true,
            0,
            Some(Duration::ZERO),
        )
        .await
        .unwrap();
        assert!(t.elapsed() < Duration::from_secs(5));
        let actions = rec.0.lock().unwrap().clone();
        assert_eq!(
            actions.iter().filter(|a| *a == "evacuated_status").count(),
            1
        );
        let at = |x: &str| actions.iter().position(|a| a == x).unwrap();
        assert!(at("evacuated_status") < at("stop") && at("stop") < at("move"));
    }

    #[tokio::test]
    async fn back_to_decode_retires_the_prefill_instead_of_draining_it() {
        let pair = &cfg().pairs[0];
        let rec = Recorder(Mutex::new(vec![]), None);
        switch_pair(
            &rec,
            None,
            pair,
            Side::Decode,
            Duration::ZERO,
            false,
            0,
            None,
        )
        .await
        .unwrap();
        let calls: Vec<(String, String)> = rec
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(u, b)| (u.clone(), b["action"].as_str().unwrap().to_string()))
            .collect();
        let want = [
            ("http://g", "retire"),
            ("http://g", "stop"),
            ("http://o", "move"),
            ("http://o", "start"),
        ];
        assert_eq!(
            calls,
            want.iter()
                .map(|(u, a)| (u.to_string(), a.to_string()))
                .collect::<Vec<_>>()
        );
    }

    fn balanced_cfg() -> ParallelSwitchConfig {
        ParallelSwitchConfig {
            balance: true,
            min_dwell_secs: 180,
            warmup_secs: 0,
            forecast_secs: 60,
            ..cfg()
        }
    }

    fn est(c_p: f64, c_d: f64) -> Estimator {
        Estimator {
            c_p: Some(c_p),
            c_d: Some(c_d),
            out_per_req: Some(1000.0),
            ..Default::default()
        }
    }

    fn one_pair(side: Side, since: Instant) -> Vec<PairState> {
        vec![PairState {
            side,
            since,
            started: Some(since),
        }]
    }

    // C256 measured: 2P1D 5476 output tok/s, the D KV-bound with 133
    // queued; its P busy 46% (c_p ~5950 per P). 1P2D measured 5689, P-bound.
    #[test]
    fn forecast_moves_a_kv_bound_2p1d_to_1p2d() {
        let c = balanced_cfg();
        let t0 = Instant::now();
        let e = est(5950.0, 5476.0);
        let s = LoadSample {
            prefill_workers: 2,
            decode_workers: 1,
            decode_waiting: 133.0,
            ..Default::default()
        };
        let now = t0 + Duration::from_secs(600);
        let best = decide_forecast(&e, &one_pair(Side::Prefill, t0), &s, now, &c)
            .expect("capacities known")
            .expect("a switch wins");
        assert_eq!(best.1, Side::Decode);
        assert!(best.3 > best.2 * 1.1, "{best:?}");
    }

    #[test]
    fn forecast_keeps_a_p_bound_1p2d() {
        let c = balanced_cfg();
        let t0 = Instant::now();
        let e = est(5689.0, 5476.0);
        let s = LoadSample {
            prefill_workers: 1,
            decode_workers: 2,
            prefill_waiting: 131.0,
            decode_waiting: 27.0,
            ..Default::default()
        };
        let now = t0 + Duration::from_secs(600);
        assert_eq!(
            decide_forecast(&e, &one_pair(Side::Decode, t0), &s, now, &c),
            Some(None),
            "2P1D is D-bound below 1P2D's P bound"
        );
    }

    #[test]
    fn forecast_waits_for_both_capacities_and_the_dwell() {
        let c = balanced_cfg();
        let t0 = Instant::now();
        let s = LoadSample {
            prefill_workers: 2,
            decode_workers: 1,
            decode_waiting: 133.0,
            ..Default::default()
        };
        let mut e = est(5950.0, 5476.0);
        e.c_d = None;
        assert_eq!(
            decide_forecast(&e, &one_pair(Side::Prefill, t0), &s, t0, &c),
            None
        );
        let e = est(5950.0, 5476.0);
        assert_eq!(
            decide_forecast(
                &e,
                &one_pair(Side::Prefill, t0),
                &s,
                t0 + Duration::from_secs(10),
                &c
            ),
            Some(None),
            "inside the dwell"
        );
    }

    #[test]
    fn a_short_horizon_does_not_pay_for_a_marginal_switch() {
        // 1P2D vs 2P1D within 3% at steady state: over 30 s the switch's
        // dead time and ramp eat the gain.
        let c = ParallelSwitchConfig {
            forecast_secs: 30,
            ..balanced_cfg()
        };
        let e = est(5600.0, 5700.0);
        let stay = e.forecast(1, 2, None, 0.0, &c).unwrap();
        let go = e.forecast(2, 1, Some(Side::Prefill), 0.0, &c).unwrap();
        assert!(go < stay * 1.03, "stay {stay} go {go}");
    }

    #[test]
    fn the_estimator_samples_the_bottleneck_side() {
        let c = ParallelSwitchConfig {
            balance_settle_secs: 0,
            balance_warmup_secs: 0,
            ..balanced_cfg()
        };
        let t0 = Instant::now();
        let run = |kv: f64, busy: usize, rate: f64| {
            let mut e = Estimator::default();
            let mut tokens = 0.0;
            for k in 0..60u64 {
                let s = LoadSample {
                    prefill_workers: 2,
                    decode_workers: 1,
                    prefill_busy: if k % 2 == 0 { busy } else { 0 },
                    prefill_waiting: 1.0,
                    decode_kv_max: kv,
                    decode_tokens_total: tokens,
                    decode_finished_total: tokens / 1000.0,
                    ..Default::default()
                };
                e.observe(&s, t0 + Duration::from_secs(5 * k), &c);
                tokens += rate * 5.0;
            }
            e
        };
        // 2P1D with the D's KV full: the D's capacity is the output rate
        let e = run(0.95, 2, 5476.0);
        assert!((e.c_d.unwrap() - 5476.0).abs() < 50.0, "{:?}", e.c_d);
        assert_eq!(e.c_p, None);
        assert!((e.out_per_req.unwrap() - 1000.0).abs() < 1.0);
        // KV not full, the two P busy half the time: each could make
        // out / 2 / 0.5
        let e = run(0.4, 2, 5476.0);
        assert_eq!(e.c_d, None);
        let c_p = e.c_p.unwrap();
        assert!(c_p > 5000.0 && c_p < 6000.0, "{c_p}");
    }
}
