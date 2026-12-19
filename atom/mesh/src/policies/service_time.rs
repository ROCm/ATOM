//! MESH_BALANCE_METRIC=predicted_service_time: place a prefill request on the
//! worker predicted to finish it first.
//!
//! A worker's predicted service time for a request is the work already queued
//! on it, plus the request's tokens it has to compute (not in its HBM cache,
//! not loaded from its store) at its measured compute rate, plus the tokens it
//! loads from its store at the load rate. The queued work is the predicted
//! service of every request placed there and not yet completed, at the
//! worker's current rate, less what the oldest one has run since it could
//! start: it shrinks with completions, not with the clock (a placement older
//! than MESH_SERVICE_STALE_S, whose completion never came, is dropped). The
//! compute rate is an EWMA, over MESH_SERVICE_EWMA_S, of what completions show.
//!
//! Affinity: a request stays on the worker holding its prefix (the session's
//! worker) unless another is predicted faster by more than
//! max(MESH_AFFINITY_REL x its time, MESH_AFFINITY_ABS_S) -- and only while the
//! holder's queued work is under MESH_AFFINITY_MAX_WAIT_S.
//!
//! Balance (`balance`): until every worker has MESH_SERVICE_MIN_SAMPLES
//! completions, or while a worker has nothing in flight and another has more
//! than MESH_IDLE_QUEUE requests, the request goes to the least loaded worker
//! (the cheapest among them): a cold burst sharing one prefix is spread, and
//! no worker idles while another queues.
//!
//! Default off (`cache_aware` places as before). `predicted_service_time_log`
//! places as before and logs the predicted choice next to the real one.

use std::collections::{HashMap, VecDeque};
use std::sync::LazyLock;
use std::time::Instant;

use parking_lot::Mutex;

pub(crate) const METRIC_ENV: &str = "MESH_BALANCE_METRIC";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// cache_aware as before.
    Off,
    /// Place by predicted service time.
    Route,
    /// Place as before; log the prediction next to the choice.
    LogOnly,
}

pub(crate) fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("predicted_service_time") => Mode::Route,
        Some("predicted_service_time_log") => Mode::LogOnly,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: LazyLock<Mode> =
        LazyLock::new(|| mode_of(std::env::var(METRIC_ENV).ok().as_deref()));
    *MODE
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(default)
}

#[derive(Clone, Debug)]
pub(crate) struct ServiceConfig {
    /// MESH_SERVICE_EWMA_S: time constant of the compute-rate EWMA.
    pub ewma_s: f64,
    /// MESH_AFFINITY_REL / MESH_AFFINITY_ABS_S.
    pub affinity_rel: f64,
    pub affinity_abs_s: f64,
    /// Priors until completions are measured: MESH_PREFILL_TOKENS_PER_S,
    /// MESH_STORE_TOKENS_PER_S.
    pub prefill_tokens_per_s: f64,
    pub store_tokens_per_s: f64,
    /// MESH_AFFINITY_MAX_WAIT_S: affinity holds only while the holder's
    /// queued work is under this.
    pub affinity_max_wait_s: f64,
    /// MESH_SERVICE_MIN_SAMPLES: completions every worker needs before the
    /// model places (least load until then).
    pub min_samples: u32,
    /// MESH_IDLE_QUEUE: in flight on some worker past which an idle one
    /// takes the request.
    pub idle_queue: usize,
    /// MESH_SERVICE_STALE_S: a placement with no completion after this is
    /// dropped from the queued work.
    pub stale_s: f64,
}

impl ServiceConfig {
    pub fn from_env() -> Self {
        Self {
            ewma_s: env_f64("MESH_SERVICE_EWMA_S", 30.0).max(1e-3),
            affinity_rel: env_f64("MESH_AFFINITY_REL", 0.15),
            affinity_abs_s: env_f64("MESH_AFFINITY_ABS_S", 2.0),
            prefill_tokens_per_s: env_f64("MESH_PREFILL_TOKENS_PER_S", 20000.0).max(1.0),
            store_tokens_per_s: env_f64("MESH_STORE_TOKENS_PER_S", 200000.0).max(1.0),
            affinity_max_wait_s: env_f64("MESH_AFFINITY_MAX_WAIT_S", 30.0),
            min_samples: env_f64("MESH_SERVICE_MIN_SAMPLES", 8.0) as u32,
            idle_queue: env_f64("MESH_IDLE_QUEUE", 2.0) as usize,
            stale_s: env_f64("MESH_SERVICE_STALE_S", 600.0).max(1.0),
        }
    }
}

/// What placing one request on one worker costs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub index: usize,
    /// Tokens the worker computes (neither in its HBM nor its store).
    pub compute_tokens: f64,
    /// Tokens it loads from its store.
    pub store_tokens: f64,
}

#[derive(Debug)]
struct Placed {
    at: f64,
    compute_tokens: f64,
    store_tokens: f64,
}

#[derive(Debug)]
struct WorkerState {
    /// Seconds per computed token (EWMA).
    sec_per_token: f64,
    last_update: f64,
    last_done: f64,
    /// Completions that gave a rate sample.
    samples: u32,
    /// Placed and not yet completed, oldest first.
    placed: VecDeque<Placed>,
}

impl WorkerState {
    fn service(&self, placed: &Placed, store_rate: f64) -> f64 {
        placed.compute_tokens * self.sec_per_token + placed.store_tokens / store_rate
    }

    /// Queued work (s): every placement's service at the current rate, less
    /// what the oldest has run since it could start; stale ones dropped.
    fn queued(&mut self, now: f64, store_rate: f64, stale_s: f64) -> f64 {
        while self.placed.front().is_some_and(|p| now - p.at > stale_s) {
            self.placed.pop_front();
        }
        let total: f64 = self
            .placed
            .iter()
            .map(|placed| self.service(placed, store_rate))
            .sum();
        let Some(head) = self.placed.front() else {
            return 0.0;
        };
        let ran = (now - head.at.max(self.last_done)).max(0.0);
        (total - ran.min(self.service(head, store_rate))).max(0.0)
    }
}

#[derive(Debug)]
pub(crate) struct ServiceModel {
    pub config: ServiceConfig,
    origin: Instant,
    workers: Mutex<HashMap<String, WorkerState>>,
}

impl ServiceModel {
    pub fn new(config: ServiceConfig) -> Self {
        Self {
            config,
            origin: Instant::now(),
            workers: Mutex::new(HashMap::new()),
        }
    }

    /// The model clock: seconds since this model was made.
    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    fn state<'a>(
        &self,
        workers: &'a mut HashMap<String, WorkerState>,
        url: &str,
        now: f64,
    ) -> &'a mut WorkerState {
        workers
            .entry(url.to_string())
            .or_insert_with(|| WorkerState {
                sec_per_token: 1.0 / self.config.prefill_tokens_per_s,
                last_update: now,
                last_done: now,
                samples: 0,
                placed: VecDeque::new(),
            })
    }

    /// Predicted seconds of work queued on `url` (0 when idle).
    pub fn queue_wait(&self, url: &str, idle: bool, now: f64) -> f64 {
        if idle {
            return 0.0;
        }
        let (store_rate, stale_s) = (self.config.store_tokens_per_s, self.config.stale_s);
        let mut workers = self.workers.lock();
        self.state(&mut workers, url, now)
            .queued(now, store_rate, stale_s)
    }

    /// The least loaded worker (the cheapest among them) while some worker
    /// has fewer than `min_samples` completions, or one is idle while another
    /// has more than `idle_queue` in flight; None: the model places.
    /// `workers`: (index, url, in flight); `costs` as `choose` takes them.
    pub fn balance(
        &self,
        workers: &[(usize, &str, usize)],
        costs: &[(usize, f64)],
    ) -> Option<usize> {
        let cold = {
            let states = self.workers.lock();
            workers.iter().any(|(_, url, _)| {
                states.get(*url).map_or(0, |state| state.samples) < self.config.min_samples
            })
        };
        let busiest = workers.iter().map(|w| w.2).max()?;
        let least = workers.iter().map(|w| w.2).min()?;
        let starved = least == 0 && busiest > self.config.idle_queue;
        if !cold && !starved {
            return None;
        }
        let cost_of = |index: usize| {
            costs
                .iter()
                .find(|(i, _)| *i == index)
                .map_or(f64::INFINITY, |(_, cost)| *cost)
        };
        workers
            .iter()
            .filter(|w| w.2 == least)
            .map(|w| w.0)
            .min_by(|a, b| cost_of(*a).total_cmp(&cost_of(*b)))
    }

    /// Predicted seconds until `candidate` would be done on worker `url`:
    /// queued work (none on an idle worker), compute and store load.
    pub fn cost(&self, url: &str, idle: bool, candidate: &Candidate, now: f64) -> f64 {
        let (store_rate, stale_s) = (self.config.store_tokens_per_s, self.config.stale_s);
        let mut workers = self.workers.lock();
        let state = self.state(&mut workers, url, now);
        let queued = if idle {
            0.0
        } else {
            state.queued(now, store_rate, stale_s)
        };
        queued
            + candidate.compute_tokens * state.sec_per_token
            + candidate.store_tokens / self.config.store_tokens_per_s
    }

    /// The worker to place on: the cheapest, unless `holder` (the worker
    /// holding the prefix, `holder_wait` s of work queued on it) is within
    /// the affinity margin of it and queues under MESH_AFFINITY_MAX_WAIT_S.
    pub fn choose(
        &self,
        costs: &[(usize, f64)],
        holder: Option<usize>,
        holder_wait: f64,
    ) -> Option<usize> {
        let &(best, best_cost) = costs.iter().min_by(|(_, a), (_, b)| a.total_cmp(b))?;
        let holder = holder.filter(|_| holder_wait < self.config.affinity_max_wait_s);
        if let Some(holder) = holder {
            if let Some(&(_, held)) = costs.iter().find(|(index, _)| *index == holder) {
                let margin = (self.config.affinity_rel * held).max(self.config.affinity_abs_s);
                if held - best_cost <= margin {
                    return Some(holder);
                }
            }
        }
        Some(best)
    }

    /// A placement on `url`: queued there until its completion. On an idle
    /// worker nothing placed earlier is still running.
    pub fn reserve(&self, url: &str, idle: bool, candidate: &Candidate, now: f64) {
        let mut workers = self.workers.lock();
        let state = self.state(&mut workers, url, now);
        if idle {
            state.placed.clear();
            state.last_done = now;
        }
        state.placed.push_back(Placed {
            at: now,
            compute_tokens: candidate.compute_tokens,
            store_tokens: candidate.store_tokens,
        });
        while state.placed.len() > 4096 {
            state.placed.pop_front();
        }
    }

    /// A request on `url` completed: the oldest placement there (prefill
    /// runs about in order) took from its placement, or the previous
    /// completion if later, until now; its compute share updates the rate.
    pub fn complete(&self, url: &str, now: f64) {
        let ewma_s = self.config.ewma_s;
        let store_rate = self.config.store_tokens_per_s;
        let mut workers = self.workers.lock();
        let Some(state) = workers.get_mut(url) else {
            return;
        };
        let Some(placed) = state.placed.pop_front() else {
            return;
        };
        let took = now - placed.at.max(state.last_done);
        state.last_done = now;
        if took <= 0.0 || placed.compute_tokens < 1.0 {
            return;
        }
        let compute_s = (took - placed.store_tokens / store_rate).max(0.0);
        let sample = compute_s / placed.compute_tokens;
        let alpha = 1.0 - (-(now - state.last_update).max(0.0) / ewma_s).exp();
        state.sec_per_token += alpha * (sample - state.sec_per_token);
        state.last_update = now;
        state.samples = state.samples.saturating_add(1);
    }

    #[cfg(test)]
    pub fn sec_per_token(&self, url: &str) -> Option<f64> {
        self.workers
            .lock()
            .get(url)
            .map(|state| state.sec_per_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ServiceModel {
        ServiceModel::new(ServiceConfig {
            ewma_s: 30.0,
            affinity_rel: 0.15,
            affinity_abs_s: 2.0,
            prefill_tokens_per_s: 1000.0,
            store_tokens_per_s: 10000.0,
            affinity_max_wait_s: 30.0,
            min_samples: 0,
            idle_queue: 2,
            stale_s: 600.0,
        })
    }

    fn candidate(index: usize, compute: f64, store: f64) -> Candidate {
        Candidate {
            index,
            compute_tokens: compute,
            store_tokens: store,
        }
    }

    #[test]
    fn modes_default_off() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("cache_aware")), Mode::Off);
        assert_eq!(mode_of(Some("predicted_service_time")), Mode::Route);
        assert_eq!(mode_of(Some(" predicted_service_time_log ")), Mode::LogOnly);
    }

    #[test]
    fn the_cost_orders_queued_work_compute_and_store_load() {
        let m = model();
        // a: all cached in its store (10k tokens at 10k/s = 1 s), idle.
        let a = m.cost("a", true, &candidate(0, 0.0, 10000.0), 0.0);
        // b: computes 3000 tokens at 1000/s = 3 s, idle.
        let b = m.cost("b", true, &candidate(1, 3000.0, 0.0), 0.0);
        assert!((a - 1.0).abs() < 1e-9 && (b - 3.0).abs() < 1e-9);
        // Reserve 5 s on a: it now queues behind that.
        m.reserve("a", false, &candidate(0, 5000.0, 0.0), 0.0);
        let a = m.cost("a", false, &candidate(0, 0.0, 10000.0), 0.0);
        assert!((a - 6.0).abs() < 1e-9);
        assert_eq!(m.choose(&[(0, a), (1, b)], None, 0.0), Some(1));
        // The queue drains with the clock; an idle worker queues nothing.
        let later = m.cost("a", false, &candidate(0, 0.0, 10000.0), 4.0);
        assert!((later - 2.0).abs() < 1e-9);
        assert!((m.cost("a", true, &candidate(0, 0.0, 10000.0), 0.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn affinity_damps_a_small_gain() {
        let m = model();
        // Holder 10 s, other 8.6 s: 1.4 s better, under max(1.5, 2) -> stay.
        assert_eq!(m.choose(&[(0, 10.0), (1, 8.6)], Some(0), 0.0), Some(0));
        // Other 7.9 s: 2.1 s better, past the 2 s floor -> move.
        assert_eq!(m.choose(&[(0, 10.0), (1, 7.9)], Some(0), 0.0), Some(1));
        // Holder 40 s: the relative margin (6 s) rules.
        assert_eq!(m.choose(&[(0, 40.0), (1, 35.0)], Some(0), 0.0), Some(0));
        assert_eq!(m.choose(&[(0, 40.0), (1, 33.0)], Some(0), 0.0), Some(1));
        // No holder: the cheapest.
        assert_eq!(m.choose(&[(0, 10.0), (1, 9.9)], None, 0.0), Some(1));
        // A holder queueing past MESH_AFFINITY_MAX_WAIT_S: no affinity.
        assert_eq!(m.choose(&[(0, 40.0), (1, 35.0)], Some(0), 30.0), Some(1));
    }

    #[test]
    fn queued_work_shrinks_with_completions_not_the_clock() {
        let m = model();
        for _ in 0..3 {
            // 1 s each at 1000 tokens/s, queued behind one another.
            m.reserve("a", false, &candidate(0, 1000.0, 0.0), 0.0);
        }
        // Half a second in: the head half run.
        assert!((m.queue_wait("a", false, 0.5) - 2.5).abs() < 1e-9);
        // At 100 s with no completion: still the two behind the head (the
        // head counts as run), not drained by the clock.
        assert!((m.queue_wait("a", false, 100.0) - 2.0).abs() < 1e-9);
        // Completions at the predicted pace (the rate stays 1 ms/token).
        m.complete("a", 1.0);
        assert!((m.queue_wait("a", false, 1.0) - 2.0).abs() < 1e-9);
        m.complete("a", 2.0);
        assert!((m.queue_wait("a", false, 2.5) - 0.5).abs() < 1e-9);
        // A placement with no completion past MESH_SERVICE_STALE_S is dropped.
        assert_eq!(m.queue_wait("a", false, 700.0), 0.0);
        // An idle worker queues nothing; a placement on it starts afresh.
        m.reserve("b", false, &candidate(0, 5000.0, 0.0), 0.0);
        m.reserve("b", true, &candidate(0, 1000.0, 0.0), 1.0);
        assert!((m.queue_wait("b", false, 1.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn balance_spreads_a_cold_start_and_feeds_an_idle_worker() {
        let mut m = model();
        m.config.min_samples = 2;
        let costs = [(0, 1.0), (1, 5.0)];
        // Cold: least load, the cheapest among the least loaded.
        assert_eq!(m.balance(&[(0, "a", 3), (1, "b", 2)], &costs), Some(1));
        assert_eq!(m.balance(&[(0, "a", 2), (1, "b", 2)], &costs), Some(0));
        for url in ["a", "b"] {
            for at in [1.0, 2.0] {
                m.reserve(url, false, &candidate(0, 100.0, 0.0), 0.0);
                m.complete(url, at);
            }
        }
        // Warm: the model places...
        assert_eq!(m.balance(&[(0, "a", 2), (1, "b", 1)], &costs), None);
        // ...unless one idles while another queues past MESH_IDLE_QUEUE.
        assert_eq!(m.balance(&[(0, "a", 3), (1, "b", 0)], &costs), Some(1));
        assert_eq!(m.balance(&[(0, "a", 2), (1, "b", 0)], &costs), None);
    }

    #[test]
    fn completions_move_the_compute_rate_by_the_ewma() {
        let m = model();
        m.reserve("a", true, &candidate(0, 1000.0, 0.0), 0.0);
        // It took 30 s for 1000 tokens: 0.03 s/token against 0.001 prior.
        m.complete("a", 30.0);
        let rate = m.sec_per_token("a").unwrap();
        let alpha = 1.0 - (-1.0f64).exp();
        assert!(
            (rate - (0.001 + alpha * (0.03 - 0.001))).abs() < 1e-9,
            "{rate}"
        );
        m.complete("a", 31.0); // nothing placed: nothing moves
        assert_eq!(m.sec_per_token("a").unwrap(), rate);
    }
}
