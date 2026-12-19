//! MESH_BALANCE_METRIC=predicted_service_time: place a prefill request on the
//! worker predicted to finish it first.
//!
//! A worker's predicted service time for a request is the work already queued
//! on it, plus the request's tokens it has to compute (not in its HBM cache,
//! not loaded from its store) at its measured compute rate, plus the tokens it
//! loads from its store at the load rate. The queued work is reserved on
//! dispatch (each placement pushes the worker's predicted finish out by the
//! request's service time) and decays with the clock. The compute rate is an
//! EWMA, over MESH_SERVICE_EWMA_S, of what completions show.
//!
//! Affinity: a request stays on the worker holding its prefix (the session's
//! worker) unless another is predicted faster by more than
//! max(MESH_AFFINITY_REL x its time, MESH_AFFINITY_ABS_S).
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
}

impl ServiceConfig {
    pub fn from_env() -> Self {
        Self {
            ewma_s: env_f64("MESH_SERVICE_EWMA_S", 30.0).max(1e-3),
            affinity_rel: env_f64("MESH_AFFINITY_REL", 0.15),
            affinity_abs_s: env_f64("MESH_AFFINITY_ABS_S", 2.0),
            prefill_tokens_per_s: env_f64("MESH_PREFILL_TOKENS_PER_S", 20000.0).max(1.0),
            store_tokens_per_s: env_f64("MESH_STORE_TOKENS_PER_S", 200000.0).max(1.0),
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
    /// When the work reserved on it is predicted done (model clock, s).
    busy_until: f64,
    /// Seconds per computed token (EWMA).
    sec_per_token: f64,
    last_update: f64,
    last_done: f64,
    placed: VecDeque<Placed>,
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
                busy_until: now,
                sec_per_token: 1.0 / self.config.prefill_tokens_per_s,
                last_update: now,
                last_done: now,
                placed: VecDeque::new(),
            })
    }

    /// Predicted seconds until `candidate` would be done on worker `url`:
    /// queued work (none on an idle worker), compute and store load.
    pub fn cost(&self, url: &str, idle: bool, candidate: &Candidate, now: f64) -> f64 {
        let mut workers = self.workers.lock();
        let state = self.state(&mut workers, url, now);
        let queued = if idle {
            0.0
        } else {
            (state.busy_until - now).max(0.0)
        };
        queued
            + candidate.compute_tokens * state.sec_per_token
            + candidate.store_tokens / self.config.store_tokens_per_s
    }

    /// The worker to place on: the cheapest, unless `holder` (the worker
    /// holding the prefix) is within the affinity margin of it.
    pub fn choose(&self, costs: &[(usize, f64)], holder: Option<usize>) -> Option<usize> {
        let &(best, best_cost) = costs.iter().min_by(|(_, a), (_, b)| a.total_cmp(b))?;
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

    /// A placement on `url`: its predicted finish moves out by the request's
    /// service time.
    pub fn reserve(&self, url: &str, idle: bool, candidate: &Candidate, now: f64) {
        let service = self.cost(url, true, candidate, now);
        let mut workers = self.workers.lock();
        let state = self.state(&mut workers, url, now);
        let start = if idle { now } else { state.busy_until.max(now) };
        state.busy_until = start + service;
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
        assert_eq!(m.choose(&[(0, a), (1, b)], None), Some(1));
        // The queue drains with the clock; an idle worker queues nothing.
        let later = m.cost("a", false, &candidate(0, 0.0, 10000.0), 4.0);
        assert!((later - 2.0).abs() < 1e-9);
        assert!((m.cost("a", true, &candidate(0, 0.0, 10000.0), 0.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn affinity_damps_a_small_gain() {
        let m = model();
        // Holder 10 s, other 8.6 s: 1.4 s better, under max(1.5, 2) -> stay.
        assert_eq!(m.choose(&[(0, 10.0), (1, 8.6)], Some(0)), Some(0));
        // Other 7.9 s: 2.1 s better, past the 2 s floor -> move.
        assert_eq!(m.choose(&[(0, 10.0), (1, 7.9)], Some(0)), Some(1));
        // Holder 40 s: the relative margin (6 s) rules.
        assert_eq!(m.choose(&[(0, 40.0), (1, 35.0)], Some(0)), Some(0));
        assert_eq!(m.choose(&[(0, 40.0), (1, 33.0)], Some(0)), Some(1));
        // No holder: the cheapest.
        assert_eq!(m.choose(&[(0, 10.0), (1, 9.9)], None), Some(1));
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
