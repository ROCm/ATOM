//! A prompt looked up on the request path in the store its workers read: the keys of its
//! chunks by the rule of the store's writer, ATOM's at every rank when the store has
//! several pools or vLLM's Mooncake Store connector's, asked of every pool within a
//! deadline, and what each worker's engine loads
//! of the prefix the store holds. A source that keeps failing is skipped for a while, and
//! so are the lookups past a cap on the requests in flight to its pools.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    keys,
    mooncake::{self, KeyState},
    vllm_keys::VllmBlockRule,
    OffloadReport,
};

/// Requests a source's lookups have out to its pools at most, so that a burst of long
/// prompts neither runs the router out of connections nor floods the admin services.
const MAX_REQUESTS: usize = 256;
/// Chunks from the prompt's start a lookup asks after at most: 1M tokens of 256-token
/// chunks. A longer prompt is looked up that far. Fewer when `MAX_REQUESTS` batches cannot
/// hold the keys of every rank asked at every pool: ⌊256 / pools⌋ × the rule's batch /
/// ranks, 256 of ATOM's chunks at 8 pools and 8 ranks, 2,720 of vLLM's blocks at 3 pools.
const MAX_CHUNKS: usize = 4096;
/// Failures in a row that open a source's breaker, which a lookup probes again after
/// `BREAKER_OPEN`.
const BREAKER_FAILURES: u32 = 5;
const BREAKER_OPEN: Duration = Duration::from_secs(10);

/// The lookups of one source.
#[derive(Debug, Default)]
pub struct Lookups {
    in_flight: AtomicUsize,
    breaker: Mutex<Breaker>,
}

#[derive(Debug, Default)]
struct Breaker {
    failures: u32,
    open_until: Option<Instant>,
    last: Option<Duration>,
}

impl Lookups {
    pub fn breaker_open(&self) -> bool {
        let open_until = self.breaker.lock().open_until;
        open_until.is_some_and(|until| Instant::now() < until)
    }

    /// How long the last lookup took, from its first request to its last answer.
    pub fn last_lookup_us(&self) -> Option<u64> {
        let last = self.breaker.lock().last;
        last.map(|took| u64::try_from(took.as_micros()).unwrap_or(u64::MAX))
    }

    /// Whether a lookup may go ahead: the breaker is closed, or it has been open long
    /// enough for this lookup to probe the source while it keeps the others out.
    fn admit(&self) -> bool {
        let mut breaker = self.breaker.lock();
        match breaker.open_until {
            Some(until) if Instant::now() < until => false,
            Some(_) => {
                breaker.open_until = Some(Instant::now() + BREAKER_OPEN);
                true
            }
            None => true,
        }
    }

    fn record(&self, ok: bool, took: Duration) {
        let mut breaker = self.breaker.lock();
        breaker.last = Some(took);
        if ok {
            (breaker.failures, breaker.open_until) = (0, None);
        } else {
            breaker.failures += 1;
            if breaker.failures >= BREAKER_FAILURES {
                breaker.open_until = Some(Instant::now() + BREAKER_OPEN);
            }
        }
    }
}

/// A lookup's requests in flight, counted until it is dropped.
struct Flight<'a>(&'a AtomicUsize, usize);

impl<'a> Flight<'a> {
    fn board(in_flight: &'a AtomicUsize, requests: usize) -> Option<Self> {
        let flight = Self(in_flight, requests);
        let before = in_flight.fetch_add(requests, Ordering::AcqRel);
        (before + requests <= MAX_REQUESTS).then_some(flight)
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::AcqRel);
    }
}

/// How a store's writer keys what it writes, and what its engines load of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Rule {
    /// ATOM's chunks, as its workers report their store.
    Atom(OffloadReport),
    /// The blocks of vLLM's Mooncake Store connector.
    Vllm(VllmBlockRule),
}

impl Rule {
    /// The tokens of a chunk: one key, at each rank that writes it.
    fn chunk_tokens(&self) -> u32 {
        match self {
            Self::Atom(report) => report.chunk_tokens,
            Self::Vllm(rule) => rule.config().block_size,
        }
    }

    /// The chunks from the start of `tokens` that have a key: its whole chunks, of which
    /// vLLM keys a block only once its lookahead tokens follow it, and none of a prompt
    /// its engine cannot hold (`VllmBlockRule::block_hashes`).
    fn keyed_chunks(&self, tokens: &[u32]) -> usize {
        let followed = match self {
            Self::Atom(_) => tokens.len(),
            Self::Vllm(_) if !VllmBlockRule::holds(tokens) => 0,
            Self::Vllm(rule) => {
                (tokens.len()).saturating_sub(rule.config().num_lookahead_tokens as usize)
            }
        };
        (followed.checked_div(self.chunk_tokens() as usize)).unwrap_or(0)
    }

    /// Keys a request asks for at most: they go in its URL, about 4 KiB of them. vLLM's
    /// are twice as long as ATOM's, and longer with a long prefix.
    pub(super) fn batch_keys(&self) -> usize {
        match self {
            Self::Atom(_) => mooncake::BATCH_KEYS,
            Self::Vllm(rule) => {
                let key = rule.config().key_prefix.len() + 1 + 64;
                (4096 / key).clamp(1, mooncake::BATCH_KEYS / 2)
            }
        }
    }
}

/// What a lookup reads of a source, out of its lock.
pub(super) struct Read {
    pub id: String,
    pub rule: Rule,
    pub admins: Vec<String>,
    pub readable: bool,
    pub lookups: Arc<Lookups>,
    /// From the first request to the last answer. Past it the lookup has no answer at all,
    /// not even from the pools that answered in time.
    pub deadline: Duration,
}

impl Read {
    /// The tokens from the start of `tokens` the store holds, for readers whose device
    /// caches hold at least `device` of them: 0, unasked, when the store could not add to
    /// that (`could_add`); None when the store does not answer. A lookup costs the request
    /// the keys of at most `MAX_CHUNKS` chunks at each rank asked (about 1.2 µs a key of
    /// ATOM's, 2.7 µs of vLLM's where 16 hash blocks make a block), and then at most
    /// `deadline` of waiting.
    pub async fn held(&self, client: &reqwest::Client, tokens: &[u32], device: u32) -> Option<u32> {
        let prompt = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        if !self.could_add(self.keyed_tokens(tokens), prompt, device) {
            self.count("skipped");
            return Some(0);
        }
        let held = self.lookup(client, tokens).await;
        self.count(match held {
            Ok(0) => "miss",
            Ok(_) => "hit",
            Err(reason) => reason,
        });
        held.ok()
    }

    /// The tokens from the start of `tokens` in chunks that have a key
    /// (`Rule::keyed_chunks`): all the store can hold of the prompt.
    pub fn keyed_tokens(&self, tokens: &[u32]) -> u32 {
        let keyed = self.rule.keyed_chunks(tokens) * self.rule.chunk_tokens() as usize;
        // No more than the prompt's tokens.
        u32::try_from(keyed).unwrap_or(u32::MAX)
    }

    /// Whether the store could add to a device cache that holds `device` tokens of a
    /// prompt of `prompt`, if it held the `keyed` of them it can (`keyed_tokens`). A
    /// prompt with no keyed chunk is one it cannot add to: nothing is asked of the store
    /// for it.
    pub fn could_add(&self, keyed: u32, prompt: u32, device: u32) -> bool {
        self.cached(keyed, prompt, device) != device
    }

    /// The tokens of a prompt of `prompt` the engine reports cached when its device cache
    /// holds `device` of them and the store `held`: it loads what it will of the latter.
    /// ATOM loads from the chunk boundary at or below its device hit, and no fewer tokens
    /// than it reports; vLLM's connector loads whatever a hit adds to its device.
    pub fn cached(&self, held: u32, prompt: u32, device: u32) -> u32 {
        let hit = loadable_hit(held, prompt, self.rule.chunk_tokens());
        let loads = match &self.rule {
            Rule::Atom(report) => {
                load_tokens(device, hit, report.chunk_tokens, report.min_load_tokens) > 0
            }
            Rule::Vllm(_) => hit > device,
        };
        if loads {
            hit
        } else {
            device
        }
    }

    fn count(&self, result: &'static str) {
        let source = self.id.clone();
        metrics::counter!("mesh_kv_storage_lookups_total", "source" => source, "result" => result)
            .increment(1);
    }

    /// The tokens from the prompt's start some pool holds, in memory or on disk.
    async fn lookup(&self, client: &reqwest::Client, tokens: &[u32]) -> Result<u32, &'static str> {
        if !self.readable {
            return Err("unreadable");
        }
        let chunk = self.rule.chunk_tokens();
        let pools = self.admins.len().max(1);
        // A store of one pool is asked for rank 0's keys alone; `keys::rank_keys` says
        // where they and ATOM's lookup disagree. vLLM's connector keys a block once.
        let ranks = match &self.rule {
            Rule::Atom(report) if pools > 1 => report.world.max(1),
            _ => 1,
        };
        let batch = self.rule.batch_keys();
        let chunks = (self.rule.keyed_chunks(tokens))
            .min(MAX_CHUNKS)
            .min(MAX_REQUESTS / pools * batch / ranks as usize);
        let requests = (chunks * ranks as usize).div_ceil(batch) * self.admins.len();
        let Some(_flight) = Flight::board(&self.lookups.in_flight, requests) else {
            return Err("overloaded");
        };
        if !self.lookups.admit() {
            return Err("breaker_open");
        }
        let (keys, taint) = match &self.rule {
            Rule::Atom(report) => {
                let chain = keys::chunk_chain(&tokens[..chunks * chunk as usize], chunk as usize);
                let keys = keys::rank_keys(&report.namespace, report.world, ranks, &chain);
                (keys, true)
            }
            // The chain runs over the whole prompt: a block's lookahead tokens follow it.
            // ATOM's taint key says nothing of what a vLLM engine loads.
            Rule::Vllm(rule) => (rule.block_keys(tokens, chunks), false),
        };
        let started = Instant::now();
        let asked = mooncake::query_pools(client, &self.admins, &keys, batch, taint);
        let held = match tokio::time::timeout(self.deadline, asked).await {
            Ok(states) => held_chunks(&states, ranks as usize).ok_or("error"),
            Err(_) => Err("timeout"),
        };
        let took = started.elapsed();
        self.lookups.record(held.is_ok(), took);
        let source = self.id.clone();
        metrics::histogram!("mesh_kv_storage_lookup_duration_seconds", "source" => source)
            .record(took);
        held.map(|chunks| chunks * chunk)
    }
}

/// The chunks from the start that some pool holds at every rank, `states` holding each of
/// `ranks` ranks' keys in turn, as ATOM's lookup takes the shortest run; None when keys no
/// pool answered might make it longer.
fn held_chunks(states: &[KeyState], ranks: usize) -> Option<u32> {
    let chunks = (states.len() / ranks.max(1)).max(1);
    let shortest = |stop: fn(&KeyState) -> bool| {
        let run = |keys: &[KeyState]| keys.iter().position(stop).unwrap_or(keys.len());
        states.chunks(chunks).map(run).min().unwrap_or(0)
    };
    // Counting an unanswered key as absent, and as held.
    let held = shortest(|state| !state.is_held());
    let bound = shortest(|state| *state == KeyState::Absent);
    if held != bound {
        return None;
    }
    u32::try_from(held).ok()
}

/// What an engine's scheduler can load of a store's `hit` for a prompt of `prompt` tokens:
/// a hit of the whole prompt leaves its last token to compute, and loads go by chunks.
/// ATOM's rule, and vLLM's connector's, whose hits align on its stored blocks.
fn loadable_hit(hit: u32, prompt: u32, chunk: u32) -> u32 {
    let hit = if hit == prompt {
        hit.saturating_sub(1)
    } else {
        hit
    };
    hit / chunk * chunk
}

/// The tokens ATOM's scheduler loads of a `loadable` hit, from the chunk boundary at or
/// below the `device` tokens it holds, as a Mooncake Store reloads their unaligned tail;
/// none when they are fewer than `min_load`.
fn load_tokens(device: u32, loadable: u32, chunk: u32, min_load: u32) -> u32 {
    let moved = loadable.saturating_sub(device / chunk * chunk);
    if moved > 0 && moved >= min_load {
        moved
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        sync::atomic::{AtomicBool, AtomicU64},
    };

    use axum::{
        extract::{Query, State},
        http::StatusCode,
        response::{IntoResponse, Response},
        routing::get,
        Json, Router,
    };
    use serde_json::{json, Map};

    use super::*;
    use crate::{
        kv_events::ChainWatch,
        kv_storage::{
            check::{
                tests::{changed, published},
                RuleCheck, Written,
            },
            vllm_keys::VllmBlockRuleConfig,
            KeyRule, StorageBackend, StorageSourceConfig, StorageSources,
        },
    };

    /// vLLM's connector's keys under `key_prefix`, of blocks of `block_size` tokens hashed
    /// `hash_block_size` at a time from the seed `0`.
    fn block_rule(key_prefix: &str, hash_block_size: u32, block_size: u32) -> VllmBlockRule {
        VllmBlockRule::try_from(VllmBlockRuleConfig {
            key_prefix: key_prefix.into(),
            hash_algo: Default::default(),
            seed: "0".into(),
            hash_block_size,
            block_size,
            num_lookahead_tokens: 0,
        })
        .unwrap()
    }

    #[test]
    fn the_engine_loads_a_hit_that_adds_enough_past_its_device_cache() {
        // A dense model's prompt of 20000 tokens in chunks of 256 with 3000 on the device,
        // loading no fewer than 8192: of a hit of 16384, ATOM loads the 13568 past the chunk
        // boundary at 2816 and reports 16384; of 10240, the 7424 past it are too few.
        let cached = |device, hit| {
            let hit = loadable_hit(hit, 20_000, 256);
            if load_tokens(device, hit, 256, 8192) > 0 {
                hit
            } else {
                device
            }
        };
        assert_eq!((cached(3000, 16_384), cached(3000, 10_240)), (16_384, 3000));
        // A load starts at the chunk boundary at or below what the device holds, so it
        // reloads the device's unaligned tail: 11008 − 2816 is 8192, and 768 − 256 is 512.
        assert_eq!(load_tokens(3000, 11_008, 256, 8192), 8192);
        assert_eq!(load_tokens(3000, 10_752, 256, 8192), 0);
        assert_eq!(load_tokens(304, 768, 256, 512), 512);
        assert_eq!(load_tokens(0, 0, 256, 0), 0);
        // A hit of the whole prompt leaves its last token, and its last chunk, to compute.
        assert_eq!(loadable_hit(512, 512, 256), 256);
        assert_eq!(loadable_hit(500, 511, 256), 256);
    }

    #[test]
    fn a_held_prefix_ends_at_the_first_chunk_no_pool_holds() {
        use KeyState::*;
        for (states, want) in [
            (&[Memory, SsdOnly, Absent, Memory][..], Some(2)),
            (&[Memory, Memory], Some(2)),
            (&[Absent, Unknown], Some(0)),
            (&[Memory, Unknown, Memory], None),
            (&[], Some(0)),
        ] {
            assert_eq!(held_chunks(states, 1), want, "{states:?}");
        }
        // Of two ranks, the shorter run, unless a key no pool answered might lengthen it.
        for (states, want) in [
            (
                &[Memory, Memory, Memory, Memory, Absent, Memory][..],
                Some(1),
            ),
            (&[Memory, Unknown, Memory, Absent, Memory, Memory], Some(0)),
            (&[Memory, Unknown, Memory, Memory], None),
        ] {
            assert_eq!(held_chunks(states, 2), want, "{states:?}");
        }
    }

    /// The admin service of a pool holding the first `held` chunks of a prompt asked for
    /// in one batch, answering after `delay_ms`, or failing.
    #[derive(Default)]
    struct Admin {
        held: AtomicUsize,
        delay_ms: AtomicU64,
        fail: AtomicBool,
        asked: AtomicUsize,
    }

    async fn answer(
        State(admin): State<Arc<Admin>>,
        Query(query): Query<HashMap<String, String>>,
    ) -> Response {
        admin.asked.fetch_add(1, Ordering::Relaxed);
        let delay = admin.delay_ms.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(delay)).await;
        if admin.fail.load(Ordering::Relaxed) {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        let held = admin.held.load(Ordering::Relaxed);
        let replicas = |i| match i < held {
            true => json!({"ok": true, "values": [{}]}),
            false => json!({"ok": false, "error": "OBJECT_NOT_FOUND"}),
        };
        let keys = query["keys"].split(',');
        let held = |(i, key): (usize, &str)| (key.to_string(), replicas(i));
        let data: Map<String, serde_json::Value> = keys.enumerate().map(held).collect();
        Json(json!({"success": true, "data": data})).into_response()
    }

    async fn source(admin: Arc<Admin>) -> Read {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let service = Router::new()
            .route("/batch_query_keys", get(answer))
            .with_state(admin);
        tokio::spawn(async move { axum::serve(listener, service).await });
        let report = OffloadReport {
            backend: "mooncake_store".into(),
            namespace: "atomkv1-0123456789abcdef01234567".into(),
            chunk_tokens: 16,
            world: 1,
            min_load_tokens: 16,
            ..Default::default()
        };
        Read {
            id: "atom-mooncake-01234567".into(),
            rule: Rule::Atom(report),
            admins: vec![url],
            readable: true,
            lookups: Arc::default(),
            deadline: Duration::from_millis(500),
        }
    }

    /// What the engine reports cached of `prompt` with `device` of it on its device, by
    /// what `read`'s store holds; None when the store does not answer.
    async fn estimate(
        read: &Read,
        client: &reqwest::Client,
        prompt: &[u32],
        device: u32,
    ) -> Option<u32> {
        let held = read.held(client, prompt, device).await?;
        Some(read.cached(held, prompt.len() as u32, device))
    }

    #[tokio::test]
    async fn a_prompt_is_looked_up_within_the_deadline_until_the_breaker_opens() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let admin = Arc::new(Admin::default());
        let read = source(admin.clone()).await;
        let client = reqwest::Client::new();
        let prompt: Vec<u32> = (0..64).collect();
        let cached = |device| estimate(&read, &client, &prompt, device);

        // All 4 chunks held: the engine reports 48 tokens of them, all but the last chunk.
        // It loads from the chunk boundary at or below what its device holds: 3 chunks
        // from 0, and one from 40.
        admin.held.store(4, Ordering::Relaxed);
        assert_eq!((cached(0).await, cached(40).await), (Some(48), Some(48)));
        assert!(read.lookups.last_lookup_us().is_some());
        admin.held.store(1, Ordering::Relaxed);
        assert_eq!(cached(0).await, Some(16));
        admin.held.store(0, Ordering::Relaxed);
        assert_eq!(cached(16).await, Some(16));
        // The store could not add a chunk past 48 tokens of 64: it is not asked.
        assert_eq!(cached(48).await, Some(48));
        assert_eq!(admin.asked.load(Ordering::Relaxed), 4);

        // Late or failed answers are unknown, and 5 in a row open the breaker.
        admin.delay_ms.store(1000, Ordering::Relaxed);
        assert_eq!(cached(0).await, None);
        admin.delay_ms.store(0, Ordering::Relaxed);
        admin.fail.store(true, Ordering::Relaxed);
        for _ in 0..4 {
            assert_eq!(cached(0).await, None);
        }
        assert!(read.lookups.breaker_open());
        assert_eq!(cached(0).await, None);
        assert_eq!(admin.asked.load(Ordering::Relaxed), 9);
        // Once it has been open long enough, a lookup probes the store, and closes it.
        admin.fail.store(false, Ordering::Relaxed);
        read.lookups.breaker.lock().open_until = Some(Instant::now());
        assert_eq!(cached(0).await, Some(0));
        assert!(!read.lookups.breaker_open());

        // Past the cap on requests in flight, or of a store whose keys the router does not
        // compute, nothing is asked.
        read.lookups
            .in_flight
            .store(MAX_REQUESTS, Ordering::Relaxed);
        assert_eq!(cached(0).await, None);
        assert_eq!(read.lookups.in_flight.load(Ordering::Relaxed), MAX_REQUESTS);
        read.lookups.in_flight.store(0, Ordering::Relaxed);
        let unreadable = Read {
            readable: false,
            lookups: Arc::default(),
            ..read
        };
        let cached = |device| estimate(&unreadable, &client, &prompt, device);
        assert_eq!(cached(0).await, None);
        assert_eq!(admin.asked.load(Ordering::Relaxed), 10);

        let rendered = handle.render();
        for (result, count) in [
            ("hit", 3),
            ("miss", 2),
            ("skipped", 1),
            ("timeout", 1),
            ("error", 4),
            ("breaker_open", 1),
            ("overloaded", 1),
            ("unreadable", 1),
        ] {
            let line = format!(
                r#"mesh_kv_storage_lookups_total{{source="atom-mooncake-01234567",result="{result}"}} {count}"#
            );
            assert!(rendered.contains(&line), "missing {line} in\n{rendered}");
        }
        let lookups =
            r#"mesh_kv_storage_lookup_duration_seconds_count{source="atom-mooncake-01234567"} 10"#;
        assert!(
            rendered.contains(lookups),
            "missing {lookups} in\n{rendered}"
        );
    }

    #[tokio::test]
    async fn a_store_is_asked_once_for_the_workers_that_read_it() {
        let admin = Arc::new(Admin::default());
        let read = source(admin.clone()).await;
        let port = read.admins[0].rsplit_once(':').unwrap().1.parse().unwrap();
        let sources = StorageSources::new(port, read.deadline, reqwest::Client::new());
        let Rule::Atom(report) = &read.rule else {
            unreachable!()
        };
        let report = OffloadReport {
            masters: vec!["127.0.0.1:50051".into()],
            chain_check: keys::chain_check(16),
            ..report.clone()
        };
        sources.add("http://a:8000", "m", &report);
        sources.add("http://b:8000", "m", &report);
        let prompt: Vec<u32> = (0..64).collect();
        let workers = [
            ("http://a:8000", 0),
            ("http://b:8000", 48),
            ("http://c:8000", 10),
        ];
        // The store is asked for a, the reader with the least on its device: a loads its
        // 48 tokens, while b already holds them and loads nothing; c reads no store.
        admin.held.store(3, Ordering::Relaxed);
        let cached = sources.cached_tokens(&prompt, &workers).await;
        assert_eq!(cached, [Some(48), Some(48), Some(10)]);
        assert_eq!(admin.asked.load(Ordering::Relaxed), 1);
        // It does not answer: what a loads is unknown, and b, which it could add nothing
        // to, still holds its 48.
        admin.fail.store(true, Ordering::Relaxed);
        let cached = sources.cached_tokens(&prompt, &workers).await;
        assert_eq!(cached, [None, Some(48), Some(10)]);
    }

    /// A worker that reads two stores, the one it reports and a declared one that names
    /// it, is credited what the first that adds to its device gives it, in the order the
    /// router heard of them; one that does not answer before it leaves no answer.
    #[tokio::test]
    async fn a_worker_that_reads_two_stores_loads_from_the_first_that_adds() {
        let prompt: Vec<u32> = (0..64).collect();
        let workers = [("http://a:8000", 0)];
        for declared_first in [true, false] {
            let admin = Arc::new(Admin::default());
            let read = source(admin.clone()).await;
            let port = read.admins[0].rsplit_once(':').unwrap().1.parse().unwrap();
            let sources = StorageSources::new(port, read.deadline, reqwest::Client::new());
            let Rule::Atom(report) = &read.rule else {
                unreachable!()
            };
            let report = OffloadReport {
                masters: vec!["127.0.0.1:50051".into()],
                chain_check: keys::chain_check(16),
                ..report.clone()
            };
            // A declared store of blocks of 16 too, which holds the prompt's first. Its
            // admin URL is given with a trailing slash.
            let rule = block_rule("m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0", 16, 16);
            let (declared_admin, _) = counted_pool(rule.block_keys(&prompt, 1), false).await;
            let declared = StorageSourceConfig {
                id: "p-store".into(),
                model: "m".into(),
                backend: StorageBackend::MooncakeAdmin(vec![format!("{declared_admin}/")]),
                key_rule: KeyRule::VllmBlock(rule),
                readers: vec!["http://a:*".into()],
            };
            if declared_first {
                sources.declare(&declared);
            }
            sources.add("http://a:8000", "m", &report);
            if !declared_first {
                sources.declare(&declared);
            }
            sources.join("http://a:8000", "m");
            // The store it reports holds three chunks, the declared one a block: the
            // first's.
            admin.held.store(3, Ordering::Relaxed);
            let cached = sources.cached_tokens(&prompt, &workers).await;
            let first = if declared_first { 16 } else { 48 };
            assert_eq!(cached, [Some(first)], "{declared_first}");
            // The store it reports holds none: the declared one's 16.
            admin.held.store(0, Ordering::Relaxed);
            let cached = sources.cached_tokens(&prompt, &workers).await;
            assert_eq!(cached, [Some(16)], "{declared_first}");
            // It does not answer: behind the declared one that adds, nothing changes;
            // before it, what the engine loads is not known.
            admin.fail.store(true, Ordering::Relaxed);
            let cached = sources.cached_tokens(&prompt, &workers).await;
            let known = declared_first.then_some(16);
            assert_eq!(cached, [known], "{declared_first}");
        }
    }

    /// A store declared for every worker of `m`, of blocks of `block_size` tokens, whose
    /// pool answers as `admin`.
    async fn declared_store(id: &str, block_size: u32, admin: Arc<Admin>) -> StorageSourceConfig {
        let url = source(admin).await.admins.remove(0);
        let key_prefix = "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0";
        StorageSourceConfig {
            id: id.into(),
            model: "m".into(),
            backend: StorageBackend::MooncakeAdmin(vec![url]),
            key_rule: KeyRule::VllmBlock(block_rule(key_prefix, block_size, block_size)),
            readers: vec!["http://*".into()],
        }
    }

    fn two_stores() -> StorageSources {
        StorageSources::new(9003, Duration::from_millis(500), reqwest::Client::new())
    }

    /// vLLM's `MultiConnector` loads from the first of its connectors with a hit, not from
    /// the one with the longest: of two declared stores, the first declared that adds to
    /// the worker's device is the one counted.
    #[tokio::test]
    async fn of_two_declared_stores_the_first_that_adds_is_counted() {
        let prompt: Vec<u32> = (0..64).collect();
        for (first, second, device, want) in [
            (1, 3, 0, 16),
            (3, 1, 0, 48),
            (0, 3, 0, 48),
            // The first holds no more than the device does: the second adds.
            (1, 3, 16, 48),
            (0, 0, 16, 16),
        ] {
            let sources = two_stores();
            for (id, held) in [("s1", first), ("s2", second)] {
                let admin = Arc::new(Admin::default());
                admin.held.store(held, Ordering::Relaxed);
                sources.declare(&declared_store(id, 16, admin).await);
            }
            sources.join("http://a:8000", "m");
            let cached = sources
                .cached_tokens(&prompt, &[("http://a:8000", device)])
                .await;
            assert_eq!(cached, [Some(want)], "{first} {second} {device}");
        }
    }

    /// A store that does not answer leaves unknown only what it could have added to: a
    /// reader whose device holds all the store could give it keeps its device's tokens.
    #[tokio::test]
    async fn a_store_that_does_not_answer_says_nothing_of_a_reader_it_cannot_add_to() {
        let prompt: Vec<u32> = (0..64).collect();
        let workers = [
            ("http://a:8000", 0),
            ("http://b:8000", 48),
            ("http://c:8000", 50),
        ];
        for late in [false, true] {
            let admin = Arc::new(Admin::default());
            admin.held.store(4, Ordering::Relaxed);
            admin.fail.store(!late, Ordering::Relaxed);
            admin
                .delay_ms
                .store(if late { 1000 } else { 0 }, Ordering::Relaxed);
            let sources = two_stores();
            sources.declare(&declared_store("s1", 16, admin.clone()).await);
            for (worker, _) in workers {
                sources.join(worker, "m");
            }
            let cached = sources.cached_tokens(&prompt, &workers).await;
            assert_eq!(cached, [None, Some(48), Some(50)], "{late}");
            assert_eq!(admin.asked.load(Ordering::Relaxed), 1);
        }
    }

    /// What a store could add are the blocks that have a key: under a rule with lookahead
    /// tokens, a reader whose device holds every keyed block of the prompt keeps its
    /// device's tokens where the store does not answer, though a whole block follows them.
    #[tokio::test]
    async fn a_store_that_does_not_answer_says_nothing_of_a_reader_that_holds_every_keyed_block() {
        // Two blocks of 128 tokens and two more: the second block's four lookahead tokens
        // are not all there, so the first alone has a key.
        let prompt: Vec<u32> = (0..258).collect();
        let workers = [("http://a:8000", 0), ("http://b:8000", 128)];
        let admin = Arc::new(Admin::default());
        admin.fail.store(true, Ordering::Relaxed);
        let mut store = declared_store("s1", 128, admin.clone()).await;
        let KeyRule::VllmBlock(rule) = store.key_rule.clone();
        let rule = VllmBlockRuleConfig {
            num_lookahead_tokens: 4,
            ..rule.into()
        };
        store.key_rule = KeyRule::VllmBlock(VllmBlockRule::try_from(rule).unwrap());
        let sources = two_stores();
        sources.declare(&store);
        for (worker, _) in workers {
            sources.join(worker, "m");
        }
        let cached = sources.cached_tokens(&prompt, &workers).await;
        assert_eq!(cached, [None, Some(128)]);
        assert_eq!(admin.asked.load(Ordering::Relaxed), 1);
    }

    /// A store whose blocks are too long to add to the prompt is not asked, and does not
    /// answer for another the worker reads that could add and did not answer: what the
    /// engine loads is unknown, whichever was declared first.
    #[tokio::test]
    async fn a_store_that_cannot_add_does_not_answer_for_one_that_did_not() {
        let prompt: Vec<u32> = (0..64).collect();
        let workers = [("http://a:8000", 16)];
        for wide_first in [true, false] {
            let (wide, narrow) = (Arc::new(Admin::default()), Arc::new(Admin::default()));
            wide.held.store(1, Ordering::Relaxed);
            narrow.held.store(2, Ordering::Relaxed);
            narrow.fail.store(true, Ordering::Relaxed);
            let sources = two_stores();
            // Blocks of 64: the prompt's only one ends it, and is left to compute.
            let stores = [
                declared_store("wide", 64, wide.clone()).await,
                declared_store("narrow", 16, narrow.clone()).await,
            ];
            let order = if wide_first { [0, 1] } else { [1, 0] };
            for i in order {
                sources.declare(&stores[i]);
            }
            sources.join("http://a:8000", "m");
            let cached = sources.cached_tokens(&prompt, &workers).await;
            assert_eq!(cached, [None], "{wide_first}");
            narrow.fail.store(false, Ordering::Relaxed);
            let cached = sources.cached_tokens(&prompt, &workers).await;
            assert_eq!(cached, [Some(32)], "{wide_first}");
            assert_eq!(wide.asked.load(Ordering::Relaxed), 0);
        }
    }

    /// A vLLM engine's rule of blocks of 16, hashed whole from seed "0".
    fn rule_of_16() -> VllmBlockRule {
        block_rule("m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0", 16, 16)
    }

    /// A store declared with `rule` to the workers of model `m`, its pools at `admins`.
    fn declare(sources: &StorageSources, id: &str, rule: &VllmBlockRule, admins: &[&str]) {
        let admins = admins.iter().map(|admin| admin.to_string()).collect();
        sources.declare(&StorageSourceConfig {
            id: id.into(),
            model: "m".into(),
            backend: StorageBackend::MooncakeAdmin(admins),
            key_rule: KeyRule::VllmBlock(rule.clone()),
            readers: vec!["http://*".into()],
        });
    }

    fn now() -> f64 {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        now.unwrap().as_secs_f64()
    }

    /// A declared store is asked for the readers whose engines hash their blocks as its
    /// rule does, and for those that have not told yet. One whose engine hashed a chain
    /// otherwise asks the store for other keys: it is credited what its device holds.
    #[tokio::test]
    async fn a_declared_store_is_not_asked_for_a_reader_whose_engine_hashes_otherwise() {
        let (a, b) = ("http://a:8000", "http://b:8000");
        let prompt: Vec<u32> = (0..64).collect();
        let rule = rule_of_16();
        let (admin, asked) = counted_pool(rule.block_keys(&prompt, usize::MAX), false).await;
        let sources = StorageSources::new(9003, Duration::from_secs(10), reqwest::Client::new());
        declare(&sources, "p-store", &rule, &[&admin]);
        sources.join(a, "m");
        sources.join(b, "m");
        // Neither engine has told: the store, which holds the prompt, is asked for both.
        let cached = sources.cached_tokens(&prompt, &[(a, 0), (b, 16)]).await;
        assert_eq!(cached, [Some(48), Some(48)]);
        // a's engine starts a chain as the rule hashes it, b's from another seed.
        let reseeded = changed(&rule, |rule| rule.seed = "1".into());
        let told = |worker: &str, rule: &VllmBlockRule| {
            let registration = sources.watches(worker).unwrap();
            sources.chain_started(worker, registration, now(), &published(rule, &prompt, 16));
        };
        told(a, &rule);
        told(b, &reseeded);
        let cached = sources.cached_tokens(&prompt, &[(a, 0), (b, 16)]).await;
        assert_eq!(cached, [Some(48), Some(16)]);
        // For b alone the store is not asked at all.
        let before = asked.load(Ordering::Relaxed);
        assert_eq!(sources.cached_tokens(&prompt, &[(b, 16)]).await, [Some(16)]);
        assert_eq!(asked.load(Ordering::Relaxed), before);
        // b's engine hashes as the rule again.
        told(b, &rule);
        let cached = sources.cached_tokens(&prompt, &[(a, 0), (b, 16)]).await;
        assert_eq!(cached, [Some(48), Some(48)]);
        // A reader removed and registered again is held to the rule anew.
        told(b, &reseeded);
        assert_eq!(sources.cached_tokens(&prompt, &[(b, 16)]).await, [Some(16)]);
        let before = sources.watches(b).unwrap();
        sources.remove(b);
        sources.join(b, "m");
        assert_eq!(sources.cached_tokens(&prompt, &[(b, 16)]).await, [Some(48)]);
        // A worker that has not joined the store tells nothing of it, nor does a chain of
        // the stream b had before it was registered again.
        sources.chain_started(
            "http://c:8000",
            1,
            now(),
            &published(&reseeded, &prompt, 16),
        );
        sources.chain_started(b, before, now(), &published(&reseeded, &prompt, 16));
        assert_eq!(sources.cached_tokens(&prompt, &[(b, 16)]).await, [Some(48)]);
        let checks = sources.status().await.remove(0).rule_check.unwrap();
        assert_eq!((checks.agreed, checks.disagreed), (2, 2));
        assert!(checks.disagreeing_readers.is_empty());
    }

    /// `/kv_storage/sources` shows a declared store's rule against its readers' chains, and
    /// asks the store for the first block of each chain the rule agreed with, once the
    /// block has had the time to arrive: a rule whose hashes agree may still name another
    /// prefix than the engines write, and the engines' writes may fail.
    #[tokio::test]
    async fn a_declared_store_is_asked_for_the_blocks_its_readers_stored() {
        let a = "http://a:8000";
        let rule = rule_of_16();
        let chain = |from: u32| -> Vec<u32> { (from..from + 32).collect() };
        let holding = pool(rule.block_keys(&chain(0), 1), false).await;
        let sources = StorageSources::new(9003, Duration::from_secs(10), reqwest::Client::new());
        declare(&sources, "p-store", &rule, &[&holding]);
        // Another prefix than the engines write under, and a pool that does not answer.
        let other_group = "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:4";
        let misnamed = changed(&rule, |rule| rule.key_prefix = other_group.into());
        let empty = pool(Vec::new(), false).await;
        declare(&sources, "misnamed", &misnamed, &[&empty]);
        declare(&sources, "down", &rule, &["http://127.0.0.1:9"]);
        sources.join(a, "m");
        let checks = || async {
            let shown = sources.status().await;
            let check = |i: usize| shown[i].rule_check.clone().unwrap();
            [check(0), check(1), check(2)]
        };
        assert_eq!(checks().await, <[RuleCheck; 3]>::default());

        // Just stored, the blocks are not asked for yet.
        let a_as = (a, sources.watches(a).unwrap());
        sources.chain_started(a, a_as.1, now(), &published(&rule, &chain(500), 16));
        let fresh = RuleCheck {
            agreed: 1,
            ..Default::default()
        };
        assert_eq!(checks().await, [fresh.clone(), fresh.clone(), fresh]);
        // Two chains that arrived ten seconds ago: the pool holds the first block of one.
        let ago = now() - 10.0;
        sources.chain_started_at(ago, a_as, ago, &published(&rule, &chain(0), 16));
        sources.chain_started_at(ago, a_as, ago, &published(&rule, &chain(1000), 16));
        let [named, misnamed, down] = checks().await;
        let written = |asked, held, missing, unanswered| {
            Some(Written {
                asked,
                held,
                missing,
                unanswered,
            })
        };
        assert_eq!((named.agreed, named.written), (3, written(2, 1, 1, 0)));
        // The rule's hashes are the engine's, yet the store holds nothing under its prefix:
        // its pool answered, and the blocks are missing.
        assert_eq!(
            (misnamed.agreed, misnamed.written),
            (3, written(2, 0, 2, 0))
        );
        // A pool that does not answer says nothing of them: not known, which is not missing.
        assert_eq!((down.agreed, down.written), (3, written(0, 0, 0, 2)));
        // A reported store carries its engine's own check, and none of these.
        let report = OffloadReport {
            backend: "mooncake_store".into(),
            masters: vec!["127.0.0.1:50051".into()],
            namespace: "atomkv1-0123456789abcdef01234567".into(),
            chunk_tokens: 16,
            world: 1,
            min_load_tokens: 16,
            chain_check: keys::chain_check(16),
        };
        sources.add("http://r:8000", "m", &report);
        let shown = serde_json::to_value(sources.status().await).unwrap();
        assert!(shown[3].get("rule_check").is_none(), "{shown}");
        assert_eq!(
            shown[0]["rule_check"],
            json!({"agreed": 3, "disagreed": 0, "disagreeing_readers": [],
                   "written": {"asked": 2, "held": 1, "missing": 1, "unanswered": 0}})
        );
        // A first stored block that comes in two stores, its tokens in the second, is
        // asked for as well: of a store declared with blocks of 32, the pool holds it.
        let wide = changed(&rule, |rule| rule.block_size = 32);
        let both = pool(wide.block_keys(&chain(2000), 1), false).await;
        declare(&sources, "wide", &wide, &[&both]);
        sources.join(a, "m");
        let a_as = (a, sources.watches(a).unwrap());
        let blocks = published(&rule, &chain(2000), 16);
        assert!(sources.chain_started_at(ago, a_as, ago, &blocks[..1]));
        let asked_for = || async {
            let shown = sources.status().await;
            shown[4].rule_check.clone().unwrap().written
        };
        assert_eq!(asked_for().await, None);
        assert!(!sources.chain_continued_at(ago, a_as, &blocks[1..]));
        assert_eq!(asked_for().await, written(1, 1, 0, 0));
    }

    /// The keys asked of a pool go in several requests where they are long, each with a
    /// second to answer: one that hangs leaves what the pool answered for the others.
    #[tokio::test]
    async fn a_request_that_hangs_does_not_undo_what_the_pool_answers_of_the_others() {
        let a = "http://a:8000";
        // Keys of 265 bytes: 15 a request, so the 16 chains kept take two.
        let rule = block_rule(&format!("{}@group:0", "m".repeat(192)), 16, 16);
        assert_eq!(Rule::Vllm(rule.clone()).batch_keys(), 15);
        // A pool that holds every key, and never answers a request for one key alone.
        let answer = |Query(query): Query<HashMap<String, String>>| async move {
            let keys: Vec<&str> = query["keys"].split(',').collect();
            if keys.len() == 1 {
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
            let held = |key: &&str| (key.to_string(), json!({"ok": true, "values": [{}]}));
            let data: Map<String, serde_json::Value> = keys.iter().map(held).collect();
            Json(json!({"success": true, "data": data}))
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let admin = format!("http://{}", listener.local_addr().unwrap());
        let service = Router::new().route("/batch_query_keys", get(answer));
        tokio::spawn(async move { axum::serve(listener, service).await });
        let sources = StorageSources::new(9003, Duration::from_secs(10), reqwest::Client::new());
        declare(&sources, "p-store", &rule, &[&admin]);
        sources.join(a, "m");
        let a_as = (a, sources.watches(a).unwrap());
        let ago = now() - 10.0;
        for chain in 0..16u32 {
            let chain: Vec<u32> = (chain * 100..chain * 100 + 32).collect();
            sources.chain_started_at(ago, a_as, ago, &published(&rule, &chain, 16));
        }
        let started = Instant::now();
        let check = sources.status().await.remove(0).rule_check.unwrap();
        let written = Written {
            asked: 15,
            held: 15,
            missing: 0,
            unanswered: 1,
        };
        assert_eq!(check.written, Some(written));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    /// Each pool of a declared store has a second to say what it holds of the blocks its
    /// readers stored: one that takes longer leaves the others' answers standing.
    #[tokio::test]
    async fn a_pool_that_hangs_does_not_undo_what_another_answers() {
        let a = "http://a:8000";
        let rule = rule_of_16();
        let chain = |from: u32| -> Vec<u32> { (from..from + 32).collect() };
        let holding = pool(rule.block_keys(&chain(0), 1), false).await;
        let slow = Arc::new(Admin::default());
        slow.delay_ms.store(3000, Ordering::Relaxed);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hanging = format!("http://{}", listener.local_addr().unwrap());
        let service = Router::new()
            .route("/batch_query_keys", get(answer))
            .with_state(slow);
        tokio::spawn(async move { axum::serve(listener, service).await });
        let sources = StorageSources::new(9003, Duration::from_secs(10), reqwest::Client::new());
        declare(&sources, "p-store", &rule, &[&hanging, &holding]);
        sources.join(a, "m");
        let a_as = (a, sources.watches(a).unwrap());
        let ago = now() - 10.0;
        sources.chain_started_at(ago, a_as, ago, &published(&rule, &chain(0), 16));
        sources.chain_started_at(ago, a_as, ago, &published(&rule, &chain(1000), 16));
        let started = Instant::now();
        let check = sources.status().await.remove(0).rule_check.unwrap();
        // The second chain's block is not known to be missing: the pool that hangs may hold it.
        let written = Written {
            asked: 2,
            held: 1,
            missing: 0,
            unanswered: 1,
        };
        assert_eq!(check.written, Some(written));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    /// The admin service of a pool that holds `held`, and the taint key when `tainted`.
    async fn pool(held: Vec<String>, tainted: bool) -> String {
        counted_pool(held, tainted).await.0
    }

    /// The same, with the requests it gets counted.
    async fn counted_pool(held: Vec<String>, tainted: bool) -> (String, Arc<AtomicUsize>) {
        let taint = tainted.then(|| keys::TAINT_KEY.to_string());
        let held: HashSet<String> = held.into_iter().chain(taint).collect();
        let counter = Arc::new(AtomicUsize::new(0));
        let asked = counter.clone();
        let answer = move |Query(query): Query<HashMap<String, String>>| {
            asked.fetch_add(1, Ordering::Relaxed);
            let replicas = |key: &str| match held.contains(key) {
                true => json!({"ok": true, "values": [{}]}),
                false => json!({"ok": false, "error": "OBJECT_NOT_FOUND"}),
            };
            let data: Map<String, serde_json::Value> = (query["keys"].split(','))
                .map(|key| (key.to_string(), replicas(key)))
                .collect();
            async move { Json(json!({"success": true, "data": data})) }
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let service = Router::new().route("/batch_query_keys", get(answer));
        tokio::spawn(async move { axum::serve(listener, service).await });
        (url, counter)
    }

    /// The tokens of `prompt` the store of pools `admins` holds, for ranks of 2 in chunks
    /// of 16.
    async fn held_of_two_ranks(admins: Vec<String>, prompt: &[u32]) -> Option<u32> {
        let read = Read {
            id: "atom-mooncake-01234567".into(),
            rule: Rule::Atom(OffloadReport {
                namespace: "atomkv1-0123456789abcdef01234567".into(),
                chunk_tokens: 16,
                world: 2,
                min_load_tokens: 16,
                ..Default::default()
            }),
            admins,
            readable: true,
            lookups: Arc::default(),
            deadline: Duration::from_millis(500),
        };
        read.held(&reqwest::Client::new(), prompt, 0).await
    }

    #[tokio::test]
    async fn a_store_of_several_pools_holds_the_shortest_run_of_any_rank() {
        // As ATOM's per-NIC pools: rank r writes to pool r, which holds, evicts and is
        // tainted on its own.
        let prompt: Vec<u32> = (0..96).collect();
        let chain = keys::chunk_chain(&prompt, 16);
        let mut rank0 = keys::rank_keys("atomkv1-0123456789abcdef01234567", 2, 2, &chain);
        let rank1 = rank0.split_off(6);
        let two = |rank1: Vec<String>, tainted| {
            futures::future::join_all([pool(rank0.clone(), false), pool(rank1, tainted)])
        };
        let held = held_of_two_ranks(two(rank1.clone(), false).await, &prompt).await;
        assert_eq!(held, Some(96));
        // Pool 1 has evicted chunk 1 of rank 1: the engine loads chunk 0 alone.
        let evicted = [&rank1[..1], &rank1[2..]].concat();
        let held = held_of_two_ranks(two(evicted, false).await, &prompt).await;
        assert_eq!(held, Some(16));
        // Pool 1 is tainted: the engine loads nothing.
        let held = held_of_two_ranks(two(rank1, true).await, &prompt).await;
        assert_eq!(held, Some(0));
        // A store of one pool is asked for rank 0's keys alone.
        let one = vec![pool(rank0, false).await];
        assert_eq!(held_of_two_ranks(one, &prompt).await, Some(96));
    }

    /// A vLLM engine's store, of the pool at `admin`: its connector's keys of blocks of
    /// `block_size` tokens, hashed `hash_block_size` at a time.
    fn vllm_store(admin: String, hash_block_size: u32, block_size: u32) -> Read {
        let key_prefix = "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:4";
        Read {
            id: "p-store".into(),
            rule: Rule::Vllm(block_rule(key_prefix, hash_block_size, block_size)),
            admins: vec![admin],
            readable: true,
            lookups: Arc::default(),
            deadline: Duration::from_secs(10),
        }
    }

    /// A vLLM engine's blocks are asked by its connector's keys, without ATOM's taint key,
    /// and the engine loads whatever a hit adds to its device, in whole blocks.
    #[tokio::test]
    async fn a_vllm_engines_store_is_asked_by_its_connectors_keys() {
        let prompt: Vec<u32> = (0..300).collect();
        let rule = |read: &Read| match &read.rule {
            Rule::Vllm(rule) => rule.clone(),
            Rule::Atom(_) => unreachable!(),
        };
        let keys = rule(&vllm_store(String::new(), 8, 128)).block_keys(&prompt, usize::MAX);
        assert_eq!(keys.len(), 2);
        let client = reqwest::Client::new();
        // Both blocks held, in a pool that holds ATOM's taint key too: 256 of the 300
        // tokens, whatever the device holds short of them.
        let (admin, asked) = counted_pool(keys.clone(), true).await;
        let read = vllm_store(admin, 8, 128);
        let cached = |device| estimate(&read, &client, &prompt, device);
        assert_eq!(
            (cached(0).await, cached(100).await, cached(128).await),
            (Some(256), Some(256), Some(256))
        );
        assert_eq!(asked.load(Ordering::Relaxed), 3);
        // Nothing to add past 256: the store is not asked, as the pool's count shows.
        assert_eq!(cached(256).await, Some(256));
        assert_eq!(cached(290).await, Some(290));
        assert_eq!(asked.load(Ordering::Relaxed), 3);
        // A prompt that ends with its second block leaves that block to compute.
        assert_eq!(estimate(&read, &client, &prompt[..256], 0).await, Some(128));
        // The first block alone, and none.
        let read = vllm_store(pool(keys[..1].to_vec(), false).await, 8, 128);
        assert_eq!(estimate(&read, &client, &prompt, 0).await, Some(128));
        assert_eq!(estimate(&read, &client, &prompt, 200).await, Some(200));
        let read = vllm_store(pool(keys[1..].to_vec(), false).await, 8, 128);
        assert_eq!(estimate(&read, &client, &prompt, 0).await, Some(0));
        // Another engine's hashing gives other keys: none held.
        let read = vllm_store(pool(keys, false).await, 16, 128);
        assert_eq!(estimate(&read, &client, &prompt, 0).await, Some(0));
    }

    /// vLLM keys a block once its lookahead tokens follow it: a prompt that ends before
    /// its first block's has no key to ask for. Nothing is sent for it, and the breaker
    /// learns nothing: an open one stays open, and its probe is left for a lookup that asks.
    #[tokio::test]
    async fn a_prompt_with_no_keyed_block_is_not_looked_up() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let (admin, asked) = counted_pool(Vec::new(), false).await;
        let rule = VllmBlockRule::try_from(VllmBlockRuleConfig {
            num_lookahead_tokens: 4,
            ..block_rule("m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:4", 8, 128).into()
        })
        .unwrap();
        let read = Read {
            rule: Rule::Vllm(rule.clone()),
            ..vllm_store(admin, 8, 128)
        };
        let client = reqwest::Client::new();
        let prompt: Vec<u32> = (0..300).collect();
        // Of 131 tokens the first block's four lookahead tokens are not all there; of 132
        // they are.
        assert!(rule.block_keys(&prompt[..131], usize::MAX).is_empty());
        assert_eq!(rule.block_keys(&prompt[..132], usize::MAX).len(), 1);
        for _ in 0..BREAKER_FAILURES {
            read.lookups.record(false, Duration::ZERO);
        }
        assert!(read.lookups.breaker_open());
        assert_eq!(read.held(&client, &prompt[..131], 0).await, Some(0));
        assert!(read.lookups.breaker_open());
        // Open long enough for a probe: the prompt without a key is not one. Nor is a
        // prompt an engine cannot hold, which has no key however long it is.
        read.lookups.breaker.lock().open_until = Some(Instant::now());
        assert_eq!(read.held(&client, &prompt[..131], 0).await, Some(0));
        let mut unheld = prompt.clone();
        unheld[5] = i32::MAX as u32 + 1;
        assert!(rule.block_keys(&unheld, usize::MAX).is_empty());
        assert_eq!(read.held(&client, &unheld, 0).await, Some(0));
        assert_eq!(read.lookups.breaker.lock().failures, BREAKER_FAILURES);
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        let rendered = handle.render();
        let skipped = r#"mesh_kv_storage_lookups_total{source="p-store",result="skipped"} 3"#;
        assert!(
            rendered.contains(skipped),
            "missing {skipped} in\n{rendered}"
        );
        assert!(
            !rendered.contains("mesh_kv_storage_lookup_duration_seconds"),
            "{rendered}"
        );
        // The prompt with a keyed block is asked after, and its answer closes the breaker.
        assert_eq!(read.held(&client, &prompt[..132], 0).await, Some(0));
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        assert!(!read.lookups.breaker_open());
        // Two blocks of tokens, the second without its lookahead tokens: one key, and a
        // device that holds the first block leaves nothing to ask for.
        assert_eq!(read.held(&client, &prompt[..258], 0).await, Some(0));
        assert_eq!(read.held(&client, &prompt[..258], 128).await, Some(0));
        assert_eq!(asked.load(Ordering::Relaxed), 2);
    }

    /// A lookup's requests are counted by the blocks that have a key: a block whose
    /// lookahead tokens the prompt lacks adds none.
    #[tokio::test]
    async fn a_lookup_counts_the_requests_of_its_keyed_blocks() {
        let (admin, asked) = counted_pool(Vec::new(), false).await;
        // 15 keys of this prefix fill a request (`a_vllm_engines_keys_go_in_smaller_batches`).
        let rule = VllmBlockRule::try_from(VllmBlockRuleConfig {
            num_lookahead_tokens: 2,
            ..block_rule(&"p".repeat(200), 2, 2).into()
        })
        .unwrap();
        let read = Read {
            rule: Rule::Vllm(rule),
            ..vllm_store(admin, 2, 2)
        };
        // 16 blocks of tokens, the last without its lookahead tokens: 15 keys, one
        // request, which the store's lookups have room for; two would be refused.
        let prompt: Vec<u32> = (0..32).collect();
        (read.lookups.in_flight).store(MAX_REQUESTS - 1, Ordering::Relaxed);
        let held = read.held(&reqwest::Client::new(), &prompt, 0).await;
        assert_eq!(held, Some(0));
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        let in_flight = read.lookups.in_flight.load(Ordering::Relaxed);
        assert_eq!(in_flight, MAX_REQUESTS - 1);
    }

    #[tokio::test]
    async fn a_vllm_engines_keys_go_in_smaller_batches() {
        let admin = Arc::new(Admin::default());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let service = Router::new()
            .route("/batch_query_keys", get(answer))
            .with_state(admin.clone());
        tokio::spawn(async move { axum::serve(listener, service).await });
        // The pool holds every key it is asked for: 70 blocks of 2 tokens in three requests.
        admin.held.store(mooncake::BATCH_KEYS, Ordering::Relaxed);
        let read = vllm_store(url.clone(), 2, 2);
        let prompt: Vec<u32> = (0..141).collect();
        let cached = estimate(&read, &reqwest::Client::new(), &prompt, 0).await;
        assert_eq!(cached, Some(140));
        assert_eq!(admin.asked.load(Ordering::Relaxed), 3);
        assert_eq!(read.lookups.in_flight.load(Ordering::Relaxed), 0);
        // A long prefix makes long keys: 15 of them fill a request's URL, five requests.
        admin.asked.store(0, Ordering::Relaxed);
        let long = Read {
            rule: Rule::Vllm(block_rule(&"p".repeat(200), 2, 2)),
            ..vllm_store(url, 2, 2)
        };
        let cached = estimate(&long, &reqwest::Client::new(), &prompt, 0).await;
        assert_eq!(cached, Some(140));
        assert_eq!(admin.asked.load(Ordering::Relaxed), 5);
    }

    #[tokio::test]
    async fn a_long_prompt_is_looked_up_as_far_as_the_chunk_cap() {
        let admin = Arc::new(Admin::default());
        let mut read = source(admin.clone()).await;
        // Its 64 requests share the test's one thread with the answers: 500 ms is too short
        // on a loaded machine.
        read.deadline = Duration::from_secs(10);
        // The pool holds every key it is asked for, besides the taint key.
        admin.held.store(mooncake::BATCH_KEYS, Ordering::Relaxed);
        let prompt: Vec<u32> = (0..(MAX_CHUNKS as u32 + 10) * 16).collect();
        let cached = estimate(&read, &reqwest::Client::new(), &prompt, 0).await;
        assert_eq!(cached, Some(MAX_CHUNKS as u32 * 16));
        assert_eq!(
            admin.asked.load(Ordering::Relaxed),
            MAX_CHUNKS / mooncake::BATCH_KEYS
        );
        assert_eq!(read.lookups.in_flight.load(Ordering::Relaxed), 0);
    }
}
