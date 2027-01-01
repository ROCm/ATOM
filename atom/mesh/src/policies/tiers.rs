// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! Where the policies read the tiers a worker's engine takes a prompt's KV from, with
//! `--kv-events`: the KV event index, for its device cache and its share group, the
//! stores the workers read, which a policy asks itself for what its engine will load, and
//! what a token of each tier counts for. One `KvTiers` is made when the router's context
//! is built, from the config it is built with, and every policy takes that one.

use std::sync::Arc;

use crate::{
    core::{Worker, WorkerType},
    kv_index::PrefixMatchProvider,
    kv_storage::StorageSources,
    kv_tiers::{TierWeights, TieredHit},
};

/// The KV event index, the stores the workers read, if any, and what a token of each tier
/// counts for in the router these are the tiers of.
#[derive(Debug, Clone)]
pub struct KvTiers {
    index: Arc<dyn PrefixMatchProvider>,
    stores: Option<Arc<StorageSources>>,
    weights: TierWeights,
}

impl KvTiers {
    pub(crate) fn new(
        index: Arc<dyn PrefixMatchProvider>,
        stores: Option<Arc<StorageSources>>,
        weights: TierWeights,
    ) -> Self {
        Self {
            index,
            stores,
            weights,
        }
    }

    /// What a token of each tier below a worker's device cache counts for.
    pub(crate) fn weights(&self) -> &TierWeights {
        &self.weights
    }

    /// These tiers with a worker's share group counting for nothing, whatever
    /// `--kv-share-weight` is: the index leaves the groups out of its walk, and a store
    /// is asked for what it adds to the worker's own device cache.
    pub(crate) fn without_shared(&self) -> Self {
        Self {
            weights: TierWeights {
                shared: 0.0,
                ..self.weights
            },
            ..self.clone()
        }
    }

    /// What each worker's engine will take the leading tokens of `tokens` from, in the
    /// order of `workers`; None for a worker the index knows nothing of. A tier the weights
    /// count for nothing is not asked, and holds no tokens: the index leaves it out of its
    /// walk, and the stores are asked, once a call, only where what they hold counts.
    pub(crate) async fn tiered_hits(
        &self,
        tokens: &[u32],
        workers: &[Arc<dyn Worker>],
    ) -> Vec<Option<TieredHit>> {
        let mut hits = self.index.tiered_hits(tokens, workers, &self.weights);
        if let (true, Some(stores)) = (self.weights.stored > 0.0, &self.stores) {
            ask_stores(stores, tokens, workers, &mut hits).await;
        }
        hits
    }

    /// Predicts that `worker` will hold `tokens`, routed to it.
    pub(crate) fn on_routed(&self, tokens: &[u32], worker: &dyn Worker) {
        self.index.on_routed(tokens, worker);
    }
}

/// Sets what each worker's engine will load of `tokens` from the stores it reads, past what
/// its device cache will hold by `hits`: None where a store that could add to it gave no
/// answer, and none before it adds.
async fn ask_stores(
    stores: &StorageSources,
    tokens: &[u32],
    workers: &[Arc<dyn Worker>],
    hits: &mut [Option<TieredHit>],
) {
    // Only prefill and regular workers load a prompt's KV from the stores: a decode
    // worker takes it from its prefill worker, and an encode worker holds no KV.
    let (readers, asked): (Vec<usize>, Vec<(&str, u32)>) = (workers.iter().zip(hits.iter()))
        .enumerate()
        .filter(|(_, (worker, _))| {
            matches!(
                worker.worker_type(),
                WorkerType::Prefill { .. } | WorkerType::Regular
            )
        })
        .filter_map(|(i, (worker, hit))| Some((i, (worker.url(), (*hit)?.on_device()))))
        .unzip();
    let cached = stores.cached_tokens(tokens, &asked).await;
    for ((i, (_, on_device)), cached) in readers.into_iter().zip(asked).zip(cached) {
        if let Some(hit) = &mut hits[i] {
            hit.stored = cached.map(|cached| cached.saturating_sub(on_device));
        }
    }
}

/// A Mooncake Store for the tests of what the policies read of it.
#[cfg(test)]
pub(crate) mod testing {
    use std::{
        collections::HashMap,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::Duration,
    };

    use axum::{
        extract::{Query, State},
        http::StatusCode,
        response::{IntoResponse, Response},
        routing::get,
        Json, Router,
    };
    use serde_json::{json, Map, Value};

    use super::*;
    use crate::kv_storage::{keys, OffloadReport};

    /// The one pool of a store: its master's admin service holds the first `held` chunks
    /// of a prompt asked for in one batch, or fails, and counts the requests it gets.
    #[derive(Debug, Default)]
    pub(crate) struct Pool {
        pub held: AtomicUsize,
        pub fail: AtomicBool,
        pub asked: AtomicUsize,
    }

    async fn answer(
        State(pool): State<Arc<Pool>>,
        Query(query): Query<HashMap<String, String>>,
    ) -> Response {
        pool.asked.fetch_add(1, Ordering::Relaxed);
        if pool.fail.load(Ordering::Relaxed) {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        let held = pool.held.load(Ordering::Relaxed);
        let state = |(i, key): (usize, &str)| {
            let replicas = match i < held && key != keys::TAINT_KEY {
                true => json!({"ok": true, "values": [{}]}),
                false => json!({"ok": false, "error": "OBJECT_NOT_FOUND"}),
            };
            (key.to_string(), replicas)
        };
        let data: Map<String, Value> = query["keys"].split(',').enumerate().map(state).collect();
        Json(json!({"success": true, "data": data})).into_response()
    }

    /// Serves `pool` as its master's admin service, on the port returned.
    pub(crate) async fn serve(pool: Arc<Pool>) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let service = Router::new()
            .route("/batch_query_keys", get(answer))
            .with_state(pool);
        tokio::spawn(async move { axum::serve(listener, service).await });
        port
    }

    /// What an engine reports that reads the store in chunks of `chunk_tokens` and loads
    /// no fewer than `min_load_tokens`.
    pub(crate) fn report(chunk_tokens: u32, min_load_tokens: u32) -> OffloadReport {
        OffloadReport {
            backend: "mooncake_store".into(),
            masters: vec!["127.0.0.1:50051".into()],
            namespace: "atomkv1-0123456789abcdef01234567".into(),
            chunk_tokens,
            world: 1,
            min_load_tokens,
            chain_check: keys::chain_check(chunk_tokens),
        }
    }

    /// The store of `pool`, read by `readers` in chunks of `chunk_tokens`, each loading no
    /// fewer than `min_load_tokens`.
    pub(crate) async fn stores(
        pool: Arc<Pool>,
        readers: &[&str],
        chunk_tokens: u32,
        min_load_tokens: u32,
    ) -> Arc<StorageSources> {
        let port = serve(pool).await;
        let stores = StorageSources::new(port, Duration::from_secs(10), reqwest::Client::new());
        let report = report(chunk_tokens, min_load_tokens);
        for reader in readers {
            stores.add(reader, "model", &report);
        }
        Arc::new(stores)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use parking_lot::Mutex;

    use super::{
        testing::{serve, stores, Pool},
        *,
    };
    use crate::core::BasicWorkerBuilder;

    /// An index that knows each worker's tiers, and keeps the weights it is asked at.
    #[derive(Debug)]
    struct Index(Vec<Option<TieredHit>>, Mutex<Vec<TierWeights>>);

    impl PrefixMatchProvider for Index {
        fn tiered_hits(
            &self,
            _: &[u32],
            _: &[Arc<dyn Worker>],
            weights: &TierWeights,
        ) -> Vec<Option<TieredHit>> {
            self.1.lock().push(*weights);
            self.0.clone()
        }
    }

    const URLS: [&str; 5] = [
        "http://d:8000",
        "http://n:8000",
        "http://r:8000",
        "http://h:8000",
        "http://e:8000",
    ];

    /// A decode worker, one the index knows nothing of, one with nothing on its device,
    /// one whose device cache will hold 8 tokens, 4 of them copied in, and an encode worker.
    fn workers_and_hits() -> (Vec<Arc<dyn Worker>>, Vec<Option<TieredHit>>) {
        let decode = BasicWorkerBuilder::new(URLS[0]).worker_type(WorkerType::Decode);
        let encode = BasicWorkerBuilder::new(URLS[4]).worker_type(WorkerType::Encode);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(decode.build()),
            Arc::new(BasicWorkerBuilder::new(URLS[1]).build()),
            Arc::new(BasicWorkerBuilder::new(URLS[2]).build()),
            Arc::new(BasicWorkerBuilder::new(URLS[3]).build()),
            Arc::new(encode.build()),
        ];
        let hit = |device, shared| {
            Some(TieredHit {
                device,
                shared,
                stored: Some(0),
            })
        };
        (
            workers,
            vec![hit(0, 0), None, hit(0, 0), hit(4, 4), hit(0, 0)],
        )
    }

    /// A decode worker takes the prompt's KV from its prefill worker, an encode worker
    /// holds none, and a worker whose device cache the index knows nothing of is not asked
    /// for: of five workers registered with a store, it answers for two, each by what its
    /// own device cache will hold.
    #[tokio::test]
    async fn a_store_answers_for_its_readers_the_index_knows_but_decode_and_encode_workers() {
        let (workers, hits) = workers_and_hits();
        let pool = Arc::new(Pool::default());
        // The store holds the 6 chunks of 12 tokens, of which the engine takes 10. With 8 on
        // the device, the 2 more are under the 4 it loads at least.
        pool.held.store(6, Ordering::Relaxed);
        let stores = stores(pool.clone(), &URLS, 2, 4).await;
        let weights = TierWeights {
            stored: 1.0,
            ..Default::default()
        };
        let index = Arc::new(Index(hits.clone(), Mutex::default()));
        let tiers = KvTiers::new(index, Some(stores), weights);
        let prompt: Vec<u32> = (0..12).collect();
        let got = tiers.tiered_hits(&prompt, &workers).await;
        let loaded = |hit: Option<TieredHit>, stored| hit.map(|hit| TieredHit { stored, ..hit });
        let want = vec![hits[0], None, loaded(hits[2], Some(10)), hits[3], hits[4]];
        assert_eq!(got, want);
        let cached: Vec<_> = got
            .iter()
            .map(|hit| hit.and_then(|hit| hit.cached()))
            .collect();
        assert_eq!(cached, [Some(0), None, Some(10), Some(8), Some(0)]);
        // One store, asked once for all its readers.
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);

        // A store that does not answer leaves unknown the load of a reader it could add to.
        // Not that of the reader whose device holds 8, which would load nothing of it
        // whatever it held, nor the others'.
        pool.fail.store(true, Ordering::Relaxed);
        let got = tiers.tiered_hits(&prompt, &workers).await;
        let want = vec![hits[0], None, loaded(hits[2], None), hits[3], hits[4]];
        assert_eq!(got, want);
    }

    /// A store declared to the router, a vLLM engine's, answers for the workers it names as
    /// a reported one does: by the blocks of the prompt it holds under the engine's keys,
    /// past what each worker's device cache holds. A worker it does not name loads
    /// nothing.
    #[tokio::test]
    async fn a_declared_store_answers_for_the_workers_it_names() {
        use std::time::Duration;

        use crate::kv_storage::{
            vllm_keys::{VllmBlockRule, VllmBlockRuleConfig},
            KeyRule, StorageBackend, StorageSourceConfig,
        };

        let (workers, hits) = workers_and_hits();
        // The store's one pool holds the first 5 of the prompt's 6 blocks of 2 tokens.
        let pool = Arc::new(Pool::default());
        pool.held.store(5, Ordering::Relaxed);
        let admin = format!("http://127.0.0.1:{}", serve(pool.clone()).await);
        let rule = VllmBlockRule::try_from(VllmBlockRuleConfig {
            key_prefix: "model@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0".into(),
            hash_algo: Default::default(),
            seed: "0".into(),
            hash_block_size: 2,
            block_size: 2,
            num_lookahead_tokens: 0,
        })
        .unwrap();
        // The tiers of that store, declared for `readers` at a weight of 1.
        let reading = |readers: &[&str]| {
            let stores = StorageSources::new(9003, Duration::from_secs(10), reqwest::Client::new());
            stores.declare(&StorageSourceConfig {
                id: "p-store".into(),
                model: "model".into(),
                backend: StorageBackend::MooncakeAdmin(vec![admin.clone()]),
                key_rule: KeyRule::VllmBlock(rule.clone()),
                readers: readers.iter().map(|reader| reader.to_string()).collect(),
            });
            for url in URLS {
                stores.join(url, "model");
            }
            let index = Arc::new(Index(hits.clone(), Mutex::default()));
            let weights = TierWeights {
                shared: 0.0,
                stored: 1.0,
            };
            KvTiers::new(index, Some(Arc::new(stores)), weights)
        };
        let loaded = |hit: Option<TieredHit>, stored| hit.map(|hit| TieredHit { stored, ..hit });
        // The store names all five. The worker with nothing on its device loads 10 tokens,
        // the one that holds 8 the 2 past them; the decode and encode workers and the one
        // the index does not know are not asked for. The store is asked once.
        let prompt: Vec<u32> = (0..13).collect();
        let got = reading(&URLS).tiered_hits(&prompt, &workers).await;
        let (cold, warm) = (loaded(hits[2], Some(10)), loaded(hits[3], Some(2)));
        assert_eq!(got, vec![hits[0], None, cold, warm, hits[4]]);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);

        // A store that names the first of the two alone answers for it alone: the other,
        // which the index knows, loads nothing past what its device holds.
        let got = reading(&[URLS[2]]).tiered_hits(&prompt, &workers).await;
        assert_eq!(got, vec![hits[0], None, cold, hits[3], hits[4]]);
    }

    /// At a weight of 0 a tier is not asked: no request goes to a store, and the index is
    /// told which tiers count, so that it leaves the others out of its walk.
    #[tokio::test]
    async fn a_tier_that_counts_for_nothing_is_not_asked() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let (workers, hits) = workers_and_hits();
        let pool = Arc::new(Pool::default());
        pool.held.store(6, Ordering::Relaxed);
        let stores = stores(pool.clone(), &URLS, 2, 4).await;
        let index = Arc::new(Index(hits.clone(), Mutex::default()));
        let tiers = |weights| KvTiers::new(index.clone(), Some(stores.clone()), weights);
        let prompt: Vec<u32> = (0..12).collect();
        let lookups = || {
            recorder
                .handle()
                .render()
                .contains("mesh_kv_storage_lookups_total")
        };

        let unweighed = TierWeights {
            shared: 0.0,
            stored: 0.0,
        };
        // A share group counted and no store: no store is asked either.
        let shared_alone = TierWeights {
            shared: 0.9,
            stored: 0.0,
        };
        for weights in [unweighed, shared_alone] {
            assert_eq!(tiers(weights).tiered_hits(&prompt, &workers).await, hits);
        }
        assert_eq!(pool.asked.load(Ordering::Relaxed), 0);
        assert!(!lookups());

        let weighed = TierWeights {
            shared: 0.0,
            stored: 0.5,
        };
        let got = tiers(weighed).tiered_hits(&prompt, &workers).await;
        assert_eq!(got[2].and_then(|hit| hit.stored), Some(10));
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);
        assert!(lookups());
        // The index is asked at the policy's weights, each time.
        assert_eq!(*index.1.lock(), [unweighed, shared_alone, weighed]);

        // With no stores to ask, the index answers alone.
        let alone = KvTiers::new(index.clone(), None, weighed);
        assert_eq!(alone.tiered_hits(&prompt, &workers).await, hits);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);
    }

    /// The tiers without the share group ask the index at a share weight of 0, whatever
    /// they were bound with, and the store at the weight they were bound with.
    #[tokio::test]
    async fn the_tiers_without_the_share_group_keep_the_store() {
        let (workers, hits) = workers_and_hits();
        let pool = Arc::new(Pool::default());
        pool.held.store(6, Ordering::Relaxed);
        let stores = stores(pool.clone(), &URLS, 2, 4).await;
        let index = Arc::new(Index(hits.clone(), Mutex::default()));
        let bound = TierWeights {
            shared: 0.9,
            stored: 0.5,
        };
        let tiers = KvTiers::new(index.clone(), Some(stores), bound).without_shared();
        let want = TierWeights {
            shared: 0.0,
            stored: 0.5,
        };
        assert_eq!(*tiers.weights(), want);

        let prompt: Vec<u32> = (0..12).collect();
        let got = tiers.tiered_hits(&prompt, &workers).await;
        assert_eq!(got[2].and_then(|hit| hit.stored), Some(10));
        assert_eq!(*index.1.lock(), [want]);
        assert_eq!(pool.asked.load(Ordering::Relaxed), 1);
    }
}
