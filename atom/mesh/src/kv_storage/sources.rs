//! The Mooncake Stores the workers offload to: one source per store a model's workers
//! report alike, read by every worker that reports it so, and one per store the router
//! is told of (`--kv-storage-source`), read by the model's workers it names.

use std::{collections::BTreeSet, sync::Arc, time::Duration};

use futures::future::join_all;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use super::{
    keys,
    lookup::{Lookups, Read},
    mooncake::{self, KeyState},
    vllm_keys::VllmBlockRule,
};

const MOONCAKE_STORE: &str = "mooncake_store";
const PROBE_TIMEOUT: Duration = Duration::from_secs(1);

/// The `offload` a worker reports at `/kv_event_sources`, the same for every rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct OffloadReport {
    /// Only `mooncake_store` makes a source.
    pub backend: String,
    /// The RPC address of each pool's master.
    pub masters: Vec<String>,
    /// The key rule: `{namespace}/w{rank}of{world}/{digest}`, a digest per chunk.
    pub namespace: String,
    pub chunk_tokens: u32,
    pub world: u32,
    /// The fewest tokens the engine loads rather than recomputes.
    pub min_load_tokens: u32,
    /// The digest of tokens `0..chunk_tokens`, by the rule the engine writes with.
    pub chain_check: String,
}

impl OffloadReport {
    /// The engine's report sizes what the router hashes per chunk, the keys it builds
    /// per rank and the masters it asks, so it must stay within reason.
    fn in_bounds(&self) -> bool {
        (1..=65_536).contains(&self.chunk_tokens)
            && (1..=1024).contains(&self.world)
            && self.namespace.len() <= 128
            && self.masters.len() <= 64
    }
}

/// A store the router is told of, `--kv-storage-source`: one its workers do not report,
/// as the store of a vLLM engine's Mooncake Store connector.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StorageSourceConfig {
    /// The source's name in `/kv_storage/sources`.
    pub id: String,
    /// The model whose workers read the store.
    pub model: String,
    pub backend: StorageBackend,
    pub key_rule: KeyRule,
    /// The workers that read the store, by URL; `*` stands for any run of characters.
    pub readers: Vec<String>,
}

/// Where a declared store is asked what it holds.
#[derive(Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageBackend {
    /// The admin service of each of the store's pool masters, as `http://host:port`.
    MooncakeAdmin(Vec<String>),
}

/// A source with credentials in an admin URL is refused (`StorageSourceConfig::check`),
/// so none is read or shown; one printed before it is checked is printed without them.
impl std::fmt::Debug for StorageBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self::MooncakeAdmin(admins) = self;
        let admins: Vec<String> = admins.iter().map(|admin| without_userinfo(admin)).collect();
        f.debug_tuple("MooncakeAdmin").field(&admins).finish()
    }
}

/// `admin` with `***` for what its authority has before an `@`, parsed as a URL or not:
/// the authority follows the scheme's colon, where a slash follows that, and every slash
/// after it, two in a URL and any other number in one that is mistyped.
fn without_userinfo(admin: &str) -> String {
    let scheme = admin
        .find(':')
        .filter(|&at| admin[at + 1..].starts_with('/'));
    let rest = &admin[scheme.map_or(0, |at| at + 1)..];
    let start = admin.len() - rest.trim_start_matches('/').len();
    let end = admin[start..]
        .find(['/', '?', '#'])
        .map_or(admin.len(), |at| start + at);
    match admin[start..end].rfind('@') {
        Some(at) => format!("{}***{}", &admin[..start], &admin[start + at..]),
        None => admin.into(),
    }
}

/// Why the lookup cannot ask the admin service at `admin`, if it cannot. It asks
/// `{admin}/batch_query_keys?keys=...` with no credentials: the URL is parsed whole, and
/// one with a user or password, a query or a fragment is refused. An http(s) URL that
/// names no host does not parse. The request is built from the URL as declared: one
/// with a space or a control character, which the parser drops and the request keeps,
/// or with a backslash, which the parser reads as a slash, is refused. The reason never
/// repeats the URL.
fn check_admin(admin: &str) -> Result<(), &'static str> {
    if !(admin.starts_with("http://") || admin.starts_with("https://")) {
        return Err("must be an http(s) URL");
    }
    if admin.contains(|c: char| c.is_whitespace() || c.is_control() || c == '\\') {
        return Err("must not hold a space, a control character or a backslash");
    }
    let url = url::Url::parse(admin).map_err(|_| "is not a URL")?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err("must not carry a user or password: the lookup sends none");
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err("must not carry a query or a fragment: the lookup appends its own");
    }
    Ok(())
}

/// How a declared store's writer keys what it writes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyRule {
    /// The blocks of vLLM's Mooncake Store connector.
    VllmBlock(VllmBlockRule),
}

impl StorageSourceConfig {
    /// Why the source cannot be read, if it cannot.
    pub fn check(&self) -> Result<(), String> {
        let named = |name: &str| (1..=64).contains(&name.len());
        if !named(&self.id) || self.model.is_empty() {
            return Err("id must hold 1 to 64 bytes, and model be set".into());
        }
        let StorageBackend::MooncakeAdmin(admins) = &self.backend;
        if !(1..=64).contains(&admins.len()) {
            return Err("backend.mooncake_admin must list 1 to 64 http(s) URLs".into());
        }
        for (i, admin) in admins.iter().enumerate() {
            check_admin(admin).map_err(|why| format!("backend.mooncake_admin[{i}] {why}"))?;
        }
        if !(1..=1024).contains(&self.readers.len()) {
            return Err("readers must list 1 to 1024 worker URLs or patterns".into());
        }
        // The rule passed its own check when it was made (`VllmBlockRule`). The lookup asks
        // for `keys=k1,k2`: the admin service decodes the value and then splits it at every
        // comma, so a key with one cannot be asked for, encoded or not.
        let KeyRule::VllmBlock(rule) = &self.key_rule;
        if rule.config().key_prefix.contains(',') {
            return Err(
                "key_rule.vllm_block: key_prefix must not hold a comma: the store cannot \
                 be asked for such a key"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Whether `text` is `pattern`, each `*` of which stands for any run of characters.
fn glob(pattern: &str, text: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = text.strip_prefix(first) else {
        return false;
    };
    let Some(last) = parts.next_back() else {
        return rest.is_empty();
    };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// A store as `/kv_storage/sources` shows it.
#[derive(Debug, Clone, Serialize)]
pub struct StorageSource {
    pub id: String,
    pub model_id: String,
    #[serde(flatten)]
    pub store: Store,
    pub readers: BTreeSet<String>,
    #[serde(skip)]
    lookups: Arc<Lookups>,
}

/// What a source reads: a store as its readers report it, or as the router is told.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum Store {
    Reported {
        #[serde(flatten)]
        report: OffloadReport,
        /// Whether the router computes the reported `chain_check`, and so the engine's keys.
        chain_check_passed: bool,
    },
    /// It stays when no worker reads it: the next worker a pattern names does.
    Declared {
        backend: StorageBackend,
        key_rule: KeyRule,
        /// The patterns of the workers that read it.
        reader_patterns: Vec<String>,
    },
}

impl StorageSource {
    /// The store's pools, each as `/kv_storage/sources` names it and its admin service.
    fn pools(&self, admin_port: u16) -> Vec<(String, String)> {
        match &self.store {
            Store::Reported { report, .. } => (report.masters.iter())
                .map(|master| (master.clone(), mooncake::admin_url(master, admin_port)))
                .collect(),
            Store::Declared { backend, .. } => {
                let StorageBackend::MooncakeAdmin(admins) = backend;
                // The lookup appends its path: a trailing slash would double it.
                let admin = |admin: &String| admin.trim_end_matches('/').to_string();
                (admins.iter().map(|url| (url.clone(), admin(url)))).collect()
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StorageSourceStatus {
    #[serde(flatten)]
    pub source: StorageSource,
    /// Open after lookups failed in a row: requests skip the store meanwhile.
    pub breaker_open: bool,
    pub last_lookup_us: Option<u64>,
    pub pools: Vec<PoolStatus>,
}

/// A pool's master, asked as `/kv_storage/sources` is read.
#[derive(Debug, Clone, Serialize)]
pub struct PoolStatus {
    pub master: String,
    pub admin: String,
    /// Whether the pool holds ATOM's taint key, so that an ATOM engine loads nothing from
    /// it. A vLLM engine's loads do not read the key.
    pub tainted: Option<bool>,
    pub error: Option<String>,
}

#[derive(Debug)]
pub struct StorageSources {
    /// Each master's admin port.
    admin_port: u16,
    /// How long a lookup waits, from its first request to its last answer.
    deadline: Duration,
    client: reqwest::Client,
    sources: Mutex<Vec<StorageSource>>,
}

impl StorageSources {
    pub fn new(admin_port: u16, deadline: Duration, client: reqwest::Client) -> Self {
        Self {
            admin_port,
            deadline,
            client,
            sources: Mutex::new(Vec::new()),
        }
    }

    /// Makes `worker` a reader of the store `offload` reports, and of no other it read
    /// before: it joins the declared stores that name it again with `join`.
    pub fn add(&self, worker: &str, model_id: &str, offload: &OffloadReport) {
        let mut sources = self.sources.lock();
        remove_reader(&mut sources, worker);
        if offload.backend != MOONCAKE_STORE {
            return;
        }
        if !offload.in_bounds() {
            warn!(
                worker,
                chunk_tokens = offload.chunk_tokens,
                world = offload.world,
                masters = offload.masters.len(),
                "The engine's offload report is out of bounds"
            );
            return;
        }
        let mut report = offload.clone();
        report.masters.sort();
        report.masters.dedup();
        // The whole report: a reader's load policy and self-check are its own.
        let same = |source: &&mut StorageSource| {
            let reported =
                matches!(&source.store, Store::Reported { report: of, .. } if *of == report);
            source.model_id == model_id && reported
        };
        if let Some(source) = sources.iter_mut().find(same) {
            source.readers.insert(worker.into());
            return;
        }
        let chain_check_passed = keys::chain_check(report.chunk_tokens) == report.chain_check;
        let id = source_id(&sources, &report.namespace);
        if chain_check_passed {
            info!(%id, worker, masters = ?report.masters, "Reading a Mooncake Store");
        } else {
            warn!(%id, worker, chain_check = %report.chain_check,
                "The engine keys its chunks otherwise than the router computes");
        }
        sources.push(StorageSource {
            id,
            model_id: model_id.into(),
            store: Store::Reported {
                report,
                chain_check_passed,
            },
            readers: BTreeSet::from([worker.into()]),
            lookups: Arc::default(),
        });
    }

    /// Adds a store the router is told of, which no worker reads yet. One whose id is
    /// taken, or that `check` refuses, is left out.
    pub fn declare(&self, config: &StorageSourceConfig) {
        let mut sources = self.sources.lock();
        let taken = sources.iter().any(|source| source.id == config.id);
        if let Some(why) = config
            .check()
            .err()
            .or(taken.then(|| "its id is taken".into()))
        {
            warn!(id = %config.id, why, "Not reading a declared store");
            return;
        }
        info!(id = %config.id, model = %config.model, "Reading a declared store");
        sources.push(StorageSource {
            id: config.id.clone(),
            model_id: config.model.clone(),
            store: Store::Declared {
                backend: config.backend.clone(),
                key_rule: config.key_rule.clone(),
                reader_patterns: config.readers.clone(),
            },
            readers: BTreeSet::new(),
            lookups: Arc::default(),
        });
    }

    /// Makes `worker` a reader of every declared store of its model whose patterns name
    /// its URL, beside the store it reports, if any.
    pub fn join(&self, worker: &str, model_id: &str) {
        self.join_rank(worker, None, model_id);
    }

    /// As `join`, for a worker registered as rank `dp_rank` of a DP-aware worker: a
    /// pattern names it by its own URL, `url@rank`, or by the URL it is a rank of. Only
    /// that rank's suffix is taken off: an `@` elsewhere in a URL is part of it.
    pub fn join_rank(&self, worker: &str, dp_rank: Option<usize>, model_id: &str) {
        let base = dp_rank.and_then(|rank| worker.strip_suffix(&format!("@{rank}")));
        for source in self.sources.lock().iter_mut() {
            let Store::Declared {
                reader_patterns, ..
            } = &source.store
            else {
                continue;
            };
            let named = |pattern: &String| {
                glob(pattern, worker) || base.is_some_and(|base| glob(pattern, base))
            };
            if source.model_id == model_id && reader_patterns.iter().any(named) {
                source.readers.insert(worker.into());
            }
        }
    }

    /// `worker` serves `model_id` now: it reads no store of another model, as one
    /// registered again under another model did before.
    pub fn leave_other_models(&self, worker: &str, model_id: &str) {
        self.sources.lock().retain_mut(|source| {
            let declared = matches!(source.store, Store::Declared { .. });
            let left = source.model_id != model_id && source.readers.remove(worker);
            !left || !source.readers.is_empty() || declared
        });
    }

    pub fn remove(&self, worker: &str) {
        remove_reader(&mut self.sources.lock(), worker);
    }

    /// The tokens of `tokens` each worker's engine reports cached, given the tokens its
    /// device cache holds, after it loads what it will from the store it reports, if any;
    /// None where that store does not answer. Every store is asked once a call, all at
    /// once: a request routed again, as on a retry, asks again. Only the stores the
    /// workers report are asked: nothing looks a prompt up by a declared store's key rule.
    pub async fn cached_tokens(&self, tokens: &[u32], workers: &[(&str, u32)]) -> Vec<Option<u32>> {
        let reads: Vec<(Read, Vec<usize>)> = (self.sources.lock().iter())
            .filter_map(|source| {
                let readers: Vec<usize> = (0..workers.len())
                    .filter(|&i| source.readers.contains(workers[i].0))
                    .collect();
                let read = self.read(source)?;
                (!readers.is_empty()).then_some((read, readers))
            })
            .collect();
        let held = join_all(reads.iter().map(|(read, readers)| {
            let device = readers
                .iter()
                .map(|&i| workers[i].1)
                .min()
                .unwrap_or_default();
            read.held(&self.client, tokens, device)
        }))
        .await;
        let prompt = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let mut cached: Vec<Option<u32>> =
            workers.iter().map(|&(_, device)| Some(device)).collect();
        for ((read, readers), held) in reads.iter().zip(held) {
            for &i in readers {
                cached[i] = held.map(|held| read.cached(held, prompt, workers[i].1));
            }
        }
        cached
    }

    /// What a lookup reads of a store its workers report; None of a declared one.
    fn read(&self, source: &StorageSource) -> Option<Read> {
        let Store::Reported {
            report,
            chain_check_passed,
        } = &source.store
        else {
            return None;
        };
        Some(Read {
            id: source.id.clone(),
            report: report.clone(),
            admins: (source.pools(self.admin_port).into_iter())
                .map(|(_, admin)| admin)
                .collect(),
            readable: *chain_check_passed,
            lookups: source.lookups.clone(),
            deadline: self.deadline,
        })
    }

    /// Every source, its pools' masters asked meanwhile.
    pub async fn status(&self) -> Vec<StorageSourceStatus> {
        let sources = self.sources.lock().clone();
        join_all(sources.into_iter().map(|source| async move {
            let pools = source.pools(self.admin_port);
            let pools = join_all(
                pools
                    .into_iter()
                    .map(|(master, admin)| self.probe(master, admin)),
            );
            let pools = pools.await;
            StorageSourceStatus {
                breaker_open: source.lookups.breaker_open(),
                last_lookup_us: source.lookups.last_lookup_us(),
                source,
                pools,
            }
        }))
        .await
    }

    async fn probe(&self, master: String, admin: String) -> PoolStatus {
        let taint = [keys::TAINT_KEY.to_string()];
        let probed = mooncake::query(&self.client, &admin, &taint, Some(PROBE_TIMEOUT)).await;
        let (tainted, error) = match probed {
            Ok(states) => match states[..] {
                [KeyState::Absent] => (Some(false), None),
                [KeyState::Memory | KeyState::SsdOnly] => (Some(true), None),
                _ => (None, Some("no answer for the taint key".into())),
            },
            Err(error) => (None, Some(error)),
        };
        PoolStatus {
            master,
            admin,
            tainted,
            error,
        }
    }
}

/// `worker` reads no source, and a reported source left without readers is gone.
fn remove_reader(sources: &mut Vec<StorageSource>, worker: &str) {
    sources.retain_mut(|source| {
        let declared = matches!(source.store, Store::Declared { .. });
        !source.readers.remove(worker) || !source.readers.is_empty() || declared
    });
}

/// `atom-mooncake-` and the namespace's first 8 hex digits, numbered past the first.
fn source_id(sources: &[StorageSource], namespace: &str) -> String {
    let digits = namespace.strip_prefix("atomkv1-").unwrap_or(namespace);
    let base = format!("atom-mooncake-{}", digits.get(..8).unwrap_or(digits));
    let taken = |id: &String| sources.iter().any(|source| &source.id == id);
    std::iter::once(base.clone())
        .chain((2..).map(|n| format!("{base}-{n}")))
        .find(|id| !taken(id))
        .unwrap_or(base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_storage::vllm_keys::VllmBlockRuleConfig;

    fn store(namespace: &str, masters: &[&str]) -> OffloadReport {
        OffloadReport {
            backend: MOONCAKE_STORE.into(),
            masters: masters.iter().map(|m| m.to_string()).collect(),
            namespace: namespace.into(),
            chunk_tokens: 64,
            world: 8,
            min_load_tokens: 8192,
            chain_check: keys::chain_check(64),
        }
    }

    /// A reported source's report and whether its self-check passed.
    fn reported(source: &StorageSource) -> (&OffloadReport, bool) {
        match &source.store {
            Store::Reported {
                report,
                chain_check_passed,
            } => (report, *chain_check_passed),
            Store::Declared { .. } => panic!("{} is declared", source.id),
        }
    }

    fn listed(sources: &StorageSources) -> Vec<(String, bool, Vec<String>)> {
        let sources = sources.sources.lock();
        let list = |s: &StorageSource| {
            let passed = matches!(s.store, Store::Declared { .. }) || reported(s).1;
            (s.id.clone(), passed, s.readers.iter().cloned().collect())
        };
        sources.iter().map(list).collect()
    }

    #[test]
    fn a_store_is_read_by_the_workers_that_report_it() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        let ns = "atomkv1-0123456789abcdef01234567";
        sources.add(
            "http://a:8000@0",
            "m",
            &store(ns, &["10.0.0.1:50051", "10.0.0.3:50051"]),
        );
        sources.add(
            "http://a:8000@1",
            "m",
            &store(ns, &["10.0.0.3:50051", "10.0.0.1:50051", "10.0.0.1:50051"]),
        );
        // Another model's workers, the same store's other pools, another rule.
        sources.add(
            "http://b:8000",
            "n",
            &store(ns, &["10.0.0.1:50051", "10.0.0.3:50051"]),
        );
        sources.add("http://c:8000", "m", &store(ns, &["10.0.0.1:50051"]));
        let mut altered = store("atomkv1-fedcba98", &["10.0.0.1:50051"]);
        altered.chain_check = keys::chain_check(16);
        sources.add("http://d:8000", "m", &altered);
        let mut lmcache = store(ns, &[]);
        lmcache.backend = "lmcache".into();
        sources.add("http://e:8000", "m", &lmcache);
        let id = |n: &str| n.to_string();
        let readers = |workers: &[&str]| workers.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        assert_eq!(
            listed(&sources),
            [
                (
                    id("atom-mooncake-01234567"),
                    true,
                    readers(&["http://a:8000@0", "http://a:8000@1"])
                ),
                (
                    id("atom-mooncake-01234567-2"),
                    true,
                    readers(&["http://b:8000"])
                ),
                (
                    id("atom-mooncake-01234567-3"),
                    true,
                    readers(&["http://c:8000"])
                ),
                (
                    id("atom-mooncake-fedcba98"),
                    false,
                    readers(&["http://d:8000"])
                ),
            ]
        );
        assert_eq!(
            reported(&sources.sources.lock()[0]).0.masters,
            ["10.0.0.1:50051", "10.0.0.3:50051"]
        );

        // Registered again, a worker reads only what it reports now; ids stay.
        sources.add("http://a:8000@1", "m", &store(ns, &["10.0.0.1:50051"]));
        sources.add("http://d:8000", "m", &lmcache);
        for worker in ["http://b:8000", "http://c:8000"] {
            sources.remove(worker);
        }
        assert_eq!(
            listed(&sources),
            [
                (
                    id("atom-mooncake-01234567"),
                    true,
                    readers(&["http://a:8000@0"])
                ),
                (
                    id("atom-mooncake-01234567-3"),
                    true,
                    readers(&["http://a:8000@1"])
                ),
            ]
        );
        sources.remove("http://a:8000@0");
        sources.remove("http://a:8000@1");
        assert!(listed(&sources).is_empty());
    }

    #[test]
    fn readers_share_a_source_only_with_the_same_load_policy_and_self_check() {
        let good = store("atomkv1-0123456789abcdef01234567", &["10.0.0.1:50051"]);
        let eager = OffloadReport {
            min_load_tokens: 512,
            ..good.clone()
        };
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.add("http://a:8000", "m", &eager);
        sources.add("http://b:8000", "m", &good);
        sources.remove("http://a:8000");
        let left = sources.sources.lock().clone();
        assert_eq!(left.len(), 1);
        assert_eq!(reported(&left[0]).0.min_load_tokens, 8192);
        assert_eq!(left[0].readers, BTreeSet::from(["http://b:8000".into()]));

        let altered = OffloadReport {
            chain_check: keys::chain_check(16),
            ..good.clone()
        };
        for (first, second) in [(&good, &altered), (&altered, &good)] {
            let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
            sources.add("http://a:8000", "m", first);
            sources.add("http://b:8000", "m", second);
            let passed = |worker: &str| {
                let listed = listed(&sources);
                let read = listed.iter().find(|(_, _, readers)| readers == &[worker]);
                read.map(|(_, passed, _)| *passed)
            };
            assert_eq!(passed("http://a:8000"), Some(first == &good));
            assert_eq!(passed("http://b:8000"), Some(second == &good));
        }
    }

    /// A worker that serves another model now reads no store of the model it served
    /// before. A store the workers report stays for its other readers, and goes with
    /// its last one.
    #[test]
    fn a_worker_that_serves_another_model_leaves_the_store_it_reported() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        let own = store("atomkv1-0123456789abcdef01234567", &["10.0.0.1:50051"]);
        sources.add("http://a:8000", "m", &own);
        sources.add("http://b:8000", "m", &own);
        let readers = || listed(&sources).first().map(|read| read.2.join(" "));
        sources.leave_other_models("http://a:8000", "m");
        assert_eq!(readers().unwrap(), "http://a:8000 http://b:8000");
        sources.leave_other_models("http://a:8000", "n");
        assert_eq!(readers().unwrap(), "http://b:8000");
        sources.leave_other_models("http://b:8000", "n");
        assert_eq!(readers(), None);
    }

    /// vLLM's connector's keys of blocks of 16 under `key_prefix`.
    fn block_rule(key_prefix: &str) -> VllmBlockRule {
        VllmBlockRule::try_from(VllmBlockRuleConfig {
            key_prefix: key_prefix.into(),
            hash_algo: Default::default(),
            seed: "0".into(),
            hash_block_size: 16,
            block_size: 16,
            num_lookahead_tokens: 0,
        })
        .unwrap()
    }

    /// A store declared to the router, with vLLM's connector's keys of blocks of 16.
    fn declared(id: &str, model: &str, readers: &[&str]) -> StorageSourceConfig {
        StorageSourceConfig {
            id: id.into(),
            model: model.into(),
            backend: StorageBackend::MooncakeAdmin(vec!["http://10.0.0.9:9003".into()]),
            key_rule: KeyRule::VllmBlock(block_rule("m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0")),
            readers: readers.iter().map(|r| r.to_string()).collect(),
        }
    }

    /// A declared store is read by the workers of its model its patterns name: a rank of
    /// a DP-aware worker by the worker's URL or by its own, `url@rank`. Only the suffix of
    /// the rank a worker is registered as is taken off its URL.
    #[test]
    fn a_declared_store_is_read_by_the_workers_it_names() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        let patterns = ["http://p*:8000", "http://h:*", "http://q@1", "http://u"];
        let named_store = declared("p-store", "m", &patterns);
        sources.declare(&named_store);
        sources.declare(&named_store);
        // It is there before any worker reads it, once: a second store of its id is left out.
        let readers = || listed(&sources)[0].2.join(" ");
        assert_eq!((listed(&sources).len(), readers()), (1, String::new()));
        for (worker, rank, model, reads) in [
            ("http://p1:8000", None, "m", true),
            ("http://h:20301", None, "m", true),
            // A DP rank of a worker a pattern names, and one a pattern names itself.
            ("http://p2:8000@1", Some(1), "m", true),
            ("http://q@1", Some(1), "m", true),
            ("http://q@0", Some(0), "m", false),
            // Not a worker registered by rank, and another rank's suffix.
            ("http://p2:8000@2", None, "m", false),
            ("http://p2:8000@2", Some(1), "m", false),
            // A URL with a user is not the URL before its `@`.
            ("http://u@p9:8000@0", Some(0), "m", false),
            // Not named, and another model's.
            ("http://d1:8000", None, "m", false),
            ("http://p3:8000", None, "n", false),
        ] {
            sources.join_rank(worker, rank, model);
            let read = listed(&sources)[0].2.contains(&worker.to_string());
            assert_eq!(read, reads, "{worker} {rank:?}");
        }
        let named = "http://h:20301 http://p1:8000 http://p2:8000@1 http://q@1";
        assert_eq!(readers(), named);

        // A reader that also reports a store of its own reads both, once it has joined
        // again: its report makes it a reader of no other store it read before.
        let own = store("atomkv1-0123456789abcdef01234567", &["10.0.0.1:50051"]);
        sources.add("http://p1:8000", "m", &own);
        assert_eq!(readers(), "http://h:20301 http://p2:8000@1 http://q@1");
        sources.join("http://p1:8000", "m");
        assert_eq!((readers(), listed(&sources)[1].2.len()), (named.into(), 1));

        // With its last reader gone it stays, for the next worker it names; the store a
        // worker reported goes.
        for worker in named.split(' ') {
            sources.remove(worker);
        }
        assert_eq!((listed(&sources).len(), readers()), (1, String::new()));
    }

    #[test]
    fn a_pattern_names_the_urls_its_stars_stand_in() {
        for (pattern, url, named) in [
            ("http://p1:8000", "http://p1:80001", false),
            ("http://p*:8000", "http://p12:8000", true),
            ("http://p*:8000", "http://d1:8000", false),
            ("http://10.0.0.5:*", "http://10.0.0.50:20300", false),
            ("http://*:20*:x", "http://a:20:20:x", true),
            ("http://a*a", "http://a", false),
            ("", "http://p1:8000", false),
        ] {
            assert_eq!(glob(pattern, url), named, "{pattern} {url}");
        }
    }

    /// Each reason the check refuses a source for, and a source at its bounds. An admin
    /// URL with credentials is refused, and they are in nothing the router says of it.
    #[test]
    fn a_declared_store_the_router_cannot_read_is_refused() {
        let good = || declared("p-store", "m", &["*"]);
        let with_admins = |admins: Vec<String>| StorageSourceConfig {
            backend: StorageBackend::MooncakeAdmin(admins),
            ..good()
        };
        let one = |admin: &str| with_admins(vec![admin.into()]);
        let admins = |n: u16| with_admins((0..n).map(|i| format!("http://h{i}:9003")).collect());
        let with_readers = |num_readers: usize| StorageSourceConfig {
            readers: (0..num_readers).map(|i| format!("http://p{i}")).collect(),
            ..good()
        };
        let with_prefix = |prefix: &str| StorageSourceConfig {
            key_rule: KeyRule::VllmBlock(block_rule(prefix)),
            ..good()
        };
        let named = |id: &str, model: &str| declared(id, model, &["*"]);
        let secret = "https://opsuser:s3cr3t@10.0.0.9:9003/path@x";
        let led = |lead: &str| one(&format!("{lead}{}", &secret[8..]));
        for (source, why) in [
            (named(&"p".repeat(64), "m"), None),
            (admins(64), None),
            (one("https://[fd00::9]:9003/admin/"), None),
            (with_readers(1024), None),
            (with_prefix("team/a+b%2C@模型 v4@group:0"), None),
            (named("", "m"), Some("id must hold")),
            (named(&"p".repeat(65), "m"), Some("id must hold")),
            (named("p-store", ""), Some("model be set")),
            (admins(0), Some("must list 1 to 64")),
            (admins(65), Some("must list 1 to 64")),
            (one("10.0.0.9:9003"), Some("must be an http(s) URL")),
            (one("http://:9003"), Some("is not a URL")),
            (one("http://10.0.0.9:9003 "), Some("hold a space")),
            (one("http://10.0.0.9:9003\\"), Some("or a backslash")),
            (one(secret), Some("carry a user")),
            (led("http:///"), Some("carry a user")),
            (led("http:/"), Some("an http(s) URL")),
            (led("//"), Some("an http(s) URL")),
            (one("http://10.0.0.9:9003?keys=a"), Some("carry a query")),
            (one("http://10.0.0.9:9003/#top"), Some("carry a query")),
            (with_readers(0), Some("readers must list")),
            (with_readers(1025), Some("readers must list")),
            (with_prefix("m@group:0,"), Some("hold a comma")),
        ] {
            let checked = source.check();
            match why {
                None => assert_eq!(checked, Ok(()), "{source:?}"),
                Some(why) => assert!(checked.clone().unwrap_err().contains(why), "{source:?}"),
            }
            // The router does not read one it is told of all the same. Neither the refusal
            // nor the source printed holds the credentials, and the latter keeps the URL's rest.
            let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
            sources.declare(&source);
            assert_eq!(listed(&sources).len(), usize::from(why.is_none()));
            let said = format!("{checked:?} {source:?} {:?}", source.backend);
            assert!(!said.contains("s3cr3t") && !said.contains("opsuser"));
        }
        let shown = format!("{:?}", one(secret).backend);
        assert!(
            shown.contains(r#"["https://***@10.0.0.9:9003/path@x"]"#),
            "{shown}"
        );
    }

    #[test]
    fn a_report_out_of_bounds_is_not_read() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        let good = store("atomkv1-0123456789abcdef01234567", &["10.0.0.1:50051"]);
        let masters = (0..65).map(|port| format!("10.0.0.1:{port}")).collect();
        for bad in [
            OffloadReport {
                chunk_tokens: u32::MAX,
                ..good.clone()
            },
            OffloadReport {
                world: 0,
                ..good.clone()
            },
            OffloadReport {
                namespace: "a".repeat(129),
                ..good.clone()
            },
            OffloadReport {
                masters,
                ..good.clone()
            },
        ] {
            sources.add("http://a:8000", "m", &good);
            sources.add("http://a:8000", "m", &bad);
            assert!(listed(&sources).is_empty(), "{bad:?}");
        }
    }
}
