//! The Mooncake Stores the workers offload to: one source per store a model's workers
//! report alike, read by every worker that reports it so, and one per store the router
//! is told of (`--kv-storage-source`), read by the model's workers it names, while their
//! engines hash their blocks as its rule does.

use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use futures::future::join_all;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use super::{
    check::{self, Checks, RuleCheck, Written},
    keys,
    lookup::{Lookups, Read, Rule},
    mooncake::{self, KeyState},
    vllm_keys::VllmBlockRule,
};
use crate::kv_events::{model::StoredBlock, ChainWatch};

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
    /// The source's name in `/kv_storage/sources` and in the metrics.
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

/// `admin` with `***` for what its authority has before an `@`, parsed as a URL or not.
fn without_userinfo(admin: &str) -> String {
    let start = admin.find("://").map_or(0, |at| at + 3);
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
/// names no host does not parse. The reason never repeats the URL.
fn check_admin(admin: &str) -> Result<(), &'static str> {
    if !(admin.starts_with("http://") || admin.starts_with("https://")) {
        return Err("must be an http(s) URL");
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
    /// A declared store's rule against its readers' chains; a reported one has none.
    #[serde(skip)]
    checks: Option<Arc<Checks>>,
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
    /// Whether the store is asked for `worker`: it reads the store, and its engine has
    /// not hashed the latest chain it started otherwise than a declared store's rule.
    fn asked_for(&self, worker: &str) -> bool {
        let disagrees = |checks: &Arc<Checks>| checks.disagrees(worker);
        self.readers.contains(worker) && !self.checks.as_ref().is_some_and(disagrees)
    }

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
    /// Of a declared store: its rule against the block hashes of its readers' engines,
    /// and the store asked for what they stored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule_check: Option<RuleCheck>,
    pub pools: Vec<PoolStatus>,
}

/// A pool's master, asked as `/kv_storage/sources` is read.
#[derive(Debug, Clone, Serialize)]
pub struct PoolStatus {
    pub master: String,
    pub admin: String,
    /// Whether the pool holds ATOM's taint key, so that an ATOM engine loads nothing from
    /// it. A vLLM engine's loads do not read the key, nor do a declared store's lookups.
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
    /// The last registration given a reader of a declared store.
    registrations: AtomicU64,
}

impl StorageSources {
    pub fn new(admin_port: u16, deadline: Duration, client: reqwest::Client) -> Self {
        Self {
            admin_port,
            deadline,
            client,
            sources: Mutex::new(Vec::new()),
            registrations: AtomicU64::new(0),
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
            checks: None,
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
            checks: Some(Arc::default()),
        });
    }

    /// Makes `worker` a reader of every declared store of its model whose patterns name
    /// its URL, beside the store it reports, if any.
    pub fn join(&self, worker: &str, model_id: &str) {
        self.join_rank(worker, None, model_id);
    }

    /// As `join`, for a worker registered as rank `dp_rank` of a DP-aware worker: a
    /// pattern names it by its own URL, `url@rank`, or by the URL it is a rank of. Only
    /// that rank's suffix is taken off: an `@` elsewhere in a URL is part of it. Each call
    /// is a registration of its own: the stores it joins hold their rule to the worker
    /// anew, by the chains of the stream attached after it alone.
    pub fn join_rank(&self, worker: &str, dp_rank: Option<usize>, model_id: &str) {
        let base = dp_rank.and_then(|rank| worker.strip_suffix(&format!("@{rank}")));
        let registration = self.registrations.fetch_add(1, Ordering::Relaxed) + 1;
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
                if let Some(checks) = &source.checks {
                    checks.register(worker, registration);
                }
            }
        }
    }

    /// `worker` serves `model_id` now: it reads no store of another model, as one
    /// registered again under another model did before.
    pub fn leave_other_models(&self, worker: &str, model_id: &str) {
        self.sources.lock().retain_mut(|source| {
            let declared = matches!(source.store, Store::Declared { .. });
            let left = source.model_id != model_id && source.readers.remove(worker);
            if let Some(checks) = source.checks.as_ref().filter(|_| left) {
                checks.forget(worker);
            }
            !left || !source.readers.is_empty() || declared
        });
    }

    pub fn remove(&self, worker: &str) {
        remove_reader(&mut self.sources.lock(), worker);
    }

    /// The tokens of `tokens` each worker's engine reports cached, given the tokens its
    /// device cache holds, after it loads what it will from the stores it reads, if any:
    /// of a worker that reads several, the one it reports and those declared that name
    /// it, what the first of them that adds to its device gives it, in the order the
    /// router heard of them (declared stores in the order they are declared), as vLLM's
    /// `MultiConnector` loads from the first of its connectors with a hit. A store that
    /// could add nothing to a worker's device even if it held every block of the prompt
    /// that has a key says nothing of that worker, answered or not. None where a store
    /// that could add does not answer before one that does add. Every store is asked
    /// once a call, all at once: a request routed again, as on a retry, asks again.
    /// A declared store is not asked for a reader whose engine hashes its blocks
    /// otherwise than the store's rule: it counts as reading none.
    pub async fn cached_tokens(&self, tokens: &[u32], workers: &[(&str, u32)]) -> Vec<Option<u32>> {
        let reads: Vec<(Read, Vec<usize>)> = (self.sources.lock().iter())
            .filter_map(|source| {
                let readers: Vec<usize> = (0..workers.len())
                    .filter(|&i| source.asked_for(workers[i].0))
                    .collect();
                (!readers.is_empty()).then(|| (self.read(source), readers))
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
        let mut settled = vec![false; workers.len()];
        for ((read, readers), held) in reads.iter().zip(held) {
            let keyed = read.keyed_tokens(tokens);
            for &i in readers {
                let device = workers[i].1;
                // An earlier store decided it, or this one cannot add to its device.
                if settled[i] || !read.could_add(keyed, prompt, device) {
                    continue;
                }
                let answer = held.map(|held| read.cached(held, prompt, device));
                // Unanswered, it may be the store the engine loads from.
                if answer.is_none_or(|cached| cached > device) {
                    (cached[i], settled[i]) = (answer, true);
                }
            }
        }
        cached
    }

    fn read(&self, source: &StorageSource) -> Read {
        let (rule, readable) = match &source.store {
            Store::Reported {
                report,
                chain_check_passed,
            } => (Rule::Atom(report.clone()), *chain_check_passed),
            Store::Declared { key_rule, .. } => {
                let KeyRule::VllmBlock(rule) = key_rule;
                (Rule::Vllm(rule.clone()), true)
            }
        };
        Read {
            id: source.id.clone(),
            rule,
            admins: (source.pools(self.admin_port).into_iter())
                .map(|(_, admin)| admin)
                .collect(),
            readable,
            lookups: source.lookups.clone(),
            deadline: self.deadline,
        }
    }

    /// Every source, its pools' masters asked meanwhile.
    pub async fn status(&self) -> Vec<StorageSourceStatus> {
        let sources = self.sources.lock().clone();
        join_all(sources.into_iter().map(|source| async move {
            let pools = source.pools(self.admin_port);
            let rule_check = self.rule_check(&source, &pools);
            let pools = join_all(
                pools
                    .iter()
                    .map(|(master, admin)| self.probe(master.clone(), admin.clone())),
            );
            let (rule_check, pools) = futures::join!(rule_check, pools);
            StorageSourceStatus {
                breaker_open: source.lookups.breaker_open(),
                last_lookup_us: source.lookups.last_lookup_us(),
                rule_check,
                source,
                pools,
            }
        }))
        .await
    }

    /// A declared store's checks, each of its pools asked for the first blocks of the
    /// chains its readers stored lately, a request for each batch of keys, each given a
    /// second: one that fails or hangs leaves what the others answered. None of a
    /// reported store.
    async fn rule_check(
        &self,
        source: &StorageSource,
        pools: &[(String, String)],
    ) -> Option<RuleCheck> {
        let (Store::Declared { key_rule, .. }, Some(checks)) = (&source.store, &source.checks)
        else {
            return None;
        };
        let KeyRule::VllmBlock(rule) = key_rule;
        let keys = checks.settled(check::now());
        let batch = Rule::Vllm(rule.clone()).batch_keys();
        let batches = keys.len().div_ceil(batch);
        let asked = pools.iter().flat_map(|(_, admin)| {
            let batches = keys.chunks(batch);
            batches.map(move |keys| mooncake::query(&self.client, admin, keys, Some(PROBE_TIMEOUT)))
        });
        let answers = join_all(asked).await;
        let mut written = Written::default();
        for key in 0..keys.len() {
            // The key's state in each pool, unknown where its request had no answer.
            let state = |pool: usize| match &answers[pool * batches + key / batch] {
                Ok(states) => states.get(key % batch).copied(),
                Err(_) => None,
            };
            let state = |pool: usize| state(pool).unwrap_or(KeyState::Unknown);
            let states: Vec<KeyState> = (0..pools.len()).map(state).collect();
            let unknown = |state: &&KeyState| **state == KeyState::Unknown;
            let answered = states.len() - states.iter().filter(unknown).count();
            let held = states.iter().any(|state| state.is_held());
            written.asked += usize::from(answered > 0);
            written.held += usize::from(held);
            written.missing += usize::from(!held && answered == states.len());
            written.unanswered += usize::from(!held && answered < states.len());
        }
        Some(checks.status((!keys.is_empty()).then_some(written)))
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
        let read = source.readers.remove(worker);
        if let Some(checks) = source.checks.as_ref().filter(|_| read) {
            checks.forget(worker);
        }
        !read || !source.readers.is_empty() || declared
    });
}

impl ChainWatch for StorageSources {
    /// Only a declared store is held to its readers' chains: a worker that reads none, as
    /// every worker where the stores are all reported ones, is not watched.
    fn watches(&self, worker: &str) -> Option<u64> {
        let sources = self.sources.lock();
        let read = sources
            .iter()
            .filter(|source| source.readers.contains(worker));
        read.filter_map(|source| source.checks.as_ref()?.registration(worker))
            .max()
    }

    fn chain_started(
        &self,
        worker: &str,
        registration: u64,
        ts: f64,
        blocks: &[StoredBlock],
    ) -> bool {
        self.chain_started_at(check::now(), (worker, registration), ts, blocks)
    }

    fn chain_continued(&self, worker: &str, registration: u64, blocks: &[StoredBlock]) -> bool {
        self.chain_continued_at(check::now(), (worker, registration), blocks)
    }

    fn stream_reset(&self, worker: &str, registration: u64) {
        for (id, _, checks) in self.checked(worker) {
            checks.reset(&id, worker, registration);
        }
    }
}

impl StorageSources {
    /// The declared stores `worker` reads, each with its rule and its checks.
    fn checked(&self, worker: &str) -> Vec<(String, VllmBlockRule, Arc<Checks>)> {
        (self.sources.lock().iter())
            .filter(|source| source.readers.contains(worker))
            .filter_map(|source| match (&source.store, &source.checks) {
                (Store::Declared { key_rule, .. }, Some(checks)) => {
                    let KeyRule::VllmBlock(rule) = key_rule;
                    Some((source.id.clone(), rule.clone(), checks.clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// The declared stores `reader`, a worker and the registration its stream was
    /// attached for, reads hold their rules to the chain its device started, which
    /// arrives at `now` of the router's clock. True when one of them wants the blocks
    /// that continue it, for the key of the prompt's first stored block.
    pub(super) fn chain_started_at(
        &self,
        now: f64,
        reader: (&str, u64),
        ts: f64,
        blocks: &[StoredBlock],
    ) -> bool {
        // Hashed out of the sources' lock, which every request takes.
        let stores = self.checked(reader.0).into_iter();
        stores.fold(false, |more, (id, rule, checks)| {
            checks.observe(now, &id, &rule, reader, ts, blocks) || more
        })
    }

    /// `blocks` continue the chain `reader` started last, for the declared stores that
    /// wanted them. True when one of them wants those that continue these too.
    pub(super) fn chain_continued_at(
        &self,
        now: f64,
        reader: (&str, u64),
        blocks: &[StoredBlock],
    ) -> bool {
        let stores = self.checked(reader.0).into_iter();
        stores.fold(false, |more, (_, rule, checks)| {
            checks.continued(now, &rule, reader, blocks) || more
        })
    }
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

    #[test]
    fn a_declared_store_is_read_by_the_workers_it_names() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        let store = declared("p-store", "m", &["http://p*:8000", "http://10.0.0.5:*"]);
        sources.declare(&store);
        // It is there before any worker reads it.
        assert_eq!(listed(&sources), [("p-store".to_string(), true, vec![])]);
        for (worker, rank, model) in [
            ("http://p1:8000", None, "m"),
            // A DP rank of a worker a pattern names.
            ("http://p2:8000@1", Some(1), "m"),
            ("http://10.0.0.5:20301", None, "m"),
            // Not named, and another model's.
            ("http://d1:8000", None, "m"),
            ("http://p3:8000", None, "n"),
        ] {
            sources.join_rank(worker, rank, model);
        }
        let readers = |workers: &[&str]| workers.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        let read = readers(&[
            "http://10.0.0.5:20301",
            "http://p1:8000",
            "http://p2:8000@1",
        ]);
        assert_eq!(listed(&sources), [("p-store".to_string(), true, read)]);

        // A reader that also reports a store of its own reads both, and stays a reader of
        // the declared one when its report is read again, once it has joined again.
        let own = store_report();
        sources.add("http://p1:8000", "m", &own);
        sources.join("http://p1:8000", "m");
        let listed_now = listed(&sources);
        assert!(listed_now[0].2.contains(&"http://p1:8000".to_string()));
        assert_eq!(listed_now[1].2, readers(&["http://p1:8000"]));

        // With its last reader gone it stays, for the next worker it names.
        for worker in [
            "http://p1:8000",
            "http://p2:8000@1",
            "http://10.0.0.5:20301",
        ] {
            sources.remove(worker);
        }
        assert_eq!(listed(&sources), [("p-store".to_string(), true, vec![])]);

        // A second store of its id, and one that cannot be read, are left out.
        sources.declare(&store);
        sources.declare(&declared("other", "m", &[]));
        let unasked = StorageSourceConfig {
            key_rule: KeyRule::VllmBlock(block_rule("m,n@group:0")),
            ..declared("unasked", "m", &["*"])
        };
        sources.declare(&unasked);
        let plain = StorageSourceConfig {
            backend: StorageBackend::MooncakeAdmin(vec!["10.0.0.9:9003".into()]),
            ..declared("plain", "m", &["*"])
        };
        sources.declare(&plain);
        assert_eq!(listed(&sources).len(), 1);
    }

    /// Only the suffix of the rank a worker is registered as is taken off its URL: what
    /// else follows an `@` is the URL's own, and a pattern must name it whole.
    #[test]
    fn only_a_workers_own_rank_suffix_is_taken_off_its_url() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.declare(&declared("p-store", "m", &["http://p1:8000", "http://u"]));
        for (worker, rank, reads) in [
            ("http://p1:8000@3", Some(3), true),
            ("http://p1:8000@12", Some(12), true),
            // Not a worker registered by rank, another rank's suffix, and no rank at all.
            ("http://p1:8000@1", None, false),
            ("http://p1:8000@2", Some(1), false),
            ("http://p1:8000@02", Some(2), false),
            ("http://p1:8000@x", Some(0), false),
            ("http://p1:8000@", Some(0), false),
            // A URL with a user is not the URL before its `@`.
            ("http://u@p9:8000", None, false),
            ("http://u@p9:8000", Some(0), false),
            ("http://u@p9:8000@0", Some(0), false),
        ] {
            sources.join_rank(worker, rank, "m");
            let read = listed(&sources)[0].2.contains(&worker.to_string());
            assert_eq!(read, reads, "{worker} {rank:?}");
            sources.remove(worker);
        }
    }

    /// A worker registered again under another model reads no store of the model it
    /// served before, declared or reported, before anything is known of what it reads now.
    #[test]
    fn a_worker_of_another_model_now_leaves_the_stores_it_read() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.declare(&declared("m-store", "m", &["http://p*"]));
        sources.declare(&declared("n-store", "n", &["http://p*"]));
        for worker in ["http://p1:8000", "http://p2:8000"] {
            sources.add(worker, "m", &store_report());
            sources.join(worker, "m");
        }
        let readers = |workers: &[&str]| workers.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        let both = readers(&["http://p1:8000", "http://p2:8000"]);
        let read = |m: &[&str], own: &[&str]| {
            [
                ("m-store".to_string(), true, readers(m)),
                ("n-store".to_string(), true, vec![]),
                ("atom-mooncake-01234567".to_string(), true, readers(own)),
            ]
        };
        // Still of its model, it reads what it read.
        sources.leave_other_models("http://p1:8000", "m");
        assert_eq!(listed(&sources)[0].2, both);
        assert_eq!(listed(&sources)[2].2, both);
        sources.leave_other_models("http://p1:8000", "n");
        assert_eq!(
            listed(&sources),
            read(&["http://p2:8000"], &["http://p2:8000"])
        );
        // The reported store goes with its last reader, the declared ones stay.
        sources.leave_other_models("http://p2:8000", "n");
        assert_eq!(listed(&sources), read(&[], &[])[..2]);
        sources.join("http://p2:8000", "n");
        sources.leave_other_models("http://p2:8000", "n");
        assert_eq!(listed(&sources)[1].2, readers(&["http://p2:8000"]));
    }

    /// Only the readers of a declared store are watched for the chains they start. A
    /// worker that reads the store it reports alone is not, and a reported store keeps no
    /// check: where every store is a reported one, no stream is read for chain starts.
    #[test]
    fn only_the_readers_of_a_declared_store_are_watched() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.add("http://a:8000", "m", &store_report());
        let watched = |worker: &str| sources.watches(worker).is_some();
        assert!(!watched("http://a:8000"));
        assert!(sources.sources.lock()[0].checks.is_none());
        sources.declare(&declared("p-store", "m", &["http://p*"]));
        assert!(sources.sources.lock()[1].checks.is_some());
        assert!(!watched("http://a:8000") && !watched("http://p1:8000"));
        // A reader of both kinds of store, and one of the declared store alone.
        sources.add("http://p1:8000", "m", &store_report());
        sources.join("http://p1:8000", "m");
        sources.join("http://p2:8000", "m");
        assert!(watched("http://p1:8000") && watched("http://p2:8000"));
        assert!(!watched("http://a:8000"));
        // No longer once it reads the declared store no more.
        sources.leave_other_models("http://p2:8000", "n");
        sources.remove("http://p1:8000");
        assert!(!watched("http://p1:8000") && !watched("http://p2:8000"));
    }

    /// A reader's verdict is its registration's. One that leaves the store, removed or
    /// registered under another model, is no longer shown as disagreeing, and comes back
    /// as a reader that has told nothing; so does one registered again in place. A chain
    /// of the stream attached before tells nothing of the worker registered since, and
    /// a stream that starts over, as an engine restarted at the same URL, tells anew.
    #[test]
    fn a_readers_verdict_does_not_outlive_its_registration() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.declare(&declared("p-store", "m", &["http://p*"]));
        let p1 = "http://p1:8000";
        // A chain an engine with another seed starts.
        let tokens: Vec<u32> = (0..64).collect();
        let block = |i: usize| StoredBlock {
            hash: crate::kv_events::model::EngineHash(i as u64),
            tokens: tokens[i * 16..][..16].into(),
        };
        let other: Vec<StoredBlock> = (0..4).map(block).collect();
        let disagreeing = || {
            let sources = sources.sources.lock();
            let checks = sources[0].checks.as_ref().unwrap().status(None);
            (checks.disagreed, checks.disagreeing_readers)
        };
        let excluded = |disagreed: u64| (disagreed, vec![p1.to_string()]);
        let told = |registration: u64| {
            assert!(!sources.chain_started(p1, registration, 1.0, &other));
        };

        sources.join(p1, "m");
        let first = sources.watches(p1).unwrap();
        told(first);
        assert_eq!(disagreeing(), excluded(1));
        // Removed and registered again; the old stream's chains count for nothing.
        sources.remove(p1);
        assert_eq!(disagreeing(), (1, vec![]));
        told(first);
        sources.join(p1, "m");
        let second = sources.watches(p1).unwrap();
        assert_ne!(first, second);
        told(first);
        assert_eq!(disagreeing(), (1, vec![]));
        told(second);
        assert_eq!(disagreeing(), excluded(2));
        // Registered again in place.
        sources.join(p1, "m");
        let third = sources.watches(p1).unwrap();
        assert_eq!(disagreeing(), (2, vec![]));
        told(second);
        assert_eq!(disagreeing(), (2, vec![]));
        told(third);
        assert_eq!(disagreeing(), excluded(3));
        // Its stream starts over: an earlier registration's changes nothing.
        sources.stream_reset(p1, second);
        assert_eq!(disagreeing(), excluded(3));
        sources.stream_reset(p1, third);
        assert_eq!(disagreeing(), (3, vec![]));
        told(third);
        // Registered under another model.
        sources.leave_other_models(p1, "n");
        assert_eq!(disagreeing(), (4, vec![]));
        assert_eq!(sources.watches(p1), None);
        sources.join(p1, "m");
        assert_eq!(disagreeing(), (4, vec![]));
    }

    fn store_report() -> OffloadReport {
        store("atomkv1-0123456789abcdef01234567", &["10.0.0.1:50051"])
    }

    #[test]
    fn a_pattern_names_the_urls_its_stars_stand_in() {
        for (pattern, url, named) in [
            ("http://p1:8000", "http://p1:8000", true),
            ("http://p1:8000", "http://p1:80001", false),
            ("*", "http://p1:8000@3", true),
            ("http://p*:8000", "http://p12:8000", true),
            ("http://p*:8000", "http://d1:8000", false),
            ("http://10.0.0.5:*", "http://10.0.0.5:20300", true),
            ("http://10.0.0.5:*", "http://10.0.0.50:20300", false),
            ("*:203*", "http://10.0.0.5:20300", true),
            ("http://*:20*:x", "http://a:20:20:x", true),
            ("http://a*a", "http://a", false),
            ("", "", true),
            ("", "http://p1:8000", false),
        ] {
            assert_eq!(glob(pattern, url), named, "{pattern} {url}");
        }
    }

    /// A reported store is shown as before, and a declared one with its rule.
    #[test]
    fn each_source_is_shown_as_it_is_read() {
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.add("http://a:8000", "m", &store_report());
        sources.declare(&declared("p-store", "m", &["http://p*"]));
        sources.join("http://p1:8000", "m");
        let shown = serde_json::to_value(sources.sources.lock().clone()).unwrap();
        let want = serde_json::json!([
            {"id": "atom-mooncake-01234567", "model_id": "m", "backend": "mooncake_store",
             "masters": ["10.0.0.1:50051"], "namespace": "atomkv1-0123456789abcdef01234567",
             "chunk_tokens": 64, "world": 8, "min_load_tokens": 8192,
             "chain_check": keys::chain_check(64), "chain_check_passed": true,
             "readers": ["http://a:8000"]},
            {"id": "p-store", "model_id": "m",
             "backend": {"mooncake_admin": ["http://10.0.0.9:9003"]},
             "key_rule": {"vllm_block": {
                 "key_prefix": "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0", "hash_algo": "sha256",
                 "seed": "0", "hash_block_size": 16, "block_size": 16,
                 "num_lookahead_tokens": 0}},
             "reader_patterns": ["http://p*"], "readers": ["http://p1:8000"]},
        ]);
        assert_eq!(shown, want);
        // As the flag and the config file give it.
        let text = r#"{"id": "p-store", "model": "m",
            "backend": {"mooncake_admin": ["http://10.0.0.9:9003"]},
            "key_rule": {"vllm_block": {"key_prefix": "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
                "seed": "0", "hash_block_size": 16, "block_size": 16}},
            "readers": ["http://p*"]}"#;
        let given: StorageSourceConfig = serde_json::from_str(text).unwrap();
        assert_eq!(given, declared("p-store", "m", &["http://p*"]));
        assert_eq!(given.check(), Ok(()));
        // A rule that cannot be keyed is refused as it is read, with the rule's own reason.
        let unkeyed = text.replace(r#""hash_block_size": 16"#, r#""hash_block_size": 5"#);
        let refused = serde_json::from_str::<StorageSourceConfig>(&unkeyed).unwrap_err();
        let why = "block_size must be a multiple of hash_block_size";
        assert!(refused.to_string().starts_with(why), "{refused}");
        let unknown = r#"{"id": "p", "model": "m", "backend": {"umbp_master": "10.0.0.9:50051"},
            "key_rule": {"vllm_block": {"key_prefix": "m", "hash_block_size": 16, "block_size": 16}},
            "readers": ["*"]}"#;
        assert!(serde_json::from_str::<StorageSourceConfig>(unknown).is_err());
    }

    /// A declared admin URL is parsed whole. One with credentials is refused, and they are
    /// in nothing the router says of the source: the refusal, the source printed, the
    /// config printed, `/kv_storage/sources`.
    #[tokio::test]
    async fn an_admin_url_with_credentials_is_refused_and_never_shown() {
        let with_admin = |admin: &str| StorageSourceConfig {
            backend: StorageBackend::MooncakeAdmin(vec![
                "http://10.0.0.9:9003".into(),
                admin.into(),
            ]),
            ..declared("p-store", "m", &["*"])
        };
        for (admin, why) in [
            ("http://10.0.0.9:9003/", None),
            ("https://store.example:9003/admin", None),
            ("http://[fd00::9]:9003", None),
            ("http://", Some("is not a URL")),
            ("http://:9003", Some("is not a URL")),
            ("http://10.0.0.9:port", Some("is not a URL")),
            ("http://10.0.0.9:99999", Some("is not a URL")),
            ("http://10.0.0 .9:9003", Some("is not a URL")),
            ("ftp://10.0.0.9:9003", Some("must be an http(s) URL")),
            ("10.0.0.9:9003", Some("must be an http(s) URL")),
            (
                "http://10.0.0.9:9003?keys=a",
                Some("must not carry a query"),
            ),
            ("http://10.0.0.9:9003/#top", Some("must not carry a query")),
            ("http://admin@10.0.0.9:9003", Some("must not carry a user")),
            (
                "http://:s3cr3t@10.0.0.9:9003",
                Some("must not carry a user"),
            ),
            (
                "https://admin:s3cr3t@10.0.0.9:9003",
                Some("must not carry a user"),
            ),
        ] {
            let checked = with_admin(admin).check();
            match why {
                None => assert_eq!(checked, Ok(()), "{admin}"),
                Some(why) => {
                    let refusal = checked.unwrap_err();
                    assert!(
                        refusal.starts_with("backend.mooncake_admin[1] "),
                        "{refusal}"
                    );
                    assert!(refusal.contains(why), "{admin}: {refusal}");
                }
            }
        }

        let secret = with_admin("https://opsuser:s3cr3t@10.0.0.9:9003/path@x");
        let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
        sources.declare(&secret);
        sources.declare(&declared("q-store", "m", &["*"]));
        sources.join("http://p1:8000", "m");
        let status = sources.status().await;
        let ids: Vec<&str> = status.iter().map(|s| s.source.id.as_str()).collect();
        assert_eq!(ids, ["q-store"]);
        let said = [
            secret.check().unwrap_err(),
            format!("{secret:?}"),
            format!("{:?}", secret.backend),
            format!("{status:?}"),
            serde_json::to_string(&status).unwrap(),
            format!("{:?}", sources),
        ];
        for said in &said {
            assert!(
                !said.contains("s3cr3t") && !said.contains("opsuser"),
                "{said}"
            );
        }
        // The config printed keeps the rest of the URL.
        assert!(
            said[1].contains(
                r#"MooncakeAdmin(["http://10.0.0.9:9003", "https://***@10.0.0.9:9003/path@x"])"#
            ),
            "{}",
            said[1]
        );
        for (admin, shown) in [
            ("http://10.0.0.9:9003", "http://10.0.0.9:9003"),
            ("http://u:p@h:1/a@b", "http://***@h:1/a@b"),
            ("u:p@h:1", "***@h:1"),
            ("http://u@h?x=@", "http://***@h?x=@"),
            ("http://a@b@h", "http://***@h"),
        ] {
            assert_eq!(without_userinfo(admin), shown);
        }
    }

    /// The bounds a declared store is held to: its id, its model, the admin services it
    /// lists and its readers.
    #[test]
    fn a_declared_store_out_of_bounds_is_refused() {
        let good = || declared("p-store", "m", &["*"]);
        let admins = |num_admins: u16| {
            let admin = |port: u16| format!("http://10.0.0.9:{}", 9003 + port);
            StorageBackend::MooncakeAdmin((0..num_admins).map(admin).collect())
        };
        let readers = |num_readers: usize| -> Vec<String> {
            let reader = |i: usize| format!("http://p{i}:8000");
            (0..num_readers).map(reader).collect()
        };
        let with_id = |id: String| StorageSourceConfig { id, ..good() };
        let with_model = |model: &str| StorageSourceConfig {
            model: model.into(),
            ..good()
        };
        let with_admins = |num_admins| StorageSourceConfig {
            backend: admins(num_admins),
            ..good()
        };
        let with_readers = |num_readers| StorageSourceConfig {
            readers: readers(num_readers),
            ..good()
        };
        for source in [with_id("p".repeat(64)), with_admins(64), with_readers(1024)] {
            assert_eq!(source.check(), Ok(()), "{source:?}");
        }
        for (source, why) in [
            (with_id(String::new()), "id must hold 1 to 64 bytes"),
            (with_id("p".repeat(65)), "id must hold 1 to 64 bytes"),
            (with_model(""), "model be set"),
            (with_admins(0), "must list 1 to 64 http(s) URLs"),
            (with_admins(65), "must list 1 to 64 http(s) URLs"),
            (with_readers(0), "readers must list 1 to 1024"),
            (with_readers(1025), "readers must list 1 to 1024"),
        ] {
            let refusal = source.check().unwrap_err();
            assert!(refusal.contains(why), "{source:?}: {refusal}");
            // The router does not read one it is told of all the same.
            let sources = StorageSources::new(9003, Duration::from_millis(3), Default::default());
            sources.declare(&source);
            sources.join("http://p1:8000", "m");
            assert!(listed(&sources).is_empty(), "{source:?}");
        }
    }

    /// A key goes to the store in `keys=k1,k2`: a prefix that cannot be asked so is refused.
    #[test]
    fn a_key_prefix_the_lookup_cannot_ask_for_is_refused() {
        let prefixed = |prefix: &str| {
            let source = StorageSourceConfig {
                key_rule: KeyRule::VllmBlock(block_rule(prefix)),
                ..declared("p-store", "m", &["*"])
            };
            source.check()
        };
        for good in [
            "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "team/a+b%2C@DeepSeek-V4.1_Flash@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "模型 v4@group:0",
        ] {
            assert_eq!(prefixed(good), Ok(()), "{good}");
        }
        for bad in ["a,b@group:0", ",", "m@group:0,"] {
            let refusal = prefixed(bad).unwrap_err();
            assert!(
                refusal.contains("key_prefix must not hold a comma"),
                "{bad:?}: {refusal}"
            );
        }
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
