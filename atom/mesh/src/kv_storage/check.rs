//! A declared store checked against the workers that read it. A store a worker reports
//! comes with the engine's own `chain_check`; a declared one's rule is the router's word
//! alone. So each chain a reader's device starts, a prompt's first blocks as its KV events
//! carry them with the engine's block hashes, is hashed by the rule: a reader whose engine
//! hashed them otherwise is not asked the store for, as its engine asks the store for other
//! keys than the rule's. Hashes that agree say nothing of the key prefix, nor of the
//! engines' writes arriving: `/kv_storage/sources` asks the store for the first block of
//! each chain it keeps of those the rule agreed with, while the store can be expected to
//! hold it.

use std::{
    collections::{BTreeMap, VecDeque},
    time::{SystemTime, UNIX_EPOCH},
};

use parking_lot::Mutex;
use serde::Serialize;
use tracing::{info, warn};

use super::vllm_keys::{event_hash, VllmBlockRule, VllmBlockRuleConfig};
use crate::kv_events::model::StoredBlock;

/// Blocks from a chain's start the rule is held to: each hash chains the one before it, so
/// a rule that gives these gives the rest.
const CHECK_BLOCKS: usize = 4;
/// The chains whose first block's key is kept, to ask the store for.
const KEPT_CHAINS: usize = 16;
/// The seconds between the chains a full list takes in place of its oldest: under chain
/// starts that never pause, the keys kept then span more than a block's time to settle,
/// and some are always old enough to ask for.
const KEPT_APART_SECS: f64 = 1.0;
/// The seconds a block is given to reach the store after its chain arrives: the connector
/// writes a block once the step that computed it is done.
const SETTLE_SECS: f64 = 5.0;
/// The seconds past which a store may have let go of a chain's blocks, evicted or lost
/// in a restart: a chain whose batch is older as it arrives, as a replay's, is not kept,
/// and a kept one is asked for no longer.
const FRESH_SECS: f64 = 600.0;

/// What a chain's first blocks say of a rule.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// The rule gives the engine's hashes; with the key of the prompt's first stored
    /// block, where the blocks hold its tokens.
    Agrees(Option<String>),
    Disagrees,
}

/// `rule` held to `blocks`, a prompt's first as an engine's KV events carry them: the
/// engine names each by the chain's hash at its end, whatever the size of a stored block.
/// An engine's block is a whole number of its hash blocks, so a rule whose hash block
/// does not divide the blocks is not the engine's. None when they cannot tell: blocks
/// without their tokens, or too few for the first one's lookahead tokens, as the start of
/// a chain no longer than those.
fn verdict(rule: &VllmBlockRule, blocks: &[StoredBlock]) -> Option<Verdict> {
    let engine_block_size = blocks.first()?.tokens.len();
    let declared = rule.config();
    if engine_block_size == 0 {
        return None;
    }
    if engine_block_size % declared.hash_block_size as usize != 0 {
        return Some(Verdict::Disagrees);
    }
    // Past those checked, the blocks that hold the last one's lookahead tokens: a rule's
    // lookahead is 64 tokens at most (`vllm_keys`), so at most 64 blocks more, and under
    // 64 tokens past those of five blocks, copied for the time of the check.
    let num_lookahead_blocks = (declared.num_lookahead_tokens as usize).div_ceil(engine_block_size);
    let taken = &blocks[..blocks.len().min(CHECK_BLOCKS + num_lookahead_blocks)];
    if taken
        .iter()
        .any(|block| block.tokens.len() != engine_block_size)
    {
        return None;
    }
    let tokens: Vec<u32> = (taken.iter())
        .flat_map(|block| block.tokens.iter().copied())
        .collect();
    // The rule with the engine's blocks for its stored ones: no rule, and so no verdict,
    // where they are longer than a rule's block may be.
    let sized = VllmBlockRule::try_from(VllmBlockRuleConfig {
        block_size: u32::try_from(engine_block_size).ok()?,
        ..declared.clone()
    })
    .ok()?;
    let hashes = sized.block_hashes(&tokens, CHECK_BLOCKS);
    if hashes.is_empty() {
        return None;
    }
    let agrees = (hashes.iter().zip(taken)).all(|(hash, block)| event_hash(hash) == block.hash.0);
    Some(match agrees {
        true => Verdict::Agrees(first_key(rule, blocks, engine_block_size)),
        false => Verdict::Disagrees,
    })
}

/// The key of the prompt's first stored block, where `blocks`, of `engine_block_size`
/// tokens each, hold its tokens and its lookahead tokens: as many of them as that takes,
/// which may be more than the rule is held to.
fn first_key(
    rule: &VllmBlockRule,
    blocks: &[StoredBlock],
    engine_block_size: usize,
) -> Option<String> {
    let needed = rule.first_key_tokens().div_ceil(engine_block_size);
    let held = blocks.get(..needed)?;
    if held
        .iter()
        .any(|block| block.tokens.len() != engine_block_size)
    {
        return None;
    }
    let tokens: Vec<u32> = (held.iter())
        .flat_map(|block| block.tokens.iter().copied())
        .collect();
    rule.block_keys(&tokens, 1).pop()
}

/// The tokens of the prompt's first stored block and its lookahead tokens that `blocks`
/// hold, where they are too few for its key: the blocks that continue the chain hold
/// the rest. None where they hold them all, or not their tokens.
fn first_tokens(rule: &VllmBlockRule, blocks: &[StoredBlock]) -> Option<First> {
    let engine_block_size = blocks.first()?.tokens.len();
    let whole = blocks.len() * engine_block_size >= rule.first_key_tokens();
    let even = (blocks.iter()).all(|block| block.tokens.len() == engine_block_size);
    if engine_block_size == 0 || whole || !even {
        return None;
    }
    let tokens = (blocks.iter())
        .flat_map(|block| block.tokens.iter().copied())
        .collect();
    Some(First {
        tokens,
        engine_block_size,
    })
}

/// A declared store's rule against its readers' chains, as `/kv_storage/sources` shows it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RuleCheck {
    /// The chain starts of its readers whose block hashes the rule gave, and did not
    /// give: one each time a batch that starts a chain is applied, a replayed one again.
    pub agreed: u64,
    pub disagreed: u64,
    /// The readers whose engine hashed its latest chain otherwise than the rule: the
    /// store is not asked for them.
    pub disagreeing_readers: Vec<String>,
    /// Of the first blocks of the chains the rule agreed with lately, those the store
    /// holds as it is asked now, each of its pools given a second for each request.
    /// Null with none to ask for.
    pub written: Option<Written>,
}

/// The blocks a store was asked for now, by what its pools answered: each is `held`,
/// `missing` or `unanswered`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Written {
    /// Those a pool answered for, holding them or not.
    pub asked: usize,
    /// Those a pool holds.
    pub held: usize,
    /// Those every pool answered for and none holds: the store does not have them.
    pub missing: usize,
    /// Those no pool that answered holds, and a pool did not answer for: not known. All
    /// of them where no pool answered.
    pub unanswered: usize,
}

/// The checks of one declared store.
#[derive(Debug, Default)]
pub(super) struct Checks(Mutex<State>);

#[derive(Debug, Default)]
struct State {
    agreed: u64,
    disagreed: u64,
    /// The store's readers, each as it was registered last.
    readers: BTreeMap<String, Reader>,
    /// The key of the first stored block of each chain kept of those the rule agreed
    /// with, and when the chain first arrived, the oldest first.
    kept: VecDeque<(f64, String)>,
}

/// A reader of the store, from one registration to its removal or the next.
#[derive(Debug)]
struct Reader {
    /// Which of the worker's registrations this is: a chain is held to the rule for the
    /// reader its stream was attached for, and tells nothing of one registered since.
    registration: u64,
    /// Its engine hashed the latest chain it started otherwise than the rule.
    disagrees: bool,
    /// The start of the latest chain it started, where the rule agreed with it and its
    /// batch held too few blocks for the first stored block's key: kept until the blocks
    /// that continue the chain hold the rest, or the reader starts another chain.
    first: Option<First>,
}

/// The first tokens of a chain, in blocks of `engine_block_size`: fewer than the first
/// stored block's and its lookahead tokens (`VllmBlockRule::first_key_tokens`), so 65,600
/// at most.
#[derive(Debug)]
struct First {
    tokens: Vec<u32>,
    engine_block_size: usize,
}

impl State {
    /// `worker` as a reader, if it still is the one registered as `registration`.
    fn reader(&mut self, worker: &str, registration: u64) -> Option<&mut Reader> {
        let reader = self.readers.get_mut(worker)?;
        (reader.registration == registration).then_some(reader)
    }

    /// Keeps `key`, the first stored block's of a chain that arrives at `now`, to ask the
    /// store for. A chain several readers start, as one loads what another stored, or one
    /// started over and over, is kept once, from when it first arrived: its key would
    /// never settle otherwise. A full list takes a new chain in place of its oldest only
    /// once its newest is `KEPT_APART_SECS` old.
    fn keep(&mut self, now: f64, key: String) {
        self.kept.retain(|(arrived, _)| now - arrived <= FRESH_SECS);
        if self.kept.iter().any(|(_, kept)| *kept == key) {
            return;
        }
        if self.kept.len() == KEPT_CHAINS {
            let newest = self.kept.back().map_or(now, |(arrived, _)| *arrived);
            if now - newest < KEPT_APART_SECS {
                return;
            }
            self.kept.pop_front();
        }
        self.kept.push_back((now, key));
    }
}

impl Checks {
    /// `worker` reads the store from now on, as registration `registration`: whatever a
    /// worker at its URL told before, its engine has told nothing yet.
    pub fn register(&self, worker: &str, registration: u64) {
        let reader = Reader {
            registration,
            disagrees: false,
            first: None,
        };
        self.0.lock().readers.insert(worker.into(), reader);
    }

    /// The registration `worker` reads the store as, if it reads it.
    pub fn registration(&self, worker: &str) -> Option<u64> {
        let state = self.0.lock();
        state.readers.get(worker).map(|reader| reader.registration)
    }

    /// Holds `rule` to the chain `worker`'s device started, which arrives at `now` of the
    /// router's clock in a batch its engine made at `ts` of its own, `source` naming the
    /// store in the log and the metrics. The chain is of the stream attached for the
    /// worker's registration `registration`: it tells nothing, and counts for nothing,
    /// once the worker reads the store no more or was registered again, also while the
    /// chain is hashed. True when the rule agrees and the blocks are too few for the key
    /// of the prompt's first stored block: the blocks that continue the chain are wanted
    /// (`continued`).
    pub fn observe(
        &self,
        now: f64,
        source: &str,
        rule: &VllmBlockRule,
        (worker, registration): (&str, u64),
        ts: f64,
        blocks: &[StoredBlock],
    ) -> bool {
        // The chain the reader started before is continued no more.
        match self.0.lock().reader(worker, registration) {
            Some(reader) => reader.first = None,
            None => return false,
        }
        // Hashed out of the lock, which every lookup for a reader takes.
        let Some(verdict) = verdict(rule, blocks) else {
            return false;
        };
        let mut state = self.0.lock();
        let Some(reader) = state.reader(worker, registration) else {
            return false;
        };
        let agrees = matches!(verdict, Verdict::Agrees(_));
        let disagreed = std::mem::replace(&mut reader.disagrees, !agrees);
        let result = if agrees { "agreed" } else { "disagreed" };
        let counted = source.to_string();
        metrics::counter!("mesh_kv_storage_rule_checks_total", "source" => counted, "result" => result)
            .increment(1);
        match verdict {
            Verdict::Agrees(key) => {
                state.agreed += 1;
                if disagreed {
                    info!(
                        source,
                        worker, "The engine hashes its blocks as the declared store's rule again"
                    );
                } else if state.agreed == 1 {
                    info!(
                        source,
                        worker, "The declared store's rule gives the engine's block hashes"
                    );
                }
                if now - ts > FRESH_SECS {
                    return false;
                }
                match key {
                    Some(key) => state.keep(now, key),
                    None => {
                        let first = first_tokens(rule, blocks);
                        let reader = state.reader(worker, registration);
                        return reader.is_some_and(|reader| {
                            reader.first = first;
                            reader.first.is_some()
                        });
                    }
                }
            }
            Verdict::Disagrees => {
                state.disagreed += 1;
                if !disagreed {
                    warn!(
                        source,
                        worker,
                        "The engine hashes its blocks otherwise than the declared store's rule \
                         (hash_algo, seed, hash_block_size, num_lookahead_tokens): the store is \
                         not asked for the worker"
                    );
                }
            }
        }
        false
    }

    /// `blocks` continue the chain `worker` started last, whose first blocks were too few
    /// for the key of the prompt's first stored block (`observe` said so, or this for the
    /// blocks before these): once they hold its tokens and its lookahead tokens the key
    /// is kept, as of a chain that arrives at `now`. True while more blocks are wanted.
    pub fn continued(
        &self,
        now: f64,
        rule: &VllmBlockRule,
        (worker, registration): (&str, u64),
        blocks: &[StoredBlock],
    ) -> bool {
        let needed = rule.first_key_tokens();
        let tokens = {
            let mut state = self.0.lock();
            let Some(reader) = state.reader(worker, registration) else {
                return false;
            };
            let Some(mut first) = reader.first.take() else {
                return false;
            };
            for block in blocks {
                if block.tokens.len() != first.engine_block_size {
                    return false;
                }
                if first.tokens.len() < needed {
                    first.tokens.extend_from_slice(&block.tokens);
                }
            }
            if first.tokens.len() < needed {
                reader.first = Some(first);
                return true;
            }
            first.tokens
        };
        // Hashed out of the lock.
        if let Some(key) = rule.block_keys(&tokens, 1).pop() {
            let mut state = self.0.lock();
            if state.reader(worker, registration).is_some() {
                state.keep(now, key);
            }
        }
        false
    }

    /// The stream of `worker`'s registration `registration` starts over, after lost
    /// batches or a lost connection: its engine may be another, started at the same URL,
    /// which has told nothing yet.
    pub fn reset(&self, source: &str, worker: &str, registration: u64) {
        let mut state = self.0.lock();
        let Some(reader) = state.reader(worker, registration) else {
            return;
        };
        reader.first = None;
        if std::mem::take(&mut reader.disagrees) {
            info!(
                source,
                worker,
                "The worker's KV event stream started over: the store is asked for it again, \
                 until its engine starts a chain"
            );
        }
    }

    /// Whether `worker`'s engine hashed the latest chain it started otherwise than the rule.
    pub fn disagrees(&self, worker: &str) -> bool {
        let state = self.0.lock();
        (state.readers.get(worker)).is_some_and(|reader| reader.disagrees)
    }

    /// `worker` reads the store no more: a chain of its still on its way tells nothing.
    pub fn forget(&self, worker: &str) {
        self.0.lock().readers.remove(worker);
    }

    /// The keys kept whose blocks have had the time to reach the store by `now`, and
    /// not yet the time to leave it.
    pub fn settled(&self, now: f64) -> Vec<String> {
        let state = self.0.lock();
        let settled =
            |(arrived, _): &&(f64, String)| (SETTLE_SECS..=FRESH_SECS).contains(&(now - arrived));
        (state.kept.iter().filter(settled))
            .map(|(_, key)| key.clone())
            .collect()
    }

    /// The checks as they stand, with what the store answered of the settled keys.
    pub fn status(&self, written: Option<Written>) -> RuleCheck {
        let state = self.0.lock();
        RuleCheck {
            agreed: state.agreed,
            disagreed: state.disagreed,
            disagreeing_readers: (state.readers.iter())
                .filter(|(_, reader)| reader.disagrees)
                .map(|(worker, _)| worker.clone())
                .collect(),
            written,
        }
    }
}

/// The router's clock in seconds, as an engine's batches carry theirs.
pub(super) fn now() -> f64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0.0, |now| now.as_secs_f64())
}

#[cfg(test)]
pub(super) mod tests {
    use serde_json::Value;

    use super::*;
    use crate::kv_events::{
        model::{EngineHash, KvEvent},
        wire::{open, Followed},
    };
    use crate::kv_storage::vllm_keys::HashAlgo;

    /// Keys an engine wrote, with the hashes its KV events carried of the same blocks
    /// (`gen_vllm_store_keys_dsv41.py`).
    const ENGINE_KEYS: &str =
        include_str!("../../tests/fixtures/kv_storage/vllm_store_keys_dsv41.jsonl");
    /// A rank's KV event batches as they came off its publisher (`kv_events::wire`'s tests).
    const ENGINE_EVENTS: &str =
        include_str!("../../tests/fixtures/kv_events/vllm_dsv41_capture.jsonl");

    fn rule(hash_block_size: u32, block_size: u32, num_lookahead_tokens: u32) -> VllmBlockRule {
        VllmBlockRule::try_from(VllmBlockRuleConfig {
            key_prefix: "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0".into(),
            hash_algo: Default::default(),
            seed: "0".into(),
            hash_block_size,
            block_size,
            num_lookahead_tokens,
        })
        .unwrap()
    }

    /// `rule` with `change` made to what it declares.
    pub(in crate::kv_storage) fn changed(
        rule: &VllmBlockRule,
        change: impl FnOnce(&mut VllmBlockRuleConfig),
    ) -> VllmBlockRule {
        let mut config = rule.config().clone();
        change(&mut config);
        VllmBlockRule::try_from(config).unwrap()
    }

    /// The first blocks of `tokens`, of `engine_block_size` each, as an engine that hashes
    /// by `rule` publishes them: each named by the low 64 bits of the chain's hash at its
    /// end.
    pub(in crate::kv_storage) fn published(
        rule: &VllmBlockRule,
        tokens: &[u32],
        engine_block_size: usize,
    ) -> Vec<StoredBlock> {
        let sized = changed(rule, |rule| rule.block_size = engine_block_size as u32);
        let hashes = sized.block_hashes(tokens, usize::MAX);
        (hashes.iter().zip(tokens.chunks_exact(engine_block_size)))
            .map(|(hash, tokens)| StoredBlock {
                hash: EngineHash(event_hash(hash)),
                tokens: tokens.into(),
            })
            .collect()
    }

    #[test]
    fn a_rule_is_held_to_the_hashes_an_engine_gave_a_prompts_first_blocks() {
        let tokens: Vec<u32> = (0..200).map(|i| i * 7919 % 150_000).collect();
        let engine = rule(8, 16, 0);
        let blocks = published(&engine, &tokens, 16);
        assert_eq!(blocks.len(), 12);
        let first = |rule: &VllmBlockRule| rule.block_keys(&tokens, 1).pop();
        assert_eq!(
            verdict(&engine, &blocks),
            Some(Verdict::Agrees(first(&engine)))
        );
        // One block tells as much, and names the store's first where it holds its tokens.
        assert_eq!(
            verdict(&engine, &blocks[..1]),
            Some(Verdict::Agrees(first(&engine)))
        );
        // The store's blocks may be larger than the engine's: the chain is the same, and
        // the first stored block's key needs its 64 tokens, which five blocks of 16 hold.
        let coarse = rule(8, 64, 0);
        assert_eq!(
            verdict(&coarse, &blocks),
            Some(Verdict::Agrees(first(&coarse)))
        );
        assert_eq!(verdict(&coarse, &blocks[..3]), Some(Verdict::Agrees(None)));
        // A stored block of more tokens than the blocks the rule is held to takes as many
        // of the chain's blocks as hold it: six of 16 for one of 96.
        let wide = rule(8, 96, 0);
        assert_eq!(verdict(&wide, &blocks), Some(Verdict::Agrees(first(&wide))));
        assert_eq!(verdict(&wide, &blocks[..5]), Some(Verdict::Agrees(None)));
        // Another seed, hash block, algorithm or lookahead is another chain. So is a hash
        // block the engine's blocks are no whole number of: 5 or 32 tokens against 16.
        let cbor = changed(&engine, |rule| rule.hash_algo = HashAlgo::Sha256Cbor);
        let reseeded = changed(&engine, |rule| rule.seed = "1".into());
        let others = [
            reseeded,
            rule(16, 16, 0),
            cbor,
            rule(8, 16, 2),
            rule(5, 15, 0),
            rule(32, 32, 0),
        ];
        for other in others {
            assert_eq!(
                verdict(&other, &blocks),
                Some(Verdict::Disagrees),
                "{other:?}"
            );
        }
        // An engine's block altered past the first: the rule is held to four of them.
        let mut altered = blocks.clone();
        altered[3].hash = EngineHash(altered[3].hash.0 ^ 1);
        assert_eq!(verdict(&engine, &altered), Some(Verdict::Disagrees));
        altered[3] = blocks[3].clone();
        altered[4].hash = EngineHash(altered[4].hash.0 ^ 1);
        assert_eq!(
            verdict(&engine, &altered),
            Some(Verdict::Agrees(first(&engine)))
        );
    }

    #[test]
    fn blocks_that_cannot_tell_say_nothing_of_a_rule() {
        let tokens: Vec<u32> = (0..64).collect();
        let engine = rule(8, 16, 0);
        let blocks = published(&engine, &tokens, 16);
        assert_eq!(verdict(&engine, &[]), None);
        // Named by hash alone, as a tier's blocks whose tokens the engine no longer has.
        let bare = StoredBlock {
            hash: blocks[0].hash,
            tokens: [].into(),
        };
        assert_eq!(verdict(&engine, &[bare]), None);
        // A hash block's lookahead tokens are the next block's: one block alone has none.
        let with_lookahead = rule(8, 16, 2);
        let blocks = published(&with_lookahead, &tokens, 16);
        assert_eq!(blocks.len(), 3);
        assert_eq!(verdict(&with_lookahead, &blocks[..1]), None);
        let first = with_lookahead.block_keys(&tokens, 1).pop();
        let agrees = Some(Verdict::Agrees(first));
        assert_eq!(verdict(&with_lookahead, &blocks[..2]), agrees);
    }

    /// A hash block's lookahead tokens may span many of the engine's blocks, 64 tokens of
    /// blocks of 4 here: the rule is held to four blocks and as many more as hold the
    /// fourth's lookahead tokens, so that a reader whose engine hashes otherwise does not
    /// stay asked for whatever the length of the chains it starts.
    #[test]
    fn a_rule_with_a_long_lookahead_is_held_to_blocks_enough_for_it() {
        let tokens: Vec<u32> = (0..160).map(|i| i * 7919 % 150_000).collect();
        let engine = rule(4, 4, 64);
        let blocks = published(&engine, &tokens, 4);
        // The engine has no hash of a block whose lookahead tokens it does not have yet.
        assert_eq!(blocks.len(), 24);
        let first = engine.block_keys(&tokens, 1).pop();
        assert!(first.is_some());
        assert_eq!(
            verdict(&engine, &blocks),
            Some(Verdict::Agrees(first.clone()))
        );
        let reseeded = changed(&engine, |rule| rule.seed = "1".into());
        for other in [reseeded, rule(4, 4, 63), rule(4, 4, 0)] {
            assert_eq!(
                verdict(&other, &blocks),
                Some(Verdict::Disagrees),
                "{other:?}"
            );
        }
        // All four blocks are compared: the fourth's lookahead tokens end in the 20th.
        let mut altered = blocks.clone();
        altered[3].hash = EngineHash(altered[3].hash.0 ^ 1);
        assert_eq!(verdict(&engine, &altered), Some(Verdict::Disagrees));
        altered[3] = blocks[3].clone();
        altered[4].hash = EngineHash(altered[4].hash.0 ^ 1);
        assert_eq!(verdict(&engine, &altered), Some(Verdict::Agrees(first)));
        // 17 blocks hold the first block's lookahead tokens, 16 do not: nothing to tell.
        assert_eq!(verdict(&engine, &blocks[..16]), None);
        assert!(verdict(&engine, &blocks[..17]).is_some());
        // The reader of such a store is left out once its engine hashes otherwise.
        let checks = Checks::default();
        checks.register("http://a:8000", 1);
        let other = published(&rule(4, 4, 0), &tokens, 4);
        let reader = ("http://a:8000", 1);
        checks.observe(100.0, "p-store", &engine, reader, 100.0, &other);
        assert!(checks.disagrees("http://a:8000"));
    }

    /// The rule the engines were found to use gives the hashes a running engine's KV events
    /// carried, and its first key is the one the engine wrote.
    #[test]
    fn the_engines_own_events_agree_with_the_rule_its_keys_were_read_by() {
        let mut cases = 0;
        for case in ENGINE_KEYS.lines() {
            let case: Value = serde_json::from_str(case).unwrap();
            let rule: VllmBlockRule = serde_json::from_value(serde_json::json!({
                "key_prefix": case["key_prefix"], "hash_algo": case["hash_algo"],
                "seed": case["seed"],
                "hash_block_size": case["hash_block_size"],
                "block_size": case["block_size"],
                "num_lookahead_tokens": case["num_lookahead_tokens"],
            }))
            .unwrap();
            let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
            let hashes: Vec<String> = serde_json::from_value(case["event_hashes"].clone()).unwrap();
            let block_size = rule.config().block_size as usize;
            let blocks: Vec<StoredBlock> = (hashes.iter().zip(tokens.chunks_exact(block_size)))
                .map(|(hash, tokens)| StoredBlock {
                    hash: EngineHash(hash.parse().unwrap()),
                    tokens: tokens.into(),
                })
                .collect();
            let key = case["keys"][0].as_str().map(str::to_string);
            assert_eq!(
                verdict(&rule, &blocks),
                Some(Verdict::Agrees(key)),
                "{}",
                case["name"]
            );
            let reseeded = changed(&rule, |rule| rule.seed = "vllm-none-hash".into());
            assert_eq!(verdict(&reseeded, &blocks), Some(Verdict::Disagrees));
            cases += 1;
        }
        assert!(cases >= 4, "{cases}");
    }

    /// The same of a rank's batches as its publisher sent them, decoded as the monitor
    /// decodes them: the two prompts the rank computed from their first token.
    #[test]
    fn the_chains_a_running_rank_published_agree_with_that_rule() {
        let case: Value = serde_json::from_str(ENGINE_KEYS.lines().next().unwrap()).unwrap();
        let engine = VllmBlockRule::try_from(VllmBlockRuleConfig {
            key_prefix: case["key_prefix"].as_str().unwrap().into(),
            hash_algo: Default::default(),
            seed: "0".into(),
            hash_block_size: 128,
            block_size: 128,
            num_lookahead_tokens: 0,
        })
        .unwrap();
        let mut followed = Followed::new(128);
        let mut starts = 0;
        for line in ENGINE_EVENTS.lines() {
            let sample: Value = serde_json::from_str(line).unwrap();
            let hex = sample["payload"].as_str().unwrap();
            let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
            let payload: Vec<u8> = (0..hex.len()).step_by(2).map(byte).collect();
            let batch = open(&payload, &followed).unwrap().judge(&mut followed);
            for event in batch.events {
                let KvEvent::Stored {
                    parent: None,
                    blocks,
                } = event
                else {
                    continue;
                };
                let key = engine.block_keys(&blocks[0].tokens, 1).pop();
                assert!(key.is_some(), "{}", sample["name"]);
                assert_eq!(verdict(&engine, &blocks), Some(Verdict::Agrees(key)));
                // vLLM's default seed, which these engines' PYTHONHASHSEED replaced.
                let unseeded = changed(&engine, |rule| rule.seed = "vllm-none-hash".into());
                assert_eq!(verdict(&unseeded, &blocks), Some(Verdict::Disagrees));
                starts += 1;
            }
        }
        assert_eq!(starts, 2);
    }

    #[test]
    fn a_reader_is_held_to_the_latest_chain_its_engine_started() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let tokens: Vec<u32> = (0..64).collect();
        let declared = rule(16, 16, 0);
        let agreeing = published(&declared, &tokens, 16);
        let other = published(&rule(8, 16, 0), &tokens, 16);
        let checks = Checks::default();
        checks.register("http://a:8000", 1);
        checks.register("http://b:8000", 2);
        let observe_as = |worker: &str, registration: u64, blocks: &[StoredBlock]| {
            let reader = (worker, registration);
            checks.observe(100.0, "p-store", &declared, reader, 100.0, blocks);
        };
        let observe = |worker: &str, blocks: &[StoredBlock]| {
            let registration = if worker == "http://a:8000" { 1 } else { 2 };
            observe_as(worker, registration, blocks);
        };
        observe("http://a:8000", &agreeing);
        observe("http://b:8000", &other);
        observe("http://b:8000", &other);
        assert!(!checks.disagrees("http://a:8000") && checks.disagrees("http://b:8000"));
        let status = checks.status(None);
        assert_eq!((status.agreed, status.disagreed), (1, 2));
        assert_eq!(status.disagreeing_readers, ["http://b:8000"]);
        // Its engine started a chain as the rule says.
        observe("http://b:8000", &agreeing);
        assert!(!checks.disagrees("http://b:8000"));
        observe("http://b:8000", &other);
        assert!(checks.disagrees("http://b:8000"));
        // Its stream started over, as when another engine took its URL: that one has told
        // nothing. A stream of an earlier registration starting over changes nothing.
        checks.reset("p-store", "http://b:8000", 1);
        assert!(checks.disagrees("http://b:8000"));
        checks.reset("p-store", "http://b:8000", 2);
        assert!(!checks.disagrees("http://b:8000"));
        assert_eq!(checks.registration("http://b:8000"), Some(2));
        // Blocks that cannot tell count for nothing.
        observe("http://a:8000", &[]);
        let status = checks.status(None);
        assert_eq!((status.agreed, status.disagreed), (2, 3));
        assert!(status.disagreeing_readers.is_empty());
        // Registered again, a worker is held to the rule anew, and the chains of the
        // stream attached for its earlier registration tell nothing of it and count for
        // nothing: neither those that would exclude it, nor those that would not.
        observe("http://b:8000", &other);
        checks.register("http://b:8000", 3);
        assert!(!checks.disagrees("http://b:8000"));
        observe_as("http://b:8000", 2, &other);
        assert!(!checks.disagrees("http://b:8000"));
        observe_as("http://b:8000", 3, &other);
        observe_as("http://b:8000", 2, &agreeing);
        assert!(checks.disagrees("http://b:8000"));
        // So does a chain of a worker that reads the store no more.
        checks.forget("http://b:8000");
        observe_as("http://b:8000", 3, &other);
        assert!(!checks.disagrees("http://b:8000"));
        assert_eq!(checks.registration("http://b:8000"), None);
        let status = checks.status(None);
        assert_eq!((status.agreed, status.disagreed), (2, 5));
        assert!(status.disagreeing_readers.is_empty());
        let rendered = handle.render();
        for (result, count) in [("agreed", 2), ("disagreed", 5)] {
            let line = format!(
                r#"mesh_kv_storage_rule_checks_total{{source="p-store",result="{result}"}} {count}"#
            );
            assert!(rendered.contains(&line), "missing {line} in\n{rendered}");
        }
    }

    /// The first stored block of a prompt may come in several stores, as blocks of 64
    /// tokens from an engine that stores 16 at a time: its key is kept once the blocks
    /// that continue the chain hold its tokens, and its lookahead tokens.
    #[test]
    fn a_first_stored_block_split_across_stores_is_kept_once_it_is_whole() {
        let tokens: Vec<u32> = (0..200).map(|i| i * 7919 % 150_000).collect();
        let a = ("http://a:8000", 1);
        // The blocks of 16 that hold the first stored block with its lookahead tokens, and
        // the fewest the rule can be held to: one, or two where a hash block has lookahead
        // tokens, which are the next block's.
        for (declared, whole, fewest) in [(rule(8, 64, 0), 4, 1), (rule(8, 32, 2), 3, 2)] {
            let engine = changed(&declared, |rule| rule.block_size = 16);
            let blocks = published(&engine, &tokens, 16);
            let key = declared.block_keys(&tokens, 1).pop().unwrap();
            let read = || {
                let checks = Checks::default();
                checks.register(a.0, a.1);
                checks
            };
            let started = |checks: &Checks, now: f64, blocks: &[StoredBlock]| {
                checks.observe(now, "p-store", &declared, a, now, blocks)
            };
            // Whole in the chain's first store: nothing more is wanted.
            let checks = read();
            assert!(!started(&checks, 100.0, &blocks[..whole]));
            assert_eq!(checks.settled(105.0), [key.as_str()]);
            // A block at a time: wanted until the last one, and kept from its arrival.
            let checks = read();
            assert!(started(&checks, 100.0, &blocks[..fewest]));
            for i in fewest..whole - 1 {
                assert!(checks.continued(101.0, &declared, a, &blocks[i..=i]), "{i}");
            }
            assert!(checks.settled(200.0).is_empty());
            assert!(!checks.continued(102.0, &declared, a, &blocks[whole - 1..]));
            assert!(checks.settled(106.0).is_empty());
            assert_eq!(checks.settled(107.0), [key.as_str()]);
            // Nothing is kept of blocks no chain wanted, of another registration's, of a
            // chain the reader started another after, or of blocks of another size.
            let checks = read();
            let rest = &blocks[fewest..];
            assert!(!checks.continued(100.0, &declared, a, rest));
            assert!(started(&checks, 100.0, &blocks[..fewest]));
            assert!(!checks.continued(100.0, &declared, (a.0, 2), rest));
            let reseeded = changed(&engine, |rule| rule.seed = "1".into());
            let other = published(&reseeded, &tokens, 16);
            assert!(started(&checks, 100.0, &blocks[..fewest]));
            assert!(!started(&checks, 100.0, &other[..fewest]) && checks.disagrees(a.0));
            assert!(!checks.continued(100.0, &declared, a, rest));
            let half = StoredBlock {
                hash: rest[0].hash,
                tokens: rest[0].tokens[..8].into(),
            };
            assert!(started(&checks, 100.0, &blocks[..fewest]));
            assert!(!checks.continued(100.0, &declared, a, &[half]));
            assert!(!checks.continued(100.0, &declared, a, rest));
            // Nor of a chain whose stream started over, or from a batch too old to keep.
            assert!(started(&checks, 100.0, &blocks[..fewest]));
            checks.reset("p-store", a.0, a.1);
            assert!(!checks.continued(100.0, &declared, a, rest));
            assert!(!checks.observe(1000.0, "p-store", &declared, a, 100.0, &blocks[..fewest]));
            assert!(checks.settled(1100.0).is_empty() && !checks.disagrees(a.0));
        }
    }

    #[test]
    fn the_first_block_of_each_chain_kept_is_asked_of_the_store_while_it_may_hold_it() {
        let declared = rule(16, 16, 0);
        let checks = Checks::default();
        let prompt = |n: u32| -> Vec<u32> { (n..n + 32).collect() };
        let key = |n: u32| declared.block_keys(&prompt(n), 1).pop().unwrap();
        checks.register("http://a:8000", 1);
        let observe = |now: f64, n: u32, ts: f64, rule: &VllmBlockRule| {
            let blocks = published(rule, &prompt(n), 16);
            checks.observe(now, "p-store", &declared, ("http://a:8000", 1), ts, &blocks);
        };
        // A block is given 5 s to reach the store from its chain's arrival, by the
        // router's clock: the engine's, here a minute ahead, only tells a replay.
        observe(100.0, 0, 160.0, &declared);
        assert!(checks.settled(104.0).is_empty());
        assert_eq!(checks.settled(105.0), [key(0)]);
        // A chain the rule does not give, and one a replay brings 15 minutes after its
        // batch, are not kept; one started again is kept once, from when it first arrived.
        observe(110.0, 1, 110.0, &rule(8, 16, 0));
        observe(115.0, 2, -785.0, &declared);
        observe(120.0, 0, 120.0, &declared);
        assert_eq!(checks.settled(121.0), [key(0)]);
        // Ten minutes after it arrived the store may have let go of it: asked for no more,
        // until it is started again.
        assert_eq!(checks.settled(700.0), [key(0)]);
        assert!(checks.settled(701.0).is_empty());
        observe(800.0, 0, 800.0, &declared);
        assert!(checks.settled(804.0).is_empty());
        assert_eq!(checks.settled(805.0), [key(0)]);
        // 16 chains are kept. A full list takes a new one, in place of its oldest, only
        // once its newest is a second old.
        for n in 1..=20 {
            observe(900.0, n * 100, 900.0, &declared);
        }
        let first: Vec<String> = std::iter::once(key(0))
            .chain((1..=15).map(|n| key(n * 100)))
            .collect();
        assert_eq!(checks.settled(1000.0), first);
        observe(900.5, 2100, 900.5, &declared);
        assert_eq!(checks.settled(1000.0), first);
        observe(901.0, 2200, 901.0, &declared);
        let next: Vec<String> = (1..=15).map(|n| key(n * 100)).chain([key(2200)]).collect();
        assert_eq!(checks.settled(1000.0), next);
    }

    /// Under chain starts that never pause, four a second here, there is always a key old
    /// enough to ask the store for: a list of the latest chains alone would hold none past
    /// the 5 s a block is given to settle.
    #[test]
    fn chains_that_keep_arriving_still_leave_keys_to_ask_for() {
        let declared = rule(16, 16, 0);
        let checks = Checks::default();
        checks.register("http://a:8000", 1);
        for i in 0..240u32 {
            let now = 100.0 + f64::from(i) * 0.25;
            let prompt: Vec<u32> = (i * 100..i * 100 + 32).collect();
            let blocks = published(&declared, &prompt, 16);
            checks.observe(
                now,
                "p-store",
                &declared,
                ("http://a:8000", 1),
                now,
                &blocks,
            );
            if now >= 110.0 {
                assert!(
                    checks.settled(now).len() >= 10,
                    "few keys to ask for at {now}"
                );
            }
        }
    }
}
