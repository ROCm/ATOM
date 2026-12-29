// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The object keys of vLLM's Mooncake Store connector, `{key_prefix}@{hash}`: the hash,
//! in hex, is vLLM's block hash at a stored block's end, a chain of SHA-256 over the
//! prompt's hash blocks from a seed, as vLLM's `hash_block_tokens` chains them
//! (`vllm/v1/core/kv_cache_utils.py`), and the prefix names the model, the ranks and the
//! KV cache group, as the connector's `PoolKey` builds it (`mooncake_store/layout.py`,
//! or `mooncake/store/data.py`). A text prompt's keys follow from its tokens alone. One
//! with a LoRA, media, a cache salt or prompt embeddings is hashed with more than its
//! tokens: nothing here tells such a prompt, and the keys its tokens give are not the
//! engine's.
//!
//! # The vLLM revisions this rule is of
//!
//! The rule is read from vLLM commit `8a13616`, the source of the image
//! `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`, and its test vectors are written by
//! that source's own code (`tests/fixtures/kv_storage/vllm_store_keys.jsonl`) and by
//! engines that ran it (`vllm_store_keys_dsv41.jsonl`).
//!
//! vLLM 0.31.0 (`db9527a`), which `atom/plugin/vllm/vllm-version.env` pins for this
//! repository's CI and release image as this is written, keys a text prompt's blocks
//! alike but for the lookahead tokens, which it does not hash: from its source the same
//! script writes the 15 vectors without lookahead tokens as they are in the fixture, and
//! none of the other 22. A rule for an engine of it leaves `num_lookahead_tokens` at 0:
//! with more, the keys computed here are keys no such engine writes.
//!
//! No other revision is verified, and the connector does not key alike in all of them.
//! vLLM 0.22.0 (`0b3ba88`), for one, differs by its source in two ways at least:
//!
//! - a stored block longer than a hash block is keyed there by all its hash blocks'
//!   hashes, concatenated (`BlockHashListWithBlockSize`, which its
//!   `mooncake/store/data.py` keys a chunk with), not by the last one: with
//!   `block_size` above `hash_block_size` the keys computed here are not that
//!   engine's;
//! - without `PYTHONHASHSEED` its chain starts from random bytes of each process, where
//!   the two revisions above start from a fixed seed: no `seed` gives such an engine's
//!   keys.
//!
//! What else differs there was not looked for, and no vector here is of that revision.
//! An engine at another revision is keyed by this rule only once vectors written from
//! that revision's own code pass (`tests/fixtures/kv_storage/gen_vllm_store_keys.py`,
//! which reads the connector as either of the two revisions above lays it out). Keys
//! that are not the engine's are keys no store holds, with no error: the prompts are then
//! never found in the store.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// vLLM's `--prefix-caching-hash-algo`: its two SHA-256 algorithms. The xxhash ones are
/// not written here, and a rule that names one is refused.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HashAlgo {
    /// SHA-256 of the block's pickle at Python's highest protocol, 5 since Python 3.8:
    /// vLLM's default.
    #[default]
    Sha256,
    /// SHA-256 of the block's canonical CBOR.
    Sha256Cbor,
}

/// A rule as it is declared: what a `VllmBlockRule` is made of, before its check.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VllmBlockRuleConfig {
    /// A key up to its last `@`, without it. Of an engine whose KV neither its ranks nor
    /// Store shards split, as an MLA model at TP1, it is
    /// `[<cache_prefix>@]<model>@tp_rank:0@pcp0@dcp0@pp_rank:0@group:<n>`, the model its
    /// path's last component and `n` the stored group's number among those the connector
    /// stores: 0 for DeepSeek-V4.1, whose one stored group is the engine's fifth. With a
    /// Store TP the connector writes a namespace after the model, and a rank that holds
    /// its own KV writes its own rank fields: the prefix is then read off an engine's keys,
    /// and the rule vouches for the objects under that one prefix alone. At most
    /// `MAX_KEY_PREFIX_BYTES`.
    pub key_prefix: String,
    /// The engines' `--prefix-caching-hash-algo`.
    #[serde(default)]
    pub hash_algo: HashAlgo,
    /// What the chain starts from: the engines' `PYTHONHASHSEED` where they set it, else
    /// the seed vLLM gives the SHA-256 algorithms. At most `MAX_SEED_BYTES`.
    #[serde(default = "default_seed")]
    pub seed: String,
    /// The tokens of a hash block, the engine's `hash_block_size`, which vLLM resolves
    /// from its KV cache groups and `prefix_match_unit`: the block size of a model with
    /// one group. At most `MAX_HASH_BLOCK_SIZE`.
    pub hash_block_size: u32,
    /// The tokens of a stored block, one object: a multiple of `hash_block_size`, at most
    /// `MAX_BLOCK_SIZE`.
    pub block_size: u32,
    /// The tokens past a hash block its hash covers too, vLLM's
    /// `num_hash_lookahead_tokens`: above 0 with some speculative decoders, and 0 for a
    /// revision that hashes none, as vLLM 0.31.0. At most `MAX_NUM_LOOKAHEAD_TOKENS`.
    #[serde(default)]
    pub num_lookahead_tokens: u32,
}

/// `DEFAULT_NONE_HASH_SEED` of vLLM's `kv_cache_utils.py`.
const DEFAULT_SEED: &str = "vllm-none-hash";

fn default_seed() -> String {
    DEFAULT_SEED.into()
}

/// The most bytes of a key prefix: a key, the prefix, `@` and the hash's 64 hex digits, is
/// then of 321 bytes at most, a bound for what asks a store for a prompt's keys.
const MAX_KEY_PREFIX_BYTES: usize = 256;

/// The most bytes of a seed: its pickle is then one `SHORT_BINUNICODE`, whose length is one
/// byte, which is all `pickle::text` writes.
const MAX_SEED_BYTES: usize = 255;

/// The most tokens of a hash block: its pickle, with every id of four bytes and
/// `MAX_NUM_LOOKAHEAD_TOKENS` lookahead tokens, is then under the 64 KiB past which
/// Python's pickler opens a second frame, where one frame is written here.
const MAX_HASH_BLOCK_SIZE: u32 = 8192;

/// The most lookahead tokens, which `MAX_HASH_BLOCK_SIZE` counts on: the few that a
/// speculative decoder asks for are far under it.
const MAX_NUM_LOOKAHEAD_TOKENS: u32 = 64;

/// The most tokens of a stored block: vLLM's blocks are of tens to hundreds of tokens, and
/// this refuses the grossest of the rules whose block no prompt fills, which would key
/// nothing, with no error. With `MAX_NUM_LOOKAHEAD_TOKENS` it bounds the tokens the key of
/// a prompt's first block follows from.
const MAX_BLOCK_SIZE: u32 = 65_536;

impl VllmBlockRuleConfig {
    /// Why the rule cannot key anything, if it cannot.
    fn check(&self) -> Result<(), String> {
        if self.key_prefix.is_empty() || self.key_prefix.len() > MAX_KEY_PREFIX_BYTES {
            return Err(format!(
                "key_prefix must hold 1 to {MAX_KEY_PREFIX_BYTES} bytes"
            ));
        }
        // `key` writes the `@` before the hash: one given here too would key `...@@<hash>`.
        if self.key_prefix.ends_with('@') {
            return Err("key_prefix must not end with its last `@`".into());
        }
        if !(1..=MAX_BLOCK_SIZE).contains(&self.block_size) {
            return Err(format!("block_size must be 1 to {MAX_BLOCK_SIZE}"));
        }
        let num_hash_blocks = self.block_size.checked_div(self.hash_block_size);
        if num_hash_blocks.is_none_or(|n| n * self.hash_block_size != self.block_size) {
            return Err("block_size must be a multiple of hash_block_size, above 0".into());
        }
        if self.hash_block_size > MAX_HASH_BLOCK_SIZE {
            return Err(format!(
                "hash_block_size must be at most {MAX_HASH_BLOCK_SIZE}"
            ));
        }
        if self.seed.len() > MAX_SEED_BYTES {
            return Err(format!("seed must hold at most {MAX_SEED_BYTES} bytes"));
        }
        if self.num_lookahead_tokens > MAX_NUM_LOOKAHEAD_TOKENS {
            return Err(format!(
                "num_lookahead_tokens must be at most {MAX_NUM_LOOKAHEAD_TOKENS}"
            ));
        }
        Ok(())
    }
}

/// How a vLLM engine keys the blocks its Mooncake Store connector writes: a declared rule
/// that passed its check. There is no other: `try_from` checks a `VllmBlockRuleConfig`,
/// and serde reads a rule through it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "VllmBlockRuleConfig", into = "VllmBlockRuleConfig")]
pub struct VllmBlockRule {
    config: VllmBlockRuleConfig,
}

impl TryFrom<VllmBlockRuleConfig> for VllmBlockRule {
    type Error = String;

    /// The rule of `config`, or why it cannot key anything.
    fn try_from(config: VllmBlockRuleConfig) -> Result<Self, String> {
        config.check()?;
        Ok(Self { config })
    }
}

impl From<VllmBlockRule> for VllmBlockRuleConfig {
    fn from(rule: VllmBlockRule) -> Self {
        rule.config
    }
}

pub(super) type Hash = [u8; 32];

impl VllmBlockRule {
    /// The rule as it was declared.
    pub fn config(&self) -> &VllmBlockRuleConfig {
        &self.config
    }

    /// The hash of every full stored block of `tokens`, of at most `max_blocks` from the
    /// prompt's start, in order. A block whose lookahead tokens the prompt does not have
    /// yet has no hash, as in the engine (`get_request_block_hasher`). None of a prompt
    /// an engine cannot hold (`holds`).
    pub fn block_hashes(&self, tokens: &[u32], max_blocks: usize) -> Vec<Hash> {
        let rule = &self.config;
        let (hash_block_size, block_size) =
            (rule.hash_block_size as usize, rule.block_size as usize);
        let num_lookahead_tokens = rule.num_lookahead_tokens as usize;
        if !Self::holds(tokens) {
            return Vec::new();
        }
        let hashed = tokens.len().saturating_sub(num_lookahead_tokens) / block_size * block_size;
        let hashed = hashed.min(max_blocks.saturating_mul(block_size));
        let mut link = self.seed_hash();
        let mut buf = Vec::with_capacity(64 + 5 * (hash_block_size + num_lookahead_tokens));
        let mut hashes = Vec::with_capacity(hashed / block_size);
        for end in (hash_block_size..=hashed).step_by(hash_block_size) {
            let (hash_block, lookahead) = (
                &tokens[end - hash_block_size..end],
                &tokens[end..end + num_lookahead_tokens],
            );
            buf.clear();
            match rule.hash_algo {
                HashAlgo::Sha256 => pickle::block(&mut buf, &link, hash_block, lookahead),
                HashAlgo::Sha256Cbor => cbor::block(&mut buf, &link, hash_block, lookahead),
            }
            link = Sha256::digest(&buf).into();
            if end % block_size == 0 {
                hashes.push(link);
            }
        }
        hashes
    }

    /// The tokens from a prompt's start the key of its first stored block follows from:
    /// the block's and its last hash block's lookahead tokens.
    pub(super) fn first_key_tokens(&self) -> usize {
        self.config.block_size as usize + self.config.num_lookahead_tokens as usize
    }

    /// The key of the block hashed `hash`.
    pub fn key(&self, hash: &Hash) -> String {
        let key_prefix = &self.config.key_prefix;
        let mut key = String::with_capacity(key_prefix.len() + 1 + 2 * hash.len());
        key.push_str(key_prefix);
        key.push('@');
        super::keys::push_hex(&mut key, hash);
        key
    }

    /// Whether an engine can hold `tokens`: none is an id past a signed 32 bits. No
    /// vocabulary has one, `8a13616`'s token buffer cannot hold one, and the writers
    /// below do not write one.
    pub fn holds(tokens: &[u32]) -> bool {
        tokens.iter().all(|&token| token <= i32::MAX as u32)
    }

    /// The keys of `block_hashes`.
    pub fn block_keys(&self, tokens: &[u32], max_blocks: usize) -> Vec<String> {
        let hashes = self.block_hashes(tokens, max_blocks);
        hashes.iter().map(|hash| self.key(hash)).collect()
    }

    /// What the chain starts from, vLLM's `NONE_HASH`: the hash of the seed.
    fn seed_hash(&self) -> Hash {
        let mut buf = Vec::new();
        match self.config.hash_algo {
            HashAlgo::Sha256 => pickle::text(&mut buf, &self.config.seed),
            HashAlgo::Sha256Cbor => cbor::text(&mut buf, &self.config.seed),
        }
        Sha256::digest(&buf).into()
    }
}

/// A block hash as vLLM's KV events carry it by default
/// (`VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`): its low 64 bits.
pub(super) fn event_hash(hash: &Hash) -> u64 {
    u64::from_be_bytes(hash[24..].try_into().expect("8 bytes"))
}

/// `pickle.dumps(x, protocol=5)` of what vLLM hashes: `(parent, tokens, extra)`, the
/// parent 32 bytes, the tokens a tuple of ints, and `extra` None, or `(None, *lookahead)`.
/// Of a rule, which passed its check, and of ids up to a signed 32 bits, as `block_hashes`
/// sees to: one frame holds it, and the seed is a short string.
mod pickle {
    const PROTO_5: [u8; 2] = [0x80, 5];
    const FRAME: u8 = 0x95;
    const MEMOIZE: u8 = 0x94;
    const STOP: u8 = b'.';
    const NONE: u8 = b'N';

    /// `PROTO 5` and one frame around what `body` writes, which ends in `STOP`.
    fn framed(buf: &mut Vec<u8>, body: impl FnOnce(&mut Vec<u8>)) {
        buf.extend_from_slice(&PROTO_5);
        buf.push(FRAME);
        let at = buf.len();
        buf.extend_from_slice(&[0; 8]);
        body(buf);
        buf.push(STOP);
        let len = (buf.len() - at - 8) as u64;
        buf[at..at + 8].copy_from_slice(&len.to_le_bytes());
    }

    fn int(buf: &mut Vec<u8>, value: u32) {
        match value {
            0..=0xff => buf.extend_from_slice(&[b'K', value as u8]),
            0x100..=0xffff => {
                buf.push(b'M');
                buf.extend_from_slice(&(value as u16).to_le_bytes());
            }
            _ => {
                buf.push(b'J');
                buf.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    /// A tuple of `len` items that `items` writes: memoized, but for the empty one.
    fn tuple(buf: &mut Vec<u8>, len: usize, items: impl FnOnce(&mut Vec<u8>)) {
        match len {
            0 => return buf.push(b')'),
            1..=3 => {
                items(buf);
                buf.push(0x84 + len as u8);
            }
            _ => {
                buf.push(b'(');
                items(buf);
                buf.push(b't');
            }
        }
        buf.push(MEMOIZE);
    }

    pub(super) fn block(buf: &mut Vec<u8>, parent: &[u8; 32], tokens: &[u32], lookahead: &[u32]) {
        framed(buf, |buf| {
            buf.extend_from_slice(&[b'C', 32]);
            buf.extend_from_slice(parent);
            buf.push(MEMOIZE);
            tuple(buf, tokens.len(), |buf| {
                tokens.iter().for_each(|&token| int(buf, token));
            });
            if lookahead.is_empty() {
                buf.push(NONE);
            } else {
                tuple(buf, 1 + lookahead.len(), |buf| {
                    buf.push(NONE);
                    lookahead.iter().for_each(|&token| int(buf, token));
                });
            }
            buf.extend_from_slice(&[0x87, MEMOIZE]);
        });
    }

    /// Of at most `MAX_SEED_BYTES`, which the one length byte holds.
    pub(super) fn text(buf: &mut Vec<u8>, text: &str) {
        framed(buf, |buf| {
            buf.extend_from_slice(&[0x8c, text.len() as u8]);
            buf.extend_from_slice(text.as_bytes());
            buf.push(MEMOIZE);
        });
    }
}

/// `cbor2.dumps(x, canonical=True)` of the same.
mod cbor {
    const UINT: u8 = 0;
    const BYTES: u8 = 2;
    const TEXT: u8 = 3;
    const ARRAY: u8 = 4;
    const NULL: u8 = 0xf6;

    /// A data item's head: its major type and its value or length, in the fewest bytes.
    fn head(buf: &mut Vec<u8>, major: u8, value: u64) {
        let major = major << 5;
        match value {
            0..=23 => buf.push(major | value as u8),
            24..=0xff => buf.extend_from_slice(&[major | 24, value as u8]),
            0x100..=0xffff => {
                buf.push(major | 25);
                buf.extend_from_slice(&(value as u16).to_be_bytes());
            }
            0x1_0000..=0xffff_ffff => {
                buf.push(major | 26);
                buf.extend_from_slice(&(value as u32).to_be_bytes());
            }
            _ => {
                buf.push(major | 27);
                buf.extend_from_slice(&value.to_be_bytes());
            }
        }
    }

    pub(super) fn block(buf: &mut Vec<u8>, parent: &[u8; 32], tokens: &[u32], lookahead: &[u32]) {
        head(buf, ARRAY, 3);
        head(buf, BYTES, parent.len() as u64);
        buf.extend_from_slice(parent);
        head(buf, ARRAY, tokens.len() as u64);
        tokens
            .iter()
            .for_each(|&token| head(buf, UINT, token.into()));
        if lookahead.is_empty() {
            buf.push(NULL);
        } else {
            head(buf, ARRAY, 1 + lookahead.len() as u64);
            buf.push(NULL);
            lookahead
                .iter()
                .for_each(|&token| head(buf, UINT, token.into()));
        }
    }

    pub(super) fn text(buf: &mut Vec<u8>, text: &str) {
        head(buf, TEXT, text.len() as u64);
        buf.extend_from_slice(text.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    /// Keys vLLM's own code gives prompts, at the image
    /// `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`: its request hasher from its
    /// seed's hash on, its two SHA-256 hash functions, and its Store connector's chunking
    /// and key layout, run by `tests/fixtures/kv_storage/gen_vllm_store_keys.py`. The 15
    /// cases without lookahead tokens are what vLLM 0.31.0's code gives too.
    const VECTORS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kv_storage/vllm_store_keys.jsonl"
    ));

    /// Keys a DeepSeek-V4.1-Flash engine wrote, of the same image: four prompts whose
    /// blocks the Mooncake Store of four prefill rank servers on MI355X held under these
    /// keys, with the hashes the engines' KV events carried of the blocks
    /// (`tests/fixtures/kv_storage/gen_vllm_store_keys_dsv41.py`).
    const ENGINE_VECTORS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kv_storage/vllm_store_keys_dsv41.jsonl"
    ));

    /// The fields of a case that declare its rule.
    const RULE_FIELDS: [&str; 6] = [
        "key_prefix",
        "hash_algo",
        "seed",
        "hash_block_size",
        "block_size",
        "num_lookahead_tokens",
    ];

    fn cases(vectors: &str) -> impl Iterator<Item = (String, VllmBlockRule, Vec<u32>, Value)> + '_ {
        vectors.lines().map(|line| {
            let case: Value = serde_json::from_str(line).unwrap();
            let rule: serde_json::Map<String, Value> = RULE_FIELDS
                .iter()
                .map(|&field| (field.to_string(), case[field].clone()))
                .collect();
            let rule: VllmBlockRule = serde_json::from_value(rule.into()).unwrap();
            let tokens = serde_json::from_value(case["tokens"].clone()).unwrap();
            (
                case["name"].as_str().unwrap().to_string(),
                rule,
                tokens,
                case,
            )
        })
    }

    fn hex(hash: &Hash) -> String {
        let mut hex = String::new();
        crate::kv_storage::keys::push_hex(&mut hex, hash);
        hex
    }

    /// The cases of `vectors` whose keys and event hashes the rule gives; all of them.
    fn checked(vectors: &str) -> usize {
        let mut checked = 0;
        for (name, rule, tokens, case) in cases(vectors) {
            let hashes = rule.block_hashes(&tokens, usize::MAX);
            let keys: Vec<String> = hashes.iter().map(|hash| rule.key(hash)).collect();
            let want: Vec<String> = serde_json::from_value(case["keys"].clone()).unwrap();
            assert_eq!(keys, want, "{name}");
            assert!(!keys.is_empty(), "{name}");
            // vLLM's `NONE_HASH`, where the case has it.
            if let Some(none_hash) = case["none_hash"].as_str() {
                assert_eq!(hex(&rule.seed_hash()), none_hash, "{name}");
            }
            // What the engine's KV events carry of the same blocks.
            let events: Vec<String> = hashes.iter().map(|h| event_hash(h).to_string()).collect();
            let want: Vec<String> = serde_json::from_value(case["event_hashes"].clone()).unwrap();
            assert_eq!(events, want, "{name}");
            assert_eq!(rule.block_keys(&tokens, usize::MAX), keys, "{name}");
            checked += 1;
        }
        checked
    }

    #[test]
    fn keys_are_vllms() {
        // Both algorithms, either seed, hash blocks smaller than a block, lookahead tokens
        // and a prompt on either side of where they are there, the ids on either side of
        // each width an id is written in, and the largest hash block.
        assert_eq!(checked(VECTORS), 37);
        // A block is hashed once its lookahead tokens are there
        // (vLLM's kv_cache_utils.py, `get_request_block_hasher`): 36 tokens are one token
        // short of the second 16-token block's five, 37 have them.
        let keys = |name: &str| {
            let case = cases(VECTORS).find(|(case, ..)| case == name);
            let (_, rule, tokens, _) = case.unwrap();
            (tokens.len(), rule.block_keys(&tokens, usize::MAX).len())
        };
        assert_eq!(keys("sha256/seed-0/block-16/lookahead-5-short"), (36, 1));
        assert_eq!(keys("sha256/seed-0/block-16/lookahead-5-there"), (37, 2));
        // The largest hash block, of four-byte ids with the most lookahead tokens.
        assert_eq!(
            keys("sha256/seed-0/block-8192/lookahead-64"),
            ((MAX_HASH_BLOCK_SIZE + MAX_NUM_LOOKAHEAD_TOKENS) as usize, 1)
        );
    }

    /// DeepSeek-V4.1 as it runs: `sha256`, `PYTHONHASHSEED` 0, hash blocks of a block's
    /// 128 tokens, and the connector's `group:0` for the engine's fifth KV cache group.
    #[test]
    fn keys_are_a_running_engines() {
        assert_eq!(checked(ENGINE_VECTORS), 4);
        let (_, rule, _, _) = cases(ENGINE_VECTORS).next().unwrap();
        let rule = rule.config();
        assert_eq!((rule.hash_block_size, rule.block_size), (128, 128));
        assert!(rule.key_prefix.ends_with("@group:0"));
    }

    #[test]
    fn a_prompt_is_keyed_block_by_block_from_its_start() {
        let (_, rule, tokens, _) = cases(VECTORS).next().unwrap();
        let all = rule.block_keys(&tokens, usize::MAX);
        assert_eq!(all.len(), 2);
        // No more blocks than asked, and none of a prompt shorter than one.
        assert_eq!(rule.block_keys(&tokens, 1), all[..1]);
        assert!(rule.block_keys(&tokens, 0).is_empty());
        assert!(rule.block_keys(&tokens[..127], usize::MAX).is_empty());
        // A longer prompt has the same first keys: the chain runs from the start.
        assert_eq!(rule.block_keys(&tokens[..200], usize::MAX), all[..1]);
        // With a lookahead, a block is hashed once the tokens past it are there.
        let with_lookahead = VllmBlockRule::try_from(VllmBlockRuleConfig {
            num_lookahead_tokens: 5,
            ..rule.config().clone()
        })
        .unwrap();
        let keys = |num_tokens| with_lookahead.block_keys(&tokens[..num_tokens], usize::MAX);
        assert_eq!(keys(260).len(), 1);
        assert_eq!(keys(261).len(), 2);
    }

    #[test]
    fn a_rule_is_checked() {
        let (_, good, _, _) = cases(VECTORS).next().unwrap();
        let good = good.config().clone();
        let try_rule = |config: &VllmBlockRuleConfig| VllmBlockRule::try_from(config.clone());
        assert_eq!(
            try_rule(&good).map(VllmBlockRuleConfig::from),
            Ok(good.clone())
        );
        let seedless = r#"{"key_prefix": "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "hash_block_size": 16, "block_size": 16}"#;
        let seedless: VllmBlockRule = serde_json::from_str(seedless).unwrap();
        let declared = seedless.config();
        assert_eq!(
            (
                declared.hash_algo,
                declared.seed.as_str(),
                declared.num_lookahead_tokens
            ),
            (HashAlgo::Sha256, "vllm-none-hash", 0)
        );
        // A rule is shown as it was declared, its defaults filled in.
        assert_eq!(
            serde_json::to_value(&seedless).unwrap(),
            serde_json::to_value(declared).unwrap()
        );
        let prefix = good.key_prefix.clone();
        for (bad, why) in [
            (
                VllmBlockRuleConfig {
                    key_prefix: String::new(),
                    ..good.clone()
                },
                "key_prefix must hold 1 to 256 bytes",
            ),
            (
                VllmBlockRuleConfig {
                    key_prefix: "p".repeat(MAX_KEY_PREFIX_BYTES + 1),
                    ..good.clone()
                },
                "key_prefix must hold 1 to 256 bytes",
            ),
            (
                VllmBlockRuleConfig {
                    key_prefix: format!("{prefix}@"),
                    ..good.clone()
                },
                "key_prefix must not end with its last `@`",
            ),
            (
                VllmBlockRuleConfig {
                    block_size: 0,
                    ..good.clone()
                },
                "block_size must be 1 to 65536",
            ),
            (
                VllmBlockRuleConfig {
                    block_size: MAX_BLOCK_SIZE + 1,
                    ..good.clone()
                },
                "block_size must be 1 to 65536",
            ),
            (
                VllmBlockRuleConfig {
                    hash_block_size: 0,
                    ..good.clone()
                },
                "block_size must be a multiple of hash_block_size, above 0",
            ),
            (
                VllmBlockRuleConfig {
                    hash_block_size: 12,
                    ..good.clone()
                },
                "block_size must be a multiple of hash_block_size, above 0",
            ),
            // A hash block over `MAX_HASH_BLOCK_SIZE`.
            (
                VllmBlockRuleConfig {
                    hash_block_size: MAX_HASH_BLOCK_SIZE + 1,
                    block_size: MAX_HASH_BLOCK_SIZE + 1,
                    ..good.clone()
                },
                "hash_block_size must be at most 8192",
            ),
            (
                VllmBlockRuleConfig {
                    seed: "s".repeat(MAX_SEED_BYTES + 1),
                    ..good.clone()
                },
                "seed must hold at most 255 bytes",
            ),
            (
                VllmBlockRuleConfig {
                    num_lookahead_tokens: MAX_NUM_LOOKAHEAD_TOKENS + 1,
                    ..good.clone()
                },
                "num_lookahead_tokens must be at most 64",
            ),
        ] {
            assert_eq!(try_rule(&bad), Err(why.to_string()), "{bad:?}");
            // Nor does serde build it: a rule is checked however it is made.
            let declared = serde_json::to_string(&bad).unwrap();
            let refused = serde_json::from_str::<VllmBlockRule>(&declared).unwrap_err();
            assert!(refused.to_string().starts_with(why), "{refused}: {bad:?}");
        }
        let unknown = r#"{"key_prefix": "m", "hash_block_size": 16, "block_size": 16, "salt": 1}"#;
        assert!(serde_json::from_str::<VllmBlockRule>(unknown).is_err());
    }

    /// A rule at each bound is taken and keys a prompt, where one past it is refused
    /// (`a_rule_is_checked`).
    #[test]
    fn a_rule_at_each_bound_is_taken() {
        let (_, good, _, _) = cases(VECTORS).next().unwrap();
        let good = good.config().clone();
        let rule = |config: VllmBlockRuleConfig| VllmBlockRule::try_from(config).unwrap();
        let tokens = vec![7; MAX_BLOCK_SIZE as usize];

        // The longest prefix: a key of 321 bytes.
        let long = rule(VllmBlockRuleConfig {
            key_prefix: "p".repeat(MAX_KEY_PREFIX_BYTES),
            ..good.clone()
        });
        let keys = long.block_keys(&tokens[..256], usize::MAX);
        assert_eq!(keys.len(), 2);
        assert!(keys.iter().all(|key| key.len() == 321));

        // The longest seed: its pickle's length byte is 255, and its CBOR head's is too.
        // `hashlib.sha256(pickle.dumps("s" * 255, protocol=5))` and
        // `hashlib.sha256(cbor2.dumps("s" * 255, canonical=True))`, in hex.
        for (hash_algo, seed_hash) in [
            (HashAlgo::Sha256, SEED_255_PICKLE),
            (HashAlgo::Sha256Cbor, SEED_255_CBOR),
        ] {
            let seeded = rule(VllmBlockRuleConfig {
                seed: "s".repeat(MAX_SEED_BYTES),
                hash_algo,
                ..good.clone()
            });
            assert_eq!(hex(&seeded.seed_hash()), seed_hash, "{hash_algo:?}");
        }

        // The most lookahead tokens: a block is hashed once all 64 are there.
        let with_lookahead = rule(VllmBlockRuleConfig {
            num_lookahead_tokens: MAX_NUM_LOOKAHEAD_TOKENS,
            ..good.clone()
        });
        let block_size = good.block_size as usize;
        let keys = |num_tokens| with_lookahead.block_keys(&tokens[..num_tokens], usize::MAX);
        assert!(keys(block_size + 63).is_empty());
        assert_eq!(keys(block_size + 64).len(), 1);

        // The largest stored block, of the largest hash blocks: its key is the last of its
        // eight hash blocks', the eighth key of the same prompt stored hash block by hash
        // block.
        let largest = rule(VllmBlockRuleConfig {
            hash_block_size: MAX_HASH_BLOCK_SIZE,
            block_size: MAX_BLOCK_SIZE,
            ..good.clone()
        });
        let by_hash_block = rule(VllmBlockRuleConfig {
            hash_block_size: MAX_HASH_BLOCK_SIZE,
            block_size: MAX_HASH_BLOCK_SIZE,
            ..good.clone()
        });
        assert_eq!(
            largest.block_keys(&tokens, usize::MAX),
            by_hash_block.block_keys(&tokens, usize::MAX)[7..]
        );
        assert!(largest
            .block_keys(&tokens[..tokens.len() - 1], usize::MAX)
            .is_empty());
    }

    const SEED_255_PICKLE: &str =
        "bbcf5327eef153511a61fe20f6ea03c685e9d870ce454d02d528e3324f01cdde";
    const SEED_255_CBOR: &str = "7c0bc6eca3a107f6b8213c37d6850f18e928e25bd8a2b0aa4d3fc71a9d97d955";

    #[test]
    fn an_id_past_a_signed_32_bits_leaves_a_prompt_without_keys() {
        let (_, rule, _, _) = cases(VECTORS).next().unwrap();
        let mut tokens = vec![7; 256];
        assert_eq!(rule.block_hashes(&tokens, usize::MAX).len(), 2);
        tokens[200] = i32::MAX as u32;
        assert_eq!(rule.block_hashes(&tokens, usize::MAX).len(), 2);
        tokens[200] = i32::MAX as u32 + 1;
        assert!(rule.block_hashes(&tokens, usize::MAX).is_empty());
    }

    /// `cargo test --release --lib kv_storage::vllm_keys::tests::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_keys_of_100k_tokens() {
        let tokens: Vec<u32> = (0..100_000u32).map(|i| (i * 7919) % 150_000).collect();
        for (name, rule, _, _) in
            cases(VECTORS).filter(|(name, ..)| name.ends_with("default-seed/hash-8-block-128"))
        {
            let mut samples: Vec<_> = (0..200)
                .map(|_| {
                    let started = std::time::Instant::now();
                    assert_eq!(rule.block_keys(&tokens, usize::MAX).len(), 781);
                    started.elapsed()
                })
                .collect();
            samples.sort();
            println!(
                "{name}: keys of 100k tokens, p50 {:?}, p99 {:?}",
                samples[100], samples[198]
            );
        }
    }
}
