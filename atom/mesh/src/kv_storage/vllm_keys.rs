//! The object keys of vLLM's Mooncake Store connector, `{key_prefix}@{hash}`: the hash,
//! in hex, is vLLM's block hash at a stored block's end, a chain of SHA-256 over the
//! prompt's hash blocks from a seed, as vLLM's `hash_block_tokens` chains them
//! (`vllm/v1/core/kv_cache_utils.py`), and the prefix names the model, the ranks and the
//! KV cache group, as the connector's `PoolKey` builds it
//! (`mooncake_store/layout.py`). A text prompt's keys follow from its tokens alone: one
//! with a LoRA, media, a cache salt or prompt embeddings is hashed with more, and is
//! not looked up.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// vLLM's `--prefix-caching-hash-algo`, of those every process hashes alike with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HashAlgo {
    /// SHA-256 of the block's pickle, protocol 5: vLLM's default.
    #[default]
    Sha256,
    /// SHA-256 of the block's canonical CBOR.
    Sha256Cbor,
}

/// How a vLLM engine keys the blocks its Mooncake Store connector writes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VllmBlockRule {
    /// A key up to its last `@`: `[<cache_prefix>@]<model>@tp_rank:0@pcp0@dcp0@pp_rank:0@group:<n>`,
    /// the model its path's last component and `n` the stored group's number among those
    /// the connector stores: 0 for DeepSeek-V4.1, whose one stored group is the engine's
    /// fifth.
    pub key_prefix: String,
    #[serde(default)]
    pub hash: HashAlgo,
    /// What the chain starts from: the engines' `PYTHONHASHSEED` where they set it, else
    /// the seed vLLM gives the SHA-256 algorithms.
    #[serde(default = "default_seed")]
    pub seed: String,
    /// The tokens of a hash block, the engine's `hash_block_size`: its block size, unless
    /// the engine sets a `prefix_match_unit` or caches the prefixes of several KV cache
    /// groups, whose block sizes' greatest common divisor it then is.
    pub hash_block_tokens: u32,
    /// The tokens of a stored block, one object: a multiple of `hash_block_tokens`.
    pub block_tokens: u32,
    /// The tokens past a hash block its hash covers too, vLLM's
    /// `num_hash_lookahead_tokens`: above 0 with some speculative decoders.
    #[serde(default)]
    pub lookahead_tokens: u32,
}

/// `DEFAULT_NONE_HASH_SEED` of vLLM's `kv_cache_utils.py`.
const DEFAULT_SEED: &str = "vllm-none-hash";

fn default_seed() -> String {
    DEFAULT_SEED.into()
}

type Hash = [u8; 32];

impl VllmBlockRule {
    /// Why the rule cannot key anything, if it cannot.
    pub fn check(&self) -> Result<(), String> {
        let hash_blocks = self.block_tokens.checked_div(self.hash_block_tokens);
        if self.key_prefix.is_empty() || self.key_prefix.len() > 256 {
            return Err("key_prefix must hold 1 to 256 bytes".into());
        }
        if !(1..=65_536).contains(&self.block_tokens) {
            return Err("block_tokens must be 1 to 65536".into());
        }
        if hash_blocks.is_none_or(|n| n * self.hash_block_tokens != self.block_tokens) {
            return Err("block_tokens must be a multiple of hash_block_tokens, above 0".into());
        }
        if self.seed.len() > 255 || self.lookahead_tokens > 64 {
            return Err("seed must hold at most 255 bytes, lookahead_tokens be at most 64".into());
        }
        Ok(())
    }

    /// The hash of every full stored block of `tokens`, of at most `blocks` from the
    /// prompt's start, in order. A block whose lookahead tokens the prompt does not have
    /// yet has no hash, as in the engine.
    pub fn block_hashes(&self, tokens: &[u32], blocks: usize) -> Vec<Hash> {
        let (hash_block, block) = (self.hash_block_tokens as usize, self.block_tokens as usize);
        let lookahead = self.lookahead_tokens as usize;
        if hash_block == 0 || block == 0 || block % hash_block != 0 {
            return Vec::new();
        }
        let hashed = tokens.len().saturating_sub(lookahead) / block * block;
        let hashed = hashed.min(blocks.saturating_mul(block));
        let mut link = self.digest(|buf| self.write_seed(buf));
        let mut buf = Vec::with_capacity(64 + 5 * (hash_block + lookahead));
        let mut hashes = Vec::with_capacity(hashed / block);
        for end in (hash_block..=hashed).step_by(hash_block) {
            let (tokens, ahead) = (
                &tokens[end - hash_block..end],
                &tokens[end..end + lookahead],
            );
            buf.clear();
            match self.hash {
                HashAlgo::Sha256 => pickle::block(&mut buf, &link, tokens, ahead),
                HashAlgo::Sha256Cbor => cbor::block(&mut buf, &link, tokens, ahead),
            }
            link = Sha256::digest(&buf).into();
            if end % block == 0 {
                hashes.push(link);
            }
        }
        hashes
    }

    /// The key of the block hashed `hash`.
    pub fn key(&self, hash: &Hash) -> String {
        let mut key = String::with_capacity(self.key_prefix.len() + 1 + 2 * hash.len());
        key.push_str(&self.key_prefix);
        key.push('@');
        super::keys::push_hex(&mut key, hash);
        key
    }

    /// The keys of `block_hashes`.
    pub fn block_keys(&self, tokens: &[u32], blocks: usize) -> Vec<String> {
        let hashes = self.block_hashes(tokens, blocks);
        hashes.iter().map(|hash| self.key(hash)).collect()
    }

    fn write_seed(&self, buf: &mut Vec<u8>) {
        match self.hash {
            HashAlgo::Sha256 => pickle::text(buf, &self.seed),
            HashAlgo::Sha256Cbor => cbor::text(buf, &self.seed),
        }
    }

    fn digest(&self, write: impl FnOnce(&mut Vec<u8>)) -> Hash {
        let mut buf = Vec::new();
        write(&mut buf);
        Sha256::digest(&buf).into()
    }
}

/// A block hash as vLLM's KV events carry it by default
/// (`VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`): its low 64 bits.
#[cfg(test)]
fn event_hash(hash: &Hash) -> u64 {
    u64::from_be_bytes(hash[24..].try_into().expect("8 bytes"))
}

/// `pickle.dumps(x, protocol=5)` of what vLLM hashes: `(parent, tokens, extra)`, the
/// parent 32 bytes, the tokens a tuple of ints, and `extra` None, or `(None, *lookahead)`.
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
            0x1_0000..=0x7fff_ffff => {
                buf.push(b'J');
                buf.extend_from_slice(&value.to_le_bytes());
            }
            // LONG1: past a signed 32 bits, five bytes of two's complement.
            _ => {
                buf.extend_from_slice(&[0x8a, 5]);
                buf.extend_from_slice(&value.to_le_bytes());
                buf.push(0);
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

    pub(super) fn block(buf: &mut Vec<u8>, parent: &[u8; 32], tokens: &[u32], ahead: &[u32]) {
        framed(buf, |buf| {
            buf.extend_from_slice(&[b'C', 32]);
            buf.extend_from_slice(parent);
            buf.push(MEMOIZE);
            tuple(buf, tokens.len(), |buf| {
                tokens.iter().for_each(|&token| int(buf, token));
            });
            if ahead.is_empty() {
                buf.push(NONE);
            } else {
                tuple(buf, 1 + ahead.len(), |buf| {
                    buf.push(NONE);
                    ahead.iter().for_each(|&token| int(buf, token));
                });
            }
            buf.extend_from_slice(&[0x87, MEMOIZE]);
        });
    }

    pub(super) fn text(buf: &mut Vec<u8>, text: &str) {
        framed(buf, |buf| {
            match u8::try_from(text.len()) {
                Ok(len) => buf.extend_from_slice(&[0x8c, len]),
                Err(_) => {
                    buf.push(b'X');
                    buf.extend_from_slice(&(text.len() as u32).to_le_bytes());
                }
            }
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

    pub(super) fn block(buf: &mut Vec<u8>, parent: &[u8; 32], tokens: &[u32], ahead: &[u32]) {
        head(buf, ARRAY, 3);
        head(buf, BYTES, parent.len() as u64);
        buf.extend_from_slice(parent);
        head(buf, ARRAY, tokens.len() as u64);
        tokens
            .iter()
            .for_each(|&token| head(buf, UINT, token.into()));
        if ahead.is_empty() {
            buf.push(NULL);
        } else {
            head(buf, ARRAY, 1 + ahead.len() as u64);
            buf.push(NULL);
            ahead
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
    /// `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`: `hash_block_tokens` and the
    /// two SHA-256 hash functions for the chain, the connector's `PoolKey` for the key.
    const VECTORS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kv_storage/vllm_store_keys.jsonl"
    ));

    /// Keys a DeepSeek-V4.1-Flash engine wrote, of the same image: four prompts whose
    /// blocks the Mooncake Store of four prefill rank servers on MI355X held under these
    /// keys, with the hashes the engines' KV events carried of the blocks.
    const ENGINE_VECTORS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kv_storage/vllm_store_keys_dsv41.jsonl"
    ));

    fn cases(vectors: &str) -> impl Iterator<Item = (String, VllmBlockRule, Vec<u32>, Value)> + '_ {
        vectors.lines().map(|line| {
            let case: Value = serde_json::from_str(line).unwrap();
            let rule = [
                "key_prefix",
                "hash",
                "seed",
                "hash_block_tokens",
                "block_tokens",
            ];
            let rule: serde_json::Map<String, Value> = rule
                .iter()
                .chain(&["lookahead_tokens"])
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

    /// The cases of `vectors` whose keys and event hashes the rule gives; all of them.
    fn checked(vectors: &str) -> usize {
        let mut checked = 0;
        for (name, rule, tokens, case) in cases(vectors) {
            rule.check().unwrap();
            let hashes = rule.block_hashes(&tokens, usize::MAX);
            let keys: Vec<String> = hashes.iter().map(|hash| rule.key(hash)).collect();
            let want: Vec<String> = serde_json::from_value(case["keys"].clone()).unwrap();
            assert_eq!(keys, want, "{name}");
            assert!(!keys.is_empty(), "{name}");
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
        // Both algorithms, either seed, hash blocks smaller than a block and a lookahead.
        assert_eq!(checked(VECTORS), 24);
    }

    /// DeepSeek-V4.1 as it runs: `sha256`, `PYTHONHASHSEED` 0, hash blocks of a block's
    /// 128 tokens, and the connector's `group:0` for the engine's fifth KV cache group.
    #[test]
    fn keys_are_a_running_engines() {
        assert_eq!(checked(ENGINE_VECTORS), 4);
        let (_, rule, _, _) = cases(ENGINE_VECTORS).next().unwrap();
        assert_eq!((rule.hash_block_tokens, rule.block_tokens), (128, 128));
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
        let ahead = VllmBlockRule {
            lookahead_tokens: 5,
            ..rule.clone()
        };
        assert_eq!(ahead.block_keys(&tokens[..260], usize::MAX).len(), 1);
        assert_eq!(ahead.block_keys(&tokens[..261], usize::MAX).len(), 2);
    }

    #[test]
    fn a_rule_is_checked() {
        let (_, good, _, _) = cases(VECTORS).next().unwrap();
        assert_eq!(good.check(), Ok(()));
        let seedless = r#"{"key_prefix": "m@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0",
            "hash_block_tokens": 16, "block_tokens": 16}"#;
        let seedless: VllmBlockRule = serde_json::from_str(seedless).unwrap();
        assert_eq!(
            (
                seedless.hash,
                seedless.seed.as_str(),
                seedless.lookahead_tokens
            ),
            (HashAlgo::Sha256, "vllm-none-hash", 0)
        );
        for bad in [
            VllmBlockRule {
                key_prefix: String::new(),
                ..good.clone()
            },
            VllmBlockRule {
                hash_block_tokens: 0,
                ..good.clone()
            },
            VllmBlockRule {
                hash_block_tokens: 12,
                ..good.clone()
            },
            VllmBlockRule {
                block_tokens: 0,
                ..good.clone()
            },
            VllmBlockRule {
                lookahead_tokens: 65,
                ..good.clone()
            },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
            assert!(bad.block_hashes(&[0; 512], 4).len() <= 4);
        }
        let unknown =
            r#"{"key_prefix": "m", "hash_block_tokens": 16, "block_tokens": 16, "salt": 1}"#;
        assert!(serde_json::from_str::<VllmBlockRule>(unknown).is_err());
    }

    /// `cargo test --release --lib kv_storage::vllm_keys::tests::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_keys_of_100k_tokens() {
        let tokens: Vec<u32> = (0..100_000u32).map(|i| (i * 7919) % 150_000).collect();
        for (name, rule, _, _) in
            cases(VECTORS).filter(|(name, ..)| name.ends_with("default-seed/hybrid-8-128"))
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
