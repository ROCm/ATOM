//! ATOM's Mooncake Store keys, `{namespace}/w{rank}of{world}/{digest}`, where the
//! digest of chunk `i` chains blake2b over the prompt's full chunks up to `i`, as
//! ATOM's `mooncake_store/keys.py` builds them.

use blake2b_simd::Params;

const DIGEST_BYTES: usize = 16;
const CHAIN_PERSON: &[u8] = b"atom-kv-chain-v1";
/// Present in a pool a late write may have corrupted; ATOM loads nothing from it.
pub const TAINT_KEY: &str = "atomkv/store-tainted";

/// Digests of every full chunk of a text prompt; a trailing partial chunk is left out.
pub fn chunk_chain(tokens: &[u32], chunk_tokens: usize) -> Vec<[u8; DIGEST_BYTES]> {
    if chunk_tokens == 0 {
        return Vec::new();
    }
    let start = Params::new()
        .hash_length(DIGEST_BYTES)
        .personal(CHAIN_PERSON)
        .to_state();
    let mut bytes = vec![0; chunk_tokens * 4];
    let mut link = [0; DIGEST_BYTES];
    tokens
        .chunks_exact(chunk_tokens)
        .map(|chunk| {
            for (to, token) in bytes.chunks_exact_mut(4).zip(chunk) {
                to.copy_from_slice(&token.to_le_bytes());
            }
            let digest = start.clone().update(&link).update(&bytes).finalize();
            link.copy_from_slice(digest.as_bytes());
            link
        })
        .collect()
}

/// The `chain_check` ATOM reports: the hex digest of tokens `0..chunk_tokens`.
pub fn chain_check(chunk_tokens: u32) -> String {
    let tokens: Vec<u32> = (0..chunk_tokens).collect();
    let mut check = String::new();
    for digest in chunk_chain(&tokens, chunk_tokens as usize) {
        push_hex(&mut check, &digest);
    }
    check
}

/// The key of each chunk of `chain` at ranks `0..ranks` of `world`, rank by rank, as ATOM's
/// lookup asks every rank and takes the shortest run. A store of one pool evicts a chunk's
/// objects of every rank together, so rank 0's keys alone agree with it except on a chunk
/// still being written, or whose put failed, at another rank, which counts as stored. Of
/// several pools, each holds, evicts and is tainted for the ranks that write to it alone.
pub fn rank_keys(
    namespace: &str,
    world: u32,
    ranks: u32,
    chain: &[[u8; DIGEST_BYTES]],
) -> Vec<String> {
    let mut keys = Vec::with_capacity(chain.len() * ranks as usize);
    for rank in 0..ranks {
        let prefix = format!("{namespace}/w{rank}of{world}/");
        for digest in chain {
            let mut key = String::with_capacity(prefix.len() + 2 * DIGEST_BYTES);
            key.push_str(&prefix);
            push_hex(&mut key, digest);
            keys.push(key);
        }
    }
    keys
}

pub(super) fn push_hex(to: &mut String, bytes: &[u8]) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for byte in bytes {
        to.push(DIGITS[usize::from(byte >> 4)].into());
        to.push(DIGITS[usize::from(byte & 15)].into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // From ATOM's keys.py, which tests/test_mooncake_store_offload.py asserts too:
    // chunk_hash_chain(range(n), n).hex(), and the chain of tokens (i * 7919) % 150000
    // for i in 0..53 in chunks of 16, and its chunk_keys at ranks 0 and 1 of 8.
    #[test]
    fn digests_are_atoms() {
        for (chunk_tokens, want) in [
            (16, "b4f719a070effaaae20d233b3341c77d"),
            (64, "a1aef9c4be290e35c90734297b3e6c8a"),
            (256, "368bbb8bdb74a66c980c2a9762fef7fa"),
        ] {
            assert_eq!(chain_check(chunk_tokens), want, "{chunk_tokens}");
        }
        assert_eq!(chain_check(0), "");
        let tokens: Vec<u32> = (0..53).map(|i| (i * 7919) % 150_000).collect();
        let namespace = "atomkv1-0123456789abcdef01234567";
        let chain = chunk_chain(&tokens, 16);
        let digests = [
            "48a73da894d8d0ef643123150b31991e",
            "a53c74ba1da5cce48218d8a3729dc7a1",
            "bdff5c9bb8a712526c9ad1e28caa2a8e",
        ];
        let at = |rank: u32| digests.map(|digest| format!("{namespace}/w{rank}of8/{digest}"));
        assert_eq!(rank_keys(namespace, 8, 1, &chain), at(0));
        assert_eq!(rank_keys(namespace, 8, 2, &chain), [at(0), at(1)].concat());
    }

    /// `cargo test --release --lib kv_storage::keys::tests::bench -- --ignored --nocapture`;
    /// `KV_BENCH_TOKENS` (100k) and `KV_BENCH_SAMPLES` (2000) size it.
    #[test]
    #[ignore]
    fn bench_keys_of_100k_tokens() {
        let size = |name: &str, default: usize| {
            std::env::var(name).map_or(default, |value| value.parse().unwrap())
        };
        let tokens: Vec<u32> = (0..size("KV_BENCH_TOKENS", 100_000) as u32)
            .map(|i| (i * 7919) % 150_000)
            .collect();
        let samples = (0..size("KV_BENCH_SAMPLES", 2000)).map(|_| {
            let started = std::time::Instant::now();
            let keys = rank_keys(
                "atomkv1-0123456789abcdef01234567",
                8,
                1,
                &chunk_chain(&tokens, 256),
            );
            assert_eq!(keys.len(), tokens.len() / 256);
            started.elapsed()
        });
        let mut samples: Vec<_> = samples.collect();
        samples.sort();
        let at = |q: f64| samples[(samples.len() as f64 * q) as usize];
        println!(
            "keys of {} tokens in chunks of 256: p50 {:?}, p99 {:?}",
            tokens.len(),
            at(0.5),
            at(0.99)
        );
    }
}
