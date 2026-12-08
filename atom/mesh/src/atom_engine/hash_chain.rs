// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The prompt block-hash chain ATOM's prefix cache keys a prompt's blocks by, hashed as
//! `atom/model_engine/prefix_hash.py` hashes it. A client that sends it with the prompt
//! (`RequestSpec.prompt_hash_chain`) spares ATOM's API process the hashing: it ships the
//! chain to the Core, which checks it against the prompt (fingerprint and sampled links)
//! and hashes the prompt itself when they differ.
//!
//! `tests/fixtures/prompt_hash_chain/chains.json` records the Python functions' chains
//! (`scripts/prompt_hash_chain_fixture.py`); the tests here must give the same.

use xxhash_rust::xxh64::xxh64;

use super::wire::pb;

/// `chained_block_hashes(tokens, block, 0, tokens.len() / block, -1)`, packed as
/// little-endian u64: each full block's hash, chained from the block before it. A
/// block hashes its ids as int64, little-endian, after its parent's hash; the first
/// has no parent. `block` is the engine's hash block size, in tokens.
pub fn block_hashes(tokens: &[u32], block: usize) -> Vec<u8> {
    if block == 0 {
        return Vec::new();
    }
    let mut hashes = Vec::with_capacity(8 * (tokens.len() / block));
    // One link's input: the parent's hash, then the block's ids.
    let mut link = vec![0u8; 8 + 8 * block];
    let mut parent = None;
    for ids in tokens.chunks_exact(block) {
        for (bytes, id) in link[8..].chunks_exact_mut(8).zip(ids) {
            // The int32 ATOM reads from the prompt's frame, widened.
            bytes.copy_from_slice(&i64::from(*id as i32).to_le_bytes());
        }
        let hash = match parent {
            None => xxh64(&link[8..], 0),
            Some(parent) => {
                link[..8].copy_from_slice(&u64::to_le_bytes(parent));
                xxh64(&link, 0)
            }
        };
        hashes.extend_from_slice(&hash.to_le_bytes());
        parent = Some(hash);
    }
    hashes
}

/// `prompt_fingerprint`: xxh64 of the ids as ATOM holds them, int32 in its own byte
/// order, which is little-endian wherever ATOM runs.
pub fn fingerprint(tokens: &[u32]) -> u64 {
    #[cfg(target_endian = "little")]
    return xxh64(bytemuck::cast_slice(tokens), 0);
    #[cfg(target_endian = "big")]
    return xxh64(&super::wire::token_frame(tokens), 0);
}

/// The chain a Submit carries for the text prompt `tokens`, hashed by `block` (the
/// instance's `prefix_hash_block_size`): the message, and its `hashes` buffer for the
/// sender to put in a frame. None when the instance names no block size. A prompt
/// that fills no block has a chain of no hashes, its fingerprint alone, as
/// `ship_prompt_hash_chain` would attach to it: every request of the instance then
/// ships its client's chain, and its API process hashes none.
pub fn prompt_hash_chain(tokens: &[u32], block: u32) -> Option<(pb::PromptHashChain, Vec<u8>)> {
    if block == 0 {
        return None;
    }
    let chain = pb::PromptHashChain {
        hash_block_size: block,
        cache_seed: None, // a text prompt's: no parent
        num_prompt_tokens: u32::try_from(tokens.len()).ok()?,
        fingerprint: fingerprint(tokens),
        hashes: None, // set where the buffer gets its frame
    };
    Some((chain, block_hashes(tokens, block as usize)))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    const CHAINS: &str = include_str!("../../tests/fixtures/prompt_hash_chain/chains.json");

    #[derive(Deserialize)]
    struct Fixture {
        multiplier: u64,
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        tokens: u64,
        salt: u64,
        modulus: u64,
        block: u32,
        hashes: Vec<u64>,
        fingerprint: u64,
    }

    fn fixture() -> Fixture {
        serde_json::from_str(CHAINS).unwrap()
    }

    /// The prompt the fixture's script generated for `case`.
    fn prompt(fixture: &Fixture, case: &Case) -> Vec<u32> {
        (0..case.tokens)
            .map(|i| ((i * fixture.multiplier + case.salt) % case.modulus) as u32)
            .collect()
    }

    fn unpacked(hashes: &[u8]) -> Vec<u64> {
        hashes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn the_chain_is_the_one_atom_hashes() {
        let fixture = fixture();
        assert!(fixture.cases.iter().any(|case| case.hashes.len() > 1000));
        for case in &fixture.cases {
            let tokens = prompt(&fixture, case);
            let name = format!("{} tokens by {}", case.tokens, case.block);
            let hashes = block_hashes(&tokens, case.block as usize);
            assert_eq!(
                hashes.len(),
                8 * (tokens.len() / case.block as usize),
                "{name}"
            );
            assert_eq!(unpacked(&hashes), case.hashes, "{name}");
            assert_eq!(fingerprint(&tokens), case.fingerprint, "{name}");
        }
    }

    #[test]
    fn a_submit_carries_the_chain_of_its_prompt() {
        let fixture = fixture();
        for case in &fixture.cases {
            let tokens = prompt(&fixture, case);
            let (chain, hashes) = prompt_hash_chain(&tokens, case.block).expect("a chain");
            assert_eq!(unpacked(&hashes), case.hashes);
            assert_eq!(
                chain,
                pb::PromptHashChain {
                    hash_block_size: case.block,
                    cache_seed: None,
                    num_prompt_tokens: case.tokens as u32,
                    fingerprint: case.fingerprint,
                    hashes: None,
                }
            );
        }
        // A prompt that fills no block: a chain of no hashes, with its fingerprint.
        let (chain, hashes) = prompt_hash_chain(&[1, 2, 3], 4).expect("a chain");
        assert!(hashes.is_empty());
        assert_eq!(
            (chain.num_prompt_tokens, chain.fingerprint, chain.hashes),
            (3, fingerprint(&[1, 2, 3]), None)
        );
        // An instance that names no block size is sent none.
        assert!(prompt_hash_chain(&[1, 2, 3], 0).is_none());
        assert!(block_hashes(&[1, 2, 3], 0).is_empty());
    }
}
