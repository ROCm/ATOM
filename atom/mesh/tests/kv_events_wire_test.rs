//! The KV event decoder as another crate calls it: `mesh::kv_events::wire::decode` reads
//! one payload on its own, given the block size of its source. A change of its path or
//! signature fails this file's build.

use mesh::kv_events::{
    model::{DropReason, KvEvent},
    wire::{decode, DecodeError, DecodedBatch},
};
use serde_json::Value as Json;

/// The signature callers are written against.
const DECODE: fn(&[u8], u32) -> Result<DecodedBatch, DecodeError> = decode;

fn payloads(samples: &str) -> Vec<(String, Vec<u8>)> {
    let unhex = |hex: &str| -> Vec<u8> {
        let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
        (0..hex.len()).step_by(2).map(byte).collect()
    };
    samples
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .map(|sample| {
            let name = sample["name"].as_str().unwrap().to_string();
            (name, unhex(sample["payload"].as_str().unwrap()))
        })
        .collect()
}

/// (blocks stored, hashes removed, clears, drop reasons) of a batch.
fn counts(batch: &DecodedBatch) -> (usize, usize, usize, Vec<DropReason>) {
    let (mut stored, mut removed, mut clears) = (0, 0, 0);
    for event in &batch.events {
        match event {
            KvEvent::Stored { blocks, .. } => stored += blocks.len(),
            KvEvent::Removed { hashes } => removed += hashes.len(),
            KvEvent::Cleared => clears += 1,
        }
    }
    (stored, removed, clears, batch.dropped.clone())
}

/// ATOM's batches, whose events name no group, decode each on its own.
#[test]
fn atom_batches_decode_one_by_one() {
    let samples = payloads(include_str!("fixtures/kv_events/samples.jsonl"));
    let decoded: Vec<_> = samples
        .iter()
        .map(|(name, payload)| {
            let batch = DECODE(payload, 4).unwrap();
            (name.as_str(), batch.dp_rank, counts(&batch))
        })
        .collect();
    assert_eq!(
        decoded,
        [
            ("startup_clear", Some(0), (0, 0, 1, vec![])),
            ("stored_root", Some(0), (2, 0, 0, vec![])),
            ("stored_child", Some(0), (1, 0, 0, vec![])),
            ("removed", Some(0), (0, 3, 0, vec![])),
            ("remote_kv_gpu", Some(0), (2, 0, 0, vec![])),
            (
                "multimodal_extra_keys",
                Some(0),
                (0, 0, 0, vec![DropReason::Namespace])
            ),
            ("dp_rank_2", Some(2), (2, 0, 0, vec![])),
            ("loaded_prefix", Some(0), (32, 0, 0, vec![])),
        ]
    );
    assert!(DECODE(&[0xc1], 4).is_err());
}

/// A native vLLM worker's batches name group 0 with its kind, and decode as well.
#[test]
fn vllm_batches_of_group_0_decode_one_by_one() {
    let samples = payloads(include_str!("fixtures/kv_events/vllm_samples.jsonl"));
    let decoded: Vec<_> = samples
        .iter()
        .map(|(_, payload)| counts(&decode(payload, 128).unwrap()))
        .collect();
    assert_eq!(decoded, [(4, 0, 0, vec![]), (26, 0, 1, vec![])]);
}

/// With no state of the stream, the one-shot decoder follows group 0 alone: every store
/// of DeepSeek-V4.1 on vLLM, whose full-attention group is its fifth, is dropped as
/// `group`. Following it takes the stream's state (`wire::open`, `OpenBatch::judge`).
#[test]
fn a_hybrid_models_batches_are_of_another_group_one_by_one() {
    let samples = payloads(include_str!("fixtures/kv_events/vllm_dsv41_capture.jsonl"));
    assert_eq!(samples.len(), 6);
    for (name, payload) in samples {
        let batch = decode(&payload, 128).unwrap();
        assert_eq!(counts(&batch), (0, 0, 0, vec![DropReason::Group]), "{name}");
    }
}
