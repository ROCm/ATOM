use std::collections::HashMap;

use serde_json::Value as Json;

use super::*;

/// Batches as ATOM publishes them; ATOM's tests/test_kv_events_mesh_samples.py produces
/// them again from its block manager and publisher and checks this file.
const SAMPLES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/kv_events/samples.jsonl"
));

/// Each sample decoded for a source with blocks of 4 tokens: its rank, then its events.
const EXPECTED: &str = r#"
startup_clear         | rank 0: cleared; host cleared
stored_root           | rank 0: stored 2
stored_child          | rank 0: stored 1 child
removed               | rank 0: removed 1; removed 1; removed 1
remote_kv_gpu         | rank 0: stored 2 child
multimodal_extra_keys | rank 0: drop namespace
dp_rank_2             | rank 2: stored 2
"#;

/// The payload decoded as the first of a source whose blocks hold `block_size` tokens.
fn decode_first(payload: &[u8], block_size: u32) -> Result<DecodedBatch, DecodeError> {
    decode(payload, &mut Followed::new(block_size))
}

/// The batch's rank, the events of its device tier, those of its host tier, each marked
/// `host`, and its drops.
fn render(batch: &DecodedBatch) -> String {
    let event = |event: &KvEvent| match event {
        KvEvent::Stored { parent, blocks } => {
            let child = if parent.is_some() { " child" } else { "" };
            format!("stored {}{child}", blocks.len())
        }
        KvEvent::Removed { hashes } => format!("removed {}", hashes.len()),
        KvEvent::Cleared => "cleared".into(),
    };
    let events = batch.events.iter().map(event);
    let host = batch.host.iter().map(|e| format!("host {}", event(e)));
    let dropped = batch
        .dropped
        .iter()
        .map(|reason| format!("drop {reason:?}"));
    let rank = batch.dp_rank.map_or("-".into(), |rank| rank.to_string());
    let parts: Vec<String> = events.chain(host).chain(dropped).collect();
    format!("rank {rank}: {}", parts.join("; ")).to_lowercase()
}

fn unhex(hex: &str) -> Vec<u8> {
    let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
    (0..hex.len()).step_by(2).map(byte).collect()
}

/// Hashes, parent and tokens of each event.
type Keys = Vec<(Vec<u64>, Option<u64>, Vec<u64>)>;

fn decoded_keys(batch: &DecodedBatch) -> Keys {
    let keys = |event: &KvEvent| match event {
        KvEvent::Stored { parent, blocks } => (
            blocks.iter().map(|block| block.hash.0).collect(),
            parent.map(|hash| hash.0),
            blocks
                .iter()
                .flat_map(|block| block.tokens.iter().map(|&token| token.into()))
                .collect(),
        ),
        KvEvent::Removed { hashes } => (hashes.iter().map(|hash| hash.0).collect(), None, vec![]),
        KvEvent::Cleared => Default::default(),
    };
    batch.events.iter().map(keys).collect()
}

/// The same, from the sample's events written as JSON.
fn input_keys(events: &Json) -> Keys {
    let hash = |value: &Json| {
        value
            .as_u64()
            .unwrap_or_else(|| value.as_i64().unwrap() as u64)
    };
    let keys = |event: &Json| {
        let list = |field: &str| event[field].as_array().cloned().unwrap_or_default();
        let parent = Some(&event["parent_block_hash"]).filter(|parent| !parent.is_null());
        (
            list("block_hashes").iter().map(hash).collect(),
            parent.map(hash),
            list("token_ids")
                .iter()
                .map(|t| t.as_u64().unwrap())
                .collect(),
        )
    };
    events.as_array().unwrap().iter().map(keys).collect()
}

#[test]
fn atom_samples_decode_as_specified() {
    let samples: HashMap<String, Json> = SAMPLES
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .map(|sample| (sample["name"].as_str().unwrap().to_string(), sample))
        .collect();
    let expected: Vec<_> = EXPECTED
        .lines()
        .filter_map(|line| line.split_once('|'))
        .collect();
    assert_eq!(expected.len(), samples.len(), "unchecked samples");
    for (name, want) in expected {
        let sample = &samples[name.trim()];
        let batch = decode_first(&unhex(sample["payload"].as_str().unwrap()), 4).unwrap();
        assert_eq!(render(&batch), want.trim(), "{name}");
        if batch.dropped.is_empty() {
            assert_eq!(
                decoded_keys(&batch),
                input_keys(&sample["events"]),
                "{name}"
            );
        }
    }
}

/// Batches a native vLLM worker published (8d0f05a0c, MiniMax-M3.1, blocks of 128).
const VLLM_SAMPLES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/kv_events/vllm_samples.jsonl"
));

#[test]
fn vllm_samples_decode() {
    let rendered: Vec<String> = VLLM_SAMPLES
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .map(|sample| {
            let payload = unhex(sample["payload"].as_str().unwrap());
            let batch = decode_first(&payload, 128).unwrap();
            format!("{} | {}", sample["name"].as_str().unwrap(), render(&batch))
        })
        .collect();
    assert_eq!(
        rendered,
        [
            "stored_child | rank 0: stored 4 child",
            "cleared_then_stored_root | rank 0: cleared; stored 26; host cleared",
        ]
    );
}

/// Batches a DeepSeek-V4.1-Flash prefill rank published: vLLM 8a13616, DP rank 1 of four
/// rank servers, blocks of 128 tokens, seq 0 to 5 of its stream, two chat sessions of
/// three turns each. A rank with vLLM's defaults publishes its full-attention group
/// alone, the fifth of six.
const VLLM_DSV41_CAPTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/kv_events/vllm_dsv41_capture.jsonl"
));

/// A rank's stream as it came is followed whole: the first store names group 4, every
/// block is kept and none dropped, and each turn's store is chained to the last block of
/// the turn before.
#[test]
fn a_captured_dsv41_stream_is_followed_whole() {
    let mut followed = Followed::new(128);
    let batches: Vec<(String, DecodedBatch)> = VLLM_DSV41_CAPTURE
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .map(|sample| {
            let payload = unhex(sample["payload"].as_str().unwrap());
            let batch = decode(&payload, &mut followed).unwrap();
            (sample["name"].as_str().unwrap().to_string(), batch)
        })
        .collect();
    let rendered: Vec<String> = batches
        .iter()
        .map(|(name, batch)| format!("{name} | {}", render(batch)))
        .collect();
    assert_eq!(
        rendered,
        [
            "session_a_turn_1 | rank 1: stored 7",
            "session_a_turn_2 | rank 1: stored 4 child",
            "session_a_turn_3 | rank 1: stored 4 child",
            "session_b_turn_1 | rank 1: stored 7",
            "session_b_turn_2 | rank 1: stored 4 child",
            "session_b_turn_3 | rank 1: stored 4 child",
        ]
    );
    assert_eq!(followed.group(), Some(4));
    let keys: Vec<Keys> = batches.iter().map(|(_, b)| decoded_keys(b)).collect();
    for turns in keys.chunks(3) {
        for (before, turn) in turns.iter().zip(&turns[1..]) {
            let (hashes, _, _) = &before[0];
            let (_, parent, tokens) = &turn[0];
            assert_eq!(*parent, hashes.last().copied());
            assert_eq!(tokens.len(), 4 * 128);
        }
    }
}

/// Batches of DeepSeek-V4.1 on vLLM 8a13616 that no rank sent: packed by vLLM's own event
/// structs with the fields its block pool, cache manager and host-memory tier set, for
/// what the capture above has none of. Six KV cache groups, blocks of 32, 32, 32, 32, 128
/// and 8 tokens, the full-attention group the fifth: stores and removals of the other
/// groups, which a rank publishes only with `swa_bounded_replay` off, an eviction, and
/// the host-memory tier. Once with the full-attention group's kind `mla_attention`, as
/// captured, once `full_attention`.
const VLLM_DSV41_SAMPLES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/kv_events/vllm_dsv41_samples.jsonl"
));

/// A source's samples of one full-attention kind, decoded in order.
fn dsv41(kind: &str, followed: &mut Followed) -> Vec<String> {
    VLLM_DSV41_SAMPLES
        .lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .filter(|sample| sample["full_attention_kind"] == kind)
        .map(|sample| {
            let batch = decode(&unhex(sample["payload"].as_str().unwrap()), followed).unwrap();
            let name = sample["name"].as_str().unwrap().replace(kind, "");
            format!("{name} | {}", render(&batch))
        })
        .collect()
}

/// Of a hybrid model only the full-attention group is followed, whichever its index: the
/// first group a store names with a full-attention kind. Its removals name no kind, and
/// are told from the other groups' by their group.
#[test]
fn a_hybrid_models_full_attention_group_is_followed() {
    for kind in ["mla_attention", "full_attention"] {
        let mut followed = Followed::new(128);
        assert_eq!(followed.group(), None);
        assert_eq!(
            dsv41(kind, &mut followed),
            [
                "prefill_step_ | rank 0: stored 2; drop group; drop group",
                "next_turn_ | rank 0: stored 1 child; drop group; drop group",
                "eviction_ | rank 0: removed 1",
                "host_store_ | rank 0: removed 1; host stored 1 child",
                "host_removal_ | rank 0: host removed 1",
            ],
            "{kind}"
        );
        assert_eq!(followed.group(), Some(4), "{kind}");
    }
}

/// The group followed is group 0 until a store names another: of a full-attention kind
/// and of blocks of the source's size. Then it stays, whatever kinds later stores name.
#[test]
fn the_group_followed_is_named_by_the_first_full_attention_store_of_the_sources_blocks() {
    let stored = |group: u32, kind: &str, size: usize| {
        let tokens = vec!["7"; size].join(", ");
        format!(
            r#"{{"type": "BlockStored", "block_hashes": [{group}], "token_ids": [{tokens}], "block_size": {size}, "group_idx": {group}, "kv_cache_spec_kind": "{kind}"}}"#
        )
    };
    let removed = |group: u32| {
        format!(r#"{{"type": "BlockRemoved", "block_hashes": [9], "group_idx": {group}}}"#)
    };
    let mut followed = Followed::new(4);
    let mut step = |events: &[String]| {
        let batch = format!("[1.0, [{}], 0]", events.join(", "));
        let batch = decode(&encode(&batch), &mut followed).unwrap();
        (render(&batch), followed.group())
    };
    // No store has named a kind: group 0 is followed, as ATOM's.
    assert_eq!(
        step(&[removed(0), removed(3)]),
        ("rank 0: removed 1; drop group".into(), None)
    );
    // A sliding-window group, and a full-attention one whose blocks are another size,
    // name nothing; the next full-attention group of the source's blocks does.
    assert_eq!(
        step(&[
            stored(0, "sliding_window", 4),
            stored(5, "full_attention", 2),
            stored(3, "full_attention", 4),
            stored(2, "mla_attention", 4),
        ]),
        (
            "rank 0: stored 1; drop group; drop group; drop group".into(),
            Some(3)
        )
    );
    // Its removals are followed now, group 0's no longer.
    assert_eq!(
        step(&[removed(3), removed(0), stored(0, "full_attention", 4)]),
        ("rank 0: removed 1; drop group; drop group".into(), Some(3))
    );
    // A full-attention group 0 whose blocks are another size is of the group followed
    // until another is named, and dropped for its size.
    let other_size = decode_json(
        &format!("[1.0, [{}], 0]", stored(0, "full_attention", 2)),
        4,
    );
    assert_eq!(render(&other_size.unwrap()), "rank 0: drop blocksize");
}

/// A batch is judged as it is applied, not as it arrives. One held behind a replay was
/// opened before the batches replayed: its removal is of the group their store names.
/// That it clears is known as it arrives, whatever the group. A source that starts over
/// names its group anew.
#[test]
fn a_batch_is_judged_as_it_is_applied() {
    let store = r#"[1.0, [{"type": "BlockStored", "block_hashes": [11], "token_ids": [1, 2, 3, 4], "block_size": 4, "group_idx": 4, "kv_cache_spec_kind": "mla_attention"}], 0]"#;
    let removal = r#"[2.0, [{"type": "BlockRemoved", "block_hashes": [11], "group_idx": 4}, {"type": "AllBlocksCleared"}], 0]"#;
    let mut followed = Followed::new(4);
    // The later batch arrives first, and is held.
    let held = open(&encode(removal), &followed).unwrap();
    let replayed = open(&encode(store), &followed).unwrap();
    assert!(held.clears() && !replayed.clears());
    // Judged as it arrived, the removal would be of no group followed.
    let at_once = held.clone().judge(&mut Followed::new(4));
    assert_eq!(
        render(&at_once),
        "rank 0: cleared; host cleared; drop group"
    );
    assert_eq!(render(&replayed.judge(&mut followed)), "rank 0: stored 1");
    assert_eq!(
        render(&held.judge(&mut followed)),
        "rank 0: removed 1; cleared; host cleared"
    );
    assert_eq!(followed.group(), Some(4));
    followed.start_over();
    assert_eq!(followed.group(), None);
}

/// A batch written as JSON, encoded as msgpack.
pub(crate) fn encode(batch: &str) -> Vec<u8> {
    let mut payload = Vec::new();
    let batch = rmpv::ext::to_value(serde_json::from_str::<Json>(batch).unwrap()).unwrap();
    rmpv::encode::write_value(&mut payload, &batch).unwrap();
    payload
}

fn decode_json(batch: &str, block_size: u32) -> Result<DecodedBatch, DecodeError> {
    decode_first(&encode(batch), block_size)
}

/// What is kept of the device tier's stores: those of the tier, the full-attention group,
/// the plain namespace and the source's block size. A clear that names no tier is of every
/// tier, the host tier's too.
#[test]
fn a_device_store_is_kept_by_its_tier_group_namespace_and_block_size() {
    let stored = |fields: &str| {
        let event = r#"{"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 2, 3, 4]"#;
        format!(r#"[1.0, [{event}, "block_size": 4{fields}}}], 0]"#)
    };
    for (fields, want) in [
        (r#", "medium": "GPU""#, "rank 0: stored 1"),
        (r#", "medium": "DISK""#, "rank 0: drop tier"),
        (r#", "group_idx": 1"#, "rank 0: drop group"),
        (
            r#", "kv_cache_spec_kind": "sliding_window""#,
            "rank 0: drop group",
        ),
        (
            r#", "kv_cache_spec_kind": "sliding_window_mla""#,
            "rank 0: drop group",
        ),
        (
            r#", "kv_cache_spec_kind": "mla_attention""#,
            "rank 0: stored 1",
        ),
        (
            r#", "kv_cache_spec_kind": "sink_full_attention""#,
            "rank 0: stored 1",
        ),
        (r#", "lora_name": "adapter""#, "rank 0: drop namespace"),
        (
            r#", "extra_keys": [null], "lora_id": null"#,
            "rank 0: stored 1",
        ),
        (r#", "parent_block_hash": -1"#, "rank 0: stored 1 child"),
    ] {
        let batch = decode_json(&stored(fields), 4).unwrap();
        assert_eq!(render(&batch), want, "{fields}");
    }
    let other_size = decode_json(&stored(""), 8).unwrap();
    assert_eq!(render(&other_size), "rank 0: drop blocksize");
    let parent = decode_json(&stored(r#", "parent_block_hash": -1"#), 4).unwrap();
    assert!(matches!(
        &parent.events[0],
        KvEvent::Stored {
            parent: Some(EngineHash(u64::MAX)),
            ..
        }
    ));
    let negative = r#"[1.0, [{"type": "BlockRemoved", "block_hashes": [-1]}]]"#;
    assert_eq!(
        decode_json(negative, 4).unwrap().events,
        vec![KvEvent::Removed {
            hashes: vec![EngineHash(u64::MAX)]
        }]
    );
    let cleared =
        r#"[1.0, [{"type": "AllBlocksCleared", "medium": "DISK"}, {"type": "AllBlocksCleared"}]]"#;
    assert_eq!(
        render(&decode_json(cleared, 4).unwrap()),
        "rank -: cleared; host cleared; drop tier"
    );
}

/// A removal and a clear of the shared tier go to `shared`, never to the device tier's
/// events.
#[test]
fn the_shared_tier_is_removed_and_cleared_apart_from_the_device_tier() {
    let batch = r#"[1.0, [{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU_SHARED"},
        {"type": "AllBlocksCleared", "medium": "GPU_SHARED"}, {"type": "AllBlocksCleared"}]]"#;
    let batch = decode_json(batch, 4).unwrap();
    let removed = KvEvent::Removed {
        hashes: vec![EngineHash(1)],
    };
    assert_eq!(batch.shared, vec![removed, KvEvent::Cleared]);
    assert_eq!(render(&batch), "rank -: cleared; host cleared");
}

/// The host tier is a rank's own host memory: `CPU`, `HOST`, `HOST_PINNED` or
/// `CPU_PINNED`, and not the objects of a store or a pool it reads, which an `ownership` or
/// a `REMOTE` locality marks. Its stores carry their tokens, or none, and then name their
/// blocks by hash alone; the group, namespace and block size of a store count as on the
/// device tier. Its events go to `host`, never to the device tier's; a clear that names
/// no tier goes to both.
#[test]
fn the_host_tier_is_decoded_apart_from_the_device_tier() {
    let stored = |fields: &str| {
        let event = r#"{"type": "BlockStored", "block_hashes": [1], "block_size": 4"#;
        format!(r#"[1.0, [{event}{fields}}}], 0]"#)
    };
    let tokens = r#", "token_ids": [1, 2, 3, 4]"#;
    for (fields, want) in [
        (format!(r#", "medium": "CPU"{tokens}"#), "host stored 1"),
        (
            format!(r#", "medium": "HOST"{tokens}, "parent_block_hash": 7"#),
            "host stored 1 child",
        ),
        (
            format!(r#", "medium": "HOST_PINNED"{tokens}, "locality": "LOCAL""#),
            "host stored 1",
        ),
        // No tokens: the block is named by its hash alone.
        (
            r#", "medium": "CPU", "token_ids": []"#.to_string(),
            "host stored 1",
        ),
        (r#", "medium": "CPU""#.to_string(), "host stored 1"),
        (
            format!(r#", "medium": "CPU_PINNED"{tokens}"#),
            "host stored 1",
        ),
        // A store's or a pool's objects: a secondary tier's, and one off the rank's node.
        (
            format!(r#", "medium": "CPU"{tokens}, "ownership": "umbp""#),
            "drop storage",
        ),
        (
            format!(r#", "medium": "CPU"{tokens}, "locality": "REMOTE""#),
            "drop storage",
        ),
        // A tier's name is matched as written: vLLM's Mooncake Store connector's `cpu`
        // is not the host tier.
        (format!(r#", "medium": "cpu"{tokens}"#), "drop tier"),
        // As on the device tier.
        (
            format!(r#", "medium": "CPU"{tokens}, "group_idx": 1"#),
            "drop group",
        ),
        (
            format!(r#", "medium": "CPU"{tokens}, "lora_name": "adapter""#),
            "drop namespace",
        ),
        (
            r#", "medium": "CPU", "token_ids": [1, 2, 3]"#.to_string(),
            "drop decode",
        ),
    ] {
        let batch = decode_json(&stored(&fields), 4).unwrap();
        assert_eq!(render(&batch), format!("rank 0: {want}"), "{fields}");
        assert!(batch.events.is_empty(), "{fields}");
    }
    let other_size = decode_json(&stored(&format!(r#", "medium": "CPU"{tokens}"#)), 8);
    assert_eq!(render(&other_size.unwrap()), "rank 0: drop blocksize");
    let named = decode_json(&stored(r#", "medium": "CPU", "token_ids": []"#), 4).unwrap();
    let block = StoredBlock {
        hash: EngineHash(1),
        tokens: Arc::from([]),
    };
    let named_by_hash = KvEvent::Stored {
        parent: None,
        blocks: vec![block],
    };
    assert_eq!(named.host, vec![named_by_hash]);
    // The tier's removal and its clear, then a clear that names no tier: of every tier,
    // it is among the host tier's events where it came. The device tier's own is not.
    let batch = r#"[1.0, [{"type": "BlockRemoved", "block_hashes": [1], "medium": "CPU", "locality": "LOCAL"},
        {"type": "AllBlocksCleared", "medium": "CPU"}, {"type": "AllBlocksCleared"},
        {"type": "BlockStored", "block_hashes": [2], "block_size": 4, "medium": "CPU"},
        {"type": "AllBlocksCleared", "medium": "GPU"}]]"#;
    let batch = decode_json(batch, 4).unwrap();
    assert_eq!(
        render(&batch),
        "rank -: cleared; cleared; host removed 1; host cleared; host cleared; host stored 1"
    );
}

#[test]
fn malformed_input_fails_the_batch_or_drops_the_event() {
    assert!(decode_first(&[0xc1], 4).is_err());
    for batch in ["1", "[1.0]", r#"{"ts": 1.0}"#, "[1.0, [], -1]"] {
        assert!(decode_json(batch, 4).is_err(), "{batch}");
    }
    let batch = decode_json(
        r#"[1.0, [{"type": "BlockStored", "block_hashes": [1, 2], "token_ids": [1, 2, 3, 4, 5, 6, 7], "block_size": 4},
            {"type": "BlockStored", "block_hashes": ["1"], "token_ids": [1, 2, 3, 4], "block_size": 4},
            {"type": "BlockRemoved", "block_hashes": [1], "medium": 1},
            {"type": "BlockTransferred", "block_hashes": [1]},
            ["BlockRemoved", [1], "GPU", 0], "not an event"]]"#,
        4,
    );
    let decode = ["drop decode"; 6].join("; ");
    assert_eq!(render(&batch.unwrap()), format!("rank -: {decode}"));
}

/// Decoding the batches ATOM publishes: a decode step's, one block of 16 tokens an event,
/// and a prefill step's, one event of many blocks. `KV_BENCH_EVENTS` (96) and
/// `KV_BENCH_BLOCKS` (512) size them.
/// `cargo test --release --lib kv_events::wire::tests::bench -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_decode() {
    let size = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |value| value.parse().unwrap())
    };
    let stored = |first: u64, blocks: u64| {
        let hashes: Vec<String> = (first..first + blocks)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_string())
            .collect();
        let tokens: Vec<String> = (first * 16..(first + blocks) * 16)
            .map(|token| (token % 150_000).to_string())
            .collect();
        format!(
            r#"{{"type": "BlockStored", "block_hashes": [{}], "parent_block_hash": {first}, "token_ids": [{}], "block_size": 16, "lora_id": null, "medium": "GPU", "lora_name": null, "token_offset": 0}}"#,
            hashes.join(", "),
            tokens.join(", ")
        )
    };
    for (step, events, blocks) in [
        ("decode", size("KV_BENCH_EVENTS", 96), 1),
        ("prefill", 1, size("KV_BENCH_BLOCKS", 512)),
    ] {
        let batch: Vec<String> = (0..events as u64)
            .map(|event| stored(event * blocks as u64, blocks as u64))
            .collect();
        let payload = encode(&format!("[1.0, [{}], 0]", batch.join(", ")));
        let mut samples: Vec<_> = (0..2000)
            .map(|_| {
                let started = std::time::Instant::now();
                assert_eq!(decode_first(&payload, 16).unwrap().events.len(), events);
                started.elapsed()
            })
            .collect();
        samples.sort();
        let (p50, p99) = (samples[1000], samples[1980]);
        println!(
            "{step} step, {events} events of {blocks} blocks, {} bytes: p50 {p50:?}, p99 {p99:?}; {:?} an event",
            payload.len(),
            p50 / events as u32
        );
    }
}
