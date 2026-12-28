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
startup_clear         | rank 0: cleared
stored_root           | rank 0: stored 2
stored_child          | rank 0: stored 1 child
removed               | rank 0: removed 3
remote_kv_gpu         | rank 0: stored 2 child
multimodal_extra_keys | rank 0: drop namespace
dp_rank_2             | rank 2: stored 2
loaded_prefix         | rank 0: stored 32
"#;

/// A payload opened and judged at once, as a batch applied the moment it arrives.
fn judged(payload: &[u8], followed: &mut Followed) -> Result<DecodedBatch, DecodeError> {
    Ok(open(payload, followed)?.judge(followed))
}

/// The payload decoded as the first of a source whose blocks hold `block_size` tokens.
fn decode_first(payload: &[u8], block_size: u32) -> Result<DecodedBatch, DecodeError> {
    judged(payload, &mut Followed::new(block_size))
}

fn render(batch: &DecodedBatch) -> String {
    let events = batch.events.iter().map(|event| match event {
        KvEvent::Stored { parent, blocks } => {
            let child = if parent.is_some() { " child" } else { "" };
            format!("stored {}{child}", blocks.len())
        }
        KvEvent::Removed { hashes } => format!("removed {}", hashes.len()),
        KvEvent::Cleared => "cleared".into(),
    });
    let dropped = batch
        .dropped
        .iter()
        .map(|reason| format!("drop {reason:?}"));
    let rank = batch.dp_rank.map_or("-".into(), |rank| rank.to_string());
    let parts: Vec<String> = events.chain(dropped).collect();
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
            "cleared_then_stored_root | rank 0: cleared; stored 26",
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
            let batch = judged(&payload, &mut followed).unwrap();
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
/// and 8 tokens, the full-attention group the fifth: stores and removals of a
/// sliding-window group, which a rank publishes only with `swa_bounded_replay` off, an
/// eviction, and the host-memory tier. The sixth group, the compressor's state, is not
/// prefix-cached and publishes nothing. Once with the full-attention group's kind
/// `mla_attention`, as captured, once `full_attention`.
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
            let batch = judged(&unhex(sample["payload"].as_str().unwrap()), followed).unwrap();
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
                "prefill_step_ | rank 0: stored 2; drop group",
                "next_turn_ | rank 0: stored 1 child; drop group; drop group",
                "eviction_ | rank 0: removed 1",
                "host_store_ | rank 0: removed 1; drop tier",
                "host_removal_ | rank 0: drop tier",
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
        let batch = judged(&encode(&batch), &mut followed).unwrap();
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

/// A store that is left out names no group: the first store of a stream, of a
/// full-attention kind and of the source's block size, is malformed, of a LoRA adapter or
/// of a multimodal prompt, and the group followed is the one the first store kept names,
/// in a later batch or in the same. The store left out is dropped for its own reason, as
/// one of the group followed is.
#[test]
fn a_store_that_is_left_out_names_no_group() {
    let stored = |group: u32, hash: u32, fields: &str| {
        format!(
            r#"{{"type": "BlockStored", "block_hashes": [{hash}], "token_ids": [1, 2, 3, 4], "block_size": 4, "group_idx": {group}, "kv_cache_spec_kind": "mla_attention"{fields}}}"#
        )
    };
    let batch = |events: &[String]| encode(&format!("[1.0, [{}], 0]", events.join(", ")));
    for (left_out, reason) in [
        // Seven tokens are not a block of 4 and its hash.
        (
            r#", "token_ids": [1, 2, 3, 4, 5, 6, 7]"#.to_string(),
            "decode",
        ),
        (r#", "block_hashes": ["11"]"#.into(), "decode"),
        (r#", "parent_block_hash": "11""#.into(), "decode"),
        (r#", "extra_keys": 1"#.into(), "decode"),
        (r#", "lora_name": "adapter""#.into(), "namespace"),
        (r#", "extra_keys": ["image"]"#.into(), "namespace"),
    ] {
        // serde_json keeps the last of a field given twice.
        let invalid = stored(2, 21, &left_out);
        let mut followed = Followed::new(4);
        let first = judged(&batch(std::slice::from_ref(&invalid)), &mut followed).unwrap();
        assert_eq!(
            render(&first),
            format!("rank 0: drop {reason}"),
            "{left_out}"
        );
        assert_eq!(followed.group(), None, "{left_out}");
        let second = judged(&batch(&[stored(4, 41, "")]), &mut followed).unwrap();
        assert_eq!(render(&second), "rank 0: stored 1", "{left_out}");
        assert_eq!(decoded_keys(&second)[0].0, [41], "{left_out}");
        assert_eq!(followed.group(), Some(4), "{left_out}");
        // Group 4 named, a store of group 2 is of another group, kept or not.
        let third = judged(&batch(&[invalid.clone(), stored(2, 22, "")]), &mut followed);
        assert_eq!(render(&third.unwrap()), "rank 0: drop group; drop group");

        // The same in one batch.
        let mut followed = Followed::new(4);
        let both = judged(&batch(&[invalid, stored(4, 41, "")]), &mut followed).unwrap();
        assert_eq!(
            render(&both),
            format!("rank 0: stored 1; drop {reason}"),
            "{left_out}"
        );
        assert_eq!(followed.group(), Some(4), "{left_out}");
    }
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
    assert_eq!(render(&at_once), "rank 0: cleared; drop group");
    assert_eq!(render(&replayed.judge(&mut followed)), "rank 0: stored 1");
    assert_eq!(
        render(&held.judge(&mut followed)),
        "rank 0: removed 1; cleared"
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

#[test]
fn only_the_device_tier_of_the_full_attention_group_is_followed() {
    let stored = |fields: &str| {
        let event = r#"{"type": "BlockStored", "block_hashes": [1], "token_ids": [1, 2, 3, 4]"#;
        format!(r#"[1.0, [{event}, "block_size": 4{fields}}}], 0]"#)
    };
    for (fields, want) in [
        (r#", "medium": "GPU""#, "rank 0: stored 1"),
        (r#", "medium": "CPU""#, "rank 0: drop tier"),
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
        r#"[1.0, [{"type": "AllBlocksCleared", "medium": "CPU"}, {"type": "AllBlocksCleared"}]]"#;
    assert_eq!(
        render(&decode_json(cleared, 4).unwrap()),
        "rank -: cleared; drop tier"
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

/// vLLM sends a block hash as an integer, `int.from_bytes(hash, "big") & (2**64 - 1)`,
/// or with `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0` as the hash's bytes. Both name one
/// block: a store in either form, its child and its removal in the other.
#[test]
fn a_hash_sent_as_bytes_is_the_hash_sent_as_an_integer() {
    use rmpv::Value;
    // A sha256 digest, a 16-byte and an 8-byte hash, and one shorter than 8 bytes.
    let digest: Vec<u8> = (1..=32).collect();
    let hashes = [
        (digest.clone(), 0x191a_1b1c_1d1e_1f20_u64),
        (digest[..16].to_vec(), 0x090a_0b0c_0d0e_0f10),
        (vec![0xff, 2, 3, 4, 5, 6, 7, 8], 0xff02_0304_0506_0708),
        (vec![0xab, 0xcd], 0xabcd),
    ];
    let event = |kind: &str, fields: Vec<(&str, Value)>| {
        let fields = [("type", Value::from(kind))].into_iter().chain(fields);
        Value::Map(fields.map(|(name, value)| (name.into(), value)).collect())
    };
    let batch_of = |events: Vec<Value>| {
        let mut payload = Vec::new();
        let batch = Value::Array(vec![1.0.into(), Value::Array(events), 0.into()]);
        rmpv::encode::write_value(&mut payload, &batch).unwrap();
        decode_first(&payload, 2).unwrap()
    };
    for (bytes, int) in hashes {
        let forms = [Value::Binary(bytes.clone()), Value::from(int)];
        let batches = forms.map(|hash| {
            batch_of(vec![
                event(
                    "BlockStored",
                    vec![
                        ("block_hashes", Value::Array(vec![hash.clone()])),
                        ("parent_block_hash", hash.clone()),
                        ("token_ids", Value::Array(vec![7.into(), 8.into()])),
                        ("block_size", 2.into()),
                    ],
                ),
                event(
                    "BlockRemoved",
                    vec![("block_hashes", Value::Array(vec![hash]))],
                ),
            ])
        });
        assert!(batches[0].dropped.is_empty(), "{bytes:?}");
        assert_eq!(batches[0], batches[1], "{bytes:?}");
        let KvEvent::Removed { hashes } = &batches[0].events[1] else {
            panic!("{:?}", batches[0].events);
        };
        assert_eq!(hashes[..], [EngineHash(int)], "{bytes:?}");
    }
    // No bytes are no hash.
    let empty = batch_of(vec![event(
        "BlockRemoved",
        vec![(
            "block_hashes",
            Value::Array(vec![Value::Binary(Vec::new())]),
        )],
    )]);
    assert_eq!(render(&empty), "rank 0: drop decode");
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

/// One batch of each routing event as ATOM publishes it, from DP rank 1; ATOM's
/// tests/test_kv_events_routing.py checks that it puts these bytes on the wire.
const BACKLOG_BATCH: &str = concat!(
    "93cb41da455014000000",
    "9185a474797065ae50726566696c6c4261636b6c6f67a46c656674cd04d2",
    "a8696e67657374656407aa726563656e745f69647392a3723162a27232",
    "a777616974696e6702",
    "01",
);
const REUSE_BATCH: &str = concat!(
    "93cb41da455014000000",
    "9183a474797065ab5072656669785265757365",
    "aa726571756573745f6964a27231a672657573656460",
    "01",
);

#[test]
fn routing_events_as_atom_publishes_them() {
    use crate::kv_events::model::{request_key, RoutingEvent};

    let batch = decode_first(&unhex(BACKLOG_BATCH), 16).unwrap();
    assert_eq!((batch.ts, batch.dp_rank), (1763000400.0, Some(1)));
    assert!(batch.events.is_empty() && batch.dropped.is_empty());
    let backlog = RoutingEvent::Backlog {
        left: 1234,
        ingested: 7,
        recent: vec![request_key("r1b"), request_key("r2")],
    };
    assert_eq!(batch.routing, [backlog]);
    let batch = decode_first(&unhex(REUSE_BATCH), 16).unwrap();
    let reuse = RoutingEvent::Reuse {
        request: request_key("r1"),
        reused: 96,
    };
    assert_eq!(batch.routing, std::slice::from_ref(&reuse));
    assert!(batch.events.is_empty() && batch.dropped.is_empty());

    // Beside block events; one that lacks a field, or holds another type, is dropped.
    let mixed = r#"[1.0, [{"type": "AllBlocksCleared"},
        {"type": "PrefixReuse", "request_id": "r1", "reused": 96},
        {"type": "PrefillBacklog", "left": 1},
        {"type": "PrefixReuse", "request_id": 4, "reused": 3}], 0]"#;
    let batch = decode_json(mixed, 4).unwrap();
    assert_eq!(batch.events, [KvEvent::Cleared]);
    assert_eq!(batch.routing, [reuse]);
    assert_eq!(batch.dropped, [DropReason::Decode, DropReason::Decode]);
}
