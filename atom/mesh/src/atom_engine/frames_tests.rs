// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! An engine_v1 message carried in an atom.grpc.v1 `Frames`, as a Session sends one.

use prost::Message as _;

use super::{
    grpc,
    wire::{self, pb, Inbound},
};

#[test]
fn a_session_frames_message_carries_one_engine_message() {
    // As ATOM sends a Completions over a Session: the message and its token buffer in one Frames.
    let completion = pb::Completion {
        seq_id: 3,
        completion_token_ids: Some(pb::BufferRef {
            frame: 1,
            offset: 0,
            nbytes: 8,
        }),
        ..Default::default()
    };
    let body = pb::envelope::Body::Completions(pb::Completions {
        items: vec![completion],
    });
    let sent = grpc::Frames {
        frames: wire::encode(body, vec![wire::token_frame(&[11, 12])]),
    };
    let received = grpc::Frames::decode(&sent.encode_to_vec()[..]).unwrap();

    let message = Inbound::decode(received.frames).unwrap();
    let pb::envelope::Body::Completions(batch) = &message.body else {
        panic!("decoded {:?}", message.body);
    };
    assert_eq!(batch.items[0].seq_id, 3);
    let ids = batch.items[0].completion_token_ids.as_ref();
    assert_eq!(message.tokens(ids).unwrap(), vec![11, 12]);
}
