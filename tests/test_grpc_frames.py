# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Session's engine_v1 codec: a SubmitBatch decodes to what preprocess takes, each
buffer read through its ref, and the server's messages carry what a client reads."""

import array
import struct
from types import SimpleNamespace

import pytest

from atom.entrypoints.grpc import frames
from atom.model_engine import prefix_hash
from atom.model_engine.prefix_block_hashes import PrefixBlockHashes
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as pb
from atom.sampling_params import RequiredChannel

VERSION = frames.PROTOCOL_VERSION
# A P instance's kv_transfer_params_output shape, with every JSON kind.
KV = {
    "do_remote_prefill": True,
    "remote_block_ids": [3, 4, 5],
    "remote_engine_id": "p0",
    "ratio": 0.5,
    "first_token_id": None,
    "endpoint": {"host": "10.0.0.2", "ports": [1, -2]},
}


def le32(*ids: int) -> bytes:
    return struct.pack(f"<{len(ids)}i", *ids)


def le64(*ids: int) -> bytes:
    return struct.pack(f"<{len(ids)}q", *ids)


def ref(frame: int, nbytes: int, offset: int = 0) -> pb.BufferRef:
    return pb.BufferRef(frame=frame, offset=offset, nbytes=nbytes)


def submit(specs, *data: bytes, version: int = VERSION) -> list[bytes]:
    """A SubmitBatch built by hand: `specs`, then `data` as frames 1, 2, ..."""
    envelope = pb.Envelope(protocol_version=version, submit=pb.SubmitBatch())
    envelope.submit.requests.extend(specs)
    return [envelope.SerializeToString(), *data]


def json_value(obj) -> pb.Value:
    """`obj` as a client turning JSON into engine_v1 writes it."""
    kinds = {bool: "bool_value", int: "int_value", float: "float_value"}
    if obj is None:
        return pb.Value(null_value=True)
    if isinstance(obj, str):
        return pb.Value(string_value=obj)
    if type(obj) in kinds:
        return pb.Value(**{kinds[type(obj)]: obj})
    if isinstance(obj, list):
        return pb.Value(list_value=pb.ValueList(items=[json_value(i) for i in obj]))
    entries = [
        pb.MapEntry(key=pb.Value(string_value=k), value=json_value(v))
        for k, v in obj.items()
    ]
    return pb.Value(map_value=pb.ValueMap(entries=entries))


def envelope(message: list[bytes]) -> pb.Envelope:
    decoded = pb.Envelope.FromString(message[0])
    assert decoded.protocol_version == VERSION
    return decoded


def buffer(message: list[bytes], buffer_ref: pb.BufferRef, dtype: str) -> list:
    data = message[buffer_ref.frame][
        buffer_ref.offset : buffer_ref.offset + buffer_ref.nbytes
    ]
    return list(struct.unpack(f"<{len(data) // struct.calcsize(dtype)}{dtype}", data))


def test_a_submit_batch_decodes_to_what_preprocess_takes():
    channel = pb.RequiredChannel(after=[1, 2], opening=[3, 4], opens_at=2, end_ids=[9])
    sampling = pb.SamplingParams(
        temperature=0.6,
        top_k=20,
        top_p=0.95,
        max_tokens=77,
        ignore_eos=True,
        required_channel=channel,
        structured_reasoning_end="</think>",
    )
    spec = pb.RequestSpec(
        seq_id=(1 << 24) - 1,
        prompt_token_ids=ref(1, 16),
        sampling=sampling,
        stop_token_sequences=[
            pb.TokenIds(ids=[5, 6]),
            pb.TokenIds(),
            pb.TokenIds(ids=[7]),
        ],
        external_request_id="cmpl-1",
        kv_transfer_params=json_value(KV),
        data_parallel_rank=3,
        dp_session_id="s1",
        dp_parent_session_id="s0",
    )
    kind, [request] = frames.decode_client(submit([spec], le32(0, 5, 70000, 2**31 - 1)))
    assert kind == "submit"
    assert request == frames.SubmitRequest(
        seq_id=(1 << 24) - 1,
        prompt_token_ids=array.array("i", [0, 5, 70000, 2**31 - 1]),
        sampling={"temperature": 0.6, "top_k": 20, "top_p": 0.95, "max_tokens": 77},
        ignore_eos=True,
        structured={
            **frames.unstructured(),
            "required_channel": RequiredChannel((1, 2), (3, 4), 2, (9,)),
            "structured_reasoning_end": "</think>",
        },
        stop_token_sequences=[[5, 6], [7]],  # an empty one would match at once
        kv_transfer_params=KV,
        request_id="cmpl-1",
        data_parallel_rank=3,
        dp_session_id="s1",
        dp_parent_session_id="s0",
    )


def test_absent_sampling_fields_are_left_to_the_admission():
    specs = [
        pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 4)),
        pb.RequestSpec(
            seq_id=2, prompt_token_ids=ref(1, 4), sampling=pb.SamplingParams(n=0)
        ),
    ]
    _, items = frames.decode_client(submit(specs, le32(9)))
    # Absent, as Generate's Sampling leaves them: the server applies HTTP's defaults.
    assert [item.sampling for item in items] == [{}, {"n": 0}]
    assert all(item.structured == frames.unstructured() for item in items)
    assert all(
        item.request_id is None and item.kv_transfer_params is None for item in items
    )


def test_explicit_zero_sampling_fields_are_kept_not_defaulted():
    given = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "max_tokens": 5}
    explicit = pb.SamplingParams(**given)
    spec = pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 4), sampling=explicit)
    _, [item] = frames.decode_client(submit([spec], le32(9)))
    assert item.sampling == given


def test_an_abort_decodes_to_its_seq_ids():
    message = pb.Envelope(protocol_version=VERSION, abort=pb.Abort(seq_ids=[0, 7]))
    assert frames.decode_client([message.SerializeToString()]) == ("abort", [0, 7])


def test_buffers_are_read_through_their_refs_in_shared_or_separate_frames():
    shared = le32(1, 2, 3).ljust(64, b"\0") + le32(4, 5)  # the second 64-byte aligned
    specs = [
        pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 8, offset=64)),
        pb.RequestSpec(seq_id=2, prompt_token_ids=ref(2, 4)),
        pb.RequestSpec(seq_id=3, prompt_token_ids=ref(1, 12)),
    ]
    _, items = frames.decode_client(submit(specs, shared, le32(6)))
    prompts = [(r.seq_id, list(r.prompt_token_ids)) for r in items]
    assert prompts == [(1, [4, 5]), (2, [6]), (3, [1, 2, 3])]


@pytest.mark.parametrize("version", [0, VERSION + 1])
def test_a_message_of_another_protocol_version_is_refused(version):
    spec = pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 4))
    with pytest.raises(frames.FrameError, match="protocol version"):
        frames.decode_client(submit([spec], le32(5), version=version))


def test_a_request_the_session_cannot_read_is_rejected_alone():
    unreadable = {
        2: {"prompt_token_ids": ref(1, 8, offset=4)},  # overruns its frame
        3: {"prompt_token_ids": ref(3, 4)},  # a frame the message lacks
        4: {"prompt_token_ids": ref(0, 4)},  # frame 0 is the Envelope
        5: {"prompt_token_ids": ref(1, 6)},  # not whole int32 values
        6: {"prompt_token_ids": ref(2, 4)},  # a negative id
        7: {"multimodal_data": pb.Value(null_value=True)},
        8: {"sibling_index": 1, "needs_independent_noise": True},
        9: {"kv_transfer_params": pb.Value(string_value="not a map")},
        10: {"kv_transfer_params": pb.Value(pickled_value=ref(1, 8))},  # never loaded
        11: {"kv_transfer_params": pb.Value(tuple_value=pb.ValueList())},
    }
    specs = [pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 8))] + [
        pb.RequestSpec(**{"seq_id": n, "prompt_token_ids": ref(1, 8), **fields})
        for n, fields in unreadable.items()
    ]
    _, items = frames.decode_client(submit(specs, le32(7, 8), le32(-1)))
    assert items[0] == frames.SubmitRequest(1, array.array("i", [7, 8]))
    rejected = [(type(item), item.seq_id, item.code) for item in items[1:]]
    assert rejected == [(frames.Rejection, n, frames.INVALID) for n in unreadable]


def _stop_strings() -> pb.SamplingParams:
    sampling = pb.SamplingParams()
    sampling.stop_strings.single = "END"
    return sampling


@pytest.mark.parametrize(
    "fields, name",
    [
        ({"arrive_time": 1.5}, "arrive_time"),
        ({"trace": pb.TraceContext(model="m")}, "trace"),
        ({"parent_request_id": "p"}, "parent_request_id"),
        ({"multimodal_data": pb.Value(null_value=True)}, "multimodal_data"),
        ({"mrope_position_delta": 2}, "mrope_position_delta"),
        ({"cache_seed": 9}, "cache_seed"),
        ({"sibling_index": 1}, "sibling_index"),
        ({"needs_independent_noise": True}, "needs_independent_noise"),
        # The Session serves no logprobs, and takes stops as ids only.
        ({"sampling": pb.SamplingParams(logprobs_flag=True)}, "sampling.logprobs_flag"),
        ({"sampling": pb.SamplingParams(logprobs_count=2)}, "sampling.logprobs_count"),
        ({"sampling": pb.SamplingParams(top_logprobs=2)}, "sampling.top_logprobs"),
        ({"sampling": _stop_strings()}, "sampling.stop_strings"),
        (
            {"sampling": pb.SamplingParams(max_tokens_is_default=True)},
            "sampling.max_tokens_is_default",
        ),
    ],
)
def test_a_field_the_session_does_not_read_is_rejected_not_dropped(fields, name):
    spec = pb.RequestSpec(seq_id=2, prompt_token_ids=ref(1, 4), **fields)
    _, [item] = frames.decode_client(submit([spec], le32(7)))
    assert (type(item), item.code) == (frames.Rejection, frames.INVALID)
    assert item.reason == f"the Session does not read {name}"


def _chain(tokens, size: int, **fields) -> tuple[pb.PromptHashChain, bytes]:
    """`tokens`' chain as a client hashes it by `size`, and its frame (frame 2)."""
    ids = array.array("i", tokens)
    hashes = array.array(
        "Q",
        prefix_hash.chained_block_hashes(ids, size, 0, len(ids) // size, -1),
    ).tobytes()
    chain = pb.PromptHashChain(
        hash_block_size=size,
        num_prompt_tokens=len(ids),
        fingerprint=prefix_hash._xxh64(memoryview(ids)),
    )
    if hashes:
        chain.hashes.CopyFrom(ref(2, len(hashes)))
    for name, value in fields.items():
        setattr(chain, name, value)
    return chain, hashes


@pytest.mark.parametrize("tokens", [[7, 8, 9, 10, 11], [7, 8, 9, 10], [7]])
def test_a_prompt_hash_chain_decodes_to_the_block_hashes_preprocess_ships(tokens):
    chain, hashes = _chain(tokens, 2)
    spec = pb.RequestSpec(
        seq_id=1, prompt_token_ids=ref(1, 4 * len(tokens)), prompt_hash_chain=chain
    )
    _, [item] = frames.decode_client(submit([spec], le32(*tokens), hashes))
    assert item.prompt_token_ids == array.array("i", tokens)
    block_hashes, fingerprint = item.prompt_hash_chain
    assert block_hashes == PrefixBlockHashes(2, -1, len(tokens), hashes)
    assert block_hashes.num_blocks == len(tokens) // 2
    assert fingerprint == chain.fingerprint
    # What `ship_prompt_hash_chain` takes in place of hashing: the engine's own chain.
    seq = SimpleNamespace(
        token_ids=item.prompt_token_ids, num_prompt_tokens=len(tokens), cache_seed=-1
    )
    own = SimpleNamespace(**vars(seq))
    prefix_hash.ship_prompt_hash_chain(seq, 2, block_hashes=block_hashes)
    prefix_hash.ship_prompt_hash_chain(own, 2)
    assert seq.prompt_hash_chain == own.prompt_hash_chain
    assert seq.prompt_hash_chain.fingerprint == fingerprint


def test_a_prompt_hash_chain_carries_its_seed():
    chain, hashes = _chain([7, 8, 9], 2, cache_seed=5)
    spec = pb.RequestSpec(
        seq_id=1, prompt_token_ids=ref(1, 12), prompt_hash_chain=chain
    )
    _, [item] = frames.decode_client(submit([spec], le32(7, 8, 9), hashes))
    assert item.prompt_hash_chain.block_hashes.seed == 5


@pytest.mark.parametrize(
    "fields",
    [
        {"hash_block_size": 0},
        {"hash_block_size": 4},  # one block of 4, not the two it carries
        {"num_prompt_tokens": 4},  # not this prompt's length
        {"hashes": ref(2, 8)},  # one hash for two blocks
        {"hashes": ref(2, 12)},  # not whole u64 values
        {"hashes": ref(3, 16)},  # a frame the message lacks
    ],
)
def test_a_prompt_hash_chain_that_does_not_fit_its_prompt_is_rejected(fields):
    chain, hashes = _chain([7, 8, 9, 10, 11], 2)
    for name, value in fields.items():
        if name == "hashes":
            chain.hashes.CopyFrom(value)
        else:
            setattr(chain, name, value)
    spec = pb.RequestSpec(
        seq_id=1, prompt_token_ids=ref(1, 20), prompt_hash_chain=chain
    )
    _, [item] = frames.decode_client(submit([spec], le32(7, 8, 9, 10, 11), hashes))
    assert (type(item), item.code) == (frames.Rejection, frames.INVALID)


def test_a_message_that_is_no_session_request_is_refused_whole():
    for body in ({"shutdown": pb.Shutdown()}, {"ready": pb.Ready()}, {}):
        message = pb.Envelope(protocol_version=VERSION, **body)
        with pytest.raises(frames.FrameError):
            frames.decode_client([message.SerializeToString()])
    for message in ([], [b"\xff\xff"]):
        with pytest.raises(frames.FrameError):
            frames.decode_client(message)


def test_a_stream_batch_carries_a_step_column_by_column():
    step = [
        (5, RequestOutput(5, [11, 12], False, num_cached_tokens=64)),
        (6, RequestOutput(6, [], True, "abort")),
        (7, RequestOutput(7, [21], True, "stop_21", KV)),
    ]
    message = frames.encode_stream(step)
    stream = envelope(message).stream
    assert list(stream.seq_ids) == [5, 6, 7]
    assert list(stream.token_counts) == [2, 0, 1]
    assert list(stream.tokens) == [11, 12, 21]
    assert list(stream.finished) == [False, True, True]
    assert list(stream.num_cached_tokens) == [64, 0, 0]
    assert dict(stream.finish_reasons) == {1: "abort", 2: "stop_21"}
    assert list(stream.kv_transfer_params_outputs) == [2]
    assert frames._get_value(stream.kv_transfer_params_outputs[2]) == KV
    assert message[1:] == []  # its columns are all in the Envelope


def test_completions_carry_usage_times_and_their_ids_by_ref():
    done = [
        frames.Completion(7, [21, 258], "stop_21", 12, 4, 1.5, 1.75, 2.0),
        frames.Completion(6, [], "abort", kv_transfer_params_output=KV),
        frames.Completion(5, [11], "eos", external_request_id="cmpl-5"),
    ]
    message = frames.encode_completions(done)
    items = envelope(message).completions.items
    assert [buffer(message, c.completion_token_ids, "i") for c in items] == [
        [21, 258],
        [],
        [11],
    ]
    first = items[0]
    assert (first.seq_id, first.leave_reason, first.num_prompt_tokens) == (
        7,
        "stop_21",
        12,
    )
    assert (first.num_cached_tokens, first.arrive_time) == (4, 1.5)
    assert (first.first_token_time, first.leave_time) == (1.75, 2.0)
    assert frames._get_value(items[1].kv_transfer_params_output) == KV
    assert items[2].external_request_id == "cmpl-5"
    assert message[1] == le32(21, 258)  # little-endian


def entries(value: pb.Value) -> dict[str, pb.Value]:
    return {e.key.string_value: e.value for e in value.map_value.entries}


def test_completions_pack_block_ids_for_a_client_that_reads_them():
    kv = {**KV, "remote_swa_block_ids": (1 << 40, -1), "draft_token_ids": [8, 9]}
    done = frames.Completion(6, [21], "eos", kv_transfer_params_output=kv)
    message = frames.encode_completions([done, done], packed=True)
    first, second = envelope(message).completions.items
    sent = entries(first.kv_transfer_params_output)
    kinds = {key: value.WhichOneof("kind") for key, value in sent.items()}
    assert kinds["remote_block_ids"] == "int_list_value"
    assert kinds["remote_swa_block_ids"] == "int_list_value"
    assert kinds["draft_token_ids"] == "list_value"  # only block ids go packed
    assert buffer(message, sent["remote_block_ids"].int_list_value, "q") == [3, 4, 5]
    assert message[1:4] == [le32(21), struct.pack("<3q", 3, 4, 5), le64(1 << 40, -1)]
    read = {**kv, "remote_swa_block_ids": [1 << 40, -1]}
    for item in (first, second):
        assert frames._get_value(item.kv_transfer_params_output, message) == read
    # A client that has not said it reads them gets each id as a Value.
    (unpacked,) = envelope(frames.encode_completions([done])).completions.items
    assert "int_list_value" not in str(unpacked)
    assert frames._get_value(unpacked.kv_transfer_params_output) == read


@pytest.mark.parametrize("block_ids", [[], [1, 2.5], ["7"], None])
def test_block_ids_packed_ints_cannot_carry_go_as_values(block_ids):
    kv = {**KV, "remote_block_ids": block_ids}
    done = frames.Completion(6, [21], "eos", kv_transfer_params_output=kv)
    message = frames.encode_completions([done], packed=True)
    (item,) = envelope(message).completions.items
    assert len(message) == 2  # the Envelope and the completion's ids
    assert frames._get_value(item.kv_transfer_params_output, message) == kv


def test_a_packed_int_list_reads_as_the_list_it_stands_for():
    kv = json_value({"do_remote_prefill": True, "remote_block_ids": [], "x": [[]]})
    sent = entries(kv)
    sent["remote_block_ids"].int_list_value.CopyFrom(ref(2, 16, offset=8))
    sent["x"].list_value.items[0].int_list_value.CopyFrom(ref(2, 8))
    ids = le64(0, 9, -(1 << 63), (1 << 63) - 1)
    spec = pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 4), kv_transfer_params=kv)
    _, [request] = frames.decode_client(submit([spec], le32(7), ids))
    assert request.kv_transfer_params == {
        "do_remote_prefill": True,
        "remote_block_ids": [9, -(1 << 63)],
        "x": [[0]],
    }


@pytest.mark.parametrize(
    "packed, why",
    [
        (ref(3, 8), "names frame 3 of 3"),  # a frame the message lacks
        (ref(2, 12), "not whole <i8 values"),
        (ref(2, 8, offset=12), "not whole <i8 values"),  # overruns its frame
    ],
)
def test_a_packed_int_list_the_session_cannot_read_is_rejected(packed, why):
    kv = json_value({"remote_block_ids": []})
    entries(kv)["remote_block_ids"].int_list_value.CopyFrom(packed)
    spec = pb.RequestSpec(seq_id=1, prompt_token_ids=ref(1, 4), kv_transfer_params=kv)
    _, [item] = frames.decode_client(submit([spec], le32(7), bytes(16)))
    assert (type(item), item.code) == (frames.Rejection, frames.INVALID)
    assert why in item.reason


def test_kv_transfer_params_that_are_not_json_shaped_are_not_encoded():
    for unsent in ({"x": b"\0"}, {1: "x"}, {"x": {1, 2}}):
        done = frames.Completion(1, [], "eos", kv_transfer_params_output=unsent)
        with pytest.raises(TypeError, match="not JSON-shaped"):
            frames.encode_completions([done])


def test_ready_and_rejected_carry_their_fields():
    assert envelope(frames.encode_ready(4096)).ready.max_pool_tokens == 4096
    assert not envelope(frames.encode_ready()).ready.HasField("max_pool_tokens")
    refused = [
        frames.Rejection(3, "max_tokens must be at least 1", frames.INVALID),
        frames.Rejection(4, "the KV pool is full", pb.RejectedRequest.OVERLOADED),
    ]
    items = envelope(frames.encode_rejected(refused)).rejected.items
    assert [frames.Rejection(r.seq_id, r.reason, r.code) for r in items] == refused


def test_a_prefill_pull_carries_each_ranks_figures_and_the_read_count():
    ranks = [(0, 4096, 3, 0), (5, 0, 0, 1 << 40)]
    message = frames.encode_pull(ranks, read_count=1 << 33)
    assert len(message) == 1  # no data frame
    pull = envelope(message).prefill_pull
    assert pull.read_count == 1 << 33
    assert [
        (r.data_parallel_rank, r.want_tokens, r.want_requests, r.backlog_tokens)
        for r in pull.ranks
    ] == ranks
    # A client reads no Session message but those it knows, so it is sent only
    # to one that asked (`PREFILL_PULL_METADATA`); a rank with nothing to take
    # is still listed, which is how a client tells it from one that never reported.
    assert frames.PREFILL_PULL_METADATA == "atom-prefill-pull"
