# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Codec for the Session's engine_v1 messages, each an Envelope then the frames its
BufferRefs name: what the server reads from its client and writes back."""

import array
import sys
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

import numpy as np
from google.protobuf.message import DecodeError

from atom.model_engine.prefix_block_hashes import PrefixBlockHashes
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as pb
from atom.sampling_params import RequiredChannel

PROTOCOL_VERSION = 1  # engine_v1's: atom_engine::wire::PROTOCOL_VERSION in Rust
INVALID = pb.RejectedRequest.INVALID
# Generate's Sampling fields, which a Session request's sampling is read as.
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "max_tokens", "n")
# The SamplingParams fields of a chat's structured output.
STRUCTURED_FIELDS = (
    "required_channel",
    "json_schema",
    "structured_tool_format",
    "structured_reasoning_end",
)
_ROUTING = ("data_parallel_rank", "dp_session_id", "dp_parent_session_id")
# The Session call metadata of a client that reads Value.int_list_value.
PACKED_INTS_METADATA = "atom-packed-int-lists"
# The Session call metadata of a client that reads PrefillPull.
PREFILL_PULL_METADATA = "atom-prefill-pull"
# The kv_transfer_params lists that go packed to such a client: the KV connectors'
# block ids, list[int] by their contract, one per KV block of the prompt.
_PACKED_KEYS = frozenset(("remote_block_ids", "remote_swa_block_ids"))
# What the Session reads of a RequestSpec and of its SamplingParams. Any other field
# set is refused, so one engine_v1 adds later is not dropped unnoticed.
_READ = frozenset(
    (
        "seq_id",
        "prompt_token_ids",
        "sampling",
        "stop_token_sequences",
        "external_request_id",
        "kv_transfer_params",
        "prompt_hash_chain",
        *_ROUTING,
    )
)
_SAMPLING_READ = frozenset((*SAMPLING_FIELDS, "ignore_eos", *STRUCTURED_FIELDS))
_COMPLETION_SCALARS = (
    "leave_reason",
    "num_prompt_tokens",
    "num_cached_tokens",
    "arrive_time",
    "first_token_time",
    "leave_time",
)


def unstructured() -> dict:
    """STRUCTURED_FIELDS as SamplingParams holds them for a request without any."""
    return {**dict.fromkeys(STRUCTURED_FIELDS), "structured_reasoning_end": ""}


class FrameError(ValueError):
    """A message, or one request in it, that this codec cannot read."""


class PromptChain(NamedTuple):
    """A RequestSpec's PromptHashChain: the prompt's block hashes as its client
    hashed them, and the fingerprint of the ids it hashed."""

    block_hashes: PrefixBlockHashes
    fingerprint: int  # `prefix_hash.prompt_fingerprint` of the prompt


@dataclass
class SubmitRequest:
    """One RequestSpec: its sampling as Generate's Sampling carries it, which the
    server admits as Generate's, and the rest as `preprocess` takes it."""

    seq_id: int
    # An `array("i")`, the type a Sequence stores (as the HTTP route's
    # `prompt_token_ids_b64`): admission copies it with a memcpy, never through a list.
    prompt_token_ids: array.array
    sampling: dict = field(default_factory=dict)  # the SAMPLING_FIELDS set
    ignore_eos: bool = False
    # STRUCTURED_FIELDS by name, as PrepareStructuredOutput answered them.
    structured: dict = field(default_factory=unstructured)
    stop_token_sequences: list[list[int]] = field(default_factory=list)
    kv_transfer_params: dict | None = None
    packed_kv: bool = False  # its kv_transfer_params came with a packed int list
    prompt_hash_chain: PromptChain | None = None
    request_id: str | None = None
    data_parallel_rank: int | None = None
    dp_session_id: str | None = None
    dp_parent_session_id: str | None = None


@dataclass
class Completion:
    """A finished request's Completions item: ids, usage, times and leave reason."""

    seq_id: int
    completion_token_ids: list[int]
    leave_reason: str
    num_prompt_tokens: int = 0
    num_cached_tokens: int = 0
    arrive_time: float = 0.0
    first_token_time: float = 0.0
    leave_time: float = 0.0
    kv_transfer_params_output: dict | None = None
    external_request_id: str | None = None


class Rejection(NamedTuple):
    seq_id: int
    reason: str
    code: int  # a RejectedRequest.Code


def decode_client(frames) -> tuple[str, list]:
    """("submit", a SubmitRequest or an INVALID Rejection per request) or ("abort",
    seq ids). Raises FrameError for any other message, or one of another version."""
    envelope = _envelope(frames)
    body = envelope.WhichOneof("body")
    if body == "abort":
        return body, list(envelope.abort.seq_ids)
    if body != "submit":
        raise FrameError(f"a Session client sends SubmitBatch or Abort, not {body}")
    items = []
    for spec in envelope.submit.requests:
        try:
            items.append(_request(spec, frames))
        except ValueError as e:  # FrameError, or a value a field's type refuses
            items.append(Rejection(spec.seq_id, str(e), INVALID))
    return body, items


def encode_ready(max_pool_tokens: int | None = None) -> list[bytes]:
    return _finish(pb.Envelope(ready=pb.Ready(max_pool_tokens=max_pool_tokens)), [])


def encode_stream(entries: list[tuple[int, RequestOutput]]) -> list[bytes]:
    """One StreamBatch: a step's (seq_id, RequestOutput) entries, column by column."""
    envelope = pb.Envelope(stream=pb.StreamBatch())
    msg = envelope.stream
    outputs = [output for _, output in entries]
    msg.seq_ids.extend([seq_id for seq_id, _ in entries])
    msg.token_counts.extend([len(o.output_tokens) for o in outputs])
    msg.tokens.extend(chain.from_iterable(o.output_tokens for o in outputs))
    msg.finished.extend([o.finished for o in outputs])
    msg.num_cached_tokens.extend([o.num_cached_tokens for o in outputs])
    for i, o in enumerate(outputs):
        if o.finish_reason is not None:
            msg.finish_reasons[i] = o.finish_reason
        if o.kv_transfer_params_output is not None:
            _put_value(o.kv_transfer_params_output, msg.kv_transfer_params_outputs[i])
    return _finish(envelope, [])


def encode_completions(items: list[Completion], packed: bool = False) -> list[bytes]:
    """`items`; `packed` for a client that reads packed int lists, whose
    kv_transfer_params block ids then ride in data frames."""
    envelope, data = pb.Envelope(completions=pb.Completions()), []
    for c in items:
        msg = envelope.completions.items.add(
            seq_id=c.seq_id,
            external_request_id=c.external_request_id,
            **{name: getattr(c, name) for name in _COMPLETION_SCALARS},
        )
        _attach(data, c.completion_token_ids, "<i4", msg.completion_token_ids)
        if c.kv_transfer_params_output is not None:
            _put_value(
                c.kv_transfer_params_output,
                msg.kv_transfer_params_output,
                data if packed else None,
            )
    return _finish(envelope, data)


def encode_pull(ranks, read_count: int) -> list[bytes]:
    """One PrefillPull: per rank (rank, want_tokens, want_requests, backlog_tokens),
    taken when its Session had read `read_count` RequestSpecs."""
    msg = pb.PrefillPull(read_count=read_count)
    for rank, want_tokens, want_requests, backlog_tokens in ranks:
        msg.ranks.add(
            data_parallel_rank=rank,
            want_tokens=want_tokens,
            want_requests=want_requests,
            backlog_tokens=backlog_tokens,
        )
    return _finish(pb.Envelope(prefill_pull=msg), [])


def encode_rejected(items: list[Rejection]) -> list[bytes]:
    rejected = [pb.RejectedRequest(seq_id=s, reason=r, code=c) for s, r, c in items]
    return _finish(pb.Envelope(rejected=pb.Rejected(items=rejected)), [])


# ---------------------------------------------------------------- frames ---


def _envelope(frames) -> pb.Envelope:
    if not frames:
        raise FrameError("a message needs its Envelope frame")
    try:
        envelope = pb.Envelope.FromString(frames[0])
    except DecodeError as e:
        raise FrameError(f"frame 0 is not an Envelope: {e}") from e
    if envelope.protocol_version != PROTOCOL_VERSION:
        raise FrameError(
            f"protocol version {envelope.protocol_version}, "
            f"expected {PROTOCOL_VERSION}"
        )
    return envelope


def _finish(envelope: pb.Envelope, data: list[bytes]) -> list[bytes]:
    envelope.protocol_version = PROTOCOL_VERSION
    return [envelope.SerializeToString(), *data]


def _attach(data: list[bytes], values, dtype: str, ref: pb.BufferRef) -> None:
    """`values` as a little-endian data frame of their own, which `ref` names."""
    data.append(np.asarray(values, dtype).tobytes())
    ref.frame, ref.nbytes = len(data), len(data[-1])


def _read(frames, parent, name: str, dtype: str) -> np.ndarray:
    """The little-endian values BufferRef `parent.name` names; none when absent."""
    if not parent.HasField(name):
        return np.empty(0, dtype)
    ref, size = getattr(parent, name), np.dtype(dtype).itemsize
    if not 0 < ref.frame < len(frames):
        raise FrameError(f"{name} names frame {ref.frame} of {len(frames)}")
    if ref.offset + ref.nbytes > len(frames[ref.frame]) or ref.nbytes % size:
        raise FrameError(f"{name} is not whole {dtype} values inside its frame")
    return np.frombuffer(frames[ref.frame], dtype, ref.nbytes // size, ref.offset)


assert array.array("i").itemsize == 4


def _token_array(ids: np.ndarray) -> array.array:
    """Little-endian int32 `ids` (a view of their frame) as an `array("i")`: two
    memcpys, where `tolist()` makes one Python int per token (1.4 ms per 143k ids,
    on the server's loop) and `Sequence` then unboxes each again (1.2 ms)."""
    tokens = array.array("i")
    tokens.frombytes(ids.tobytes())
    if sys.byteorder == "big":
        tokens.byteswap()
    return tokens


def _unread(msg, read: frozenset) -> list[str]:
    """The fields set in `msg` that are not in `read`."""
    return sorted(f.name for f, _ in msg.ListFields() if f.name not in read)


def _optional(msg, name: str):
    return getattr(msg, name) if msg.HasField(name) else None


# -------------------------------------------------------------- requests ---


def _request(spec: pb.RequestSpec, frames) -> SubmitRequest:
    unread = _unread(spec, _READ) + [
        f"sampling.{name}" for name in _unread(spec.sampling, _SAMPLING_READ)
    ]
    if unread:
        raise FrameError(f"the Session does not read {', '.join(unread)}")
    prompt = _read(frames, spec, "prompt_token_ids", "<i4")
    if (prompt < 0).any():
        raise FrameError("prompt token ids must be non-negative")
    kv = _value_field(spec, "kv_transfer_params", frames)
    if kv is not None and not isinstance(kv, dict):
        raise FrameError("kv_transfer_params must be a map")
    sampling = spec.sampling
    return SubmitRequest(
        seq_id=spec.seq_id,
        prompt_token_ids=_token_array(prompt),
        sampling={
            n: getattr(sampling, n) for n in SAMPLING_FIELDS if sampling.HasField(n)
        },
        ignore_eos=sampling.ignore_eos,
        structured=_structured(sampling),
        # An empty one would match at once; the HTTP path drops it as well.
        stop_token_sequences=[list(s.ids) for s in spec.stop_token_sequences if s.ids],
        kv_transfer_params=kv,
        packed_kv=_packed_kv(spec),
        prompt_hash_chain=_prompt_chain(spec, frames, len(prompt)),
        request_id=_optional(spec, "external_request_id"),
        **{name: _optional(spec, name) for name in _ROUTING},
    )


def _packed_kv(spec: pb.RequestSpec) -> bool:
    """Whether `spec`'s kv_transfer_params carry a packed int list among their own
    entries, where the KV connectors put their block ids (_PACKED_KEYS)."""
    entries = spec.kv_transfer_params.map_value.entries
    return any(e.value.WhichOneof("kind") == "int_list_value" for e in entries)


def _prompt_chain(spec: pb.RequestSpec, frames, num_tokens: int) -> PromptChain | None:
    """The chain `spec` carries for its `num_tokens` prompt ids; None when it carries
    none. One whose sizes do not fit that prompt is refused; whether it is this
    engine's chain of these ids is checked where it is used."""
    if not spec.HasField("prompt_hash_chain"):
        return None
    chain = spec.prompt_hash_chain
    hashes, size = _read(frames, chain, "hashes", "<u8"), chain.hash_block_size
    if (
        not size
        or chain.num_prompt_tokens != num_tokens
        or len(hashes) != num_tokens // size
    ):
        raise FrameError("prompt_hash_chain does not fit its prompt")
    seed = chain.cache_seed if chain.HasField("cache_seed") else -1
    return PromptChain(
        PrefixBlockHashes(size, seed, num_tokens, hashes.tobytes()), chain.fingerprint
    )


def _structured(msg: pb.SamplingParams) -> dict:
    """The structured-output fields `msg` carries, as SamplingParams holds them."""
    channel = None
    if msg.HasField("required_channel"):
        c = msg.required_channel
        channel = RequiredChannel(
            tuple(c.after), tuple(c.opening), c.opens_at, tuple(c.end_ids)
        )
    return {
        "required_channel": channel,
        "json_schema": _optional(msg, "json_schema"),
        "structured_tool_format": _optional(msg, "structured_tool_format"),
        "structured_reasoning_end": msg.structured_reasoning_end,
    }


# ---------------------------------------------------------------- values ---


def _put_value(value, msg: pb.Value, data: list[bytes] | None = None) -> None:
    """A JSON-shaped value; tuples go as lists, as json.dumps writes them. With
    `data`, the message's data frames, a _PACKED_KEYS list goes packed into one."""
    if value is None:
        msg.null_value = True
    elif isinstance(value, bool):
        msg.bool_value = value
    elif isinstance(value, int):
        msg.int_value = value
    elif isinstance(value, float):
        msg.float_value = value
    elif isinstance(value, str):
        msg.string_value = value
    elif isinstance(value, (list, tuple)):
        msg.list_value.SetInParent()
        for item in value:
            _put_value(item, msg.list_value.items.add(), data)
    elif isinstance(value, dict) and all(isinstance(key, str) for key in value):
        msg.map_value.SetInParent()
        for key, item in value.items():
            entry = msg.map_value.entries.add()
            entry.key.string_value = key
            packs = data is not None and key in _PACKED_KEYS
            if not (packs and _put_ints(item, entry.value, data)):
                _put_value(item, entry.value, data)
    else:
        raise TypeError(f"{value!r} is not JSON-shaped")


def _put_ints(values, msg: pb.Value, data: list[bytes]) -> bool:
    """`values` as an int_list_value in a data frame of its own; False, with nothing
    written, for an empty list or one that is not all ints."""
    if not isinstance(values, (list, tuple)) or not values:
        return False
    try:
        packed = array.array("q", values)
    except (TypeError, OverflowError):
        return False
    if sys.byteorder == "big":
        packed.byteswap()
    data.append(packed.tobytes())
    msg.int_list_value.frame, msg.int_list_value.nbytes = len(data), len(data[-1])
    return True


def _get_value(msg: pb.Value, frames=()):
    """`msg`'s JSON-shaped value, its packed int lists read from `frames`; bytes,
    tuples, tensors and pickles are refused."""
    kind = msg.WhichOneof("kind")
    if kind == "null_value":
        return None
    if kind in ("bool_value", "int_value", "float_value", "string_value"):
        return getattr(msg, kind)
    if kind == "int_list_value":
        return _read(frames, msg, kind, "<i8").tolist()
    if kind == "list_value":
        return [_get_value(item, frames) for item in msg.list_value.items]
    if kind == "map_value":
        entries = msg.map_value.entries
        if all(e.key.HasField("string_value") for e in entries):
            return {e.key.string_value: _get_value(e.value, frames) for e in entries}
    raise FrameError(f"a Value of kind {kind} is not JSON-shaped")


def _value_field(parent, name: str, frames=()):
    return _get_value(getattr(parent, name), frames) if parent.HasField(name) else None
