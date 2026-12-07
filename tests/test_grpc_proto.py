# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""atom.grpc.v1's committed modules: protoc's output for atom_grpc.proto and
engine_v1.proto, and the AtomEngine contract the gRPC server and atomesh build on."""

import pytest

from atom.entrypoints.grpc import atom_grpc_pb2
from atom.entrypoints.grpc.server import SAMPLING_FIELDS
from atom.model_engine.zmq_protocol import engine_v1_pb2
from atom.utils import generate_protos


def test_committed_modules_are_what_generate_protos_writes():
    pytest.importorskip(
        "grpc_tools", reason="generate_protos runs grpcio-tools' protoc"
    )
    for module, code in generate_protos.generated().items():
        assert (generate_protos.ROOT / module).read_bytes() == code, (
            f"{module} is not what protoc writes from the protos; "
            "run python -m atom.utils.generate_protos"
        )


def test_atom_engine_rpcs_and_their_streaming():
    service = atom_grpc_pb2.DESCRIPTOR.services_by_name["AtomEngine"]
    shapes = [(m.name, m.client_streaming, m.server_streaming) for m in service.methods]
    assert shapes == [
        ("Generate", False, True),
        ("Abort", False, False),
        ("GetModelInfo", False, False),
        ("GetServerInfo", False, False),
        ("HealthCheck", False, False),
        ("Session", True, True),
        ("PrepareStructuredOutput", False, False),
    ]


def test_generate_sampling_holds_the_fields_admission_reads():
    # Its own message, not engine_v1's SamplingParams: a field admission does not
    # read cannot be sent and dropped.
    fields = atom_grpc_pb2.Sampling.DESCRIPTOR.fields_by_name
    assert set(fields) == {*SAMPLING_FIELDS, "ignore_eos"}
    # Absent ones take /v1/completions' defaults, so each crosses with presence.
    assert all(fields[name].has_presence for name in SAMPLING_FIELDS)
    request = atom_grpc_pb2.GenerateRequest(
        prompt_token_ids=[5, 6],
        sampling=atom_grpc_pb2.Sampling(max_tokens=4),
        stop_token_sequences=[engine_v1_pb2.TokenIds(ids=[7, 8])],
    )
    decoded = atom_grpc_pb2.GenerateRequest.FromString(request.SerializeToString())
    assert decoded == request
    assert decoded.sampling.HasField("max_tokens")
    assert not decoded.sampling.HasField("temperature")


def test_stop_sequences_reuse_engine_v1_token_ids():
    # One engine_v1 descriptor, imported by its repository path: no second copy.
    assert list(atom_grpc_pb2.DESCRIPTOR.dependencies) == [engine_v1_pb2.DESCRIPTOR]
    assert engine_v1_pb2.DESCRIPTOR.name == (
        "atom/model_engine/zmq_protocol/engine_v1.proto"
    )
    fields = atom_grpc_pb2.GenerateRequest.DESCRIPTOR.fields_by_name
    stop = fields["stop_token_sequences"]
    assert stop.message_type is engine_v1_pb2.TokenIds.DESCRIPTOR


def test_structured_output_carries_message_declared_tools_apart():
    # A response schema's tool format reads the top-level tools alone; the
    # required channel and the tool-call grammar read both lists.
    chat = atom_grpc_pb2.StructuredOutput(message_tools_json="[null, []]")
    decoded = atom_grpc_pb2.StructuredOutput.FromString(chat.SerializeToString())
    assert decoded.HasField("message_tools_json")
    assert not decoded.HasField("tools_json")


def _shape(field):
    return field.type, field.message_type, field.is_repeated, field.has_presence


def test_prepare_structured_output_takes_the_session_s_fields_and_answers_engine_v1():
    service = atom_grpc_pb2.DESCRIPTOR.services_by_name["AtomEngine"]
    method = service.methods_by_name["PrepareStructuredOutput"]
    # The chat's StructuredOutput, and the request fields that decide whether its
    # grammar can run, as a Session's RequestSpec carries them.
    fields = method.input_type.fields_by_name
    generate = atom_grpc_pb2.GenerateRequest.DESCRIPTOR.fields_by_name
    for name in (
        "structured_output",
        "stop_token_sequences",
        "kv_transfer_params_json",
    ):
        assert _shape(fields[name]) == _shape(generate[name]), name
    assert fields["sampling"].message_type is engine_v1_pb2.SamplingParams.DESCRIPTOR
    # Either the derived engine_v1 fields or the HTTP chat route's refusal.
    answer = method.output_type.oneofs_by_name["response"]
    assert {f.name: f.message_type for f in answer.fields} == {
        "sampling": engine_v1_pb2.SamplingParams.DESCRIPTOR,
        "error": atom_grpc_pb2.GenerateError.DESCRIPTOR,
    }
