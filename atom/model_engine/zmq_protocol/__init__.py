# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The CoreManager <-> EngineCore wire protocol: msgpack, through msgspec.
`messages` defines the messages (and the rules a change to them keeps);
`codec` encodes and decodes them. `engine_v1.proto` (its binding
`engine_v1_pb2`, written by atom/utils/generate_protos.py) is the gRPC
service's message vocabulary (`atom/entrypoints/grpc`), no longer this wire's."""
