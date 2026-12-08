# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron-native trainer adapter.

``adapter``: ``MegatronAdapter`` and ``layout_key``. ``runtime``: the live-rank sides.
``model``: ``MegatronFactory``, one rank built on CPU through ``MegatronNativeEngine``;
the generic ``derive.trainer_probe`` runs it on every rank.
"""
