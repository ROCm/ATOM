# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""ATOM OpenAI-compatible API server package."""


def main():
    """Lazy entry point to avoid importing heavy deps at package level."""
    from atom.process_env import setup_api_server_metrics

    setup_api_server_metrics()
    from .api_server import main as _main

    _main()


__all__ = ["main"]
