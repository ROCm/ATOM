# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Backward-compatible entry point for the ATOM OpenAI API server.

Usage:
    python -m atom.entrypoints.openai_server --model <model> [options]
"""

if __name__ == "__main__":
    from atom.process_env import setup_api_server_metrics

    setup_api_server_metrics()

from atom.utils import envs, raise_process_limits

if envs.USE_ATOMESH_ENTRYPOINTS:
    from atom.entrypoints.atomesh.server import main
else:
    from atom.entrypoints.openai.api_server import main

if __name__ == "__main__":
    raise_process_limits()
    main()
