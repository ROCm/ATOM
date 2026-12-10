# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Node-local Prometheus storage (``atom.process_env.setup_api_server_metrics``
points prometheus_client at it before it is imported) and its export."""

import atexit
import tempfile


def metrics_directory() -> str:
    """A new directory for prometheus_client's multiprocess storage. Spawned
    children inherit it; only this process, its creator, removes it, at exit."""
    directory = tempfile.TemporaryDirectory(prefix="atom-metrics-")
    atexit.register(directory.cleanup)
    return directory.name


def start_metrics_server(host, port):
    """Expose this node's native instruments, without coordinator snapshots."""
    from prometheus_client import CollectorRegistry, multiprocess, start_http_server

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    return start_http_server(port, addr=host, registry=registry)
