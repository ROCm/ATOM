# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A host framework's KV connector, as ATOM's connector registry knows it.

The vLLM plugin's `Config` names it `HOST_FRAMEWORK_CONNECTOR`, whatever vLLM calls it
(`atom.plugin.config`; DeepSeek-V4.1's carries no transport): vLLM resolves, builds and
runs it, and its names are not ATOM's. The registry then answers as for any backend:
not a P/D transport, not an offload tier, and none of the capabilities one declares.

Importing this module registers it. `_vllm_kv_transfer_config` does so before it names
it; native ATOM never does.
"""

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

HOST_FRAMEWORK_CONNECTOR = "host_framework"


def _refuse(cls, config):
    raise RuntimeError(
        f"{HOST_FRAMEWORK_CONNECTOR!r} stands for the KV connector of the framework "
        "ATOM is plugged into, which builds it; ATOM has none of that name"
    )


class HostFrameworkConnector(KVConnectorBase):
    __new__ = _refuse


class HostFrameworkConnectorScheduler(KVConnectorSchedulerBase):
    __new__ = _refuse


KVConnectorFactory.register(
    HOST_FRAMEWORK_CONNECTOR,
    worker_module="atom.plugin.host_framework",
    worker_class="HostFrameworkConnector",
    scheduler_module="atom.plugin.host_framework",
    scheduler_class="HostFrameworkConnectorScheduler",
    # The host's transport reads none of ATOM's region maps or staging pools.
    reads_block_regions=False,
    requires_pd_staging=False,
)
