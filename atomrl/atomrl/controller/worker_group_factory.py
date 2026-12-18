# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Factory helpers for resolving worker classes from role keys."""

from __future__ import annotations

from atomrl.architecture.assembly.default_bindings import register_default_bindings
from atomrl.architecture.registry.component_registries import worker_role_registry
from atomrl.architecture.registry.entry_points import WORKER_ROLES, resolve


def resolve_worker_class(role_key: str):
    """Resolve a worker class by registry role key.

    A key no built-in binding has comes from the ``atomrl.worker_roles``
    entry-point group, or is a qualified ``module:Class`` name, so another
    package can add a role implementation, such as an actor on another
    framework, without a change here.
    """
    register_default_bindings()
    return resolve(worker_role_registry, WORKER_ROLES, role_key)
