# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Identity and correlation fields.

The names and meanings are fixed here, including those of fields that later
phases populate, so correlating across phases never needs a schema change.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

# In every event.
RUN_ID = "run_id"
ATTEMPT_ID = "attempt_id"
SOURCE_ID = "source_id"
SEQUENCE_ID = "sequence_id"

# In ``attrs``, where they apply.
GROUP_ID = "group_id"  # a rollout prompt group, unique in the attempt
RESPONSE_ID = "response_id"  # a response within its group
BATCH_ID = "batch_id"  # a learner batch; the step number today
UPDATE_ID = "update_id"  # the update that consumed a batch; the step number today
SYNC_ID = "sync_id"  # a weight-sync session, numbered in the attempt
SYNC_RETRY = "sync_retry"  # its try, from 0
POLICY_VERSION = "policy_version"  # learner weights after that many updates
REPLICA = "replica"
RANK = "rank"
OPERATION_ID = "operation_id"  # one MORI operation, for RAS correlation (R1B)
TRACE_ID = "trace_id"  # distributed tracing into ATOM (P3)
SPAN_ID = "span_id"
PARENT_SPAN_ID = "parent_span_id"

# Per-row columns that carry group and response identity in DataProto.ragged.
# DataProto reindexes ragged with its rows, so the ids survive filtering and
# merging. The trainer drops them before a batch is dispatched to workers.
GROUP_ID_COLUMN = GROUP_ID
RESPONSE_ID_COLUMN = RESPONSE_ID
ID_COLUMNS = (GROUP_ID_COLUMN, RESPONSE_ID_COLUMN)


def drop_id_columns(ragged: MutableMapping[str, Any]) -> None:
    """Remove the Insight id columns from a ``ragged`` mapping in place."""
    for column in ID_COLUMNS:
        ragged.pop(column, None)
