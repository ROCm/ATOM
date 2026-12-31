# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Only release scheduling after every replica verifies the same workers."""


def verify_initial_update(manager, sync):
    def workers(action, expected):
        replies = manager.collective_rpc("initial_weight_check", args=(action,))
        identities = set()
        if len(replies) != manager.num_replicas:
            raise RuntimeError("incomplete initial check replicas")
        for replica, ranks in enumerate(replies):
            if len(ranks) != manager.tensor_parallel_size * manager.data_parallel_size:
                raise RuntimeError("incomplete initial check ranks")
            for reply in ranks:
                key = (replica, reply["rank"])
                if key in identities or reply["state"] != expected:
                    raise RuntimeError(f"invalid initial check reply: {reply}")
                identities.add(key)
        return {
            (i, r["rank"], r["worker"]) for i, rows in enumerate(replies) for r in rows
        }

    manager.pause_all()
    # Fail closed. A timeout may leave live weights only partly overwritten.
    before = workers("arm", "armed")
    sync()
    if workers("status", "passed") != before:
        raise RuntimeError("worker replaced during initial weight sync")
    manager.resume_all()
