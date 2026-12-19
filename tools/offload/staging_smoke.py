# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU smoke test of the Store staging ring (ATOM_STORE_STAGING_MODE).

Checks, on one GPU against a running Mooncake master, what the CPU tests can
only mock:

  1. The ring boots: its memory comes from the chosen allocator (hip pinned by
     default) and is registered as regions of at most --mr-gib each.
  2. Save then load is byte-exact: random chunks on the GPU are copied D2H into
     ring slots, put from the ring, got back into a registered GPU buffer (the
     Store path) and, with --l2, copied H2D from the ring slots (the L2 path);
     both must equal the source bytes.

Exit code 0 on success, 1 on a mismatch or a failed put/get, 2 when the ring
did not boot (registration refused: the worker would run without staging).

    python tools/offload/staging_smoke.py --master 10.0.0.1:50051 \\
        --metadata http://10.0.0.1:8080/metadata --hostname 10.0.0.2 \\
        --protocol rdma --devices ionic_0 --ring-gib 2 --chunks 64 --l2

For the server-level smoke, boot the prefill server with
ATOM_STORE_STAGING_MODE=registered_host ATOM_STORE_SAVE_BATCH_CHUNKS=0
(and ATOM_STORE_STAGING_L2=1), check its log for "Store staging ring" (not
"no Store staging ring"), then run tools/kv_offload_twopass_check.py: pass 2
must match pass 1.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid

import torch

from atom.kv_transfer.offload.mooncake_store.client import (
    MooncakeStoreClient,
    describe,
)
from atom.kv_transfer.offload.mooncake_store.staging import (
    HostStagingRing,
    StagingUnavailable,
)

_GIB = 1 << 30


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--master", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--protocol", default="rdma")
    parser.add_argument("--devices", default="")
    parser.add_argument("--chunk-mib", type=float, default=4.0)
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--ring-gib", type=float, default=2.0)
    parser.add_argument("--mr-gib", type=float, default=1.0)
    parser.add_argument("--allocator", default="hip")
    parser.add_argument("--l2", action="store_true")
    args = parser.parse_args()

    chunk_bytes = int(args.chunk_mib * (1 << 20))
    count = int(args.chunks)
    device = torch.device("cuda", torch.cuda.current_device())
    client = MooncakeStoreClient(
        local_hostname=args.hostname,
        metadata_server=args.metadata,
        master_server_addr=args.master,
        protocol=args.protocol,
        rdma_devices=args.devices,
    )
    try:
        ring = HostStagingRing(
            client=client,
            chunk_bytes=chunk_bytes,
            total_bytes=int(args.ring_gib * _GIB),
            pending_bytes=int(args.ring_gib * _GIB),
            mr_bytes=int(args.mr_gib * _GIB),
            allocator=args.allocator,
            l2=args.l2,
        )
    except StagingUnavailable as exc:
        print(f"FAIL boot: no staging ring: {exc}")
        client.close()
        return 2
    print(
        f"ring: {ring.capacity} slots of {chunk_bytes} B, allocator "
        f"{ring.allocator}, {len(ring._regions)} registered regions"
    )
    status = 0
    landing = None
    try:
        if ring.capacity < count:
            print(f"FAIL: the ring holds {ring.capacity} chunks, < --chunks {count}")
            return 1
        source = torch.randint(
            0, 256, (count, chunk_bytes), dtype=torch.uint8, device=device
        )
        host = ring.acquire_nowait(count)
        assert host is not None
        t0 = time.perf_counter()
        for index, slot in enumerate(host):
            slot.tensor.copy_(source[index])  # D2H
        d2h_s = time.perf_counter() - t0
        keys = [f"atom-staging-smoke-{uuid.uuid4().hex}-{i}" for i in range(count)]
        ring.bind(host, keys)
        t0 = time.perf_counter()
        codes = client.put(keys, [s.ptr for s in host], [chunk_bytes] * count)
        put_s = time.perf_counter() - t0
        ring.release(host)
        bad = [c for c in codes if c != 0]
        if bad:
            print(f"FAIL put: {len(bad)} of {count}, first {describe(bad[0])}")
            return 1
        # The Store path: get into a registered GPU buffer.
        landing = torch.zeros((count, chunk_bytes), dtype=torch.uint8, device=device)
        client.register(landing.data_ptr(), landing.numel())
        t0 = time.perf_counter()
        got = client.get(
            keys,
            [landing[i].data_ptr() for i in range(count)],
            [chunk_bytes] * count,
        )
        get_s = time.perf_counter() - t0
        bad = [c for c in got if c != chunk_bytes]
        if bad:
            print(f"FAIL get: {len(bad)} of {count}, first {bad[0]}")
            status = 1
        elif not torch.equal(landing, source):
            print("FAIL: the Store path's bytes differ from the source")
            status = 1
        else:
            print("ok   save -> Store -> load is byte-exact")
        if args.l2:
            held = ring.reserve(keys)
            if any(slot is None for slot in held):
                print("FAIL l2: the ring lost chunks it should hold")
                status = 1
            else:
                back = torch.empty_like(source)
                t0 = time.perf_counter()
                for index, slot in enumerate(held):
                    back[index].copy_(slot.tensor)  # H2D
                h2d_s = time.perf_counter() - t0
                ring.unreserve(held)
                if torch.equal(back, source):
                    print(f"ok   ring L2 H2D is byte-exact ({h2d_s * 1e3:.1f} ms)")
                else:
                    print("FAIL l2: the ring's bytes differ from the source")
                    status = 1
        total = count * chunk_bytes / _GIB
        print(
            f"{total:.2f} GiB: D2H {d2h_s * 1e3:.1f} ms, put {put_s * 1e3:.1f} ms, "
            f"get {get_s * 1e3:.1f} ms"
        )
        client.remove_many(keys, force=True)
        return status
    finally:
        if landing is not None:
            client.unregister(landing.data_ptr())
        ring.close()
        client.close()


if __name__ == "__main__":
    sys.exit(main())
