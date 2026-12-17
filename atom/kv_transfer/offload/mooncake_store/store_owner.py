# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Mooncake Store owner on the decode (D) tray of a 1P1D deployment: one
segment of the tray's DRAM, or of one GPU's HBM, lent to the prefill's Store.

The prefill (P) workers put their keys on the segments they name, in order
(`mooncake_store.paired_segments`, their own DRAM segment,
`mooncake_store.spill_segments`), and the bytes never cross a NIC::

    D HBM  <-> UALink <-> P GPU                      a device segment: HIP transport
    D DRAM <-> D GPU (DMA) <-> UALink <-> P GPU      a host segment: the device relay

A DRAM owner pins its segment for DMA (``MC_STORE_PIN_MEMORY_MAX_BYTES``) and
serves Mooncake's device relay on D's GPUs (``MC_STORE_DEVICE_RELAY_*``). An
HBM owner (``--hbm-device``) puts its segment in fabric-exportable memory of
that GPU (``MC_STORE_SEGMENT_DEVICE``), which P's GPUs open over UALink. Both
run with ``MC_STORE_DEVICE_RELAY_STRICT``: a transfer to another host's DRAM
goes through the relay or fails, never over the NIC.

Run each in D's container after the decode server, so that its KV cache is
sized first (lower its ``gpu_memory_utilization`` by the HBM slices and the
relay's staging), with the master the P workers use::

    # DRAM, one per NUMA node; on MI455X trays the GPUs hang off node 1
    python -m atom.kv_transfer.offload.mooncake_store.store_owner \\
        --master 10.0.0.2:26051 --metadata http://10.0.0.2:26080/metadata \\
        --host 10.0.0.3 --port 17811 --segment-gib 640 --numa 1 --relay-mib 1024
    # HBM, one per lending GPU
    python -m atom.kv_transfer.offload.mooncake_store.store_owner \\
        --master 10.0.0.2:26051 --metadata http://10.0.0.2:26080/metadata \\
        --host 10.0.0.3 --port 17820 --segment-gib 64 --hbm-device 0

and name the segments ("10.0.0.3:17811", "10.0.0.3:17820") in the P side's
``spill_segments`` and ``paired_segments``. ``--protocol tcp`` is for the
relay's CPU test mode only (``MC_STORE_DEVICE_RELAY_HOST_STAGING``).
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("atom")

_GIB = 1 << 30
# set_mempolicy(2) on x86-64, as `worker._set_mempolicy`; repeated here so the
# owner, which runs no model, does not import torch.
_SYS_SET_MEMPOLICY = 238
_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_NODEMASK_BITS = 1024
_FALSE_SWITCHES = ("0", "false", "off", "no")
_TEST_MODE = "MC_STORE_DEVICE_RELAY_HOST_STAGING"


def _set_mempolicy(mode: int, node: int | None) -> bool:
    libc = ctypes.CDLL(None, use_errno=True)
    if node is None:
        return libc.syscall(_SYS_SET_MEMPOLICY, mode, None, 0) == 0
    if not 0 <= node < _NODEMASK_BITS:
        return False
    mask = (ctypes.c_ulong * (_NODEMASK_BITS // 64))()
    mask[node // 64] = 1 << (node % 64)
    return libc.syscall(_SYS_SET_MEMPOLICY, mode, mask, _NODEMASK_BITS + 1) == 0


def _parse_devices(text: str) -> list[int]:
    """``"0,2"`` -> [0, 2]; empty -> [] (every device the process sees)."""
    if not text.strip():
        return []
    devices = []
    for item in text.split(","):
        item = item.strip()
        if not item.isdigit():
            raise ValueError(f"--relay-devices must list device numbers, got {text!r}")
        devices.append(int(item))
    if len(set(devices)) != len(devices):
        raise ValueError(f"--relay-devices names a device twice: {text!r}")
    return devices


def owner_environment(
    segment_bytes: int,
    relay_mib: int,
    relay_slot_mib: int,
    relay_devices: list[int],
    hbm_device: int | None = None,
) -> dict[str, str]:
    """The Mooncake settings an owner needs, for ``os.environ`` before setup.

    A DRAM owner pins its segment whole, so that the relay's copies between it
    and the GPU are direct DMA, and needs the relay: without it the P workers
    would reach its DRAM over the NIC. An HBM owner names its GPU; a relay is
    optional there. Values already set win, except the segment's GPU, and
    ``MC_STORE_DEVICE_RELAY_STRICT``, which may not be turned off.
    """
    strict = os.environ.get("MC_STORE_DEVICE_RELAY_STRICT", "").strip()
    if strict.lower() in _FALSE_SWITCHES:
        raise ValueError(
            "a Store owner needs MC_STORE_DEVICE_RELAY_STRICT on; unset it "
            f"(got {strict!r})"
        )
    env: dict[str, str] = {}
    if hbm_device is None:
        if os.environ.get("MC_STORE_SEGMENT_DEVICE", "").strip():
            raise ValueError(
                "MC_STORE_SEGMENT_DEVICE would put this DRAM owner's segment in "
                "HBM: unset it, or pass --hbm-device"
            )
        if relay_mib <= 0:
            raise ValueError(
                "a DRAM owner needs --relay-mib: without the device relay the "
                "prefill workers would reach its DRAM over the NIC"
            )
        env["MC_STORE_PIN_MEMORY_MAX_BYTES"] = str(int(segment_bytes))
    if relay_mib > 0:
        if relay_mib < 2 * relay_slot_mib:
            raise ValueError(
                f"--relay-mib {relay_mib} must hold two slots of --relay-slot-mib "
                f"{relay_slot_mib}"
            )
        env["MC_STORE_DEVICE_RELAY_SIZE_MB"] = str(int(relay_mib))
        env["MC_STORE_DEVICE_RELAY_SLOT_MB"] = str(int(relay_slot_mib))
        if relay_devices:
            env["MC_STORE_DEVICE_RELAY_DEVICES"] = ",".join(map(str, relay_devices))
    env["MC_STORE_DEVICE_RELAY_STRICT"] = "1"
    env = {k: v for k, v in env.items() if not os.environ.get(k, "").strip()}
    if hbm_device is not None:
        env["MC_STORE_SEGMENT_DEVICE"] = str(int(hbm_device))
    return env


def _new_store() -> Any:
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore()


class StoreOwner:
    """One mounted segment, until :meth:`close`. Mooncake reads its settings
    (`owner_environment`) from the environment at setup."""

    def __init__(
        self,
        *,
        master: str,
        metadata: str,
        host: str,
        port: int,
        segment_bytes: int,
        protocol: str = "hip",
        numa: int | None = None,
        hbm_device: int | None = None,
    ) -> None:
        if hbm_device is not None and numa is not None:
            raise ValueError("an HBM segment has no NUMA node: drop --numa")
        self._store = _new_store()
        local_hostname = f"{host}:{port}" if port else host
        if numa is not None and not _set_mempolicy(_MPOL_PREFERRED, numa):
            logger.warning(
                "store_owner: could not prefer NUMA node %d (errno %d); the "
                "segment follows the default policy",
                numa,
                ctypes.get_errno(),
            )
            numa = None
        try:
            rc = self._store.setup(
                local_hostname, metadata, int(segment_bytes), 0, protocol, "", master
            )
        finally:
            if numa is not None:
                _set_mempolicy(_MPOL_DEFAULT, None)
        if rc != 0:
            try:
                self._store.close()
            except Exception:  # the setup failure is the error, not this
                logger.warning(
                    "store_owner: close after a failed setup raised", exc_info=True
                )
            raise RuntimeError(
                f"store_owner: Mooncake Store setup failed (rc={rc}): "
                f"master={master} metadata={metadata} protocol={protocol} "
                f"local_hostname={local_hostname} segment_bytes={segment_bytes} "
                f"memory={'dram' if hbm_device is None else f'hbm:{hbm_device}'}"
            )
        self.segment = str(self._store.get_hostname())
        self.segment_bytes = int(segment_bytes)
        self.numa = numa
        self.hbm_device = hbm_device

    @property
    def memory(self) -> str:
        return "dram" if self.hbm_device is None else f"hbm:{self.hbm_device}"

    def close(self) -> None:
        store, self._store = self._store, None
        if store is not None:
            store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--master", required=True, help="the Store master, host:port")
    parser.add_argument("--metadata", required=True, help="its metadata server URL")
    parser.add_argument("--host", required=True, help="this tray's IP for the Store")
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="fixed port, so the segment name host:port is known in advance",
    )
    parser.add_argument("--segment-gib", type=float, required=True)
    parser.add_argument(
        "--hbm-device",
        type=int,
        default=None,
        help="lend this GPU's HBM (as this process numbers its GPUs), not DRAM",
    )
    parser.add_argument(
        "--numa", type=int, default=None, help="NUMA node of a DRAM segment"
    )
    parser.add_argument(
        "--relay-mib",
        type=int,
        default=None,
        help="relay staging per GPU; default 1024 for DRAM, 0 (off) for HBM",
    )
    parser.add_argument("--relay-slot-mib", type=int, default=16)
    parser.add_argument(
        "--relay-devices",
        default="",
        help="GPUs staging the relay, as this process numbers them; default all",
    )
    parser.add_argument("--protocol", default="hip", choices=("hip", "tcp"))
    parser.add_argument(
        "--ready-file", default="", help="written with the segment name"
    )
    parser.add_argument("--stats-interval", type=float, default=60.0)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="[store_owner %(asctime)s] %(message)s"
    )
    segment_bytes = int(args.segment_gib * _GIB)
    if segment_bytes <= 0:
        parser.error("--segment-gib must be > 0")
    if args.protocol == "tcp" and not os.environ.get(_TEST_MODE, "").strip():
        parser.error(
            f"--protocol tcp is the relay's CPU test mode only ({_TEST_MODE}); "
            "on GPUs use hip, or the bytes would cross the NIC"
        )
    if args.hbm_device is not None and args.protocol != "hip":
        parser.error("--hbm-device needs --protocol hip")
    if args.hbm_device is not None and args.numa is not None:
        parser.error("an HBM segment has no NUMA node: drop --numa")
    relay_mib = args.relay_mib
    if relay_mib is None:
        relay_mib = 0 if args.hbm_device is not None else 1024
    try:
        devices = _parse_devices(args.relay_devices)
        env = owner_environment(
            segment_bytes, relay_mib, args.relay_slot_mib, devices, args.hbm_device
        )
    except ValueError as exc:
        parser.error(str(exc))
    os.environ.update(env)

    owner = StoreOwner(
        master=args.master,
        metadata=args.metadata,
        host=args.host,
        port=args.port,
        segment_bytes=segment_bytes,
        protocol=args.protocol,
        numa=args.numa,
        hbm_device=args.hbm_device,
    )
    relay = os.environ.get("MC_STORE_DEVICE_RELAY_SIZE_MB", "0")
    line = (
        f"STORE_OWNER_READY segment={owner.segment} memory={owner.memory} "
        f"bytes={owner.segment_bytes} "
        f"numa={'-' if owner.numa is None else owner.numa} relay={relay}MiB@"
        f"{os.environ.get('MC_STORE_DEVICE_RELAY_DEVICES', 'all')}"
    )
    print(line, flush=True)
    if args.ready_file:
        Path(args.ready_file).write_text(owner.segment + "\n")

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    started = time.monotonic()
    while not stop.wait(args.stats_interval):
        logger.info("segment %s up %.0f s", owner.segment, time.monotonic() - started)
    owner.close()
    print(f"STORE_OWNER_CLOSED segment={owner.segment}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
