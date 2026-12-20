#!/usr/bin/env python3
"""[Diag] PCIe settings of a GPU and every bridge above it, as the VM sees them.

Usage: k31_pcicfg.py <bdf>... One K31-DIAG-PCI line per device, from its config
space in sysfs (root reads all 4 KiB): the bits that decide how the GPU's reads
of host memory (AQL rings, signals) are ordered and cached, and the link power
state. A hypervisor or host firmware change would show here.
"""

import os
import sys


def u(b, o, n):
    return int.from_bytes(b[o : o + n], "little") if o + n <= len(b) else None


def describe(path):
    try:
        with open(os.path.join(path, "config"), "rb") as f:
            b = f.read()
    except OSError as e:
        return f"unreadable ({e.strerror})"
    out = [f"id={u(b, 0, 2):04x}:{u(b, 2, 2):04x} cfg={len(b)}B"]
    # Legacy capability list: find the PCI Express capability (id 0x10).
    p, seen = (u(b, 0x34, 1) or 0) & 0xFC, 0
    pcie = None
    while p and seen < 48:
        if u(b, p, 1) == 0x10:
            pcie = p
            break
        p, seen = (u(b, p + 1, 1) or 0) & 0xFC, seen + 1
    if pcie is not None:
        devctl, lnkctl, lnksta = (
            u(b, pcie + 8, 2),
            u(b, pcie + 0x10, 2),
            u(b, pcie + 0x12, 2),
        )
        devcap2, devctl2 = u(b, pcie + 0x24, 4), u(b, pcie + 0x28, 2)
        out.append(
            f"devctl={devctl:#06x}(relaxed_ord={devctl >> 4 & 1} ext_tag={devctl >> 8 & 1}"
            f" no_snoop={devctl >> 11 & 1} mps={128 << (devctl >> 5 & 7)}"
            f" mrrs={128 << (devctl >> 12 & 7)})"
        )
        out.append(
            f"lnkctl={lnkctl:#06x}(aspm={lnkctl & 3} clkpm={lnkctl >> 8 & 1})"
            f" lnksta=gen{lnksta & 0xF}x{lnksta >> 4 & 0x3F}"
        )
        if devctl2 is not None:
            out.append(
                f"devcap2={devcap2:#010x} devctl2={devctl2:#06x}(atomic_req={devctl2 >> 6 & 1}"
                f" atomic_egress_block={devctl2 >> 7 & 1} ido_req={devctl2 >> 8 & 1}"
                f" ido_cpl={devctl2 >> 9 & 1} ltr={devctl2 >> 10 & 1}"
                f" tag10={devctl2 >> 12 & 1})"
            )
    # Extended capabilities.
    ext, p, seen = [], 0x100, 0
    while len(b) > 0x100 and p and seen < 64:
        h = u(b, p, 4)
        if not h or h == 0xFFFFFFFF:
            break
        cid, nxt = h & 0xFFFF, h >> 20 & 0xFFC
        name = {
            0x01: "aer",
            0x0B: "vsec",
            0x0D: "acs",
            0x0F: "ats",
            0x10: "sriov",
            0x13: "pri",
            0x15: "rebar",
            0x18: "ltr",
            0x19: "spcie",
            0x1B: "pasid",
            0x1E: "l1ss",
            0x25: "dlf",
            0x26: "16gt",
            0x27: "lmr",
            0x2A: "32gt",
        }.get(cid, f"{cid:#x}")
        if cid == 0x0F:
            name += f"(en={u(b, p + 6, 2) >> 15 & 1})"
        elif cid == 0x1B:
            name += f"(en={u(b, p + 6, 2) & 1})"
        elif cid == 0x13:
            name += f"(en={u(b, p + 4, 2) & 1})"
        elif cid == 0x0D:
            name += f"(ctl={u(b, p + 6, 2):#x})"
        elif cid == 0x1E:
            name += f"(ctl1={u(b, p + 8, 4) & 0xF:#x})"
        elif cid == 0x15:
            bars = []
            for i in range((u(b, p + 8, 4) >> 5) & 7 or 1):
                ctl = u(b, p + 8 + 8 * i, 4)
                bars.append(f"bar{ctl & 7}={1 << ((ctl >> 8 & 0x3F) + 20) >> 20}M")
            name += f"({' '.join(bars)})"
        ext.append(name)
        p, seen = nxt, seen + 1
    out.append(f"ext=[{','.join(ext)}]")
    return " ".join(out)


def main():
    for bdf in sys.argv[1:]:
        path = os.path.realpath(f"/sys/bus/pci/devices/{bdf}")
        depth = 0
        while os.path.exists(os.path.join(path, "config")) and depth < 8:
            print(
                f"K31-DIAG-PCI gpu={bdf} up{depth} {os.path.basename(path)}"
                f" {describe(path)}"
            )
            path, depth = os.path.dirname(path), depth + 1


if __name__ == "__main__":
    main()
