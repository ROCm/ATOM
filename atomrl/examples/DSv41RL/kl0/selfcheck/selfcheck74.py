# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KL=0 startup self-check, GPU part (run by selfcheck.sh: one process per card, HIPBLASLT_LOG_MASK=32 set by the
caller; the same GEMMs as the expert backward's). Card CARD (0-7) runs, each once on the main thread:
  - every n in 1..32768 with n % 8 == CARD (so the 8 cards together cover every n of the table's range once);
  - every n in the table bands +- MARGIN (fan3 673-715, fan1 2497-2560, 4993-5120, 16321-16384; MARGIN 64), on
    every card;
  and the band rows once more from a second thread with its own stream (own handle).
GEMMs: fan3 ordered_dx (n x 4608 bf16) @ (4608 x 5120), fan1 main (n x 5120) @ (5120 x 2304). The training env that
run_dsv41.sh exports and that could matter is set by the caller (GPU_MAX_HW_QUEUES=4, HIP_FORCE_DEV_KERNARG=1,
HSA_NO_SCRATCH_RECLAIM=1, CUDA_DEVICE_MAX_CONNECTIONS=1). Writes $OUT/rows.json (the n lists it ran) and
$OUT/fp.json (fp74.fingerprint() and the mapped libhipblaslt). Prints SELF74_MAP_DONE. diag74.py selfcheck parses
the hipBLASLt logs and decides."""

import json
import os
import sys
import threading

import torch

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"
    ),
)
import fp74

CARD = int(os.environ["CARD"])
OUT = os.environ.get("OUT", "/out")
NMAX, MARGIN = 32768, 64
BANDS = {"fan3": [(673, 715)], "fan1": [(2497, 2560), (4993, 5120), (16321, 16384)]}
band = sorted(
    {
        n
        for bs in BANDS.values()
        for lo, hi in bs
        for n in range(max(1, lo - MARGIN), min(NMAX, hi + MARGIN) + 1)
    }
)
sweep = list(range(CARD if CARD else 8, NMAX + 1, 8))
main_rows = sorted(set(sweep) | set(band))
w3 = torch.randn(4608, 5120, device="cuda").bfloat16()
w1 = torch.randn(5120, 2304, device="cuda").bfloat16()
x3 = torch.randn(NMAX, 4608, device="cuda").bfloat16()
x1 = torch.randn(NMAX, 5120, device="cuda").bfloat16()
for n in main_rows:
    torch.mm(x3[:n], w3)
    torch.mm(x1[:n], w1)
torch.cuda.synchronize()


def other():
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for n in band:
            torch.mm(x3[:n], w3)
            torch.mm(x1[:n], w1)
    s.synchronize()


t = threading.Thread(target=other)
t.start()
t.join()
json.dump(
    {"card": CARD, "main": main_rows, "thread": band},
    # one-shot open, closed as the expression ends (SIM115)
    open(os.path.join(OUT, "rows.json"), "w"),  # noqa: SIM115
)
json.dump(
    {
        "fp": fp74.fingerprint(),
        "loaded": fp74.loaded_hipblaslt(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "device": torch.cuda.get_device_name(),
    },
    # one-shot open, closed as the expression ends (SIM115)
    open(os.path.join(OUT, "fp.json"), "w"),  # noqa: SIM115
    sort_keys=True,
)
print("SELF74_MAP_DONE", CARD, len(main_rows), len(band), flush=True)
