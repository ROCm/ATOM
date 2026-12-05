# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Run the gate on a WORK dir and print it: _gates.py <WORK_DIR> [<seat name>...].

The seats are the verifier seats that were launched (run_one.sh passes them; by hand,
every seat `_panel.py seat` made). Exit 0 only when the gate is green.
"""

import sys

import _lib

if len(sys.argv) < 2:
    sys.exit("usage: _gates.py <WORK_DIR> [<seat name>...]")
W = sys.argv[1]

print(f"======== GATES ({W}) ========")
res = _lib.run_gates(W, sys.argv[2:])
npass = 0
for name, rc, first, full in res:
    if rc == 0:
        npass += 1
        print(f"  ✅ {name:<12} {first}")
    else:
        print(f"  ❌ {name:<12} exit={rc}")
        for line in full.split("\n"):
            print(f"       {line}")
nfail = len(res) - npass
print(f"======== {npass} green / {nfail} red ========")
sys.exit(0 if nfail == 0 else 1)
