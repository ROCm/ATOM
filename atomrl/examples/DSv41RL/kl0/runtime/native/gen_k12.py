# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Generate the two includes of mhc_k12.cu from the image's unmodified mega_mhc.cu.

  python3 gen_k12.py <mega_mhc.cu> <outdir>

mega_mhc_device.inc : the file up to (not including) the host launcher `check_tensor`,
                      i.e. every device function and kernel template, verbatim, plus the
                      two closing namespace braces.
k12_k1.inc          : generic_tiles verbatim, renamed k12_generic_tiles_nofinish, with the
                      single finish_last_split(...) call removed. Nothing else changes.
k12_k1.diff         : unified diff generic_tiles -> k12_k1.inc (the only edits).
"""

import difflib
import hashlib
import sys

src, out = sys.argv[1], sys.argv[2]
# one-shot open, closed as the expression ends (SIM115)
text = open(src).read()  # noqa: SIM115
EXPECT = "107c37f11f3c564423538e11015816af792413a2a5f30a693a24c930deac0b49"
assert (
    hashlib.sha256(text.encode()).hexdigest() == EXPECT
), "mega_mhc.cu is not the image's 261209b copy"

cut = text.index("void check_tensor(const aiter_tensor_t& t,")
# one-shot open, closed as the expression ends (SIM115)
open(f"{out}/mega_mhc_device.inc", "w").write(  # noqa: SIM115
    "// Lines 1..check_tensor of aiter csrc/kernels/mega_mhc.cu (sha256 "
    + EXPECT
    + "), verbatim.\n"
    + text[:cut]
    + "} // namespace\n} // namespace aiter\n"
)

head = (
    "template <int H, int VARIANT, bool MXFP8, int FIXED_SPLIT, bool HAS_POST, bool IDENTITY_PRE>\n"
    "__device__ __forceinline__ void generic_tiles("
)
start = text.index(head)
assert text.count(head) == 1
end = text.index(
    "template <int H,\n          int VARIANT,\n          bool MXFP8,\n          bool HAS_POST,",
    start,
)
orig = text[start:end]
body = orig.replace("void generic_tiles(", "void k12_generic_tiles_nofinish(", 1)
call = "    finish_last_split<H, VARIANT, MXFP8, FIXED_SPLIT>(total,"
assert body.count(call) == 1
f0 = body.index(call)
f1 = body.index("hidden_arg);\n", f0) + len("hidden_arg);\n")
body = (
    body[:f0]
    + "    // k12: finish_last_split removed; k12_k2_kernel finishes from the partials.\n"
    + body[f1:]
)
# one-shot open, closed as the expression ends (SIM115)
open(f"{out}/k12_k1.inc", "w").write(body)  # noqa: SIM115
# one-shot open, closed as the expression ends (SIM115)
open(f"{out}/k12_k1.diff", "w").writelines(  # noqa: SIM115
    difflib.unified_diff(
        orig.splitlines(True),
        body.splitlines(True),
        "mega_mhc.cu:generic_tiles",
        "k12_k1.inc",
    )
)
print(
    "generic_tiles lines",
    text[:start].count("\n") + 1,
    "-",
    text[:end].count("\n"),
    "; device part lines 1 -",
    text[:cut].count("\n"),
)
