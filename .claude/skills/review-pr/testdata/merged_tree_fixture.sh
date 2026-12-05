#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Builds a tiny git repo for selftest.sh's merged-tree and provenance checks, in <dir>:
#   A (merge base) -> B (main's tip) and A -> C1 -> C (the PR head), D (a harmless PR).
# Main (B) narrows launch(), adds a Rust caller of remove_data() with 3 arguments, a test
# building Proc with __new__, and a reference to old_helper_name(). The PR (C) narrows
# remove_data() to 2 arguments (updating the caller it knows), removes old_helper_name(),
# starts setting Proc.greedy_only in __init__ (read by run()), adds a call to launch() without the flush=
# main now requires, gates MiniMax on ATOM_HOLD_S (whose docs name only Kimi-K3) and
# on a generic switch, and drops scale()'s second
# parameter, which main's new test calls with -- once plainly (a break), once under
# pytest.raises (not a caller), next to a helper building Proc that reads only `config`
# and initialises it through a base class's __init__ (not a break, ATOM#3810's false
# row). It also narrows Grid.reshape(), a name every tensor has: main's `t.reshape(1, 2)`
# calls are not its callers and must not be checked. Prints `A B C1 C D` shas.
set -euo pipefail
R="${1:?usage: merged_tree_fixture.sh <dir>}"
mkdir -p "$R"
cd "$R"
git init -q
g() { git -c user.name=t -c user.email=t@example.com "$@"; }
w() { mkdir -p "$(dirname "$1")"; cat > "$1"; }

w atom/ops.py <<'EOF'
def launch(x, y, *, flush=None):
    return x


# padding so the two sides' edits sit in separate hunks
#
#
#
#


class Proc:
    def __init__(self):
        self.config = 1

    def run(self, a):
        return a
EOF
w atom/old.py <<'EOF'
def old_helper_name(a):
    return a
graph_hint = "CUDA graphs (launch with --no-graph-mode)"
parser.add_argument("--legacy-mode")
EOF
w atom/utils/envs.py <<'EOF'
environment_variables = {
    # Kimi-K3 P/D: holds a failed write this long before reporting it;
    # every failed receive is held.
    "ATOM_HOLD_S": lambda: 60,
    # A switch whose docs name no model.
    "ATOM_GEN_SWITCH": lambda: 1,
    # Upper bound on rows; DeepSeek-V4 takes 1536.
    "ATOM_GEN2": lambda: 1024,
    # A decode waits for a failed write this long before reporting the error.
    "ATOM_WAIT_S": lambda: 60,
    # Release prefill once pending tokens reach target_fill * max_num_batched_tokens.
    "ATOM_FILL": lambda: 0.9,
    # Read the checkpoints midstep. PAGE path only.
    "ATOM_MIDSTEP": lambda: 0,
    # Opt-in fast path.
    "ATOM_OTHER": lambda: 1,




    # Turns the fast copy on.
    "ATOM_FLAG": lambda: os.getenv("ATOM_FLAG", "0") == "1",
}
EOF
w atom/models/minimax_m3/gate.py <<'EOF'
from atom.utils import envs


def hold(wrote):
    if envs.ATOM_HOLD_S:
        return True
    return False
EOF
w atom/notes.py <<'EOF'
# old_helper_name normalises the input before the launch.
VALUE = 1
EOF
w docs/environment_variables.md <<'EOF'
| Variable | Default | Description |
|---|---|---|
| **ATOM_HOLD_S** | 60 | Kimi-K3 P/D: every failed receive is held this long. |
| **ATOM_GEN_SWITCH** | 1 | Turns the generic path on. |
| **ATOM_GEN2** | 1024 | Upper bound on rows. DeepSeek-V4 uses 1536 when unset; an explicit value applies to every case, as to every other model. |




| **ATOM_WAIT_S** | 60 | A decode waits for a failed write this long before reporting the error. |
| **ATOM_FILL** | 0.9 | Release prefill once pending tokens reach `target_fill * max_num_batched_tokens`. |
| **ATOM_MIDSTEP** | 0 | Read the checkpoints midstep. PAGE checkpoint path only. |
| **ATOM_OTHER** | 1 | Opt-in fast path. |
| **ATOM_FLAG** | 0 | Turns the fast copy on. |
EOF
w docs/guide.md <<'EOF'
The fast copy (`ATOM_FLAG`) is off by default.
Set `ATOM_FILL` lower for a faster first token.
`ATOM_NEW` picks the copy engine.
Pass `--legacy-mode` to keep the old path.
Replace the graph flags with `--no-graph-mode` for eager runs.
EOF
w mesh/lib.rs <<'EOF'
pub fn remove_data(url: String, dp: bool, ctx: u32) -> u32 {
    0
}
EOF
w mesh/use.rs <<'EOF'
fn caller() -> u32 {
    remove_data(String::new(), true, 1)
}
EOF
w atom/ops2.py <<'EOF'
def scale(x, factor):
    return x * factor
EOF
w atom/grid.py <<'EOF'
class Grid:
    def reshape(self, a, b):
        return a
EOF
g add -A && g commit -q -m A
A=$(git rev-parse HEAD)

# Main's tip.
sed -i 's/def launch(x, y, \*, flush=None):/def launch(x, y, *, flush):/' atom/ops.py
w tests/test_proc.py <<'EOF'
from atom.ops import Proc


def test_run():
    p = Proc.__new__(Proc)
    p.config = 2
    assert p.run(3) == 3
EOF
w mesh/tests.rs <<'EOF'
fn t() {
    let data = super::remove_data(String::new(), false, 7);
    let other = othercrate::remove_data(1);
}
EOF
w atom/late.py <<'EOF'
from atom.old import old_helper_name


def late(x):
    return old_helper_name(x)
EOF
w tests/test_scale.py <<'EOF'
from inspect import signature

import pytest

from atom.ops import Proc
from atom.ops2 import scale


def test_scale():
    assert scale(1, 2) == 2


def test_scale_refuses_three():
    with pytest.raises(TypeError):
        scale(1, 2, 3)


def test_scale_by_signature():
    args = dict.fromkeys(signature(scale).parameters)
    args.update(zip(args, [1]))
    scale(**args)


def _proc():
    p = Proc.__new__(Proc)
    object.__init__(p)
    return p


def test_config_only():
    assert _proc().config is not None


def test_tensor_reshape(t):
    assert t.reshape(1, 2) is not None
EOF
g add -A && g commit -q -m B
B=$(git rev-parse HEAD)

# The PR: one commit, then the head.
git checkout -q -b pr "$A"
w mesh/lib.rs <<'EOF'
pub fn remove_data(url: String, ctx: u32) -> u32 {
    0
}
EOF
w mesh/use.rs <<'EOF'
fn caller() -> u32 {
    remove_data(String::new(), 1)
}
EOF
g add -A && g commit -q -m C1
C1=$(git rev-parse HEAD)
w atom/old.py <<'EOF'
VERSION = 2
EOF
w atom/ops2.py <<'EOF'
def scale(x):
    return x
EOF
w atom/grid.py <<'EOF'
class Grid:
    def reshape(self, a):
        return a
EOF
sed -i -e 's/        self.config = 1/        self.config = 1\n        self.greedy_only = False/' \
  -e 's/        return a$/        return 0 if self.greedy_only else a/' atom/ops.py
w tests/test_pad.py <<'EOF'
from atom.ops import launch


def test_pad():
    out = launch(1, 2)
    assert out == 1
EOF
w atom/models/minimax_m3/gate.py <<'EOF'
from atom.utils import envs


def hold(wrote):
    if envs.ATOM_HOLD_S and wrote:
        return True
    if envs.ATOM_GEN_SWITCH and wrote:
        return True
    if envs.ATOM_GEN2 and wrote:
        return True
    return False
EOF
# Env definitions the PR edits (S1's claim shapes and the mentions it leaves alone):
# ATOM_WAIT_S's row gains an exception its registry comment lacks (ATOM#3907); ATOM_FILL's
# row replaces a term its comment keeps (#2037); ATOM_MIDSTEP's row lifts a limit its
# comment states (#3225); ATOM_FLAG's default flips (a doc still says off); ATOM_OTHER's
# row only grows; ATOM_NEW is introduced here.
sed -i -e 's/"ATOM_FLAG", "0") == "1",/"ATOM_FLAG", "1") == "1",\n    "ATOM_NEW": lambda: 0,/' \
  atom/utils/envs.py
sed -i -e 's/before reporting the error. |$/before reporting the error. The wait is skipped, and the error reported at once, only when the decode saw no failed write start. |/' \
  -e 's/`target_fill \* max_num_batched_tokens`/`target_fill * prefill_budget`/' \
  -e 's/midstep. PAGE checkpoint path only. |/midstep, on both the PAGE and the fork-slot path. |/' \
  -e 's/Opt-in fast path. |/Opt-in fast path. Also covers the decode path. |/' \
  -e 's/^| \*\*ATOM_FLAG\*\* | 0 | Turns the fast copy on. |$/| **ATOM_FLAG** | 1 | Turns the fast copy on. |\n| **ATOM_NEW** | 0 | Picks the copy engine. |/' \
  docs/environment_variables.md
g add -A && g commit -q -m C
C=$(git rev-parse HEAD)

# A harmless PR: one new optional parameter, nothing narrowed.
git checkout -q -b harmless "$A"
sed -i 's/    def run(self, a):/    def run(self, a, b=0):/' atom/ops.py
g add -A && g commit -q -m D
D=$(git rev-parse HEAD)
echo "$A $B $C1 $C $D"
