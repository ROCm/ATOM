# REVIEW.md — ATOM

What a review of an ATOM PR is for, written by ATOM's code owners. The `review-pr` skill
reads this file first; a human reviewer can use it the same way. It defers to `CLAUDE.md`
and `docs/` for how ATOM works and does not restate them. The checks that turn each line
below into a command live in `.claude/skills/review-pr/_rules_data.py` (family K; each line
names its item).

## What failure looks like here

- **Any code**: it is wrong. The code gives a wrong result, crashes, hangs, runs out
  of memory or loses data, shown at its line, at an input the finding names
  where it can. The lines below name the failures particular to ATOM. (K11)
- **Shared engine code** (`atom/model_engine/`, `atom/config.py`, common layers in
  `atom/model_ops/`, connector bases in `atom/kv_transfer/`, the speculative decoding
  drafters in `atom/spec_decode/`): it grows a field or branch that exists for one mode,
  model or flag, or a `getattr` / `hasattr` default that only a test stand-in needs. The
  feature keeps its state in its own module and plugs in through a generic hook, and a
  test stand-in carries the fields the code reads. A red flag: the PR adds its new field
  to unrelated test stand-ins. (K7)
- **Model ops and models**: it takes the wrong path. A gate sends some arch, dtype or
  topology to the wrong kernel, or ATOM probes aiter (`hasattr`, `getattr`, `inspect`,
  `try: import`) or copies aiter's dispatch rule instead of calling aiter. (K9)
- **Anything that runs every step or layer, and the memory the PR keeps**: it gets
  slower or larger on the default path. `.claude/skills/review-pr/references/maintainer-lens.md` §3.4 sets the bar. (K6)
- **Docs, recipes, docstrings, comments, `CLAUDE.md`, `.claude/`, `atom/utils/envs.py`
  and `docs/environment_variables.md`**: it lies. The text that goes false is usually
  outside the diff, so grep the whole tree for each name the PR changes. (K2)
- **Config, env vars and CLI flags**: it misroutes. A value sends users down a different
  path than its name, its docs row or its default say, or changes behaviour without
  changing the compile-cache key. (K10)
- **The squash text**: it lies or tells history. A squash merge writes the PR title and
  body to main (repo setting `PR_TITLE` / `PR_BODY`), so status, review history,
  `[skip ci]`, and claims false at head land on main. (K1)
- **Tests**: they guard nothing. A new guard or wiring that no unit test fails
  without, a test its suite skips, a test that passes only after another one ran, or a
  test that sets private state instead of going through the production writer. (K4;
  whether it ran at this head is K5)
- **Test placement**: a test sits in a suite its needs do not put it in. ATOM's unit tests
  are three suites by directory: `tests/gpu/` (needs a GPU), `tests/compile_only/` (needs
  aiter / triton / FlyDSL, no GPU), the rest of `tests/` (neither). No test skips because
  a GPU or that stack is missing, or because this aiter / FlyDSL / ROCm or this GPU lacks
  a feature: an arch-bound test takes the `arch` marker and asserts the capability. (K13)
- **Callers**: it breaks code that landed after the PR branched. A name or signature the
  PR changes or removes is still used on the base it merges into -- its branch's current
  tip (a stacked PR's base is another branch; a fork's `origin` is the fork). (K3)
- **Lint and format**: it silences a check instead of passing it. ATOM allows no
  suppression: no new `# noqa`, `# type: ignore`, `# fmt: off` / `# fmt: skip`, or
  `pyproject.toml` ignore entry, with or without a reason. The code changes until black
  and ruff pass on it. (K12)

## How findings are written

- Every finding names `file:line` at the PR head (the file alone for one about the whole
  file; the PR-body sentence; a caller on the base branch at its tip, K3) and what is
  there. A guess from a name is not a finding.
- Name the class, not one instance: list every site with the same shape, so all of them
  get fixed in one round. (K8)
- Read runtime evidence; do not run it. CI logs and JUnit reports are evidence when they
  are for this head, or when the commits since do not touch the path they measure. The
  PR's own numbers are the author's report of a run, not a run you read: cite them as
  author-reported, at the SHA they name. (K5)
- Severity: **Important** (🔴/⚠️) is a defect, or a break of a rule above or of a
  `review-pr` rule whose title is marked 🔴 or ⚠️, this PR brings in; a rule's own 📝
  case, or a cost only estimated or an intent asked about with nothing at its line, is
  a Nit. A suspected mechanism is traced to its end before it is filed; where its next link is outside
  what the review can read, the finding asks for that evidence, no guess (K5).
  **Nit** (📝) is a small change worth making; at most three new ones per review (one
  still open from an earlier review stays listed until it is closed). **Pre-existing**
  (`📝 Pre-existing:`) is a defect already on main; it never decides the verdict. A
  sibling of the defect a PR fixes, left unfixed, is the PR's: its fix is incomplete
  (K8).
- Formatting and naming taste are not findings: black and ruff run in CI. A
  suppression that keeps them from flagging a line is a finding. (K12)
- The review's first line is its verdict with a count (`Review: ⚠️ NEEDS WORK — 2
  Important, 1 Nit`), including when there is nothing to fix (`0 Important, 0 Nit`).

## Paths to skip

- Generated: `atom/entrypoints/grpc/atom_grpc_pb2*.py`,
  `atom/model_engine/zmq_protocol/engine_v1_pb2.py` (protoc output) and lock files
  (`*.lock`). Review the `.proto` or manifest change instead.
- Vendored: the upstream protos under `atom/mesh/proto/envoy/`, `udpa/`, `validate/`
  and `xds/` (pinned by `atom/mesh/proto/manifest.json`). Review the manifest change.
- Style only: the vendored FlyDSL trees `atom/models/glm52/mono/kernels/` and
  `tests/models/glm52/kernels/` are exempt from black and ruff in `pyproject.toml`.
  Review what they do, not how they are formatted.
