# REVIEW.md — ATOM

What a review of an ATOM PR is for, written by ATOM's code owners. The `review-pr` skill
reads this file first; a human reviewer can use it the same way. It defers to `CLAUDE.md`
and `docs/` for how ATOM works and does not restate them. The checks that turn each line
below into a command live in `.claude/skills/review-pr/rules.md` (family K).

## What failure looks like here

- **Shared engine code** (`atom/model_engine/`, `atom/config.py`, common layers in
  `atom/model_ops/`, connector bases in `atom/kv_transfer/`): it grows a field or branch
  that exists for one mode, model or flag. The feature keeps its state in its own module
  and plugs in through a generic hook. A red flag: the PR adds its new field to unrelated
  test stand-ins.
- **Model ops and models**: it takes the wrong path. A gate sends some arch, dtype or
  topology to the wrong kernel, or ATOM probes aiter (`hasattr`, `getattr`, `inspect`,
  `try: import`) or copies aiter's dispatch rule instead of calling aiter.
- **Anything that runs every step or layer**: it gets slower or larger on the default
  path. `.claude/skills/review-pr/references/maintainer-lens.md` §3.4 sets the bar.
- **Docs, recipes, docstrings, comments, `CLAUDE.md`, `.claude/`, `atom/utils/envs.py`
  and `docs/environment_variables.md`**: it lies. The text that goes false is usually
  outside the diff, so grep the whole tree for each name the PR changes.
- **Config, env vars and CLI flags**: it misroutes. A value sends users down a different
  path than its name, its docs row or its default say.
- **The squash text**: it lies or tells history. A squash merge writes the PR title and
  body to main (repo setting `PR_TITLE` / `PR_BODY`), so status, review history,
  `[skip ci]`, and claims false at head land on main.
- **Tests**: they guard nothing. A new guard or wiring that no CPU-lane test fails
  without, a test the CPU lane skips, a test that passes only after another one ran, or a
  test that sets private state instead of going through the production writer.
- **Callers**: it breaks code that landed after the PR branched. A name or signature the
  PR changes or removes is still used on the base branch's current tip (a stacked PR's
  base is another branch; a fork's `origin` is the fork).

## How findings are written

- Every finding names `file:line` at the PR head (or the PR-body sentence) and what is
  there. A guess from a name is not a finding.
- Name the class, not one instance: list every site with the same shape, so all of them
  get fixed in one round.
- Read runtime evidence; do not run it. CI logs, JUnit reports and the PR's own numbers
  are evidence when they are for this head, or when the commits since do not touch the
  path they measure.
- Severity: **Important** (🔴/⚠️) is a defect or rule break this PR brings in.
  **Nit** (📝) is a small change worth making; at most three per review. **Pre-existing**
  (`📝 Pre-existing:`) is a defect already on main; it never decides the verdict.
- Formatting and naming taste are not findings: black and ruff run in CI.
- The review's first line gives a count (`2 Important, 1 Nit`) or says plainly that there
  is nothing to fix.

## Paths to skip

- Generated: `atom/entrypoints/grpc/atom_grpc_pb2*.py`,
  `atom/model_engine/zmq_protocol/engine_v1_pb2.py` (protoc output) and lock files
  (`*.lock`). Review the `.proto` or manifest change instead.
- Vendored: the upstream protos under `atom/mesh/proto/envoy/`, `udpa/`, `validate/`
  and `xds/` (pinned by `atom/mesh/proto/manifest.json`). Review the manifest change.
- Style only: the vendored FlyDSL trees `atom/models/glm52/mono/kernels/` and
  `tests/models/glm52/kernels/` are exempt from black and ruff in `pyproject.toml`.
  Review what they do, not how they are formatted.
