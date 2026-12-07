# Where this skill's judgement comes from

`SKILL.md` is the **bot pipeline**: what each step fetches, what each gate requires, what
the finders and the verifiers are asked. It does not invent the standard it applies, and
ROCm/ATOM PR #2762 supersedes neither document that holds it. Both arrived with #2871 and
both are cited rather than replaced.

- **`maintainer-lens.md`** — the maintainer's lens, written by the ATOM maintainers (its
  §3.4 host-time threshold is the maintainer's 2026-11 rule), moved here when the bot
  pipeline took the `SKILL.md` path. Its section 3 is what a
  human applies by hand, and the `N1`-`N6` rules in `_rules_data.py` are distilled from it: a
  reviewer reading the lens and a bot applying `N1`-`N6` are applying the same standard.
  **Read this file to review a PR yourself.**
- **`rule-catalog.md`** — the team rule catalog. `_rules_data.py` shares its A-G taxonomy and
  rule ids by descent; it carries rules the catalog does not, and not the `P1`-`P5`
  performance family, which had no ATOM citation.

This lives here rather than in `SKILL.md` because `SKILL.md` is injected into every review
prompt; provenance a reviewer reads once does not need to
cost attention on every run.
