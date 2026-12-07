# Prompt templates

Placeholders: `{{PR}}` `{{TITLE}}` `{{WORK}}` `{{SKILL}}` `{{PROJ}}`, and `{{VOTER}}`, the verifier's
seat name, that `run_one.sh` sets.

Two of them:

- `worker.md` -- the finder, Step 1a -> Step 8's files.
- `refuter.md` -- the Step 7.7 verifier, a fresh agent in its own seat, writes
  `ballot.jsonl` there.

Both point the agent at SKILL.md rather than restating it, so the standard has one copy.
