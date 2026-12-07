# Prompt templates

Placeholders: `{{PR}}` `{{TITLE}}` `{{WORK}}` `{{SKILL}}` `{{PROJ}}`, and `{{LENS}}` /
`{{VOTER}}` that `run_one.sh` sets for each finder and verifier.

Two of them, matching the one split SKILL.md requires (Step 7.7 goes to readers who have not
seen the finders' reasoning):

- `worker.md` — a finder, Step 1b → Step 8's files, with a primary lens when several run
  at once (`ATOM_REVIEW_FINDERS`, one by default)
- `refuter.md` — a Step 7.7 verifier, a fresh agent in its own seat, writes `ballot.jsonl`
  there (`ATOM_REVIEW_VERIFIERS` seats, one by default); `_panel.py` posts a finding on a
  majority of the seats

## One principle: quote the source, do not paraphrase

Both prompts **paste the relevant SKILL.md passages verbatim** (worker pastes Step 8's
Output rules and the good/bad finding examples; refuter pastes the full Step 7.7 text),
rather than restating them. **Paraphrase is where drift gets in**; `check_prompts.py`
fails when a pasted block no longer matches SKILL.md. The examples are themselves the
standard.

The prompts' own words cover only what SKILL.md does not: where the materials are, the
read-only worktrees, Step 7.7 ownership, the land-to-disk and path operational requirements,
and the report format.
