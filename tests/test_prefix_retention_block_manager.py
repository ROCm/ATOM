# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PREFIX_CACHE_PROMPT_ONLY and ATOM_STATE_CHECKPOINTS_PER_PATH on a real
`BlockManager`: a request ends, images are demoted, evicted and restored, and
what a resume reads is compared with what was computed."""

import random

import pytest
from test_state_checkpoint import (
    BLOCK,
    PAGED_COPY_RUNTIME,
    ckpt_config,
    make_block_manager,
)

from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

PROMPT_ONLY = "ATOM_PREFIX_CACHE_PROMPT_ONLY"
PER_PATH = "ATOM_STATE_CHECKPOINTS_PER_PATH"
INTERVAL = 4 * BLOCK
UNITS = PAGED_COPY_RUNTIME.checkpoint_spec.units_per_checkpoint


def make_manager(monkeypatch, prompt_only="1", per_path="2", blocks=400, **config):
    for name, value in ((PROMPT_ONLY, prompt_only), (PER_PATH, per_path)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return make_block_manager(
        ckpt_config(
            num_kvcache_blocks=blocks,
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            max_model_len=1024,
            pool_entries={"state": 8},
            state_checkpoint_interval_tokens=INTERVAL,
            **config,
        ),
        state_runtime=PAGED_COPY_RUNTIME,
    )


def digest(tokens):
    """Stands for the state after `tokens`, and for the KV of their last block."""
    return hash(tuple(tokens))


class Engine:
    """Runs requests on a `BlockManager` and holds the contents of its state
    slots and page units. Both depend on every token before them, so an image
    filed under another position, or a unit reused while an image or a block
    still names it, fails the forward that reads it (`_forward`)."""

    def __init__(self, bm, seed=0):
        self.bm, self.rng = bm, random.Random(seed)
        self.slots, self.units = {}, {}
        self.prefilling = set()

    @property
    def store(self):
        return self.bm.paged_state_checkpoints.store

    def admit(self, seq):
        hit = self.bm.can_allocate(seq)
        if hit < 0 or not self.bm.allocate(seq, hit):
            return False
        seq.hit = seq.num_cached_tokens
        self.slots[seq.state_slot] = None
        self.prefilling.add(seq.id)
        return True

    def step(self, seqs):
        """One batch: its copies, then a prefill chunk or a decode per request."""
        ops = self.bm.take_state_maintenance_ops()
        for op in ops.checkpoint_stores:
            for part, unit in enumerate(op.unit_ids):
                self.units[unit] = (self.slots[op.src_slot], part)
        for op in ops.checkpoint_restores:
            parts = [self.units[unit] for unit in op.unit_ids]
            state = parts[0][0]
            assert parts == [(state, part) for part in range(UNITS)]
            self.slots[op.dst_slot] = state
        for seq in seqs:
            seq.num_forwards += 1
            start = seq.num_cached_tokens
            if seq.id in self.prefilling:
                end = min(seq.num_tokens, start + INTERVAL)
                end = self.bm.checkpoint_cut(seq, start, end) or end
                self._forward(seq, start, end)
                self.bm.hash_blocks(seq, end - start, start_tokens=start)
                seq.num_cached_tokens = end
                if end == seq.num_tokens:
                    self.prefilling.discard(seq.id)
                    seq.append_token(self.rng.randrange(1000))
                continue
            self._forward(seq, start, seq.num_tokens)
            seq.append_token(self.rng.randrange(1000))
            seq.num_cached_tokens = seq.num_tokens - 1
            self.bm.hash_decode_blocks(
                seq,
                seq.num_tokens - 1,
                next_forward_tokens=0 if self.is_done(seq) else 1,
                snapshot_step=0,
            )

    def _forward(self, seq, start, end):
        tokens, table = list(seq.token_ids[:end]), seq.block_table
        if start:
            assert self.slots[seq.state_slot] == digest(tokens[:start]), start
        for i in range(start // BLOCK):
            assert self.units[table[i]] == digest(tokens[: (i + 1) * BLOCK]), i
        self.slots[seq.state_slot] = digest(tokens)
        for i in range(start // BLOCK, (end + BLOCK - 1) // BLOCK):
            self.units[table[i]] = digest(tokens[: (i + 1) * BLOCK])

    @staticmethod
    def is_done(seq):
        return seq.num_completion_tokens >= seq.max_tokens

    def start(self, prompt, answer=1):
        """Admit `prompt` and run it until it has `answer` tokens."""
        seq = new_seq(prompt, answer)
        self.bm.complete_previous_state_batch()
        assert self.admit(seq)
        return self.finish(seq)

    def finish(self, seq):
        while not self.is_done(seq):
            if seq.id not in self.prefilling:
                self.bm.may_append(seq)
            self.step([seq])
            if not self.is_done(seq):
                self.bm.complete_previous_state_batch()
        return seq

    def run(self, prompt, answer=1):
        seq = self.start(prompt, answer)
        self.bm.deallocate(seq)
        return seq

    def images(self, prompt):
        """`{position: is it demoted}` of the images on `prompt`'s path."""
        chain = self.bm.full_prompt_chain(new_seq(prompt))
        return {
            (i + 1) * BLOCK: self.store.is_demoted(h)
            for i, h in enumerate(chain)
            if self.store.contains_or_pending(h)
        }

    def demoted(self, prompt):
        return [pos for pos, demoted in self.images(prompt).items() if demoted]

    def evict_one(self):
        """Take one more unit than is vacant, as an admission would."""
        kv, evicted = self.bm.kv, self.store.evictions
        assert self.store.ensure_free_units(kv.num_free - kv.num_reusable_free + 1)
        assert self.store.evictions == evicted + 1

    def evict_demoted(self, *prompts):
        """Evict until no image on `prompts` is demoted: `(prompt, position)`
        of each, in the order they went."""
        order = []
        while any(self.demoted(p) for p in prompts):
            before = [(i, x) for i, p in enumerate(prompts) for x in self.images(p)]
            self.evict_one()
            after = [(i, x) for i, p in enumerate(prompts) for x in self.images(p)]
            order += [image for image in before if image not in after]
        return order


def new_seq(prompt, answer=1):
    return Sequence(
        list(prompt), BLOCK, SamplingParams(max_tokens=answer), has_per_req_cache=True
    )


# Images at 16, 32, 48 and 64 (the prompt end), then half a block.
LONG_A, LONG_B = range(1000, 1066), range(2000, 2066)
# Images at 16, 32 and 48: one of them past a cap of 2.
SHORT_A, SHORT_B = range(1000, 1050), range(2000, 2050)


class TestEvictionOrder:
    def test_each_path_loses_its_shallowest_image_first(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(LONG_A)
        engine.run(LONG_B)
        assert engine.evict_demoted(LONG_A, LONG_B) == [
            (0, 16),
            (0, 32),
            (1, 16),
            (1, 32),
        ]
        for prompt in (LONG_A, LONG_B):
            assert engine.images(prompt) == {48: False, 64: False}

    def test_the_path_that_ended_first_loses_its_image_first(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(SHORT_A)
        engine.run(SHORT_B)
        assert engine.evict_demoted(SHORT_B, SHORT_A) == [(1, 16), (0, 16)]

    def test_an_image_demoted_again_after_a_restore_goes_last(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(SHORT_A)
        engine.run(SHORT_B)
        fork = engine.start([*SHORT_A[:18], *range(30)])
        assert fork.hit == 16 and engine.demoted(SHORT_A) == []
        engine.bm.deallocate(fork)
        assert engine.demoted(SHORT_A) == engine.demoted(SHORT_B) == [16]
        assert engine.evict_demoted(SHORT_A, SHORT_B) == [(1, 16), (0, 16)]

    def test_a_demoted_image_goes_before_older_content(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(SHORT_A[:34])  # 16 and 32: both within the cap
        engine.run(SHORT_B)
        engine.evict_one()
        assert engine.images(SHORT_B) == {32: False, 48: False}
        assert engine.images(SHORT_A[:34]) == {16: False, 32: False}


class TestRestore:
    """`Engine` checks the state and the blocks every resume reads."""

    @pytest.mark.parametrize("same, hit", [(20, 16), (40, 32), (60, 48), (66, 64)])
    def test_a_resume_takes_the_deepest_image_it_shares(self, monkeypatch, same, hit):
        engine = Engine(make_manager(monkeypatch))
        engine.run(LONG_A)
        assert engine.demoted(LONG_A) == [16, 32]
        assert engine.run([*LONG_A[:same], *range(30)], answer=9).hit == hit

    def test_after_an_eviction_it_falls_back_to_what_is_left(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(LONG_A)
        engine.evict_demoted(LONG_A)
        assert engine.run([*LONG_A[:40], *range(30)]).hit == 0
        assert engine.run([*LONG_A[:60], *range(30)]).hit == 48

    def test_a_shared_image_outlives_the_session_that_ends(self, monkeypatch):
        engine = Engine(make_manager(monkeypatch))
        engine.run(LONG_A[:34])
        first, second = (
            engine.start([*LONG_A[:34], *range(n, n + 40)]) for n in (0, 500)
        )
        assert first.hit == second.hit == 32
        engine.bm.deallocate(first)  # `second` still runs
        # 32 is past the cap on this path and stays; 48 was `first`'s alone.
        assert engine.demoted(first.token_ids[:74]) == [16, 48]
        engine.evict_demoted(first.token_ids[:74])
        engine.bm.deallocate(second)
        assert engine.images(LONG_A[:34]) == {32: False}
        assert engine.run([*LONG_A[:34], *range(900, 930)]).hit == 32

    def test_an_image_being_restored_is_passed_over(self, monkeypatch):
        """Its owner ends between a reader's admission and the copy."""
        engine = Engine(make_manager(monkeypatch))
        owner = engine.start(LONG_A)
        reader = new_seq([*LONG_A[:20], *range(30)])
        assert engine.admit(reader) and reader.num_cached_tokens == 16
        engine.bm.deallocate(owner)
        assert engine.demoted(LONG_A) == [16, 32]
        engine.evict_one()
        assert list(engine.images(LONG_A)) == [16, 48, 64]
        engine.finish(reader)  # reads what the copy brought

    @pytest.mark.parametrize("prompt_only", ["0", "1"])
    @pytest.mark.parametrize("per_path", ["0", "1", "2"])
    def test_random_conversations(self, monkeypatch, prompt_only, per_path):
        """Turns that extend, rewrite or resend with the answer, some sharing a
        start, in a pool small enough to evict and to preempt."""
        hits = preempted = evicted = demoted = 0
        for seed in range(4):
            bm = make_manager(
                monkeypatch, prompt_only, per_path, blocks=(170, 100)[seed % 2]
            )
            engine, rng = Engine(bm, seed), random.Random(seed)
            common = [rng.randrange(1000) for _ in range(40)]
            waiting, running = [], []
            for _ in range(6):
                new = [rng.randrange(1000) for _ in range(rng.randint(10, 90))]
                seq = new_seq(rng.choice(([], common)) + new, rng.choice((1, 9, 40)))
                seq.turns_left = 5
                waiting.append(seq)
            while waiting or running:
                bm.complete_previous_state_batch()
                for seq in running[:]:  # preempting pops from it
                    if seq.id in engine.prefilling:
                        continue
                    while seq in running and not bm._has_page_units(
                        bm.append_blocks_needed(seq)
                    ):
                        victim = running.pop()
                        bm.deallocate(victim)
                        waiting.insert(0, victim)
                        preempted += 1
                    if seq in running:
                        bm.may_append(seq)
                while waiting and len(running) < 4 and engine.admit(waiting[0]):
                    hits += waiting[0].hit > 0
                    running.append(waiting.pop(0))
                assert running, "nothing runs and nothing can be admitted"
                engine.step(running)
                for seq in [s for s in running if engine.is_done(s)]:
                    running.remove(seq)
                    bm.deallocate(seq)
                    if seq.turns_left == 1:
                        continue
                    prompt = list(seq.token_ids[: seq.num_prompt_tokens])
                    kind = rng.random()
                    if kind < 0.2:  # goes on from an earlier point
                        prompt = prompt[: rng.randint(1, len(prompt))]
                    elif kind < 0.4:  # resends the answer too
                        prompt = list(seq.token_ids)
                    prompt += [rng.randrange(1000) for _ in range(rng.randint(1, 30))]
                    turn = new_seq(prompt, rng.choice((1, 9, 40)))
                    turn.turns_left = seq.turns_left - 1
                    waiting.append(turn)
            fates = bm.state_checkpoint_fates()
            evicted += fates["checkpoints_evicted"]
            demoted += fates.get("path_cap_demoted", 0)
            held = UNITS * len(engine.store.records)
            assert bm.kv.num_free == bm.kv.num_usable_blocks - held
        # The run did what it is here for.
        assert hits > 20 and evicted > 20 and preempted > 0
        assert (demoted > 0) is (per_path != "0")


class TestPromptOnly:
    @pytest.mark.parametrize("prompt_only, cached", [("1", 16), ("0", 24)])
    def test_generated_blocks_go_back_empty(self, monkeypatch, prompt_only, cached):
        engine = Engine(make_manager(monkeypatch, prompt_only, "0"))
        kv = engine.bm.kv
        seq = engine.run(LONG_A, answer=34)  # 66 + 33 tokens forwarded: 24 blocks
        assert seq.num_completion_tokens == 34
        images = UNITS * len(engine.store.records)
        assert kv.num_reusable_free == cached
        assert kv.num_free == kv.num_usable_blocks - images

    def test_the_block_the_prompt_ends_in_is_left_unnamed(self, monkeypatch):
        """And the hash of the full block before it is what it is when off."""
        hashes = {}
        for prompt_only in ("0", "1"):
            engine = Engine(make_manager(monkeypatch, prompt_only, "0"))
            seq = engine.start(LONG_A, answer=9)
            block = engine.bm.kv.block
            hashes[prompt_only] = [block(i).hash for i in seq.block_table[:17]]
            engine.bm.deallocate(seq)
            assert engine.run([*LONG_A, *range(30)]).hit == 64
        assert hashes["1"][:16] == hashes["0"][:16] and -1 not in hashes["1"][:16]
        assert hashes["1"][16] == -1 != hashes["0"][16]

    @pytest.mark.parametrize("by", ["prefill", "decode"])
    def test_a_forward_past_the_prompt_files_no_image(self, monkeypatch, by):
        """It ends on a rung, 4 tokens past the last block the prompt fills: an
        image filed there would hold a later state than its hash says. By a
        request prefilling its output again after a preemption, or by the decode
        that names the blocks its prefill did not."""
        engine = Engine(make_manager(monkeypatch))
        bm, prompt = engine.bm, range(62)
        seq = new_seq(prompt, answer=9)
        for token in range(500, 508):
            seq.append_token(token)
        assert engine.admit(seq)
        engine._forward(seq, 0, 64)
        if by == "prefill":
            bm.hash_blocks(seq, 64, start_tokens=0, next_forward_tokens=1)
        else:
            bm.hash_decode_blocks(seq, 64, next_forward_tokens=1, snapshot_step=0)
        seq.num_cached_tokens = 64
        named = [bm.kv.block(i).hash != -1 for i in seq.block_table[14:16]]
        assert named == [True, False]
        bm.deallocate(engine.finish(seq))
        assert engine.images(prompt) == {}
        assert engine.run([*prompt, *range(30)]).hit == 0


@pytest.mark.parametrize(
    "per_path, demoted",
    [("0", []), ("1", [16, 32, 48]), ("2", [16, 32]), ("3", [16])],
)
def test_an_explicit_cap(monkeypatch, per_path, demoted):
    engine = Engine(make_manager(monkeypatch, per_path=per_path))
    engine.run(LONG_A)
    assert engine.demoted(LONG_A) == demoted


class TestUnsetTakesTheConfigsValue:
    """Either switch unset (or empty) takes its `Config` field
    (`prefix_cache_prompt_only`, `state_checkpoints_per_path`), itself None
    (off) unless the model or the launch gives it a value; a set variable
    wins, `0` included."""

    @pytest.mark.parametrize(
        "env, field, demoted",
        [
            (None, None, []),
            (None, 2, [16, 32]),
            ("", 2, [16, 32]),
            ("0", 2, []),
            ("3", 2, [16]),
        ],
    )
    def test_per_path(self, monkeypatch, env, field, demoted):
        bm = make_manager(monkeypatch, per_path=env, state_checkpoints_per_path=field)
        engine = Engine(bm)
        engine.run(LONG_A)
        assert engine.demoted(LONG_A) == demoted

    @pytest.mark.parametrize(
        "env, field, cached",
        [
            (None, None, 24),
            (None, True, 16),
            ("", True, 16),
            ("0", True, 24),
            ("1", False, 16),
        ],
    )
    def test_prompt_only(self, monkeypatch, env, field, cached):
        bm = make_manager(monkeypatch, env, "0", prefix_cache_prompt_only=field)
        Engine(bm).run(LONG_A, answer=34)
        assert bm.kv.num_reusable_free == cached
