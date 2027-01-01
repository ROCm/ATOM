# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The draft-pass machine's invariants, with no aiter and no GPU.

These are what the whole padding scheme rests on, so they belong in the CPU
suite, which every change runs. `tests/gpu/test_dspark.py` keeps the
DSpark-integration half, which needs the compiled draft and so runs in the GPU
suite only.
"""

import dataclasses

import pytest
import torch

from atom.spec_decode.draft_graph import DraftGraph, StagedInput, _grow_ring_slot


def _graph(**kw):
    """A pass over one int32 input, bound to a stub config."""
    kw.setdefault("inputs", {"row": StagedInput(dtype=torch.int32)})
    g = DraftGraph(
        forward=kw.pop("forward", lambda running_bs, **rows: running_bs), **kw
    )
    config = dataclasses.make_dataclass("C", [("max_num_seqs", int)])(256)
    return g.bind(config, torch.device("cpu"))


def test_an_unwidened_empty_batch_stages_nothing():
    """A zero-row source is valid when no widening is requested."""
    g = _graph()
    assert g.stage(0, {"row": torch.zeros(0, dtype=torch.int32)})["row"].shape[0] == 0


@pytest.mark.parametrize(("rows", "running_bs"), [(0, 4), (5, 4)])
def test_a_batch_that_cannot_be_widened_names_the_input_and_pass(rows, running_bs):
    """No last row to repeat, or more rows than the batch: refused by name."""
    g = _graph()
    with pytest.raises(AssertionError, match=rf"'row' of {g.name}.*{rows} rows"):
        g.stage(running_bs, {"row": torch.zeros(rows, dtype=torch.int32)})


def test_owning_a_recording_says_nothing_about_a_batch_it_is_not_at(
    req_graph_recordings,
):
    """The proposers widen to `running_bs` only when `is_captured` says that
    batch replays, so this answer decides whether a pad row is ever fabricated.

    It has to be about the batch it was ASKED about. Answering out of inventory
    -- "I own 48, so yes" -- would widen a 256-batch step to rows no recording
    covers, and the pass would then hand the variable-length MoE gather padded
    rows on a step that replays nothing.
    """
    g = _graph()
    req_graph_recordings.add(48, "out")
    assert g.is_captured(48)
    assert not g.is_captured(256)
    assert not g.is_captured(44)


def test_releasing_the_recordings_leaves_the_pass_runnable_eagerly(
    req_graph_recordings,
):
    """A draft pass WRITES the KV it attends, so its recording holds the base of
    the pool a decode graph does, and a sleep that frees the pool has to drop
    these too (`atom/rollout/memory_manager.py`). Nothing else has to be
    arranged: `is_captured` answers no afterwards, which is exactly the
    `ATOM_DRAFT_CUDAGRAPH=0` state, and the next warmup records again.
    """
    g = _graph()
    req_graph_recordings.add(48, "out")
    req_graph_recordings.add(64, "out")

    assert g.release_graphs() == 2
    assert not g.is_captured(48)
    assert not g.is_captured(64)
    # The staged buffers are ordinary allocations, sized once at `bind` for the
    # very reason that a capture must not be what allocates them.
    assert g.stage(2, {"row": torch.zeros(2, dtype=torch.int32)})["row"].shape[0] == 2


def test_nothing_recorded_means_no_batch_replays():
    """`ATOM_DRAFT_CUDAGRAPH=0` leaves the inventory empty, and then every
    batch must answer no -- that is what keeps the eager pass unpadded."""
    g = _graph()
    assert not any(g.is_captured(n) for n in (0, 1, 44, 48, 256))


def test_a_pass_that_stages_nothing_is_refused():
    """A fabricated row has to land somewhere. Every declared pass may pad now,
    so staging nothing is not an unpaddable pass -- it is no pass at all, and
    the flavor must decline the declaration instead."""
    with pytest.raises(AssertionError, match="stages nothing"):
        _graph(inputs={})


def test_staged_tail_repeats_a_real_row_rather_than_zero_filling():
    """Padding repeats one coherent real row instead of fabricating zeros."""
    g = _graph()
    first = g._stage_one("row", 8, torch.arange(3, dtype=torch.int32) + 100)
    assert first.tolist() == [100, 101, 102, 102, 102, 102, 102, 102]
    ptr = g._buffers["row"].data_ptr()
    second = g._stage_one("row", 4, torch.arange(2, dtype=torch.int32) + 5)
    assert second.tolist() == [5, 6, 6, 6]
    # Fixed storage: a per-step allocation would hand out a new address every
    # step, which a capture cannot follow.
    assert g._buffers["row"].data_ptr() == ptr


def test_a_producer_can_fill_fixed_storage_without_a_self_copy():
    """Direct producers must not launch a redundant copy back onto themselves."""
    g = _graph()
    produced = g.buffer("row", 3)
    produced.copy_(torch.tensor([7, 8, 9], dtype=torch.int32))
    version_after_produce = g._buffers["row"]._version

    staged = g.stage(3, {"row": produced})["row"]

    assert staged.data_ptr() == produced.data_ptr()
    assert staged.tolist() == [7, 8, 9]
    assert g._buffers["row"]._version == version_after_produce


def test_direct_fixed_storage_still_gets_a_repeated_pad_tail():
    """Only real rows are producer-owned; stage still fabricates coherent pads."""
    g = _graph()
    produced = g.buffer("row", 2)
    produced.copy_(torch.tensor([7, 8], dtype=torch.int32))

    staged = g.stage(5, {"row": produced})["row"]

    assert staged.tolist() == [7, 8, 8, 8, 8]


def test_fixed_input_and_exported_snapshot_have_separate_lifetimes():
    """The next replay reuses fixed ids while an owned snapshot may leave the GPU."""
    g = _graph()
    fixed_ids = g.buffer("row", 2)
    fixed_ids.copy_(torch.tensor([7, 8], dtype=torch.int32))
    exported_ids = fixed_ids.clone()

    staged = g.stage(2, {"row": fixed_ids})["row"]
    staged.copy_(torch.tensor([9, 10], dtype=torch.int32))

    assert staged.data_ptr() == fixed_ids.data_ptr()
    assert exported_ids.tolist() == [7, 8]
    assert staged.tolist() == [9, 10]


def test_fixed_storage_accessor_checks_role_and_capacity():
    g = _graph()
    with pytest.raises(AssertionError, match="no staged input"):
        g.buffer("missing", 1)
    with pytest.raises(AssertionError, match="capacity"):
        g.buffer("row", 257)


def test_staging_an_undeclared_role_names_it():
    g = _graph()
    with pytest.raises(
        AssertionError, match=r"\['missing'\]; declared roles are \['row'\]"
    ):
        g.stage(1, {"missing": torch.zeros(1, dtype=torch.int32)})


def test_staging_rejects_a_wrong_trailing_shape_before_identity_check():
    g = _graph(inputs={"row": StagedInput(shape=(4,), dtype=torch.int32)})
    wrong = g._buffers["row"][:2, :1]
    with pytest.raises(AssertionError, match="fixed storage expects"):
        g._stage_one("row", 2, wrong)


def test_staging_a_wrong_dtype_fails_loudly():
    g = _graph()
    with pytest.raises(AssertionError, match="baked"):
        g._stage_one("row", 4, torch.zeros(2, dtype=torch.int64))


def test_staging_a_source_whose_leading_axis_is_not_the_batch_fails_loudly():
    """Every leading-batch source is indexed as `[rows, *StagedInput.shape]`.

    MRoPE positions are the live case: they keep the token axis LAST (`[3, N]`),
    so a drafter must declare them `batch_dim=1`. Without this the mismatch
    surfaced as a `copy_` size error two frames down, which reads like a
    batch-size bug rather than a layout one.
    """
    g = _graph()
    with pytest.raises(AssertionError, match="batch at axis 0"):
        g._stage_one("row", 8, torch.zeros(3, 8, dtype=torch.int32))


def _mrope_graph():
    return _graph(
        inputs={
            "pos": StagedInput(shape=(3,), dtype=torch.int64, batch_dim=1),
            "row": StagedInput(dtype=torch.int32),
        }
    )


def test_a_batch_dim_1_input_stages_columns_and_tail_repeats_the_last_one():
    """MRoPE positions stage as the first `bs` columns of one `[3, max_num_seqs]`
    buffer, beside a leading-batch input a producer filled in place
    (`hidden_states`)."""
    g = _mrope_graph()
    src = torch.arange(6, dtype=torch.int64).view(3, 2) * 10
    g.buffer("row", 2).copy_(torch.tensor([1, 2], dtype=torch.int32))
    staged = g.stage(4, {"pos": src, "row": g.buffer("row", 2)})
    pos = staged["pos"]
    assert pos.shape == (3, 4)
    assert pos.stride() == (g._buffers["pos"].shape[1], 1)
    assert pos.tolist() == [[0, 10, 10, 10], [20, 30, 30, 30], [40, 50, 50, 50]]
    assert staged["row"].tolist() == [1, 2, 2, 2]
    assert pos.data_ptr() == g._buffers["pos"].data_ptr()


def test_a_batch_dim_1_producer_view_is_the_front_of_the_staged_one():
    """A producer-owned prefix is preserved while stage pads its tail."""
    g = _mrope_graph()
    fill = g.buffer("pos", 2)
    fill.copy_(torch.tensor([[1, 2], [3, 4], [5, 6]]))
    pos = g.stage(4, {"pos": fill})["pos"]
    assert pos.data_ptr() == fill.data_ptr() and pos.stride() == fill.stride()
    assert pos.tolist() == [[1, 2, 2, 2], [3, 4, 4, 4], [5, 6, 6, 6]]


def test_sources_that_disagree_on_the_batch_are_refused():
    """They describe one step, so one of them is not this step's."""
    g = _graph(
        inputs={
            "a": StagedInput(dtype=torch.int32),
            "b": StagedInput(dtype=torch.int32),
        }
    )
    with pytest.raises(AssertionError, match="batches of"):
        g.stage(
            8,
            {
                "a": torch.zeros(3, dtype=torch.int32),
                "b": torch.zeros(5, dtype=torch.int32),
            },
        )


def test_batch_dim_1_sources_must_agree_with_leading_ones():
    with pytest.raises(AssertionError, match="batches of"):
        _mrope_graph().stage(
            4,
            {
                "pos": torch.zeros(3, 2, dtype=torch.int64),
                "row": torch.zeros(3, dtype=torch.int32),
            },
        )


def test_warmup_runs_the_epilogue_too_not_just_the_capturable_forward(monkeypatch):
    """Warming only the capturable forward leaves the rest of the pass cold.

    Measured: `hipModuleLoadData` per rank on the 16k/20/50c reproducer went
    0 -> 4 when a block's warm was narrowed to the backbone, because the LM head
    has its own per-shape flydsl builder and it then fired mid-serve.
    """
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # capture needs a GPU
    ran = []
    g = _graph(
        forward=lambda running_bs, **rows: ran.append("forward"),
        epilogue=lambda out, running_bs, **rows: ran.append("epilogue"),
    )
    g.warmup(8)
    assert ran == ["forward", "epilogue"]


def test_warmup_happens_before_the_capture_gate(monkeypatch):
    """A pass that captures nothing is still WARMED.

    That ordering is deliberate -- the JIT is worth paying at startup either
    way -- but it means turning capture off does not keep a flavor's forward
    off the startup sweep. A flavor whose model cannot answer it must decline
    the whole pass.
    """
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")
    ran = []
    g = _graph(forward=lambda running_bs, **rows: ran.append("forward"))
    assert not g.will_capture
    g.warmup(8)
    assert ran == ["forward"]


def test_warmup_inputs_sees_the_pass_own_buffers(monkeypatch):
    """The seed writes into the staging buffers, not into copies of them: the
    warm batch has to be the one the forward then reads."""
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # capture needs a GPU
    g = _graph(warmup_inputs=lambda running_bs, **rows: rows["row"].fill_(7))
    g.warmup(4)
    assert g._buffers["row"][:4].tolist() == [7, 7, 7, 7]


def test_a_captured_epilogue_can_feed_output_back_to_fixed_input(monkeypatch):
    """Serial passes may make the next replay consume the previous output."""
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")  # exercise eager equivalent

    def epilogue(out, running_bs, *, row):
        row.copy_(out[:running_bs])
        return row

    g = _graph(
        forward=lambda running_bs, *, row: row + 1,
        epilogue=epilogue,
        capture_epilogue=True,
    )
    produced = g.buffer("row", 2)
    produced.copy_(torch.tensor([10, 20], dtype=torch.int32))

    first = g.run(2, **g.stage(2, {"row": produced}))
    second = g.run(2, **g.stage(2, {"row": first}))

    assert first.data_ptr() == produced.data_ptr()
    assert second.data_ptr() == produced.data_ptr()
    assert second.tolist() == [12, 22]


def test_run_replays_the_recording_instead_of_the_forward(req_graph_recordings):
    """The replay seam. A `run` that returned the recorded output WITHOUT
    replaying would serve every step the previous step's draft tokens, and
    nothing else in the suite would notice."""
    replays, forwards = [], []

    g = _graph(forward=lambda running_bs, **rows: forwards.append(running_bs))
    src = {"row": torch.zeros(4, dtype=torch.int32)}

    assert not g.is_captured(4)
    g.run(4, **g.stage(4, src))
    assert (forwards, replays) == ([4], []), "no recording: must run the forward"

    req_graph_recordings.add(4, "recorded", on_replay=lambda: replays.append(1))
    assert g.is_captured(4)
    assert g.run(4, **g.stage(4, src)) == "recorded"
    assert (forwards, replays) == ([4], [1]), "recorded: must replay, not re-run"


def test_a_replay_hands_back_a_value_not_the_recordings_own_storage(
    req_graph_recordings,
):
    """What `run` returns has to survive the next replay of any other size.

    The recording's tensors are allocated inside the capture, so they live in
    the pool every captured size shares; the pool packs a later size's capture
    into memory the earlier ones released, and a replay rewrites every address
    it recorded whatever holds it now. Holding a Python reference does not
    stop that -- which is exactly why this cannot be left to the caller.

    Written as "the recording changing underneath must not change what was
    handed out", because that is the failure: DSpark's draft ids are read a
    step later as the next forward's `input_ids`, and another size's replay
    had turned them into that size's activations. The target's embedding
    gathered on those floats and faulted all eight ranks.
    """

    ids = torch.full((4, 3), 9, dtype=torch.int32)
    conf = torch.zeros(4, 3)
    g = _graph(epilogue=lambda *_, **__: (ids, conf), capture_epilogue=True)
    g.warmup(4)

    got_ids, got_conf = g.run(
        4, **g.stage(4, {"row": torch.zeros(4, dtype=torch.int32)})
    )
    assert got_ids.tolist() == ids.tolist(), "the replay's values, unchanged"

    # A later replay at another size lands on the recording's storage.
    ids.fill_(1234)
    conf.fill_(5.0)
    assert got_ids.tolist() != ids.tolist(), "handed out a window into the recording"
    assert got_conf.tolist() != conf.tolist(), "every output, not just the ids"


def test_a_replay_hands_back_an_output_the_forward_owns_without_a_copy(
    req_graph_recordings,
):
    """An output outside the pool -- a buffer the forward owns, as the mono
    draft head's ids and confidences -- is no storage the pool re-issues: a
    replay hands it back as the eager pass would, copying only the pool's."""
    ids = torch.full((4, 3), 9, dtype=torch.int32)
    conf = torch.zeros(4, 3)
    req_graph_recordings.owned.append(ids)
    g = _graph(epilogue=lambda *_, **__: (ids, conf), capture_epilogue=True)
    g.warmup(4)

    got_ids, got_conf = g.run(
        4, **g.stage(4, {"row": torch.zeros(4, dtype=torch.int32)})
    )
    assert got_ids is ids, "the forward's own buffer, not a copy"
    assert got_conf is not conf and torch.equal(got_conf, conf), "the pool's, copied"


def test_the_eager_path_hands_back_what_it_allocated():
    """...and only a replay needs the copy.

    Without a recording the pass allocates normally, where holding the
    reference is what keeps the storage. Copying there would be pure cost, so
    the identity is asserted rather than left to inspection.
    """
    made = torch.zeros(2, 3)
    g = _graph(
        forward=lambda running_bs, **rows: made,
        epilogue=lambda out, running_bs, **rows: out,
        capture_epilogue=True,
    )
    assert not g.is_captured(2)
    assert g.run(2, **g.stage(2, {"row": torch.zeros(2, dtype=torch.int32)})) is made


def test_a_dummy_replays_in_lockstep_with_the_real_ranks(req_graph_recordings):
    """`is_dummy_run` is per-rank, so no decision that feeds a collective may
    read it.

    One DP step has the rank holding work running real while the others run
    dummies purely to reach the collectives. Gating the replay on dummy-ness
    therefore splits the group: the real rank replays a recorded collective
    while the rest issue it eagerly, and all of them wait forever. Measured on
    V4-Flash-DSpark tp8 + DPA -- one 32-token request hung 8/8 with exactly
    that split (rank 0 `dummy=False` replaying, ranks 1-7 `dummy=True` eager),
    and returned in 1.0s once the term was gone.

    A dummy is safe to replay because `warmup` asserts the recording was made
    on a REAL context: the graph holds the real branch, and doing a real rank's
    work alongside it is the dummy's whole purpose.
    """
    replays, forwards = [], []

    g = _graph(forward=lambda running_bs, **rows: forwards.append(running_bs))
    req_graph_recordings.add(1, "recorded", on_replay=lambda: replays.append(1))
    src = {"row": torch.zeros(1, dtype=torch.int32)}

    for _dummy in (False, True):
        assert g.run(1, **g.stage(1, src)) == "recorded"
        assert " graph" in g.label(1, 1)
    assert (forwards, replays) == ([], [1, 1]), "both ranks replay, neither runs"


def test_the_replay_decision_is_a_function_of_the_batch_and_nothing_else():
    """Every term the decision reads has to be one the whole DP group agrees on.

    `running_bs` is, having been reduced in `sync_dp_metadata`. The step's own
    kind is not: `is_dummy_run` is per-rank, and so is `is_prefill` (one rank
    prefills while another decodes). Either would split the group into two
    collective widths -- the first one measured, V4-Flash-DSpark tp8 + DPA
    hanging 8/8 on the first real decode.

    Pinned as an interface property rather than a value: the decision takes the
    batch and nothing else, so a future term cannot be added without changing
    this signature.
    """
    import inspect

    params = list(inspect.signature(DraftGraph.is_captured).parameters)
    assert params == ["self", "running_bs"], (
        f"is_captured grew a term beyond the agreed batch: {params}. Anything "
        "keyed on the step's kind is per-rank and hangs the DP group."
    )


def test_the_capture_gate_reaches_the_env_that_names_it(monkeypatch):
    """The env has to be the answer, not merely documented as the answer.

    It once was not: the flag behind this was a literal False while
    `ATOM_DRAFT_CUDAGRAPH` sat in envs.py with no reader at all, so setting it
    enabled nothing -- and nothing noticed, because the default was off then too.
    """
    g = _graph()
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "0")
    assert not g.will_capture
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "1")
    assert g.will_capture


def test_unsupported_capture_still_warms_both_halves(monkeypatch):
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "1")
    calls = []
    g = _graph(
        forward=lambda running_bs, **_: calls.append("backbone"),
        epilogue=lambda out, running_bs, **_: calls.append("head"),
        capture_supported=False,
    )
    assert not g.will_capture
    assert g.warmup(2) is None
    assert calls == ["backbone", "head"]
    assert not g.is_captured(2)


@pytest.mark.parametrize("ladder", [(8, 4), (4, 8)])
def test_draft_graph_two_slot_ring_mixed_and_release(req_graph_recordings, ladder):
    i32, owned8 = torch.int32, torch.zeros((8, 3))
    req_graph_recordings.owned.append(owned8)
    p4, p8 = torch.ones((4, 3), dtype=i32), torch.full((8, 3), 2, dtype=i32)
    pc, po = torch.full((4, 3), 0.5), torch.ones((4, 3), dtype=i32)
    o4, o8 = (p4, pc, po), (p8, owned8, None)
    kw = {"epilogue": lambda o, bs, **_r: o, "capture_epilogue": True}
    g = _graph(forward=lambda bs, **_r: o4 if bs == 4 else o8, **kw)
    with torch.inference_mode():
        for bs in ladder:
            g.warmup(bs)
        (s0, c0, o0), (s1, c1, o1) = g._out_ring
        assert s0.shape == s1.shape == (8, 3) and s0.data_ptr() != s1.data_ptr()
        assert c0.shape == c1.shape == o0.shape == o1.shape == (4, 3)
        b = ((4, 5), i32, "cpu"), ((4, 3), torch.int64, "cpu"), ((4, 3), i32, "meta")
        for sh, dt, dv in b:
            t = torch.empty(sh, dtype=dt, device=dv)
            pytest.raises(ValueError, _grow_ring_slot, s0, t, 1)
        z4, z8 = {"row": torch.zeros(4, dtype=i32)}, {"row": torch.zeros(8, dtype=i32)}
        p4.fill_(11), pc.fill_(0.25), po.fill_(3)
        a0, ac, ao = g.run(4, **g.stage(4, z4))
        p4.fill_(12), pc.fill_(0.75), po.fill_(4)
        b0, bc, bo = g.run(4, **g.stage(4, z4))
        assert (a0.shape, int(a0[0, 0]), float(ac[0, 0])) == ((4, 3), 11, 0.25)
        assert (int(ao[0, 0]), int(b0[0, 0]), float(bc[0, 0])) == (3, 12, 0.75)
        gp = [x.data_ptr() for x in (a0, ac, b0, bc, bo)]
        assert int(bo[0, 0]) == 4 and gp == [x.data_ptr() for x in (s0, c0, s1, c1, o1)]
    d0, dc, do = (p8.fill_(22), g.run(8, **g.stage(8, z8)))[1]
    assert (d0.shape, d0.data_ptr(), int(d0[7, 2])) == ((8, 3), s0.data_ptr(), 22)
    assert dc is owned8 and do is None and g.release_graphs() == 2
    assert g._out_ring is None and g._out_slot == 0
