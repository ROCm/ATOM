# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a weight sync wrote, the same on the direct, SHM and IPC paths.

The engine fences serving from a sync's first update to its FINISH. Once a
sync has failed or been abandoned the weights are not whole, and the engine
says so with ``require_full``: then a sync completes only if it rewrote every
parameter. Coverage is by the parameter written, not the name sent, since ATOM
fuses several checkpoint tensors into one parameter.
"""

import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from conftest import atom_config_double
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.rollout.capabilities import CapabilityProviderMixin
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.weight_sync_record import WeightSyncRecord
from atom.rollout.weight_updater import WeightUpdaterMixin

HIDDEN = 4
EXPERTS = 2
INTERMEDIATE = 2
PATHS = ["direct", "shm", "ipc"]


class _Runner(WeightUpdaterMixin):
    device = torch.device("cpu")
    label = "test"
    rank = 0
    world_size = 1

    def __init__(self, model, config=None):
        from atom.utils import get_hf_text_config
        from atom.utils.selector import attn_family

        self._init_weight_updater()
        self.model = model
        self.config = _config() if config is None else config
        # As ModelRunner declares it, from the checkpoint's config.
        self.attn_family = attn_family(get_hf_text_config(self.config.hf_config))
        self.kv_cleared = 0

    def clear_kv_cache(self):
        self.kv_cleared += 1

    def _sync_target_model(self):
        # No wrapper to peel; the real lookup imports the TBO package.
        return self.model


class _SleepingRunner(_Runner, MemoryManagerMixin):
    rank_name = "test"
    enforce_eager = True

    def __init__(self, model, config=None):
        super().__init__(model, config)
        self._init_memory_manager()


def _config(**overrides):
    """A Config of a dense checkpoint, with *overrides*. No checkpoint
    directory unless *model* names one (`_checkpoint_dir`)."""
    return atom_config_double(
        **{"hf_config": SimpleNamespace(), "model": "", **overrides}
    )


def _checkpoint_dir(tmp_path):
    """A directory holding one safetensors file, as a loaded model's does."""
    import safetensors.torch

    safetensors.torch.save_file({"x": torch.zeros(1)}, tmp_path / "model.safetensors")
    return str(tmp_path)


def _param(*shape, dtype=torch.bfloat16):
    return nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)


def _qkv_loader(param, loaded, shard_id):
    rows = {"q": slice(0, 4), "k": slice(4, 6), "v": slice(6, 8)}[shard_id]
    param.data[rows].copy_(loaded)


def _dense_model():
    """One attention block the way ATOM builds it: q, k and v in one parameter."""
    attn = nn.Module()
    attn.qkv_proj = nn.Module()
    attn.qkv_proj.weight = _param(8, HIDDEN)
    attn.qkv_proj.weight_loader = _qkv_loader
    attn.o_proj = nn.Module()
    attn.o_proj.weight = _param(HIDDEN, 4)
    model = nn.Module()
    model.attn = attn
    model.packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }
    return model


def _dense_checkpoint(fill=1.0, names=None):
    full = {
        "attn.q_proj.weight": torch.full((4, HIDDEN), fill, dtype=torch.bfloat16),
        "attn.k_proj.weight": torch.full((2, HIDDEN), fill, dtype=torch.bfloat16),
        "attn.v_proj.weight": torch.full((2, HIDDEN), fill, dtype=torch.bfloat16),
        "attn.o_proj.weight": torch.full((HIDDEN, 4), fill, dtype=torch.bfloat16),
    }
    if names is None:
        return full
    return {f"attn.{n}.weight": full[f"attn.{n}.weight"] for n in names}


def _merged_gdn_model():
    proj = nn.Module()
    proj.weight = _param(10, HIDDEN)

    def weight_loader(param, loaded, shard_id):
        offsets = {(0, 1, 2): 0, 3: 6, 4: 8, 5: 9}
        start = offsets[shard_id]
        param.data[start : start + loaded.shape[0]].copy_(loaded)

    proj.weight_loader = weight_loader
    linear_attn = nn.Module()
    linear_attn.in_proj_qkvzba = proj
    model = nn.Module()
    model.linear_attn = linear_attn
    model.packed_modules_mapping = {
        "in_proj_qkv": ("in_proj_qkvzba", (0, 1, 2)),
        "in_proj_z": ("in_proj_qkvzba", 3),
        "in_proj_b": ("in_proj_qkvzba", 4),
        "in_proj_a": ("in_proj_qkvzba", 5),
        # A checkpoint may already carry the merged tensor. It is an
        # alternative representation, not a fifth required shard.
        "in_proj_qkvzba": ("in_proj_qkvzba", None),
    }
    return model


def _merged_gdn_checkpoint():
    return {
        f"linear_attn.{name}.weight": torch.ones(rows, HIDDEN)
        for name, rows in (
            ("in_proj_qkv", 6),
            ("in_proj_z", 2),
            ("in_proj_b", 1),
            ("in_proj_a", 1),
        )
    }


def _moe_model():
    """A FusedMoE-shaped layer, reached through the model's expert mapping."""

    def weight_loader(param, tensor, weight_name=None, shard_id=None, expert_id=0):
        if shard_id == "w2":
            param.data[expert_id].copy_(tensor)
            return
        lo = 0 if shard_id == "w1" else INTERMEDIATE
        param.data[expert_id, lo : lo + INTERMEDIATE].copy_(tensor)

    experts = nn.Module()
    experts.w13_weight = _param(EXPERTS, 2 * INTERMEDIATE, HIDDEN)
    experts.w2_weight = _param(EXPERTS, HIDDEN, INTERMEDIATE)
    experts.weight_loader = weight_loader
    experts.expert_map = None
    experts.num_redundant_experts = 0
    mlp = nn.Module()
    mlp.experts = experts
    model = nn.Module()
    model.mlp = mlp
    model.get_expert_mapping = lambda: [
        (f"experts.{param}", f"experts.{e}.{leaf}.", e, shard)
        for e in range(EXPERTS)
        for param, leaf, shard in (
            ("w13_", "gate_proj", "w1"),
            ("w13_", "up_proj", "w3"),
            ("w2_", "down_proj", "w2"),
        )
    ]
    return model


def _expert_checkpoint(experts=range(EXPERTS)):
    out = {}
    for e in experts:
        for leaf, shape in (
            ("gate_proj", (INTERMEDIATE, HIDDEN)),
            ("up_proj", (INTERMEDIATE, HIDDEN)),
            ("down_proj", (HIDDEN, INTERMEDIATE)),
        ):
            out[f"mlp.experts.{e}.{leaf}.weight"] = torch.ones(
                shape, dtype=torch.bfloat16
            )
    return out


def _fp8_model(*, input_scale=False):
    layer = nn.Module()
    layer.weight = _param(4, HIDDEN, dtype=torch.float8_e4m3fn)
    layer.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    layer.quant_type = SimpleNamespace(name="per_Tensor")
    if input_scale:
        layer.input_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    model = nn.Module()
    model.layer = layer
    return model


@pytest.fixture(autouse=True)
def _cpu_relayout(monkeypatch):
    """The real relayout imports aiter; what matters here is that it consumes
    the bookkeeping, as the real one does."""
    monkeypatch.setattr(
        WeightUpdaterMixin,
        "_finalize_expert_weight_sync",
        lambda self: self._expert_relayout_pending.clear(),
    )


def _staged(checkpoint):
    """Laid out as the SHM and IPC senders lay it out: one flat byte buffer,
    and where each tensor sits in it."""
    meta, blobs, offset = {}, [], 0
    for name, tensor in checkpoint.items():
        raw = tensor.contiguous().view(torch.uint8).reshape(-1)
        meta[name] = {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "offset": offset,
            "nbytes": raw.numel(),
        }
        blobs.append(raw)
        offset += raw.numel()
    return torch.cat(blobs), meta


@contextlib.contextmanager
def _shm_segment(flat):
    from multiprocessing import shared_memory

    shm = shared_memory.SharedMemory(create=True, size=flat.numel())
    try:
        shm.buf[: flat.numel()] = flat.numpy().tobytes()
        yield shm.name
    finally:
        shm.close()
        shm.unlink()


def _sync(runner, path, buckets, *, require_full=False):
    """One sync of *buckets*, each a checkpoint dict; the direct path sends
    each bucket as its own update, so as a sync of its own."""
    for i, bucket in enumerate(buckets):
        last = i == len(buckets) - 1
        if path == "direct":
            runner.update_weights(list(bucket.items()), require_full=require_full)
            continue
        flat, meta = _staged(bucket)
        if path == "shm":
            with _shm_segment(flat) as shm_name:
                runner.update_weights_from_shm(shm_name, meta, last, require_full)
            continue
        runner._ipc_buffer = flat  # as mapped from the sender's handle
        # Releasing the sender's mapping is not under test, and on a CPU-only
        # torch it raises an AssertionError the updater does not catch.
        with mock.patch.object(torch.cuda, "ipc_collect", lambda: None):
            runner.update_weights_from_ipc(None, meta, last, None, require_full)


# ── the one lift rule: full coverage where the weights are not whole ───────


@pytest.mark.parametrize("path", PATHS)
def test_a_full_sync_completes_where_the_weights_are_not_whole(path):
    runner = _Runner(_dense_model())
    _sync(runner, path, [_dense_checkpoint()], require_full=True)
    assert runner.model.attn.qkv_proj.weight.eq(1.0).all()
    assert runner._sync is None


@pytest.mark.parametrize("path", PATHS)
def test_initial_verification_inside_update(path):
    runner = _Runner(_dense_model())
    runner.rank_name = "tp0"
    _sync(runner, path, [_dense_checkpoint()])
    before = runner.initial_weight_check("arm")
    _sync(runner, path, [_dense_checkpoint()])
    assert runner.initial_weight_check("status") == {**before, "state": "passed"}


def test_split_gdn_projections_complete_without_the_optional_merged_name():
    runner = _Runner(_merged_gdn_model())

    _sync(runner, "direct", [_merged_gdn_checkpoint()], require_full=True)

    assert runner.model.linear_attn.in_proj_qkvzba.weight.eq(1.0).all()


@pytest.mark.parametrize("path", PATHS)
def test_a_partial_sync_cannot_make_the_weights_whole_again(path):
    """An SHM sync failed halfway; the next sent one tensor, its FINISH took
    the fence down, and half the model served at each version."""
    runner = _Runner(_dense_model())
    with pytest.raises(RuntimeError, match=r"not whole.*'attn\.qkv_proj\.weight'"):
        _sync(runner, path, [_dense_checkpoint(names=["o_proj"])], require_full=True)
    assert runner._sync is None


@pytest.mark.parametrize("path", PATHS)
def test_a_parameter_no_checkpoint_holds_is_not_owed_by_a_full_sync(path, monkeypatch):
    """ATOM derives it at init, so no trainer sends it, and after one failed
    sync every recovery reported it left as it was: the engine stayed fenced."""
    from aiter_stub import atom_without_aiter

    model = _dense_model()
    model.attn.derived = _param(2).fill_(0.25)
    model.attn.input_scale = _param(1).fill_(0.5)
    runner = _SleepingRunner(model)
    with atom_without_aiter() as load:
        core = load("atom.model_engine.model_runner")
        monkeypatch.setattr(
            core,
            "load_weights",
            lambda *_: {
                "attn.qkv_proj.weight",
                "attn.o_proj.weight",
                "attn.input_scale",
            },
        )
        runner.model = core.ModelRunner._build_and_load_model(
            runner, runner.config, lambda _: model, runner.device
        )

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    kept = (model.attn.derived, model.attn.input_scale)
    addresses = [param.data_ptr() for param in kept]
    runner._release_weights()
    assert model.attn.qkv_proj.weight.numel() == 0
    assert model.attn.derived.tolist() == [0.25, 0.25]
    assert [param.data_ptr() for param in kept] == addresses
    runner._resume_weights()
    assert [param.data_ptr() for param in kept] == addresses
    _sync(runner, path, [_dense_checkpoint()], require_full=True)

    assert model.attn.derived.tolist() == [0.25, 0.25]
    assert model.attn.input_scale.item() == 0.5
    assert [param.data_ptr() for param in kept] == addresses
    assert runner._sync is None
    with pytest.raises(RuntimeError, match=r"not whole.*'attn\.qkv_proj\.weight'"):
        _sync(runner, path, [_dense_checkpoint(names=["o_proj"])], require_full=True)


def test_an_explicit_static_prefix_is_not_owed_by_a_full_sync():
    model = _dense_model()
    model.visual = nn.Module()
    model.visual.weight = _param(HIDDEN, HIDDEN)
    model.weight_update_static_prefixes = ("visual.",)
    runner = _Runner(model, _config())

    _sync(runner, "direct", [_dense_checkpoint()], require_full=True)

    assert runner.model.attn.qkv_proj.weight.eq(1.0).all()
    assert runner.model.visual.weight.eq(0.0).all()


@pytest.mark.parametrize("inject", [True, False])
def test_full_sync_reaches_qwen4_fused_rows_after_sleep(monkeypatch, inject):
    from aiter_stub import atom_without_aiter
    from torch.multiprocessing.reductions import StorageWeakRef

    with atom_without_aiter() as load:
        module = load("atom.model_ops.qwen4_exp.hyperconnection")
    monkeypatch.setattr(
        module, "ReplicatedLinear", lambda k, n, **_: nn.Linear(k, n, bias=False)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    hc = module.Qwen4ExpHyperConnection(8, 4, 2, has_block_inject=inject).bfloat16()
    hc.process_weights_after_loading()
    runner = _SleepingRunner(
        hc, _config(hf_config=SimpleNamespace(model_type="qwen4_exp_text"))
    )
    checkpoint = {
        name: torch.full_like(param, i)
        for i, (name, param) in enumerate(hc.named_parameters(), 1)
    }
    old = StorageWeakRef(hc.fused_w_cat.untyped_storage())
    runner.release_memory(["weights"])
    assert old.expired()
    with (
        mock.patch("torch.cat", side_effect=torch.cuda.OutOfMemoryError("fused")),
        pytest.raises(torch.cuda.OutOfMemoryError, match="fused"),
    ):
        runner.resume_memory(["weights"])
    assert runner._weights_discarded
    runner.resume_memory(["weights"])
    fused = hc.fused_w_cat
    runner.resume_memory(["weights"])
    assert hc.fused_w_cat is fused
    _sync(runner, "direct", [checkpoint], require_full=True)
    assert torch.equal(fused[:2], checkpoint["input_mix_weight_down.weight"])
    if inject:
        assert torch.equal(fused[2:], checkpoint["block_inject_weight.weight"])


def test_an_interrupted_sleep_rebinds_the_qwen4_fused_rows(monkeypatch):
    """A release that stops after the module's first parameter never runs its
    release hook, so the fused matrix survives. Wake gives the detached rows
    fresh storage, and only the rebind points them back into it."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        module = load("atom.model_ops.qwen4_exp.hyperconnection")
    monkeypatch.setattr(
        module, "ReplicatedLinear", lambda k, n, **_: nn.Linear(k, n, bias=False)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    hc = module.Qwen4ExpHyperConnection(8, 4, 2, has_block_inject=True).bfloat16()
    hc.process_weights_after_loading()
    runner = _SleepingRunner(
        hc, _config(hf_config=SimpleNamespace(model_type="qwen4_exp_text"))
    )
    checkpoint = {
        name: torch.full_like(param, i)
        for i, (name, param) in enumerate(hc.named_parameters(), 1)
    }
    fused, rows = hc.fused_w_cat, hc._fused_parameters()
    empty = torch.empty

    def stop_after_one_row(*args, **kwargs):
        if any(p.numel() == 0 for p in rows):
            raise RuntimeError("release stopped")
        return empty(*args, **kwargs)

    with (
        mock.patch("torch.empty", side_effect=stop_after_one_row),
        pytest.raises(RuntimeError, match="release stopped"),
    ):
        runner.release_memory(["weights"])
    assert [p.numel() == 0 for p in rows].count(True) == 1
    assert hc.fused_w_cat is fused
    runner.resume_memory(["weights"])
    _sync(runner, "direct", [checkpoint], require_full=True)
    assert torch.equal(fused[:2], checkpoint["input_mix_weight_down.weight"])
    assert torch.equal(fused[2:], checkpoint["block_inject_weight.weight"])


def test_a_tied_parameter_is_owed_under_the_name_it_was_loaded_by():
    model = _dense_model()
    model.head = nn.Module()
    model.head.weight = model.attn.o_proj.weight
    runner = _Runner(model)
    runner._checkpoint_param_names = frozenset({"attn.qkv_proj.weight", "head.weight"})

    with pytest.raises(RuntimeError, match=r"not whole.*'attn\.o_proj\.weight'"):
        _sync(
            runner,
            "direct",
            [_dense_checkpoint(names=["q_proj", "k_proj", "v_proj"])],
            require_full=True,
        )


@pytest.mark.parametrize("path", PATHS)
def test_a_partial_sync_completes_where_the_weights_are_whole(path):
    runner = _Runner(_dense_model())
    _sync(runner, path, [_dense_checkpoint(names=["o_proj"])])
    assert runner.model.attn.o_proj.weight.eq(1.0).all()


def test_a_fused_parameter_split_over_direct_updates_is_not_refused():
    """A trainer splitting a bf16 sync by size sent q_proj in one call and
    k/v_proj in the next. That worked on main, then every call failed with
    "fused parameter(s) got only some of their shards"."""
    runner = _Runner(_dense_model())
    ckpt = _dense_checkpoint()
    runner.update_weights([("attn.q_proj.weight", ckpt["attn.q_proj.weight"])])
    runner.update_weights(
        [(n, ckpt[n]) for n in ("attn.k_proj.weight", "attn.v_proj.weight")]
    )
    assert runner.model.attn.qkv_proj.weight.eq(1.0).all()


@pytest.mark.parametrize("path", ["shm", "ipc"])
def test_a_fused_parameter_counts_once_its_shards_land_across_buckets(path):
    runner = _Runner(_dense_model())
    ckpt = _dense_checkpoint()
    names = list(ckpt)
    buckets = [{n: ckpt[n] for n in names[:2]}, {n: ckpt[n] for n in names[2:]}]
    _sync(runner, path, buckets, require_full=True)


@pytest.mark.parametrize("path", PATHS)
def test_a_fused_parameter_missing_a_shard_is_not_rewritten(path):
    runner = _Runner(_dense_model())
    with pytest.raises(RuntimeError, match=r"'attn\.qkv_proj\.weight'"):
        _sync(
            runner,
            path,
            [_dense_checkpoint(names=["q_proj", "k_proj", "o_proj"])],
            require_full=True,
        )


def test_every_expert_counts_before_the_fused_buffer_does():
    _sync(_Runner(_moe_model()), "direct", [_expert_checkpoint()], require_full=True)


def test_an_expert_nobody_sent_leaves_its_buffer_unwritten():
    runner = _Runner(_moe_model())
    with pytest.raises(RuntimeError, match=r"w13_weight.*w2_weight"):
        _sync(runner, "direct", [_expert_checkpoint(experts=[0])], require_full=True)


def test_a_tied_parameter_is_covered_under_either_name():
    """One parameter, two module paths: ``named_parameters()`` lists it once,
    and the trainer may send it under the other name."""
    embed = nn.Module()
    embed.weight = _param(8, HIDDEN)
    head = nn.Module()
    head.weight = embed.weight
    model = nn.Module()
    model.embed = embed
    model.head = head
    incoming = {"head.weight": torch.ones(8, HIDDEN, dtype=torch.bfloat16)}

    _sync(_Runner(model), "direct", [incoming], require_full=True)
    assert embed.weight.eq(1.0).all()


class _WritesItsWeight(nn.Module):
    """A module whose ``weight`` only marks where its values live: it writes a
    sync's tensors itself (``sync_weight``), whole or a shard at a time."""

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.weight = _param(4, HIDDEN, dtype=dtype)

    def sync_weight(self, param_name, tensor, shard_id=None):
        if param_name != "weight":
            return False
        start = 0 if shard_id is None else 2 * shard_id
        self.weight.data[start : start + tensor.shape[0]].copy_(tensor)
        return True


def _self_writing_model(dtype=torch.bfloat16):
    model = nn.Module()
    model.emb = nn.Module()
    model.emb.table = _WritesItsWeight(dtype)
    model.packed_modules_mapping = {f".part_{i}.": (".table.", i) for i in range(2)}
    return model


@pytest.mark.parametrize("shards", [False, True])
@pytest.mark.parametrize("path", PATHS)
def test_a_weight_its_module_writes_counts_toward_a_full_sync(path, shards):
    runner = _Runner(_self_writing_model())
    new = torch.ones(4, HIDDEN, dtype=torch.bfloat16)
    if shards:
        bucket = {f"emb.part_{i}.weight": new[2 * i : 2 * i + 2] for i in range(2)}
    else:
        bucket = {"emb.table.weight": new}
    _sync(runner, path, [bucket], require_full=True)
    assert runner.model.emb.table.weight.eq(1.0).all()
    assert runner._sync is None


def test_a_module_that_writes_its_weights_knows_their_format():
    """An FP8 weight of no scheme the updater requantises is refused, unless
    its module writes it itself."""
    plain = nn.Module()
    plain.table = nn.Module()
    plain.table.weight = _param(4, HIDDEN, dtype=torch.float8_e4m3fn)
    assert "table.weight" in _Runner(plain)._reload_refusal()
    assert _Runner(_self_writing_model(torch.float8_e4m3fn))._reload_refusal() is None


@pytest.mark.parametrize(
    ("dtype", "refused"),
    [
        (torch.int64, False),
        (torch.int32, True),
        (torch.int8, True),
        (torch.uint8, True),
    ],
)
def test_an_int64_constant_does_not_stop_a_reload(dtype, refused):
    """A hash prime or an offset held as a parameter is no quantised weight;
    int32 is how GPTQ packs one, int8 and uint8 how others store theirs."""
    model = nn.Module()
    model.ple = nn.Module()
    model.ple.offsets = nn.Parameter(torch.zeros(4, dtype=dtype), requires_grad=False)
    refusal = _Runner(model)._reload_refusal()
    assert (refusal is not None and "ple.offsets" in refusal) == refused


def test_a_failed_syncs_writes_count_for_no_later_one():
    """What a failed sync wrote may be another version than what completes
    the rewrite after it."""
    runner = _Runner(_dense_model())
    ckpt = _dense_checkpoint()
    with pytest.raises(RuntimeError, match="could not be written"):
        runner.update_weights(
            [
                ("attn.q_proj.weight", ckpt["attn.q_proj.weight"]),
                ("attn.k_proj.weight", ckpt["attn.k_proj.weight"]),
                ("attn.o_proj.weight", torch.ones(3, 3, dtype=torch.bfloat16)),
            ]
        )
    with pytest.raises(RuntimeError, match=r"'attn\.qkv_proj\.weight'"):
        runner.update_weights(
            [(n, ckpt[n]) for n in ("attn.v_proj.weight", "attn.o_proj.weight")],
            require_full=True,
        )


# ── what counts as written ─────────────────────────────────────────────────


@pytest.mark.parametrize("path", PATHS)
def test_an_fp8_weight_requantisation_did_not_write_fails_the_update(monkeypatch, path):
    """Counted as updated, a sync that wrote nothing reported success over
    the old FP8 weight."""
    monkeypatch.setattr(
        WeightUpdaterMixin, "_requantize_fp8_weight", lambda self, *a: False
    )
    runner = _Runner(_fp8_model())
    incoming = {"layer.weight": torch.ones(4, HIDDEN, dtype=torch.bfloat16)}
    with pytest.raises(RuntimeError, match=r"could not be written.*'layer\.weight'"):
        _sync(runner, path, [incoming])


def _fp8_attention_model():
    model = _dense_model()
    qkv = model.attn.qkv_proj
    qkv.weight = _param(8, HIDDEN, dtype=torch.float8_e4m3fn)
    qkv.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    qkv.quant_type = SimpleNamespace(name="per_1x128")
    return model


@pytest.mark.parametrize("path", PATHS)
def test_a_fused_fp8_parameter_missing_a_shard_fails_the_update(path):
    """It is composed only once every shard has come, so it was not written at
    all; a warning reported the update a success over the old weight."""
    runner = _Runner(_fp8_attention_model())
    with pytest.raises(RuntimeError, match=r"none was written.*attn\.qkv_proj"):
        _sync(runner, path, [_dense_checkpoint(names=["q_proj", "k_proj"])])
    assert runner._packed_weight_accum == {}


def test_a_requantised_weight_rewrites_its_scale_too(monkeypatch):
    """No sender sends the scale requantisation derives."""
    monkeypatch.setattr(
        WeightUpdaterMixin, "_requantize_fp8_weight", lambda self, *a: True
    )
    incoming = {"layer.weight": torch.ones(4, HIDDEN, dtype=torch.bfloat16)}
    _sync(_Runner(_fp8_model()), "direct", [incoming], require_full=True)


def test_a_static_activation_scale_is_not_waited_for(monkeypatch):
    """Calibrated, not trained: no trainer sends one, so counting it left the
    fence up for good after any failed sync."""
    monkeypatch.setattr(
        WeightUpdaterMixin, "_requantize_fp8_weight", lambda self, *a: True
    )
    incoming = {"layer.weight": torch.ones(4, HIDDEN, dtype=torch.bfloat16)}
    runner = _Runner(_fp8_model(input_scale=True))
    _sync(runner, "direct", [incoming], require_full=True)


@pytest.mark.parametrize("path", ["shm", "ipc"])
def test_a_weight_sent_twice_in_one_sync_is_refused(path):
    """The second copy would silently replace the first."""
    runner = _Runner(_dense_model())
    ckpt = _dense_checkpoint(names=["o_proj"])
    with pytest.raises(RuntimeError, match="sent twice"):
        _sync(runner, path, [ckpt, ckpt])
    assert runner._sync is None


@pytest.mark.parametrize("path", PATHS)
def test_a_prequantised_scale_is_refused_not_ignored(path):
    """Counted among the ignored derived scales, it left the FP8 weight read
    with its old scale."""
    runner = _Runner(_fp8_model())
    incoming = {"layer.weight_scale_inv": torch.ones(1, dtype=torch.bfloat16)}
    with pytest.raises(WeightReloadRefused, match="prequantised"):
        _sync(runner, path, [incoming])


@pytest.mark.parametrize("path", PATHS)
def test_a_prequantised_scale_is_refused_before_its_batch_writes(path):
    """Refused where the loop reached it, the weights ahead of it in the
    batch were written with the old scale still in place."""
    runner = _Runner(_dense_model())
    incoming = {
        "attn.o_proj.weight": torch.full((HIDDEN, 4), 2.0, dtype=torch.bfloat16),
        "attn.o_proj.weight_scale_inv": torch.ones(1, dtype=torch.bfloat16),
    }
    with pytest.raises(WeightReloadRefused, match="prequantised"):
        _sync(runner, path, [incoming])
    assert runner.model.attn.o_proj.weight.eq(0).all()


def _padded_gate_model():
    """Qwen3-Next's router: the routed experts' rows and the shared expert's
    gate in one parameter, padded past both, with a loader that needs the
    shard."""
    gate = nn.Module()
    gate.output_sizes = [4, 1]
    gate.weight = _param(8, HIDDEN)

    def weight_loader(param, loaded, shard_id=None):
        assert shard_id is not None
        offset = sum(gate.output_sizes[:shard_id])
        param.data[offset : offset + gate.output_sizes[shard_id]].copy_(loaded)

    gate.weight_loader = weight_loader
    model = nn.Module()
    model.mlp = nn.Module()
    model.mlp.gate = gate
    model.packed_modules_mapping = {
        ".gate.": (".gate.", 0),
        "shared_expert_gate": ("gate", 1),
    }
    return model


@pytest.mark.parametrize("path", PATHS)
def test_a_router_padded_past_its_rows_takes_them_as_one_shard(path):
    """Named like the parameter, the trainer's [4, H] router went to the
    loader without a shard id and failed; the rest of the sync was written
    and every later sync failed on the same tensor."""
    runner = _Runner(_padded_gate_model())
    _sync(
        runner,
        path,
        [
            {
                "mlp.gate.weight": torch.full((4, HIDDEN), 2.0, dtype=torch.bfloat16),
                "mlp.shared_expert_gate.weight": torch.full(
                    (1, HIDDEN), 3.0, dtype=torch.bfloat16
                ),
            }
        ],
        require_full=True,
    )
    gate = runner.model.mlp.gate.weight
    assert gate[:4].eq(2).all() and gate[4].eq(3).all() and gate[5:].eq(0).all()


def test_one_shard_of_a_fused_parameter_does_not_make_it_whole():
    """Its shards were looked up by the suffix the name matched, 'gate' for
    the shared expert's alone, so that one shard passed for the whole gate
    and the router rows stayed old under a full sync."""
    runner = _Runner(_padded_gate_model())
    shared = {"mlp.shared_expert_gate.weight": torch.ones(1, HIDDEN)}
    with pytest.raises(RuntimeError, match=r"not whole.*'mlp\.gate\.weight'"):
        _sync(runner, "direct", [shared], require_full=True)


def _fused_shared_moe():
    """The shared expert fused into the routed experts' buffer, in the slot
    after theirs, as GLM4-MoE, Qwen3-Next and Qwen3.5 do in BF16."""
    model = _moe_model()
    model.mlp.experts.expert_layout = SimpleNamespace(
        num_routed=EXPERTS - 1, num_fused_shared_experts=1
    )
    return model


def test_a_shared_expert_fused_into_the_routed_buffer_is_written_there():
    """No name mapped the trainer's shared expert onto its fused slot, so the
    slot was never written, and after one failed sync no sync could make
    the weights whole again."""
    runner = _Runner(_fused_shared_moe())
    ckpt = _expert_checkpoint(experts=range(EXPERTS - 1))
    for leaf, shape in (
        ("gate_proj", (INTERMEDIATE, HIDDEN)),
        ("up_proj", (INTERMEDIATE, HIDDEN)),
        ("down_proj", (HIDDEN, INTERMEDIATE)),
    ):
        ckpt[f"mlp.shared_expert.{leaf}.weight"] = torch.full(
            shape, 3.0, dtype=torch.bfloat16
        )

    _sync(runner, "direct", [ckpt], require_full=True)

    experts = runner.model.mlp.experts
    assert experts.w13_weight[EXPERTS - 1].eq(3).all()
    assert experts.w2_weight[EXPERTS - 1].eq(3).all()


@pytest.mark.parametrize(
    ("unreadable", "reason"),
    [
        ("no segment", "atom-no-such-segment"),
        ("corrupt bucket", "out of bounds"),
        ("ipc handle", "handle is gone"),
    ],
)
def test_a_bucket_that_cannot_be_read_fences_no_engine(monkeypatch, unreadable, reason):
    """Each fails before the bucket writes anything, yet raised a plain
    exception, so a healthy engine was marked not whole by one bad bucket."""
    from atom.rollout import weight_sync

    runner = _ReportingRunner(_dense_model())
    engine, send = _engine_with(runner)
    flat, meta = _staged(_dense_checkpoint())
    args = {"sync_id": "s1", "request_id": "a", "bucket_meta": meta, "is_last": True}
    if unreadable == "ipc handle":

        def gone(*_, **__):
            raise RuntimeError("the sender's handle is gone")

        monkeypatch.setattr(weight_sync, "rebuild_ipc_handle", gone)
        reply = send("update_weights_ipc", ipc_handle=None, **args)
    elif unreadable == "no segment":
        reply = send("update_weights_shm", shm_name="atom-no-such-segment", **args)
    else:
        meta["attn.o_proj.weight"]["nbytes"] += 2
        with _shm_segment(flat) as shm_name:
            reply = send("update_weights_shm", shm_name=shm_name, **args)

    assert reason in reply["error"]
    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)


def test_a_name_the_model_has_no_parameter_for_is_only_skipped():
    """An MTP head or a vision tower the rollout does not build."""
    runner = _Runner(_dense_model())
    ckpt = {**_dense_checkpoint(), "mtp.head.weight": torch.ones(2)}
    _sync(runner, "direct", [ckpt], require_full=True)


def test_the_writes_land_before_the_sync_completes(monkeypatch):
    """With clear_kv_cache=False nothing waited for them, and the forward
    FINISH lets run next may be on another stream."""
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: calls.append(d))
    runner = _Runner(_dense_model())
    runner.device = torch.device("cuda", 1)
    monkeypatch.setattr(
        runner,
        "_apply_named_tensors",
        lambda *_: {"updated": 0, "skipped": 0, "ignored_scales": 0, "unwritten": []},
    )

    runner.update_weights([], clear_kv_cache=False)

    assert calls == [torch.device("cuda", 1)]
    assert runner.kv_cleared == 0


# ── a model whose weights a reload cannot rewrite is refused up front ──────


# A latent rank is what makes a config MLA.
_MLA_CONFIG = _config(hf_config=SimpleNamespace(kv_lora_rank=512))


def _mla_model():
    attn = nn.Module()
    attn.kv_b_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
    model = nn.Module()
    model.attn = attn
    return model


def _int8_model():
    layer = nn.Module()
    layer.weight = nn.Parameter(
        torch.zeros(4, HIDDEN, dtype=torch.int8), requires_grad=False
    )
    model = nn.Module()
    model.layer = layer
    return model


def test_fp8_wo_a_still_refuses_weight_reload(tmp_path):
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        cls = load("atom.models.deepseek_v4").DeepseekV4Attention
        attention = cls.__new__(cls)
        nn.Module.__init__(attention)
        attention.layer_id = 0
        attention.n_local_groups = 1
        attention.o_lora_rank = 128
        attention._is_gfx950 = True
        attention._is_gfx1250 = attention._is_preshuffle = False
        # As the constructor sets it; post-processing sets it only when it
        # dequantizes wo_a.
        attention._is_wo_a_dequantized = False
        attention.wo_a = nn.Module()
        attention.wo_a.weight = nn.Parameter(
            torch.ones(128, 128).to(torch.float8_e4m3fn), requires_grad=False
        )
        attention.wo_a.weight_scale = nn.Parameter(
            torch.ones(1, 1), requires_grad=False
        )
        attention.process_weights_after_loading()
        assert attention._wo_a_mxscale
        report = _ReportingRunner(
            attention, _config(model=_checkpoint_dir(tmp_path))
        ).get_worker_capabilities()
        reason = report["unavailable"]["weight_reload"]
        assert "wo_a.weight" in reason
        assert report["unavailable"]["weight_release"] == reason
        # Written in the checkpoint's own format instead.
        assert "checkpoint_format_weight_update" in report["features"]


def _expert_parallel_moe():
    """Refused at its first expert tensor, after the dense ones ahead of it
    were written."""
    model = _dense_model()
    model.experts = nn.Module()
    model.experts.expert_map = torch.tensor([0, -1], dtype=torch.int32)
    return model


def _redundant_expert_moe():
    model = _dense_model()
    model.experts = nn.Module()
    model.experts.num_redundant_experts = 2
    return model


_unreloadable = pytest.mark.parametrize(
    ("model", "config", "reason"),
    [
        (_mla_model, _MLA_CONFIG, "MLA"),
        (_dense_model, _config(prefill_context_parallel_size=2), "prefill"),
        (_int8_model, None, "format a full-precision write cannot produce"),
        (_expert_parallel_moe, None, "expert-parallel"),
        (_redundant_expert_moe, None, "redundant expert"),
    ],
    ids=["mla", "pcp", "int8", "ep", "redundant-experts"],
)


@pytest.mark.parametrize("path", PATHS)
@_unreloadable
def test_a_model_a_reload_cannot_rewrite_is_refused_on_every_path(
    path, model, config, reason
):
    """Refused on the RDMA path alone, SHM, IPC and direct updates served a
    new kv_b_proj with the W_K/W_V derived from the old one at load."""
    runner = _Runner(model(), config)
    before = [p.clone() for p in runner.model.parameters()]
    with pytest.raises(RuntimeError, match=reason):
        _sync(runner, path, [{"anything.weight": torch.ones(2)}])
    assert all(p.equal(b) for p, b in zip(runner.model.parameters(), before))
    assert runner._sync is None


class _ReportingRunner(CapabilityProviderMixin, _Runner):
    """A runner that also says what it supports, as ModelRunner does."""

    attn_metadata_builder = SimpleNamespace(kv_release_refusal=None)

    def _rdma_receive_refusal(self):
        # RDMAWeightReceiverMixin's, for an engine without DP or PP.
        return self._reload_refusal()


@_unreloadable
def test_a_model_a_reload_cannot_rewrite_reports_why(model, config, reason):
    report = _ReportingRunner(model(), config).get_worker_capabilities()
    assert "weight_reload" not in report["features"]
    assert reason in report["unavailable"]["weight_reload"]


class _Refuses(nn.Module):
    def process_weights_after_loading(self):
        pass

    def checkpoint_sync_refusal(self):
        return "padded at load"


def _model_with_a_refusing_layer():
    model = _dense_model()
    model.extra = _Refuses()
    return model


_checkpoint_format_refused = pytest.mark.parametrize(
    ("model", "config", "reason"),
    [
        (_dense_model, _config(prefill_context_parallel_size=2), "prefill_context"),
        (_dense_model, _config(pipeline_parallel_size=2), "pipeline_parallel"),
        (_model_with_a_refusing_layer, None, "padded at load"),
        # `_config()` names no checkpoint directory
        (_dense_model, None, "no safetensors checkpoint"),
    ],
    ids=["pcp", "pp", "layout", "no-checkpoint-directory"],
)


@_checkpoint_format_refused
def test_a_checkpoint_format_sync_a_runner_cannot_take_reports_why(
    model, config, reason
):
    report = _ReportingRunner(model(), config).get_worker_capabilities()
    assert "checkpoint_format_weight_update" not in report["features"]
    assert reason in report["unavailable"]["checkpoint_format_weight_update"]


@_checkpoint_format_refused
def test_a_checkpoint_format_sync_a_runner_cannot_take_is_refused_before_writing(
    model, config, reason
):
    runner = _Runner(model(), config)
    runner._ipc_buffer, meta = _staged(_dense_checkpoint())
    with pytest.raises(WeightReloadRefused, match=reason):
        runner.update_weights_from_ipc(
            None, meta, is_last=False, is_checkpoint_format=True
        )
    assert not any(p.any() for p in runner.model.parameters())
    assert runner._checkpoint_sync is None and runner._ipc_buffer is None


def test_an_int32_hash_table_blocks_a_reload_but_not_a_checkpoint_format_sync(
    tmp_path,
):
    model = _dense_model()
    model.gate = nn.Module()
    model.gate.tid2eid = _param(4, 2, dtype=torch.int32)
    report = _ReportingRunner(
        model, _config(model=_checkpoint_dir(tmp_path))
    ).get_worker_capabilities()
    assert "gate.tid2eid" in report["unavailable"]["weight_reload"]
    assert "checkpoint_format_weight_update" in report["features"]


def _runner_loaded_from(monkeypatch, tmp_path, checkpoint, *, has_safetensors=True):
    """A runner whose model holds one parameter per tensor of *checkpoint*,
    saved as safetensors in *tmp_path* if *has_safetensors*.

    Stand-ins: the runner and its config, `atom.model_loader.loader` (it
    imports AITER; here its default loader copies) and
    `torch.cuda.ipc_collect`. The checkpoint table, `CheckpointFormatSync`
    and the buckets are real.
    """
    import sys

    import safetensors.torch

    monkeypatch.setitem(
        sys.modules,
        "atom.model_loader.loader",
        SimpleNamespace(
            default_weight_loader=lambda p, t: p.data.copy_(t),
            shared_expert_fusion_rule=lambda model: lambda *_: False,
        ),
    )
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    config = _config(
        model=str(tmp_path), hf_config=SimpleNamespace(num_hidden_layers=1)
    )
    model = nn.Module()
    for name, tensor in checkpoint.items():
        setattr(model, name, _param(*tensor.shape))
    if has_safetensors:
        safetensors.torch.save_file(checkpoint, tmp_path / "model.safetensors")
    return _Runner(model, config)


def _send_checkpoint_format(runner, checkpoint, names, is_last):
    flat, meta = _staged(checkpoint)
    return runner.update_weights_from_ipc(
        (lambda: flat, ()),
        {name: meta[name] for name in names},
        is_last=is_last,
        is_checkpoint_format=True,
    )


@pytest.mark.parametrize(
    ("first", "last"),
    [
        ("checkpoint", "ipc"),
        ("checkpoint", "direct"),
        ("checkpoint", "shm"),
        ("ipc", "checkpoint"),
        ("shm", "checkpoint"),
    ],
)
def test_mixed_sync_discards_both_writers_before_retry(
    monkeypatch, tmp_path, first, last
):
    """A runner refuses an update in the other format than the sync it is
    writing; the engine checks no format of its own."""
    checkpoint = {"a": torch.ones(2, dtype=torch.bfloat16)}
    checkpoint["b"] = torch.ones(2, dtype=torch.bfloat16)
    runner = _runner_loaded_from(monkeypatch, tmp_path, checkpoint)
    model = runner.model
    flat, meta = _staged(checkpoint)

    def send(writer, name, is_last):
        if writer == "direct":
            return runner.update_weights([(name, checkpoint[name])])
        if writer == "shm":
            with _shm_segment(flat) as segment:
                return runner.update_weights_from_shm(
                    segment, {name: meta[name]}, is_last
                )
        return runner.update_weights_from_ipc(
            (lambda: flat, ()),
            {name: meta[name]},
            is_last=is_last,
            is_checkpoint_format=writer == "checkpoint",
        )

    assert send(first, "a", False) == 1
    with pytest.raises(WeightReloadRefused, match="cannot change weight format"):
        send(last, "b", True)
    assert not model.b.any() and runner.kv_cleared == 0
    assert runner._sync is runner._checkpoint_sync is runner._ipc_buffer is None
    assert send("checkpoint", "a", False) == 1
    assert send("checkpoint", "b", True) == 1
    assert model.b.equal(checkpoint["b"]) and runner.kv_cleared == 1


def test_whole_buckets_and_a_second_sync_go_through_the_runners_own_writer(
    monkeypatch, tmp_path
):
    """Through `update_weights_from_ipc` itself, no stand-in sync: every
    tensor of a bucket is written and the runner's fence is asked for its
    parameter, the layers are told on the last bucket only and after
    `finish`, the spent sync is dropped, so the next sync opens a new one,
    and the checkpoint's tensor table is read once across both."""
    from atom.model_loader import weight_iterator

    checkpoint = {"a": torch.ones(2, dtype=torch.bfloat16)}
    checkpoint["b"] = torch.ones(2, dtype=torch.bfloat16)
    runner = _runner_loaded_from(monkeypatch, tmp_path, checkpoint)
    events = []
    tables_read = []
    read_table = weight_iterator.tensor_table
    monkeypatch.setattr(
        weight_iterator,
        "tensor_table",
        lambda model_dir: tables_read.append(model_dir) or read_table(model_dir),
    )
    fenced = []
    await_readers_of = runner._await_readers_of
    runner._await_readers_of = lambda param: (
        fenced.append(param),
        await_readers_of(param),
    )

    class _DerivesFromWeights(nn.Module):
        def after_weight_update(self):
            events.append("told")

    runner.model.derived = _DerivesFromWeights()
    # The model owns the written parameters, so finish() calls this on it.
    runner.model.finish_checkpoint_sync = lambda: events.append("finish")
    for value, buckets in ((2.0, [["a", "b"]]), (3.0, [["a"], ["b"]])):
        update = {
            name: torch.full((2,), value, dtype=torch.bfloat16) for name in checkpoint
        }
        for i, names in enumerate(buckets):
            is_last = i == len(buckets) - 1
            sent = _send_checkpoint_format(runner, update, names, is_last=is_last)
            assert sent == len(names)
        assert runner.model.a.eq(value).all() and runner.model.b.eq(value).all()
        assert runner._checkpoint_sync is None
        assert {id(runner.model.a), id(runner.model.b)} <= {id(p) for p in fenced}
        fenced.clear()
    assert events == ["finish", "told"] * 2 and runner.kv_cleared == 2
    assert tables_read == [str(tmp_path)]


class _WritesItsOwn(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)
        self.received = []

    def checkpoint_sync_refusal(self):
        return None

    def sync_weight(self, param_name, tensor, shard_id=None):
        self.received.append(param_name)
        self.w.data.copy_(tensor * 2)
        return True


def test_a_layer_that_writes_its_own_weight_is_asked_first(monkeypatch, tmp_path):
    """The runner hands the sync its parameter-to-module map, so a layer's own
    `sync_weight` takes its tensor ahead of the checkpoint loader."""
    import safetensors.torch

    checkpoint = {
        "a": torch.ones(2, dtype=torch.bfloat16),
        "sub.w": torch.ones(2, dtype=torch.bfloat16),
    }
    runner = _runner_loaded_from(
        monkeypatch, tmp_path, {"a": checkpoint["a"]}, has_safetensors=False
    )
    safetensors.torch.save_file(checkpoint, tmp_path / "model.safetensors")
    runner.model.sub = _WritesItsOwn()
    assert _send_checkpoint_format(runner, checkpoint, ["a", "sub.w"], True) == 2
    assert runner.model.sub.received == ["w"]
    assert runner.model.sub.w.eq(2).all()


def test_a_shared_expert_tensor_asks_the_loads_fusion_rule(monkeypatch, tmp_path):
    """The runner hands the sync the load's shared-expert fusion rule, built
    for the model it writes, so a shared expert's tensor lands where the load
    put it: in its own module here, as the rule keeps it unfused."""
    import sys

    import safetensors.torch

    checkpoint = {"mlp.shared_experts.w": torch.ones(2, dtype=torch.bfloat16)}
    runner = _runner_loaded_from(monkeypatch, tmp_path, {}, has_safetensors=False)
    safetensors.torch.save_file(checkpoint, tmp_path / "model.safetensors")
    runner.model.mlp = nn.Module()
    runner.model.mlp.shared_experts = nn.Module()
    runner.model.mlp.shared_experts.w = _param(2)
    asked = []

    def fusion_rule(model):
        def fuse(shared_expert_prefix, routed_expert_prefix):
            asked.append((model, shared_expert_prefix, routed_expert_prefix))
            return False

        return fuse

    monkeypatch.setattr(
        sys.modules["atom.model_loader.loader"],
        "shared_expert_fusion_rule",
        fusion_rule,
    )
    sent = _send_checkpoint_format(runner, checkpoint, ["mlp.shared_experts.w"], True)
    assert sent == 1
    assert asked and {(id(m), s, r) for m, s, r in asked} == {
        (id(runner.model), "mlp.shared_experts", "mlp.experts")
    }
    assert runner.model.mlp.shared_experts.w.eq(1).all()


@pytest.mark.parametrize("model_dir", ["", "org/a-model-not-on-this-host"])
def test_a_path_that_is_not_a_directory_has_no_safetensors_and_is_not_downloaded(
    monkeypatch, model_dir
):
    from atom.model_loader import weight_iterator

    downloads = []
    monkeypatch.setattr(
        weight_iterator,
        "download_weights_from_hf",
        lambda *args, **kwargs: downloads.append(args) or "/nonexistent",
    )
    assert not weight_iterator.has_safetensors(model_dir)
    assert downloads == []


def test_a_model_named_by_hub_id_is_read_from_its_cached_snapshot(
    monkeypatch, tmp_path
):
    """`Config.model` is whatever the user typed. A hub id is resolved to its
    cached snapshot both where the report checks for safetensors and where a
    sync reads the checkpoint's tensor table."""
    checkpoint = {"a": torch.ones(2, dtype=torch.bfloat16)}
    runner = _runner_loaded_from(monkeypatch, tmp_path, checkpoint)
    runner.config.model = "org/a-model"
    resolved = []

    def snapshot_download(model, **kwargs):
        resolved.append(model)
        return str(tmp_path)

    monkeypatch.setattr(
        "atom.model_loader.weight_utils.snapshot_download", snapshot_download
    )
    report = _ReportingRunner(runner.model, runner.config).get_worker_capabilities()
    assert "checkpoint_format_weight_update" in report["features"]
    update = {"a": torch.full((2,), 2.0, dtype=torch.bfloat16)}
    assert _send_checkpoint_format(runner, update, ["a"], is_last=True) == 1
    assert runner.model.a.eq(2).all()
    assert set(resolved) == {"org/a-model"}


def test_a_checkpoint_directory_without_safetensors_is_reported_and_refused(
    monkeypatch, tmp_path
):
    checkpoint = {"a": torch.ones(2, dtype=torch.bfloat16)}
    runner = _runner_loaded_from(
        monkeypatch, tmp_path, checkpoint, has_safetensors=False
    )
    report = _ReportingRunner(runner.model, runner.config).get_worker_capabilities()
    assert "checkpoint_format_weight_update" not in report["features"]
    assert "no safetensors checkpoint" in (
        report["unavailable"]["checkpoint_format_weight_update"]
    )
    with pytest.raises(WeightReloadRefused, match="no safetensors checkpoint"):
        _send_checkpoint_format(runner, checkpoint, ["a"], is_last=False)
    assert not runner.model.a.any()
    assert runner._checkpoint_sync is None and runner._ipc_buffer is None


def test_a_sync_missing_a_tensor_ends_refused_and_is_resent_whole(
    monkeypatch, tmp_path
):
    checkpoint = {"a": torch.ones(2, dtype=torch.bfloat16)}
    checkpoint["b"] = torch.ones(2, dtype=torch.bfloat16)
    runner = _runner_loaded_from(monkeypatch, tmp_path, checkpoint)
    with pytest.raises(RuntimeError, match="ended without 1 checkpoint tensor"):
        _send_checkpoint_format(runner, checkpoint, ["a"], is_last=True)
    assert runner._checkpoint_sync is None and runner.kv_cleared == 0
    assert not runner.model.b.any()
    assert _send_checkpoint_format(runner, checkpoint, ["a"], is_last=False) == 1
    assert _send_checkpoint_format(runner, checkpoint, ["b"], is_last=True) == 1
    assert runner.model.b.equal(checkpoint["b"]) and runner.kv_cleared == 1


def test_mla_is_what_the_config_declares_not_what_a_module_looks_like():
    """Inferred from module attributes, an MLA layer whose projection is
    named otherwise passed for MHA."""
    assert "MLA" in _Runner(_dense_model(), _MLA_CONFIG)._reload_refusal()


def test_a_model_a_reload_can_rewrite_reports_it(tmp_path):
    report = _ReportingRunner(
        _dense_model(), _config(model=_checkpoint_dir(tmp_path))
    ).get_worker_capabilities()
    assert "weight_reload" in report["features"]
    assert report["unavailable"] == {}


# ── the engine and a runner together ───────────────────────────────────────


class _InProcessRunners:
    """AsyncIOProcManager with one real runner behind it."""

    proc_num = 1

    def __init__(self, runner):
        self.runner = runner

    def utility_rpc(self, method, payload, timeout=300.0):
        from atom.model_engine.collective_rpc import RpcResult, WeightReloadRefused

        try:
            value = getattr(self.runner, method)(*payload.args, **payload.call_kwargs())
        except Exception as exc:  # noqa: BLE001 - answered, as a worker does
            return [
                RpcResult(
                    payload.request_id,
                    0,
                    error=f"{type(exc).__name__}: {exc}",
                    refused_before_writing=isinstance(exc, WeightReloadRefused),
                )
            ]
        return [RpcResult(payload.request_id, 0, value=value)]

    collective_rpc = utility_rpc


class _UnansweredQuery(_InProcessRunners):
    """The same, except that what the runner supports cannot be learnt: the
    query times out, or a rank answers it with an error."""

    def __init__(self, runner, how):
        super().__init__(runner)
        self.how = how

    def utility_rpc(self, method, payload, timeout=300.0):
        from atom.model_engine.collective_rpc import RpcResult

        if method != "get_worker_capabilities":
            return super().utility_rpc(method, payload, timeout)
        if self.how == "timeout":
            raise TimeoutError("no reply from TP rank 1")
        return [RpcResult(payload.request_id, 0, error="RuntimeError: rank 1 is down")]


class _Engine:
    def __init__(self):
        self._has_pending_utility = False
        self._is_rl_weights_offloaded = False
        self._weight_sync_fenced = False
        self._rl_weights_inconsistent = False

    def hold_group_command(self, cmd, args):
        return False

    def prepare_weight_sync(self, deadline):
        pass

    def prepare_kv_change(self, *, weights, deadline):
        pass


def _engine_with(runner, runners=None):
    """An engine over *runner*, which at startup asks a runner that can say
    what weight syncs it takes, as EngineCore does."""
    import queue

    from atom.model_engine.engine_utility import (
        EngineUtilityHandler,
        ask_what_runners_cannot_take,
    )

    out = queue.Queue()
    runners = runners or _InProcessRunners(runner)
    capabilities = None
    if callable(getattr(runner, "get_worker_capabilities", None)):
        capabilities = ask_what_runners_cannot_take(runners, "test")
    handler = EngineUtilityHandler(runners, out, runner_capabilities=capabilities)
    engine = _Engine()

    def send(cmd, **args):
        engine._has_pending_utility = True
        pending = queue.Queue()
        pending.put_nowait((cmd, args))
        handler.process_queue(pending, engine)
        return out.get_nowait()[1]

    return engine, send


@_unreloadable
def test_the_engine_refuses_a_model_a_reload_cannot_rewrite_without_a_fence(
    model, config, reason
):
    """The runner refused before it wrote, but the engine had already put
    its fence up for the sync, and served nothing until another came."""
    runner = _ReportingRunner(model(), config)
    engine, send = _engine_with(runner)

    reply = send(
        "update_weights",
        sync_id="s1",
        request_id="a",
        named_tensors=[("anything.weight", torch.ones(2))],
    )

    assert reason in reply["error"]
    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)
    assert runner._sync is None


@pytest.mark.parametrize("how", ["timeout", "error"])
def test_runners_that_cannot_say_what_they_take_stop_the_engine_starting(how):
    """Asked on the way into every sync instead, a slow or failing answer cost
    each sync up to 30 s at its start, and then went unheeded without a word."""
    from atom.model_engine.engine_utility import ask_what_runners_cannot_take

    runner = _ReportingRunner(_dense_model())
    with pytest.raises((RuntimeError, TimeoutError), match="rank 1"):
        ask_what_runners_cannot_take(_UnansweredQuery(runner, how), "test")


def test_a_sync_asks_the_runners_nothing():
    """What they take was settled at startup."""
    asked = []

    class _Recording(_InProcessRunners):
        def utility_rpc(self, method, payload, timeout=300.0):
            asked.append(method)
            return super().utility_rpc(method, payload, timeout)

    runner = _ReportingRunner(_dense_model())
    _, send = _engine_with(runner, _Recording(runner))
    asked.clear()

    reply = send(
        "update_weights",
        sync_id="s1",
        request_id="a",
        named_tensors=list(_dense_checkpoint().items()),
    )

    assert "error" not in reply and "get_worker_capabilities" not in asked


@_unreloadable
def test_a_refusal_the_engine_was_not_told_of_fences_nothing(model, config, reason):
    """Not asked, the engine put its fence up and sent the update, which the
    runner refused before writing. DISCARD then found the fence up and kept
    it, and every later sync was refused the same way."""
    from atom.model_engine.collective_rpc import DISCARD_WEIGHT_SYNC_CMD

    runner = _Runner(model(), config)
    engine, send = _engine_with(runner)
    weights = [("anything.weight", torch.ones(2))]

    for request_id in ("a", "b"):
        reply = send(
            "update_weights", sync_id="s1", request_id=request_id, named_tensors=weights
        )
        assert reason in reply["error"]
        assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)
    send(DISCARD_WEIGHT_SYNC_CMD, failed_cmd="update_weights", error=reply["error"])

    assert not (engine._weight_sync_fenced or engine._rl_weights_inconsistent)
    assert runner._sync is None


def test_a_refusal_the_engine_was_not_told_of_leaves_a_fence_that_was_up():
    """The engine was fenced for an earlier failed sync, and stays so."""
    runner = _Runner(_mla_model(), _MLA_CONFIG)
    engine, send = _engine_with(runner)
    engine._weight_sync_fenced = engine._rl_weights_inconsistent = True

    reply = send(
        "update_weights",
        sync_id="s1",
        request_id="a",
        named_tensors=[("anything.weight", torch.ones(2))],
    )

    assert "MLA" in reply["error"]
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent


def test_a_sync_after_one_refused_before_writing_finds_the_weights_whole(monkeypatch):
    """Only a sync abandoned between buckets, having written, leaves them not
    whole; one refused before writing is over, not abandoned."""
    runner = _Runner(_dense_model())
    engine, send = _engine_with(runner)
    monkeypatch.setattr(runner, "_reload_refusal", lambda: "stand-in refusal")
    reply = send(
        "update_weights",
        sync_id="s1",
        request_id="a",
        named_tensors=[("attn.o_proj.weight", torch.ones(3, 3))],
    )
    assert "stand-in refusal" in reply["error"]
    monkeypatch.undo()

    ckpt = _dense_checkpoint(fill=2.0)
    send(
        "update_weights", sync_id="s2", request_id="b", named_tensors=list(ckpt.items())
    )
    assert not engine._rl_weights_inconsistent
    send("finish_weight_sync", sync_id="s2", completed_request_id="b")
    assert not engine._weight_sync_fenced


@_unreloadable
def test_the_write_itself_refuses_what_a_reload_cannot_rewrite(model, config, reason):
    """A path that forgot to open its sync got an AttributeError from inside
    the loop, not the refusal."""
    runner = _Runner(model(), config)
    with pytest.raises(RuntimeError, match=reason):
        runner._apply_named_tensors([("anything.weight", torch.ones(2))])
    assert runner._sync is None


def test_the_write_opens_the_sync_it_belongs_to():
    runner = _Runner(_dense_model())
    runner._apply_named_tensors([])
    assert runner._sync is not None


def test_one_tensor_after_a_failed_sync_does_not_take_the_fence_down():
    """An SHM sync failed halfway, with half the model rewritten. The next sync
    sent one tensor through a direct update, its FINISH took the engine's
    fence down, and the engine served the two halves together."""
    runner = _Runner(_dense_model())
    engine, send = _engine_with(runner)
    ckpt = _dense_checkpoint(fill=2.0)
    flat, meta = _staged(
        {**ckpt, "attn.o_proj.weight": torch.ones(3, 3, dtype=torch.bfloat16)}
    )
    names = list(meta)
    with _shm_segment(flat) as shm_name:
        for request_id, bucket, last in (
            ("a", names[:2], False),
            ("b", names[2:], True),
        ):
            send(
                "update_weights_shm",
                sync_id="s1",
                request_id=request_id,
                shm_name=shm_name,
                bucket_meta={n: meta[n] for n in bucket},
                is_last=last,
            )
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent

    o_proj = [("attn.o_proj.weight", ckpt["attn.o_proj.weight"])]
    send("update_weights", sync_id="s2", request_id="c", named_tensors=o_proj)
    send("finish_weight_sync", sync_id="s2", completed_request_id="c")
    assert engine._weight_sync_fenced

    send(
        "update_weights", sync_id="s3", request_id="d", named_tensors=list(ckpt.items())
    )
    send("finish_weight_sync", sync_id="s3", completed_request_id="d")
    assert not engine._weight_sync_fenced and not engine._rl_weights_inconsistent


# ── the record itself ──────────────────────────────────────────────────────


def test_a_fused_parameter_is_covered_only_once_whole():
    fused = _param(2)
    record = WeightSyncRecord()
    record.credit_part(fused, "q", ("q", "k"))
    assert record.missing({"qkv": fused}) == ["qkv"]
    record.credit_part(fused, "k", ("q", "k"))
    assert record.missing({"qkv": fused}) == []


class _Recorder:
    def __init__(self):
        self.applied = []
        self.finished = 0

    def apply(self, name, tensor):
        self.applied.append((name, tensor.dtype, tuple(tensor.shape), tensor.clone()))

    def finish(self):
        self.finished += 1
        return 1


def test_the_runner_hands_each_bucket_tensor_to_the_sync_as_sent():
    tensors = {
        "a.weight": torch.randn(4, 4).to(torch.float8_e4m3fn),
        "a.scale": torch.tensor([[0.5]]),
    }
    buffer, meta = _staged(tensors)
    recorder = _Recorder()
    runner = _Runner(_dense_model())
    runner._ipc_buffer, runner._checkpoint_sync = buffer, recorder

    assert (
        runner.update_weights_from_ipc(
            None, meta, is_last=False, is_checkpoint_format=True
        )
        == 2
    )
    assert runner._ipc_buffer is buffer  # kept open across buckets
    assert recorder.finished == 0 and runner.kv_cleared == 0
    for (name, dtype, shape, value), (want_name, want) in zip(
        recorder.applied, tensors.items(), strict=True
    ):
        assert (name, dtype, shape) == (want_name, want.dtype, tuple(want.shape))
        assert torch.equal(value.view(torch.uint8), want.view(torch.uint8))


def test_the_last_bucket_finishes_the_sync_and_releases_the_buffer(monkeypatch):
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    buffer, meta = _staged({"a.scale": torch.tensor([[0.5]])})
    recorder = _Recorder()
    told = []

    class _DerivesFromWeights(nn.Module):
        def after_weight_update(self):
            told.append(recorder.finished)

    runner = _Runner(_DerivesFromWeights())
    runner._ipc_buffer, runner._checkpoint_sync = buffer, recorder
    runner.update_weights_from_ipc(None, meta, is_last=True, is_checkpoint_format=True)
    assert recorder.finished == 1
    assert told == [1]  # after finish restored the layouts
    assert runner._checkpoint_sync is None
    assert runner._ipc_buffer is None
    assert runner.kv_cleared == 1


def test_a_failed_bucket_abandons_the_sync():
    class _Fails(_Recorder):
        def apply(self, name, tensor):
            raise KeyError(name)

    buffer, meta = _staged({"a.scale": torch.tensor([[0.5]])})
    runner = _Runner(_dense_model())
    runner._ipc_buffer, runner._checkpoint_sync = buffer, _Fails()
    with pytest.raises(KeyError):
        runner.update_weights_from_ipc(
            None, meta, is_last=False, is_checkpoint_format=True
        )
    assert runner._checkpoint_sync is None
    assert runner._ipc_buffer is None


def test_the_discard_rpc_drops_a_checkpoint_format_sync():
    runner = _Runner(_dense_model())
    runner._checkpoint_sync = _Recorder()
    assert runner.discard_failed_weight_sync()
    assert runner._checkpoint_sync is None
