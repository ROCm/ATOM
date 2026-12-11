# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Id-checkpoint source maps and transfer plans on toy loaders (CPU only)."""

import pytest
import torch
from atomrl.engine.training.bridges.gpt import (
    GPTDims,
    hf_to_megatron,
)
from atomrl.mori_pull.derive.join import correspond
from atomrl.mori_pull.derive.source_map import (
    CheckpointIndex,
    CheckpointTensor,
    ParamMap,
    capture,
    checkpoint_map,
)
from mori.pull.plan.plan import plan_rounds
from mori.pull.torch.apply import apply_plan
from mori.pull.torch.views import apply_view

D = GPTDims(
    num_layers=2, hidden=8, num_heads=4, num_kv_groups=2, head_dim=2, ffn=6, vocab=40
)
VOCAB_PAD = 48


def _index(base: int) -> CheckpointIndex:
    shapes = {
        "model.embed_tokens.weight": (D.vocab, D.hidden),
        "model.norm.weight": (D.hidden,),
        "lm_head.weight": (D.vocab, D.hidden),
    }
    for i in range(D.num_layers):
        p = f"model.layers.{i}."
        shapes.update(
            {
                p + "input_layernorm.weight": (D.hidden,),
                p + "post_attention_layernorm.weight": (D.hidden,),
                p + "self_attn.q_proj.weight": (D.num_heads * D.head_dim, D.hidden),
                p + "self_attn.k_proj.weight": (D.num_kv_groups * D.head_dim, D.hidden),
                p + "self_attn.v_proj.weight": (D.num_kv_groups * D.head_dim, D.hidden),
                p + "self_attn.o_proj.weight": (D.hidden, D.num_heads * D.head_dim),
                p + "mlp.gate_proj.weight": (D.ffn, D.hidden),
                p + "mlp.up_proj.weight": (D.ffn, D.hidden),
                p + "mlp.down_proj.weight": (D.hidden, D.ffn),
            }
        )
    tensors, start = [], base
    for name, shape in shapes.items():
        n = 1
        for s in shape:
            n *= s
        tensors.append(CheckpointTensor(name, shape, "BF16", start, n))
        start += n
    return CheckpointIndex(tensors)


def _trainer(hf):
    return hf_to_megatron(hf, D, te=True)


def _rollout(hf, tp_rank=0, tp=1):
    """vLLM-like layout: stacked [q;k;v], [gate;up], padded vocab, column-parallel o/down."""
    out = {}
    emb = torch.zeros(
        (VOCAB_PAD, D.hidden), dtype=hf["model.embed_tokens.weight"].dtype
    )
    emb[: D.vocab] = hf["model.embed_tokens.weight"]
    out["model.embed_tokens.weight"] = emb
    out["model.norm.weight"] = hf["model.norm.weight"].clone()
    out["lm_head.weight"] = hf["lm_head.weight"].clone()
    for i in range(D.num_layers):
        p = f"model.layers.{i}."
        out[p + "self_attn.qkv_proj.weight"] = torch.cat(
            [hf[p + f"self_attn.{x}_proj.weight"] for x in "qkv"]
        ).contiguous()
        o = hf[p + "self_attn.o_proj.weight"]
        w = o.shape[1] // tp
        out[p + "self_attn.o_proj.weight"] = o[
            :, tp_rank * w : (tp_rank + 1) * w
        ].contiguous()
        out[p + "mlp.gate_up_proj.weight"] = torch.cat(
            [hf[p + "mlp.gate_proj.weight"], hf[p + "mlp.up_proj.weight"]]
        ).contiguous()
        out[p + "mlp.down_proj.weight"] = hf[p + "mlp.down_proj.weight"].clone()
        out[p + "input_layernorm.weight"] = hf[p + "input_layernorm.weight"].clone()
        out[p + "post_attention_layernorm.weight"] = hf[
            p + "post_attention_layernorm.weight"
        ].clone()
    return out


def _tile(t: torch.Tensor) -> torch.Tensor:
    """A post-processing permutation: 2-row x 4-column tiles, tile-major."""
    r, c = t.shape
    return t.view(r // 2, 2, c // 4, 4).permute(0, 2, 1, 3).contiguous().view(r, c)


def _truth(index, loader):
    hf = {
        t.name: torch.arange(t.start, t.start + t.numel).view(t.shape)
        for t in index.tensors
    }
    return loader(hf)


@pytest.mark.parametrize(
    "start", [0, 1, 255, 256, 65_530, (1 << 24) - 3, (1 << 33) + 77, (1 << 40) - 5]
)
@pytest.mark.parametrize("n", [0, 1, 7, 256, 300, 70_000])
def test_id_tensor_is_byte_k_of_ids(start, n):
    index = CheckpointIndex([CheckpointTensor("t", (n,), "BF16", start, n)])
    ids = torch.arange(start, start + n, dtype=torch.int64)
    for k in range(6):
        assert torch.equal(
            index.id_tensor("t", k), ((ids >> (8 * k)) & 255).to(torch.bfloat16)
        )


@pytest.mark.parametrize("base", [0, (1 << 33) + 77])
def test_decoded_ids_match_loader_on_int64_ids(base):
    index = _index(base)
    maps, _ = capture(
        index, lambda k: {"loader": _trainer(index.id_state(k))}, log=lambda s: None
    )
    truth = _truth(index, _trainer)
    m = maps["loader"]
    assert set(m.params) == set(truth)
    for name, t in truth.items():
        assert torch.equal(m.params[name].ids(), t.reshape(-1)), name
    qkv = m.params["decoder.layers.0.self_attention.linear_qkv.weight"]
    assert len(qkv.runs.as_lines()) == D.num_kv_groups * 3


def test_padding_and_transpose():
    index = _index(1 << 20)

    def load(hf):
        out = _rollout(hf)
        out["t"] = hf["model.layers.0.mlp.down_proj.weight"].t().contiguous()
        return out

    maps, _ = capture(
        index, lambda k: {"loader": load(index.id_state(k))}, log=lambda s: None
    )
    truth = _truth(index, load)
    emb = maps["loader"].params["model.embed_tokens.weight"].ids()
    assert torch.equal(
        emb[: D.vocab * D.hidden],
        truth["model.embed_tokens.weight"][: D.vocab].reshape(-1),
    )
    assert bool((emb[D.vocab * D.hidden :] == -1).all())
    t = maps["loader"].params["t"]
    assert torch.equal(t.ids(), truth["t"].reshape(-1))
    assert set(t.runs.as_lines().ckpt_strides[:, 0].tolist()) == {D.ffn}


def test_classification_identity_view_changed_computed():
    index = _index(5000)
    down = "model.layers.0.mlp.down_proj.weight"
    shuffle = torch.randperm(
        D.hidden * D.ffn, generator=torch.Generator().manual_seed(0)
    )

    def run(k):
        loader = _rollout(index.id_state(k))
        final = {n: t.clone() for n, t in loader.items()}
        final["model.layers.0.mlp.gate_up_proj.weight"] = _tile(
            final["model.layers.0.mlp.gate_up_proj.weight"]
        )
        final[down] = final[down].reshape(-1)[shuffle].view(final[down].shape)
        final["model.norm.weight"] = final["model.norm.weight"] * 0.5
        return {"loader": loader, "final": final}

    _, classes = capture(index, run, compare=("loader", "final"), log=lambda s: None)
    assert classes["model.layers.0.mlp.gate_up_proj.weight"] == "view"
    assert classes[down] == "changed"
    assert classes["model.norm.weight"] == "computed"
    assert classes["model.layers.1.mlp.gate_up_proj.weight"] == "identity"


@pytest.mark.parametrize("deviate", [False, True])
def test_group_members_are_checked_in_full(deviate):
    """Layers move like the group's first one only if every element does."""
    index = _index(5000)
    names = [f"model.layers.{i}.mlp.gate_up_proj.weight" for i in range(2)]

    def run(k):
        loader = _rollout(index.id_state(k))
        final = {n: t.clone() for n, t in loader.items()}
        for n in names:
            final[n] = _tile(final[n])
        if deviate:  # swap two elements of layer 1: still all valid ids
            f = final[names[1]].view(-1)
            f[-1], f[-2] = f[-2].clone(), f[-1].clone()
        return {"loader": loader, "final": final}

    _, classes = capture(index, run, compare=("loader", "final"), log=lambda s: None)
    assert classes[names[0]] == "view"
    assert classes[names[1]] == ("changed" if deviate else "view")


def _pad_halves(t: torch.Tensor, pad: int) -> torch.Tensor:
    """vLLM's AITER MoE ``w13`` without EP: each half of ``[gate; up]`` padded with
    ``pad`` zero rows the loader never writes."""
    h = t.shape[0] // 2
    out = torch.zeros(2 * (h + pad), t.shape[1], dtype=t.dtype)
    out[:h] = t[:h]
    out[h + pad : 2 * h + pad] = t[h:]
    return out


def _shuffle(t: torch.Tensor) -> torch.Tensor:
    """4x4 tiles, tile-major: tiles straddle the padding."""
    r, c = t.shape
    return t.view(r // 4, 4, c // 4, 4).permute(0, 2, 1, 3).contiguous().view(r, c)


@pytest.mark.parametrize("deviate", [False, True])
def test_padded_layers_are_views_of_their_written_elements(deviate):
    """The final stage is the padded loader stage shuffled, with the padding zeroed.
    The written elements fix the view, which must map padding onto padding."""
    index = _index(5000)
    names = [f"model.layers.{i}.mlp.gate_up_proj.weight" for i in range(2)]

    def load(hf):
        out = _rollout(hf)
        for n in names:
            out[n] = _pad_halves(out[n], 2)
        return out

    def post(loader):
        final = dict(loader)
        for n in names:
            final[n] = _shuffle(loader[n])
        if deviate:  # swap two written elements of layer 1: still all valid ids
            f = final[names[1]].view(-1)
            f[0], f[1] = f[1].clone(), f[0].clone()
        return final

    def run(k):
        loader = load(index.id_state(k))
        return {"loader": loader, "final": post(loader)}

    maps, classes = capture(index, run, compare=("loader", "final"), log=lambda s: None)
    views = maps["loader"].meta["views"]
    assert classes[names[0]] == "view"
    assert views[names[0]]["padded"] == 2 * 2 * D.hidden
    assert classes[names[1]] == ("changed" if deviate else "view")

    torch.manual_seed(0)
    hf = {t.name: torch.randn(t.shape).to(torch.bfloat16) for t in index.tensors}
    real = load(hf)
    want = post(real)
    for n, view in views.items():
        got = apply_view(view, real[n].reshape(-1))
        assert torch.equal(got.view(want[n].shape), want[n]), n


def test_views_with_holes_are_bijections():
    """Holes (-1) take whatever the view fitted on the other elements gives them, which
    must make it a bijection."""
    from atomrl.mori_pull.derive.source_map import factor_view

    assert factor_view(torch.tensor([0, 1, -1, 3, 4, -1])) == {
        "sizes": [6],
        "strides": [1],
        "offset": 0,
        "padded": 2,
    }
    assert factor_view(torch.tensor([0, 1, 4, -1, 2, 3, 6, -1])) == {
        "sizes": [2, 2, 2],
        "strides": [2, 4, 1],
        "offset": 0,
        "padded": 2,
    }
    # 0 1 _ _ 2 3: no strided view puts 2 and 3 there
    assert factor_view(torch.tensor([0, 1, -1, -1, 2, 3])) is None


def test_padded_view_whose_row_boundaries_fall_in_holes():
    """AITER's ``shuffle_weight`` of a ``w2`` [E, H, I] whose last 32-column block is
    padding: every row of the K blocks ends in holes, so no step break shows where."""
    from atomrl.mori_pull.derive.source_map import factor_view

    e, h, i = 2, 32, 128
    ids = torch.arange(e * h * i).view(e, h, i)
    ids[:, :, 96:] = -1
    perm = ids.view(e, h // 16, 16, i // 32, 4, 8).permute(0, 1, 3, 4, 2, 5)
    perm = perm.reshape(-1)
    view = factor_view(perm)
    assert view is not None and view["padded"] == e * h * 32
    full = torch.arange(perm.numel()).as_strided(
        view["sizes"], view["strides"], view["offset"]
    )
    held = perm >= 0
    assert torch.equal(full.reshape(-1)[held], perm[held])


def _mla_split(w: torch.Tensor, heads: int = 2, nope: int = 2, v: int = 2):
    """vLLM MLA's post-processing: ``W_UK_T [N,P,L]``, ``W_UV [N,L,V]`` as views of
    ``kv_b_proj [N*(P+V), L]`` (here a down_proj stands in for it)."""
    wt = w.T.view(w.shape[1], heads, nope + v)
    uk, uv = wt.split([nope, v], dim=-1)
    return uk.permute(1, 2, 0), uv.transpose(0, 1)


@pytest.mark.parametrize("deviate", [False, True])
def test_views_of_another_parameter(deviate):
    """Parameters post-processing creates from another one (MLA's W_UK_T/W_UV) are
    views of that parameter's loader stage, each layer of its own layer's source."""
    index = _index(5000)
    down = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(D.num_layers)]
    uk = [f"model.layers.{i}.self_attn.attn.W_UK_T" for i in range(D.num_layers)]
    uv = [f"model.layers.{i}.self_attn.attn.W_UV" for i in range(D.num_layers)]
    scaled = "model.layers.0.self_attn.attn.W_scaled"

    def post(loader):
        final = dict(loader)
        for i in range(D.num_layers):
            final[uk[i]], final[uv[i]] = _mla_split(loader[down[i]])
        if deviate:  # swap two elements of layer 1's W_UV: still all valid ids
            f = final[uv[1]].contiguous().view(-1)
            f[-1], f[-2] = f[-2].clone(), f[-1].clone()
            final[uv[1]] = f.view(final[uv[1]].shape)
        final[scaled] = loader[down[0]] * 0.5
        return final

    def run(k):
        loader = _rollout(index.id_state(k))
        return {"loader": loader, "final": post(loader)}

    maps, classes = capture(index, run, compare=("loader", "final"), log=lambda s: None)
    views = maps["loader"].meta["views"]
    assert classes[scaled] == "computed" and scaled not in views
    for i in range(D.num_layers):
        assert views[uk[i]]["src"] == down[i]
        assert classes[uk[i]] == "view"
    assert classes[uv[1]] == ("changed" if deviate else "view")

    torch.manual_seed(0)
    hf = {t.name: torch.randn(t.shape).to(torch.bfloat16) for t in index.tensors}
    real = _rollout(hf)
    want = post(real)
    for n, view in views.items():
        got = apply_view(view, real[view["src"]].reshape(-1))
        assert torch.equal(got.view(want[n].shape), want[n]), n


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_plan_reproduces_rollout_layout_from_trainer_layout(tp_rank):
    index = _index((1 << 33) + 5)
    rollout = lambda hf: _rollout(hf, tp_rank=tp_rank, tp=2)
    tmap, _ = capture(
        index, lambda k: {"loader": _trainer(index.id_state(k))}, log=lambda s: None
    )
    vmap, _ = capture(
        index, lambda k: {"loader": rollout(index.id_state(k))}, log=lambda s: None
    )
    copies = correspond(tmap["loader"], vmap["loader"])
    rep = copies.report
    assert (
        not rep["missing_elements"]
        and not rep["unsupported_dst"]
        and not rep["dtype_mismatch"]
    )
    plan = plan_rounds(copies, n_src=4, n_dst=3, round_bytes=1024, max_piece_bytes=256)

    torch.manual_seed(0)
    hf = {t.name: torch.randn(t.shape).to(torch.bfloat16) for t in index.tensors}
    trainer = _trainer(hf)
    ref = rollout(hf)
    tr = plan.traffic()
    assert sum(tr["per_src"]) == 3 * plan.meta["model_bytes"]
    assert max(tr["per_src"]) - min(tr["per_src"]) <= 2 * 256
    for d in range(3):
        got = {n: torch.zeros_like(t) for n, t in ref.items()}
        written = apply_plan(plan, d, {s: trainer for s in range(4)}, got)
        for n, t in ref.items():
            if n == "model.embed_tokens.weight":
                assert torch.equal(got[n][: D.vocab], t[: D.vocab])
                assert written[n] == D.vocab * D.hidden * 2
            else:
                assert torch.equal(got[n], t), n
                assert written[n] == t.numel() * 2, n


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_checkpoint_map_is_what_the_loader_reads(tp_rank):
    """Online quantization: the plan reads into checkpoint tensors, exactly the elements
    the rollout rank's loader takes (half of o_proj here; not lm_head, which it drops;
    a raw-id parameter too)."""
    index = _index((1 << 33) + 5)
    down = "model.layers.1.mlp.down_proj.weight"
    shuffle = torch.randperm(
        D.hidden * D.ffn, generator=torch.Generator().manual_seed(1)
    )

    def rollout(hf):
        out = _rollout(hf, tp_rank=tp_rank, tp=2)
        del out["lm_head.weight"]
        return out

    tmap, _ = capture(
        index, lambda k: {"loader": _trainer(index.id_state(k))}, log=lambda s: None
    )
    vmap, _ = capture(
        index, lambda k: {"loader": rollout(index.id_state(k))}, log=lambda s: None
    )
    m = vmap["loader"]
    p = m.params[down]
    m.params[down] = ParamMap(down, p.shape, p.dtype, raw=p.ids().view(-1)[shuffle])
    ckpt = checkpoint_map(m, index)

    truth = _truth(index, rollout)
    read = torch.unique(torch.cat([t.reshape(-1) for t in truth.values()]))
    assert set(ckpt.params) == {t.name for t in index.tensors} - {"lm_head.weight"}
    for t in index.tensors:
        if t.name not in ckpt.params:
            continue
        ids = torch.arange(t.start, t.start + t.numel)
        want = torch.where(torch.isin(ids, read), ids, torch.full_like(ids, -1))
        assert torch.equal(ckpt.params[t.name].runs.expand(t.numel), want), t.name
    o = ckpt.params["model.layers.0.self_attn.o_proj.weight"].runs
    assert len(o) == D.hidden and bool(
        (o.length == D.num_heads * D.head_dim // 2).all()
    )

    copies = correspond(tmap["loader"], ckpt)
    assert not copies.report["missing_elements"]
    plan = plan_rounds(copies, n_src=2, n_dst=1, round_bytes=1024, max_piece_bytes=256)
    torch.manual_seed(0)
    hf = {t.name: torch.randn(t.shape).to(torch.bfloat16) for t in index.tensors}
    got = {n: torch.zeros_like(hf[n]) for n in ckpt.params}
    written = apply_plan(plan, 0, {s: _trainer(hf) for s in range(2)}, got)
    for t in index.tensors:
        if t.name in got:
            mask = (ckpt.params[t.name].runs.expand(t.numel) >= 0).view(t.shape)
            assert torch.equal(got[t.name], torch.where(mask, hf[t.name], 0)), t.name
            assert written[t.name] == int(mask.sum()) * 2
