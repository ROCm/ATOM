# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's KDA step in one launch (`fla_ops.kda_lowrank`) against the split
path's launches and a float64 reference, over many steps of random acceptance:
idle slots, short requests, a state fork, flushes and none."""

import pytest
import torch

from atom.model_ops.fla_ops.kda_lowrank import (
    kda_lowrank_unsupported,
    replayssm_kda_lowrank_update,
)
from atom.model_ops.fla_ops.replayssm import (
    replayssm_buffer_shapes,
    replayssm_commit,
    replayssm_flush_wait,
    replayssm_sigmoid_gating_delta_rule,
)
from atom.model_ops.kimi_k3 import rmsnorm_gated
from atom.model_ops.mamba_ops.causal_conv1d import causal_conv1d_update

BF16, FP32, FP64, INT32 = torch.bfloat16, torch.float32, torch.float64, torch.int32
HEAD_DIM, LOWER_BOUND, EPS = 128, -5.0, 1e-5
POOLS = ("ckpt", "buf_k", "buf_u", "buf_g", "conv_state")


class Layer:
    """One KDA layer's weights and state pools, and a step's metadata."""

    def __init__(self, heads, requests, window, cache_len, seed=0):
        gen = torch.Generator("cuda").manual_seed(seed)
        rnd = lambda *shape: torch.randn(*shape, generator=gen, device="cuda")
        self.rnd, self.heads, self.window, self.cache_len = (
            rnd,
            heads,
            window,
            cache_len,
        )
        self.requests, self.slots, self.proj = requests, requests + 2, heads * HEAD_DIM
        self.width = 4 * self.proj + heads + HEAD_DIM
        self.conv_weight = torch.cat(
            [0.1 * rnd(3 * self.proj, 3), 1 + 0.1 * rnd(3 * self.proj, 1)], 1
        ).contiguous()
        self.f_b = (0.1 * rnd(self.proj, HEAD_DIM)).to(BF16)
        self.A_log, self.dt_bias = 0.2 * rnd(heads), 0.5 * rnd(self.proj) - 3.0
        self.norm = 1 + 0.1 * rnd(HEAD_DIM)
        k, u, g = replayssm_buffer_shapes(cache_len, heads, HEAD_DIM, HEAD_DIM, True)
        zeros = lambda shape, dtype: torch.zeros(
            (self.slots, *shape), dtype=dtype, device="cuda"
        )
        self.buf_k, self.buf_u, self.buf_g = (
            zeros(k, BF16),
            zeros(u, BF16),
            zeros(g, FP32),
        )
        self.ckpt = 0.3 * rnd(self.slots, heads, HEAD_DIM, HEAD_DIM)
        self.conv_state = rnd(self.slots, window + 2, 3 * self.proj).to(BF16)
        self.write_pos = torch.full((self.slots,), -1, dtype=INT32, device="cuda")
        self.arrivals = zeros((heads,), INT32)
        self.slot = torch.arange(1, requests + 1, dtype=INT32, device="cuda")
        self.accepted = torch.ones(requests, dtype=INT32, device="cuda")
        self.cu = torch.arange(requests + 1, dtype=INT32, device="cuda") * window
        self.conv_in = self.forks = None

    def split_path(self, x):
        p, tokens = self.proj, x.shape[0]
        table = self.slot[:, None].repeat(1, self.window)
        table_in = (
            None
            if self.conv_in is None
            else self.conv_in[:, None].repeat(1, self.window)
        )
        q, k, v = causal_conv1d_update(
            x[:, : 3 * p],
            self.conv_state.transpose(-1, -2),
            self.conv_weight,
            p,
            p,
            None,
            "silu",
            conv_state_indices=table[:, 0],
            conv_state_indices_in=None if table_in is None else table_in[:, 0],
            num_accepted_tokens=self.accepted,
            query_start_loc=self.cu,
            max_query_len=self.window,
        )
        gate = x[:, 4 * p + self.heads :].contiguous() @ self.f_b.T
        by_head = lambda t: t.reshape(1, tokens, self.heads, HEAD_DIM)
        out = torch.empty((tokens, self.heads, HEAD_DIM), dtype=BF16, device="cuda")
        replayssm_sigmoid_gating_delta_rule(
            *(by_head(t) for t in (q, k, v, gate)),
            x[:, 4 * p : 4 * p + self.heads].unsqueeze(0),
            self.A_log,
            self.dt_bias,
            ckpt=self.ckpt,
            buf_k=self.buf_k,
            buf_u=self.buf_u,
            buf_g=self.buf_g,
            write_pos=self.write_pos,
            slot_idx=self.slot,
            cu_seqlens=self.cu,
            max_query_len=self.window,
            o=out,
            use_qk_l2norm_in_kernel=True,
            lower_bound=LOWER_BOUND,
            fork_slots=self.forks,
            flush_arrivals=self.arrivals,
            flush_wait=replayssm_flush_wait(),
        )
        out_gate = x[:, 3 * p : 4 * p].unflatten(-1, (self.heads, HEAD_DIM))
        return rmsnorm_gated(out, self.norm, out_gate, EPS).flatten(1)

    def one_launch(self, x):
        table = self.slot[:, None].repeat(1, self.window)
        unsupported = kda_lowrank_unsupported(
            x,
            self.conv_state,
            self.conv_weight,
            self.f_b,
            self.ckpt,
            self.buf_k,
            self.buf_u,
            self.buf_g,
            (self.write_pos, self.slot, self.cu, table, self.conv_in, self.accepted),
            self.window,
            LOWER_BOUND,
        )
        assert unsupported is None, unsupported
        return replayssm_kda_lowrank_update(
            x,
            self.conv_state,
            self.conv_weight,
            self.f_b,
            self.A_log,
            self.dt_bias,
            self.norm,
            self.ckpt,
            self.buf_k,
            self.buf_u,
            self.buf_g,
            self.write_pos,
            self.slot,
            self.cu,
            self.window,
            table[:, 0],
            self.conv_in,
            self.accepted,
            lower_bound=LOWER_BOUND,
            norm_eps=EPS,
            fork_slots=self.forks,
        )


def reference(m, x, state):
    """The step in float64 from ``state`` (the pools in float64), rounded only
    where the split path stores bf16 or fp32. Updates ``state``."""
    p, h, x = m.proj, m.heads, x.to(FP64)
    stored = lambda t, dtype=BF16: t.to(FP32).to(dtype).to(FP64)
    out = torch.zeros(x.shape[0], p, dtype=FP64, device="cuda")
    if m.forks is not None:
        state["ckpt"][m.forks[0]] = state["ckpt"][m.forks[1]]
    for n in range(m.requests):
        first, end, slot = int(m.cu[n]), int(m.cu[n + 1]), int(m.slot[n])
        if first == end or slot < 0:
            continue
        row, tokens = x[first:end], end - first
        read = slot if m.conv_in is None else int(m.conv_in[n])
        a = int(m.accepted[n])
        seq = torch.cat([state["conv_state"][read, a - 1 : a + 2], row[:, : 3 * p]])
        y = sum(seq[j : j + tokens] * m.conv_weight[:, j].to(FP64) for j in range(4))
        y = stored(y / (1 + torch.exp(-y)))
        state["conv_state"][slot, : tokens + 2] = seq[1:]
        q, k, v = (
            y[:, i * p : (i + 1) * p].view(tokens, h, HEAD_DIM) for i in range(3)
        )
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() * HEAD_DIM**-0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        gate = stored(row[:, 4 * p + h :] @ m.f_b.to(FP64).T).view(tokens, h, HEAD_DIM)
        gate = gate + m.dt_bias.to(FP64).view(h, HEAD_DIM)
        g = LOWER_BOUND * torch.sigmoid(m.A_log.to(FP64).exp()[:, None] * gate)
        beta = torch.sigmoid(row[:, 4 * p : 4 * p + h])
        held = max(int(m.write_pos[slot]), 0)
        flush = held + 2 * m.window > m.cache_len
        s, total = state["ckpt"][slot].clone(), state["buf_g"][slot, :, :held].cumsum(1)
        if held:
            decay = torch.exp(total[:, -1:] - total)
            keys = state["buf_k"][slot, :, :held] * decay
            s = s * torch.exp(total[:, -1:])
            s = s + state["buf_u"][slot, :, :held].transpose(1, 2) @ keys
        if flush:
            state["ckpt"][slot] = s
        base = 0 if flush else held
        core = []
        for t in range(tokens):
            s = s * torch.exp(g[t])[:, None]
            u = beta[t][:, None] * (v[t] - (s @ k[t][..., None])[..., 0])
            s = s + u[..., None] * k[t][:, None]
            core.append((s @ q[t][..., None])[..., 0])
            state["buf_k"][slot, :, base + t] = stored(k[t])
            state["buf_u"][slot, :, base + t] = stored(u)
            state["buf_g"][slot, :, base + t] = stored(g[t], FP32)
        core = stored(torch.stack(core))
        normed = core / (core.square().mean(-1, keepdim=True) + EPS).sqrt()
        out_gate = row[:, 3 * p : 4 * p].view(tokens, h, HEAD_DIM)
        out[first:end] = (normed * m.norm.to(FP64) * torch.sigmoid(out_gate)).flatten(1)
    return out


def rms_error(got, want):
    return float(
        (got.to(FP64) - want).square().mean().sqrt() / want.square().mean().sqrt()
    )


@pytest.mark.parametrize(
    "heads,window,cache_len,case",
    [
        (12, 7, 16, "plain"),
        (12, 7, 24, "plain"),
        (12, 7, 24, "idle"),
        (12, 7, 24, "short"),
        (12, 7, 24, "fork"),
        (12, 7, 32, "plain"),
        (12, 8, 16, "short"),
        (12, 4, 16, "plain"),
        (12, 1, 16, "plain"),
        (96, 7, 24, "plain"),
    ],
)
def test_matches_the_split_path_and_float64(heads, window, cache_len, case):
    requests, steps = 5, 14
    split, one = (Layer(heads, requests, window, cache_len) for _ in range(2))
    rand = torch.Generator().manual_seed(7)
    lengths = [window] * requests
    wrong = {"split": 0.0, "one": 0.0}
    flushed = 0
    for step in range(steps):
        # accepts never pass what the step before fed
        accepted = [
            int(torch.randint(1, max(n, 1) + 1, (), generator=rand)) for n in lengths
        ]
        if case == "short":
            lengths = [
                int(torch.randint(n == 1 and 0 or 1, window + 1, (), generator=rand))
                for n in range(requests)
            ]
        for m in (split, one):
            m.forks = m.conv_in = None
            m.accepted.copy_(torch.tensor(accepted))
            m.cu.copy_(torch.tensor([0, *lengths]).cumsum(0))
            if case == "idle":
                m.slot[2] = -1
        if case == "fork" and step % 4 == 3:
            for m in (split, one):
                m.write_pos[int(m.slot[1])] = -1
                m.forks = torch.tensor([[int(m.slot[1])], [0]], device="cuda")
                m.conv_in = m.slot.clone()
                m.conv_in[1] = 0
                m.accepted[1] = 1
        x = split.rnd(window * requests, split.width).to(BF16)
        replayssm_commit(split.write_pos, split.slot, split.accepted, window, cache_len)
        one.write_pos.copy_(split.write_pos)
        for name in POOLS:  # both step from the same state
            getattr(one, name).copy_(getattr(split, name))
        state = {name: getattr(split, name).to(FP64) for name in POOLS}
        want = reference(split, x, state)
        got = {"split": split.split_path(x), "one": one.one_launch(x)}
        end = int(split.cu[-1])
        flushed += int((split.write_pos[1:] + 2 * window > cache_len).any())
        for name, y in got.items():
            wrong[name] += float(
                (y[:end] != want[:end].to(FP32).to(BF16)).float().mean()
            )
        assert rms_error(got["one"][:end], want[:end]) < 2.5e-3  # bf16's own rounding
        assert torch.equal(split.conv_state, one.conv_state)
        for name in ("buf_k", "buf_u", "buf_g"):
            assert rms_error(getattr(one, name), state[name]) < 2e-4, name
        assert rms_error(one.ckpt, state["ckpt"]) < 1e-6
    # no worse than the split path at rounding to the reference's bf16 value
    assert wrong["one"] / steps < max(1.2 * wrong["split"] / steps, 1e-3)
    assert flushed or window == 1


def test_replays_in_a_graph():
    m, eager = (Layer(12, 3, 7, 24, seed=3) for _ in range(2))
    x = m.rnd(21, m.width).to(BF16)
    eager.one_launch(x)  # compiled before the capture
    for name in POOLS:
        getattr(eager, name).copy_(getattr(m, name))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = m.one_launch(x)
    for step in range(6):
        for layer in (m, eager):
            layer.accepted.fill_(1 + step % 7)
            replayssm_commit(layer.write_pos, layer.slot, layer.accepted, 7, 24)
        x.copy_(m.rnd(21, m.width).to(BF16))
        graph.replay()
        assert torch.equal(out, eager.one_launch(x))
        for name in POOLS:
            assert torch.equal(getattr(m, name), getattr(eager, name)), name
