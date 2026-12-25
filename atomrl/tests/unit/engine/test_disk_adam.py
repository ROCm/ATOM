# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Adam over streamed optimizer state (``engine.training.disk_adam``): the state's layout, the
update against torch's AdamW, and the stores it can live in."""

import os

import numpy as np
import pytest
import torch
from atomrl.engine.training import disk_adam
from atomrl.engine.training.disk_adam import ALIGN, StreamedAdam, adamw_, plan_buckets

HP = {"lr": 1e-2, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.98, "eps": 1e-8}


def test_buckets_hold_whole_aligned_parameters_and_a_large_one_alone():
    buckets = plan_buckets([10, 5000, 4096, 9000], bucket_numel=2 * ALIGN)

    assert [(b.start, b.numel) for b in buckets] == [
        (0, ALIGN),
        (ALIGN, 2 * ALIGN),
        (3 * ALIGN, ALIGN),
        (4 * ALIGN, 3 * ALIGN),
    ]
    assert [[(s.index, s.offset, s.numel) for s in b.segments] for b in buckets] == [
        [(0, 0, 10)],
        [(1, 0, 5000)],
        [(2, 0, 4096)],
        [(3, 0, 9000)],
    ]
    packed = plan_buckets([100, 200, 300], bucket_numel=4 * ALIGN)
    assert len(packed) == 1 and [s.offset for s in packed[0].segments] == [
        0,
        ALIGN,
        2 * ALIGN,
    ]


def test_the_update_is_adamw():
    torch.manual_seed(0)
    p = torch.randn(1000)
    ref = torch.nn.Parameter(p.clone())
    opt = torch.optim.AdamW(
        [ref],
        lr=HP["lr"],
        betas=(HP["beta1"], HP["beta2"]),
        eps=HP["eps"],
        weight_decay=HP["weight_decay"],
        foreach=False,
    )
    m, v = torch.zeros(1000), torch.zeros(1000)
    for step in range(1, 4):
        g = torch.randn(1000)
        ref.grad = g.clone()
        opt.step()
        adamw_(p, m, v, g, step=step, **HP)
    torch.testing.assert_close(p, ref.detach(), rtol=1e-6, atol=1e-7)


def _params(sizes, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(n, generator=g).to(dtype)) for n in sizes]


def _reference(params, grads, steps, clip=1.0):
    ref = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    opt = torch.optim.AdamW(
        ref,
        lr=HP["lr"],
        betas=(HP["beta1"], HP["beta2"]),
        eps=HP["eps"],
        weight_decay=HP["weight_decay"],
        foreach=False,
    )
    for k in range(steps):
        for r, g in zip(ref, grads[k]):
            r.grad = g.float() * clip
        opt.step()
    return [r.detach() for r in ref]


SIZES = [3000, 5000, 4096, 9000, 700]


@pytest.mark.parametrize(
    "placement",
    [("disk", "disk"), ("host", "host"), ("host", "disk"), ("disk", "host")],
)
def test_streamed_steps_match_adamw_wherever_the_state_lives(tmp_path, placement):
    params = _params(SIZES)
    grads = [[torch.randn(n) for n in SIZES] for _ in range(3)]
    want = _reference(params, grads, 3)
    opt = StreamedAdam(
        params,
        directory=str(tmp_path),
        master=placement[0],
        moments=placement[1],
        moment_dtype=torch.float32,
        bucket_numel=2 * ALIGN,
        direct_io=False,
        io_workers=3,
        depth=2,
        chunk_bytes=4096,
    )
    assert len(opt.buckets) == 5
    for k in range(3):
        for p, g in zip(params, grads[k]):
            p.grad = g
        opt.step(**HP)
    for p, w in zip(params, want):
        torch.testing.assert_close(p.detach(), w, rtol=1e-6, atol=1e-7)
    opt.close()


@pytest.mark.parametrize("moment_dtype", [torch.float32, torch.bfloat16])
def test_state_read_back_from_disk_is_bit_identical_to_state_kept_in_memory(
    tmp_path, moment_dtype
):
    grads = [[torch.randn(n) for n in SIZES] for _ in range(3)]
    runs = {}
    for where in ("disk", "host"):
        params = _params(SIZES, dtype=torch.bfloat16)
        opt = StreamedAdam(
            params,
            directory=str(tmp_path / where),
            master=where,
            moments=where,
            moment_dtype=moment_dtype,
            bucket_numel=2 * ALIGN,
            direct_io=False,
            depth=2,
        )
        for k in range(3):
            for p, g in zip(params, grads[k]):
                p.grad = g.to(torch.bfloat16)
            opt.step(**HP)
        runs[where] = (params, opt)
    (disk_params, disk), (host_params, host) = runs["disk"], runs["host"]
    for a, b in zip(disk_params, host_params):
        assert torch.equal(a, b)
    for kind in disk_adam.KINDS:
        on_disk = torch.from_file(
            disk.stores[kind].path,
            size=disk.buckets[-1].start + disk.buckets[-1].numel,
            dtype=disk.dtypes[kind],
        )
        for b in host.buckets:
            for s in b.segments:
                at = b.start + s.offset
                assert torch.equal(
                    on_disk[at : at + s.numel],
                    host.stores[kind]._data[b.start][s.offset : s.offset + s.numel],
                )
    disk.close()
    host.close()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="compares against TE FusedAdam on a GPU"
)
def test_streamed_steps_match_te_fused_adam_on_the_gpu(tmp_path):
    """Megatron's dense optimizer: TE FusedAdam in adam_w_mode, fp32 state on the GPU. Both
    compute in fp32; they may round differently by an ulp a step (fused multiply-adds), so
    after three steps the parameters agree to 1e-6 relative."""
    te_optimizers = pytest.importorskip("transformer_engine.pytorch.optimizers")
    params = [p.cuda() for p in _params(SIZES)]
    params = [torch.nn.Parameter(p.detach()) for p in params]
    ref = [torch.nn.Parameter(p.detach().clone()) for p in params]
    fused = te_optimizers.FusedAdam(
        ref,
        lr=HP["lr"],
        betas=(HP["beta1"], HP["beta2"]),
        eps=HP["eps"],
        weight_decay=HP["weight_decay"],
        adam_w_mode=True,
    )
    opt = StreamedAdam(
        params,
        directory=str(tmp_path),
        moment_dtype=torch.float32,
        bucket_numel=2 * ALIGN,
        direct_io=False,
        depth=2,
    )
    for _ in range(3):
        grads = [torch.randn(n, device="cuda") for n in SIZES]
        for p, r, g in zip(params, ref, grads):
            p.main_grad, r.grad = g, g.clone()
        opt.step(**HP)
        fused.step()
    for p, r in zip(params, ref):
        torch.testing.assert_close(p.detach(), r.detach(), rtol=1e-6, atol=1e-7)
    opt.close()


@pytest.mark.parametrize("where", ["disk", "host"])
def test_the_self_check_reports_a_round_trip_that_matches(tmp_path, where):
    params = _params(SIZES, dtype=torch.bfloat16)
    opt = StreamedAdam(
        params,
        directory=str(tmp_path),
        master=where,
        moments=where,
        bucket_numel=2 * ALIGN,
        direct_io=False,
        depth=2,
        check=True,
    )
    for _ in range(3):
        for p in params:
            p.grad = torch.randn(p.numel()).to(torch.bfloat16)
        last = opt.step(clip=0.5, **HP)
        assert last["check_param_equal"] == 1.0 and last["check_master_equal"] == 1.0
    assert last["local_grad_norm"] > 0
    opt.close()


def test_the_self_check_catches_a_master_that_did_not_round_trip(tmp_path):
    params = _params(SIZES[:1])
    opt = StreamedAdam(
        params, directory=str(tmp_path), master="host", moments="host", check=True
    )
    params[0].grad = torch.randn(SIZES[0])
    opt.step(**HP)
    opt.stores["master"]._data[0][:3] += 1.0
    params[0].grad = torch.randn(SIZES[0])
    last = opt.step(**HP)
    assert last["check_master_equal"] == 0.0 and last["check_param_equal"] == 0.0
    opt.close()


def test_a_bucket_never_reuses_staging_whose_write_back_is_still_running(
    tmp_path, monkeypatch
):
    """The first step reads nothing, so nothing in its read-ahead waits for a slot's last write:
    with writes slower than the updates, a later bucket landed in staging a write still read, and
    the moments of the first step went to disk as another bucket's."""
    real = disk_adam._whole

    def slow(fn, fd, view, offset):
        if fn is os.pwritev:
            import time

            time.sleep(0.05)
        return real(fn, fd, view, offset)

    monkeypatch.setattr(disk_adam, "_whole", slow)
    grads = [[torch.randn(n) for n in SIZES] for _ in range(2)]
    runs = {}
    for where in ("disk", "host"):
        params = _params(SIZES)
        opt = StreamedAdam(
            params,
            directory=str(tmp_path / where),
            master=where,
            moments=where,
            moment_dtype=torch.float32,
            bucket_numel=ALIGN,
            direct_io=False,
            depth=2,
            chunk_bytes=4096,
        )
        for k in range(2):
            for p, g in zip(params, grads[k]):
                p.grad = g
            opt.step(**HP)
        runs[where] = (params, opt)
    for a, b in zip(runs["disk"][0], runs["host"][0]):
        assert torch.equal(a, b)
    for _, opt in runs.values():
        opt.close()


def test_the_gradients_scale_by_the_clip_coefficient(tmp_path):
    params = _params(SIZES[:2])
    grads = [[torch.randn(n) for n in SIZES[:2]] for _ in range(2)]
    want = _reference(params, grads, 2, clip=0.25)
    opt = StreamedAdam(
        params,
        directory=str(tmp_path),
        moment_dtype=torch.float32,
        bucket_numel=ALIGN,
        direct_io=False,
        depth=3,
    )
    for k in range(2):
        for p, g in zip(params, grads[k]):
            p.grad = g
        opt.step(clip=0.25, **HP)
    for p, w in zip(params, want):
        torch.testing.assert_close(p.detach(), w, rtol=1e-6, atol=1e-7)
    opt.close()


def test_a_main_grad_is_read_before_a_grad():
    p = torch.nn.Parameter(torch.ones(8))
    p.main_grad = torch.full((8,), 2.0)
    p.grad = torch.full((8,), 100.0)
    opt = StreamedAdam([p], master="host", moments="host", moment_dtype=torch.float32)
    opt.step(**{**HP, "weight_decay": 0.0})
    # first Adam step moves every element by lr against the sign of its gradient
    torch.testing.assert_close(
        p.detach(), torch.full((8,), 1.0 - HP["lr"]), rtol=0, atol=1e-6
    )


def test_bf16_parameters_step_from_an_fp32_master_kept_on_disk(tmp_path):
    """A bf16 parameter alone cannot take an update smaller than its rounding; the master
    accumulates them, and is what the next step reads back from its file."""
    p = torch.nn.Parameter(torch.ones(ALIGN, dtype=torch.bfloat16))
    opt = StreamedAdam(
        [p], directory=str(tmp_path), moment_dtype=torch.bfloat16, direct_io=False
    )
    master, m, v = (
        torch.ones(ALIGN),
        torch.zeros(ALIGN, dtype=torch.bfloat16),
        torch.zeros(ALIGN, dtype=torch.bfloat16),
    )
    hp = {**HP, "lr": 1e-3, "weight_decay": 0.0}
    for step in range(1, 6):
        g = torch.full((ALIGN,), 1.0)
        p.grad = g.to(torch.bfloat16)
        opt.step(**hp)
        adamw_(master, m, v, g, step=step, **hp)
    on_disk = np.fromfile(os.path.join(tmp_path, "rank0.master.bin"), dtype=np.float32)[
        :ALIGN
    ]
    np.testing.assert_allclose(on_disk, master.numpy(), rtol=1e-6)
    assert float(master[0]) == pytest.approx(1 - 5e-3, rel=1e-4)
    assert torch.equal(p.detach(), master.to(torch.bfloat16))
    opt.close()


def test_closing_removes_the_state_files(tmp_path):
    opt = StreamedAdam(_params([100]), directory=str(tmp_path), direct_io=False)
    assert sorted(os.listdir(tmp_path)) == [
        "rank0.exp_avg.bin",
        "rank0.exp_avg_sq.bin",
        "rank0.master.bin",
    ]
    opt.close()
    assert os.listdir(tmp_path) == []


def test_direct_io_refuses_unaligned_staging(tmp_path):
    opt = StreamedAdam(_params([100]), directory=str(tmp_path), direct_io=False)
    opt.stores["master"].direct = True
    buf = torch.empty(ALIGN + 1)[1:]
    with pytest.raises(ValueError, match="page-aligned"):
        opt.stores["master"].load(opt.buckets[0], buf, opt.pool)
    opt.close()


def test_options_read_the_engine_config():
    got = disk_adam.options(
        {"dir": "/x", "master": "host", "moment_dtype": "fp32", "bucket_mib": 8}, rank=3
    )
    assert (
        got["directory"] == "/x" and got["tag"] == "rank3" and got["master"] == "host"
    )
    assert got["moments"] == "disk" and got["moment_dtype"] is torch.float32
    assert got["bucket_numel"] == 8 * 2**20 // 4 and got["direct_io"] is True
    with pytest.raises(ValueError, match="unknown expert_optimizer_stream keys"):
        disk_adam.options({"dirr": "/x"}, rank=0)
    with pytest.raises(ValueError, match="moment_dtype"):
        disk_adam.options({"moment_dtype": "fp8"}, rank=0)


def test_only_trained_expert_parallel_parameters_stream_and_they_hide_from_megatron():
    module = torch.nn.Linear(2, 2)
    expert = torch.nn.Parameter(torch.zeros(2))
    expert.allreduce = False
    frozen = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    frozen.allreduce = False
    module.register_parameter("expert", expert)
    module.register_parameter("frozen", frozen)
    assert disk_adam.expert_parameters(module) == [expert]
    with disk_adam.hidden_from_optimizer([expert]):
        assert not expert.requires_grad
    assert expert.requires_grad


def test_the_chain_clips_the_streamed_gradients_by_the_global_norm(
    tmp_path, monkeypatch
):
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    cfg = OptimizerConfig(
        lr=HP["lr"],
        weight_decay=HP["weight_decay"],
        adam_beta1=HP["beta1"],
        adam_beta2=HP["beta2"],
        adam_eps=HP["eps"],
        clip_grad=1.0,
    )

    class Dense(MegatronOptimizer):
        def __init__(self):
            super().__init__(type("Opt", (), {"param_groups": [], "state": {}})(), cfg)
            self.is_stub_optimizer = False
            self.grad_stats_parallel_group = None
            self.stepped = False

        def prepare_grads(self):
            return False

        def step_with_ready_grads(self):
            self.stepped = True
            return True

        def get_main_grads_for_grad_norm(self):
            return []

        def zero_grad(self, set_to_none=True):
            pass

        def get_loss_scale(self):
            return torch.ones(1)

        def reload_model_params(self, state_dict=None):
            pass

        def state_dict(self):
            return {}

        def load_state_dict(self, state_dict):
            pass

        def sharded_state_dict(self, *a, **k):
            return {}

        def step(self):
            raise AssertionError

    params = _params(SIZES[:2])
    grads = [torch.randn(n) for n in SIZES[:2]]
    want = _reference(params, [grads], 1, clip=1.0 / (4.0 + 1e-6))
    dense = Dense()
    streamed = StreamedAdam(
        params, directory=str(tmp_path), moment_dtype=torch.float32, direct_io=False
    )
    chain = disk_adam.chain_with_streamed(dense, streamed, cfg)
    monkeypatch.setattr(type(chain), "get_grad_norm", lambda self: 4.0)
    for p, g in zip(params, grads):
        p.grad = g
    chain.param_groups[0]["lr"], chain.param_groups[0]["weight_decay"] = (
        HP["lr"],
        HP["weight_decay"],
    )

    ok, norm, _ = chain.step()

    assert ok and norm == 4.0 and dense.stepped
    for p, w in zip(params, want):
        torch.testing.assert_close(p.detach(), w, rtol=1e-6, atol=1e-7)
    streamed.close()
