# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The runner AtomRL hands a DeepSeek-V4.1 replica (``NoCustomARModelRunner``,
``atom_cfg.atomrl_model_runner``).

ATOM is not importable here, so its runner is a stand-in with the behaviour that
matters: ``MemoryManagerMixin.clear_kv_cache`` reads ``self.kv_cache`` unguarded,
which ATOM only sets when its shared paged pool is not empty -- never for
DeepSeek-V4.1, whose attention builders own every pool -- and
``_requantize_fp8_weight`` knows only ATOM's own layouts.
"""

import sys
import types
from itertools import pairwise

import pytest
import torch
from atomrl.engine.inference import model_runner_nocustomar as m


class _AtomRunner:
    def __init__(self, rank, config, with_pool=False, world_size=1):
        self.rank, self.world_size, self.device = rank, world_size, torch.device("cpu")
        self.cleared, self.requantized, self.post_processed = False, [], []
        if config == "model":
            self.model = torch.nn.Linear(4, 3)
        if with_pool:
            self.kv_cache = types.SimpleNamespace(
                zero_=lambda: setattr(self, "cleared", True)
            )

    def update_weights(self, named_tensors):
        return len(named_tensors)

    def clear_kv_cache(self):
        kv = self.kv_cache
        if kv is None:
            return True
        kv.zero_()
        return True

    def _requantized_on_sync(self, module, name, param):
        return False  # ATOM main's table: per_1x128, per-tensor, per-token

    def _requantize_fp8_weight(self, module, param_name, param, tensor):
        self.requantized.append(param_name)
        return True

    def _copy_into_param(self, param, tensor):
        param.data.copy_(tensor)

    def _post_process_fp8_weight(self, module, param):
        self.post_processed.append(module)

    def _release_weights(self):
        self.discarded = True
        for p in self.model.parameters():
            p.data = torch.empty(0, dtype=p.dtype)

    def _resume_weights(self):
        self.resumed_by_atom = True

    def _weight_memory_modules(self):
        return []

    def capture_cudagraph(self):
        self.captures = getattr(self, "captures", 0) + 1

    def _recapture_cudagraphs_if_needed(self, *, replace_live_graphs=False):
        # ATOM's gate (`MemoryManagerMixin`): graphs released, not eager, and `kv_cache` back
        self.asked_atom_to_recapture = True
        self.replaced_live_graphs = replace_live_graphs
        if getattr(self, "enforce_eager", True) or not getattr(
            self, "_graphs_released_for_sleep", False
        ):
            return
        if getattr(self, "kv_cache", None) is None:
            return
        self.capture_cudagraph()
        self._graphs_released_for_sleep = False


def _release_cudagraphs(runner):
    runner.graphs_released = runner._graphs_released_for_sleep = True


@pytest.fixture
def runner_cls(monkeypatch):
    ext = types.ModuleType("atom.rollout.model_runner_ext")
    ext.RLHFModelRunner = _AtomRunner
    memory = types.ModuleType("atom.rollout.memory_manager")
    memory.release_cudagraphs = _release_cudagraphs
    runner_module = types.ModuleType("atom.model_engine.model_runner")
    runner_module.gather_token_logprobs = (
        lambda logits, ids, batch, metadata=None, **kw: logits
    )
    monkeypatch.setitem(sys.modules, "atom.rollout.model_runner_ext", ext)
    monkeypatch.setitem(sys.modules, "atom.rollout.memory_manager", memory)
    monkeypatch.setitem(sys.modules, "atom.model_engine.model_runner", runner_module)
    monkeypatch.setattr(m.NoCustomARModelRunner, "_real_cls", None)
    return m.NoCustomARModelRunner


def _with_model(runner):
    runner.model = torch.nn.Linear(4, 3)
    return {n: p.detach().clone() for n, p in runner.model.named_parameters()}


def test_the_host_copy_is_made_when_the_runner_starts(runner_cls, monkeypatch):
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "1")
    runner = runner_cls(0, "model")

    host = runner._host_weights
    assert set(host) == {n for n, _ in runner.model.named_parameters()}
    runner._release_weights()
    assert runner._host_weights is host


def test_the_host_copy_is_packed_into_chunks_no_larger_than_a_power_of_two(
    runner_cls, monkeypatch
):
    """The pinned allocator rounds each allocation up to a power of two and pins all of
    it, so one allocation of the whole copy pinned up to twice its size (137 GB for the
    84.8 GB of a V4.1 TP rank)."""
    monkeypatch.setattr(m, "HOST_CHUNK_BYTES", 1024, raising=False)
    runner = runner_cls(0, None)
    runner.model = torch.nn.Sequential(
        *(torch.nn.Linear(n, 4) for n in (40, 24, 8, 30, 16))
    )
    sizes = {
        n: p.numel() * p.element_size() for n, p in runner.model.named_parameters()
    }

    host = m.host_weight_buffers(runner)

    chunks = {}
    for name, t in host.items():
        assert t.shape == dict(runner.model.named_parameters())[name].shape
        chunks.setdefault(t.untyped_storage().data_ptr(), []).append(
            (t.storage_offset() * t.element_size(), sizes[name])
        )
    nbytes = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in host.values()
    }
    assert len(chunks) > 1 and all(n <= 1024 for n in nbytes.values())
    for spans in chunks.values():
        spans.sort()
        assert all(a + n <= b for (a, n), (b, _) in pairwise(spans)), spans
    assert sum(nbytes.values()) < sum(-(-s // 256) * 256 for s in sizes.values()) + 1024


def test_sleep_can_keep_the_weights_for_a_partial_sync(runner_cls, monkeypatch):
    """A trainer syncing only what it trains (V4.1's frozen experts never go) must
    wake to the weights it slept with, not to ATOM's discarded placeholders."""
    runner = runner_cls(0, None)
    want = _with_model(runner)
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "1")

    for _ in range(2):  # the host copy is reused
        runner._release_weights()
        assert (
            all(p.numel() == 0 for p in runner.model.parameters())
            and runner.graphs_released
        )
        runner._resume_weights()
        for n, p in runner.model.named_parameters():
            assert torch.equal(p, want[n]), n
    assert not getattr(runner, "discarded", False) and not getattr(
        runner, "resumed_by_atom", False
    )


def test_a_runner_whose_builders_own_the_kv_recaptures_once_its_weights_are_back(
    runner_cls, monkeypatch
):
    """DeepSeek-V4.1's attention builders own every KV pool, so `kv_cache` is never set and the
    pools stay on the device through sleep; only the offloaded weights move. ATOM recaptures once
    `kv_cache` is back -- for V4.1, never -- and the first decode after a wake replayed a released
    graph (KeyError (None, (64, 0)) in `region_graph.replay`)."""
    runner = runner_cls(0, None)
    _with_model(runner)
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "1")
    runner.enforce_eager = False

    for n in (1, 2):
        runner._release_weights()
        runner._recapture_cudagraphs_if_needed()  # the weights are still on the host
        assert getattr(runner, "captures", 0) == n - 1
        runner._resume_weights()
        runner._recapture_cudagraphs_if_needed()
        assert runner.captures == n and not runner._graphs_released_for_sleep


def test_a_released_shared_pool_still_waits_for_atom(runner_cls, monkeypatch):
    """A pool ATOM freed comes back with `kv_cache`; recapturing before that would record the
    freed one."""
    runner = runner_cls(0, None)
    _with_model(runner)
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "1")
    runner.enforce_eager = False
    runner._release_weights()
    runner._kv_cache_num_blocks = 7  # what `_release_kv_cache` leaves for the wake

    runner._resume_weights()
    runner._recapture_cudagraphs_if_needed()
    assert getattr(runner, "captures", 0) == 0

    runner.kv_cache, runner._kv_cache_num_blocks = torch.zeros(1), None
    runner._recapture_cudagraphs_if_needed()
    assert runner.captures == 1


def test_pools_atom_released_and_rebuilt_itself_leave_the_recapture_to_atom(runner_cls):
    """An ATOM that frees DeepSeek-V4.1's own pools at sleep and rebuilds them at wake recaptures
    on its own path; that `kv_cache` stays unset must not read as pools that stayed."""
    runner = runner_cls(0, None)
    _with_model(runner)
    runner.enforce_eager = False
    runner._release_weights()
    runner._kv_cache_num_blocks = 7  # `_release_kv_cache` freed the pools
    runner._resume_weights()
    runner._kv_cache_num_blocks = None  # and the KV wake rebuilt them
    runner._graphs_released_for_sleep = True

    runner._recapture_cudagraphs_if_needed()

    assert runner.asked_atom_to_recapture and getattr(runner, "captures", 0) == 0


def test_pools_atom_keeps_through_sleep_leave_the_recapture_to_atom(runner_cls):
    """`Config.sleep_keeps_kv_cache` keeps DeepSeek-V4.1's pools through sleep and leaves no
    `_kv_cache_num_blocks`; a recapture at the weights wake would come before the sync has
    allocated the weights (`allocate_weights_on_sync`), so it allocated them all there.
    """
    runner = runner_cls(0, None)
    _with_model(runner)
    runner.config = types.SimpleNamespace(sleep_keeps_kv_cache=True)
    runner.enforce_eager = False
    runner._release_weights()
    runner._resume_weights()
    runner._graphs_released_for_sleep = True

    runner._recapture_cudagraphs_if_needed()

    assert runner.asked_atom_to_recapture and getattr(runner, "captures", 0) == 0


def test_an_eager_runner_captures_nothing(runner_cls, monkeypatch):
    runner = runner_cls(0, None)
    _with_model(runner)
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", "1")
    runner.enforce_eager = True
    runner._release_weights()
    runner._resume_weights()

    runner._recapture_cudagraphs_if_needed()

    assert getattr(runner, "captures", 0) == 0


def _scoring(monkeypatch, temperatures):
    """ATOM's runner module with a `gather_token_logprobs` that records the logits it scores."""
    seen = []
    mr = types.ModuleType("atom.model_engine.model_runner")
    mr.gather_token_logprobs = (
        lambda logits, ids, batch, metadata=None, **kw: seen.append(logits) or logits
    )
    monkeypatch.setitem(sys.modules, "atom.model_engine.model_runner", mr)
    buffer = types.SimpleNamespace(gpu=torch.tensor(temperatures))
    return mr, seen, buffer


def test_rollout_log_probs_are_those_of_the_sampling_temperature(
    runner_cls, monkeypatch
):
    """The trainer scores old log-probs at the sampling temperature (logits / T, as verl does), and
    ATOM scored the sampled token on the raw logits. At T = 0.8 their ratio, p_0.8 / p_1, became the
    rollout-correction weight of every token -- down to 0.0017, below 1 for 1.4% of them -- where
    the behaviour policy was p_0.8 all along."""
    mr, seen, buffer = _scoring(monkeypatch, [0.8, 1.0, 1e-10])
    runner = runner_cls(0, None)
    runner.forward_vars = {"temperatures": buffer}
    # As ATOM's LM head lays them: [tokens, vocab shards, shard size].
    logits = torch.randn(3, 2, 5)

    mr.gather_token_logprobs(logits, torch.zeros(3, 1), None)

    want = torch.stack(
        [logits[0] / torch.tensor(0.8), logits[1], logits[2]]
    )  # greedy rows keep theirs
    assert torch.equal(seen[-1], want)


def test_speculative_rows_are_left_to_atom(runner_cls, monkeypatch):
    mr, seen, buffer = _scoring(monkeypatch, [0.8])
    runner = runner_cls(0, None)
    runner.forward_vars = {"temperatures": buffer}
    logits = torch.randn(1, 5)

    mr.gather_token_logprobs(logits, torch.zeros(1, 1), None, object())

    assert seen[-1] is logits


def test_a_wake_passes_atoms_replacement_of_live_graphs_on(runner_cls):
    """ATOM's wake calls the hook with the keyword on every wake."""
    runner = runner_cls(0, None, True)
    runner._recapture_cudagraphs_if_needed(replace_live_graphs=True)
    assert runner.replaced_live_graphs is True


@pytest.mark.parametrize("keeps", [False, True])
def test_weights_kept_on_the_host_may_always_be_released(
    runner_cls, monkeypatch, keeps
):
    monkeypatch.setenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", str(int(keeps)))
    runner = runner_cls(0, "model")
    assert runner.restores_released_weights is keeps


def test_by_default_sleep_is_atoms(runner_cls, monkeypatch):
    monkeypatch.delenv("ATOMRL_ATOM_SLEEP_KEEPS_WEIGHTS", raising=False)
    runner = runner_cls(0, None)
    _with_model(runner)

    runner._release_weights()
    runner._resume_weights()

    assert runner.discarded and runner.resumed_by_atom


def test_a_runner_without_a_kv_pool_clears_without_raising(runner_cls):
    runner = runner_cls(0, None, False)

    assert runner.clear_kv_cache() is True
    assert runner.kv_cache is None


def test_a_runner_with_a_pool_still_zeroes_it(runner_cls):
    runner = runner_cls(0, None, True)

    assert runner.clear_kv_cache() is True and runner.cleared


def test_the_factory_answers_for_the_runner_it_builds(runner_cls):
    """ATOM keeps V4.1 off its "mono" decode only for a runner class that takes
    weight updates, and asks the class, not an instance."""
    assert hasattr(runner_cls, "update_weights")
    assert not hasattr(runner_cls, "no_such_capability")


def _release_like(n, k, rows, generator):
    codes = (
        (torch.randn(n, k, generator=generator) * 60)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .float()
    )
    exps = torch.randint(-12, 2, (n // rows, k // 32), generator=generator).float()
    return codes * torch.exp2(exps).repeat_interleave(rows, 0).repeat_interleave(32, 1)


@pytest.mark.parametrize("rows", [32, 1])
def test_a_dequantized_release_weight_requantizes_to_the_same_values(rows):
    w = _release_like(64, 96, rows, torch.Generator().manual_seed(0))

    q, scale = m.quantize_native_group(w, rows, torch.float8_e4m3fn)

    assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (64 // rows, 96 // 32)
    back = q.float() * scale.float().repeat_interleave(rows, 0).repeat_interleave(32, 1)
    assert torch.equal(back, w)


def _dequantize(q, scale, rows):
    return q.float() * scale.float().repeat_interleave(rows, 0).repeat_interleave(32, 1)


def test_an_update_far_below_an_fp8_step_reaches_the_rollout_in_expectation():
    """A training step moves a weight ~1e3 times less than an FP8 step, and a released
    weight starts on the grid: rounded to nearest, every sync wrote the released value.
    """
    torch.manual_seed(3)
    w = _release_like(64, 96, 32, torch.Generator().manual_seed(3))
    moved = w + 1e-3 * w.abs()

    shift = torch.stack(
        [
            _dequantize(*m.quantize_native_group(moved, 32, torch.float8_e4m3fn), 32)
            - w
            for _ in range(200)
        ]
    ).mean(0)

    want = (moved - w).sum()
    assert abs(shift.sum() - want) < 0.1 * want


def test_stochastic_rounding_is_unbiased_and_keeps_representable_values():
    g = torch.Generator().manual_seed(4)
    x = (torch.rand(512, generator=g) * 2 - 1) * 400
    nearest = x.to(torch.float8_e4m3fn).float()

    mean = torch.stack(
        [m.round_stochastically(x, torch.float8_e4m3fn, g).float() for _ in range(1000)]
    ).mean(0)

    assert (mean - x).abs().mean() < 0.1 * (nearest - x).abs().mean()
    assert torch.equal(
        m.round_stochastically(nearest, torch.float8_e4m3fn, g).float(), nearest
    )


def test_scales_round_up_to_a_power_of_two():
    w = torch.full((32, 32), 448.0 * 3)  # amax / 448 = 3 -> 4

    _, scale = m.quantize_native_group(w, 32, torch.float8_e4m3fn)

    assert scale.float().item() == 4.0


def _native_linear(n, k, rows):
    module = torch.nn.Module()
    module.native_a8_group_rows = rows
    module.weight = torch.nn.Parameter(
        torch.zeros(n, k, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    module.weight_scale = torch.nn.Parameter(
        torch.zeros(n // rows, k // 32, dtype=torch.float8_e8m0fnu), requires_grad=False
    )
    return module


def test_a_native_group_weight_is_written_with_its_scale_from_this_ranks_shard(
    runner_cls,
):
    full = _release_like(128, 64, 32, torch.Generator().manual_seed(1))
    runner = runner_cls(1, None, world_size=2)
    module = _native_linear(64, 64, 32)

    wrote = runner._requantize_fp8_weight(module, "weight", module.weight, full)

    back = module.weight.float() * module.weight_scale.float().repeat_interleave(
        32, 0
    ).repeat_interleave(32, 1)
    assert torch.equal(back, full[64:])
    assert (
        wrote is True
    )  # ATOM main counts the weight and its scale as written only then
    assert runner.post_processed == [module] and runner.requantized == []


def test_a_shard_padded_past_an_even_split_is_laid_out_by_the_modules_loader(
    runner_cls,
):
    full = _release_like(64, 128, 32, torch.Generator().manual_seed(2))
    runner = runner_cls(1, None, world_size=2)
    module = _native_linear(
        64, 96, 32
    )  # 64 columns a rank, padded to 96 as ATOM's K step does

    def loader(
        param, loaded
    ):  # a row-parallel loader: this rank's columns in front, zeros behind
        part = loaded.shape[1] // 2
        param.data[:, :part].copy_(loaded[:, part:])

    module.weight_loader = loader
    wrote = runner._requantize_fp8_weight(module, "weight", module.weight, full)

    back = module.weight.float() * module.weight_scale.float().repeat_interleave(
        32, 0
    ).repeat_interleave(32, 1)
    assert wrote is True
    assert torch.equal(back[:, :64], full[:, 64:]) and not back[:, 64:].any()


def test_atom_main_lets_a_sync_through_a_native_group_fp8_linear(runner_cls):
    runner = runner_cls(0, None)
    module = _native_linear(64, 64, 32)

    assert runner._requantized_on_sync(module, "weight", module.weight)
    assert runner._requantized_on_sync(module, "weight_scale", module.weight_scale)


def test_other_layouts_stay_with_atom(runner_cls):
    runner = runner_cls(0, None)
    module = torch.nn.Module()

    runner._requantize_fp8_weight(module, "weight", None, None)

    assert runner.requantized == ["weight"]
    packed = _native_linear(64, 64, 32)  # W4A8: the same attribute on packed FP4 bytes
    packed.weight = torch.nn.Parameter(
        torch.zeros(64, 32, dtype=torch.uint8), requires_grad=False
    )
    assert not runner._requantized_on_sync(packed, "weight", packed.weight)
    runner._requantize_fp8_weight(packed, "weight", packed.weight, None)
    assert runner.requantized == ["weight", "weight"]


def test_a_weight_that_does_not_shard_is_an_error():
    with pytest.raises(ValueError, match="does not shard"):
        m.rank_shard(torch.zeros(10, 4), (3, 4), 0, 2)
