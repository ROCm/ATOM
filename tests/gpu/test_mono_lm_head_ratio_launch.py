# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared mono LM head's ratio verify launch (``MonoLmHead.launch_ratio``)
against ``ratio_verify`` over the logits that launch's dot left in every
rank's LG: the same ids and spec status bit for bit, alike on every rank,
the launch count advanced by one, the reference moved by the Philox step
where a request samples.

Every TP above one hands a token's stored q's logits over its ranks on
hand-over hosts (``ratio_q_logits``, ``ratio.launch_ctas``); the widths here
take each form a deployment's plan has: hosts below the slot CTAs, hosts on
the slot CTAs ahead of their renorms, and two tokens a host. Each width
unfiltered and within a per-request top-p whose flat rows leave slots
pending (their floor counted in the launch). At six tokens TP8 runs
the single-round dense pass with and without top-p. At 96 tokens the two
launches exercise opposite logits copies with mixed dense and sparse q.
TP2 and TP4 exercise the sparse chain only.

V4.1-Flash's head shape (the test fixtures' config) and its DSpark drafter's
block rule, the head's builds V4.1's plan names (``StepPlan.lm_head_keys``,
``lm_head_ratio_keys``). The ranks run as processes, each on its own GPU,
one TP group's: the launch's hand-offs between ranks are the real ones
(``multi_gpu``)."""

import multiprocessing as mp
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from spec_lossless_reference import draft_q, top_of

from atom.config import get_hf_config
from atom.model_ops.spec_sampling.draft.race_sample import RaceStore
from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.verify import race_verify as standalone
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    queue_parts,
    queued_count_word,
)
from atom.model_ops.spec_sampling.verify.race_plan import race_unsupported_reason
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    RatioVerifySpec,
    ratio_verify,
    ratio_verify_scratch,
)
from atom.model_ops.spec_sampling.verify.verify_step import VerifyStep
from atom.model_ops.verify_ids import IdVerifiers
from atom.models.deepseek_v41.mono.build_plan import head_policy
from atom.mono.device import target
from atom.mono.lm_head import ratio as head_ratio
from atom.mono.lm_head import serves
from atom.mono.lm_head.head import MonoLmHead
from atom.mono.lm_head.ratio_plan import (
    RaceMode,
    RatioVerifyBuild,
    plain_layout,
)
from atom.sampling_params import SAMPLER_EPS
from gpu.race_oracle import OracleRace, OracleRaceWork, oracle_race_warmup

FLASH_CONFIG_DIR = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"
#: Each TP's request counts (``launch_ctas`` at V4.1-Flash's vocab): TP2's 5
#: requests two tokens a host on the slot CTAs, its 8 and TP4's 8 hosts
#: below and on the slot CTAs. All three exercise two tokens per host
#: at 16 requests. TP2 and TP4 also exercise the 60-token stats budget.
BATCH_SIZES_BY_TP = {2: (5, 8, 10, 16), 4: (8, 10, 16), 8: (1, 8, 16)}
#: Capacity for test inputs. The deployed TP8 policy also serves larger batches.
MAX_BATCH_SIZE = 16
FILTERS = ("none", "top_p")
#: V4.1's DSpark drafter's (``DeepseekV41DSpark.lossless_block_verify``).
BLOCK_VERIFY = True
#: A request's temperature and top-p by its index mod 3 (temperature 0:
#: greedy; top-p 1.0: off).
TEMPERATURES = (1.0, 0.0, 0.7)
TOP_PS = (0.95, 1.0, 0.9)
#: The head weight's first half of K peaked, its second flat: a hidden row
#: over the first half has peaked logits, over the second flat ones.
PEAKED_STD, FLAT_STD = 2.5, 0.05
Q_NOISE = 0.5
ANCHOR_ID = 1
FIRST_STEP = 7001
#: The reference at the Philox steps past the launch's, one of which must
#: differ from it where a request samples (the check is not vacuous).
CONTROL_STEPS = 4
#: Seconds the ranks have, every build of the head gated at its bind.
DEADLINE_S = 1200


def _row_kinds(batch_size: int, num_tokens_per_req: int) -> list[str]:
    """Each token's hidden row: peaked, but the bonus row of two requests in
    three flat (zero in one in five of them) and the second draft row of one
    request in seven flat."""
    kinds = []
    for req_idx in range(batch_size):
        for slot in range(num_tokens_per_req):
            kind = "peaked"
            if slot == num_tokens_per_req - 1 and req_idx % 3 != 2:
                kind = "zero" if req_idx % 5 == 4 else "flat"
            elif slot == 1 and req_idx % 7 == 0:
                kind = "flat"
            kinds.append(kind)
    return kinds


def _hidden_rows(kinds: list[str], hidden_size: int, gen) -> torch.Tensor:
    """A row a kind: peaked nonzero over the first half of K, flat over the
    second, zero nowhere."""
    half = hidden_size // 2
    rows = torch.zeros(len(kinds), hidden_size)
    for i, kind in enumerate(kinds):
        if kind == "peaked":
            rows[i, :half] = torch.randn(half, generator=gen)
        elif kind == "flat":
            rows[i, half:] = torch.randn(half, generator=gen)
    return rows.bfloat16().cuda()


def _head_weight(vocab_shard_size: int, hidden_size: int, tp_rank: int):
    gen = torch.Generator(device="cuda").manual_seed(1000 + tp_rank)
    weight = torch.randn(vocab_shard_size, hidden_size, generator=gen, device="cuda")
    weight[:, : hidden_size // 2] *= PEAKED_STD / hidden_size**0.5
    weight[:, hidden_size // 2 :] *= FLAT_STD / hidden_size**0.5
    return weight.bfloat16()


def _bound_head(config, tp, input_ids, anchor=False) -> MonoLmHead:
    """Build with the V4.1 head policy. Limit ANCHOR to one request."""
    tp_size = tp.world_size
    num_tokens_per_req = config.dspark_block_size + 1
    weight = _head_weight(
        config.vocab_size // tp_size, config.hidden_size, tp.rank_in_group
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    norm_weight = torch.randn(config.hidden_size, generator=gen, device="cuda")
    norm = ((norm_weight * 0.1 + 1).bfloat16(), config.rms_norm_eps)
    ones = torch.ones(MAX_BATCH_SIZE, device="cuda")
    verifiers = IdVerifiers(
        num_tokens_per_req, torch.device("cuda"), None, lambda: ones, lambda: ones
    )
    armed = (
        race_unsupported_reason(
            tp_size, False, serves.ARCH, config.dspark_block_size, config.vocab_size
        )
        is None
    )
    builds, schedule, reuse_weight = head_policy(
        RatioVerifySpec(BLOCK_VERIFY, True, race_armed=armed),
        num_tokens_per_req,
        config.vocab_size,
        tp_size,
        weight.shape[1],
    )
    if anchor:
        # A single request needs only its own width. Preserve the plan's
        # production build variants, including the standalone Race anchor.
        assert all(rule.race is RaceMode.ANCHOR for rule in builds)
        schedule = schedule._replace(max_num_tokens=num_tokens_per_req)
    head = MonoLmHead(
        weight,
        norm,
        tp_size,
        num_tokens_per_req if anchor else 8 * num_tokens_per_req,
        verifiers,
        lambda: input_ids,
        builds,
        reuse_weight=reuse_weight,
        ratio_schedule=schedule,
    )
    head.open_peers(tp.cpu_group, tp.rank_in_group)
    head.prepare(tp.cpu_group)
    return head


def _gather(tensor, tp) -> torch.Tensor:
    """(tp_size, *tensor.shape): every rank's ``tensor``."""
    out = torch.empty(tp.world_size, *tensor.shape, dtype=tensor.dtype, device="cuda")
    dist.all_gather_into_tensor(out, tensor.contiguous(), group=tp.device_group)
    return out


def _full_logits(head, hidden, tp) -> torch.Tensor:
    """(num_tokens, vocab_size) fp32 on the host: the normed rows' logits,
    every rank's shard (the drafter's q is made from them)."""
    norm_weight, eps = head.norm
    x = hidden.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.float()
    shards = _gather(x @ head.weight.float().t(), tp)
    return shards.permute(1, 0, 2).reshape(hidden.shape[0], -1).cpu()


def _step(case, head, hidden, tp, num_q_candidates, race_work) -> VerifyStep:
    """``case``'s (batch size, filters, seed) drafts written into the head's
    input ids and the verify's inputs, alike on every rank."""
    batch_size, filters, seed = case
    num_tokens_per_req = head.verifiers.num_tokens_per_req
    num_spec_steps = num_tokens_per_req - 1
    gen = torch.Generator().manual_seed(seed)
    temperatures = [TEMPERATURES[r % 3] for r in range(batch_size)]
    logits = _full_logits(head, hidden, tp)
    q_logits = torch.cat(
        [
            logits[r * num_tokens_per_req : r * num_tokens_per_req + num_spec_steps]
            / (temperatures[r] or 1.0)
            for r in range(batch_size)
        ]
    )
    q_logits += Q_NOISE * torch.randn(q_logits.shape, generator=gen)
    q = top_of(q_logits, num_q_candidates)
    race = None
    if race_work is not None and batch_size in (1, MAX_BATCH_SIZE):
        # Requests alternate between dense and top-n drafts. Some are greedy.
        base = torch.arange(batch_size, dtype=torch.int32) * num_spec_steps
        base[1::2] = -1
        raced = (base >= 0).repeat_interleave(num_spec_steps)
        maximum = q_logits.amax(1)
        centered = q_logits - maximum[:, None]
        q[raced] = centered[raced].softmax(1)
        temp = torch.tensor([t or 1.0 for t in temperatures]).repeat_interleave(
            num_spec_steps
        )
        shard = q_logits.chunk(tp.world_size, dim=1)[tp.rank_in_group]
        store = RaceStore(
            (shard * temp[:, None]).contiguous().cuda(),
            torch.stack((maximum * temp, centered.logsumexp(1)), dim=1).cuda(),
        )
        race = OracleRace(
            store, base.cuda(), race_work, tp.rank_in_group, tp.world_size
        )
    drafts = torch.multinomial(q, 1, generator=gen).view(-1)
    if race is not None:
        # Race publishes just x and q(x) in the sparse store.
        rows = raced.nonzero().flatten()
        x = drafts[rows]
        prob = q[rows, x]
        q[rows] = 0
        q[rows, x] = prob
    ids = torch.full((batch_size, num_tokens_per_req), ANCHOR_ID, dtype=torch.int32)
    ids[:, 1:] = drafts.view(batch_size, num_spec_steps)
    head.input_ids()[: ids.numel()].copy_(ids.view(-1))
    top_ps = torch.tensor([TOP_PS[r % 3] for r in range(batch_size)], device="cuda")
    ratio = RatioVerifyInputs(
        q_store=draft_q(q.cuda(), drafts.cuda(), num_q_candidates),
        q_row_base=torch.arange(batch_size, dtype=torch.int32, device="cuda")
        * num_spec_steps,
        step=FIRST_STEP + seed,
        noise_stream_ids=torch.tensor(
            [(1 << 40) + (r + 1) * 0x10000001 for r in range(batch_size)],
            dtype=torch.int64,
            device="cuda",
        ),
        temperatures=torch.tensor(temperatures, device="cuda").clamp(min=SAMPLER_EPS),
        top_ks=None,
        top_ps=top_ps if filters == "top_p" else None,
        block=BLOCK_VERIFY,
    )
    return VerifyStep(ratio, race)


def _launch_logits(head, tag: int, num_tokens: int, num_q_candidates: int):
    """The logits the launch at ``tag`` left in this rank's LG (its copy by
    the tag's parity)."""
    shard = head.vocab_shard_size
    offset, nbytes = plain_layout(
        head.max_num_tokens, shard, head.tp_size, num_q_candidates
    )["lg"]
    parity = ((tag & 0x7FFFFFFF) + 1) & 1
    start = offset + parity * (nbytes // 2)
    words = head.peers.plain[start : start + num_tokens * shard * 2]
    return words.view(torch.bfloat16).view(num_tokens, shard).clone()


def _pending_slots(scratch) -> int:
    """The slots the last filtered reference queued (its sync set's counts)."""
    words = scratch.work.sync.words.cpu()
    parts = queue_parts(target.wave_size())
    return sum(
        int(words[s, queued_count_word(k)]) for s in (0, 1) for k in range(parts)
    )


def _host_form(head, inputs, num_tokens: int, num_q_candidates: int) -> tuple:
    """The step's build's hand-over hosts: (tokens a host, hosts below the
    slot CTAs, hosts on them)."""
    batch_size = num_tokens // head.verifiers.num_tokens_per_req
    filters = request_filters(inputs.top_ks, inputs.top_ps, batch_size)
    build = RatioVerifyBuild.of(
        filters,
        head.verifiers.num_tokens_per_req,
        num_q_candidates,
        inputs.block,
        race=head.plan.ratio[num_tokens][0].ratio.race,
    )
    (key,) = (k for k in head.plan.ratio[num_tokens] if k.ratio == build)
    assert key.tp_size > 1, key
    ctas = head_ratio.launch_ctas(key)
    return ctas.num_tokens_per_host, ctas.num_idle_hosts, ctas.num_slot_hosts


def _reference(head, shard_logits, step, ref_scratch, num_tokens: int):
    """``ratio_verify`` of ``inputs`` over ``shard_logits`` -> (ids, spec
    status) on the host."""
    num_tokens_per_req = head.verifiers.num_tokens_per_req
    batch_size = num_tokens // num_tokens_per_req
    out = torch.empty(batch_size, num_tokens_per_req, dtype=torch.int32, device="cuda")
    status = torch.empty(3, batch_size, dtype=torch.int32, device="cuda")
    ratio_verify(
        out,
        status,
        head.verifiers.of(num_tokens).cu,
        head.input_ids()[:num_tokens],
        shard_logits,
        step.ratio._replace(scratch=ref_scratch),
        num_tokens_per_req - 1,
    )
    if step.race is not None:
        verifier = head.verifiers.of(num_tokens)
        step.race.fixup(
            shard_logits.view(num_tokens, 1, -1),
            verifier.target,
            verifier.bonus,
            ref_scratch.work.renorm,
            step.ratio,
            out,
            status,
        )
    torch.cuda.synchronize()
    return out.cpu(), status.cpu()


def _check_case(
    case, head, tp, ref_scratch, num_q_candidates, race_work, anchor_work=None
) -> dict:
    """One launch of ``case`` against the reference -> its verdicts; none
    but ``served`` where the head does not verify its width by the ratio
    (a build refused or not held on some rank: alike on every rank)."""
    batch_size, filters, seed = case
    num_tokens = batch_size * head.verifiers.num_tokens_per_req
    if not head.verifies_ratio(num_tokens):
        return {"case": case, "served": False}
    gen = torch.Generator().manual_seed(seed)
    kinds = _row_kinds(batch_size, head.verifiers.num_tokens_per_req)
    hidden = _hidden_rows(kinds, head.hidden, gen)
    inputs = _step(case, head, hidden, tp, num_q_candidates, race_work)
    if inputs.race is not None and not race_work.verifies:
        oracle_race_warmup(
            race_work,
            inputs.race.store,
            tp.rank_in_group,
            tp.world_size,
            inputs.ratio.block,
            hidden.device,
        )
    torch.cuda.synchronize()
    tp.barrier()
    tag = int(head.verifiers.launches[0])
    launch = inputs
    if anchor_work is not None:
        before = int(anchor_work.peers.launch_counts[0])
        dense = inputs.race
        launch = inputs._replace(
            race=standalone.RaceVerify(
                dense.store,
                dense.row_base,
                anchor_work,
            )
        )
    out = head.launch_ratio(hidden, launch)
    torch.cuda.synchronize()
    if anchor_work is not None:
        assert int(anchor_work.peers.launch_counts[0]) == before + 1
    got = (out.token_ids.cpu(), out.spec_status.cpu())
    launch_logits = _launch_logits(head, tag, num_tokens, num_q_candidates)
    shard_logits = _gather(launch_logits, tp).permute(1, 0, 2).contiguous()
    want = _reference(head, shard_logits, inputs, ref_scratch, num_tokens)
    if inputs.race is not None:
        sparse = _reference(
            head, shard_logits, inputs._replace(race=None), ref_scratch, num_tokens
        )
        # A single request can accept all drafts under either rule. The
        # mixed batch must distinguish dense verification from sparse.
        if batch_size > 1:
            assert not torch.equal(sparse[0], want[0])
        assert torch.equal(sparse[0][1::2], want[0][1::2])
        assert torch.equal(sparse[1][:, 1::2], want[1][:, 1::2])
    pending = _pending_slots(ref_scratch) if filters == "top_p" else 0
    controls = [
        _reference(
            head,
            shard_logits,
            inputs._replace(ratio=inputs.ratio._replace(step=inputs.ratio.step + k)),
            ref_scratch,
            num_tokens,
        )
        for k in range(1, CONTROL_STEPS + 1)
    ]
    return {
        "case": case,
        "served": True,
        "same": all(torch.equal(a, b) for a, b in zip(got, want)),
        "advanced": int(head.verifiers.launches[0]) == tag + 1,
        "moved": any(
            not all(torch.equal(a, b) for a, b in zip(got, control))
            for control in controls
        ),
        "pending": pending,
        "got": [t.tolist() for t in got],
        "hosts": _host_form(head, inputs.ratio, num_tokens, num_q_candidates),
    }


def _rank(tp_rank: int, tp_size: int, init_method: str, results, anchor) -> None:
    """Rank ``tp_rank``'s head, then every case of its TP: its verdicts
    into ``results``."""
    torch.cuda.set_device(tp_rank)
    init_distributed_environment(
        world_size=tp_size, rank=tp_rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp_size, 1)
    try:
        tp = get_tp_group()
        config = get_hf_config(str(FLASH_CONFIG_DIR))
        if anchor:
            config.dspark_block_size = 8
        input_ids = torch.zeros(
            MAX_BATCH_SIZE * (config.dspark_block_size + 1),
            dtype=torch.int32,
            device="cuda",
        )
        head = _bound_head(config, tp, input_ids, anchor)
        num_q_candidates = num_q_candidates_for(config.vocab_size)
        ref_scratch = ratio_verify_scratch(
            MAX_BATCH_SIZE,
            config.dspark_block_size,
            config.vocab_size,
            torch.device("cuda"),
            (tp_size, 1),
        )
        race_work = None
        if any(
            key.ratio.race is not RaceMode.CHAIN
            for keys in head.plan.ratio.values()
            for key in keys
        ):
            race_work = OracleRaceWork(
                input_ids.numel(),
                config.dspark_block_size,
                head.vocab_shard_size,
                input_ids.device,
            )
            race_work.open_peers(tp.cpu_group, tp_rank, tp_size)
        cases = [
            (batch_size, filters, seed)
            for seed, (batch_size, filters) in enumerate(
                (b, f) for b in BATCH_SIZES_BY_TP[tp_size] for f in FILTERS
            )
        ]
        anchor_work = None
        if anchor:
            anchor_work = standalone.RaceVerifyWork(
                9, 8, head.vocab_shard_size, input_ids.device, tp_rank, tp_size
            )
            standalone.race_verify_warmup(anchor_work, BLOCK_VERIFY, False)
            anchor_work.open_peers(tp.cpu_group)
            cases = [case for case in cases if case[0] == 1]
        results[tp_rank] = [
            _check_case(
                case, head, tp, ref_scratch, num_q_candidates, race_work, anchor_work
            )
            for case in cases
        ]
    finally:
        torch.cuda.synchronize()
        get_tp_group().barrier()
        destroy_model_parallel()
        destroy_distributed_environment()


def _run_ranks(tp_size: int, anchor=False) -> list:
    """Every rank's verdicts, a process a rank, each on its own GPU."""
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        results = manager.dict()
        procs = [
            ctx.Process(target=_rank, args=(r, tp_size, init_method, results, anchor))
            for r in range(tp_size)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + DEADLINE_S
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        hung = [p for p in procs if p.is_alive()]
        for p in hung:  # never leave a rank behind for interpreter exit to join
            p.terminate()
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
        assert not hung and all(p.exitcode == 0 for p in procs)
        return [results[r] for r in range(tp_size)]


def _covers_host_forms(tp_size: int, forms: set) -> bool:
    """Whether the cases' hand-over hosts take the forms ``BATCH_SIZES_BY_TP``
    names for ``tp_size``: (tokens a host, hosts below the slot CTAs, hosts
    on them) a case."""
    below = any(form[1] for form in forms)
    on_slots = any(form[2] for form in forms)
    if tp_size == 2:
        return below and on_slots and any(form[0] == 2 for form in forms)
    if tp_size == 4:
        return below and on_slots
    return below


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(n, marks=pytest.mark.multi_gpu(n))
        for n in sorted(BATCH_SIZES_BY_TP)
    ],
)
def test_the_ratio_launch_verifies_as_the_reference_over_its_own_logits(tp_size):
    """Every case's width verified by the mono LM head's ratio launch (its
    builds held on every rank, ``verifies_ratio``), none left to the
    original verify."""
    by_rank = _run_ranks(tp_size)
    forms = set()
    for verdicts in zip(*by_rank):
        first = verdicts[0]
        case = first["case"]
        for verdict in verdicts:
            assert verdict["served"], case
            assert verdict["same"] and verdict["advanced"], case
            assert verdict["got"] == first["got"], case
        assert first["moved"], case
        assert first["pending"] > 0 or case[1] != "top_p", case
        forms.add(first["hosts"])
    assert _covers_host_forms(tp_size, forms), forms


@pytest.mark.arch("gfx950")
@pytest.mark.multi_gpu(8)
def test_anchor_and_standalone_after_eight_drafts():
    ranks = _run_ranks(8, anchor=True)
    for verdicts in ranks:
        assert len(verdicts) == len(FILTERS)
        for result in verdicts:
            assert result["served"] and result["same"] and result["advanced"]
    assert all(rank == ranks[0] for rank in ranks)
