# SPDX-License-Identifier: MIT
"""GPU regressions for the guarded KDA Conv1D update fast path."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.mamba_ops import causal_conv1d as conv
from atom.model_ops.mamba_ops import kda_conv1d_optimized as fast


def _same_bytes(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


@pytest.fixture
def run_update(monkeypatch):
    """Observe dispatch while forwarding unchanged to the real GPU kernels."""
    launches = []
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", False)
    monkeypatch.setattr(conv, "_KDA_CONV1D_FAST_SILU_ENABLED", False)

    class RecordingKernel:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def run(*args, **kwargs):
                name = self.name
                if name == "gluon_decode" and kwargs["USE_HISTORY_TDM"]:
                    name = "gluon_decode_history_tdm"
                launches.append((name, kwargs))
                return launch(*args, **kwargs)

            return run

    monkeypatch.setattr(
        conv,
        "_causal_conv1d_update_kernel",
        RecordingKernel("generic", conv._causal_conv1d_update_kernel),
    )
    monkeypatch.setattr(
        fast,
        "kda_conv1d_reuse_kernel",
        RecordingKernel("fast", fast.kda_conv1d_reuse_kernel),
    )
    resolve_gluon = conv._get_kda_conv1d_gluon_kernel

    def recording_gluon(device, speculative):
        kernel = resolve_gluon(device, speculative)
        if kernel is None:
            return None
        return RecordingKernel("gluon_tdm" if speculative else "gluon_decode", kernel)

    monkeypatch.setattr(conv, "_get_kda_conv1d_gluon_kernel", recording_gluon)

    def run(call, enabled, expected):
        monkeypatch.setattr(conv, "_KDA_CONV1D_FASTPATH_ENABLED", enabled)
        launches.clear()
        result = conv.causal_conv1d_update(**call)
        assert len(launches) == 1
        selected, options = launches[0]
        assert selected == expected
        if selected == "generic":
            assert options["BLOCK_N"] == 256
            assert "num_warps" not in options
            assert "enable_fp_fusion" not in options
        if selected == "gluon_tdm":
            write_indices = call["conv_state_indices"]
            read_indices = call.get("conv_state_indices_in")
            same_view = (
                read_indices is None
                or read_indices.data_ptr() == write_indices.data_ptr()
            )
            assert options["SAME_STATE_INDICES"] == same_view
            assert options["BLOCK_N"] == 256
            assert options["FAST_SILU"] == (
                conv._KDA_CONV1D_FAST_SILU_ENABLED and conv._has_gluon_fast_dividef()
            )
        else:
            assert "FAST_SILU" not in options
        return result

    return run


def _case(spec=False, lengths=None, alias="inplace", width=4, window=5):
    """The last request is padding; every pool also has unused slots/tail."""
    torch.manual_seed(37)
    lengths = lengths if lengths is not None else [window if spec else 1] * 7
    batch, dim = len(lengths), 4608
    slots = 2 * batch + 3
    state_len = width - 1 + (window - 1 if spec else 0)
    state = torch.randn(
        slots, state_len + 2, dim, device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)
    fused = torch.randn(sum(lengths), 6284, device="cuda", dtype=torch.bfloat16)
    reads = list(reversed(range(batch - 1)))
    writes = reads.copy()
    if alias != "inplace":
        writes = list(range(batch, 2 * batch - 1))
        if alias == "shared_read":
            reads = [0] * (batch - 1)
    reads.append(-1)
    writes.append(-1)

    def indices(values):
        if not spec:
            return torch.tensor(values, dtype=torch.int32, device="cuda")
        # Production speculative metadata passes a strided first-column view.
        table = torch.zeros(batch, window, dtype=torch.int32, device="cuda")
        table[:, 0] = torch.tensor(values, dtype=torch.int32, device="cuda")
        return table[:, 0]

    call = {
        "x": fused[:, :dim],
        "conv_state": state,
        "weight": torch.randn(dim, width, device="cuda", dtype=torch.float32) * 0.5,
        "k_dim_size": 1536,
        "v_dim_size": 1536,
        "activation": "silu",
        "conv_state_indices": indices(writes),
        "conv_state_indices_in": indices(reads),
    }
    if spec:
        starts = [0]
        for length in lengths:
            starts.append(starts[-1] + length)
        call.update(
            query_start_loc=torch.tensor(starts, dtype=torch.int32, device="cuda"),
            max_query_len=window,
            num_accepted_tokens=(
                torch.arange(batch, dtype=torch.int32, device="cuda") % window + 1
            ),
        )
    live = torch.tensor(
        [i < batch - 1 for i, length in enumerate(lengths) for _ in range(length)],
        dtype=torch.bool,
        device="cuda",
    )
    return call, live, lengths, writes


def _compare(run_update, case, expected="fast", steps=1, compare_output=_same_bytes):
    call, live, lengths, writes = case
    original = call["conv_state"]
    reference = dict(call, conv_state=original.clone())
    actual = dict(call, conv_state=original.clone())
    written = {slot for slot, length in zip(writes, lengths) if slot >= 0 and length}
    untouched = [slot for slot in range(original.shape[0]) if slot not in written]
    for step in range(steps):
        if step:
            call["x"].normal_()
            if "num_accepted_tokens" in call:
                accepted = call["num_accepted_tokens"]
                accepted.copy_(accepted % call["max_query_len"] + 1)
        ref_outputs = run_update(reference, False, "generic")
        outputs = run_update(actual, True, expected)
        for output, ref_output in zip(outputs, ref_outputs):
            # Padding rows are torch.empty allocations and have no defined value.
            compare_output(output[live], ref_output[live])
        _same_bytes(actual["conv_state"], reference["conv_state"])
        _same_bytes(actual["conv_state"][untouched], original[untouched])
        for slot, length in zip(writes, lengths):
            if slot < 0 or length == 0:
                continue
            prefix = call["weight"].shape[1] - 1
            if "num_accepted_tokens" in call:
                prefix += length - 1
            _same_bytes(
                actual["conv_state"][slot, :, prefix:], original[slot, :, prefix:]
            )


@pytest.mark.parametrize(
    "spec,lengths,alias",
    [
        (False, [1, 1], "inplace"),
        (False, None, "inplace"),
        (False, None, "fork"),
        (True, None, "inplace"),
        (True, [0, 1, 2, 3, 4, 5, 5], "inplace"),
        (True, [5, 4, 3, 2, 1, 0, 5], "fork"),
        (True, None, "shared_read"),
        (True, [0] * 7, "inplace"),
    ],
    ids=[
        "decode_single",
        "decode",
        "decode_fork",
        "spec_all_acceptance_offsets",
        "spec_ragged",
        "spec_fork",
        "spec_shared_read",
        "spec_empty",
    ],
)
def test_fastpath_matches_generic(run_update, spec, lengths, alias):
    case = _case(spec, lengths, alias)
    if alias == "inplace":
        # Exercise the wrapper's default read-side indices as well.
        case[0]["conv_state_indices_in"] = None
    _compare(run_update, case, steps=3)


@pytest.mark.parametrize(
    "guard",
    [
        "bias",
        "activation",
        "width",
        "float32",
        "input_cast",
        "weight_dtype",
        "state_layout",
        "input_layout",
        "spec_window",
        "varlen_without_accepted",
        "apc",
    ],
)
def test_unsupported_modes_keep_generic_dispatch(run_update, guard):
    spec = guard in ("spec_window", "varlen_without_accepted")
    case = _case(
        spec,
        width=3 if guard == "width" else 4,
        window=4 if guard == "spec_window" else 5,
    )
    call = case[0]
    if guard == "bias":
        call["bias"] = torch.randn(4608, device="cuda", dtype=torch.float32)
    elif guard == "activation":
        call["activation"] = None
    elif guard == "float32":
        call["x"] = call["x"].float()
        call["conv_state"] = call["conv_state"].float()
    elif guard == "input_cast":
        call["x"] = call["x"].float()
    elif guard == "weight_dtype":
        call["weight"] = call["weight"].to(torch.bfloat16)
    elif guard == "state_layout":
        call["conv_state"] = call["conv_state"].contiguous()
    elif guard == "input_layout":
        call["x"] = call["x"].T.contiguous().T
    elif guard == "varlen_without_accepted":
        del call["num_accepted_tokens"]
    elif guard == "apc":
        for name in ("conv_state_indices", "conv_state_indices_in"):
            call[name] = call[name][:, None]
        batch = len(case[2])
        call["initial_state_idx"] = torch.zeros(batch, dtype=torch.int32, device="cuda")
        call["block_idx_last_scheduled_token"] = torch.zeros_like(
            call["initial_state_idx"]
        )
    _compare(run_update, case, expected="generic")


@pytest.mark.parametrize(
    "spec,batch,alias,ragged,expected",
    [
        (False, 32, "inplace", False, "gluon_decode"),
        (False, 128, "fork", False, "gluon_decode"),
        (False, 255, "inplace", False, "gluon_decode"),
        (False, 256, "shared_read", False, "gluon_decode_history_tdm"),
        (False, 257, "fork", False, "gluon_decode_history_tdm"),
        (False, 512, "inplace", False, "gluon_decode_history_tdm"),
        (True, 1, "inplace", False, "gluon_tdm"),
        (True, 7, "fork", True, "gluon_tdm"),
        (True, 31, "shared_read", True, "gluon_tdm"),
        (True, 32, "inplace", True, "gluon_tdm"),
        (True, 128, "inplace", False, "gluon_tdm"),
        (True, 128, "fork", True, "gluon_tdm"),
        (True, 128, "shared_read", True, "gluon_tdm"),
        (True, 129, "fork", True, "gluon_tdm"),
    ],
)
def test_gluon_opt_in_matches_generic(
    monkeypatch, run_update, spec, batch, alias, ragged, expected
):
    device = torch.device("cuda", torch.cuda.current_device())
    if conv._get_kda_conv1d_gluon_kernel(device, spec) is None:
        pytest.skip("requires gfx1250 and the CDNA5 Gluon descriptor APIs")
    if expected == "gluon_decode_history_tdm" and not conv._has_gluon_tdm():
        pytest.skip("requires CDNA5 TDM")
    lengths = [i % 6 for i in range(batch)] if ragged else [5 if spec else 1] * batch
    case = _case(spec, lengths, alias)
    if spec:
        # Equal addresses in distinct view objects qualify for reuse. Different
        # columns in the same allocation have different first-element addresses.
        call = case[0]
        table = torch.empty((batch, 5), device="cuda", dtype=torch.int32)
        table[:, 0].copy_(call["conv_state_indices"])
        read_column = 0 if alias == "inplace" else 1
        table[:, read_column].copy_(call["conv_state_indices_in"])
        call["conv_state_indices"] = table[:, 0]
        call["conv_state_indices_in"] = table[:, read_column]
    # Keep the production row stride but shift the base by eight bytes.
    fused = torch.randn(sum(lengths), 6284, device="cuda", dtype=torch.bfloat16)
    case[0]["x"] = fused[:, 4:4612]
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", True)
    if not spec:
        # The fast SiLU opt-in only applies to speculative verification.
        monkeypatch.setattr(conv, "_KDA_CONV1D_FAST_SILU_ENABLED", True)
    _compare(run_update, case, expected=expected, steps=3)


def test_gluon_fast_silu_matches_speculative_outputs(monkeypatch, run_update):
    device = torch.device("cuda", torch.cuda.current_device())
    if conv._get_kda_conv1d_gluon_kernel(device, True) is None:
        pytest.skip("requires gfx1250 and the CDNA5 Gluon descriptor APIs")
    if not conv._has_gluon_fast_dividef():
        pytest.skip("requires Gluon fast_dividef")
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", True)
    monkeypatch.setattr(conv, "_KDA_CONV1D_FAST_SILU_ENABLED", True)

    def compare_output(actual, expected):
        assert actual.dtype == expected.dtype == torch.bfloat16
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()

        # Order finite BF16 bit patterns, mapping both signs of zero to zero.
        def rank(values):
            bits = values.contiguous().view(torch.int16).to(torch.int32)
            return torch.where(bits < 0, -32768 - bits, bits)

        assert ((rank(actual) - rank(expected)).abs() <= 1).all()

    case = _case(True, [5] * 128)
    _compare(run_update, case, "gluon_tdm", steps=3, compare_output=compare_output)


def test_separate_history_pool_uses_generic(monkeypatch, run_update):
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", True)
    batch = 128
    call, live, _, _ = _case(True, [5] * batch, alias="fork")
    destination = call["conv_state"]
    # All live read slots are below batch; all writes are at or above batch.
    # The source is also narrower and has a different physical layout.
    source = torch.randn(batch, 4608, 7, device="cuda", dtype=destination.dtype)
    original_source = source.clone()
    reference = destination.clone()
    reference[:batch, :, :7].copy_(source)
    ref_outputs = run_update(dict(call, conv_state=reference), False, "generic")
    reference[:batch].copy_(destination[:batch])

    outputs = run_update(dict(call, conv_state_in=source), True, "generic")
    for output, ref_output in zip(outputs, ref_outputs):
        _same_bytes(output[live], ref_output[live])
    _same_bytes(destination, reference)
    _same_bytes(source, original_source)


def test_gluon_spec_without_gluon_opt_in_keeps_reuse(run_update):
    _compare(run_update, _case(spec=True), expected="fast")


def test_gluon_decode_without_tdm_uses_buffer(monkeypatch, run_update):
    device = torch.device("cuda", torch.cuda.current_device())
    if conv._get_kda_conv1d_gluon_kernel(device, False) is None:
        pytest.skip("requires gfx1250 and the CDNA5 buffer API")
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", True)
    monkeypatch.setattr(conv, "_has_gluon_tdm", lambda: False)
    _compare(run_update, _case(lengths=[1] * 256), expected="gluon_decode")


@pytest.mark.parametrize("spec", [False, True])
def test_gluon_unavailable_keeps_reuse(monkeypatch, run_update, spec):
    monkeypatch.setattr(conv, "_KDA_CONV1D_GLUON_ENABLED", True)
    monkeypatch.setattr(conv, "_get_kda_conv1d_gluon_kernel", lambda *_: None)
    _compare(run_update, _case(spec, [5 if spec else 1] * 128), expected="fast")
