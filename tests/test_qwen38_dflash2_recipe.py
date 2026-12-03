# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import ast
import json
import os
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "Qwen3.8-DFlash2.md"


def _text() -> str:
    return RECIPE.read_text(encoding="utf-8")


def _fenced_bash_after(heading: str) -> str:
    tail = _text().split(heading, 1)[1]
    match = re.search(r"```bash\n(.*?)\n```", tail, re.DOTALL)
    assert match
    return match.group(1)


def _logical_command(block: str, prefix: str) -> list[str]:
    lines = block.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
    command = []
    for line in lines[start:]:
        command.append(line.rstrip().removesuffix("\\").strip())
        if not line.rstrip().endswith("\\"):
            break
    return shlex.split(" ".join(command))


def _command_after(heading: str, prefix: str) -> list[str]:
    return _logical_command(_fenced_bash_after(heading), prefix)


def _command_flags(command: list[str], start: int) -> set[str]:
    return {token for token in command[start:] if token.startswith("-")}


def _option_value(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


def _expand_recipe_vars(tokens: list[str]) -> list[str]:
    replacements = {
        "${TARGET_MODEL}": "Qwen/Qwen3.8-27B",
        "${DRAFT_MODEL}": "incoai/Qwen3.8-27B-DFlash2",
        "${NUM_SPECULATIVE_TOKENS}": "3",
        "${API_PORT}": "8000",
        "${ENGINE_PORT}": "8006",
    }
    return [replacements.get(token, token) for token in tokens]


def _declared_options(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    options = set()
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        function = call.func
        if not (
            isinstance(function, ast.Attribute) and function.attr == "add_argument"
        ):
            continue
        for arg in call.args:
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("-")
            ):
                options.add(arg.value)
    return options


def test_recipe_owns_dependency_and_runtime_width_contracts():
    text = _text()

    assert "https://github.com/ROCm/aiter/pull/9110" in text
    assert "https://github.com/ROCm/aiter/pull/9114" in text
    assert "1c309f74613b2f3ec7dc1ec228c160f9b2a3ed29" in text
    assert "e56f21936580d9163a1144486626a58da4e80026" in text
    assert "dflash_config.block_size - 1" in text
    assert re.search(r"1\s*(?:through|\.\.)\s*`?dflash_config\.block_size - 1", text)
    assert "NUM_SPECULATIVE_TOKENS=3" in text
    assert "NUM_SPECULATIVE_TOKENS=7" not in text


def test_recipe_has_native_and_plugin_launch_contracts():
    text = _text()

    assert "python -m atom.entrypoints.openai_server" in text
    assert 'vllm serve "${TARGET_MODEL}"' in text
    assert 'TARGET_MODEL="Qwen/Qwen3.8-27B"' in text
    assert 'DRAFT_MODEL="incoai/Qwen3.8-27B-DFlash2"' in text
    assert "--speculative-config" in text
    assert "atom/plugin/vllm/vllm-version.env" in text


def test_native_recipe_flags_parse_with_current_engine_helpers():
    command = _expand_recipe_vars(
        _command_after("### Native ATOM", "python -m atom.entrypoints.openai_server")
    )
    assert command[:3] == ["python", "-m", "atom.entrypoints.openai_server"]

    declared = _declared_options(ROOT / "atom/model_engine/arg_utils.py")
    declared |= _declared_options(ROOT / "atom/entrypoints/openai/api_server.py")
    assert _command_flags(command, 3) <= declared
    assert _option_value(command, "--model") == "Qwen/Qwen3.8-27B"
    assert _option_value(command, "--draft-model") == "incoai/Qwen3.8-27B-DFlash2"
    assert _option_value(command, "--method") == "dflash"
    assert _option_value(command, "--num-speculative-tokens") == "3"
    assert _option_value(command, "--kv_cache_dtype") == "bf16"
    assert {
        "--method",
        "--draft-model",
        "--num-speculative-tokens",
        "--spec-decode-kv-cache-dtype",
    } <= _command_flags(command, 3)

    target_only = _expand_recipe_vars(
        _command_after(
            "#### Native target-only",
            "python -m atom.entrypoints.openai_server",
        )
    )
    assert _command_flags(target_only, 3) <= declared
    assert not {
        "--method",
        "--draft-model",
        "--num-speculative-tokens",
        "--spec-decode-kv-cache-dtype",
    } & _command_flags(target_only, 3)

    dflash_check = _expand_recipe_vars(
        _command_after(
            "#### Native DFlash2",
            "python -m atom.entrypoints.openai_server",
        )
    )
    assert _command_flags(dflash_check, 3) <= declared
    assert {
        "--method",
        "--draft-model",
        "--num-speculative-tokens",
        "--spec-decode-kv-cache-dtype",
    } <= _command_flags(dflash_check, 3)
    assert _option_value(dflash_check, "--server-port") == "8000"


def test_native_launch_parses_with_runtime_parser_where_supported():
    if os.name == "nt":
        return

    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    command = _expand_recipe_vars(
        _command_after("### Native ATOM", "python -m atom.entrypoints.openai_server")
    )
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parser.add_argument("--host")
    parser.add_argument("--server-port", type=int)
    args = parser.parse_args(command[3:])

    assert args.method == "dflash"
    assert args.draft_model == "incoai/Qwen3.8-27B-DFlash2"
    assert args.num_speculative_tokens == 3


def test_plugin_command_has_required_spec_json_and_pinned_version():
    block = _fenced_bash_after("### vLLM with the ATOM plugin")
    command = _logical_command(block, 'vllm serve "${TARGET_MODEL}"')
    config_line = next(
        line
        for line in block.splitlines()
        if line.startswith("export SPECULATIVE_CONFIG=")
    )
    config = shlex.split(config_line.removeprefix("export "))[0].split("=", 1)[1]
    config = config.replace("${DRAFT_MODEL}", "incoai/Qwen3.8-27B-DFlash2").replace(
        "${NUM_SPECULATIVE_TOKENS}", "3"
    )
    spec = json.loads(config)

    assert spec == {
        "method": "dflash",
        "model": "incoai/Qwen3.8-27B-DFlash2",
        "num_speculative_tokens": 3,
    }
    assert command[command.index("--speculative-config") + 1] == "${SPECULATIVE_CONFIG}"
    assert "--kv-cache-dtype" in command
    assert "--max-model-len" in command
    assert "--limit-mm-per-prompt" not in command
    version_env = (ROOT / "atom/plugin/vllm/vllm-version.env").read_text(
        encoding="utf-8"
    )
    wrapper = (ROOT / "atom/plugin/vllm/models/dflash2.py").read_text(encoding="utf-8")
    assert "VLLM_VERSION=0.31.0" in version_env
    assert "VLLM_COMMIT=db9527a46873454610df6dbedf79a36d6bf1a7f6" in version_env
    assert 'PINNED_VLLM_VERSION = "0.31.0"' in wrapper
    assert "vllm serve --help" in _text()


def test_plugin_commands_have_symmetric_structure_without_parser_claims():
    target = _command_after("#### Plugin target-only", 'vllm serve "${TARGET_MODEL}"')
    dflash = _command_after("#### Plugin DFlash2", 'vllm serve "${TARGET_MODEL}"')

    assert target[:2] == dflash[:2] == ["vllm", "serve"]
    assert "--speculative-config" not in target
    assert "--speculative-config" in dflash
    assert _option_value(dflash, "--speculative-config") == "${SPECULATIVE_CONFIG}"
    assert _option_value(target, "--port") == "${PLUGIN_TARGET_PORT}"
    assert _option_value(dflash, "--port") == "${PLUGIN_DFLASH_PORT}"
    target_flags = _command_flags(target, 2) - {"--port"}
    dflash_flags = _command_flags(dflash, 2) - {"--port", "--speculative-config"}
    assert target_flags == dflash_flags
    for heading in ("#### Plugin target-only", "#### Plugin DFlash2"):
        block = _fenced_bash_after(heading)
        assert "SERVER_PID=$!" in block
        assert 'kill -TERM "${SERVER_PID}"' in block
        assert 'wait "${SERVER_PID}"' in block
        assert "/health" in block


def test_benchmark_command_uses_current_repository_parser_flags():
    command = _command_after(
        "Benchmark either server", "python -m atom.benchmarks.benchmark_serving"
    )
    assert command[:3] == ["python", "-m", "atom.benchmarks.benchmark_serving"]
    declared = _declared_options(ROOT / "atom/benchmarks/benchmark_serving.py")
    assert _command_flags(command, 3) <= declared
    assert _option_value(command, "--dataset-name") == "random"
    assert _option_value(command, "--model") == "${TARGET_MODEL}"
    assert "--seed" not in command


def test_recipe_pins_exported_speculative_metric_sample_names():
    from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

    draft = CounterMetricFamily("atom:mtp_draft_tokens", "draft", value=1)
    accepted = CounterMetricFamily("atom:mtp_accepted_tokens", "accepted", value=1)
    rate = GaugeMetricFamily("atom:mtp_acceptance_rate", "rate", value=1)
    average = GaugeMetricFamily(
        "atom:mtp_average_tokens_per_forward", "average", value=1
    )
    exported = {
        sample.name
        for family in (draft, accepted, rate, average)
        for sample in family.samples
    }
    expected = {
        "atom:mtp_draft_tokens_total",
        "atom:mtp_accepted_tokens_total",
        "atom:mtp_acceptance_rate",
        "atom:mtp_average_tokens_per_forward",
    }

    assert exported == expected
    text = _text()
    for name in expected:
        assert name in text
    assert 'assert "atom:mtp_draft_tokens_total" in dflash_names' in text


def test_aiter_commands_pin_pr_modules_and_exact_default_commands():
    text = _text()
    assert "git fetch origin pull/9114/head" in text
    assert "git checkout --detach 1c309f74613b2f3ec7dc1ec228c160f9b2a3ed29" in text
    assert "aiter.ops.triton.conv.block_local_dynamic_conv1d" in text
    assert "aiter.ops.unified_attention" in text

    conv_test = _command_after(
        "From the checked-out AIter tree",
        "pytest -q op_tests/triton_tests/conv/test_block_local_dynamic_conv1d.py",
    )
    assert conv_test == [
        "pytest",
        "-q",
        "op_tests/triton_tests/conv/test_block_local_dynamic_conv1d.py",
    ]
    attention_test = next(
        _logical_command(block, "pytest -q op_tests/triton_tests/attention/")
        for block in re.findall(r"```bash\n(.*?)\n```", text, re.DOTALL)
        if "pytest -q op_tests/triton_tests/attention/" in block
    )
    assert attention_test == [
        "pytest",
        "-q",
        "op_tests/triton_tests/attention/test_unified_attention.py",
    ]

    conv_bench = next(
        _logical_command(block, "python op_tests/op_benchmarks/triton/bench_block")
        for block in re.findall(r"```bash\n(.*?)\n```", text, re.DOTALL)
        if "python op_tests/op_benchmarks/triton/bench_block" in block
    )
    assert conv_bench[1] == (
        "op_tests/op_benchmarks/triton/bench_block_local_dynamic_conv1d.py"
    )
    assert conv_bench == [
        "python",
        "op_tests/op_benchmarks/triton/bench_block_local_dynamic_conv1d.py",
    ]

    attention_bench = next(
        _logical_command(block, "python op_tests/op_benchmarks/triton/bench_unified")
        for block in re.findall(r"```bash\n(.*?)\n```", text, re.DOTALL)
        if "python op_tests/op_benchmarks/triton/bench_unified" in block
    )
    assert attention_bench[1] == (
        "op_tests/op_benchmarks/triton/bench_unified_attention.py"
    )
    assert attention_bench == [
        "python",
        "op_tests/op_benchmarks/triton/bench_unified_attention.py",
        "-bidirectional_query_block",
    ]
    assert "bench_dflash2_attention.py" not in text
    assert "aiter.ops.triton.attention.dflash2_attention" not in text


def test_recipe_avoids_public_seed_and_non_native_locations():
    text = _text()
    lowered = text.lower()

    assert not re.search(r"(?:--|\")seed\b", lowered)
    assert "docs/superpowers" not in lowered
    assert "examples/" not in lowered
    assert "../examples" not in lowered


def test_native_api_equivalence_uses_only_public_response_fields():
    text = _text()

    assert "return_token_ids" not in text
    assert "/debug/mtp_stats" not in text
    assert not re.search(r"(?:save|compare|match).{0,40}token IDs", text, re.IGNORECASE)
    assert '"logprobs":' not in text
    assert '["logprobs"]' not in text
    assert "internal token ids and logprobs are not exposed" in text.casefold()
    assert "API-level equivalence" in text
    for required in (
        "--write-out",
        "%{http_code}",
        "completion_tokens",
        "finish_reason",
        "NATIVE_TARGET_METRICS",
        "NATIVE_DFLASH_METRICS",
    ):
        assert required in text


def test_recipe_covers_text_only_e2e_validation_and_tests():
    text = _text()

    for required in (
        "text-only",
        "/v1/completions",
        "/health",
        "/metrics",
        "rocm-smi",
        "target-only",
        "response text",
        "finish reason",
        "HTTP status",
        "sampled distribution",
        "S=1",
        "S=3",
        "S=7",
        "pytest -q tests/test_qwen38_dflash2_recipe.py",
        "pytest -q tests/test_arg_utils_spec.py",
        "pytest -q tests/plugin/test_vllm_dflash2.py",
        "python -m atom.benchmarks.benchmark_serving",
        "test_block_local_dynamic_conv1d.py",
        "test_unified_attention.py",
        "bench_block_local_dynamic_conv1d.py",
        "bench_unified_attention.py",
        "MRoPE",
        "Mono",
    ):
        assert required in text

    assert re.search(r'"temperature"\s*:\s*0(?:[,}])', text)
    assert re.search(r'"temperature"\s*:\s*0\.8(?:[,}])', text)
    assert re.search(r"(?:trap|kill).*SERVER_PID", text)
    assert "PLUGIN_TARGET_PORT=8010" in text
    assert "PLUGIN_DFLASH_PORT=8011" in text
