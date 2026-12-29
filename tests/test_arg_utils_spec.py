# SPDX-License-Identifier: MIT
# Regression tests for speculative-config validation in EngineArgs._get_engine_kwargs.

import argparse
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

# conftest.py stubs atom.* and zmq before any atom imports are attempted,
# but arg_utils.py imports LLMEngine from atom and CompilationConfig /
# SpeculativeConfig from atom.config, which the minimal stub doesn't expose.
_atom_stub = sys.modules.get("atom")
if _atom_stub is not None and not hasattr(_atom_stub, "LLMEngine"):
    _atom_stub.LLMEngine = MagicMock()

_atom_config_stub = sys.modules.get("atom.config")
if _atom_config_stub is not None:
    if not hasattr(_atom_config_stub, "CompilationConfig"):
        _atom_config_stub.CompilationConfig = MagicMock(
            side_effect=lambda **kw: MagicMock(**kw)
        )
    if not hasattr(_atom_config_stub, "SpeculativeConfig"):
        _atom_config_stub.SpeculativeConfig = MagicMock(
            side_effect=lambda **kw: MagicMock(**kw)
        )
    if not hasattr(_atom_config_stub, "CUDAGraphMode"):
        # arg_utils imports CUDAGraphMode and does CUDAGraphMode[name] to map the
        # --cudagraph-mode string; use a real enum so subscript access works.
        import enum as _enum

        _atom_config_stub.CUDAGraphMode = _enum.Enum(
            "CUDAGraphMode",
            {"NONE": 0, "TR_HYBRID": 1, "FULL": 2, "FULL_AND_TR_HYBRID": 3},
        )
    if not hasattr(_atom_config_stub, "DSparkConfig"):
        # arg_utils imports DSparkConfig and calls DSparkConfig.from_dict() to
        # build the DSpark runtime config from --dspark-config/--dspark-debug.
        _atom_config_stub.DSparkConfig = MagicMock(
            from_dict=lambda cfg, debug=False: MagicMock(cfg=cfg, debug=debug)
        )

from atom.model_engine.arg_utils import EngineArgs
from atom.utils.arg_parser import FlexibleArgumentParser


@pytest.mark.parametrize("enabled", [False, True])
def test_request_context_metrics_cli_reaches_engine_kwargs(enabled):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = EngineArgs.from_cli_args(
        parser.parse_args(["--enable-request-context-metrics"] if enabled else [])
    )
    assert args.enable_request_context_metrics is enabled
    assert args._get_engine_kwargs()["enable_request_context_metrics"] is enabled


@pytest.mark.parametrize(
    "argv,want",
    [([], "interval"), (["--prefill-admit-policy", "adaptive"], "adaptive")],
)
def test_prefill_admit_policy_cli_reaches_engine_kwargs(argv, want):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = EngineArgs.from_cli_args(parser.parse_args(argv))
    assert args._get_engine_kwargs()["prefill_admit_policy"] == want


def test_prefill_admit_policy_cli_rejects_unknown():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(["--prefill-admit-policy", "eoq"])


class TestFlexibleArgumentParser:
    """Unit tests for the dash/underscore aliasing, isolated from EngineArgs."""

    def test_snake_case_flag_accepts_kebab(self):
        p = FlexibleArgumentParser()
        p.add_argument("--kv_cache_dtype")
        assert p.parse_args(["--kv-cache-dtype", "fp8"]).kv_cache_dtype == "fp8"
        assert p.parse_args(["--kv_cache_dtype", "fp8"]).kv_cache_dtype == "fp8"

    def test_kebab_case_flag_accepts_snake(self):
        p = FlexibleArgumentParser()
        p.add_argument("--tensor-parallel-size", type=int)
        assert p.parse_args(["--tensor_parallel_size", "4"]).tensor_parallel_size == 4
        assert p.parse_args(["--tensor-parallel-size", "4"]).tensor_parallel_size == 4

    def test_short_flag_untouched(self):
        p = FlexibleArgumentParser()
        p.add_argument("--tensor-parallel-size", "-tp", type=int)
        # short flag still works and no bogus alias was minted from it
        assert p.parse_args(["-tp", "8"]).tensor_parallel_size == 8

    def test_json_value_with_underscores_preserved(self):
        # Only the flag name is rewritten; the value is passed through verbatim,
        # so JSON payloads with underscore keys survive intact.
        p = FlexibleArgumentParser()
        p.add_argument("--online_quant_config")
        ns = p.parse_args(["--online-quant-config", '{"global_quant_config": "fp8"}'])
        assert ns.online_quant_config == '{"global_quant_config": "fp8"}'

    def test_both_spellings_passed_explicitly_do_not_conflict(self):
        # Callers that still spell out both forms (the pre-refactor style) must
        # not trip a "conflicting option string" — the aliaser dedups instead.
        p = FlexibleArgumentParser()
        p.add_argument("--kv-cache-dtype", "--kv_cache_dtype", dest="kv_cache_dtype")
        assert p.parse_args(["--kv-cache-dtype", "fp8"]).kv_cache_dtype == "fp8"
        assert p.parse_args(["--kv_cache_dtype", "fp8"]).kv_cache_dtype == "fp8"

    def test_boolean_optional_action_both_negations(self):
        p = FlexibleArgumentParser()
        p.add_argument(
            "--enable_prefix_caching",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        assert (
            p.parse_args(["--no-enable_prefix_caching"]).enable_prefix_caching is False
        )
        assert (
            p.parse_args(["--no-enable-prefix-caching"]).enable_prefix_caching is False
        )
        assert p.parse_args(["--enable-prefix-caching"]).enable_prefix_caching is True


class TestKVCacheDtypeCliAlias:
    """--kv-cache-dtype and --kv_cache_dtype must both set kv_cache_dtype end-to-end."""

    def _parse(self, argv):
        parser = FlexibleArgumentParser()
        EngineArgs.add_cli_args(parser)
        return parser.parse_args(argv)

    def test_dashed_form(self):
        assert self._parse(["--kv-cache-dtype", "fp8"]).kv_cache_dtype == "fp8"

    def test_underscore_form(self):
        assert self._parse(["--kv_cache_dtype", "fp8"]).kv_cache_dtype == "fp8"

    def test_default(self):
        assert self._parse([]).kv_cache_dtype == "bf16"

    def test_kebab_registered_flag_accepts_underscore(self):
        # --tensor-parallel-size is registered kebab-case; underscore must work.
        assert self._parse(["--tensor_parallel_size", "4"]).tensor_parallel_size == 4


class TestMoEBackendCli:
    def _parse(self, argv):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)
        return EngineArgs.from_cli_args(parser.parse_args(argv))

    def test_default_is_standard(self):
        assert self._parse([]).moe_backend == "standard"

    def test_mega_backend(self):
        args = self._parse(["--moe-backend", "mega"])
        assert args.moe_backend == "mega"
        assert args._get_engine_kwargs()["moe_backend"] == "mega"


class TestMoEAll2AllBackendCli:
    def _parse(self, argv):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)
        return EngineArgs.from_cli_args(parser.parse_args(argv))

    def test_default_preserves_auto_mori_detection(self):
        kwargs = self._parse([])._get_engine_kwargs()

        assert kwargs["moe_all2all_backend"] == "auto"
        assert kwargs["enable_low_latency"] is False

    def test_rccl_selects_native_backend(self):
        kwargs = self._parse(["--all2all-backend", "rccl"])._get_engine_kwargs()

        assert kwargs["moe_all2all_backend"] == "rccl"
        assert kwargs["enable_low_latency"] is False

    def test_low_latency_still_selects_mori(self):
        kwargs = self._parse(["--all2all-backend", "low-latency"])._get_engine_kwargs()

        assert kwargs["moe_all2all_backend"] == "mori"
        assert kwargs["enable_low_latency"] is True

    def test_none_forces_collective_fallback(self):
        kwargs = self._parse(["--all2all-backend", "none"])._get_engine_kwargs()

        assert kwargs["moe_all2all_backend"] == "none"


class TestEngineArgsSpeculativeValidation:
    """Regression tests for speculative-config construction in _get_engine_kwargs."""

    @pytest.mark.parametrize("width", [1, 3, 7])
    def test_dflash_cli_builds_runtime_width(self, width):
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        argv = [
            "--method",
            "dflash",
            "--draft-model",
            "incoai/Qwen3.8-27B-DFlash2",
            "--num-speculative-tokens",
            str(width),
        ]
        with patch("atom.model_engine.arg_utils.SpeculativeConfig") as mock_cls:
            EngineArgs.from_cli_args(parser.parse_args(argv))._get_engine_kwargs()
        assert mock_cls.call_args.kwargs["method"] == "dflash"
        assert mock_cls.call_args.kwargs["model"] == "incoai/Qwen3.8-27B-DFlash2"
        assert mock_cls.call_args.kwargs["num_speculative_tokens"] == width

    def test_dflash_cli_requires_draft_model(self):
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        args = EngineArgs.from_cli_args(
            parser.parse_args(["--method", "dflash", "--num-speculative-tokens", "7"])
        )
        with pytest.raises(ValueError, match="--draft-model.*dflash"):
            args._get_engine_kwargs()

    def test_no_method_gives_no_speculative_config(self):
        """method=None → speculative_config must be None (no crash)."""
        args = EngineArgs(method=None, num_speculative_tokens=1)
        kwargs = args._get_engine_kwargs()
        assert kwargs.get("speculative_config") is None

    def test_method_mtp_zero_tokens_disables_speculation(self):
        """method='mtp', num_speculative_tokens=0 → treated as disabled,
        speculative_config is None (regression for ZeroDivisionError)."""
        args = EngineArgs(method="mtp", num_speculative_tokens=0)
        kwargs = args._get_engine_kwargs()
        assert kwargs.get("speculative_config") is None

    def test_method_mtp_negative_tokens_disables_speculation(self):
        """method='mtp', num_speculative_tokens=-1 → treated as disabled,
        speculative_config is None."""
        args = EngineArgs(method="mtp", num_speculative_tokens=-1)
        kwargs = args._get_engine_kwargs()
        assert kwargs.get("speculative_config") is None

    def test_method_mtp_valid_tokens_builds_speculative_config(self):
        """method='mtp', num_speculative_tokens=3 → SpeculativeConfig constructed."""
        fake_spec_config = MagicMock()
        with patch(
            "atom.model_engine.arg_utils.SpeculativeConfig",
            return_value=fake_spec_config,
        ) as mock_cls:
            args = EngineArgs(method="mtp", num_speculative_tokens=3)
            kwargs = args._get_engine_kwargs()

        mock_cls.assert_called_once_with(
            method="mtp",
            model=args.model,
            num_speculative_tokens=3,
            kv_cache_dtype=None,
            synthetic_acceptance_rate=None,
            synthetic_acceptance_length=None,
        )
        assert kwargs["speculative_config"] is fake_spec_config

    def test_spec_decode_kv_cache_dtype_reaches_speculative_config(self):
        """--spec-decode-kv-cache-dtype is SpeculativeConfig.kv_cache_dtype; the
        native CLI has no --spec-decode-config JSON to carry it."""
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        argv = ["--method", "mtp", "--spec-decode-kv-cache-dtype", "bf16"]
        with patch("atom.model_engine.arg_utils.SpeculativeConfig") as mock_cls:
            EngineArgs.from_cli_args(parser.parse_args(argv))._get_engine_kwargs()
        assert mock_cls.call_args.kwargs["kv_cache_dtype"] == "bf16"

    @pytest.mark.parametrize(
        "argv", [[], ["--method", "mtp", "--num-speculative-tokens", "0"]]
    )
    def test_spec_decode_kv_cache_dtype_without_speculation_is_refused(self, argv):
        """Both ways speculation is off: no --method, or one given with no tokens."""
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        args = EngineArgs.from_cli_args(
            parser.parse_args(["--spec-decode-kv-cache-dtype", "fp8", *argv])
        )
        with pytest.raises(
            ValueError, match="needs --method and --num-speculative-tokens > 0"
        ):
            args._get_engine_kwargs()

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"method": "eagle3"}, "--draft-model is required"),
            ({"method": "mtp", "draft_model": "/d"}, "not supported with --method mtp"),
        ],
    )
    def test_shared_builder_validates_the_draft_model(self, kwargs, match):
        """``build_speculative_config`` is what EngineArgs and AtomRL's Ray
        rollout server both call, so its checks reach both."""
        from atom.model_engine.arg_utils import build_speculative_config

        with pytest.raises(ValueError, match=match):
            build_speculative_config(model="/m", num_speculative_tokens=2, **kwargs)

    def test_shared_builder_forwards_the_spec_decode_flags(self):
        from atom.model_engine.arg_utils import build_speculative_config

        with patch("atom.model_engine.arg_utils.SpeculativeConfig") as mock_cls:
            build_speculative_config(
                model="/m",
                method="dspark",
                num_speculative_tokens=7,
                draft_model="/d",
                kv_cache_dtype="bf16",
                synthetic_acceptance_length=3.0,
            )
        mock_cls.assert_called_once_with(
            method="dspark",
            model="/d",
            num_speculative_tokens=7,
            kv_cache_dtype="bf16",
            synthetic_acceptance_rate=None,
            synthetic_acceptance_length=3.0,
        )

    def test_spec_decode_kv_cache_dtype_has_no_fp4(self, capsys):
        """No draft pool has an FP4 layout, so the flag does not offer one."""
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        with pytest.raises(SystemExit):
            parser.parse_args(["--spec-decode-kv-cache-dtype", "fp4"])
        assert "invalid choice" in capsys.readouterr().err


class TestEngineArgsIndexCacheDtype:
    """Regression tests for index-cache dtype CLI and deferred defaults."""

    def test_index_cache_dtype_default_is_deferred_until_model_is_known(self):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)

        args = EngineArgs.from_cli_args(parser.parse_args(["--kv_cache_dtype", "fp8"]))

        assert args.kv_cache_dtype == "fp8"
        assert args.index_cache_dtype is None

    def test_index_cache_dtype_accepts_dashed_spelling(self):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)

        args = EngineArgs.from_cli_args(
            parser.parse_args(["--index-cache-dtype", "fp8"])
        )

        assert args.index_cache_dtype == "fp8"

    def test_index_cache_dtype_accepts_underscore_spelling(self):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)

        args = EngineArgs.from_cli_args(
            parser.parse_args(["--index_cache_dtype", "fp8"])
        )

        assert args.index_cache_dtype == "fp8"


class TestKVOffloadEnv:
    """ATOM_KV_OFFLOAD folds into kv_transfer_config without owning that flag."""

    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch):
        monkeypatch.delenv("ATOM_KV_OFFLOAD", raising=False)
        monkeypatch.delenv("ATOM_KV_OFFLOAD_EXTRA_CONFIG", raising=False)

    def _kv(self, argv=()):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)
        args = EngineArgs.from_cli_args(parser.parse_args(list(argv)))
        return json.loads(args._get_engine_kwargs()["kv_transfer_config"])

    def test_cli_flag_is_gone(self):
        parser = argparse.ArgumentParser()
        EngineArgs.add_cli_args(parser)
        with pytest.raises(SystemExit):
            parser.parse_args(["--kv-offload-config", "{}"])

    @pytest.mark.parametrize("mode", ["", "0", "off", "none"])
    def test_off_leaves_transfer_config_untouched(self, monkeypatch, mode):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", mode)
        assert self._kv() == {}

    @pytest.mark.parametrize(
        "mode, connector",
        [
            ("lmcache", "lmcache_offload"),
            ("LMCache", "lmcache_offload"),
            ("lmcache_mp", "lmcache_mp"),
        ],
    )
    def test_mode_selects_connector(self, monkeypatch, mode, connector):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", mode)
        assert self._kv() == {"kv_connector": connector, "kv_role": "offload"}

    def test_extra_config_becomes_connector_extra_config(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache_mp")
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG",
            '{"lmcache.mp.port": 5556, "lmcache.chunk_size": 256}',
        )
        assert self._kv() == {
            "kv_connector": "lmcache_mp",
            "kv_role": "offload",
            "kv_connector_extra_config": {
                "lmcache.mp.port": 5556,
                "lmcache.chunk_size": 256,
            },
        }

    def test_extra_config_expansion_keeps_quotes_and_backslashes(self, monkeypatch):
        # Expanded after parsing: a quote cannot break the JSON and a backslash stays
        # literal instead of becoming a JSON escape.
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache")
        monkeypatch.setenv("LZ_DIR", 'C:\\tmp\\new "dir"')
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG",
            '{"lmcache.local_disk": "${LZ_DIR}", "n": 3, "l": ["$LZ_DIR"]}',
        )
        extra = self._kv()["kv_connector_extra_config"]
        assert extra["lmcache.local_disk"] == 'C:\\tmp\\new "dir"'
        assert extra["l"] == ['C:\\tmp\\new "dir"']
        assert extra["n"] == 3

    def test_extra_config_expands_env_vars(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "mooncake_store")
        monkeypatch.setenv("HEAD_NODE_IP", "10.0.0.7")
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG",
            '{"mooncake_store.master": "${HEAD_NODE_IP}:26051", '
            '"mooncake_store.metadata": "http://$HEAD_NODE_IP:26080/metadata"}',
        )
        assert self._kv()["kv_connector_extra_config"] == {
            "mooncake_store.master": "10.0.0.7:26051",
            "mooncake_store.metadata": "http://10.0.0.7:26080/metadata",
        }

    def test_extra_config_without_dollar_is_unchanged(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "mooncake_store")
        monkeypatch.setenv("HEAD_NODE_IP", "10.0.0.7")
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG",
            '{"mooncake_store.master": "HEAD_NODE_IP:26051"}',
        )
        assert self._kv()["kv_connector_extra_config"] == {
            "mooncake_store.master": "HEAD_NODE_IP:26051"
        }

    def test_extra_config_unset_env_var_is_left_literal(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "mooncake_store")
        monkeypatch.delenv("ATOM_TEST_UNSET_HEAD_IP", raising=False)
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG",
            '{"mooncake_store.master": "${ATOM_TEST_UNSET_HEAD_IP}:26051"}',
        )
        assert self._kv()["kv_connector_extra_config"] == {
            "mooncake_store.master": "${ATOM_TEST_UNSET_HEAD_IP}:26051"
        }

    def test_pd_connector_and_offload_become_multi(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache")
        pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
        cfg = self._kv(["--kv-transfer-config", json.dumps(pd)])
        assert cfg == {
            "kv_connector": "multi",
            "connectors": [
                pd,
                {"kv_connector": "lmcache_offload", "kv_role": "offload"},
            ],
        }

    def test_existing_multi_gets_offload_appended(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache_mp")
        pd = {"kv_connector": "moriio", "kv_role": "kv_producer"}
        multi = {"kv_connector": "multi", "connectors": [pd]}
        cfg = self._kv(["--kv-transfer-config", json.dumps(multi)])
        assert cfg["kv_connector"] == "multi"
        assert [c["kv_connector"] for c in cfg["connectors"]] == [
            "moriio",
            "lmcache_mp",
        ]

    @pytest.mark.parametrize(
        "transfer",
        [
            {"kv_connector": "lmcache_offload", "kv_role": "offload"},
            {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both"},
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "moriio"},
                    {"kv_connector": "lmcache_offload"},
                ],
            },
        ],
    )
    def test_duplicate_offload_is_rejected(self, monkeypatch, transfer):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache")
        with pytest.raises(ValueError, match="conflicts with an offload connector"):
            self._kv(["--kv-transfer-config", json.dumps(transfer)])

    def test_unknown_mode_is_rejected(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "1")
        with pytest.raises(ValueError, match="expected one of"):
            self._kv()

    def test_non_object_extra_config_is_rejected(self, monkeypatch):
        monkeypatch.setenv("ATOM_KV_OFFLOAD", "lmcache")
        monkeypatch.setenv("ATOM_KV_OFFLOAD_EXTRA_CONFIG", "[]")
        with pytest.raises(TypeError, match="must be a JSON object"):
            self._kv()

    def test_extra_config_without_mode_is_rejected(self, monkeypatch):
        monkeypatch.setenv(
            "ATOM_KV_OFFLOAD_EXTRA_CONFIG", '{"lmcache.chunk_size": 256}'
        )
        with pytest.raises(ValueError, match="ATOM_KV_OFFLOAD is off"):
            self._kv()
