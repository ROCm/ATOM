# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 single-launch step's device gate (``config.device_refusal``) on fake device properties (no GPU): a device
that cannot keep the step's 256 clustered CTAs resident (A0's 192 CUs), a compute partition, or a different arch
refuses; a whole 256-CU gfx1250 (B0, or an A0 that has all its CUs) does not."""

from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from atom.models.deepseek_v41.mono.gfx1250 import config
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims, layout

LDS = 327680  # gfx1250's LDS a CU (320 KiB)


def props(cus=256, arch="gfx1250:sramecc+:xnack-", lds=LDS, warp=32, bus=1):
    return NS(
        gcnArchName=arch,
        multi_processor_count=cus,
        shared_memory_per_multiprocessor=lds,
        warp_size=warp,
        pci_domain_id=4,
        pci_bus_id=bus,
        pci_device_id=0,
    )


def sysfs(tmp_path: Path, partition: str | None, bus=1) -> Path:
    d = tmp_path / f"0004:{bus:02x}:00.0"
    d.mkdir(parents=True)
    if partition is not None:
        (d / "current_compute_partition").write_text(partition + "\n")
    return tmp_path


def test_whole_gpu_is_accepted(tmp_path):
    assert config.device_refusal(props(), sysfs(tmp_path, "SPX")) is None


def test_a0_with_all_its_cus_is_accepted_by_resources(tmp_path):
    # an A0 that has 256 CUs is judged by what it can hold, not by its revision
    assert config.device_refusal(props(cus=256), sysfs(tmp_path, "SPX")) is None


def test_192_cus_refuse(tmp_path):
    why = config.device_refusal(props(cus=192), sysfs(tmp_path, "SPX"))
    assert why is not None and "192 of the step's 256 CTAs" in why and "handoff" in why


def test_cu_count_off_the_cluster_size_refuses(tmp_path):
    # 255 CUs: 15 whole clusters of 16 = 240 resident CTAs
    assert config.resident_ctas(props(cus=255)) == 240
    assert config.device_refusal(props(cus=255), sysfs(tmp_path, "SPX")) is not None


def test_an_lds_figure_below_one_cta_is_not_trusted(tmp_path):
    # a per-block default (64 KiB) or no answer: the step's one-CTA-a-CU layout is assumed, so a whole GPU still passes
    for lds in (0, 65536, layout.RKEEP - 1):
        assert config.resident_ctas(props(lds=lds)) == 256
        assert config.device_refusal(props(lds=lds), sysfs(tmp_path / str(lds), "SPX")) is None


def test_more_lds_holds_more_ctas_per_cu(tmp_path):
    # the count is an upper bound (the launch's LDS is RKEEP plus the stage scratch): twice the LDS, twice the CTAs
    assert config.resident_ctas(props(cus=128, lds=2 * layout.RKEEP)) == 256
    assert config.device_refusal(props(cus=128, lds=2 * layout.RKEEP), sysfs(tmp_path, "SPX")) is None


def test_compute_partition_refuses(tmp_path):
    for p in ("DPX", "QPX", "CPX"):
        d = tmp_path / p
        why = config.device_refusal(props(), sysfs(d, p))
        assert why is not None and p in why


def test_unreadable_partition_does_not_refuse(tmp_path):
    # no entry (a container without the PCI tree): the CU count above is what decides
    assert config.device_refusal(props(), sysfs(tmp_path, None)) is None
    assert config.device_refusal(props(), tmp_path / "missing") is None


def test_other_arch_refuses(tmp_path):
    why = config.device_refusal(props(arch="gfx950:sramecc+:xnack-"), sysfs(tmp_path, "SPX"))
    assert why is not None and "gfx950" in why


def test_wave64_refuses(tmp_path):
    assert config.device_refusal(props(warp=64), sysfs(tmp_path, "SPX")) is not None


def test_cu_mask_in_the_environment_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("HSA_CU_MASK", "0:0-191")
    why = config.device_refusal(props(), sysfs(tmp_path, "SPX"))
    assert why is not None and "HSA_CU_MASK=0:0-191" in why


def test_empty_cu_mask_does_not_refuse(tmp_path, monkeypatch):
    monkeypatch.setenv("HSA_CU_MASK", "  ")
    assert config.device_refusal(props(), sysfs(tmp_path, "SPX")) is None
    monkeypatch.delenv("HSA_CU_MASK")
    assert config.device_refusal(props(), sysfs(tmp_path / "b", "SPX")) is None


def test_no_gpu_no_refusal():
    with mock.patch("torch.cuda.is_available", return_value=False):
        assert config.device_refusal() is None


def test_config_refusal_ends_with_the_device(tmp_path):
    with mock.patch.object(config, "common_refusals", return_value=[]), mock.patch.object(
        config, "device_refusal", return_value="device holds 192 of the step's 256 CTAs"
    ):
        atom_config = NS(
            kv_cache_dtype="bf16",
            index_cache_dtype="fp8",
            speculative_config=NS(method="dspark", num_speculative_tokens=5),
            dspark=NS(confidence_schedule=False, ragged=False),
        )
        assert config.config_refusal(atom_config, None) == "device holds 192 of the step's 256 CTAs"


def test_constants_the_gate_reads():
    # the gate's arithmetic is the launch's: 256 CTAs in clusters of 16
    assert (dims.CTAS, dims.CL) == (256, 16)
