# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

import pytest
import torch

from atom.diffusion.host_staging import HostStagedModel


def test_host_weights_come_back_after_use_and_after_a_failure():
    model = torch.nn.BatchNorm1d(4)  # parameters and buffers
    want = {k: v.clone() for k, v in model.state_dict().items()}
    staged = HostStagedModel(model, device="cpu")
    staged.prime_host_cache()
    host = [t.data_ptr() for _, t in staged._host_tensors]
    assert len(host) == len(want)
    with staged.resident_on("cpu") as active:
        assert active is staged
    with pytest.raises(RuntimeError, match="boom"), staged.resident_on("cpu"):
        raise RuntimeError("boom")
    assert [t.data_ptr() for t in staged._tensors()] == host
    assert all(torch.equal(v, want[k]) for k, v in model.state_dict().items())


def test_a_failed_upload_gives_the_host_copy_back(monkeypatch):
    model = torch.nn.Linear(2, 2)
    staged = HostStagedModel(model, device="cpu")
    staged.prime_host_cache()
    weight, bias = model.weight.data, model.bias.data
    to = torch.Tensor.to

    def upload(tensor, *args, **kwargs):
        if tensor is bias:
            raise RuntimeError("out of memory")
        return to(tensor, *args, **kwargs).clone()

    staged._host_tensors = [(model.weight, weight), (model.bias, bias)]
    monkeypatch.setattr(torch.Tensor, "to", upload)
    with pytest.raises(RuntimeError, match="out of memory"), staged.resident_on("cpu"):
        pass
    assert model.weight.data_ptr() == weight.data_ptr()
