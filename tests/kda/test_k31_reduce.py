# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the trusted reduction oracle independently of either GPU compiler."""

import runpy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
probe = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/rocm/bench_k31_reduce.py")
)


def test_accumulate_in_order_and_round_only_once():
    x = torch.zeros(1, 16, 3, dtype=torch.bfloat16)
    x[0, :4, 0] = torch.tensor([2**25, 1, -(2**25), 1])
    x[0, :3, 1] = torch.tensor([256, 1, -256])
    x[0, :, 2] = -0.0
    expected = torch.tensor([[1, 1, 0]], dtype=torch.bfloat16)
    result = probe["reference"](x)
    probe["verify"]("cpu", x, x.clone(), result, expected)
    result[0, 2] = -0.0
    with pytest.raises(ValueError, match="disagrees"):
        probe["verify"]("cpu", x, x.clone(), result, expected)


def test_reject_input_alias_or_mutation():
    x = torch.zeros(1, 16, 2, dtype=torch.bfloat16)
    expected = probe["reference"](x)
    with pytest.raises(ValueError, match="aliased"):
        probe["verify"]("cpu", x, x.clone(), x[:, 0], expected)
    saved = x.clone()
    x.add_(1)
    with pytest.raises(ValueError, match="modified"):
        probe["verify"]("cpu", x, saved, expected, expected)
