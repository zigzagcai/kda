# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the synthetic Kimi-K3.1-Pro expert shard contract."""

import importlib
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
SOURCE = Path(__file__).resolve().parents[2] / "examples/rocm/kimi_k31_moe/baseline.py"
reference = runpy.run_path(str(SOURCE))


@pytest.mark.parametrize("skewed", [False, True])
def test_route_seed_and_domain(skewed):
    def sample(seed):
        return reference["_routes"](
            128, {"generator": torch.Generator().manual_seed(seed)}, skewed=skewed
        )

    weights, ids = sample(137)
    assert weights.shape == ids.shape == (128, 16)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert ids.min() >= 0 and ids.max() < 896
    assert torch.all(torch.diff(ids.sort(dim=1).values, dim=1) > 0)
    assert torch.allclose(weights.sum(dim=1), torch.ones(128))
    assert torch.equal(ids, sample(137)[1])
    assert not torch.equal(ids, sample(811)[1])


def test_shard_uses_bytes_across_worker_boundary(monkeypatch):
    calls = []

    def fused(*args, **kw):
        calls.append((args, kw))
        return args[0].clone()

    fake = SimpleNamespace(
        dtypes=SimpleNamespace(fp4x2=torch.uint8),
        QuantType=SimpleNamespace(per_1x32="scale"),
        ActivationType=SimpleNamespace(Situv2="situ"),
    )
    monkeypatch.setitem(sys.modules, "aiter", fake)
    monkeypatch.setitem(
        sys.modules, "aiter.fused_moe", SimpleNamespace(fused_moe=fused)
    )
    x = torch.zeros(8, 64, dtype=torch.bfloat16)
    first, second, s1, s2 = [torch.zeros(64, dtype=torch.uint8) for _ in range(4)]
    valid = torch.tensor([8], dtype=torch.int32)
    weights, ids = reference["_routes"](8, {}, skewed=False)
    result = reference["run"](x, first, second, weights, ids, s1, s2, valid)
    assert result is not x and torch.equal(result, x)
    ((args, kw),) = calls
    assert args[0] is x and args[3] is weights and args[4] is ids
    for raw, view in zip((first, second), args[1:3], strict=True):
        assert view.data_ptr() == raw.data_ptr() and view.is_shuffled
        assert not hasattr(raw, "is_shuffled")
    assert kw["w1_scale"] is s1 and kw["w2_scale"] is s2
    assert kw["num_local_tokens"] is valid
    assert (kw["beta"], kw["linear_beta"]) == (4, 25)
    assert kw["gate_mode"] == "separated" and not kw["doweight_stage1"]
    assert kw["activation"] == "situ" and kw["quant_type"] == "scale"


def test_shard_rejects_wrong_flydsl_or_token_count(monkeypatch):
    inputs = reference["inputs"]
    monkeypatch.setitem(inputs.__globals__, "version", lambda _: "0.2.2")
    for tokens in (8192, 16384):
        with pytest.raises(ValueError, match="0.6.0"):
            inputs(tokens, 1, "cpu")
    monkeypatch.setitem(inputs.__globals__, "version", lambda _: "0.6.0")
    for tokens in (128, 2048, 16385):
        with pytest.raises(ValueError, match="prefill"):
            inputs(tokens, 1, "cpu")


@pytest.mark.parametrize("runtime", [False, True])
def test_approved_length_sets(tmp_path, monkeypatch, runtime):
    from kda.harness import pipeline

    monkeypatch.setattr(pipeline, "run_task", lambda **kw: kw)
    evaluate = runpy.run_path(str(SOURCE.with_name("eval.py")))["main"]
    monkeypatch.setitem(evaluate.__globals__, "ROOT", tmp_path)
    (tmp_path / "baseline.py").write_bytes(SOURCE.read_bytes())
    if runtime:
        (tmp_path / "runtime_lengths").touch()
    result = evaluate([])
    lengths = [w["axes"]["tokens"] for w in result["workloads"]]
    expected = {8192, 16384}
    if runtime:
        expected.update((2049, 4095, 4096, 4097, 8191, 8193, 12288, 16291, 16383))
    assert len(lengths) == len(expected) and set(lengths) == expected
    assert result["atol"] == result["rtol"] == 0
    for item in result["workloads"]:
        assert item["id"] == f"t{item['axes']['tokens']}"
        assert item["rebind_refresh"] == (1, 2, 4, 5, 6)


def test_atom_runtime_cases_and_fixed_defaults(tmp_path, monkeypatch):
    pkg = tmp_path / "shard_reference"
    pkg.mkdir()
    (pkg / "kernel.py").write_bytes(SOURCE.with_name("atom_dynamic.py").read_bytes())
    (pkg / "baseline.py").write_bytes(SOURCE.read_bytes())
    monkeypatch.syspath_prepend(str(tmp_path))
    cases = importlib.import_module("shard_reference.kernel")
    assert cases.run is cases.baseline.run
    module = SimpleNamespace(run=lambda tokens: tokens)
    monkeypatch.setattr(cases.baseline, "inputs", lambda n, *_: (n,))
    for make, expected in (
        (cases.make_cases, (16291, 2049)),
        (cases.baseline.make_cases, (16384, 8192)),
    ):
        calls = make(module, {})
        assert (calls["focus"](), calls["guard"]()) == expected
        assert set(expected) <= set(cases.baseline.RUNTIME_LENGTHS)
