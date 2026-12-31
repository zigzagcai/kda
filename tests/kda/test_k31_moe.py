# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the synthetic Kimi-K3.1-Pro expert shard contract."""

import importlib
import runpy
import sys
import tomllib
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


def _mock_aiter(monkeypatch, fused):
    fake = SimpleNamespace(
        dtypes=SimpleNamespace(fp4x2=torch.uint8),
        QuantType=SimpleNamespace(per_1x32="scale"),
        ActivationType=SimpleNamespace(Situv2="situ"),
    )
    monkeypatch.setitem(sys.modules, "aiter", fake)
    monkeypatch.setitem(
        sys.modules, "aiter.fused_moe", SimpleNamespace(fused_moe=fused)
    )
    byte = torch.zeros(1, dtype=torch.uint8)
    return byte.expand(896, 768, 1792), byte.expand(896, 3584, 192)


def test_shard_uses_bytes_across_worker_boundary(monkeypatch):
    calls = []

    def fused(*args, **kw):
        calls.append((args, kw))
        return args[0].clone()

    first, second = _mock_aiter(monkeypatch, fused)
    x = torch.zeros(8, 3584, dtype=torch.bfloat16)
    s1, s2 = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]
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


def test_eager_workspace_baseline_slices_the_worker_copy(monkeypatch):
    # The timing worker loads workspace.baseline directly, bypassing eval.py.
    task = tomllib.loads(SOURCE.with_name("task.toml").read_text())
    module = SOURCE.parent / task["workspace"]["baseline"]
    run = runpy.run_path(str(module))["run"]
    first, second = _mock_aiter(monkeypatch, lambda x, *args, **kw: x)
    args = (first, second, *range(5))
    front = runpy.run_path(str(SOURCE.with_name("front.py")))
    x = torch.randn(2049, 3584, dtype=torch.bfloat16)
    other = torch.tensor([42])
    parent, token = front["with_front"]((x, other))
    assert token is other and parent.shape == (2049, 6016)
    assert parent.is_contiguous() and torch.isfinite(parent).all()
    copy = parent.clone()
    copy[:, :2432] = float("nan")
    view = run(copy, *args)
    assert view.stride() == (6016, 1) and view.storage_offset() == 2432
    assert torch.equal(view, x)
    normal = (torch.zeros(4096, 3584, dtype=torch.bfloat16), other)
    assert front["with_front"](normal) is normal
    assert run(x, *args) is x
    assert run(normal[0], *args) is normal[0]
    for wrong in (
        parent.float(),
        parent[:, :-1].contiguous(),
        parent[:2048],
        parent[::2],
        parent.unsqueeze(0),
        torch.empty((4096, 6016), dtype=x.dtype, device="meta"),
    ):
        with pytest.raises(ValueError, match="layout"):
            run(wrong, *args)
    with pytest.raises(ValueError, match="weight layout"):
        run(copy, first[:, :, :-1], *args[1:])


def test_merged_suite_uses_the_same_input_contract_in_both_drivers(
    tmp_path, monkeypatch
):
    from kda.harness import pipeline

    pkg = tmp_path / "shard_front"
    pkg.mkdir()
    for name in ("baseline.py", "front.py", "atom_front.py"):
        (pkg / name).write_bytes(SOURCE.with_name(name).read_bytes())
    monkeypatch.syspath_prepend(str(tmp_path))
    cases = importlib.import_module("shard_front.atom_front")

    first, second = _mock_aiter(monkeypatch, lambda x, *a, **kw: x.stride())

    def inputs(tokens, *_):
        x = torch.ones(tokens, 3584, dtype=torch.bfloat16)
        return (x, first, second, *range(5))

    monkeypatch.setattr(cases.baseline, "inputs", inputs)
    assert cases.run is cases.baseline.run
    calls = cases.make_cases(cases, {})
    assert calls["focus"]() == (6016, 1)
    assert calls["guard"]() == (3584, 1)
    # Replace the GPU-only weight builder in the temporary benchmark.
    (pkg / "baseline.py").write_text(
        "from shard_front.baseline import RUNTIME_LENGTHS, inputs, run\n"
    )
    (pkg / "merged_front").touch()
    monkeypatch.setattr(pipeline, "run_task", lambda **kw: kw)
    evaluate = runpy.run_path(str(SOURCE.with_name("eval.py")))["main"]
    monkeypatch.setitem(evaluate.__globals__, "ROOT", pkg)
    result = evaluate([])
    workloads = result["workloads"]
    assert [w["id"] for w in workloads] == [
        f"front-t{n}" for n in reference["RUNTIME_LENGTHS"]
    ]
    assert result["atol"] == result["rtol"] == 0
    assert all(w["rebind_refresh"] == (1, 2, 4, 5, 6) for w in workloads)
    for n, width, stride in ((4095, 6016, (6016, 1)), (4096, 3584, (3584, 1))):
        entry = next(w for w in workloads if w["axes"]["tokens"] == n)
        batch = result["make_inputs"](entry, "cpu")
        assert batch[0].shape == (n, width)
        assert result["baseline_fn"](*batch) == stride


def test_merged_front_rejects_other_tasks(monkeypatch, capsys, tmp_path):
    judge = SOURCE.parents[1] / "judge.py"
    monkeypatch.setattr(
        sys, "argv", [str(judge), str(tmp_path / "run"), "--merged-front"]
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(judge), run_name="__main__")
    assert exc.value.code == 2
    assert "--merged-front requires --task kimi_k31_moe" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
