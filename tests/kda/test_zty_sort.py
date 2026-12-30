# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the zty large-prefill sorting contract on CPU."""

import hashlib
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from kda.tasks import Task

ROOT = Path(__file__).resolve().parents[2] / "examples/rocm"
EXPORT = runpy.run_path(str(ROOT / "export_zty.py"))
DEMO = ROOT / "zty_moe_sort"


def test_sort_export_is_pinned_and_independent(tmp_path, monkeypatch):
    files = {
        "LICENSE": b"license",
        "kernels/__init__.py": b"",
        EXPORT["SORT_MODULE"]: b"pinned module",
    }
    assert files.keys() == EXPORT["SORT_FILES"].keys()
    for name, content in files.items():
        monkeypatch.setitem(
            EXPORT["SORT_FILES"], name, hashlib.sha256(content).hexdigest()
        )

    def read(cmd):
        revision, path = cmd[-1].split(":")
        assert cmd[3:5] == ["cat-file", "blob"] and revision == EXPORT["REVISION"]
        return files[path]

    def specialize(data, *, parallel):
        assert data == b"pinned module"
        return f"parallel = {parallel}\n".encode()

    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setitem(EXPORT["export_sort"].__globals__, "_sort_body", specialize)
    task, ref = tmp_path / "zty_moe_sort", tmp_path / "ref"
    for folder, flag, dest in (
        ("one", "--task", task),
        ("two", "--atom-reference", ref),
    ):
        solution = tmp_path / folder
        EXPORT["main"](
            ["tree", str(solution), "--moe-sort", "parallel", flag, str(dest)]
        )
        assert (solution / EXPORT["SORT_MODULE"]).read_text() == "parallel = True\n"
        assert (solution / "LICENSE").read_bytes() == files["LICENSE"]
        with pytest.raises(FileExistsError):
            EXPORT["export_sort"](tmp_path, solution)
    for directory in (task / "baseline", ref):
        assert (directory / EXPORT["SORT_MODULE"]).read_text() == "parallel = False\n"
    assert "from .kernels.moe_sorting_kernel" in (ref / "kernel.py").read_text()
    assert "from .atom_cases import make_cases" in (ref / "kernel.py").read_text()
    assert not (ref / "oracle.py").exists()
    assert Task.load(task, language="flydsl").runtime_image == "kda:rocm-flydsl"
    files[EXPORT["SORT_MODULE"]] = b"mutated"
    with pytest.raises(ValueError, match="unexpected zty_dev_moe blob"):
        EXPORT["export_sort"](tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_sort_requires_a_known_body_and_unambiguous_options(tmp_path):
    with pytest.raises(ValueError, match="sort section"):
        EXPORT["_sort_body"](b"unrecognized", parallel=False)
    with pytest.raises(ValueError, match="expert scan"):
        EXPORT["export_sort"](tmp_path, tmp_path / "bad", "unknown")
    with pytest.raises(ValueError, match="one reference"):
        EXPORT["export_atom_reference"](
            tmp_path, tmp_path / "bad", gemm=True, sort=True
        )
    for flags in (["--fp4-gemm", "static"], ["--task", "kimi_bm16"]):
        with pytest.raises(SystemExit):
            EXPORT["main"](
                ["tree", str(tmp_path / "bad"), "--moe-sort", "parallel", *flags]
            )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(("routes", "experts"), [(9, 385), (16, 896)])
@pytest.mark.parametrize("pattern", ["uniform", "hot", "boundary"])
def test_stable_argsort_against_explicit_token_buckets(routes, experts, pattern):
    torch = pytest.importorskip("torch")
    cases = SimpleNamespace(**runpy.run_path(str(DEMO / "atom_cases.py")))
    n = 97
    ids, weights = cases.inputs((n, routes), 381, "cpu", pattern=pattern)
    assert all(len(set(row)) == routes for row in ids.tolist())
    groups = [[] for _ in range(experts)]
    for token, row in enumerate(ids.tolist()):
        for slot, expert in enumerate(row):
            assert 0 <= expert < experts
            groups[expert].append(((slot << 24) | token, weights[token, slot].item()))
    rows = n * routes + 32 * experts
    expected = ids.new_full((rows,), (routes << 24) | n)
    values = weights.new_zeros(rows)
    tiles = ids.new_full((rows // 32,), -1)
    start = 0
    for e, picks in enumerate(groups):
        for i, (packed, w) in enumerate(picks):
            expected[start + i] = packed
            values[start + i] = w
        stop = start + ((len(picks) + 31) // 32) * 32
        tiles[start // 32 : stop // 32] = e
        start = stop
    got = cases.oracle(ids, weights)
    for a, b in zip(
        got, (expected, values, tiles, ids.new_tensor([start, n])), strict=True
    ):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_sort_launch_arguments_and_stream_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    for name in ("flydsl", "flydsl.compiler", "kernels", "kernels.moe_sorting_kernel"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    compiler = sys.modules["flydsl.compiler"]
    sys.modules["flydsl"].compiler = compiler
    builds, launches = [], []

    def build(**kw):
        builds.append(kw)
        return lambda *args: launches.append(args)

    def first(launcher, *args):
        launcher(*args)
        return launcher

    sys.modules["kernels.moe_sorting_kernel"]._compile_moe_sorting_multiphase = build
    compiler.compile = first
    stream = SimpleNamespace(cuda_stream=22)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(gcnArchName="gfx950"),
    )
    run = runpy.run_path(str(DEMO / "kernel.py"))["run"]

    def tensor(shape, dtype):
        return SimpleNamespace(
            ndim=2,
            shape=shape,
            dtype=dtype,
            device=torch.device("cuda:0"),
            is_cuda=True,
            data_ptr=lambda: 4096,
            is_contiguous=lambda: True,
            new_empty=lambda n: object(),
            new_full=lambda shape, value: object(),
            new_zeros=lambda n: object(),
        )

    def args(n, k):
        return tensor((n, k), torch.int32), tensor((n, k), torch.float32)

    for shape in ((0, 16), (12288, 16), (16384, 8), (32768, 9)):
        with pytest.raises(ValueError, match="expected"):
            run(*args(*shape))
    ids, weights = args(8192, 16)
    weights.data_ptr = lambda: 4097
    with pytest.raises(ValueError, match="aligned"):
        run(ids, weights)
    assert not launches
    for n, k, e in ((8192, 16, 896), (16384, 16, 896), (16384, 9, 385), (8192, 9, 385)):
        for _ in range(2):
            ids, weights = args(n, k)
            out = run(ids, weights)
            call = launches[-1]
            assert call[0] is ids and call[2] is weights
            assert all(a is b for a, b in zip(out, call[3:7], strict=True))
            mesh = e * n // 4
            assert call[9:] == (
                n,
                n,
                mesh,
                0,
                mesh + e + 1,
                (n * k + 131071) // 131072,
                (mesh + e + 1024) // 1024,
                512,
                e,
                stream,
            )
            assert builds[-1] == {"num_experts": e, "topk": k}
    assert len(launches) == 8 and len(builds) == 4
    stream.cuda_stream += 1
    run(*args(8192, 16))
    assert len(builds) == 5
