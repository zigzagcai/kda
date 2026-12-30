# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the pinned four-wave export and MXFP4 host contract."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from kda.tasks import Task

ROOT = Path(__file__).resolve().parents[2] / "examples/rocm"
EXPORT = runpy.run_path(str(ROOT / "export_zty.py"))
DEMO = ROOT / "zty_fp4_gemm"


@pytest.fixture
def blobs(monkeypatch):
    files = {
        "LICENSE": b"original",
        "kernels/__init__.py": b"",
        "kernels/fp8_gemm_utils.py": b"def ceildiv(): pass\n",
        EXPORT["GEMM_MODULE"]: (
            b"from kernels.fp8_gemm_utils import ceildiv\n"
            b"def compile_fp4_gemm_4w():\n"
            b"    if True:\n"
            b"        wait_barrier((3 * N_TILES_A) + (3 * N_TILES_B))\n"
        ),
    }
    assert files.keys() == EXPORT["GEMM_FILES"].keys()
    for name, data in files.items():
        monkeypatch.setitem(
            EXPORT["GEMM_FILES"], name, hashlib.sha256(data).hexdigest()
        )

    def read(cmd):
        revision, name = cmd[-1].split(":")
        assert cmd[3:5] == ["cat-file", "blob"]
        assert revision == EXPORT["REVISION"]
        return files[name]

    monkeypatch.setattr(subprocess, "check_output", read)
    return files


def test_standalone_gemm_and_isolated_imports(tmp_path, blobs):
    runtime, ref = tmp_path / "runtime", tmp_path / "ref"
    task, static = tmp_path / "zty_fp4_gemm", tmp_path / "static"
    EXPORT["main"](
        ["tree", str(runtime), "--fp4-gemm", "runtime", "--atom-reference", str(ref)]
    )
    EXPORT["main"](["tree", str(static), "--fp4-gemm", "static", "--task", str(task)])
    for root in (static, runtime, task / "baseline"):
        assert {
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
        } == set(blobs) | {"kernel.py"}
        for name, data in blobs.items():
            actual = (root / name).read_bytes()
            if name == EXPORT["GEMM_MODULE"]:
                assert b"wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))" in actual
                assert actual == EXPORT["_protect_first_b1"](data)
                with pytest.raises(ValueError, match="prologue"):
                    EXPORT["_protect_first_b1"](actual)
            else:
                assert actual == data
    assert (task / "baseline/kernel.py").read_bytes() == (
        static / "kernel.py"
    ).read_bytes()
    assert (static / "kernel.py").read_text().replace(
        "STATIC_MN = True", "STATIC_MN = False"
    ) == (runtime / "kernel.py").read_text()
    assert "STATIC_MN = True" in (ref / "kernel.py").read_text()
    assert "from .kernels.fp4_gemm_4wave" in (ref / "kernel.py").read_text()
    assert "from ..kernels.fp8_gemm_utils" in (ref / EXPORT["GEMM_MODULE"]).read_text()
    assert "from .atom_cases import make_cases" in (ref / "kernel.py").read_text()
    assert Task.load(task, language="flydsl").name == "zty_fp4_gemm"
    for py in tmp_path.rglob("*.py"):
        compile(py.read_bytes(), str(py), "exec")


def test_gemm_blob_drift_fails_before_writing(tmp_path, blobs):
    blobs[EXPORT["GEMM_MODULE"]] += b"# replaced"
    with pytest.raises(ValueError, match="unexpected zty_dev_moe"):
        EXPORT["export_gemm"](tmp_path, tmp_path / "new")
    assert not list(tmp_path.iterdir())


def test_persistent_gemm_only_patches_reviewed_solution(tmp_path, blobs, monkeypatch):
    module = EXPORT["GEMM_MODULE"]
    edits = json.loads((ROOT / "zty_fp4_gemm_edits.json").read_bytes())
    assert len(edits) == 8 and {edit["path"] for edit in edits} == {module}

    # Use the real edit anchors, including the corrected B1 wait. Only
    # the original wait exists in the immutable Git input.
    def fixture(field):
        return (
            b"fixture = r'''\n"
            + b"\n".join(edit[field].encode() for edit in edits)
            + b"\n'''\n"
        )

    wait = b"wait_barrier((3 * N_TILES_A) + (3 * N_TILES_B))"
    before, after = fixture("old"), fixture("new")
    blobs[module] = before.replace(EXPORT["_protect_first_b1"](wait), wait)
    assert before != blobs[module]
    monkeypatch.setitem(
        EXPORT["GEMM_FILES"], module, hashlib.sha256(blobs[module]).hexdigest()
    )
    candidate, task = tmp_path / "reviewed", tmp_path / "zty_fp4_gemm"
    args = ["src", str(candidate), "--fp4-gemm", "reviewed", "--task", str(task)]
    with pytest.raises(ValueError, match="module digest"):
        EXPORT["main"](args)
    assert not candidate.exists() and not task.exists()
    monkeypatch.setitem(
        EXPORT["export_gemm"].__globals__,
        "GEMM_REVIEWED_SHA256",
        hashlib.sha256(after).hexdigest(),
    )
    EXPORT["main"](args)
    assert (task / "baseline" / module).read_bytes() == before
    assert (candidate / module).read_bytes() == after
    assert b"wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))" in after
    assert (candidate / "kernel.py").read_bytes() == (
        task / "baseline/kernel.py"
    ).read_bytes()
    with pytest.raises(ValueError, match="edit target"):
        EXPORT["_reviewed"](before + before, module, "zty_fp4_gemm_edits.json", "")


@pytest.mark.parametrize("reviewed", [False, True])
def test_bench_imports_intended_device_factory(tmp_path, monkeypatch, reviewed):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_gemm.py"))
    name = "reviewed" if reviewed else "runtime"
    static, alternate = tmp_path / "static", tmp_path / name
    for path in (static, alternate):
        (path / "kernels").mkdir(parents=True)
        (path / "kernels/__init__.py").write_text("")
        (path / EXPORT["GEMM_MODULE"]).write_text(
            f"def compile_fp4_gemm_4w(): return {path.name!r}\n"
        )
        (path / "kernel.py").write_text(
            "from kernels.fp4_gemm_4wave import compile_fp4_gemm_4w\n"
            "def run(): return compile_fp4_gemm_4w()\n"
        )
    with pytest.raises(ValueError, match="pinned export"):
        probe["load"](static, alternate, reviewed=reviewed)
    checked = []
    monkeypatch.setitem(
        probe["load"].__globals__, "_verify", lambda p, h: checked.append((p, h))
    )
    # Avoid leaving any modules from the fixture registered in the worker.
    with patch.dict(sys.modules):
        for key in list(sys.modules):
            if key == "kernels" or key.startswith("kernels."):
                del sys.modules[key]
        modules = probe["load"](static, alternate, reviewed=reviewed)
        assert checked == [(static, probe["STATIC"]), (alternate, probe[name.upper()])]
        assert modules["static"].run() == "static"
        assert modules[name].run() == ("reviewed" if reviewed else "static")
        with pytest.raises(ValueError, match="fresh Python process"):
            probe["load"](static, alternate, reviewed=reviewed)


@pytest.mark.parametrize(
    "extra",
    [
        ["--bm16", "ordered"],
        ["--task", "kimi_bm16"],
        ["--tuned"],
        ["--xcd"],
    ],
)
def test_gemm_incompatible_options(tmp_path, extra):
    with pytest.raises(SystemExit):
        EXPORT["main"](
            ["missing", str(tmp_path / "new"), "--fp4-gemm", "static", *extra]
        )
    assert not list(tmp_path.iterdir())


def test_fp4_gemm_packing_and_exact_reference():
    torch = pytest.importorskip("torch")
    cases = SimpleNamespace(**runpy.run_path(str(DEMO / "atom_cases.py")))
    # Independently map each output coordinate to a flat byte offset.
    b = torch.arange(32 * 128).view(32, 128)
    dest = cases.shuffle_b(b).flatten()
    for i in range(32):
        for j in range(128):
            idx = (i // 16 * 8 + j // 16) * 256 + (i % 16) * 16 + j % 16
            assert dest[idx] == b[i, j]
    s = torch.arange(64 * 16).reshape(64, 16)
    shuffled = cases.shuffle_scale(s).flatten()
    for i in range(64):
        for j in range(16):
            idx = (
                (i // 32 * 2 + j // 8) * 256
                + (j % 4) * 64
                + (i % 16) * 4
                + (j // 4 % 2) * 2
                + (i // 16 % 2)
            )
            assert shuffled[idx] == s[i, j]
    data = torch.tensor([[0xF1, 0xA7] * 16], dtype=torch.uint8)
    scales = torch.tensor([[126, 127]], dtype=torch.uint8)
    decoded = cases.decode(data, scales)
    assert decoded[0, :4].tolist() == [0.25, -3.0, 3.0, -0.5]
    assert decoded[0, 32:36].tolist() == [0.5, -6.0, 6.0, -1.0]
    args, out = cases.inputs((32, 64, 256), 52, torch.device("cpu"), check=True)
    assert out.dtype == torch.bfloat16 and out.shape == (32, 64)
    assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in args)
    other, _ = cases.inputs((32, 64, 256), 53, torch.device("cpu"))
    assert all(not torch.equal(a, b) for a, b in zip(args, other, strict=True))


@pytest.fixture
def wrapper(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []
    for name in ("flydsl", "flydsl.compiler", "kernels", "kernels.fp4_gemm_4wave"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    compiler = sys.modules["flydsl.compiler"]
    sys.modules["flydsl"].compiler = compiler

    def factory(**kwargs):
        calls.append(("factory", kwargs))
        return lambda *args: calls.append(("launch", args))

    def compile_once(launcher, *args):
        launcher(*args)
        return launcher

    sys.modules["kernels.fp4_gemm_4wave"].compile_fp4_gemm_4w = factory
    compiler.compile = compile_once
    stream = SimpleNamespace(cuda_stream=345)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(gcnArchName="gfx950"),
    )
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device: tensor(shape, dtype, device)
    )

    default_device = torch.device("cuda:0")

    def tensor(shape, dtype=torch.uint8, device=default_device):
        t = SimpleNamespace(
            shape=shape,
            dtype=dtype,
            ndim=len(shape),
            device=device,
            is_cuda=True,
            is_contiguous=lambda: True,
            data_ptr=lambda: 4096,
        )
        t.view = lambda dim: t
        return t

    def args(m=4096, n=8192, k=4096):
        return [tensor((r, k // d)) for r, d in ((m, 2), (n, 2), (m, 32), (n, 32))]

    run = runpy.run_path(str(DEMO / "kernel.py"))["run"]
    return SimpleNamespace(run=run, calls=calls, args=args, stream=stream)


@pytest.mark.parametrize("n", [256, 8192])
def test_gemm_compiles_once_and_rebinds_every_address(wrapper, n):
    first = wrapper.args(n=n)
    a = wrapper.run(*first)
    second = wrapper.args(n=n)
    b = wrapper.run(*second)
    assert a is not b and a.shape == b.shape == (4096, n)
    assert [kind for kind, _ in wrapper.calls] == ["factory", "launch", "launch"]
    assert wrapper.calls[0][1] == {"K": 4096, "MN": None if n == 256 else (4096, n)}
    for (_, launch), inputs, out in zip(
        wrapper.calls[1:], (first, second), (a, b), strict=True
    ):
        args = (*inputs[:2], out, *inputs[2:])
        assert all(x is y for x, y in zip(launch[:5], args, strict=True))
        assert launch[5:] == (4096, n, wrapper.stream)
    wrapper.stream.cuda_stream += 1
    wrapper.run(*second)
    assert wrapper.calls[-2][0] == "factory"


@pytest.mark.parametrize(
    "m,n,k",
    [
        (0, 512, 4096),
        (16384, 513, 4096),
        (16512, 256, 4096),
        (256, 256, 1024),
        (768, 8192, 2816),
        (512, 512, 16896),
    ],
)
def test_gemm_rejects_unsafe_tiles_before_launch(wrapper, m, n, k):
    with pytest.raises(ValueError, match="multiples"):
        wrapper.run(*wrapper.args(m, n, k))
    assert not wrapper.calls


@pytest.mark.parametrize(
    "attr,value",
    [
        ("dtype", "float"),
        ("device", "cuda:1"),
        ("shape", (8192, 127)),
        ("data_ptr", lambda: 4097),
        ("is_contiguous", lambda: False),
    ],
)
def test_gemm_rejects_wrong_scale_layout(wrapper, attr, value):
    args = wrapper.args()
    setattr(args[-1], attr, value)
    with pytest.raises(ValueError, match="aligned contiguous"):
        wrapper.run(*args)
    assert not wrapper.calls
