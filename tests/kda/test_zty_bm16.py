# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the scoped BM16 source transformation and ordered oracle."""

import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda.tasks import Task

ROOT = Path(__file__).resolve().parents[2] / "examples/rocm"
EXPORT = runpy.run_path(str(ROOT / "export_zty.py"))
MODULE = EXPORT["BM16_MODULE"]


@pytest.fixture
def pinned(monkeypatch):
    blobs = {
        "LICENSE": b"preserve the notice",
        "kimi_fp4_moe_16384.py": b"""
TOKEN=16384
MODEL_DIM=7168
INTER_DIM=512
EXPERTS=385
TOPK=9
_DLPACK_SAFE = ()
def _run_compiled(*args): pass
def _barrier(): pass
def _view_safe(t): return t
def _ptr_view_safe(t): return t
import aiter
""",
        EXPORT["BM16_HELPERS"]: b"""
MXFP4_BLOCK_M = 128
def _ptr_buffer_resource(): pass
def _dpp_xor_f32(): pass
""",
        MODULE: b'''
def compile_kimi_mxfp4_gemm2_atomic_bm16():
    out_nbytes = 128 * MODEL_DIM * 2
    name = "BM16_ATOMIC_NT_v11"
    def gemm2_atomic():
        if True:
            acc = compute_kt(acc, 1, 1, b1, a_scale1, b_scale1)
            if True:
                if True:
                    if True:
                        p = token_id * arith.constant(MODEL_DIM, type=i32)
                        llvm.AtomicRMWOp()
                    scf.YieldOp([])

        if_valid = scf.IfOp(do_gemm)
def kimi_mxfp4_gemm2_atomic_bm16(atomic_output):
    """Run the local FlyDSL BM16 atomic GEMM2."""
    if w2.element_size(): pass
def run_kimi_fp4_mxfp4_moe_small_bm16_flydsl_gemm1_aiter_gemm2(): pass
def run_kimi_fp4_mxfp4_moe_small_bm16_all_flydsl(): pass
def run_kimi_fp4_mxfp4_moe_small_bm16_flydsl_sort_aiter_gemm(): pass
''',
    }

    def read(cmd):
        revision, name = cmd[-1].split(":")
        assert cmd[3:5] == ["cat-file", "blob"]
        assert revision == EXPORT["REVISION"]
        assert name in blobs or name.startswith("kernels/")
        return blobs.get(name, b"")

    monkeypatch.setattr(subprocess, "check_output", read)
    for name in EXPORT["BM16_FILES"]:
        monkeypatch.setitem(
            EXPORT["BM16_FILES"], name, hashlib.sha256(blobs.get(name, b"")).hexdigest()
        )
    return blobs


def test_bm16_atomic_and_ordered_export(tmp_path, pinned):
    original = tmp_path / "original"
    ordered = tmp_path / "ordered"
    reference = tmp_path / "reference"
    task = tmp_path / "kimi_bm16"
    EXPORT["main"](["src", str(original), "--bm16", "atomic"])
    EXPORT["main"](
        ["src", str(ordered), "--bm16", "ordered", "--atom-reference", str(reference)]
    )
    EXPORT["export_moe_task"](tmp_path, task)
    assert Task.load(task, language="flydsl").name == "kimi_bm16"
    assert (task / "atom_cases.py").read_bytes() == (
        reference / "atom_cases.py"
    ).read_bytes()
    assert (task / "baseline" / MODULE).read_bytes() == (ordered / MODULE).read_bytes()
    for directory in [ordered, reference, original]:
        assert (directory / "LICENSE").read_bytes() == pinned["LICENSE"]
        assert "aiter" not in (directory / MODULE).read_text()
        assert "gpu.barrier()" in (directory / MODULE).read_text()
        assert "import aiter" not in (directory / "kimi_fp4_moe_16384.py").read_text()
        assert not (directory / EXPORT["MOE_MODULE"]).exists()
        for file in directory.rglob("*.py"):
            compile(file.read_bytes(), str(file), "exec")
    src = (ordered / MODULE).read_text()
    assert "packed >> arith.constant(24" in src and "llvm.StoreOp" in src
    assert "llvm.AtomicRMWOp" not in src and "BM16_KDA_SLOTS" in src
    assert "llvm.AtomicRMWOp" in (original / MODULE).read_text()
    assert "from .bm16_layout import validate" in (reference / "kernel.py").read_text()
    assert "from .atom_cases import make_cases" in (reference / "kernel.py").read_text()


@pytest.mark.parametrize(
    "args",
    [
        ["--bm16", "atomic", "--atom-reference", "ref"],
        ["--bm16", "atomic", "--moe-task", "kimi_bm16"],
        ["--bm16", "ordered", "--moe-task", "kimi_moe"],
        ["--bm16", "ordered", "--tuned"],
        ["--bm16", "ordered", "--xcd"],
        ["--bm16", "ordered", "--bm128-storemask"],
    ],
)
def test_reject_incompatible_bm16_mode_before_writing(tmp_path, args):
    with pytest.raises(SystemExit):
        EXPORT["main"](["missing", str(tmp_path / "candidate"), *args])
    assert not list(tmp_path.iterdir())


def test_reject_changed_atomic_epilogue(tmp_path, pinned, monkeypatch):
    pinned[MODULE] = pinned[MODULE].replace(b"llvm.AtomicRMWOp", b"changed")
    with pytest.raises(ValueError, match="unexpected zty_dev_moe blob"):
        EXPORT["export"](tmp_path, tmp_path / "untrusted", bm16="ordered")
    monkeypatch.setitem(
        EXPORT["BM16_FILES"], MODULE, hashlib.sha256(pinned[MODULE]).hexdigest()
    )
    with pytest.raises(ValueError, match="BM16 section"):
        EXPORT["export"](tmp_path, tmp_path / "untrusted", bm16="ordered")
    assert not (tmp_path / "untrusted").exists()


def test_reviewed_bm16_only_patches_the_candidate(tmp_path, pinned, monkeypatch):
    edits = json.loads((ROOT / "zty_bm16_edits.json").read_bytes())
    assert len(edits) == 10 and {e["path"] for e in edits} == {MODULE}
    # Put the actual edit anchors inside a string in the minimal test module.
    # The digest of this fixture must be refused until explicitly selected.
    old, new = ("\n".join(e[k] for e in edits).encode() for k in ("old", "new"))
    pinned[MODULE] = b"fixture = r'''\n" + old + b"\n'''\n" + pinned[MODULE]
    monkeypatch.setitem(
        EXPORT["BM16_FILES"], MODULE, hashlib.sha256(pinned[MODULE]).hexdigest()
    )
    output = tmp_path / "candidate"
    task = tmp_path / "kimi_bm16"
    argv = ["src", str(output), "--bm16", "reviewed", "--moe-task", str(task)]
    with pytest.raises(ValueError, match="module digest"):
        EXPORT["main"](argv)
    assert not output.exists() and not task.exists()
    ordered = tmp_path / "ordered"
    EXPORT["main"](["src", str(ordered), "--bm16", "ordered"])
    before = (ordered / MODULE).read_bytes()
    after = before.replace(old, new)
    assert before != after
    monkeypatch.setitem(
        EXPORT["_bm16"].__globals__,
        "BM16_REVIEWED_SHA256",
        hashlib.sha256(after).hexdigest(),
    )
    EXPORT["main"](argv)
    assert (output / MODULE).read_bytes() == after
    assert (task / "baseline" / MODULE).read_bytes() == before
    for name in ("kernel.py", "bm16_layout.py", "LICENSE"):
        assert (output / name).read_bytes() == (ordered / name).read_bytes()
    with pytest.raises(ValueError, match="edit target"):
        EXPORT["_reviewed"](after, MODULE, "zty_bm16_edits.json", "")


def test_ordered_agent_probe_checks_jit_keys_and_times_same_code(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_bm16.py"))
    mod = SimpleNamespace(
        compile_kimi_mxfp4_sort_zero_init_bm16=lambda: SimpleNamespace(
            manager_key="same"
        )
    )
    with pytest.raises(ValueError, match="distinct FlyDSL"):
        probe["_review_keys"]({"ordered": mod, "reviewed": mod})

    def measure(torch, device, fn, args, *, graph, **kw):
        return [fn + int(graph)] * kw["iters"]

    monkeypatch.setattr(probe["hip_timer"], "time_reference", measure)
    report = probe["_review_timing"]({"ordered": 2, "reviewed": 1}, (), "cpu", 0, False)
    assert report["ratios"] == {
        "repeat": {"graph": 1.0, "eager": 1.0},
        "reviewed": {"graph": 1.5, "eager": 2.0},
    }
    assert len(report["samples_ms"]["repeat"]["graph"]) == 12


def test_ordered_oracle_respects_slots_and_rounding():
    torch = pytest.importorskip("torch")
    cases = runpy.run_path(str(ROOT / "kimi_bm16/atom_cases.py"))
    oracle = SimpleNamespace(
        decode=lambda matrix, scales: matrix, requantize=lambda x: x.float()
    )
    # Every gate is 1 and every up value is 1. Pick weights so that a
    # running BF16 sum would lose a unit before the cancelling projection.
    x = torch.ones((1, 1), dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0, 2]], dtype=torch.int32)
    weights = torch.tensor([[512.0, 1.0, -256.0]])
    first = torch.ones((3, 2, 1))
    second = torch.tensor([1.0, 1.0, 2.0]).reshape(3, 1, 1) / torch.nn.functional.silu(
        torch.tensor(1.0)
    )
    expected = cases["reference"](
        oracle,
        (x, None, None, ids, weights, None, None),
        ((first, first), (second, second)),
    )
    assert torch.equal(expected, x)


def test_probe_isolates_routes_and_restores_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_bm16.py"))
    weights = torch.tensor([[512.0, 1.0, -512.0], [0.0, 2.0, -1.0]])
    original = weights.clone()
    out = torch.empty((2, 1), dtype=torch.bfloat16)
    calls = []

    def replay():
        calls.append(weights.clone())
        out.copy_(weights.sum(1, keepdim=True))

    graph = SimpleNamespace(replay=replay)
    result = probe["_slot_sum"](graph, out, weights)
    assert torch.equal(result, torch.ones_like(out))
    assert torch.equal(weights, original)
    assert torch.equal(torch.stack(calls).sum(0), original)
    for i, w in enumerate(calls):
        assert torch.equal(w[:, i], original[:, i])
        assert w.count_nonzero() == original[:, i].count_nonzero()


@pytest.mark.parametrize("n", (4, 8, 16, 32, 64, 128))
def test_timed_ids_change_routing_but_match_expert_work(n):
    torch = pytest.importorskip("torch")
    route = runpy.run_path(str(ROOT / "kimi_bm16/eval.py"))["_timed_ids"]
    entry = {"id": f"t{n}", "suite": "official", "axes": {"tokens": n}}
    counts = []
    ids = []
    for sample in (-1000, -3, 6):
        selected = route({**entry, "_sample_index": sample}, "cpu")
        assert selected.shape == (n, 8) and selected.dtype == torch.int32
        assert selected.min() >= 0 and selected.max() < 384
        assert torch.all(selected.sort(dim=1).values.diff() > 0)
        assert all(not torch.equal(selected, other) for other in ids)
        ids.append(selected)
        counts.append(torch.bincount(selected.flatten(), minlength=384).sort().values)
    assert all(torch.equal(counts[0], c) for c in counts[1:])
