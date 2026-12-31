# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the zty large-prefill sorting contract on CPU."""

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


@pytest.mark.parametrize("mode", ["serial", "bitmask", "dynamic"])
def test_sort_launch_arguments_and_stream_cache(monkeypatch, tmp_path, mode):
    torch = pytest.importorskip("torch")
    bitmask = mode != "serial"
    dynamic = mode == "dynamic"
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
    entry = DEMO / "kernel.py"
    if bitmask:
        device, source = EXPORT["_bitmask_sort"](
            _pinned_scan(), entry.read_bytes(), dynamic=dynamic
        )
        assert b"UniversalAtomicOr" in device and b"atomic_or(" not in device
        assert b"from aiter" not in device and b"import aiter" not in device
        assert device.count(b"test scan marker") == 1
        assert device.count(b"index < n * fx.Int32(K)") == (2 if dynamic else 0)
        assert device.count(b"zty_dyn_") == (3 if dynamic else 0)
        entry = tmp_path / "kernel.py"
        entry.write_bytes(source)
    run = runpy.run_path(str(entry))["run"]

    def tensor(shape, dtype):
        return SimpleNamespace(
            ndim=2,
            shape=shape,
            dtype=dtype,
            device=torch.device("cuda:0"),
            is_cuda=True,
            data_ptr=lambda: 4096,
            is_contiguous=lambda: True,
            new_empty=lambda n: SimpleNamespace(length=n),
            new_full=lambda shape, value: object(),
            new_zeros=lambda n: object(),
        )

    def args(n, k):
        return tensor((n, k), torch.int32), tensor((n, k), torch.float32)

    bad = [(0, 16), (-1, 9), (16384, 8), (16385, 9)]
    if not dynamic:
        bad.append((12288, 16))
    for shape in bad:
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
            assert call[0] is ids and call[1 if bitmask else 2] is weights
            assert all(a is b for a, b in zip(out, call[3:7], strict=True))
            if bitmask:
                assert call[7:] == ((n, stream) if dynamic else (stream,))
                assert builds[-1] == {"num_experts": e, "topk": k, "tokens": n}
                continue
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
    last = launches[1]
    stream = SimpleNamespace(cuda_stream=23)
    run(*args(8192, 16))
    assert len(builds) == (4 if bitmask else 5)
    assert launches[-1][-1] is stream
    if bitmask:
        assert last[2] is not launches[-1][2]  # Fresh device workspace.
    if dynamic:
        # Cross bucket boundaries in both directions, including a partial
        # tile after an earlier launch filled the same entire bucket.
        for k, e in ((16, 896), (9, 385)):
            for n, capacity in (
                (1, 2048),
                (2048, 2048),
                (2049, 4096),
                (4097, 8192),
                (8193, 16384),
                (12288, 16384),
                (4096, 4096),
                (31, 2048),
            ):
                ids, weights = args(n, k)
                result = run(ids, weights)
                call = launches[-1]
                assert call[0] is ids and call[1] is weights
                assert call[2].length == 2 * (capacity // 32) * e + e
                assert call[7:] == (n, stream)
                tiles = n * k // 32 + e
                assert [t.length for t in result] == [32 * tiles, 32 * tiles, tiles, 2]
        assert len(builds) == 8
        assert {(b["topk"], b["tokens"]) for b in builds} == {
            (k, t) for k in (9, 16) for t in (2048, 4096, 8192, 16384)
        }


@pytest.mark.parametrize(("k", "e"), [(9, 385), (16, 896)])
def test_dynamic_padding_fits_and_every_tail_element_has_a_writer(k, e):
    for n in range(1, 16385):
        groups = max(2048, 1 << (n - 1).bit_length()) // 32
        rows = (n * k // 32 + e) * 32
        # A distinct pick per expert and token means no expert needs
        # more than 512 tiles. Each expert can add at most 31 pad rows.
        assert (n + 31) // 32 <= groups <= 512
        assert n * k + 31 * e <= rows <= n * k + groups * 512


def _pinned_scan():
    return (
        b'# Original notice\n"""MoE token sorting kernel"""\n'
        b"# DPP constants for prefix sum\n# test scan marker\n"
        b"@flyc.jit\ndef _zero_moe_buf_grid_stride(): pass\n"
    )


def test_bitmask_sort_preserves_upstream_notice_and_host_checks():
    host = (DEMO / "kernel.py").read_bytes()
    original = _pinned_scan()
    device, entry = EXPORT["_bitmask_sort"](original, host)
    assert device.startswith(b"# Original notice")
    assert b"_zero_moe_buf_grid_stride" not in device
    assert entry.startswith(host.split(b"    mesh =", 1)[0])
    assert b"2 * (n // 32) * e + e" in entry
    with pytest.raises(ValueError, match="sort section"):
        EXPORT["_bitmask_sort"](original + original, host)
    with pytest.raises(ValueError, match="bitmask template"):
        EXPORT["_bitmask_sort"](original, host + host)


@pytest.mark.parametrize("mode", EXPORT["DYNAMIC_EDITS"])
def test_dynamic_replay_preserves_unselected_stages(mode, tmp_path, monkeypatch):
    module = EXPORT["SORT_MODULE"]
    export = EXPORT["export_sort"]
    pinned = {module: _pinned_scan(), "LICENSE": b"license", "kernels/__init__.py": b""}
    monkeypatch.setitem(export.__globals__, "_pinned", lambda *args: pinned.copy())
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    export(tmp_path, base, "dynamic")
    # A stub scan exercises the rejection path even without the upstream Git tree.
    with pytest.raises(ValueError, match="module digest"):
        export(tmp_path, candidate, mode)
    assert not candidate.exists()
    before = (base / module).read_text()
    after = before
    stages = []
    current = mode
    while current != "dynamic":
        stages.append(current)
        current = EXPORT["DYNAMIC_EDITS"][current][0]
    for name in reversed(stages):
        parent, stage, _ = EXPORT["DYNAMIC_EDITS"][name]
        changes = json.loads((ROOT / f"zty_dynamic_{stage}_edits.json").read_bytes())
        for edit in changes:
            assert edit["path"] == module and after.count(edit["old"]) == 1
            after = after.replace(edit["old"], edit["new"])
        digest = hashlib.sha256(after.encode()).hexdigest()
        monkeypatch.setitem(EXPORT["DYNAMIC_EDITS"], name, (parent, stage, digest))
    assert after != before
    assert (
        before.split("    def count_masks")[0] == after.split("    def count_masks")[0]
    )
    if mode.endswith("-scatter"):
        assert (
            before.split("    def scatter_masks")[0]
            == after.split("    def scatter_masks")[0]
        )
    elif mode.endswith("-counts"):
        assert (
            before.split("    def scatter_masks")[1]
            == after.split("    def scatter_masks")[1]
        )
    assert before.rsplit("    @flyc.jit", 1)[1] == after.rsplit("    @flyc.jit", 1)[1]
    export(tmp_path, candidate, mode)
    assert (candidate / module).read_text() == after
    assert (candidate / "kernel.py").read_bytes() == (base / "kernel.py").read_bytes()
    compile(after, module, "exec")


@pytest.mark.parametrize("experts", [385, 896])
def test_dynamic_count_groups_cover_all_experts_once(experts):
    # Only the 896-expert layout permits aligned four-word loads. The
    # workgroup permutation gives each of the eight XCDs whole cache lines.
    width = 4 if experts % 4 == 0 else 1
    groups = experts // width
    lines, extra = divmod(experts // 32, 8)
    seen = []
    for block in range(experts):
        slot, xcd = divmod(block, 8)
        count = (lines + (xcd < extra)) * (32 // width)
        start = (xcd * lines + min(xcd, extra)) * (32 // width)
        group = start + slot if slot < count else groups
        if experts % 32:
            group = block
        if group < groups:
            seen.extend(group * width + j for j in range(width))
    assert sorted(seen) == list(range(experts))
    # Distinct picks cap each count at the actual token count, even when
    # all tokens choose the same two experts. The paired scan cannot carry.
    assert 16384 * (1 + (1 << 16)) < 1 << 31


@pytest.mark.parametrize(("experts", "k"), [(385, 9), (896, 16)])
def test_dynamic_scatter_fields_are_disjoint(experts, k):
    # One workgroup handles 32 tokens. No low-bit carry may change an
    # expert's global padded offset. Both fields fit signed int32.
    assert k * 32 < 1 << 10
    assert ((16384 * k + 32 * experts) << 10) + k * 32 < 1 << 31
    for token in (0, 31, 32, 8192, 16383):
        for slot in range(k):
            for expert in (0, 1, experts - 1):
                code = (slot << 24) | (expert << 14) | token
                assert code >> 14 & 1023 == expert
                assert code & -16760833 == (slot << 24) | token


def test_replay_multifile_sort_edits_and_reject_partial_or_ambiguous_changes(
    tmp_path, monkeypatch
):
    edited = EXPORT["_replay"]
    monkeypatch.setitem(edited.__globals__, "ROOT", tmp_path)
    package = {"kernel.py": b"import old", "sort.py": b"aaa", "LICENSE": b"abc"}
    result = {**package, "kernel.py": b"import new", "sort.py": b"fixed"}
    expected = {
        name: hashlib.sha256(result[name]).hexdigest()
        for name in ("kernel.py", "sort.py")
    }
    path = tmp_path / "edits.json"
    edits = [
        {"path": "kernel.py", "old": "old", "new": "new"},
        {"path": "sort.py", "old": "aaa", "new": "fixed"},
    ]
    path.write_text(json.dumps(edits))
    assert edited(package, path.name, expected) == result
    assert package["kernel.py"] == b"import old"
    path.write_text(json.dumps(edits[:1]))
    with pytest.raises(ValueError, match="digest"):
        edited(package, path.name, expected)
    for name, old in (("sort.py", "aa"), ("LICENSE", "abc"), ("kernel.py", "")):
        path.write_text(json.dumps([{"path": name, "old": old, "new": "x"}]))
        with pytest.raises(ValueError, match="edit target"):
            edited(package, path.name, expected)


@pytest.mark.parametrize(
    "mode", ["parallel", "reviewed", "bitmask", "dynamic", *EXPORT["DYNAMIC_EDITS"]]
)
def test_bench_resolves_the_intended_sorter(mode, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_sort.py"))
    serial, other = tmp_path / "serial", tmp_path / mode
    for root in (serial, other):
        (root / "kernels").mkdir(parents=True)
        (root / "kernels/__init__.py").write_text("")
        (root / EXPORT["SORT_MODULE"]).write_text(
            f"def _compile_moe_sorting_multiphase(): return {root.name!r}\n"
        )
        (root / "kernel.py").write_text(
            "from kernels.moe_sorting_kernel import _compile_moe_sorting_multiphase\n"
            "def run(): return _compile_moe_sorting_multiphase()\n"
        )
    with pytest.raises(ValueError, match="pinned export"):
        probe["load"](serial, other, mode)
    checks = []
    monkeypatch.setitem(
        probe["load"].__globals__, "_verify", lambda p, h: checks.append((p, h))
    )
    with patch.dict(sys.modules):
        for key in list(sys.modules):
            if key == "kernels" or key.startswith("kernels."):
                del sys.modules[key]
        modules = probe["load"](serial, other, mode)
        assert checks == [(other, probe["DIGESTS"][mode]), (serial, probe["SERIAL"])]
        assert modules["serial"].run() == "serial"
        assert modules[mode].run() == mode
        with pytest.raises(ValueError, match="fresh Python process"):
            probe["load"](serial, other, mode)
    if mode in EXPORT["DYNAMIC_EDITS"]:
        with patch.dict(sys.modules):
            for key in list(sys.modules):
                if key == "kernels" or key.startswith("kernels."):
                    del sys.modules[key]
            dynamic = tmp_path / "dynamic"
            serial.rename(dynamic)
            with pytest.raises(ValueError, match="dynamic baseline"):
                probe["load"](None, other, "dynamic", dynamic_base=dynamic)
            modules = probe["load"](None, other, mode, dynamic_base=dynamic)
            assert checks[-1] == (dynamic, probe["DYNAMIC"])
            assert modules["dynamic"].run() == "serial"
            assert modules[mode].run() == mode


def test_bench_checks_signed_zero_and_unused_capacity(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_sort.py"))
    ids, weights = probe["stress"]((64, 16), 348, "cpu", "skewed")
    assert torch.all(ids[:, -1] == 895)
    assert torch.all(torch.signbit(weights[::3, -1]))
    ref = probe["cases"].oracle(ids, weights)
    n = ref[3][0].item()
    got = tuple(x.clone() for x in ref)
    got[0][-1] = 0
    probe["check"]("aiter", got, ref, "control", n)
    with pytest.raises(ValueError, match="output 0"):
        probe["check"]("bitmask", got, ref, "unused capacity", n)
    got[1][n - 64] = 0.0
    with pytest.raises(ValueError, match="output 1"):
        probe["check"]("aiter", got, ref, "signed zero", n)
    ref = probe["cases"].oracle(ids[:-1], weights[:-1])
    n = ref[3][0].item()
    trimmed = probe["valid_prefix"](ref, len(ref[2]) * 32)
    for mode in probe["DYNAMIC_MODES"]:
        probe["check"](mode, trimmed, ref, "partial tile", n)
        with pytest.raises(ValueError, match="output 0"):
            probe["check"](mode, ref, ref, "excess rows", n)
    ids, weights = probe["stress"]((64, 16), 138, "cpu", "biased")
    assert torch.all((0 <= ids) & (ids < 896))
    assert torch.all(ids.sort(dim=1).values.diff(dim=1) > 0)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(64))


def test_fleet_dynamic_dispatch_covers_each_token_group_and_expert():
    # Count reads aligned quads in 896-column rows. The 385-column layout
    # retains its scalar path. No packed 16-bit sum can carry at this limit.
    quads = 896 // 4
    starts = [4 * ((b % 8) * (quads // 8) + b // 8) for b in range(quads)]
    assert sorted(starts) == list(range(0, 896, 4))
    assert (16384 | (16384 << 16)) < 2**31
    # Every possible ceiling of tokens / 32, including all bucket tails.
    for count in range(1, 513):
        groups = max(64, 1 << (count - 1).bit_length())
        chunk = (count + 7) // 8
        active, padding = [], []
        for block in range(groups):
            local, xcd = divmod(block, 8)
            padding.append(xcd * (groups // 8) + local)
            if local < chunk:
                group = xcd * chunk + local
                assert group < groups
                if group < count:
                    active.append(group)
        assert sorted(active) == list(range(count))
        assert sorted(padding) == list(range(groups))


def test_scalar_count_control_cannot_be_scored(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_sort.py"))
    counts = "dynamic-fleet-counts"
    digest = probe["REVIEWED_DYNAMIC"][counts]
    compare = probe["timing_pair"]
    for mode in (counts, probe["CANDIDATE"]):
        identical = {"dynamic": "same", mode: "same"}
        distinct = {**identical, mode: "other"}
        assert not compare(identical, (2048, 9), digest)
        assert not compare(distinct, (1, 9), digest)
        assert compare(distinct, (16384, 16), digest)
        with pytest.raises(ValueError, match="missing"):
            compare({**identical, mode: ""}, (1, 9), digest)
        with pytest.raises(ValueError, match="distinct"):
            compare(identical, (2048, 16), digest)
        with pytest.raises(ValueError, match="distinct"):
            compare(identical, (1, 9), "a" * 64)
    with pytest.raises(ValueError, match="distinct"):
        compare({"serial": "k", counts: "k"}, (1, 9), digest)


def test_candidate_replaces_only_pinned_dynamic_device(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(ROOT))
    probe = runpy.run_path(str(ROOT / "bench_zty_sort.py"))
    mode = probe["CANDIDATE"]
    load = probe["load"]
    roots = [tmp_path / name for name in ("base", "proposal")]
    hashes = []
    for root in roots:
        (root / "kernels").mkdir(parents=True)
        (root / "LICENSE").write_text("license")
        (root / "kernels/__init__.py").write_text("")
        (root / "kernel.py").write_text(
            "from kernels.moe_sorting_kernel import _compile_moe_sorting_multiphase\n"
            "def run(): return _compile_moe_sorting_multiphase()\n"
        )
        (root / EXPORT["SORT_MODULE"]).write_text(
            f"def _compile_moe_sorting_multiphase(): return {root.name!r}\n"
        )
        sha = hashlib.sha256()
        for path in sorted(root.rglob("*.py")):
            sha.update(
                f"solution/{path.relative_to(root)}\0".encode()
                + path.read_bytes()
                + b"\0"
            )
        hashes.append(sha.hexdigest())
    base, other = roots
    digest = hashes[1]
    monkeypatch.setitem(load.__globals__, "DYNAMIC", hashes[0])
    with pytest.raises(ValueError, match="requires"):
        load(None, other, mode, digest=digest)
    for bad in (None, "invalid", hashes[0], "0" * 64):
        with pytest.raises(ValueError, match="pin"):
            load(None, other, mode, dynamic_base=base, digest=bad)
    with pytest.raises(ValueError, match="override"):
        load(None, other, "dynamic-combined", dynamic_base=base, digest=digest)
    with patch.dict(sys.modules):
        for key in list(sys.modules):
            if key == "kernels" or key.startswith("kernels."):
                del sys.modules[key]
        mods = load(None, other, mode, dynamic_base=base, digest=digest)
        assert mods["dynamic"].run() == "base"
        assert mods[mode].run() == "proposal"
    (other / "untracked").symlink_to(base)
    with pytest.raises(ValueError, match="unsafe"):
        load(None, other, mode, dynamic_base=base, digest=digest)
    (other / "untracked").unlink()
    (other / "LICENSE").write_text("changed")
    with pytest.raises(ValueError, match="device change"):
        load(None, other, mode, dynamic_base=base, digest=digest)
