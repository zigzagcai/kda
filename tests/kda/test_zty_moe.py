# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the full-MoE probe's independent reference without ROCm or FlyDSL."""

import runpy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
probe = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/rocm/bench_zty_moe.py")
)


@pytest.fixture
def xcd(monkeypatch):
    demo = Path(__file__).resolve().parents[2] / "examples/rocm"
    monkeypatch.syspath_prepend(str(demo))
    return runpy.run_path(str(demo / "bench_zty_xcd.py"))


@pytest.mark.parametrize(
    "block_m,concentrated,padded",
    [(96, 1539, 1916), (128, 1152, 1533), (192, 774, 1150)],
)
def test_xcd_route_extremes_preserve_unique_valid_ids(
    xcd, block_m, concentrated, padded
):
    assert xcd["route_blocks"](block_m) == (concentrated, padded)
    for blocks in (concentrated, padded):
        ids = xcd["extreme_routes"](blocks, "cpu", block_m)
        assert ids.shape == (16384, 8) and ids.dtype == torch.int32
        assert ids.min() >= 0 and ids.max() < 384
        assert torch.all(torch.diff(ids.sort(dim=1).values, dim=1) > 0)
        counts = torch.bincount(ids.flatten(), minlength=384)
        assert (counts > 0).sum() == (8 if blocks == concentrated else 384)
        shared = (16384 + block_m - 1) // block_m
        assert ((counts + block_m - 1) // block_m).sum().item() + shared == blocks
    with pytest.raises(ValueError, match="sorted blocks"):
        xcd["extreme_routes"](padded + 1, "cpu", block_m)


def test_pointer_tiles_use_distinct_pinned_exports(xcd, tmp_path):
    tiles = xcd["MOE_TILES"]
    assert sorted(tiles) == sorted(xcd["TILE_DIGESTS"])
    assert len(set(xcd["TILE_DIGESTS"].values())) == len(tiles) == 5
    for tile in tiles:
        assert xcd["_selected"]({"baseline": None, tile: None}) == tile
        with pytest.raises(ValueError, match="pinned export"):
            xcd["_implementations"](tmp_path, tmp_path, moe_tiles=tile)
        with pytest.raises(ValueError, match="baseline alone"):
            xcd["_implementations"](tmp_path, tmp_path, tmp_path, moe_tiles=tile)


def test_xcd_check_rejects_stale_code_or_reused_jit_keys(xcd, tmp_path):
    from types import SimpleNamespace

    (tmp_path / "kernel.py").write_text("raise AssertionError('should never import')")
    with pytest.raises(ValueError, match="pinned export"):
        xcd["_implementations"](tmp_path, tmp_path)
    with pytest.raises(ValueError, match="--bm128-storemask"):
        xcd["_implementations"](tmp_path, tmp_path, reviewed=tmp_path)
    module = SimpleNamespace(
        compile_kimi_mxfp4_gemm1_16384=lambda: SimpleNamespace(manager_key="a")
    )
    with pytest.raises(ValueError, match="distinct FlyDSL"):
        xcd["_keys"]((module, module))
    other = SimpleNamespace(
        compile_kimi_mxfp4_gemm1_16384=lambda: SimpleNamespace(manager_key="b")
    )
    with pytest.raises(ValueError, match="distinct FlyDSL"):
        xcd["_keys"]((module, other, other))


@pytest.mark.parametrize(
    ("extra", "repeat", "selected"),
    [
        ({}, 4, 2.0),
        ({"skip_padding": 1.0}, 2, 1.0),
        ({"storemask": 4.0}, 2, 4.0),
        ({"storemask": 4.0, "skip_padding": 1.0}, 1, 4.0),
        ({"storemask": 4.0, "bm128_reviewed": 1.5}, 1, 1.5),
        ({"storemask": 4.0, "skip_padding": 1.0, "bm128_reviewed": 1.5}, 1, 1.5),
    ],
)
def test_xcd_rotates_all_orders_and_compares_to_each_control(
    xcd, monkeypatch, extra, repeat, selected
):
    import itertools
    from collections import Counter

    calls = {True: [], False: []}

    def measure(torch, device, fn, args, *, graph, **kw):
        calls[graph].append(fn)
        return [fn] * kw["iters"]

    monkeypatch.setattr(xcd["hip_timer"], "time_reference", measure)
    functions = {"baseline": 3.0, "xcd": 2.0, **extra}
    result = xcd["_timings"](functions, (), "cpu", 5, True)
    for mode, graph in (("graph", True), ("eager", False)):
        assert result["speedup"][mode] == 3 / selected
        for name in ("xcd", "skip_padding", "storemask"):
            key = f"speedup_over_{name}"
            if name in functions and functions[name] != selected:
                assert result[key][mode] == functions[name] / selected
            else:
                assert key not in result
        orders = Counter(itertools.batched(calls[graph], len(functions)))
        assert orders == dict.fromkeys(
            itertools.permutations(functions.values()), repeat
        )


def test_mxfp4_nibble_order_scales_and_ties():
    packed = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 4)
    decoded = probe["decode"](packed.byte(), torch.tensor([127, 128]))
    positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    block = torch.cat([positive, -positive] * 2)
    assert torch.equal(decoded, torch.cat((block, block * 2)))

    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 4)
    expected = torch.tensor([0, 1, 1, 2, 2, 4, 4, 6] * 4)
    values = torch.stack((x, -x * 2, torch.zeros_like(x)))
    assert torch.equal(
        probe["requantize"](values),
        torch.stack((expected, -expected * 2, torch.zeros_like(expected))),
    )


@pytest.mark.parametrize("gate_up", [False, True])
def test_preshuffle_tiles_and_paired_scales(gate_up):
    # Integer labels distinguish every element in two experts.
    q = torch.arange(2 * 128 * 128).view(2, 128, 128)
    s = torch.arange(2 * 128 * 8).view(2, 128, 8)
    w, scales = probe["preshuffle"](q, s, gate_up=gate_up)
    assert torch.equal(w.flatten().sort().values, q.flatten())
    assert torch.equal(scales.flatten().sort().values, s.flatten())
    assert torch.equal(w[1].flatten()[:256].view(16, 16), q[1, :16, :16])
    # Each pair corresponds to gate/up rows or to the two consecutive
    # 16-row blocks of the down projection.
    second = 64 if gate_up else 16
    assert torch.equal(w[1].flatten()[2048:2064], q[1, second, :16])
    assert torch.equal(
        scales[1].flatten()[:4], s[1, [0, second, 0, second], [0, 0, 4, 4]]
    )


def test_reference_routes_and_empty_expert():
    # Identity projections give round_fp4(silu(1) * 1) = 0.75.
    diag = 2 * torch.eye(32, dtype=torch.uint8)
    one = diag[:, ::2] | (diag[:, 1::2] << 4)
    first = (one.repeat(3, 2, 1), torch.full((3, 64, 1), 127, dtype=torch.uint8))
    second = (one.repeat(3, 1, 1), torch.full((3, 32, 1), 127, dtype=torch.uint8))
    second[1][2] += 1
    x = torch.ones((2, 32), dtype=torch.bfloat16)
    actual = probe["reference"](
        x,
        torch.tensor([[2, 0], [0, 2]]),
        torch.tensor([[1.0, 0.25], [0.5, 1.0]]),
        first,
        second,
    )
    expected = torch.tensor([[1.6875], [1.875]], dtype=torch.bfloat16).expand_as(x)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    assert probe["check_reference"](actual, expected)["different_elements"] == 0
    for wrong in (actual.float(), actual[:1], -actual, actual * float("nan")):
        with pytest.raises(ValueError):
            probe["check_reference"](wrong, expected)


def test_atom_cases_keep_fresh_seeded_input_sets(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []

    def inputs(seed, device, balanced):
        calls.append((seed, device, balanced))
        scales = torch.arange(6, dtype=torch.uint8).view(1, 2, 3)
        return (seed, balanced, scales, scales.clone()), None

    monkeypatch.setitem(sys.modules, "test_zty.oracle", SimpleNamespace(inputs=inputs))
    source = (
        Path(__file__).resolve().parents[2] / "examples/rocm/kimi_moe/atom_cases.py"
    )
    case = runpy.run_path(str(source), run_name="test_zty.atom_cases")
    seed = torch.initial_seed()
    cases = case["make_cases"](SimpleNamespace(run=lambda *args: args), {})
    focus, guard = cases["focus"](), cases["guard"]()
    assert calls == [
        (seed, torch.device("cuda:0"), False),
        (seed + 1, torch.device("cuda:0"), True),
    ]
    assert focus[:2] == (seed, False) and guard[:2] == (seed + 1, True)
    for i in (2, 3):
        assert focus[i].shape == (1, 2, 3) and guard[i].shape == (6,)
        assert torch.equal(focus[i].flatten(), guard[i])
        assert cases["guard"]()[i] is guard[i]
