# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a trusted sort export with the serial zty path or serving AITER."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from bench_zty_gemm import _module
from bench_zty_xcd import _interleaved, _verify
from zty_moe_sort import atom_cases as cases

from kda.harness import hip_timer, rocm

SERIAL = "a9ea03dc133a86504d2364858623acc4b51f28f97647a4d0bab55b19d71fefd4"
PARALLEL = "cb58e7f7a05f43c830eea8c6083fc99d43e2636941e716c7bf31949fce13a506"
REVIEWED = "c91c5c395eae52408932538b13f9f21c69560cc2e16171e411473eb217082017"
BITMASK = "cdf40dad5523ef4c6e246a64ef6cabf870003e7d920ade1b0d073fadbff23004"
DYNAMIC = "a1479404b8fe0a3eccccf9dfc4ab7c837041563a43b6c3a89c163d053402b7d2"
DIGESTS = {
    "parallel": PARALLEL,
    "bitmask": BITMASK,
    "dynamic": DYNAMIC,
    "reviewed": REVIEWED,
}
LENGTHS = (
    1,
    31,
    32,
    33,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    8191,
    8192,
    8193,
    12288,
    16291,
    16383,
    16384,
)


def aiter_sort(ids, weights):
    from aiter.fused_moe import moe_sorting

    e = 896 if ids.shape[1] == 16 else 385
    return moe_sorting(
        ids,
        weights,
        e,
        3584,
        torch.bfloat16,
        block_size=32,
        expert_mask=None,
        num_local_tokens=None,
        accumulate=False,
    )[:4]


def load(serial, alternate, mode):
    _verify(alternate, DIGESTS[mode])
    if serial is not None:
        _verify(serial, SERIAL)
    elif mode not in ("bitmask", "dynamic"):
        raise ValueError("the AITER comparison uses a portable bitmask export")
    if any(n == "kernels" or n.startswith("kernels.") for n in sys.modules):
        raise ValueError("start with a fresh Python process")
    sys.path.insert(0, str(serial or alternate))
    try:
        modules = {}
        if serial is not None:
            modules["serial"] = _module("sort_serial", serial / "kernel.py")
        else:
            modules["aiter"] = SimpleNamespace(run=aiter_sort)
        other = _module("sort_" + mode, alternate / "kernel.py")
        if serial is not None:
            # Avoid silently reusing the baseline's absolute kernels import.
            device = _module(
                "kernels.sort_" + mode, alternate / "kernels/moe_sorting_kernel.py"
            )
            other._compile_moe_sorting_multiphase = (
                device._compile_moe_sorting_multiphase
            )
        modules[mode] = other
        return modules
    finally:
        sys.path.pop(0)


def stress(shape, seed, dev, pattern):
    n, k = shape
    if pattern == "skewed":
        e = 896 if k == 16 else 385
        kwargs = {
            "device": dev,
            "generator": torch.Generator(device=dev).manual_seed(seed),
        }
        # One always-on expert plus a biased top-(K-1).
        scores = torch.randn(n, e - 1, **kwargs) + 2 * torch.randn(e - 1, **kwargs)
        ids = scores.topk(k - 1).indices.int()
        ids = torch.cat((ids, ids.new_full((n, 1), e - 1)), dim=1)
        weights = torch.randn(n, k, **kwargs)
        weights[::3, -1] = -0.0
        return ids, weights
    return cases.inputs(shape, seed, dev, pattern=pattern)


def valid_prefix(vectors, rows):
    return tuple(
        t[:n] for t, n in zip(vectors, (rows, rows, rows // 32, 2), strict=True)
    )


def check(name, got, expected, label, rows):
    # AITER leaves allocation capacity beyond the padded counts unspecified.
    # All KDA exports additionally promise to initialize this entire tail.
    if name == "aiter":
        got, expected = valid_prefix(got, rows), valid_prefix(expected, rows)
    elif name == "dynamic":
        # The reference has up to 31 extra slots beyond the last full tile.
        expected = valid_prefix(expected, len(expected[2]) * 32)
    same(got, expected, name + " " + label)


def same(got, expected, label):
    for i, (a, b) in enumerate(zip(got, expected, strict=True)):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or a.device != b.device
            or not a.is_contiguous()
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        ):
            raise ValueError(f"{label} differs at output {i}")


def exercise(modules, shape, dev, index, seed, replays):
    original = cases.inputs(shape, seed, dev)
    args = tuple(t.clone() for t in original)
    ref = cases.oracle(*original)
    graphs, keys = {}, {}
    n, k = shape
    for name, mod in modules.items():
        check(name, mod.run(*args), ref, "first launch", ref[3][0].item())
        if "serial" in modules or (name == "dynamic" and "aiter" not in modules):
            factory = mod._compile_moe_sorting_multiphase
            options = {"tokens": n} if name in ("bitmask", "reviewed") else {}
            if name == "dynamic":
                options["tokens"] = max(2048, 1 << (n - 1).bit_length())
            keys[name] = factory(
                num_experts=896 if k == 16 else 385, topk=k, **options
            ).manager_key
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(dev)):
            outputs = mod.run(*args)
        graphs[name] = graph, outputs
    if "serial" in modules and (
        not all(keys.values()) or len(set(keys.values())) != len(modules)
    ):
        raise ValueError("sorters did not use distinct compiled functions")

    padded = {}
    for i, pattern in enumerate(
        ("original", "boundary", "hot", "skewed", "uniform", "restored")
    ):
        fresh = (
            original
            if pattern in ("original", "restored")
            else stress(shape, seed + i, dev, pattern)
        )
        for dst, src in zip(args, fresh, strict=True):
            dst.copy_(src)
        expected = ref if fresh is original else cases.oracle(*fresh)
        padded[pattern] = expected[3][0].item()
        for name, (graph, out) in graphs.items():
            check(
                name,
                modules[name].run(*args),
                expected,
                f"eager {pattern}",
                padded[pattern],
            )
            for j in range(replays):
                for t in out:
                    t.fill_(-12345)
                graph.replay()
                check(name, out, expected, f"{pattern} replay {j}", padded[pattern])
            same(args, fresh, f"{name} inputs")
    if padded["hot"] != (n + 31) // 32 * 32 * k or (
        n > 1 and padded["original"] <= padded["hot"]
    ):
        raise ValueError("route replacement did not exercise padding")
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        for name, mod in modules.items():
            check(name, mod.run(*args), ref, "stream change", padded["original"])
    torch.cuda.current_stream(dev).wait_stream(side)
    arms = {name: mod.run for name, mod in modules.items()}
    raw, med = {}, {}
    if len(arms) > 1:
        arms["repeat"] = arms["serial" if "serial" in arms else "aiter"]
        raw, med = _interleaved(arms, args, dev, index, seed % 2)
    same(args, original, "timed inputs")
    return {
        "shape": shape,
        "seed": seed,
        "jit_keys": keys,
        "padded": padded,
        "samples_ms": raw,
        "median_ms": med,
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("alternate", type=Path)
    cli.add_argument("--mode", required=True, choices=tuple(DIGESTS))
    baseline = cli.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--serial", type=Path)
    baseline.add_argument(
        "--aiter", action="store_true", help="use serving FlyDSL 0.6.0"
    )
    cli.add_argument("--index", type=int, required=True, choices=range(8))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed-base", type=int, default=551749)
    cli.add_argument("--replays", type=int, default=32)
    cli.add_argument(
        "--sweep", action="store_true", help="exercise dynamic bucket boundaries"
    )
    opts = cli.parse_args()
    if opts.out.exists() or opts.replays < 1 or not 0 <= opts.seed_base < 2**63:
        cli.error(
            "expected a new output, positive replay count and nonnegative 63-bit seed"
        )
    if opts.aiter and opts.mode not in ("bitmask", "dynamic"):
        cli.error("use --mode bitmask or dynamic for the AITER comparison")
    if opts.sweep and opts.mode != "dynamic":
        cli.error("use --mode dynamic with --sweep")
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        cli.error("select one assigned MI355X by UUID")
    props = torch.cuda.get_device_properties(0)
    cards = rocm.visible_devices()
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    if (
        len(cards) != 1
        or cards[0].pci_bus.split(".")[0] != pci
        or not props.gcnArchName.startswith("gfx950")
        or version("flydsl") != ("0.6.0" if opts.aiter else "0.2.2+zty.c9e477e")
    ):
        cli.error("expected the pinned worker and matching KFD and HIP devices")
    print("MI355X", cards[0].pci_bus, props.gcnArchName, flush=True)
    modules = load(
        opts.serial.resolve() if opts.serial else None,
        opts.alternate.resolve(),
        opts.mode,
    )
    dev = torch.device("cuda:0")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream(device=dev)):
        shapes = cases.SHAPES
        if opts.sweep:
            shapes = tuple((n, k) for k in (16, 9) for n in LENGTHS)
        for i, shape in enumerate(shapes):
            seed = opts.seed_base + 8 * (len(shapes) * opts.index + i)
            selected = modules
            if "serial" in modules and shape not in cases.SHAPES:
                selected = {"dynamic": modules["dynamic"]}
            row = exercise(selected, shape, dev, opts.index, seed, opts.replays)
            rows.append(row)
            print(shape, row["median_ms"], flush=True)
        if opts.sweep and len(modules["dynamic"]._local.handles) != 8:
            raise ValueError("expected four cached launches for each route count")
    torch.cuda.synchronize()
    report = {
        "baseline": "aiter" if opts.aiter else "serial",
        "baseline_digest": None if opts.aiter else SERIAL,
        "mode": opts.mode,
        "candidate_digest": DIGESTS[opts.mode],
        "replays": opts.replays,
        "cases": rows,
        "flydsl": version("flydsl"),
        "hip": torch.version.hip,
        "timer": hip_timer.NAME,
    }
    with opts.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False)


if __name__ == "__main__":
    main()
