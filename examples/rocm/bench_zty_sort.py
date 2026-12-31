# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a trusted sort export with the serial or dynamic zty path or AITER."""

import argparse
import json
import re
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
REVIEWED_DYNAMIC = {
    "dynamic-scatter": "303d5df2e0c40d619408200f67b873acebc699e7486bc5b80975d65c2bb01e1a",
    "dynamic-counts": "a9b98d98336c80fd4978b01c9dd7c8e22db0ab058dbd45ed7b7d08750acc428c",
    "dynamic-combined": "aaa17cd82c366d992d73fee2e2a6b3c401a251ad11f3ca991943938783143bd0",
    "dynamic-fleet-scatter": "f7b99c4f5b78a565f2a88dfd5caa2d83681535d58bd0637c9eb3bbe374adde5f",
    "dynamic-fleet-counts": "091625e4b15209e7e43ffba5fcc1e62c2d538eaee8efe47ca5c9672ebfe460dc",
    "dynamic-fleet": "543d3f29934dd8d09c1bc379afeac7d6c7fe710a93c8a0b5dbc41ef75b615ba9",
}
CANDIDATE = "dynamic-candidate"
DYNAMIC_MODES = ("dynamic", *REVIEWED_DYNAMIC, CANDIDATE)
DIGESTS = {
    "parallel": PARALLEL,
    "bitmask": BITMASK,
    "dynamic": DYNAMIC,
    **REVIEWED_DYNAMIC,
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


def candidate_digest(mode, digest):
    if mode == CANDIDATE:
        if not digest or not re.fullmatch("[a-f0-9]{64}", digest) or digest == DYNAMIC:
            raise ValueError("pin a distinct candidate bundle SHA-256")
        return digest
    if digest is not None:
        raise ValueError("cannot override a built-in sort digest")
    return DIGESTS[mode]


def _check_device_edit(base, candidate):
    """Keep the dynamic host, license and package layout immutable."""
    device = "kernels/moe_sorting_kernel.py"
    expected = {"LICENSE", "kernel.py", "kernels/__init__.py", device}
    for root in (base, candidate):
        files = set()
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("unsafe sort input")
            if path.is_file():
                files.add(path.relative_to(root).as_posix())
        if files != expected:
            raise ValueError("unexpected dynamic package layout")
    for filename in expected:
        same = (base / filename).read_bytes() == (candidate / filename).read_bytes()
        if same == (filename == device):
            raise ValueError("only a device change is allowed")


def load(serial, alternate, mode, *, dynamic_base=None, digest=None):
    if mode == CANDIDATE and dynamic_base is None:
        raise ValueError("a candidate requires the pinned dynamic baseline")
    if dynamic_base is not None and (
        serial is not None or mode not in (*REVIEWED_DYNAMIC, CANDIDATE)
    ):
        raise ValueError("compare the dynamic baseline with a reviewed dynamic export")
    if mode == CANDIDATE:
        _check_device_edit(dynamic_base, alternate)
    _verify(alternate, candidate_digest(mode, digest))
    if serial is not None:
        _verify(serial, SERIAL)
    elif dynamic_base is not None:
        _verify(dynamic_base, DYNAMIC)
    elif mode not in ("bitmask", *DYNAMIC_MODES):
        raise ValueError("the AITER comparison uses a portable bitmask export")
    if any(n == "kernels" or n.startswith("kernels.") for n in sys.modules):
        raise ValueError("start with a fresh Python process")
    baseline = serial or dynamic_base
    sys.path.insert(0, str(baseline or alternate))
    try:
        modules = {}
        if baseline is not None:
            name = "serial" if serial else "dynamic"
            modules[name] = _module("sort_" + name, baseline / "kernel.py")
        else:
            modules["aiter"] = SimpleNamespace(run=aiter_sort)
        label = "sort_" + mode.replace("-", "_")
        other = _module(label, alternate / "kernel.py")
        if baseline is not None:
            # Avoid silently reusing the baseline's absolute kernels import.
            device = _module(
                "kernels." + label, alternate / "kernels/moe_sorting_kernel.py"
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
    if pattern in ("skewed", "biased"):
        e = 896 if k == 16 else 385
        kwargs = {
            "device": dev,
            "generator": torch.Generator(device=dev).manual_seed(seed),
        }
        if pattern == "biased":
            # Same synthetic distribution used by the scatter campaign.
            bias = torch.randn(e, **kwargs) * 1.5
            top = (torch.randn(n, e, **kwargs) + bias).topk(k)
            return top.indices.int(), top.values.softmax(dim=1)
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
    elif name in DYNAMIC_MODES:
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


def timing_pair(keys, shape, digest):
    """Time distinct specializations only. Always check both outputs."""
    if not keys or not all(keys.values()):
        raise ValueError("missing compiled sort function")
    # This reviewed count edit only changes the E % 4 == 0 branch. With
    # E=385, FlyDSL 0.6.0 emits the same key for the unchanged scalar path.
    # Treat this as a correctness control on both compilers, even when the
    # source-based manager keys differ. Never score a shared launcher.
    counts = "dynamic-fleet-counts"
    if (
        shape[1] == 9
        and digest == REVIEWED_DYNAMIC[counts]
        and set(keys) in ({"dynamic", counts}, {"dynamic", CANDIDATE})
    ):
        return False
    if len(set(keys.values())) != len(keys):
        raise ValueError("sorters did not use distinct compiled functions")
    return True


def exercise(
    modules, shape, dev, index, seed, replays, *, timing_pattern="uniform", digest=None
):
    original = stress(shape, seed, dev, timing_pattern)
    args = tuple(t.clone() for t in original)
    ref = cases.oracle(*original)
    graphs, keys = {}, {}
    n, k = shape
    for name, mod in modules.items():
        check(name, mod.run(*args), ref, "first launch", ref[3][0].item())
        if "aiter" not in modules:
            factory = mod._compile_moe_sorting_multiphase
            options = {"tokens": n} if name in ("bitmask", "reviewed") else {}
            if name in DYNAMIC_MODES:
                options["tokens"] = max(2048, 1 << (n - 1).bit_length())
            launcher = factory(num_experts=896 if k == 16 else 385, topk=k, **options)
            # 0.6 keeps the artifact key on the JIT object. The pinned
            # zty compiler instead computes a transitive manager key.
            keys[name] = (
                launcher.manager_key
                if hasattr(launcher, "manager_key")
                else launcher._last_compiled[0]
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(dev)):
            outputs = mod.run(*args)
        graphs[name] = graph, outputs
    timed = "aiter" in modules or timing_pair(keys, shape, digest)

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
    if timed and len(arms) > 1:
        arms["repeat"] = next(iter(arms.values()))
        raw, med = _interleaved(arms, args, dev, index, seed % 2)
    same(args, original, "timed inputs")
    return {
        "shape": shape,
        "seed": seed,
        "jit_keys": keys,
        "padded": padded,
        "samples_ms": raw,
        "median_ms": med,
        **({} if timed else {"control": "unchanged-scalar-counts"}),
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("alternate", type=Path)
    cli.add_argument("--mode", required=True, choices=(*DIGESTS, CANDIDATE))
    cli.add_argument(
        "--candidate-digest",
        help="trusted Python bundle SHA-256, only for dynamic-candidate",
    )
    baseline = cli.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--serial", type=Path)
    baseline.add_argument("--dynamic-base", type=Path, help="pinned dynamic export")
    baseline.add_argument(
        "--aiter", action="store_true", help="use serving FlyDSL 0.6.0"
    )
    cli.add_argument("--index", type=int, required=True, choices=range(8))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed-base", type=int, default=551749)
    cli.add_argument("--replays", type=int, default=32)
    cli.add_argument(
        "--timing-pattern", choices=("uniform", "biased"), default="uniform"
    )
    cli.add_argument(
        "--sweep", action="store_true", help="exercise dynamic bucket boundaries"
    )
    opts = cli.parse_args()
    if opts.out.exists() or opts.replays < 1 or not 0 <= opts.seed_base < 2**63:
        cli.error(
            "expected a new output, positive replay count and nonnegative 63-bit seed"
        )
    if opts.aiter and opts.mode not in ("bitmask", *DYNAMIC_MODES):
        cli.error("use a portable bitmask export for the AITER comparison")
    if opts.sweep and opts.mode not in DYNAMIC_MODES:
        cli.error("use a dynamic mode with --sweep")
    if opts.dynamic_base and opts.mode not in (*REVIEWED_DYNAMIC, CANDIDATE):
        cli.error("use a reviewed dynamic mode with --dynamic-base")
    if opts.mode == CANDIDATE and not opts.dynamic_base:
        cli.error("use --dynamic-base with dynamic-candidate")
    try:
        digest = candidate_digest(opts.mode, opts.candidate_digest)
    except ValueError as exc:
        cli.error(str(exc))
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        cli.error("select one assigned MI355X by UUID")
    props = torch.cuda.get_device_properties(0)
    cards = rocm.visible_devices()
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    compilers = ("0.2.2+zty.c9e477e", "0.6.0")
    if opts.serial:
        compilers = compilers[:1]
    elif opts.aiter:
        compilers = compilers[1:]
    if (
        len(cards) != 1
        or cards[0].pci_bus.split(".")[0] != pci
        or not props.gcnArchName.startswith("gfx950")
        or version("flydsl") not in compilers
    ):
        cli.error("expected the pinned worker and matching KFD and HIP devices")
    print("MI355X", cards[0].pci_bus, props.gcnArchName, flush=True)
    modules = load(
        opts.serial.resolve() if opts.serial else None,
        opts.alternate.resolve(),
        opts.mode,
        dynamic_base=opts.dynamic_base.resolve() if opts.dynamic_base else None,
        digest=opts.candidate_digest,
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
                selected = {opts.mode: modules[opts.mode]}
            row = exercise(
                selected,
                shape,
                dev,
                opts.index,
                seed,
                opts.replays,
                timing_pattern=opts.timing_pattern,
                digest=digest,
            )
            rows.append(row)
            print(shape, row["median_ms"], flush=True)
        if opts.sweep and any(
            len(module._local.handles) != 8
            for name, module in modules.items()
            if name in DYNAMIC_MODES
        ):
            raise ValueError("expected four cached launches for each route count")
    torch.cuda.synchronize()
    report = {
        "baseline": next(iter(modules)),
        "baseline_digest": None if opts.aiter else (SERIAL if opts.serial else DYNAMIC),
        "timing_pattern": opts.timing_pattern,
        "mode": opts.mode,
        "candidate_digest": digest,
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
