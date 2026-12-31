# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stress the trusted full MoE exports on one allocated MI355X.

For untrusted candidates, use judge.py instead. This probe imports trusted
implementations in one process, checks all rows against a PyTorch oracle,
and exercises extreme route populations on an already captured HIP graph.
"""

import argparse
import hashlib
import importlib
import importlib.util
import itertools
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from bench_zty_moe import check_reference, inputs, reference
from export_zty import FULL_MOE, MOE_MODULE, MOE_TILES, STOREMASK_MODULE

from kda.harness import hip_timer, rocm

BASELINE = "3ca07a244d1c697a2e17acaf9f246d8229a9c7b0c657867c5223d35bc2b226ce"
XCD = "18530663c6da159f1e1ddac403f0155476653a7635ad949395a77e2b16335549"
SKIP_PADDING = "b85d2c23b5bb3216e850669baf9d0c4247d4b75281e3bde6e5f53ee631daae0f"
STOREMASK = "077e224652557c0e0a8249a58f9d3d7dfd1fac29e1f7f77550b8c585cad1b080"
BM128_REVIEWED = "f8e6251d6867fbf6c27466d309def7bf7b9bda65f8b01ed7e3d4490fc0227ea4"
TILE_DIGESTS = {
    "bm128": "d6cb2b85391c5b3ab8f03f08d0dc832a7817fa35d94a7a4d37c426748356d002",
    "bm128-bn512": "00a2d3b70f83af5387f31fe6f40924b2b7a1de91a0a46d50e808ef848bc62c9d",
    "bm128-bn512-all": "2b406e35c2196967e935484db933285b66d56469755acea0d91db6830206cab5",
    "bm96": "4a69dc30c7c6c2bc69f0fdd98ad36e63fe2a57f932c8c7876f81c1d91aabadfc",
    "bm128p64": "b7b58066b16612ba8920f759df13140517d7dd22fbd842b05f2ad9a00c4452d4",
}


def _verify(folder, expected):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*.py")):
        digest.update(f"solution/{path.relative_to(folder)}\0".encode())
        digest.update(path.read_bytes())
        digest.update(b"\0")
    if digest.hexdigest() != expected:
        raise ValueError(f"expected the pinned export in {folder}")


def _load(name, folder, source=MOE_MODULE):
    spec = importlib.util.spec_from_file_location(name, folder / source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _implementations(
    baseline, solution, skip_padding=None, storemask=None, reviewed=None, moe_tiles=None
):
    if reviewed is not None and storemask is None:
        raise ValueError(
            "compare --bm128-reviewed with its --bm128-storemask starting point"
        )
    if moe_tiles and (skip_padding or storemask or reviewed):
        raise ValueError("test each MoE tile configuration against the baseline alone")
    _verify(baseline, BASELINE)
    _verify(solution, TILE_DIGESTS[moe_tiles] if moe_tiles else XCD)
    if skip_padding is not None:
        _verify(skip_padding, SKIP_PADDING)
    if storemask is not None:
        _verify(storemask, STOREMASK)
    if reviewed is not None:
        _verify(reviewed, BM128_REVIEWED)
    # Load the most complete helper module first. The pointer export adds
    # _ptr_view_safe to the shared constants and _run_compiled.
    first = storemask or skip_padding or solution
    src = STOREMASK_MODULE if storemask else MOE_MODULE
    if moe_tiles:
        src = MOE_TILES[moe_tiles][0]
    sys.path.insert(0, str(first))
    candidate = importlib.import_module(Path(src).stem)
    if Path(candidate.__file__).resolve() != first / src:
        raise ValueError("unexpected FlyDSL module resolution")
    modules = {"baseline": _load("zty_baseline", baseline)}
    if moe_tiles:
        modules[moe_tiles] = candidate
    elif storemask:
        modules.update(storemask=candidate, xcd=_load("zty_xcd", solution))
        if skip_padding:
            modules["skip_padding"] = _load("zty_skip_padding", skip_padding)
    elif skip_padding is not None:
        modules.update(skip_padding=candidate, xcd=_load("zty_xcd", solution))
    else:
        modules["xcd"] = candidate
    if reviewed is not None:
        modules["bm128_reviewed"] = _load(
            "zty_bm128_reviewed", reviewed, STOREMASK_MODULE
        )
    return modules


def _keys(modules):
    keys = {}
    for name in (
        "compile_kimi_mxfp4_gemm1_16384",
        "compile_kimi_mxfp4_gemm2_mxfp4out_16384",
        "compile_kimi_mxfp4_sort_scales_16384",
    ):
        values = [getattr(module, name)().manager_key for module in modules]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"expected distinct FlyDSL JIT cache keys for {name}")
        keys[name] = values
    return keys


def route_blocks(block_m):
    """Block counts for eight concentrated experts and maximum route padding."""
    if block_m not in (96, 128, 192):
        raise ValueError("expected 96, 128 or 192 rows per expert block")
    shared = (16384 + block_m - 1) // block_m
    # Each routed expert adds at most block_m - 1 padding rows.
    maximum = (16384 * 8 + 384 * (block_m - 1)) // block_m
    return 9 * shared, shared + maximum


def extreme_routes(blocks, device, block_m=128):
    """Construct the eight routed IDs per token. Keep expert 384 shared."""
    concentrated, padded = route_blocks(block_m)
    if blocks == concentrated:
        return torch.arange(8, dtype=torch.int32, device=device).repeat(16384, 1)
    if blocks == padded:
        # Give every expert one more row than a multiple of block_m.
        # Assign the remaining whole blocks, then fit the last few rows
        # inside the padding. Every row of eight IDs stays distinct.
        cycles, spare = divmod(16384 * 8 - 384, 384 * block_m)
        extra, tail = divmod(spare, block_m)
        opts = {"dtype": torch.int32, "device": device}
        first = torch.arange(384, **opts).repeat(1 + cycles * block_m)
        last = torch.arange(extra, **opts).repeat(block_m)
        return torch.cat((first, last, torch.arange(tail, **opts))).reshape(16384, 8)
    raise ValueError(f"expected {concentrated} or {padded} sorted blocks")


def _same(actual, expected):
    if (
        actual.shape != expected.shape
        or actual.shape != (16384, 7168)
        or actual.dtype != torch.bfloat16
        or expected.dtype != torch.bfloat16
        or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    ):
        raise ValueError("MoE output differs from the synchronized baseline")


def _interleaved(functions, args, device, index, balanced):
    """Exercise each possible order equally often on the same inputs."""
    if not 2 <= len(functions) <= 5:
        raise ValueError("expected two to five implementations")
    samples = {name: {"graph": [], "eager": []} for name in functions}
    permutations = tuple(itertools.permutations(functions))
    trials = {2: 8, 3: 12}.get(len(functions), len(permutations))
    for trial in range(trials):
        order = permutations[(index + trial + int(balanced)) % len(permutations)]
        modes = ["graph", "eager"]
        if (index + trial // 2) % 2:
            modes.reverse()
        for mode in modes:
            for name in order:
                batch = hip_timer.time_reference(
                    torch,
                    device,
                    functions[name],
                    args,
                    warmup=4,
                    iters=21,
                    graph=mode == "graph",
                    keep_busy=False,
                )
                samples[name][mode].append(batch)
    medians = {
        name: {
            mode: statistics.median(map(statistics.median, batches))
            for mode, batches in group.items()
        }
        for name, group in samples.items()
    }
    return samples, medians


def _selected(functions):
    for name in MOE_TILES:
        if name in functions:
            return name
    if "bm128_reviewed" in functions:
        return "bm128_reviewed"
    if "storemask" in functions:
        return "storemask"
    return "skip_padding" if "skip_padding" in functions else "xcd"


def _timings(functions, args, device, index, balanced):
    samples, medians = _interleaved(functions, args, device, index, balanced)
    selected = _selected(functions)

    def ratios(base):
        return {
            mode: ms / medians[selected][mode] for mode, ms in medians[base].items()
        }

    result = {
        "samples_ms": samples,
        "median_ms": medians,
        "speedup": ratios("baseline"),
    }
    for other in ("xcd", "skip_padding", "storemask"):
        if other in functions and other != selected:
            result[f"speedup_over_{other}"] = ratios(other)
    return result


def _case(modules, device, index, balanced, seed_base):
    seed = seed_base + index + 8 * int(balanced)
    args, matrices = inputs(seed, device, balanced)
    x, _, _, ids, weights, _, _ = args
    functions = {name: getattr(module, FULL_MOE) for name, module in modules.items()}
    stock = functions["baseline"]
    selected = _selected(functions)
    candidate = functions[selected]

    def check_eager(expected):
        for name, fn in functions.items():
            if name != "baseline":
                _same(fn(*args), expected)

    if index % 2:
        candidate(*args)
    original = stock(*args)
    check_eager(original)
    keys = _keys(modules.values())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
        out = candidate(*args)
    for _ in range(32):
        graph.replay()
        _same(out, original)

    def compare():
        return check_reference(out, reference(x, ids, weights, *matrices))

    def flip():
        x.neg_()
        ids.copy_(ids.flip(0))
        weights.copy_(weights.flip(0))
        graph.replay()

    metrics = {"original": compare()}
    flip()
    changed = stock(*args)
    _same(out, changed)
    check_eager(changed)
    if torch.equal(changed, original):
        raise ValueError("changed graph inputs had no effect")
    metrics["changed"] = compare()
    flip()
    _same(out, original)
    # Replace one complete expert, including the scale bytes. Restore it
    # and replay the same graph before testing extreme routing.
    saved_expert = []
    for position in (1, 2, 5, 6):
        buf = args[position]
        saved_expert.append(buf[384].clone())
        buf[384].copy_(buf[3])
    graph.replay()
    altered = stock(*args)
    _same(out, altered)
    check_eager(altered)
    if torch.equal(altered, original):
        raise ValueError("changed projection weights had no effect")
    for position, buf in zip((1, 2, 5, 6), saved_expert, strict=True):
        args[position][384].copy_(buf)
    graph.replay()
    _same(out, original)
    saved = ids.clone()
    block_m = modules[selected].MXFP4_BLOCK_M
    extremes = route_blocks(block_m)
    for blocks in extremes if index % 2 else reversed(extremes):
        ids[:, 1:] = extreme_routes(blocks, device, block_m)
        sorted_ids = modules[selected].kimi_mxfp4_sort_16384(ids, weights)
        if sorted_ids.cumsum_tensor.item() != blocks * block_m:
            raise ValueError("unexpected valid row count from the device sort")
        expected = stock(*args)
        if torch.equal(expected, original):
            raise ValueError("extreme routes had no effect")
        for _ in range(4):
            graph.replay()
            _same(out, expected)
        check_eager(expected)
        metrics[str(blocks)] = compare()
    ids.copy_(saved)
    graph.replay()
    _same(out, original)
    times = _timings(functions, args, device, index, balanced)
    return {
        "seed": seed,
        "balanced": balanced,
        "jit_keys": keys,
        "oracle": metrics,
        **times,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument(
        "--moe-tiles",
        choices=tuple(MOE_TILES),
        help="use the corresponding pointer-based full MoE export instead of XCD",
    )
    parser.add_argument(
        "--skip-padding", type=Path, help="third export from --xcd-skip-padding"
    )
    parser.add_argument(
        "--bm128-storemask", type=Path, help="compare the pointer-based BM128 export"
    )
    parser.add_argument(
        "--bm128-reviewed",
        type=Path,
        help="compare the reviewed BM128 export with --bm128-storemask",
    )
    parser.add_argument("--seed-base", type=int, default=95401)
    parser.add_argument("--index", type=int, default=0, choices=range(8))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bm128_reviewed and not args.bm128_storemask:
        parser.error("--bm128-reviewed requires --bm128-storemask")
    if args.moe_tiles and (args.skip_padding or args.bm128_storemask):
        parser.error("--moe-tiles only takes the baseline and one tile export")
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        parser.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    cards = rocm.visible_devices()
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    if len(cards) != 1 or cards[0].pci_bus.split(".")[0] != pci:
        parser.error("PyTorch and KFD must identify the same allocated GPU")
    print("MI355X", cards[0].pci_bus, props.gcnArchName, flush=True)
    if (
        not props.gcnArchName.startswith("gfx950")
        or version("flydsl") != "0.2.2+zty.c9e477e"
    ):
        parser.error("use the pinned zty_dev_moe worker on gfx950")
    modules = _implementations(
        args.baseline.resolve(),
        args.solution.resolve(),
        args.skip_padding.resolve() if args.skip_padding else None,
        args.bm128_storemask.resolve() if args.bm128_storemask else None,
        args.bm128_reviewed.resolve() if args.bm128_reviewed else None,
        args.moe_tiles,
    )
    device = torch.device("cuda:0")
    results = []
    for offset in range(2):
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            results.append(
                _case(
                    modules,
                    device,
                    args.index,
                    bool((args.index + offset) % 2),
                    args.seed_base,
                )
            )
        torch.cuda.synchronize()
    report = {
        "baseline": BASELINE,
        "artifact_digest": SKIP_PADDING if args.skip_padding else XCD,
        "implementations": list(modules),
        "cases": results,
        "flydsl": version("flydsl"),
        "hip": torch.version.hip,
        "timer": hip_timer.NAME,
    }
    if args.skip_padding or args.bm128_storemask:
        report["xcd"] = XCD
    if args.bm128_storemask:
        report["artifact_digest"] = STOREMASK
        if args.skip_padding:
            report["skip_padding"] = SKIP_PADDING
    if args.bm128_reviewed:
        report["artifact_digest"] = BM128_REVIEWED
        report["storemask"] = STOREMASK
    if args.moe_tiles:
        report["artifact_digest"] = TILE_DIGESTS[args.moe_tiles]
        report["block_m"] = modules[args.moe_tiles].MXFP4_BLOCK_M
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    for row in results:
        print(row["seed"], row["speedup"])


if __name__ == "__main__":
    main()
