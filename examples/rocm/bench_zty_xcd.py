# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stress the two trusted full MoE exports on one allocated MI355X.

For untrusted candidates, use judge.py instead. This probe imports both
implementations in one process, checks all rows against a PyTorch oracle,
and exercises extreme route populations on an already captured HIP graph.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from bench_zty_moe import check_reference, inputs, reference
from export_zty import FULL_MOE, MOE_MODULE

from kda.harness import hip_timer, rocm

BASELINE = "3ca07a244d1c697a2e17acaf9f246d8229a9c7b0c657867c5223d35bc2b226ce"
XCD = "18530663c6da159f1e1ddac403f0155476653a7635ad949395a77e2b16335549"


def _verify(folder, expected):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*.py")):
        digest.update(f"solution/{path.relative_to(folder)}\0".encode())
        digest.update(path.read_bytes())
        digest.update(b"\0")
    if digest.hexdigest() != expected:
        raise ValueError(f"expected the pinned export in {folder}")


def _implementations(baseline, solution):
    _verify(baseline, BASELINE)
    _verify(solution, XCD)
    # All helpers are identical. Load the two distinct implementations
    # under separate Python module names and verify their JIT keys below.
    sys.path.insert(0, str(solution))
    candidate = importlib.import_module(Path(MOE_MODULE).stem)
    spec = importlib.util.spec_from_file_location("zty_baseline", baseline / MOE_MODULE)
    stock = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock
    spec.loader.exec_module(stock)
    if Path(candidate.__file__).resolve() != solution / MOE_MODULE:
        raise ValueError("unexpected FlyDSL module resolution")
    return stock, candidate


def _keys(modules):
    keys = {}
    for name in (
        "compile_kimi_mxfp4_gemm1_16384",
        "compile_kimi_mxfp4_gemm2_mxfp4out_16384",
        "compile_kimi_mxfp4_sort_scales_16384",
    ):
        pair = [getattr(module, name)().manager_key for module in modules]
        if not all(pair) or pair[0] == pair[1]:
            raise ValueError(f"expected distinct FlyDSL JIT cache keys for {name}")
        keys[name] = pair
    return keys


def extreme_routes(blocks, device):
    """Construct the eight routed IDs per token. Keep expert 384 shared."""
    if blocks == 1152:
        # Eight full experts, plus the shared expert. No padding.
        return torch.arange(8, dtype=torch.int32, device=device).repeat(16384, 1)
    if blocks == 1533:
        # 384 experts each receive 257 or 385 tokens, so every routed
        # expert needs 127 padding rows. Shared contributes 128 blocks.
        first = torch.arange(384, dtype=torch.int32, device=device).repeat(257)
        last = torch.arange(253, dtype=torch.int32, device=device).repeat(128)
        return torch.cat((first, last)).reshape(16384, 8)
    raise ValueError("expected 1152 or 1533 sorted blocks")


def _same(actual, expected):
    if (
        actual.shape != expected.shape
        or actual.shape != (16384, 7168)
        or actual.dtype != torch.bfloat16
        or expected.dtype != torch.bfloat16
        or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    ):
        raise ValueError("MoE output differs from the synchronized baseline")


def _timings(functions, args, device, index, balanced):
    samples = {name: {"graph": [], "eager": []} for name in functions}
    for trial in range(8):
        order = list(functions)
        if (index + trial + int(balanced)) % 2:
            order.reverse()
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
    speedup = {
        mode: ms / medians["xcd"][mode] for mode, ms in medians["baseline"].items()
    }
    return {"samples_ms": samples, "median_ms": medians, "speedup": speedup}


def _case(modules, device, index, balanced):
    seed = 95401 + index + 8 * int(balanced)
    args, matrices = inputs(seed, device, balanced)
    x, _, _, ids, weights, _, _ = args
    stock, candidate = (getattr(module, FULL_MOE) for module in modules)
    if index % 2:
        candidate(*args)
    original = stock(*args)
    _same(candidate(*args), original)
    keys = _keys(modules)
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
    _same(candidate(*args), changed)
    if torch.equal(changed, original):
        raise ValueError("changed graph inputs had no effect")
    metrics["changed"] = compare()
    flip()
    _same(out, original)
    saved = ids.clone()
    for blocks in (1152, 1533) if index % 2 else (1533, 1152):
        ids[:, 1:] = extreme_routes(blocks, device)
        sorted_ids = modules[1].kimi_mxfp4_sort_16384(ids, weights)
        if sorted_ids.cumsum_tensor.item() != blocks * 128:
            raise ValueError("unexpected valid row count from the device sort")
        expected = stock(*args)
        if torch.equal(expected, original):
            raise ValueError("extreme routes had no effect")
        for _ in range(4):
            graph.replay()
            _same(out, expected)
        _same(candidate(*args), expected)
        metrics[str(blocks)] = compare()
    ids.copy_(saved)
    graph.replay()
    _same(out, original)
    times = _timings(
        {"baseline": stock, "xcd": candidate}, args, device, index, balanced
    )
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
    parser.add_argument("--index", type=int, default=0, choices=range(8))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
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
    modules = _implementations(args.baseline.resolve(), args.solution.resolve())
    device = torch.device("cuda:0")
    results = []
    for offset in range(2):
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            results.append(
                _case(modules, device, args.index, bool((args.index + offset) % 2))
            )
        torch.cuda.synchronize()
    report = {
        "baseline": BASELINE,
        "artifact_digest": XCD,
        "cases": results,
        "flydsl": version("flydsl"),
        "hip": torch.version.hip,
        "timer": hip_timer.NAME,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    for row in results:
        print(row["seed"], row["speedup"])


if __name__ == "__main__":
    main()
