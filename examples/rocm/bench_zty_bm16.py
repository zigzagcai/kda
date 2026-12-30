# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the trusted atomic and ordered zty_dev_moe BM16 exports."""

import argparse
import importlib.util
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import bench_zty_moe as oracle
import torch
from bench_zty_xcd import _verify
from export_zty import BM16_MODULE
from kimi_bm16 import atom_cases as cases

from kda.harness import hip_timer, rocm

ATOMIC = "356be9140169edeb6035261a49337fa46e695d18f946e5dbebfc1ee62def0d79"
ORDERED = "c096dee11e77a7f12ab7dda568898658a5f98a0495a0d69de3b31c7ab327c151"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _implementations(atomic, ordered):
    _verify(atomic, ATOMIC)
    _verify(ordered, ORDERED)
    functions, modules = {}, {}
    stem = Path(BM16_MODULE).stem
    if stem in sys.modules:
        raise ValueError("start this probe in a fresh process")
    # Only the entry point and the GEMM2 module differ. Bind each entry
    # point to its own implementation and share the identical helpers.
    for mode, directory in (("atomic", atomic), ("ordered", ordered)):
        sys.path.insert(0, str(directory))
        try:
            mod = _load("bm16_" + mode, directory / BM16_MODULE)
            sys.modules[stem] = mod
            functions[mode] = _load("run_" + mode, directory / "kernel.py").run
            modules[mode] = mod
        finally:
            sys.modules.pop(stem, None)
            sys.path.pop(0)
    return functions, modules


def _same(actual, expected):
    if (
        actual.dtype != torch.bfloat16
        or actual.shape != expected.shape
        or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    ):
        raise ValueError("ordered BM16 differs from the expected BF16 values")


def _slot_sum(graph, out, weights):
    """Replay one nonzero route at a time through the unchanged atomic GEMM2."""
    saved = weights.clone()
    acc = torch.zeros_like(out, dtype=torch.float32)
    try:
        for slot in range(weights.shape[1]):
            weights.zero_()
            weights[:, slot].copy_(saved[:, slot])
            graph.replay()
            acc.add_(out)
    finally:
        weights.copy_(saved)
    return acc.bfloat16()


def _case(functions, modules, device, n, index, seed_base, replays):
    seed = seed_base + index * 128 + n
    balanced = (cases.SIZES.index(n) + index) % 2 == 0
    args, natural = cases.inputs(oracle, n, seed, device, balanced=balanced)
    x, _, _, ids, weights, _, _ = args
    original, graphs, outputs = {}, {}, {}
    for mode, run in functions.items():
        original[mode] = run(*args)
        graphs[mode] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[mode], stream=torch.cuda.current_stream(device)):
            outputs[mode] = run(*args)
    keys = (
        modules["atomic"].compile_kimi_mxfp4_gemm2_atomic_bm16().manager_key,
        modules["ordered"].compile_kimi_mxfp4_gemm2_slots_bm16().manager_key,
    )
    if not all(keys) or keys[0] == keys[1]:
        raise ValueError("expected distinct BM16 GEMM2 keys")
    expected = original["ordered"]
    checks = {
        "random": oracle.check_reference(
            expected, cases.reference(oracle, args, natural)
        )
    }
    drift = []
    denominator = torch.linalg.vector_norm(expected.float())
    for _ in range(replays):
        graphs["ordered"].replay()
        graphs["atomic"].replay()
        _same(outputs["ordered"], expected)
        error = torch.linalg.vector_norm(outputs["atomic"].float() - expected.float())
        drift.append((error / denominator).item())
    if not all(0 <= d <= 0.01 for d in drift):
        raise ValueError(f"excessive atomic drift: {drift}")

    saved = [t.clone() for t in (x, ids, weights)]
    for label in ("random", "concentrated"):
        if label == "concentrated":
            x.neg_()
            ids[:, 1:] = torch.arange(8, dtype=ids.dtype, device=device)
            weights[:, 1:] = weights[:, 1:].flip(1)
        graphs["ordered"].replay()
        fixed = outputs["ordered"]
        _same(fixed, _slot_sum(graphs["atomic"], outputs["atomic"], weights))
        if label == "concentrated":
            if torch.equal(fixed, expected):
                raise ValueError("changed BM16 inputs had no effect")
            _same(fixed, functions["ordered"](*args))
            checks[label] = oracle.check_reference(
                fixed, cases.reference(oracle, args, natural)
            )
    x.zero_()
    for mode, graph in graphs.items():
        graph.replay()
        if outputs[mode].count_nonzero().item():
            raise ValueError("the BM16 graph returned stale values on zero input")

    for tensor, before in zip((x, ids, weights), saved, strict=True):
        tensor.copy_(before)
    graphs["ordered"].replay()
    _same(outputs["ordered"], expected)
    _same(functions["ordered"](*args), expected)
    samples = {mode: [] for mode in functions}
    for trial in range(6):
        order = list(functions)
        if (trial + index) % 2:
            order.reverse()
        for mode in order:
            samples[mode].append(
                hip_timer.time_reference(
                    torch,
                    device,
                    functions[mode],
                    args,
                    warmup=3,
                    iters=21,
                    graph=True,
                    keep_busy=False,
                )
            )
    return {
        "tokens": n,
        "seed": seed,
        "balanced": balanced,
        "gemm2_keys": keys,
        "oracle": checks,
        "atomic_vs_ordered_relative_l2": drift,
        "samples_ms": samples,
        "median_us": {
            k: 1000 * statistics.median(map(statistics.median, v))
            for k, v in samples.items()
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atomic", type=Path)
    parser.add_argument("ordered", type=Path)
    parser.add_argument("--index", type=int, default=0, choices=range(8))
    parser.add_argument("--seed-base", type=int, default=123401)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        parser.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    cards = rocm.visible_devices()
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    if len(cards) != 1 or cards[0].pci_bus.split(".")[0] != pci:
        parser.error("PyTorch and KFD must identify the same allocated GPU")
    if (
        not props.gcnArchName.startswith("gfx950")
        or version("flydsl") != "0.2.2+zty.c9e477e"
    ):
        parser.error("use the pinned zty_dev_moe worker on gfx950")
    print("MI355X", cards[0].pci_bus, props.gcnArchName, flush=True)
    functions, modules = _implementations(args.atomic.resolve(), args.ordered.resolve())
    device = torch.device("cuda:0")
    results = []
    for n in cases.SIZES:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            row = _case(
                functions, modules, device, n, args.index, args.seed_base, args.replays
            )
            results.append(row)
        torch.cuda.synchronize()
        print(row["tokens"], row["median_us"], flush=True)
    report = {
        "atomic": ATOMIC,
        "ordered": ORDERED,
        "cases": results,
        "flydsl": version("flydsl"),
        "hip": torch.version.hip,
        "timer": hip_timer.NAME,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
