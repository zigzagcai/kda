# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two trusted zty_dev_moe four-wave exports on one allocated MI355X."""

import argparse
import importlib.util
import json
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from bench_zty_xcd import _interleaved, _verify
from zty_fp4_gemm import atom_cases as cases

from kda.harness import hip_timer, rocm

STATIC = "d7873c7871c2ecc9e84e1d5299fae15366a0330be1929368d0d07a91865ef719"
RUNTIME = "34c5c55c61dd218f5ae9fe44d05b81b810f5c97eb756d3f6e39df7f04e83ae1c"
REVIEWED = "5093393450fc8601a5463f40f93fdf20eb0159500ece76e24089718478606efb"
# Smallest tile, UNROLL=2, a partial 4-tile group and a grid not divisible by 8.
BOUNDARIES = (
    (256, 256, 2048),
    (768, 1280, 2560),
    (8448, 8192, 4096),
    (8448, 8448, 4096),
)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load(static, alternate, *, reviewed=False):
    _verify(static, STATIC)
    _verify(alternate, REVIEWED if reviewed else RUNTIME)
    if any(name == "kernels" or name.startswith("kernels.") for name in sys.modules):
        raise ValueError("start with a fresh Python process")
    # All exports share the same fp8_gemm_utils helper. The runtime-M/N
    # export also shares the static device factory. Give the persistent
    # factory its own module, or the absolute import would time stock twice.
    sys.path.insert(0, str(static))
    try:
        ref = _module("zty_static", static / "kernel.py")
        name = "reviewed" if reviewed else "runtime"
        other = _module(f"zty_{name}", alternate / "kernel.py")
        if reviewed:
            device = _module(
                "kernels.zty_reviewed", alternate / "kernels/fp4_gemm_4wave.py"
            )
            other.compile_fp4_gemm_4w = device.compile_fp4_gemm_4w
        return {"static": ref, name: other}
    finally:
        sys.path.pop(0)


def same(actual, expected, where):
    if (
        actual.dtype != torch.bfloat16
        or actual.shape != expected.shape
        or not actual.is_contiguous()
    ):
        raise ValueError(f"{where} returned an unexpected layout")
    if not torch.equal(actual, expected):
        mask = actual != expected
        count = mask.sum().item()
        first = mask.flatten().int().argmax().item()
        index = divmod(first, expected.shape[1])
        raise ValueError(
            f"{where} failed on {count} elements of {tuple(expected.shape)}, "
            f"first at {index}, expected {expected[index].item()}, got {actual[index].item()}"
        )


def warm(module, args, expected):
    """FlyDSL sets manager_key on the actual launcher's first call."""
    factory = module.compile_fp4_gemm_4w
    built = []

    def capture(**kwargs):
        built.append(factory(**kwargs))
        return built[-1]

    with patch.object(module, "compile_fp4_gemm_4w", capture):
        same(module.run(*args), expected, f"{module.__name__} first call")
    (launch,) = built
    return launch.manager_key


def case(modules, shape, device, index, seed, replays):
    args, expected = cases.inputs(shape, seed, device, check=True)
    original = [t.clone() for t in args]
    keys = {name: warm(module, args, expected) for name, module in modules.items()}
    distinct = 1 if shape[1] == 256 and "runtime" in modules else 2
    if not all(keys.values()) or len(set(keys.values())) != distinct:
        raise ValueError("unexpected four-wave JIT keys")
    graphs, outputs = {}, {}
    for name, module in modules.items():
        same(module.run(*args), expected, f"{name} cached call")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
            outputs[name] = module.run(*args)
        graphs[name] = graph
        for i in range(replays):
            outputs[name].fill_(float("nan"))
            graph.replay()
            same(outputs[name], expected, f"{name} replay {i}")
    if not all(torch.equal(a, b) for a, b in zip(original, args, strict=True)):
        raise ValueError("the GEMM modified its inputs")

    # Rebind all four arguments at their captured addresses.
    fresh, new_expected = cases.inputs(shape, seed + 1, device, check=True)
    if torch.equal(new_expected, expected):
        raise ValueError("changed inputs had no effect")
    for label, source, ref in (
        ("changed", fresh, new_expected),
        ("restored", original, expected),
    ):
        for dst, src in zip(args, source, strict=True):
            dst.copy_(src)
        for name, graph in graphs.items():
            graph.replay()
            same(outputs[name], ref, f"{name} {label} replay")
            same(modules[name].run(*args), ref, f"{name} {label} direct")

    result = {"shape": shape, "jit_keys": keys, "seed": seed}
    if shape in cases.SHAPES:
        arms = {name: module.run for name, module in modules.items()}
        arms["repeat"] = arms["static"]
        raw, med = _interleaved(arms, args, device, index, seed % 2)
        result.update(samples_ms=raw, median_ms=med)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("static", type=Path)
    p.add_argument(
        "alternate", type=Path, help="runtime export, or reviewed with --reviewed"
    )
    p.add_argument(
        "--reviewed", action="store_true", help="verify the reviewed four-tile export"
    )
    p.add_argument("--index", type=int, choices=range(8), required=True)
    p.add_argument("--seed-base", type=int, default=401701)
    p.add_argument("--replays", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.replays < 1 or args.out.exists():
        p.error("expected positive replays and a new output file")
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        p.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    cards = rocm.visible_devices()
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    if len(cards) != 1 or cards[0].pci_bus.split(".")[0] != pci:
        p.error("PyTorch and KFD must select the same device")
    if (
        not props.gcnArchName.startswith("gfx950")
        or version("flydsl") != "0.2.2+zty.c9e477e"
    ):
        p.error("use the pinned zty_dev_moe worker on gfx950")
    print("MI355X", cards[0].pci_bus, props.gcnArchName, flush=True)
    modules = load(
        args.static.resolve(), args.alternate.resolve(), reviewed=args.reviewed
    )
    device = torch.device("cuda:0")
    results = []
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        for i, shape in enumerate(BOUNDARIES + cases.SHAPES):
            seed = args.seed_base + 16 * args.index + 2 * i
            row = case(modules, shape, device, args.index, seed, args.replays)
            results.append(row)
            print(shape, row.get("median_ms", "passed"), flush=True)
    torch.cuda.synchronize()
    with args.out.open("x") as stream:
        json.dump(
            {
                "static": STATIC,
                **({"reviewed": REVIEWED} if args.reviewed else {"runtime": RUNTIME}),
                "replays": args.replays,
                "cases": results,
                "flydsl": version("flydsl"),
                "hip": torch.version.hip,
                "timer": hip_timer.NAME,
            },
            stream,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
