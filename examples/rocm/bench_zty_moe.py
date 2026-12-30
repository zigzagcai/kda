# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the full, fixed zty_dev_moe path on synthetic MXFP4 weights.

Run this integration probe only with the trusted output of export_zty.py.
It times the complete graph, checks all outputs for finiteness, and compares
all token rows with a separate PyTorch implementation of both projections.
Use the independent judge for scored submissions.
"""

import argparse
import hashlib
import inspect
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import torch

M, H, I, EXPERTS, ROUTES = 16384, 7168, 512, 385, 9


def preshuffle(q, scales, *, gate_up):
    """Pack 16x16 weight tiles and the corresponding E8M0 scale dwords."""
    experts, rows, packed_cols = q.shape
    blocks = packed_cols // 64
    if gate_up:
        w = q.view(experts, 2, rows // 32, 16, blocks, 4, 16)
        w = w.permute(0, 2, 1, 4, 5, 3, 6)
        s = scales.view(experts, 2, rows // 32, 16, blocks // 2, 2, 4)
        s = s.permute(0, 2, 4, 6, 3, 5, 1)
    else:
        w = q.view(experts, rows // 16, 16, blocks, 4, 16)
        w = w.permute(0, 1, 3, 4, 2, 5)
        s = scales.view(experts, rows // 32, 2, 16, blocks // 2, 2, 4)
        s = s.permute(0, 1, 4, 6, 3, 5, 2)
    return w.contiguous().view_as(q), s.contiguous().view_as(scales)


def decode(packed, scales):
    """Unpack E2M1 in the natural (unshuffled) layout."""
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    nibble = torch.stack((packed & 15, packed >> 4), dim=-1)
    values = table[nibble.long()].view(*scales.shape, 32)
    return (values * torch.exp2(scales.float() - 127).unsqueeze(-1)).flatten(-2)


def requantize(x, *, truncate_max=False):
    """Round each 32-column block to MXFP4, then dequantize for the reference."""
    grouped = x.float().reshape(*x.shape[:-1], -1, 32)
    bits = grouped.abs().amax(-1, keepdim=True).view(torch.int32)
    if truncate_max:
        bits = bits & -65536
    exponent = (((bits + 0x200000) >> 23) - 2).clamp(1, 254)
    scale = (exponent << 23).view(torch.float32)
    mag = (grouped / scale).abs().clamp(max=6)
    step = torch.where(mag < 2, 0.5, torch.where(mag < 4, 1.0, 2.0))
    return (torch.round(mag / step) * step * scale * grouped.sign()).view_as(x)


def reference(x, ids, weights, first, second):
    """Group by expert in PyTorch, then scatter to the original route order."""
    tokens, routes = ids.shape
    chosen = ids.flatten().long()
    counts = torch.bincount(chosen, minlength=len(first[0])).tolist()
    order = chosen.argsort().split(counts)
    hidden = requantize(x)
    outputs = torch.empty(
        (tokens * routes, x.shape[-1]), dtype=torch.float32, device=x.device
    )
    for expert, slots in enumerate(order):
        if slots.numel() == 0:
            continue
        inputs = hidden[slots // routes]
        w1 = decode(first[0][expert], first[1][expert])
        w2 = decode(second[0][expert], second[1][expert])
        gate, up = torch.nn.functional.linear(inputs, w1).chunk(2, dim=-1)
        intermediate = requantize(torch.nn.functional.silu(gate) * up)
        projected = torch.nn.functional.linear(intermediate, w2)
        outputs[slots] = requantize(projected, truncate_max=True)
    return (
        (outputs.view(tokens, routes, -1) * weights.unsqueeze(-1)).sum(dim=1).bfloat16()
    )


def inputs(seed, device, balanced):
    rng = torch.Generator(device=device).manual_seed(seed)
    options = {"generator": rng, "device": device}

    def matrices(rows, cols):
        return (
            torch.randint(
                256, (EXPERTS, rows, cols // 2), dtype=torch.uint8, **options
            ),
            torch.randint(
                120, 124, (EXPERTS, rows, cols // 32), dtype=torch.uint8, **options
            ),
        )

    first, second = matrices(2 * I, H), matrices(H, I)
    a, sa = preshuffle(*first, gate_up=True)
    b, sb = preshuffle(*second, gate_up=False)
    x = torch.randn((M, H), dtype=torch.bfloat16, **options) * 0.1
    scores = torch.randn((M, EXPERTS - 1), **options)
    scores += torch.randn(EXPERTS - 1, **options) * 0.5
    values, indices = torch.topk(scores.softmax(-1), ROUTES - 1, dim=1)
    shared = torch.full((M, 1), EXPERTS - 1, device=device, dtype=torch.int32)
    ids = torch.cat((shared, indices.int()), dim=1)
    weights = torch.cat((torch.ones_like(values[:, :1]), values), dim=1)
    if balanced:
        # Give the eight routed experts together the same mass as the shared
        # expert so a layout error on a small routed contribution is visible.
        weights[:, 1:] /= weights[:, 1:].sum(dim=1, keepdim=True)
    return (x, a, b, ids, weights, sa, sb), (first, second)


def check_reference(actual, expected):
    """Compare the full FlyDSL output with a separately quantized PyTorch run."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("invalid MoE reference shape or dtype")
    actual, expected = actual.float(), expected.float()
    delta = actual - expected
    # Block-scale changes near FP4 rounding boundaries can affect entire groups.
    # The scored task separately checks exact agreement with the pinned baseline.
    dot = (actual * expected).sum(dtype=torch.float64)
    a_norm = actual.square().sum(dtype=torch.float64).sqrt()
    b_norm = expected.square().sum(dtype=torch.float64).sqrt()
    metrics = {
        "checked_rows": len(actual),
        "cosine": (dot / (a_norm * b_norm)).item(),
        "relative_l2": (delta.square().sum(dtype=torch.float64).sqrt() / b_norm).item(),
        "max_abs": delta.abs().max().item(),
        "different_elements": torch.count_nonzero(delta).item(),
    }
    if not (metrics["cosine"] >= 0.99999 and metrics["relative_l2"] <= 0.003):
        raise ValueError(f"PyTorch full check failed: {metrics}")
    return metrics


@torch.inference_mode()
def probe(fn, seed, device, *, balanced=False):
    from kda.harness import hip_timer

    args, matrices = inputs(seed, device, balanced)
    x, _, _, ids, weights, _, _ = args
    output = fn(*args)
    if (
        output.shape != (M, H)
        or output.dtype != torch.bfloat16
        or not torch.isfinite(output).all().item()
    ):
        raise ValueError("invalid full MoE output")
    expected = reference(x, ids, weights, *matrices)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
        replayed = fn(*args)
    if replayed.data_ptr() == output.data_ptr():
        raise ValueError("replay aliased the eager output")
    replays = 32
    for iteration in range(replays):
        graph.replay()
        if not torch.equal(output, replayed):
            changed = torch.count_nonzero(output != replayed).item()
            raise ValueError(
                f"graph replay {iteration} differs from eager in {changed} elements"
            )
    metrics = check_reference(replayed, expected)
    samples = hip_timer.time_reference(
        torch, device, fn, args, warmup=3, iters=21, graph=True, keep_busy=False
    )
    # Exercise stale-pointer and cached-sort bugs without timing the mutations.
    # The existing graph must use fresh activations, expert IDs and route weights.
    x.neg_()
    ids.copy_(ids.flip(0))
    weights.copy_(weights.flip(0))
    graph.replay()
    updated = fn(*args)
    if torch.equal(output, updated) or not torch.equal(updated, replayed):
        raise ValueError("replay failed after changing activations and routes")
    rebound = check_reference(replayed, reference(x, ids, weights, *matrices))
    return dict(
        seed=seed,
        checked_replays=replays,
        balanced=balanced,
        tokens=M,
        experts=EXPERTS,
        routes=ROUTES,
        hidden=H,
        intermediate=I,
        flydsl=version("flydsl"),
        torch_hip_version=torch.version.hip,
        timer=hip_timer.NAME,
        graph_median_ms=statistics.median(samples),
        samples_ms=samples,
        rebound=rebound,
        **metrics,
    )


def main():
    from kda.harness import rocm

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "solution", nargs="?", type=Path, help="trusted export_zty.py directory"
    )
    source.add_argument(
        "--hub", type=Path, help="trusted local kda.export hub directory"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        parser.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx950"):
        parser.error("expected gfx950")
    if version("flydsl") != "0.2.2+zty.c9e477e":
        parser.error("use the pinned zty_dev_moe worker")
    if args.hub:
        from kernels import get_local_kernel

        run = get_local_kernel(
            args.hub.resolve(strict=True), trust_remote_code=True
        ).run
    else:
        sys.path.insert(0, str(args.solution.resolve(strict=True)))
        from kimi_fp4_moe_16384_opt_simplify import (
            run_kimi_fp4_mxfp4_moe_16384_all_flydsl as run,
        )

    device = torch.device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        result = probe(run, args.seed, device, balanced=args.balanced)
    implementation = Path(inspect.getfile(run))
    result["implementation_sha256"] = hashlib.sha256(
        implementation.read_bytes()
    ).hexdigest()
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
