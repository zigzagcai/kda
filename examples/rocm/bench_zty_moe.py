# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the full, fixed zty_dev_moe path on synthetic MXFP4 weights.

Run this integration probe only with the trusted output of export_zty.py.
It times the complete graph, checks all outputs for finiteness, and compares
sampled token rows with a separate PyTorch implementation of both projections.
This is not a scored submission or a Kimi-K3.1-Pro model benchmark.
"""

import argparse
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import torch

from kda.harness import hip_timer, rocm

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
    """Round each 32-column block to MXFP4, then dequantize for torch.bmm."""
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
    """Evaluate selected tokens with all nine routes and unshuffled weights."""
    outputs = []
    for row, experts, probs in zip(x, ids, weights, strict=True):

        def project(pair, vector, chosen=experts):
            q, scales = pair
            w = decode(q[chosen], scales[chosen])
            return torch.bmm(w, vector.unsqueeze(-1)).squeeze(-1)

        hidden = requantize(row).expand(ROUTES, -1)
        gate, up = project(first, hidden).chunk(2, dim=-1)
        intermediate = requantize(torch.nn.functional.silu(gate) * up)
        result = requantize(project(second, intermediate), truncate_max=True)
        outputs.append((result * probs[:, None]).sum(0))
    return torch.stack(outputs).bfloat16()


def inputs(seed, device):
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
    return (x, a, b, ids, weights, sa, sb), (first, second)


@torch.inference_mode()
def probe(fn, seed, device):
    args, matrices = inputs(seed, device)
    x, _, _, ids, weights, _, _ = args
    output = fn(*args)
    if (
        output.shape != (M, H)
        or output.dtype != torch.bfloat16
        or not torch.isfinite(output).all().item()
    ):
        raise ValueError("invalid full MoE output")
    sample = torch.linspace(0, M - 1, 16, device=device).long()
    expected = reference(x[sample], ids[sample], weights[sample], *matrices).float()
    actual = output[sample].float()
    delta = actual - expected
    # Block-scale changes near FP4 rounding boundaries can affect entire groups.
    # Report both errors. Only the dedicated scatter task checks exact equality.
    metrics = {
        "sampled_rows": len(sample),
        "cosine": torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0
        ).item(),
        "relative_l2": (delta.norm() / expected.norm()).item(),
        "max_abs": delta.abs().max().item(),
    }
    if not (metrics["cosine"] >= 0.99 and metrics["relative_l2"] <= 0.15):
        raise ValueError(f"PyTorch sample check failed: {metrics}")
    samples = hip_timer.time_reference(
        torch, device, fn, args, warmup=3, iters=21, graph=True, keep_busy=False
    )
    return dict(
        seed=seed,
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
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path, help="trusted export_zty.py directory")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        parser.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx950"):
        parser.error("expected gfx950")
    if version("flydsl") != "0.2.2+zty.c9e477e":
        parser.error("use the pinned zty_dev_moe worker")
    sys.path.insert(0, str(args.solution.resolve(strict=True)))
    from kimi_fp4_moe_16384_opt_simplify import run_kimi_fp4_mxfp4_moe_16384_all_flydsl

    device = torch.device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        result = probe(run_kimi_fp4_mxfp4_moe_16384_all_flydsl, args.seed, device)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
