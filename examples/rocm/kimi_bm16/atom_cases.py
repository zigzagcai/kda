# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small zty_dev_moe cases shared by the KDA judge, graph probe and ATOM."""

import torch

SIZES = (4, 8, 16, 32, 64, 128)


def inputs(oracle, tokens, seed, device, *, balanced):
    if tokens not in SIZES:
        raise ValueError("unsupported BM16 batch size")
    # Reuse the full-MoE layout and distribution, but pass only the selected
    # rows to the worker. Keep unshuffled matrices in the reference process.
    full, natural = oracle.inputs(seed, device, balanced)
    args = tuple(
        t[:tokens].clone() if i in (0, 3, 4) else t for i, t in enumerate(full)
    )
    return args, natural


def reference(oracle, args, natural):
    """Independent projection and ordered reduction using unshuffled weights."""
    x, _, _, ids, weights, _, _ = args
    first, second = natural
    tokens, routes = ids.shape
    chosen = ids.flatten().long()
    counts = torch.bincount(chosen, minlength=len(first[0])).tolist()
    order = chosen.argsort().split(counts)
    hidden = oracle.requantize(x)
    slots = x.new_empty((tokens * routes, x.shape[-1]))
    for expert, rows in enumerate(order):
        if rows.numel() == 0:
            continue
        w1 = oracle.decode(first[0][expert], first[1][expert])
        w2 = oracle.decode(second[0][expert], second[1][expert])
        gate, up = torch.nn.functional.linear(hidden[rows // routes], w1).chunk(
            2, dim=-1
        )
        intermediate = oracle.requantize(torch.nn.functional.silu(gate) * up)
        # BM16 applies weights directly to FP32 projections, with one BF16
        # rounding per route. The 16k path instead requantizes GEMM2 to FP4.
        projected = torch.nn.functional.linear(intermediate, w2)
        slots[rows] = (projected * weights.reshape(-1, 1)[rows]).bfloat16()
    acc = torch.zeros_like(x, dtype=torch.float32)
    for index in range(routes):
        acc.add_(slots[index::routes])
    return acc.bfloat16()


def make_cases(module, target):
    from . import oracle

    seed = torch.initial_seed()

    def case(n, balanced):
        args, _ = inputs(oracle, n, seed + n, torch.device("cuda:0"), balanced=balanced)
        return lambda: module.run(*args)

    return {"focus": case(128, False), "guard": case(4, True)}
