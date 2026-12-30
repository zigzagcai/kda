# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense 4-wave inputs and an independent FP32 reference on the original layout."""

import torch

SHAPES = (
    (4096, 8192, 4096),
    (8192, 8192, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
)


def shuffle_b(t):
    n, width = t.shape
    return (
        t.view(n // 16, 16, width // 64, 4, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view_as(t)
    )


def shuffle_scale(t):
    rows, width = t.shape
    return (
        t.view(rows // 32, 2, 16, width // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view_as(t)
    )


def decode(t, scale):
    # E2M1 low nibble first. A scale byte represents 2**(e-127) for each 32.
    pos = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    table = torch.tensor(
        pos + tuple(-x for x in pos), dtype=torch.float32, device=t.device
    )
    packed = torch.stack((t & 15, t >> 4), -1).reshape(*scale.shape, 32)
    values = table[packed.int()]
    return (values * (scale.float() - 127).exp2().unsqueeze(-1)).flatten(1)


def inputs(shape, seed, device, *, check=False):
    m, n, k = shape
    g = torch.Generator(device=device).manual_seed(seed)
    options = {"generator": g, "device": device, "dtype": torch.uint8}
    a = torch.randint(256, (m, k // 2), **options)
    b = torch.randint(256, (n, k // 2), **options)
    # All products are multiples of 1/16 and even a worst-case absolute
    # sum in these units is <= 16384 * 36 * 16 < 2**24. This lets us check
    # the entire output exactly, independently of FP32 reduction order.
    sa = torch.randint(126, 128, (m, k // 32), **options)
    sb = torch.randint(126, 128, (n, k // 32), **options)
    expected = None
    if check:
        expected = (decode(a, sa) @ decode(b, sb).T).bfloat16()
    return (a, shuffle_b(b), shuffle_scale(sa), shuffle_scale(sb)), expected


def make_cases(module, target):
    seed = torch.initial_seed()

    def case(shape, offset):
        args, _ = inputs(shape, (seed + offset) % 2**64, torch.device("cuda:0"))
        return lambda: module.run(*args)

    return {"focus": case(SHAPES[2], 0), "guard": case(SHAPES[0], 1)}
