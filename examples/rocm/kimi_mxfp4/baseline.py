# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent E2M1 decoder and weighted reference for KDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter(packed, scales, reverse, weights, out, width: tl.constexpr):
    token = tl.program_id(0)
    column = tl.program_id(1) * width + tl.arange(0, width)
    acc = tl.full((width,), 0, tl.float32)
    for slot in tl.static_range(9):
        row = tl.load(reverse + token * 9 + slot)
        weight = tl.load(weights + row)
        byte = tl.load(packed + row * 3584 + column // 2).to(tl.int32)
        nibble = (byte >> (4 * (column % 2))) & 15
        mag = nibble & 7
        small = 0.5 * mag
        large = tl.where(mag < 6, mag - 2, (mag - 4) * 2)
        magnitude = tl.where(mag <= 4, small, large.to(tl.float32))
        signed = tl.where(nibble < 8, magnitude, -magnitude)
        e8m0 = tl.load(scales + row * 224 + column // 32).to(tl.int32)
        scale = (e8m0 << 23).to(tl.float32, bitcast=True)
        acc = tl.fma(signed * scale, weight, acc)
    tl.store(out + token * 7168 + column, acc)


def run(packed, scales, reverse, weights):
    out = torch.empty((16384, 7168), dtype=torch.bfloat16, device=packed.device)
    _scatter[(16384, 14)](packed, scales, reverse, weights, out, 512)
    return out
