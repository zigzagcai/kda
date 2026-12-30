# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sequential FP32 accumulation with one BF16 store."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(x, y, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    offset = i * BLOCK + tl.arange(0, BLOCK)
    base = (i // (3584 // BLOCK)) * (15 * 3584) + offset
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(16):
        acc += tl.load(x + base + k * 3584).to(tl.float32)
    tl.store(y + offset, acc)


def run(x):
    y = torch.empty((x.shape[0], 3584), dtype=x.dtype, device=x.device)
    _reduce[(x.shape[0] * 7,)](x, y, 512, num_warps=1)
    return y
