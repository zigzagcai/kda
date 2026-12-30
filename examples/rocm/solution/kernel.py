# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _pair_add_kernel(
    x_ptr, f_ptr, s_ptr, o_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
        f = tl.load(f_ptr + offs)
        s = tl.load(s_ptr + offs)
    else:
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        f = tl.load(f_ptr + offs, mask=m, other=0.0)
        s = tl.load(s_ptr + offs, mask=m, other=0.0)
    h = (x.to(tl.float32) + f.to(tl.float32)).to(tl.bfloat16)
    o = (h.to(tl.float32) + s.to(tl.float32)).to(tl.bfloat16)
    if EVEN:
        tl.store(o_ptr + offs, o)
    else:
        tl.store(o_ptr + offs, o, mask=m)


def run(x, ffn, shared):
    if not (
        x.is_contiguous()
        and ffn.is_contiguous()
        and shared.is_contiguous()
        and x.dtype == torch.bfloat16
        and ffn.dtype == torch.bfloat16
        and shared.dtype == torch.bfloat16
        and x.shape == ffn.shape == shared.shape
    ):
        raise ValueError("expected three matching contiguous BF16 tensors")
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    if n >= (1 << 22):
        BLOCK, warps = 4096, 4
    else:
        BLOCK, warps = 1024, 2
    grid = (triton.cdiv(n, BLOCK),)
    _pair_add_kernel[grid](
        x, ffn, shared, out, n, BLOCK=BLOCK, EVEN=(n % BLOCK == 0), num_warps=warps
    )
    return out
