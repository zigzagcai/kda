# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host entry point for zty_dev_moe's four-wave MXFP4 GEMM on gfx950."""

import flydsl.compiler as flyc
import torch
from kernels.fp4_gemm_4wave import compile_fp4_gemm_4w

STATIC_MN = True
_COMPILED = {}


def _shape(a, b, sa, sb):
    # No masked epilogue. K needs at least the prologue and drain and a
    # whole number of unroll groups. Keep every 32-bit byte offset in range.
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected packed A[M,K/2] and shuffled B[N,K/2]")
    m, packed_k = a.shape
    n, k = b.shape[0], 2 * packed_k
    if not (
        256 <= m <= 16384
        and m % 256 == 0
        and 256 <= n <= 16384
        and n % 256 == 0
        and 2048 <= k <= 16384
        and k % 512 == 0
    ):
        raise ValueError(
            "expected M,N multiples of 256 and K a multiple of 512 in range"
        )
    if not a.is_cuda or a.device.index != torch.cuda.current_device():
        raise ValueError("expected tensors on the current GPU")
    for t, shape in (
        (a, (m, k // 2)),
        (b, (n, k // 2)),
        (sa, (m, k // 32)),
        (sb, (n, k // 32)),
    ):
        if (
            t.device != a.device
            or t.shape != shape
            or t.dtype != torch.uint8
            or not t.is_contiguous()
            or t.data_ptr() % 16
        ):
            raise ValueError(f"expected aligned contiguous uint8 {shape} on {a.device}")
    return m, n, k


def run(a, b, sa, sb):
    m, n, k = _shape(a, b, sa, sb)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    stream = torch.cuda.current_stream(a.device)
    args = (
        a.view(-1),
        b.view(-1),
        out.view(-1),
        sa.view(-1),
        sb.view(-1),
        m,
        n,
        stream,
    )
    # A compiled handle owns argument storage. Do not share it between streams.
    key = (a.device.index, stream.cuda_stream, m, n, k)
    compiled = _COMPILED.get(key)
    if compiled is None:
        if not torch.cuda.get_device_properties(a.device).gcnArchName.startswith(
            "gfx950"
        ):
            raise ValueError("the four-wave MXFP4 kernel requires gfx950")
        # With just one column tile the pinned static swizzle returns
        # Python 0 for tile_j. Its DMA path expects an IR value instead.
        mn = (m, n) if STATIC_MN and n > 256 else None
        launch = compile_fp4_gemm_4w(K=k, MN=mn)
        # In FlyDSL 0.2.2, compile executes this first launch.
        _COMPILED[key] = flyc.compile(launch, *args)
    else:
        compiled(*args)
    return out
