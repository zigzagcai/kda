# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable expert grouping for unmasked prefill on gfx950."""

import threading

import flydsl.compiler as flyc
import torch
from kernels.moe_sorting_kernel import _compile_moe_sorting_multiphase

_local = threading.local()


def _layout(ids, weights):
    if ids.ndim != 2 or weights.shape != ids.shape:
        raise ValueError("expected matching [tokens, routes] inputs")
    tokens, routes = ids.shape
    if tokens not in (8192, 16384) or routes not in (9, 16):
        raise ValueError("expected 8192 or 16384 tokens and 9 or 16 routes")
    if (
        ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or not ids.is_cuda
        or ids.device != weights.device
        or ids.device.index != torch.cuda.current_device()
        or not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (ids, weights))
    ):
        raise ValueError(
            "expected aligned contiguous int32 and float32 on the current GPU"
        )
    return tokens, routes, 896 if routes == 16 else 385


def run(ids, weights):
    """Return packed IDs, weights, 32-row tile experts and two device counts.

    Each token selects distinct, in-range experts. Tile and row padding
    are deterministic, including the unused tail after the padded count.
    """
    n, k, e = _layout(ids, weights)
    dev = ids.device
    rows = n * k + 32 * e
    mesh = e * n // 4
    size = mesh + e + 1
    ws = ids.new_empty(size)
    out = ids.new_full((rows,), (k << 24) | n)
    values = weights.new_zeros(rows)
    blocks = ids.new_full((rows // 32,), -1)
    counts = ids.new_empty(2)
    # No EP mask and no result buffer to clear. The placeholders are
    # never read. One CTA per expert in the final kernel.
    unused = ids.new_empty(1)
    stream = torch.cuda.current_stream(dev)
    args = (
        ids,
        ws,
        weights,
        out,
        values,
        blocks,
        counts,
        unused,
        unused,
        n,
        n,
        mesh,
        0,
        size,
        (n * k + 131071) // 131072,
        (size + 1023) // 1024,
        512,
        e,
        stream,
    )
    key = (dev.index, stream.cuda_stream, n, k)
    cache = getattr(_local, "handles", None)
    if cache is None:
        cache = _local.handles = {}
    if key not in cache:
        if not torch.cuda.get_device_properties(dev).gcnArchName.startswith("gfx950"):
            raise ValueError("expected gfx950")
        launcher = _compile_moe_sorting_multiphase(num_experts=e, topk=k)
        # With real arguments FlyDSL 0.2.2 also runs the initial launch.
        cache[key] = flyc.compile(launcher, *args)
    else:
        cache[key](*args)
    return out, values, blocks, counts
