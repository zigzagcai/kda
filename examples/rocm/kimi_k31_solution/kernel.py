# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3.1-Pro routed expert reduction on gfx950."""

import threading

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel(name="kimi_k31_reduce_bf16_k16_h3584")
def reduce_routes(x: fx.Tensor, out: fx.Tensor):
    # Seven 64-lane waves per token. Each lane reads eight adjacent BF16s.
    wave = fx.block_idx.x
    lane = fx.thread_idx.x
    token = wave // 7
    dst_index = wave * 64 + lane
    start = dst_index + token * (15 * 448)
    layout = fx.make_layout(8, 1)
    src = fx.logical_divide(fx.rocdl.make_buffer_tensor(x), layout)
    dst = fx.logical_divide(fx.rocdl.make_buffer_tensor(out), layout)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
    rows = [fx.make_rmem_tensor(8, fx.BFloat16) for _ in fx.range_constexpr(16)]
    for k in fx.range_constexpr(16):
        fx.copy_atom_call(load, fx.slice(src, (None, start + k * 448)), rows[k])
    acc = fx.full(8, 0.0, fx.Float32)
    for k in fx.range_constexpr(16):
        acc = acc + rows[k].load().to(fx.Float32)
    rows[0].store(acc.to(fx.BFloat16))
    fx.copy_atom_call(store, rows[0], fx.slice(dst, (None, dst_index)))


@flyc.jit
def launch_reduce_routes(x: fx.Tensor, out: fx.Tensor, n: fx.Int32, stream: fx.Stream):
    reduce_routes(x, out).launch(grid=(n * 7, 1, 1), block=(64, 1, 1), stream=stream)


_local = threading.local()


def run(x, *, out=None):
    """Sum preweighted routes. A caller may provide a separate output buffer."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[1:] != (16, 3584)
        or not 1 <= x.shape[0] <= 16384
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise ValueError("expected aligned contiguous BF16 [1..16384, 16, 3584]")
    n = x.shape[0]
    if out is None:
        out = x.new_empty((n, 3584))
    elif (
        out.shape != (n, 3584)
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
        or out.data_ptr() % 16
        or out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    ):
        raise ValueError("expected separate aligned contiguous BF16 [tokens, 3584]")

    # Both supported versions launch once when compiling with real tensors.
    # Reuse only the last specialization on this thread. The new arguments
    # carry the live buffers and the current stream on every call.
    key = (x.device, n)
    args = (x.view(-1), out.view(-1), n, torch.cuda.current_stream(x.device))
    if getattr(_local, "key", None) != key:
        _local.dispatch = flyc.compile(launch_reduce_routes, *args)
        _local.key = key
    else:
        _local.dispatch(*args)
    return out
