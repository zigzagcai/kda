# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""zty_dev_moe BM16 with one BF16 slot per route and an ordered FP32 sum."""

import threading

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from bm16_layout import validate
from kimi_fp4_moe_small_bm16 import (
    kimi_mxfp4_gemm1_inline_bm16,
    kimi_mxfp4_gemm2_slots_bm16,
    kimi_mxfp4_sort_zero_init_bm16,
)


@flyc.kernel(name="kda_zty_bm16_reduce_k9_h7168")
def reduce_routes(x: fx.Tensor, out: fx.Tensor):
    # Fourteen 64-lane waves per token. Each lane reads eight adjacent BF16s.
    wave = fx.block_idx.x
    lane = fx.thread_idx.x
    token = wave // 14
    dst_index = wave * 64 + lane
    start = dst_index + token * (8 * 896)
    layout = fx.make_layout(8, 1)
    src = fx.logical_divide(fx.rocdl.make_buffer_tensor(x), layout)
    dst = fx.logical_divide(fx.rocdl.make_buffer_tensor(out), layout)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
    rows = [fx.make_rmem_tensor(8, fx.BFloat16) for _ in fx.range_constexpr(9)]
    for k in fx.range_constexpr(9):
        fx.copy_atom_call(load, fx.slice(src, (None, start + k * 896)), rows[k])
    acc = fx.full(8, 0.0, fx.Float32)
    for k in fx.range_constexpr(9):
        acc = acc + rows[k].load().to(fx.Float32)
    rows[0].store(acc.to(fx.BFloat16))
    fx.copy_atom_call(store, rows[0], fx.slice(dst, (None, dst_index)))


@flyc.jit
def launch_reduce_routes(x: fx.Tensor, out: fx.Tensor, n: fx.Int32, stream: fx.Stream):
    reduce_routes(x, out).launch(grid=(n * 14, 1, 1), block=(64, 1, 1), stream=stream)


_local = threading.local()


def run(x, w1, w2, ids, weights, s1, s2):
    n = validate(x, w1, w2, ids, weights, s1, s2)
    order = kimi_mxfp4_sort_zero_init_bm16(ids, weights, m=n)
    q, scales = kimi_mxfp4_gemm1_inline_bm16(
        x, w1, s1, order.sorted_expert_ids, order.m_indices, order.cumsum_tensor, m=n
    )
    slots = x.new_empty((n, 9, 7168))
    kimi_mxfp4_gemm2_slots_bm16(
        q,
        scales,
        w2,
        s2,
        order.sorted_expert_ids,
        order.cumsum_tensor,
        order.sorted_token_ids,
        order.sorted_weights,
        slots,
        m=n,
    )
    # The sort allocates and clears a full output. Reuse it for the final sum.
    out = order.atomic_output
    key = (x.device, n)
    args = (slots.view(-1), out.view(-1), n, torch.cuda.current_stream(x.device))
    if getattr(_local, "key", None) != key:
        _local.dispatch = flyc.compile(launch_reduce_routes, *args)
        _local.key = key
    else:
        _local.dispatch(*args)
    return out
