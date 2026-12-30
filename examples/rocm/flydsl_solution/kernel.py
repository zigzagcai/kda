# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fuse two BF16 additions, preserving the intermediate rounding."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel
def residual_pair(x: fx.Tensor, ffn: fx.Tensor, shared: fx.Tensor, out: fx.Tensor):
    # A row contains exactly seven tiles of 128 threads x 8 BF16 elements.
    i = fx.block_idx.x * 128 + fx.thread_idx.x
    layout = fx.make_layout(8, 1)
    copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    a = fx.make_rmem_tensor(8, fx.BFloat16)
    b = fx.make_rmem_tensor(8, fx.BFloat16)
    c = fx.make_rmem_tensor(8, fx.BFloat16)
    fx.copy_atom_call(copy, fx.slice(fx.logical_divide(x, layout), (None, i)), a)
    fx.copy_atom_call(copy, fx.slice(fx.logical_divide(ffn, layout), (None, i)), b)
    fx.copy_atom_call(copy, fx.slice(fx.logical_divide(shared, layout), (None, i)), c)
    first = (a.load().to(fx.Float32) + b.load().to(fx.Float32)).to(fx.BFloat16)
    a.store((first.to(fx.Float32) + c.load().to(fx.Float32)).to(fx.BFloat16))
    fx.copy_atom_call(copy, a, fx.slice(fx.logical_divide(out, layout), (None, i)))


@flyc.jit
def launch_residual(
    x: fx.Tensor,
    ffn: fx.Tensor,
    shared: fx.Tensor,
    out: fx.Tensor,
    tiles: fx.Int32,
    stream: fx.Stream,
):
    residual_pair(x, ffn, shared, out).launch(
        grid=(tiles, 1, 1), block=(128, 1, 1), stream=stream
    )


def run(x, ffn, shared):
    out = torch.empty_like(x)
    if x.numel():
        launch_residual(
            x.view(-1),
            ffn.view(-1),
            shared.view(-1),
            out.view(-1),
            x.numel() // 1024,
            torch.cuda.current_stream(x.device),
        )
    return out
