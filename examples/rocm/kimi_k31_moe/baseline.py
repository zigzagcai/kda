# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AITER reference and inputs shared by the native and ATOM KDA drivers."""

from importlib.metadata import version

import torch

EXPERTS, HIDDEN, INTER, ROUTES = 896, 3584, 384, 16
PREFIX = 1536 + EXPERTS  # TP8 shared gate/up and replicated router
FIXED_LENGTHS = (8192, 16384)
# Exercise all three capacities in both directions, including the two
# original cases. Keep these shapes in task-owned code, outside the solution.
RUNTIME_LENGTHS = (2049, 16383, 12288, 4095, 4096, 4097, 8191, 8192, 8193, 16291, 16384)


def _weights(rows, cols, gate, options):
    from aiter import dtypes
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    config = {"experts_cnt": EXPERTS, "is_guinterleave": False, "gate_up": gate}
    packed = torch.randint(
        256, (EXPERTS, rows, cols // 2), dtype=torch.uint8, **options
    )
    raw = torch.randint(
        118, 122, (EXPERTS * rows, cols // 32), dtype=torch.uint8, **options
    )
    matrix = moe_shuffle_weight(packed.view(dtypes.fp4x2), **config)
    scales = moe_shuffle_scale(raw, **config)
    if scales.shape != (EXPERTS * rows, ((cols + 255) // 256) * 8):
        raise ValueError("unexpected AITER scale padding")
    # Exchange ordinary byte tensors. Reconstruct the FP4 view and shuffled
    # metadata independently on each side of the candidate worker boundary.
    return matrix.view(torch.uint8), scales.view(torch.uint8)


def _routes(tokens, options, *, skewed):
    scores = torch.randn((tokens, EXPERTS), **options)
    if skewed:
        scores += torch.randn(EXPERTS, **options) * 1.6
    values, ids = scores.topk(ROUTES)
    return values.softmax(dim=1), ids.int()


def inputs(tokens, seed, device):
    if tokens not in RUNTIME_LENGTHS or version("flydsl") != "0.6.0":
        raise ValueError("expected Kimi TP8 prefill with serving FlyDSL 0.6.0")
    options = {
        "device": device,
        "generator": torch.Generator(device=device).manual_seed(seed),
    }
    w1, s1 = _weights(2 * INTER, HIDDEN, True, options)
    w2, s2 = _weights(HIDDEN, INTER, False, options)
    x = torch.randn((tokens, HIDDEN), dtype=torch.bfloat16, **options)
    weights, ids = _routes(tokens, options, skewed=tokens <= 8192)
    valid = torch.full((1,), tokens, device=device, dtype=torch.int32)
    return x, w1, w2, weights, ids, s1, s2, valid


def _latent(x):
    # Native eager timing loads this module directly in a separate trusted
    # worker. Keep the slice here so graph, eager and ATOM use the same K.
    if x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous():
        if x.shape[1] == HIDDEN:
            return x
        if 2049 <= len(x) < 4096 and x.shape[1] == PREFIX + HIDDEN:
            return x[:, PREFIX:]
    raise ValueError("unexpected Kimi TP8 front layout")


def run(x, w1, w2, weights, ids, s1, s2, valid):
    x = _latent(x)
    if w1.shape != (EXPERTS, 2 * INTER, HIDDEN // 2) or w2.shape != (
        EXPERTS,
        HIDDEN,
        INTER // 2,
    ):
        raise ValueError("unexpected Kimi TP8 MXFP4 weight layout")

    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe

    first, second = w1.view(dtypes.fp4x2), w2.view(dtypes.fp4x2)
    first.is_shuffled = second.is_shuffled = True
    return fused_moe(
        x,
        first,
        second,
        weights,
        ids,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        w1_scale=s1,
        w2_scale=s2,
        num_local_tokens=valid,
        doweight_stage1=False,
        swiglu_limit=0.0,
        beta=4.0,
        linear_beta=25.0,
        gate_mode="separated",
    )


def make_cases(module, target, *, focus=16384, guard=8192):
    def case(tokens):
        args = inputs(tokens, torch.initial_seed(), torch.device("cuda:0"))
        return lambda: module.run(*args)

    return {"focus": case(focus), "guard": case(guard)}
