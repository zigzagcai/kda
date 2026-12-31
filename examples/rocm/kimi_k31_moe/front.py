# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve Kimi's merged projection across the worker's tensor copies."""

PREFIX = 1536 + 896  # TP8 shared gate/up and replicated router
HIDDEN = 3584
SPLIT = 4096


def with_front(args):
    x, *rest = args
    if len(x) >= SPLIT:
        return args
    # Transport all three projections. Cloning just the view would make the
    # candidate's input contiguous and omit the cost of packing latent rows.
    # Use finite padding since the worker checks every input for mutation.
    front = x.new_full((len(x), PREFIX + HIDDEN), -31.0)
    front[:, PREFIX:].copy_(x)
    return (front, *rest)
