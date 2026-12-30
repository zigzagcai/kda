# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmasked prefill routes and a stable integer sorting oracle."""

import torch

SHAPES = ((8192, 16), (16384, 16), (8192, 9), (16384, 9))


def inputs(shape, seed, device, *, pattern="uniform"):
    n, k = shape
    e = 896 if k == 16 else 385
    gen = torch.Generator(device=device).manual_seed(seed)
    if pattern == "uniform":
        ids = torch.rand((n, e), generator=gen, device=device).topk(k).indices
    elif pattern == "hot":
        # Force long runs, including expert 895 or 384.
        index = torch.rand((n, k), generator=gen, device=device).argsort(dim=1)
        ids = e - 1 - index
    elif pattern == "boundary":
        # The 16-way case crosses both sides of the 512-thread scan.
        index = torch.arange(n * k, device=device).view(n, k)
        ids = (index // (k * 31) * 17 + index % k + min(e - 8, 504)) % e
    else:
        raise ValueError("unknown route distribution")
    return ids.int(), torch.rand((n, k), generator=gen, device=device)


def oracle(ids, weights):
    """Sort the picks, insert 32-row padding, and build the tile map."""
    n, k = ids.shape
    e = 896 if k == 16 else 385
    flat = ids.flatten().long()
    counts = torch.bincount(flat, minlength=e)
    tiles = (counts + 31) // 32
    padding = tiles * 32 - counts
    before = padding.cumsum(0) - padding
    order = flat.argsort(stable=True)
    positions = torch.arange(n * k, device=ids.device) + before[flat[order]]
    length = n * k + 32 * e
    packed = ids.new_full((length,), (k << 24) | n)
    values = weights.new_zeros(length)
    packed[positions] = (((order % k) << 24) | (order // k)).int()
    values[positions] = weights.flatten()[order]
    experts = ids.new_full((length // 32,), -1)
    by_tile = torch.arange(e, device=ids.device, dtype=torch.int32).repeat_interleave(
        tiles
    )
    experts[: len(by_tile)] = by_tile
    return packed, values, experts, ids.new_tensor([len(by_tile) * 32, n])


def make_cases(module, target):
    seed = torch.initial_seed()

    def case(shape, offset):
        args = inputs(shape, (seed + offset) % 2**64, torch.device("cuda:0"))
        return lambda: module.run(*args)

    return {"focus": case((16384, 16), 0), "guard": case((8192, 9), 1)}
