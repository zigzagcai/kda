# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the storage contract before passing raw addresses to FlyDSL."""

import torch


def validate(x, w1, w2, ids, weights, s1, s2):
    if x.ndim != 2 or x.shape[0] not in (4, 8, 16, 32, 64, 128):
        raise ValueError("expected 4, 8, 16, 32, 64 or 128 tokens")
    n = x.shape[0]
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("expected tensors on the current GPU")
    for tensor, shape, dtype in (
        (x, (n, 7168), torch.bfloat16),
        (w1, (385, 1024, 3584), torch.uint8),
        (w2, (385, 7168, 256), torch.uint8),
        (ids, (n, 9), torch.int32),
        (weights, (n, 9), torch.float32),
        (s1, (385, 1024, 224), torch.uint8),
        (s2, (385, 7168, 16), torch.uint8),
    ):
        if (
            tensor.device != x.device
            or tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"expected aligned contiguous {dtype} {shape} on {x.device}"
            )
    return n
