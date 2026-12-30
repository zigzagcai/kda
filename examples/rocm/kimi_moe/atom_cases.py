# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ATOM cases for the pinned zty_dev_moe full FlyDSL reference package."""

import torch

from .oracle import inputs


def make_cases(module, target):
    seed = torch.initial_seed()

    def case(balanced):
        args, _ = inputs(seed + int(balanced), torch.device("cuda:0"), balanced)
        if balanced:
            # Both GEMMs read contiguous, preshuffled E8M0 bytes. Exercise
            # their flat-storage ABI as well as the per-expert tensor views.
            args = (*args[:-2], args[-2].view(-1), args[-1].view(-1))
        return lambda: module.run(*args)

    return {"focus": case(False), "guard": case(True)}
