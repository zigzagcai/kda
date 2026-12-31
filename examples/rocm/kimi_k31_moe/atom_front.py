# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use as ATOM kernel.py alongside baseline.py and front.py."""

import torch

from . import baseline, front


def run(x, w1, w2, weights, ids, s1, s2, valid):
    return baseline.run(front.latent(x), w1, w2, weights, ids, s1, s2, valid)


def make_cases(module, target):
    def case(tokens):
        args = baseline.inputs(tokens, torch.initial_seed(), torch.device("cuda:0"))
        full = front.with_front(args)
        return lambda: module.run(*full)

    return {"focus": case(4095), "guard": case(4096)}
