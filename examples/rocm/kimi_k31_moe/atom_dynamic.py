# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use as kernel.py beside baseline.py in an ATOM --cases directory."""

from . import baseline

run = baseline.run


def make_cases(module, target):
    return baseline.make_cases(module, target, focus=16291, guard=2049)
