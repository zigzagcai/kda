# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic entry point for the original zty_dev_moe BF16 atomic path."""

from bm16_layout import validate
from kimi_fp4_moe_small_bm16 import run_kimi_fp4_mxfp4_moe_small_bm16_all_flydsl


def run(x, w1, w2, ids, weights, s1, s2):
    validate(x, w1, w2, ids, weights, s1, s2)
    return run_kimi_fp4_mxfp4_moe_small_bm16_all_flydsl(
        x, w1, w2, weights, ids, w1_scale=s1, w2_scale=s2
    )
