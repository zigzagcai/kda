# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export an integration sample from a pinned local zty_dev_moe Git tree."""

import argparse
import subprocess
from pathlib import Path

REVISION = "c9e477e59005a72915c7d3b779761ee6c25bb489"
SOURCES = (
    "LICENSE",
    "kimi_fp4_moe_16384.py",
    "kimi_fp4_moe_16384_opt_simplify.py",
    "kernels/__init__.py",
    "kernels/kernels_common.py",
    "kernels/layout_utils.py",
    "kernels/mfma_epilogues.py",
    "kernels/mfma_preshuffle_pipeline.py",
)


def export(checkout: Path, solution: Path) -> None:
    # Never import the checkout or execute its GPU selection or benchmark scripts.
    blobs = {
        name: subprocess.check_output(
            ["git", "-C", str(checkout), "cat-file", "blob", f"{REVISION}:{name}"]
        )
        for name in SOURCES
    }
    solution.mkdir(parents=True)
    for name, data in blobs.items():
        path = solution / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (solution / "kernel.py").write_text(
        f"# Source: zigzagcai/zty_FlyDSL@{REVISION}\n"
        "from kimi_fp4_moe_16384_opt_simplify import (\n"
        "    kimi_mxfp4_scatter_reduce_q_16384 as run,\n"
        ")\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("solution", type=Path)
    args = parser.parse_args()
    export(args.checkout, args.solution)
    print(f"{REVISION} -> {args.solution}")
