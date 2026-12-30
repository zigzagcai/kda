# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export an integration sample from a pinned local zty_dev_moe Git tree."""

import argparse
import ast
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


def _helpers(data: bytes) -> bytes:
    """Extract only dependencies of the all-FlyDSL module, without importing AITER.

    Its sibling also defines an unrelated mixed AITER/FlyDSL path. Recent AITER
    builds require a different FlyDSL ABI and reject this pinned compiler.
    """
    text = data.decode()
    names = {"TOKEN", "MODEL_DIM", "INTER_DIM", "EXPERTS", "TOPK", "_run_compiled"}
    parts = [f"# Extracted from zigzagcai/zty_FlyDSL@{REVISION}, kimi_fp4_moe_16384.py"]
    for stmt in ast.parse(text).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
        elif isinstance(stmt, ast.FunctionDef):
            name = stmt.name
        else:
            continue
        if name in names:
            parts.append(ast.get_source_segment(text, stmt))
            names.remove(name)
    if names:
        raise ValueError(f"Missing zty helpers: {sorted(names)}")
    return ("\n".join(parts) + "\n").encode()


def _protect_lds(data: bytes) -> bytes:
    """Keep all four waves' reads ahead of the next fill of the same A slot."""
    before = b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])"
    if data.count(before) != 1:
        raise ValueError("Unexpected zty GEMM1 staging sequence")
    return data.replace(
        before,
        b"            # KDA modification: finish all waves' LDS reads before slot reuse.\n"
        b"            gpu.barrier()\n" + before,
    )


def export(checkout: Path, solution: Path) -> None:
    # Never import the checkout or execute its GPU selection or benchmark scripts.
    blobs = {
        name: subprocess.check_output(
            ["git", "-C", str(checkout), "cat-file", "blob", f"{REVISION}:{name}"]
        )
        for name in SOURCES
    }
    shared = "kimi_fp4_moe_16384.py"
    blobs[shared] = _helpers(blobs[shared])
    moe = "kimi_fp4_moe_16384_opt_simplify.py"
    blobs[moe] = _protect_lds(blobs[moe])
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
