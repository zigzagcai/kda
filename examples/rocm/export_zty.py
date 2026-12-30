# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export an integration sample from a pinned local zty_dev_moe Git tree."""

import argparse
import ast
import shutil
import subprocess
from pathlib import Path

REVISION = "c9e477e59005a72915c7d3b779761ee6c25bb489"
ROOT = Path(__file__).resolve().parent
SCATTER = "kimi_mxfp4_scatter_reduce_q_16384"
FULL_MOE = "run_kimi_fp4_mxfp4_moe_16384_all_flydsl"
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


def export(checkout: Path, solution: Path, *, full_moe: bool = False) -> None:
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
    entry = FULL_MOE if full_moe else SCATTER
    (solution / "kernel.py").write_text(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Source: zigzagcai/zty_FlyDSL@{REVISION}\n"
        "from kimi_fp4_moe_16384_opt_simplify import (\n"
        f"    {entry} as run,\n"
        ")\n"
    )


def export_moe_task(checkout: Path, task: Path) -> None:
    """Build the trusted task directly from Git, independently of the submission."""
    if task.name != "kimi_moe":
        raise ValueError("the task directory must be named kimi_moe")
    template = ROOT / "kimi_moe"
    task.mkdir(parents=True)
    export(checkout, task / "baseline", full_moe=True)
    for name in ("TASK.md", "eval.py"):
        shutil.copyfile(template / name, task / name)
    shutil.copyfile(ROOT / "bench_zty_moe.py", task / "oracle.py")
    shutil.copyfile(template / "task.toml.in", task / "task.toml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument(
        "--moe-task",
        type=Path,
        help="export full MoE and stage its task in a new directory",
    )
    args = parser.parse_args()
    if args.moe_task is not None and args.moe_task.name != "kimi_moe":
        parser.error("--moe-task requires a new directory named kimi_moe")
    export(args.checkout, args.solution, full_moe=args.moe_task is not None)
    if args.moe_task is not None:
        export_moe_task(args.checkout, args.moe_task)
    print(f"{REVISION} -> {args.solution}")
