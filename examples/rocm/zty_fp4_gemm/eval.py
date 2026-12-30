# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time zty_dev_moe dense MXFP4 GEMM and verify changes to all packed tensors."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    sys.path.insert(0, str(ROOT / "baseline"))
    try:
        baseline = load_kernel(ROOT / "baseline/kernel.py", "zty_fp4_baseline")
    finally:
        sys.path.pop(0)
    cases = SimpleNamespace(**runpy.run_path(str(ROOT / "atom_cases.py")))
    checked = set()

    def inputs(entry, device):
        shape = tuple(entry["axes"][axis] for axis in ("m", "n", "k"))
        args, expected = cases.inputs(
            shape,
            seed_for_entry("zty_fp4_gemm", entry),
            device,
            check=shape not in checked,
        )
        if expected is not None:
            result = baseline(*args)
            if result.dtype != torch.bfloat16 or not torch.equal(result, expected):
                raise ValueError(
                    f"four-wave reference disagrees with PyTorch for {shape}"
                )
            checked.add(shape)
        return args

    mode = ROOT / "mode.txt"
    return run_task(
        name="zty_fp4_gemm",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": f"m{m}_n{n}_k{k}",
                "axes": {"m": m, "n": n, "k": k},
                "rebind_refresh": (0, 1, 2, 3),
            }
            for m, n, k in cases.SHAPES
        ],
        make_inputs=inputs,
        baseline_fn=baseline,
        input_names=("a", "b", "sa", "sb"),
        atol=0.0,
        rtol=0.0,
        scale_atol_by_rms=False,
        group_axis="m",
        warmup=3,
        iters=10,
        trials=3,
        timing_mode=mode.read_text().strip() if mode.is_file() else "cuda_graph",
        argv=argv,
    )


if __name__ == "__main__":
    main()
