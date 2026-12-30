# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge stable routing against the pinned sorter after a PyTorch check."""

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
        baseline = load_kernel(ROOT / "baseline/kernel.py", "zty_sort_reference")
    finally:
        sys.path.pop(0)
    cases = SimpleNamespace(**runpy.run_path(str(ROOT / "atom_cases.py")))
    checked = set()

    def inputs(entry, device):
        shape = tuple(entry["axes"][axis] for axis in ("tokens", "routes"))
        args = cases.inputs(shape, seed_for_entry("zty_moe_sort", entry), device)
        if shape not in checked:
            got = baseline(*args)
            expected = cases.oracle(*args)
            if not all(
                v.dtype == ref.dtype and torch.equal(v, ref)
                for v, ref in zip(got, expected, strict=True)
            ):
                raise ValueError(f"zty sort disagrees with stable argsort for {shape}")
            checked.add(shape)
        return args

    mode = ROOT / "mode.txt"
    return run_task(
        name="zty_moe_sort",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": f"n{n}_k{k}",
                "axes": {"tokens": n, "routes": k},
                "rebind_refresh": (0, 1),
            }
            for n, k in cases.SHAPES
        ],
        make_inputs=inputs,
        baseline_fn=baseline,
        input_names=("ids", "weights"),
        output_names=("packed", "values", "experts", "counts"),
        atol=0.0,
        rtol=0.0,
        scale_atol_by_rms=False,
        group_axis="tokens",
        warmup=3,
        iters=20,
        trials=3,
        timing_mode=mode.read_text().strip() if mode.is_file() else "cuda_graph",
        argv=argv,
    )


if __name__ == "__main__":
    main()
