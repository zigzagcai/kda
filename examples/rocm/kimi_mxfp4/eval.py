# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge the fixed zty_dev_moe scatter/reduce step on synthetic inputs."""

from pathlib import Path

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def inputs(entry, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed_for_entry("kimi_mxfp4", entry))
    options = {"device": device, "generator": generator}
    routes = 16384 * 9
    rows = routes + entry["axes"]["padding"]
    packed = torch.randint(256, (rows, 3584), dtype=torch.uint8, **options)
    scales = torch.randint(120, 131, (rows, 224), dtype=torch.uint8, **options)
    reverse = torch.randperm(rows, dtype=torch.int32, **options)[:routes].clone()
    weights = torch.rand(rows, dtype=torch.float32, **options)
    return packed, scales, reverse, weights


def main(argv=None):
    mode = ROOT / "mode.txt"
    return run_task(
        name="kimi_mxfp4",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": f"padding_{padding}",
                "axes": {"tokens": 16384, "padding": padding},
                "rebind_refresh": (0, 1, 2),
            }
            for padding in (0, 385 * 127)
        ],
        make_inputs=inputs,
        baseline_fn=load_kernel(ROOT / "baseline.py", "scatter_reference"),
        input_names=("packed", "scales", "reverse", "weights"),
        atol=0.0,
        rtol=0.0,
        scale_atol_by_rms=False,
        group_axis="tokens",
        warmup=3,
        iters=10,
        trials=3,
        timing_mode=mode.read_text().strip() if mode.is_file() else "cuda_graph",
        argv=argv,
    )


if __name__ == "__main__":
    main()
