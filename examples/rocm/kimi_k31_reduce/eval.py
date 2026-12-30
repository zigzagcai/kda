# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge the Kimi-K3.1-Pro routed expert reduction on synthetic inputs."""

from pathlib import Path

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def inputs(entry, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed_for_entry("kimi_k31_reduce", entry))
    x = torch.randn(
        (entry["axes"]["tokens"], 16, 3584),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    # Moving the unit contribution across the cancellation changes the result.
    x[:, 0, :8] = 2**25
    x[:, 1, :8] = 1
    x[:, 2, :8] = -(2**25)
    x[:, 3:, :8] = 1
    return (x,)


def main(argv=None):
    mode = ROOT / "mode.txt"
    return run_task(
        name="kimi_k31_reduce",
        task_dir=ROOT,
        workloads=[
            {"suite": "official", "id": f"t{n}", "axes": {"tokens": n}}
            for n in (8192, 16384)
        ],
        make_inputs=inputs,
        baseline_fn=load_kernel(ROOT / "baseline.py", "k31_reduce_reference"),
        input_names=("x",),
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
