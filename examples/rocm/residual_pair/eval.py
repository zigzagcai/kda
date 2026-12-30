# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small model-derived KDA workload with no external dataset."""

from pathlib import Path

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def inputs(entry, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed_for_entry("residual_pair", entry))
    return tuple(
        torch.randn(
            (entry["axes"]["tokens"], 7168),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        for _ in range(3)
    )


def main(argv=None, *, timing_mode="cuda_graph"):
    return run_task(
        name="residual_pair",
        task_dir=ROOT,
        workloads=[
            {"suite": "official", "id": f"t{n}", "axes": {"tokens": n}}
            for n in (16, 4096)
        ],
        make_inputs=inputs,
        baseline_fn=load_kernel(ROOT / "baseline.py", "residual_baseline"),
        input_names=("x", "ffn", "shared"),
        atol=0.0,
        rtol=0.0,
        scale_atol_by_rms=False,
        group_axis="tokens",
        warmup=3,
        iters=20,
        trials=3,
        timing_mode=timing_mode,
        argv=argv,
    )


if __name__ == "__main__":
    mode = ROOT / "mode.txt"
    main(timing_mode=mode.read_text().strip() if mode.is_file() else "cuda_graph")
