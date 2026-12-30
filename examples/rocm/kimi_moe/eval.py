# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score full MoE optimizations against the pinned, synchronized FlyDSL baseline."""

import runpy
import sys
from pathlib import Path

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    # Import the trusted bundle only in the conductor. The spawned worker
    # receives the submission's own directory and resolves its own helpers.
    sys.path.insert(0, str(ROOT / "baseline"))
    try:
        baseline = load_kernel(ROOT / "baseline/kernel.py", "kimi_moe_baseline")
    finally:
        sys.path.pop(0)
    oracle = runpy.run_path(str(ROOT / "oracle.py"))
    checked = set()

    def inputs(entry, device):
        balanced = bool(entry["axes"]["balanced"])
        args, natural = oracle["inputs"](
            seed_for_entry("kimi_moe", entry), device, balanced
        )
        # Check the timing reference once per distribution, outside timing.
        if balanced not in checked:
            x, _, _, ids, weights, _, _ = args
            expected = oracle["reference"](x, ids, weights, *natural)
            actual = baseline(*args)
            oracle["check_reference"](actual, expected)
            checked.add(balanced)
        return args

    mode = ROOT / "mode.txt"
    return run_task(
        name="kimi_moe",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": name,
                "axes": {"tokens": 16384, "balanced": index},
                "rebind_refresh": (1, 2, 3, 5, 6),
            }
            for index, name in enumerate(("routed", "balanced"))
        ],
        make_inputs=inputs,
        baseline_fn=baseline,
        input_names=("x", "w1", "w2", "ids", "weights", "s1", "s2"),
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
