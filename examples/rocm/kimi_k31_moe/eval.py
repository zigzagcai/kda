# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score one full TP8 routed-expert shard with the serving FlyDSL ABI."""

import os
import runpy
from pathlib import Path

from kda.harness.bench_common import seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    # Only compile the measured shapes in each worker. AITER can otherwise
    # start unrelated GPU warm-up processes from a serving configuration.
    os.environ["AITER_FLYDSL_AOT_WARM_UP"] = "0"
    os.environ["AITER_FLYDSL_AOT_WARM_UP_SHAPES"] = "0"
    baseline = runpy.run_path(str(ROOT / "baseline.py"))
    front = (
        runpy.run_path(str(ROOT / "front.py"))
        if (ROOT / "merged_front").is_file()
        else None
    )

    def make_inputs(entry, device):
        seed = seed_for_entry("kimi_k31_moe", entry)
        args = baseline["inputs"](entry["axes"]["tokens"], seed, device)
        return front["with_front"](args) if front else args

    def run(x, *args):
        return baseline["run"](front["latent"](x), *args)

    mode = ROOT / "mode.txt"
    lengths = baseline[
        "RUNTIME_LENGTHS"
        if front or (ROOT / "runtime_lengths").is_file()
        else "FIXED_LENGTHS"
    ]
    return run_task(
        name="kimi_k31_moe",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": f"front-t{n}" if front else f"t{n}",
                "axes": {"tokens": n},
                "rebind_refresh": (1, 2, 4, 5, 6),
            }
            for n in lengths
        ],
        make_inputs=make_inputs,
        baseline_fn=run if front else baseline["run"],
        input_names=("x", "w1", "w2", "weights", "ids", "s1", "s2", "valid"),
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
