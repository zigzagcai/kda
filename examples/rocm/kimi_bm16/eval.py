# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check and time ordered BM16 on all six zty_dev_moe batch sizes."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import run_task

ROOT = Path(__file__).resolve().parent


def _timed_ids(entry, device):
    """Match expert occupancy across samples without reusing the routing map."""
    n = entry["axes"]["tokens"]

    # Each expert consumes ceil(num_routes / 16) blocks. Different random
    # populations can change the work more than the proposed optimization.
    # The judge secret selects one population per shape. Both permutations
    # vary with the hidden sample index, as do all weights and activations.
    def generator(namespace, row):
        return torch.Generator(device=device).manual_seed(
            seed_for_entry(namespace, row)
        )

    base = generator("bm16_population", {**entry, "_sample_index": 0})
    scores = torch.randn((n, 384), generator=base, device=device)
    scores += 0.5 * torch.randn(384, generator=base, device=device)
    ids = scores.topk(8, dim=1).indices
    sample = generator("bm16_permutation", entry)
    rows = torch.randperm(n, generator=sample, device=device)
    experts = torch.randperm(384, generator=sample, device=device, dtype=torch.int32)
    return experts[ids[rows]]


def main(argv=None):
    sys.path.insert(0, str(ROOT / "baseline"))
    try:
        baseline = load_kernel(ROOT / "baseline/kernel.py", "bm16_baseline")
    finally:
        sys.path.pop(0)
    oracle = SimpleNamespace(**runpy.run_path(str(ROOT / "oracle.py")))
    cases = SimpleNamespace(**runpy.run_path(str(ROOT / "atom_cases.py")))
    checked = set()

    def inputs(entry, device):
        n = entry["axes"]["tokens"]
        seed = seed_for_entry("kimi_bm16", entry)
        args, natural = cases.inputs(oracle, n, seed, device, balanced=n in (4, 16, 64))
        if "_sample_index" in entry and not entry.get("_rebind"):
            args[3][:, 1:].copy_(_timed_ids(entry, device))
        if n not in checked:
            expected = cases.reference(oracle, args, natural)
            oracle.check_reference(baseline(*args), expected)
            checked.add(n)
        return args

    mode = ROOT / "mode.txt"
    return run_task(
        name="kimi_bm16",
        task_dir=ROOT,
        workloads=[
            {
                "suite": "official",
                "id": f"t{n}",
                "axes": {"tokens": n},
                "rebind_refresh": (1, 2, 3, 5, 6),
            }
            for n in cases.SIZES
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
