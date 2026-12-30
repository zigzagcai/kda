# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the example through the KDA Docker judge without an agent account."""

import argparse
import json
import os
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from kda.backends.docker import DockerExecutor
from kda.backends.executor import DEFAULT_CONTAINER_PYTHON
from kda.harness import rocm
from kda.judge import (
    AuthoritativeEvaluator,
    JudgeRunner,
    SubmissionSpec,
    extract_archive,
)
from kda.judge.ledger import append_report
from kda.judge.packaging import pack_submission
from kda.judge.report import validate_report
from kda.tasks import Task

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="a new output directory")
    parser.add_argument("--image", default="kda:rocm")
    parser.add_argument(
        "--python",
        default=DEFAULT_CONTAINER_PYTHON,
        help="worker Python inside --image",
    )
    parser.add_argument("--solution", type=Path, default=ROOT / "solution")
    parser.add_argument("--mode", choices=("cuda_graph", "eager"), default="cuda_graph")
    args = parser.parse_args()
    os.environ.setdefault("KDA_GPU_BACKEND", "rocm")
    if not rocm.enabled() or not rocm.visible_devices():
        parser.error("select an allocated ROCm GPU with ROCR_VISIBLE_DEVICES")
    out = args.out.resolve()
    out.mkdir(parents=True)
    # The benchmark owner fixes the mode before snapshotting the task. Never
    # take this setting from the candidate, its files or its environment.
    task_dir = out / "task" / "residual_pair"
    shutil.copytree(ROOT / "residual_pair", task_dir)
    (task_dir / "mode.txt").write_text(args.mode + "\n")
    task = Task.load(task_dir, language="triton")
    archive = out / "submission.tar.gz"
    pack_submission(args.solution, archive)
    paths = extract_archive(archive, out / "extracted")
    if "solution/kernel.py" not in paths:
        parser.error("the solution directory must contain kernel.py")
    spec = SubmissionSpec("residual_pair", task.spec, "solution/kernel.py")
    executor = DockerExecutor(args.image, python=args.python)
    runner = JudgeRunner(executor, work_root=out / "work")
    try:
        report = AuthoritativeEvaluator(runner).evaluate(
            spec, out / "extracted", paths, created_at_utc=datetime.now(UTC).isoformat()
        )
    finally:
        runner.close()
    validate_report(report)
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
    append_report(report, out / "ledger.csv", out / "workloads")
    for row in report.workloads:
        print(row.workload_id, row.status, row.speedup)
    print(out / "report.json")
    return 0 if report.correctness_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
