# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the example through the KDA Docker judge without an agent account."""

import argparse
import json
import os
import runpy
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
    parser.add_argument("--image", help="override the task's runtime image")
    parser.add_argument(
        "--task",
        choices=(
            "residual_pair",
            "kimi_mxfp4",
            "kimi_moe",
            "kimi_bm16",
            "zty_fp4_gemm",
            "zty_moe_sort",
            "kimi_k31_reduce",
            "kimi_k31_moe",
        ),
        default="residual_pair",
    )
    parser.add_argument(
        "--zty-checkout",
        type=Path,
        help="Git repository for the pinned zty_dev_moe baseline",
    )
    parser.add_argument("--language", choices=("triton", "flydsl"))
    parser.add_argument(
        "--python",
        default=DEFAULT_CONTAINER_PYTHON,
        help="worker Python inside --image",
    )
    parser.add_argument("--solution", type=Path)
    parser.add_argument(
        "--runtime-lengths",
        action="store_true",
        help="score the Kimi-K3.1 expert shard at 11 lengths, including partial tiles",
    )
    parser.add_argument(
        "--merged-front",
        action="store_true",
        help="run the 11 lengths with Kimi TP8 merged inputs below 4096 rows",
    )
    parser.add_argument("--mode", choices=("cuda_graph", "eager"), default="cuda_graph")
    args = parser.parse_args()
    if args.runtime_lengths and args.task != "kimi_k31_moe":
        parser.error("--runtime-lengths requires --task kimi_k31_moe")
    if args.merged_front and args.task != "kimi_k31_moe":
        parser.error("--merged-front requires --task kimi_k31_moe")
    zty_tasks = {"kimi_moe", "kimi_bm16", "zty_fp4_gemm", "zty_moe_sort"}
    if args.task in zty_tasks | {"kimi_mxfp4", "kimi_k31_moe"}:
        if not args.solution or args.language == "triton":
            parser.error(f"{args.task} needs a FlyDSL --solution (see docs/flydsl.md)")
        args.language = "flydsl"
    if args.task == "kimi_k31_reduce":
        if args.language == "triton":
            parser.error("kimi_k31_reduce requires FlyDSL")
        args.language = "flydsl"
        args.solution = args.solution or ROOT / "kimi_k31_solution"
    if (args.task in zty_tasks) != bool(args.zty_checkout):
        parser.error(
            "specify --zty-checkout exactly for " + ", ".join(sorted(zty_tasks))
        )
    os.environ.setdefault("KDA_GPU_BACKEND", "rocm")
    if not rocm.enabled() or not rocm.visible_devices():
        parser.error("select an allocated ROCm GPU with ROCR_VISIBLE_DEVICES")
    out = args.out.resolve()
    out.mkdir(parents=True)
    # The benchmark owner fixes the mode before snapshotting the task. Never
    # take this setting from the candidate, its files or its environment.
    task_dir = out / "task" / args.task
    if args.task in zty_tasks:
        prepare = runpy.run_path(str(ROOT / "export_zty.py"))["export_task"]
        prepare(args.zty_checkout, task_dir)
    else:
        shutil.copytree(ROOT / args.task, task_dir)
    (task_dir / "mode.txt").write_text(args.mode + "\n")
    if args.runtime_lengths or args.merged_front:
        (task_dir / "runtime_lengths").touch(exist_ok=False)
    if args.merged_front:
        (task_dir / "merged_front").touch(exist_ok=False)
    task = Task.load(task_dir, language=args.language or "triton")
    sample = "flydsl_solution" if args.language == "flydsl" else "solution"
    archive = out / "submission.tar.gz"
    pack_submission(args.solution or ROOT / sample, archive)
    paths = extract_archive(archive, out / "extracted")
    if "solution/kernel.py" not in paths:
        parser.error("the solution directory must contain kernel.py")
    spec = SubmissionSpec(task.name, task.spec, "solution/kernel.py")
    executor = DockerExecutor(args.image or task.runtime_image, python=args.python)
    runner = JudgeRunner(executor, work_root=out / "work")
    try:
        report = AuthoritativeEvaluator(runner).evaluate(
            spec, out / "extracted", paths, created_at_utc=datetime.now(UTC).isoformat()
        )
    finally:
        runner.close()
    validate_report(report)
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
    # Use the agent transport layout as well as the standalone archive so
    # kda.export can verify the exact bytes that went to the evaluator.
    cell = "rocm-example"
    submission = out / "submissions" / cell / report.submission_id
    submission.mkdir(parents=True)
    shutil.copyfile(archive, submission / archive.name)
    request = {
        "submission_id": report.submission_id,
        "token": cell,
        "kernel": task.name,
        "language": args.language or "triton",
        "entrypoint": spec.entrypoint,
    }
    (submission / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    append_report(report, out / "ledger.csv", out / "workloads", cell=cell)
    for row in report.workloads:
        print(row.workload_id, row.status, row.speedup)
    print(out / "report.json")
    return 0 if report.correctness_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
