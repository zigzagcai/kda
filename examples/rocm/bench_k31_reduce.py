# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the bundled Kimi-K3.1-Pro reduction with PyTorch and optionally AITER.

This integration test imports only trusted implementations. Use judge.py to
evaluate submissions. Run --aiter in the unmodified model-serving environment.
"""

import argparse
import hashlib
import inspect
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import torch

from kda.harness import hip_timer, rocm
from kda.harness.bench_common import load_kernel

HERE = Path(__file__).resolve().parent
KERNEL = HERE / "kimi_k31_solution/kernel.py"
BASELINE = HERE / "kimi_k31_reduce/baseline.py"


def reference(x):
    """The order of the FP32 additions is part of the model contract."""
    y = x.new_zeros((x.shape[0], x.shape[2]), dtype=torch.float32)
    for slot in range(16):
        y.add_(x[:, slot])
    return y.bfloat16()


def verify(name, x, saved, result, expected):
    if (
        result.shape != expected.shape
        or result.device != x.device
        or result.dtype != torch.bfloat16
        or not result.is_contiguous()
        or result.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    ):
        raise ValueError(f"{name} returned the wrong layout or aliased its input")
    if not torch.equal(x.view(torch.int16), saved.view(torch.int16)):
        raise ValueError(f"{name} modified its input")
    if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
        raise ValueError(f"{name} disagrees with sequential FP32 accumulation")


def aiter_impl():
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    def reduce(x):
        out = x.new_empty((x.shape[0], 3584))
        _run_moe_reduction(x, out, x.shape[0], 16, 3584)
        return out

    return reduce


def check_out(op, x, saved, expected):
    # Exercise the cached callable on a different stream with new addresses.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fresh = x.clone()
        out = x.new_empty((x.shape[0], 3584))
        if op(fresh, out=out) is not out:
            raise ValueError("the supplied output was not returned")
        verify("flydsl out", fresh, saved, out, expected)
        for invalid in (fresh.view(-1, 3584)[: len(x)], out[:, :-1]):
            try:
                op(fresh, out=invalid)
            except ValueError:
                continue
            raise ValueError("unsafe output accepted")
    torch.cuda.current_stream().wait_stream(stream)


def eager_ms(op, x):
    # Include host starvation between enqueues. Graph timing alone can hide
    # repeated JIT specialization and slow Python dispatch.
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    op(x)
    begin.record()
    for _ in range(12):
        op(x)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / 12


def check(ops, tokens, rotation):
    x = torch.randn(tokens, 16, 3584, dtype=torch.bfloat16, device="cuda:0")
    saved = x.clone()
    expected = reference(x)
    for name, op in ops.items():
        verify(name, x, saved, op(x), expected)
    check_out(ops["flydsl"], x, saved, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = {name: op(x) for name, op in ops.items()}
    for trial in range(2):
        if trial == 0:
            x.normal_()
            x[:, 0, :128] = 2**25
            x[:, 1, :128] = 1
            x[:, 2, :128] = -(2**25)
            x[:, 3:, :128] = 1
            x[:, :, 128:256] = -0.0
        else:
            # Sample the integers first, then round them to the input dtype.
            # random_ on BF16 cannot represent every integer in this range.
            x.copy_(
                torch.randint(
                    -32768, 32768, x.shape, dtype=torch.int16, device=x.device
                )
            )
        saved.copy_(x)
        graph.replay()
        expected = reference(x)
        for name, output in outputs.items():
            verify(name, x, saved, output, expected)

    row = {"tokens": tokens, "bitwise_checks": 3 * len(ops) + 1}
    if tokens in (2048, 8192, 16384):
        x.normal_()
        samples = {k: [] for k in ops}
        eager = {k: [] for k in ops}
        names = tuple(ops)
        for turn in range(5):
            for pos in range(len(names)):
                key = names[(pos + turn + rotation) % len(names)]
                eager[key].append(eager_ms(ops[key], x))
                samples[key].extend(
                    hip_timer.time_reference(
                        torch,
                        x.device,
                        ops[key],
                        (x,),
                        warmup=3,
                        iters=12,
                        graph=True,
                        keep_busy=False,
                    )
                )
        row.update(
            eager_samples_ms=eager,
            eager_median_us={k: statistics.median(v) * 1000 for k, v in eager.items()},
            samples_ms=samples,
            median_us={k: statistics.median(v) * 1000 for k, v in samples.items()},
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=720321)
    parser.add_argument(
        "--aiter", action="store_true", help="include the serving kernel"
    )
    parser.add_argument(
        "--hub", type=Path, help="trusted local kda.export hub directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not rocm.enabled(torch) or torch.cuda.device_count() != 1:
        parser.error("select one allocated MI355X with ROCR_VISIBLE_DEVICES")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        parser.error("expected gfx950")
    if args.aiter and version("flydsl").startswith("0.2.2"):
        parser.error("use the original serving image for the AITER comparison")
    if args.hub:
        from kernels import get_local_kernel

        solution = get_local_kernel(
            args.hub.resolve(strict=True), trust_remote_code=True
        ).run
        source = Path(inspect.getfile(solution))
    else:
        solution = load_kernel(KERNEL, "k31_flydsl")
        source = KERNEL
    ops = {"triton": load_kernel(BASELINE, "k31_triton"), "flydsl": solution}
    if args.aiter:
        ops["aiter"] = aiter_impl()
    result = {
        "seed": args.seed,
        "flydsl": version("flydsl"),
        "torch_hip_version": torch.version.hip,
        "timer": hip_timer.NAME,
        "kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
    }
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(args.seed)
        result["rows"] = [
            check(ops, tokens, args.seed)
            for tokens in (1, 17 + args.seed % 8, 256, 2048, 8192, 8193, 16383, 16384)
        ]
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for row in result["rows"]:
        print(row["tokens"], row["bitwise_checks"], row.get("median_us"))


if __name__ == "__main__":
    main()
