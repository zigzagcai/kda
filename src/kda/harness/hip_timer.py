# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HIP stream event timing for KDA, using PyTorch's ROCm torch.cuda API.

Benchmark the GPU region only. In particular, never time an eager worker's
IPC, input generation, serialization or output validation. Timed replay and
the reference use the same stream protocol. A cache sweep runs outside the
events. A bad measurement is an error, with no wall clock fallback.
"""

from __future__ import annotations

import math
import time

# A read/modify/write over a buffer larger than the MI355X last-level cache.
# This is cache pressure, not an assertion of hardware cache invalidation.
SWEEP_BYTES = 512 * 1024**2
NAME = "hip_event"


class HipTimer:
    """Bind measurement operations before importing any candidate module."""

    def __init__(self, torch, device):
        if not getattr(torch.version, "hip", None):
            raise RuntimeError("HIP event timing requires a ROCm build of PyTorch")
        stream = torch.cuda.current_stream(device)
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self._stream = stream
        self._start = start.record
        self._stop = stop.record
        self._elapsed = start.elapsed_time
        self._end = stop
        self._sync = torch.cuda.synchronize
        self._device = device
        self._isfinite = math.isfinite
        self._clock = time.perf_counter
        self._sleep = time.sleep
        self._sweep = torch.zeros(SWEEP_BYTES, dtype=torch.uint8, device=device).add_
        # Force lazy event allocation before the first sample.
        self._start(stream)
        self._stop(stream)
        self.synchronize()

    def synchronize(self):
        self._sync(self._device)

    def _timed(self, fn, args):
        self._sweep(1)
        self._start(self._stream)
        result = fn(*args)
        self._stop(self._stream)
        return result

    def _sample(self):
        self.synchronize()
        milliseconds = self._elapsed(self._end)
        if not self._isfinite(milliseconds) or milliseconds <= 0:
            raise RuntimeError(f"HIP events returned an invalid time: {milliseconds!r}")
        return milliseconds

    def measure(self, invoke, *, warmup, iters, keep_busy=False):
        if warmup < 0 or iters <= 0:
            raise ValueError("invalid HIP timing batch")
        if keep_busy:
            deadline = self._clock() + 0.1
            while (before := self._clock()) < deadline:
                invoke()
                self.synchronize()
                now = self._clock()
                if deadline > now:
                    self._sleep(min(now - before, deadline - now))
        for _ in range(warmup):
            invoke()
        self.synchronize()
        values = []
        for _ in range(iters):
            self._timed(invoke, ())
            values.append(self._sample())
        return values

    def measure_batch(self, invoke, *, warmup, iters):
        if warmup < 0 or iters <= 0:
            raise ValueError("invalid HIP timing batch")
        # The worker brackets only candidate_run(*call_args). The trusted
        # callback keeps the original input and output handshake intact.
        for _ in range(warmup):
            invoke()
        values = []
        for _ in range(iters):
            invoke(measure_call=self._timed)
            values.append(self._sample())
        return values


def time_reference(torch, device, fn, args, *, warmup, iters, graph, keep_busy):
    """Mirror the worker's graph construction on the baseline side."""
    timer = HipTimer(torch, device)

    def invoke():
        return fn(*args)

    if graph:
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(3):
                invoke()
        torch.cuda.current_stream(device).wait_stream(side)
        timer.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            # Hold outputs so their graph allocations remain live.
            output = invoke()
        timer.synchronize()
        timed = captured.replay
    else:
        timed = invoke
    values = timer.measure(timed, warmup=warmup, iters=iters, keep_busy=keep_busy)
    if graph:
        del output
    return values
