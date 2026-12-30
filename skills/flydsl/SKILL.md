---
name: flydsl
description: Author and test FlyDSL device kernels and launchers for MI355X, including the zty_dev_moe Kimi MXFP4 layouts.
---

# FlyDSL on gfx950

Read the task contract and the hardware skill first. Check the worker's
distribution version with `importlib.metadata.version("flydsl")`. The
`zigzagcai/zty_FlyDSL` branch `zty_dev_moe` at `c9e477e` uses FlyDSL
0.2.2. Follow the installed API. Newer PyPI wheels can differ in their
MLIR bindings and tensor layouts. Work offline inside the supplied job.

## Device and host code

- Use `import flydsl.compiler as flyc` and `import flydsl.expr as fx`.
  A device function decorated with `@flyc.kernel` takes `fx.Tensor`
  arguments. Use `fx.thread_idx.x`, `fx.block_idx.x` and typed expressions.
  In `@flyc.jit`, call `device(...).launch(grid=(gx, 1, 1),
  block=(threads, 1, 1), stream=stream)`. Pass the current
  `torch.cuda.current_stream(x.device)` for an `fx.Stream` parameter.
- Give top-level JIT launchers specific names like `launch_reduce_routes`.
  A global JIT function named `launch` that calls `device(...).launch(...)`
  can recurse in the 0.2.2 dependency scanner. It looks up attribute names
  in the function's global namespace when computing the cache key.
- Keep specializing factories, the device symbol, host launch signature
  and cache keys stable when editing a profiled device body. Preserve
  compile-time constants and operand order. Never cache input pointers
  or results. If a named kernel changes, the profiler can lose the target.
- Cover border tiles. For 128-bit copies, verify pointer alignment and
  vector width for every row, including views. Preserve BF16 rounding
  boundaries. Use wide offsets for tensors exceeding a 32-bit address
  range. Check resource descriptor limits separately from index math.
- Warm up all specializations before capture. Use private compiler caches.
  Test on a non-default stream and replay the graph with fresh inputs.
  Do not select another GPU, clear a shared cache, run external benchmark
  scripts, or synchronize on the timed path.
- Measure eager dispatch as well as graph replay. On 0.2.2 and 0.6.0
  `flyc.compile(jit, *live_args)` executes the first call and returns a
  fast callable. Do not immediately invoke that handle a second time.
  Cache it per thread and specialization, including the device, dtype,
  shape, layout, alignment and constexpr values that may vary. Pass new
  buffers and the current stream positionally on every reuse. Calls with
  placeholders or `compile_only=True` have different launch semantics.

## Kimi MXFP4

For the branch's fixed 16,384-token path, confirm H=7168, I=512,
385 experts including a shared expert and 9 routes per token. Check the
specific entry point. A plain shuffled weight and the gate/up interleaved
MXFP4 layout are incompatible. Pair the (16,16) weight permutation with
the corresponding E8M0 scale shuffle, 32 values per scale, and the correct
gate/up flag for each projection. Verify token/expert sorting, padding,
inverse indices and routing weights. Validate quantization separately from
GEMM and scatter. An extra FP4 quantization of GEMM2 outputs changes the
numerics. Report any such change against an independent reference and use
only the stated task tolerances. A microbenchmark cannot establish model
quality or throughput.

For a down-projection tiling experiment, keep the C-shuffle width
consistent with the N tile and check that the grid covers every tile.
The pinned 385-expert GEMM2 ran faster on MI355X with a 128-column tile,
16 C-shuffle lanes and 512 persistent workgroups. Compare packed outputs
and scales on valid sorted rows, then check the full BF16 result and
replay with changed routes. Preserve the GEMM1 workgroup barrier before
reusing an LDS slot. Per-wave waits alone can leave other waves reading
the previous tile.

For Kimi-K3.1-Pro, identify the actual serving path from the trace.
For example, the unmasked BF16 epilogue after the latent expert down
projection reduces 16 preweighted rows of width 3584 in route order
using an FP32 accumulator. It has no inverse scatter or extra multiply.
Do not substitute the nine-route MXFP4 scatter for this operation.
