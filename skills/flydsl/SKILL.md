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
  A device function decorated with `@flyc.kernel` can take `fx.Tensor`
  or `fx.Pointer` arguments. Use `fx.thread_idx.x`, `fx.block_idx.x` and typed expressions.
  In `@flyc.jit`, call `device(...).launch(grid=(gx, 1, 1),
  block=(threads, 1, 1), stream=stream)`. Pass the current
  `torch.cuda.current_stream(x.device)` for an `fx.Stream` parameter.
- Match the launch ABI in the source. The zty BM128 masked-store path
  wraps each live GPU view with `flyc.from_c_void_p(fx.Uint8, view.data_ptr())`.
  A byte pointer carries no shape or stride. Check physical storage size,
  offset, element width, stream and alignment before interpreting it.
  Preserve the view's lifetime and rebuild the argument at each dispatch.
  The branch also uses `flyc.from_torch_tensor(t)` for dynamic layouts
  and `flyc.from_dlpack(t)` for packed matrices. A DLPack capsule refers
  to a particular allocation. Recreate it when rebinding tensors.
  Return the output tensor actually passed to the kernel.
- Give top-level JIT launchers specific names like `launch_reduce_routes`.
  A global JIT function named `launch` that calls `device(...).launch(...)`
  can recurse in the 0.2.2 dependency scanner. It looks up attribute names
  in the function's global namespace when computing the cache key.
- Keep specializing factories, the device symbol, host launch signature
  and cache keys stable when editing a profiled device body. Preserve
  compile-time constants and operand order. Never cache input pointers
  or results. If a named kernel changes, the profiler can lose the target.
- When targeting both zty_dev_moe and 0.6.0 on gfx950, use a positional
  ROCDL wait immediate. For example, `rocdl.s_waitcnt(0xC07F)` waits for
  LGKM without draining vector memory. The branch compiler rejects the
  newer `lgkmcnt=0` syntax. Keep the required workgroup barrier. Check
  synchronization and correctness on each compiler before reporting timing.
- When a single JIT launches several kernels, preserve every stage and
  their order. Check the workspace written by the selected kernel as
  well as the final outputs. Initialize padding deterministically before
  capture. Compare the HIP graph time of the complete JIT separately
  from the trace duration of the selected device symbol.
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

In the branch's BM96 and BM128+64 kernels, compute padded row counts
using integer ceiling division. A bit mask only works for power-of-two
tiles. GEMM2 stores one 256-byte scale group per 32 rows in each LDS
slot. BM96 has three such groups. Guard the fourth wave's scale copy
and keep the subsequent workgroup barrier unconditional. BM128+64 has
six groups, so issue a second copy for waves 0 and 1. Check both slots
and the final expert block on a replay with changed routing.

For the small-batch BM16 path (4, 8, 16, 32, 64 or 128 tokens), preserve
the GEMM2 barrier between the last read of the A tile and the first store
of accumulators to the same LDS. All four waves must reach it. Decode the
slot from the high eight bits of a sorted ID and the token from the low
24 bits. Skip padding. For the ordered task, round each weighted FP32
projection to BF16, store it once at [token, slot, column], then sum slots
0 through 8 in FP32 and cast once. Unordered BF16 atomics can differ
between replays. Check concentrated routing, changing inputs and output
ownership on every supported size. Start with a small, testable edit to
one hot path before combining changes. Keep each submission self-contained.

For the dense `fp4_gemm_4wave` kernel, keep A row-major and use the
non-gated shuffles for B and both scale tensors. The static M/N path
requires full 256 × 256 tiles. Keep M, N and K in the host cache key.
Use runtime M/N for one column tile because a constant zero column
offset cannot be passed to the pinned DMA helper. The prologue fetches
A0, B0, B1, A1, then the next four half tiles. The initial B1 fragment
is consumed alongside B0. Only five groups of four requests may remain
at that barrier, so preserve the exported `vmcnt(20)` or prove a new
bound from the actual load order. Exercise fresh and restored buffers
on graph replay, including a grid of 33 × 33 tiles. Validate the entire
matrix against an independently unpacked FP32 matmul.

For Kimi-K3.1-Pro, identify the actual serving path from the trace.
For example, the unmasked BF16 epilogue after the latent expert down
projection reduces 16 preweighted rows of width 3584 in route order
using an FP32 accumulator. It has no inverse scatter or extra multiply.
Do not substitute the nine-route MXFP4 scatter for this operation.

On the Kimi-K3.1-Pro TP8 merged front, a latent activation can have
3584 columns and a leading stride of 6016. Check both sides of 4096
tokens. AITER's pointer-only A16W4 GEMM1 assumes packed rows. Pack the
view on the active stream or implement a stride-aware load. Pass the
whole merged projection across process boundaries to preserve gaps
through cloning. Include any packing in the timed interval and check
against an independent reference reading the original view.

For stable unmasked prefill sorting, check that each token selects distinct
experts. The bitmask representation needs this invariant. It groups 32
tokens per word and recovers the slot from the original IDs. Preserve the
order inside each expert, both device counts and the high byte of each
packed token. Use the pinned DPP wave scan and a workgroup barrier around
shared scratch. Exercise both sides of expert 512, a hot expert, empty
experts and a stream change. Refill the graph outputs with sentinels before
each replay. The KDA task specifies every unused word, whereas AITER only
defines the padded prefix. Give concurrently running graphs independent
scratch. For code shared between 0.2.2 and 0.6.0, use the common pointer
and copy atom APIs, including `fx.UniversalAtomicOr` for LDS masks.
