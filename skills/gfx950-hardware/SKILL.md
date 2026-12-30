---
name: gfx950-hardware
description: Design and measure Triton kernels on AMD Instinct MI355X (CDNA 4, gfx950) using PyTorch on ROCm.
---

# AMD Instinct MI355X

Read the task contract and the staged AGENTS.md before launching a GPU job.
The worker uses ROCm. In PyTorch the APIs are still named `torch.cuda`.
On the assigned GPU, check `torch.version.hip` and the `gcnArchName` from
`torch.cuda.get_device_properties(0)`. The target prefix is `gfx950`.
Preserve the worker's device mask and leave clock and power policy alone.

## Kernel design

- A wavefront has 64 lanes. In Triton, try `num_warps=1,2,4,8` and check
  generated code and occupancy before assuming more waves help. Account
  for VGPR use, workgroup LDS and spills, especially in fused reductions.
- Derive a traffic estimate from all tensor reads and writes. Map successive
  lanes to contiguous values. Prove alignment and stride assumptions before
  annotating loads or removing masks. Include a masked path for tails.
- For matrix products, inspect MFMA selection, LDS layout and the cost of
  transposes. Check that operand formats, accumulation and output rounding
  match the task. Preserve intermediate casts when fusing BF16 operations.
- Vary one launch parameter at a time. Include small decode shapes and large
  prefill shapes. Keep a separate set of irregular sizes for correctness.

## Measurement

Compile during warmup and launch on the current PyTorch stream. Recompute
from the supplied buffers on every call. The harness measures a captured
HIP graph or eager calls with HIP events and applies cache pressure before
each sample. Use the full benchmark for scores. If profiling is available,
run `rocprofv3 --kernel-trace -- python probe.py` separately under the same
job allocation. Never change the judge, inputs or timer to obtain a score.
