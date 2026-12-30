# Kimi-K3.1-Pro routed expert reduction on MI355X ({language.title})

Implement `run(x)` in `solution/kernel.py`. On the serving path the second
expert projection has already applied the routing weights. All 16 routes
are present. Accumulate a contiguous BF16 tensor of shape `[T, 16, 3584]`
into a fresh contiguous BF16 tensor of shape `[T, 3584]` on the input device.
Start from FP32 +0, add each route in order from 0 to 15 in FP32 and round
once to BF16. Preserve the input and launch on the current HIP stream.

The workloads use the two token counts observed in an eight-way Kimi
prefill trace, 8192 and 16384. The inputs are synthetic, 16-byte aligned
and include cancellation cases. The larger input occupies 1.75 GiB.
The reference is a separate Triton kernel. The judge uses zero absolute
and relative tolerances. Support graph capture and replay on fresh inputs.
This task covers the dense unmasked epilogue alone. Expert selection,
quantization, projections and inter-rank communication run elsewhere.

{language.language_rule}
