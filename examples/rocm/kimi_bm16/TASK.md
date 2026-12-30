# Ordered MXFP4 BM16 MoE on MI355X ({language.title})

Optimize `run(x, w1, w2, ids, weights, s1, s2)` in `solution/kernel.py`.
Include all dependencies from the staged baseline. Use FlyDSL from
`zigzagcai/zty_FlyDSL` at `c9e477e`. Support 4, 8, 16, 32, 64 and 128
tokens and HIP graph replay with changed inputs.

All tensors are contiguous, 16-byte aligned and on one GPU. M is the
token count. The 385 experts include shared expert 384 in slot zero.
IDs are in [0, 384]. The eight routed experts are distinct in each row.

| Input | Type | Shape |
| --- | --- | --- |
| x | BF16 | M × 7168 |
| ids, weights | int32, FP32 | M × 9 |
| w1, s1 | uint8 | 385 × 1024 × 3584, 385 × 1024 × 224 |
| w2, s2 | uint8 | 385 × 7168 × 256, 385 × 7168 × 16 |

Keep the gate/up interleave, MXFP4 packing and shuffled E8M0 scales from
`oracle.py`. Sort the routes and quantize inputs inline. Apply gated SiLU
and requantize to MXFP4 before GEMM2. Apply each route weight to its FP32
projection and round it to BF16. Sum nine BF16 contributions in increasing
slot order in FP32 and round once to BF16. Return a fresh contiguous
M × 7168 tensor on the current device. Keep all inputs read-only. Use
the current stream without a host synchronization on the timed path.

The original branch accumulates with BF16 atomic additions whose order
varies. The judge uses the ordered variant as the independent baseline and
requires zero tolerances on every element. The deterministic epilogue
allocates 9 × 7168 BF16 values per token. Preserve all nine routes.
