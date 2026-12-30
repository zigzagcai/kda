# Fixed MXFP4 MoE on MI355X ({language.title})

Optimize the full `run_kimi_fp4_mxfp4_moe_16384_all_flydsl` pipeline.
The baseline bundle contains the source from `zigzagcai/zty_FlyDSL`
`zty_dev_moe` at `c9e477e`, with the GEMM1 LDS slot reuse barrier.
Start with the files in the baseline bundle and keep the entry point
`run(x, w1, w2, ids, weights, s1, s2)` in `solution/kernel.py`.
Include every local dependency in your submission.

All tensors are contiguous on one MI355X. The synthetic inputs cover
16,384 tokens, 385 experts and nine routes with the shared expert first.

| Input | dtype | Shape |
| --- | --- | --- |
| `x` | BF16 | 16384 × 7168 |
| `w1`, `s1` | uint8 | 385 × 1024 × 3584 and 385 × 1024 × 224 |
| `w2`, `s2` | uint8 | 385 × 7168 × 256 and 385 × 7168 × 16 |
| `ids`, `weights` | int32, FP32 | 16384 × 9 each |

The weights pack two E2M1 values per byte. E8M0 scales cover 32 values.
See `preshuffle` in `oracle.py` for the precise layouts. The gate and
up tiles and their scales are interleaved. Implement the full operation
including sorting, input quantization, scale rearrangement, both GEMMs,
SiLU gating, intermediate and output MXFP4 quantization, inverse
permutation and route-weighted reduction. Return a fresh contiguous BF16
tensor of shape [16384, 7168] on the same device. Preserve all inputs.

Both the original routed probabilities and a normalized variant are
scored. Match the synchronized FlyDSL baseline at zero tolerance, on
fresh inputs and graph replay. Use the calling stream. Preserve the
barrier or provide equivalent synchronization before shared slot reuse.
The separate PyTorch check uses unshuffled weights and allows MXFP4
rounding differences. It does not relax the candidate comparison.

{language.language_rule}
