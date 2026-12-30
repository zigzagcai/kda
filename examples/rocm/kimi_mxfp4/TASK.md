# Kimi MXFP4 scatter and reduction ({language.title})

Implement `run(packed, scales, reverse, weights)` in `solution/kernel.py`.
This is the last operation of the fixed 16,384-token MoE path from
`zigzagcai/zty_FlyDSL` on `zty_dev_moe`. The two inputs to the reduction
are the quantized second projection and its E8M0 scales. All tensors are
contiguous on one MI355X. The return value must be a fresh, contiguous
BF16 tensor of shape [16384, 7168]. Leave all four inputs unchanged.

- For token t and route r in 0..8, read j = reverse[9*t + r]. The int32
  indices can reference noncontiguous, padded rows.
- Decode column c from `packed[j, c // 2]` (uint8, 3584 bytes per row).
  Even columns use the low nibble. E2M1 has a sign bit and magnitudes
  0, 0.5, 1, 1.5, 2, 3, 4, 6. Multiply by
  `2 ** (int(scales[j, c // 32]) - 127)` (uint8, 224 bytes per row,
  exponents 120 through 130).
- Accumulate the nine decoded values times the FP32 `weights[j]` with
  FP32 fused multiply-add in route order. Round once to BF16.
  Every output must agree with the independent Triton reference.
  Both benchmarks use the fixed dimensions and different permutations.

{language.language_rule}
