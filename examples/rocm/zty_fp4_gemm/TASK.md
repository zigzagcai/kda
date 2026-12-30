# Four-wave MXFP4 GEMM on MI355X

Optimize the FlyDSL `run(a, b, sa, sb)` entry point from zty_dev_moe for a
single gfx950 device. Return a fresh contiguous BF16 matrix of shape M × N.
The operation is `decode(A, SA) @ decode(B, SB).T`. Use the current HIP
stream. Preserve the inputs, the entire reduction and every output element.

All four inputs are contiguous uint8. A is M × K/2, with E2M1 values
packed low nibble first. B is N × K/2 after the branch's 16-row
`shuffle_weight_w4`. SA and SB have M and N rows respectively and K/32
columns of E8M0 scales. Both use the non-gated `shuffle_scale_w4` order.
See `atom_cases.py` for the exact permutations. Use the shuffled data
directly and support changes to all four inputs on graph replay.

The judge measures (M, N, K) of (4096, 8192, 4096), (8192, 8192, 4096),
(8192, 8192, 8192) and (16384, 16384, 16384). The baseline specializes
M, N and K, uses a 256 × 256 tile and launches four waves. It checks
every shape against a separate PyTorch matmul before scoring. Tolerances
are zero. Preserve the layout checks in the host entry point. The
epilogue requires full tiles.
