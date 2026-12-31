# One Kimi-K3.1-Pro TP8 expert shard on MI355X ({language.title})

Implement `run(x, w1, w2, weights, ids, s1, s2, valid)` in `solution/kernel.py`.
Return a fresh contiguous BF16 tensor of shape `[T, 3584]` on the current
GPU. Read all inputs on the current HIP stream and preserve their contents.
Support T of 8192 and 16384 and graph replay with changing inputs.
The optional `--runtime-lengths` suite also tests 2049, 4095, 4096, 4097,
8191, 8193, 12288, 16291 and 16383. Use `--moe-sort dynamic` for this
suite or keep the AITER sorter. The length comes from the input shape.
Never round up the number of valid tokens to a tile boundary.

* `x` contains `[T, 3584]` BF16 latent activations. The 896 routed experts
  have an intermediate dimension of 384 on this tensor parallel rank.
  With `--merged-front`, rows below T = 4096 arrive as contiguous
  `[T, 6016]` tensors. Only the last 3584 columns are latent activations.
  Ignore the 1536 shared gate/up columns and 896 router columns. The
  resulting view has stride (6016, 1). A launch that assumes packed rows
  must first make that view contiguous. Keep the copy inside the timed
  function and return only the latent output. Larger inputs are unchanged.
* `weights` and `ids` are `[T, 16]` FP32 route probabilities and int32
  expert IDs. Each token selects 16 distinct experts in [0, 896). All
  routes are present. `valid` is a one-element int32 tensor
  containing T. Exercise both uniform and skewed expert selection.
* Both MXFP4 matrices use AITER's separated, preshuffled layout. They are
  transported as bytes. The gate/up matrix `w1` is `[896, 768, 1792]` and
  the down matrix `w2` is `[896, 3584, 192]`. Shuffled E8M0 scale bytes
  `s1` and `s2` have shapes `[896*768, 112]` and `[896*3584, 16]`.
  Preserve the four padded scale columns in the down projection.

Use the pinned FlyDSL A16W4 projection launchers. For sorting, use
AITER or a stable FlyDSL implementation with the same 32-row padded
expert tiles, packed token and slot IDs, weights and device counts.
The portable `--moe-sort bitmask` export supports this serving ABI.
Preserve SiTUv2 with beta 4 and linear beta 25. Apply the router weight
once in the down projection. Accumulate the 16 BF16 slots in route order
in FP32 and round to BF16 at the end. Implement the reduction in FlyDSL.
Do not call the fused reference, bypass an expert or synchronize on the
timed path. The judge checks the full result with zero tolerances.

Use the serving ABI with FlyDSL 0.6.0. The full 385-expert zty_dev_moe
example has different routing and quantization. This task excludes shared experts,
communication, attention and serving overhead.
