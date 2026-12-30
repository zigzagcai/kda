# Stable MoE sorting on MI355X

Optimize `run(ids, weights)` on the current HIP stream using FlyDSL.
The inputs are contiguous int32 and float32 matrices of shape N × K.
N is 8192 or 16384. K is 16 for 896 experts or 9 for 385 experts.
Each token selects K distinct experts from [0, E). Preserve both inputs
and respond to changes at captured addresses without a host readback.

Return four fresh contiguous vectors on the same device. Group tokens by
ascending expert ID and keep ascending token order inside each expert.
Round each nonempty group up to a multiple of 32. Write all remaining
capacity deterministically. There is no expert mask or accumulation buffer.

| Vector | Type | Length | Contents |
| --- | --- | ---: | --- |
| packed | int32 | N × K + 32 × E | `(slot << 24) + token` or `(K << 24) + N` for padding |
| values | float32 | same | Selected weight or positive zero for padding |
| experts | int32 | length of packed / 32 | Expert for each 32-row tile, then −1 |
| counts | int32 | 2 | Padded row count followed by N |

The reference comes from the four-launch path of `moe_sorting_kernel.py`
in zty_dev_moe. The judge checks this reference against a separate stable
PyTorch sort. Preserve all host input checks, the guarded byte store and
every synchronization needed by other waves. Use the original streams
and support graphs with new routing IDs and weights.
