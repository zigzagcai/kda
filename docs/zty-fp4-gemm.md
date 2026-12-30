# Four-wave MXFP4 GEMM on MI355X

This example uses [fp4_gemm_4wave.py at c9e477e](https://github.com/zigzagcai/zty_FlyDSL/blob/c9e477e59005a72915c7d3b779761ee6c25bb489/kernels/fp4_gemm_4wave.py)
from the `zty_dev_moe` branch. It measures dense GEMM with synthetic
inputs. Use [the routed shard](flydsl.md#judge-the-kimi-k31-pro-expert-shard)
for the Kimi-K3.1-Pro TP8 MoE path.

## Inputs and correctness

The [entry point](../examples/rocm/zty_fp4_gemm/kernel.py) accepts four
contiguous, 16-byte aligned uint8 tensors on the current gfx950 device.
It returns BF16 `C = A @ B.T` after dequantization. A has M rows and B
has N. Each packed row has K/2 bytes with the even E2M1 value in the
low nibble. B uses the branch's non-gated, 16-row weight shuffle. The
two E8M0 scale arrays have K/32 bytes per row and their own shuffle.
See [the exact permutations](../examples/rocm/zty_fp4_gemm/atom_cases.py).

The host checks full 256 × 256 output tiles and K in multiples of 512,
with M and N in [256, 16384] and K in [2048, 16384]. The test set below
covers a subset of that range. The `static` export passes `MN=(M,N)` to
`compile_fp4_gemm_4w`. For N=256 the pinned static swizzle folds a column
offset to Python zero, which the DMA helper cannot convert to an IR value.
All exports therefore use runtime M/N for that width. The `runtime`
export always passes `MN=None`. FlyDSL 0.2.2 executes the first call in
`flyc.compile`. Later calls reuse the compiled handle for the same device,
stream and shape with the current pointers.

The [exporter](../examples/rocm/export_zty.py) checks the SHA-256 of
the kernel, two package dependencies and license from Git. It leaves
the source checkout untouched. **All exports correct a wait in the
prologue.** Before the initial B1 read, each wave has issued eight
groups of four loads in order A0, B0, B1, A1, then the next four half
tiles. Only five groups can remain pending at that read. The former
`vmcnt(24)` allowed all four B1 loads to remain pending. The export
uses `vmcnt(20)`. With the old wait three of eight devices produced
incorrect results at 8448 × 8448 × 4096, including both a first call
and cached calls. The same seeds passed after the change.

## Run the native judge

Follow the [worker build](flydsl.md#build-the-pinned-worker) and
[single-GPU setup](flydsl.md#run-the-judge) first. Keep the same
variables, reserve an MI355X and use a new directory for each trial.

```bash
export FOUR="$(mktemp -d "$WORK/gemm.XXXXXX")"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$FOUR/static" \
  --fp4-gemm static --task "$FOUR/zty_fp4_gemm"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$FOUR/runtime" --fp4-gemm runtime
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$FOUR/score-$mode" --task zty_fp4_gemm \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$FOUR/static"
done
```

The native judge reconstructs its static baseline from Git, refreshes
all four tensors on graph rebind and requires zero error. It also
unpacks every element of a separate unshuffled input set per shape
and compares to a PyTorch FP32 matmul with BF16 output. The test
generator uses both scale bytes 126 and 127. Every product is a
multiple of 1/16 and the absolute sum in those units cannot exceed
`16384 × 36 × 16 < 2²⁴`. This permits exact comparison despite
different FP32 summation orders. This check does not exercise every
E8M0 exponent.

Using the same code on both sides on one MI355X gave a geometric mean
ratio of 0.9923× with HIP graphs and 1.0026× with direct calls over
the four timed shapes. The package digest was
`d7873c7871c2ecc9e84e1d5299fae15366a0330be1929368d0d07a91865ef719`.
Use `$FOUR/zty_fp4_gemm` to [stage a development cell](flydsl.md#stage-a-development-cell).
For ATOM, use `--fp4-gemm static --atom-reference DIR` and pass the
result to [the lowering kernel agent](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/README.md).

## Reproduce the graph checks

The [probe](../examples/rocm/bench_zty_gemm.py) imports only the two
trusted, digest-checked exports. It checks the actual JIT keys after
launch, compares with PyTorch, overwrites the output with NaNs before
each replay, changes every input in place and restores the original
data. Run one process per allocated GPU, using its own device UUID
and an index from 0 through 7. The second pass used `seed=731251` and
`replays=256`.

```bash
index=0
seed=401701
replays=128
render=$("$PY" -c 'from kda.harness import rocm; card, = rocm.visible_devices(); print(card.render)')
dest="$FOUR/check-$seed-$index"
mkdir "$dest"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e PYTHONPATH=/kda/src \
  -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" -v "$dest:/out" \
  -v "$FOUR/static:/static:ro" -v "$FOUR/runtime:/runtime:ro" --workdir /out \
  --entrypoint /opt/kda/.venv/bin/python kda:rocm-flydsl \
  /demo/bench_zty_gemm.py /static /runtime --index "$index" \
  --seed-base "$seed" --replays "$replays" --out /out/report.json
```

Two passes on eight MI355X GPUs with HIP 7.18.26481 and FlyDSL
`0.2.2+zty.c9e477e` checked 256 independent PyTorch results and
49,152 repeated graph outputs. All passed, including fresh input
and restoration checks. The four additional correctness shapes were
256 × 256 × 2048, 768 × 1280 × 2560, 8448 × 8192 × 4096 and
8448 × 8448 × 4096.

The table reports the median across eight devices of each device's
runtime-M/N time divided by static-M/N time. Columns show pass one
and pass two. Both use HIP events, rotating the two implementations
and a repeat of the static implementation through all six orders
twice. Each device uses the median of 12 batch medians of 21 calls.

| M × N × K | Graph ratio | Direct ratio | Graph static repeat / static |
| --- | ---: | ---: | ---: |
| 4096 × 8192 × 4096 | 1.0128 / 1.0040 | 1.0109 / 1.0087 | 1.0018 / 0.9997 |
| 8192 × 8192 × 4096 | 1.0121 / 1.0090 | 1.0110 / 1.0091 | 1.0025 / 1.0022 |
| 8192 × 8192 × 8192 | 1.0006 / 1.0040 | 1.0054 / 1.0042 | 0.9956 / 0.9948 |
| 16384 × 16384 × 16384 | 1.0016 / 1.0030 | 1.0024 / 1.0025 | 1.0002 / 1.0002 |

The clearest benefit of static M/N was at K=4096. At 8192³ the
graph ratios are within the observed control variation.

## Reviewed persistent schedule

The [eight frozen edits](../examples/rocm/zty_fp4_gemm_edits.json)
reproduce submission 006 from an ATOM kernel agent run. Exporting
`reviewed` applies them to the synchronized module and verifies the
resulting SHA-256. The host entry point stays the same as `static`.
The KDA task and ATOM reference always use the static baseline.

For static M and N with a multiple of 1,024 output tiles, each block
computes four successive tiles, spaced one grid apart. It prefetches
the first two K steps of the next tile during the current tile's tail.
The 4096 × 8192 × 4096 case has only 512 tiles and keeps one round.
The three larger timed shapes take the four-round path.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$FOUR/reviewed" --fp4-gemm reviewed
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$FOUR/review-$mode" --task zty_fp4_gemm \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$FOUR/reviewed"
done
```

The package digest is
`5093393450fc8601a5463f40f93fdf20eb0159500ece76e24089718478606efb`.
All four shapes passed the native judge. On one MI355X the geometric
mean of the static time divided by the candidate time was 0.9909×
with graphs and 0.9914× with direct calls. The corresponding same-code
controls were 0.9977× and 1.0034×.

To repeat the eight-device check above, give each run a fresh `dest`.
Replace the `/runtime` mount with `-v "$FOUR/reviewed:/reviewed:ro"`
and the two positional arguments to `bench_zty_gemm.py` with
`/static /reviewed --reviewed`. The probe loads the candidate's device
factory under its own module name and requires distinct FlyDSL JIT
keys even for N=256.

Two new passes used seed bases 942509 and 1359709, with 128 and
256 replays per implementation. Both exports matched every one of
256 independent PyTorch results. All 49,152 repeated graph outputs
passed, along with the changed and restored input checks. The table
uses the same interleaving and medians as above, now dividing static
time by reviewed time. Values below one favor the static export.

| M × N × K | Graph ratio | Direct ratio | Graph static repeat / static |
| --- | ---: | ---: | ---: |
| 4096 × 8192 × 4096 | 0.9985 / 0.9988 | 0.9994 / 1.0006 | 1.0024 / 0.9990 |
| 8192 × 8192 × 4096 | 0.9759 / 0.9776 | 0.9753 / 0.9735 | 0.9966 / 1.0001 |
| 8192 × 8192 × 8192 | 1.0005 / 0.9948 | 0.9998 / 1.0018 | 1.0019 / 0.9994 |
| 16384 × 16384 × 16384 | 0.9992 / 1.0011 | 1.0006 / 1.0003 | 1.0009 / 0.9995 |

The persistent schedule was slower on all eight GPUs at
8192 × 8192 × 4096 in both modes and both passes. Keep `static` as
the baseline. The reviewed version is available for reproducing the
experiment.
