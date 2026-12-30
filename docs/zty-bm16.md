# Small-batch FlyDSL MoE on MI355X

This task runs the all-FlyDSL BM16 path from
[zigzagcai/zty_FlyDSL at c9e477e](https://github.com/zigzagcai/zty_FlyDSL/tree/c9e477e59005a72915c7d3b779761ee6c25bb489)
with 4, 8, 16, 32, 64 or 128 tokens. It uses 385 experts including one
shared expert, nine routes per token and widths 7168 and 512. The inputs
are synthetic. See the [task contract](../examples/rocm/kimi_bm16/TASK.md)
for the preshuffled weight and E8M0 layouts. For Kimi-K3.1-Pro, use the
[896-expert shard](flydsl.md#judge-the-kimi-k31-pro-expert-shard).

## What the exports compute

All three exports sort the routes, quantize activations inline, compute gate
and up projections, apply gated SiLU, requantize to MXFP4 and run the
second projection. Each route weight multiplies its FP32 projection.
The 16,384-token implementation has a different epilogue that requantizes
the second projection to MXFP4.

- `--bm16 atomic` retains the branch's BF16 atomic additions. Scheduling
  changes their order. Use this version for diagnostics.
- `--bm16 ordered` rounds each weighted contribution to BF16 and stores
  it in a unique slot. The upper eight bits of a sorted ID select the
  slot, the lower 24 bits select the token. The kernel skips padding.
  A separate [FlyDSL reduction](../examples/rocm/kimi_bm16/ordered.py)
  sums slots 0 through 8 in FP32, then rounds once to BF16. The temporary
  tensor uses 9 × 7168 BF16 values per token, or 15.75 MiB for 128 tokens.
  The judge requires zero absolute and relative error against this ordered
  baseline. An atomic output can legitimately differ.
- `--bm16 reviewed` applies the [ten agent edits](../examples/rocm/zty_bm16_edits.json)
  to the ordered implementation. It retains the same public `run` contract.
  Its internal sort no longer clears the output because the final reduction
  writes every element. This sort must never feed the atomic implementation.

All versions include a GEMM2 synchronization fix. Four waves read the
activation tile from LDS before the epilogue reuses that allocation for
accumulators. The [exporter](../examples/rocm/export_zty.py) inserts a
workgroup barrier after the last read. In the first eight-device check,
three devices failed at 64 tokens, including two replay mismatches and
a relative L2 error of 0.003878 against PyTorch. The same seeds passed
on all eight devices after the fix. The source checkout is unchanged.

## Export and score

Follow the [pinned worker build](flydsl.md#build-the-pinned-worker) and
[GPU setup](flydsl.md#run-the-judge) first. Retain the environment
variables from that guide. Use an allocated MI355X and a new output
directory for each run.

```bash
export SMALL="$(mktemp -d "$WORK/bm16.XXXXXX")"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SMALL/atomic" --bm16 atomic
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SMALL/ordered" --bm16 ordered \
  --moe-task "$SMALL/kimi_bm16"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SMALL/reviewed" --bm16 reviewed
for mode in cuda_graph eager; do
  for package in ordered reviewed; do
    "$PY" "$DEMO/judge.py" "$SMALL/score-$package-$mode" --task kimi_bm16 \
      --zty-checkout "$ZTY" --solution "$SMALL/$package" --mode "$mode"
  done
done
```

The native judge reconstructs the ordered reference from the pinned Git
objects. It checks the baseline against an independent PyTorch calculation
and checks the submission at all six sizes. Each timed sample permutes
tokens and expert identities while preserving the per-shape distribution
of expert populations. Padding to a multiple of 16 can otherwise change
the number of GEMM blocks across timing samples. Correctness and graph
input changes still exercise fresh populations. A graph rebind refreshes
the raw weight and scale bytes and the integer expert IDs as well as the
floating-point data.

The initial export and native baseline contain the same code. Use that
comparison as a control. Edit only a copy of the solution. To run KDA's
agent in a development cell, use the generated `$SMALL/kimi_bm16` as the
task in the [staging instructions](flydsl.md#stage-a-development-cell).

## Use ATOM lowering

From the ATOM checkout, set `FLY_IMAGE` to the serving-derived image built
with FlyDSL `0.2.2+zty.c9e477e` as described in the
[ATOM guide](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/README.md).
Use the supervisor on shared hosts. The explicit solution skips agent
design and checks the package in a new container after scoring.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SMALL/initial" --bm16 ordered \
  --atom-reference "$SMALL/cases"
python3 -m atom.lowering kernel atom/lowering/kda/examples/zty_bm16/request.json \
  --out "$SMALL/runs" --kda "$KDA" --kda-python "$PY" --language flydsl \
  --cases "$SMALL/cases" --solution "$SMALL/initial" --image "${FLY_IMAGE:?}"
python3 -m atom.lowering recipe audit_kernel --standalone "$SMALL"/runs/*
```

With a configured ATOM model service, replace `--solution` with
`--initial-solution` to design, score and independently review edits.
ATOM uses 128 tokens for focus and four for guard. Use the native judge to
check all six sizes before relying on a candidate.

## Check graph replay and numerical behavior

The [probe](../examples/rocm/bench_zty_bm16.py) imports the two trusted
exports in one process and checks the package digests and the GEMM2 JIT
keys. It invokes the atomic graph with exactly one nonzero route at a
time and adds those nine BF16 outputs in FP32. This gives an independent
bitwise test of the slot layout and sum. The separate PyTorch implementation
decodes natural weights and checks every row with cosine similarity at
least 0.99999 and relative L2 error at most 0.003. The probe also tests
concentrated routing, zero inputs and restoration of the original inputs.

Run one process per allocated GPU with its own visible UUID, index and
output directory. For the first pass use indices 0 through 7 and the
values below. For the second use `seed=207623` and `replays=128`. The
input seed is `seed + 128 * index + tokens`.

```bash
index=0
seed=123401
replays=16
render=$("$PY" -c 'from kda.harness import rocm; card, = rocm.visible_devices(); print(card.render)')
dest="$SMALL/check-$seed-$index"
mkdir "$dest"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e PYTHONPATH=/kda/src \
  -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" -v "$dest:/out" \
  -v "$SMALL/atomic:/atomic:ro" -v "$SMALL/ordered:/ordered:ro" --workdir /out \
  --entrypoint /opt/kda/.venv/bin/python kda:rocm-flydsl \
  /demo/bench_zty_bm16.py /atomic /ordered --index "$index" \
  --seed-base "$seed" --replays "$replays" --out /out/report.json
```

## Results on eight MI355X GPUs

Across both passes, all 96 cases and 6912 repeated graph outputs matched
the ordered eager output bitwise. The 192 single-route sum checks used
1728 atomic graph replays and matched bitwise for both random and
concentrated routing. The 192 PyTorch checks had minimum cosine similarity
0.9999999743, maximum relative L2 error 0.000227 and maximum absolute
error 0.015625. Directly comparing the nine-route atomic graph with the
ordered output produced a maximum relative L2 difference of 0.003024.

Each implementation ran six alternating graph timing rounds of 21 HIP
event samples after three warmups. Values are medians in microseconds
over both passes and all devices. The last column compares the two
reported medians.

| Tokens | Synchronized atomic | Ordered | Extra time for ordered |
| ---: | ---: | ---: | ---: |
| 4 | 57.02 | 58.87 | 3.2% |
| 8 | 79.19 | 80.86 | 2.1% |
| 16 | 128.83 | 130.58 | 1.4% |
| 32 | 188.43 | 191.16 | 1.4% |
| 64 | 262.55 | 266.56 | 1.5% |
| 128 | 332.50 | 340.10 | 2.3% |

The native judge and ATOM both accepted the unchanged ordered package.
The ATOM rerun measured 0.997× on the 128-token control. Native graph and
eager control ratios varied with the run. A single small change in a
reported speed ratio needs confirmation with alternating measurements.

| Package | KDA SHA-256 |
| --- | --- |
| Synchronized atomic | `356be9140169edeb6035261a49337fa46e695d18f946e5dbebfc1ee62def0d79` |
| Ordered | `c096dee11e77a7f12ab7dda568898658a5f98a0495a0d69de3b31c7ab327c151` |
| Reviewed | `5c8410f230fbc72ab35601b8ce76adaf31ff4e4b9055300d01bfc081eb9a6c85` |
| ATOM cases | `52b9dfc3e40625b7fb56c8ebe2b2ba90963391ab5e308da4b08e925f48c4e14b` |

## Reviewed BM16 experiment

The ATOM agent started with `ordered`. Its fourth submission preloads
route IDs and weights during sorting, stages more inline quantization
and GEMM1 loads, and fetches GEMM2 output metadata early. The sort's
two rounds of 1024 threads cover the largest input of 1152 routes.
The package passed review, exact checks and the independent rerun.
The 128-token focus measured 0.9972× during judging and 0.9977× during
the rerun. The four-token guard measured 1.0785× and 1.0796×. **The
focus did not pass the performance gate.** Keep the ordered baseline.

Both native modes accepted all six sizes, including the changed inputs.
The overall graph and eager ratios were 1.0186× and 1.0017×. The
same-code control measured 1.0104× and 0.9452× in separate judge
processes. We therefore compared all three in one process per device.

For the paired probe, add `-v "$SMALL/reviewed:/reviewed:ro"` to the
container options above and `--reviewed /reviewed` to the probe options.
Use indices 0 through 7 for both `seed=350809 replays=64` and
`seed=671743 replays=128`. The probe requires distinct FlyDSL cache
keys for the two ordered sorts and both projections. It checks random,
concentrated and widely spread routing against PyTorch and against
the sum of nine single-route atomic replays. It also checks reversal,
zeroing and restoration of graph inputs.

All 96 cases passed. The two ordered implementations each completed
9,216 bitwise replay checks. The 288 PyTorch comparisons had maximum
relative L2 error 0.0000842. Each timing round rotates three entries
through all six execution orders twice, with four warmups and 21 HIP
event samples per entry and mode. The second baseline entry invokes
the same function. The table shows the median of 16 per-device, per-seed
ratios of the baseline time to the corresponding time. A win means
the reviewed package was faster than the first baseline entry.

| Tokens | Graph repeat | Graph reviewed | Wins | Eager repeat | Eager reviewed | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.00065× | 1.01457× | 16 | 0.99911× | 1.01009× | 16 |
| 8 | 0.99987× | 1.00773× | 16 | 1.00012× | 1.00804× | 16 |
| 16 | 0.99977× | 1.00707× | 16 | 1.00023× | 1.00744× | 16 |
| 32 | 1.00081× | 0.99896× | 5 | 0.99953× | 0.99693× | 4 |
| 64 | 1.00067× | 1.00489× | 16 | 0.99997× | 1.00444× | 16 |
| 128 | 1.00017× | 1.00634× | 16 | 1.00024× | 1.00613× | 16 |

The 32-token slowdown appeared in both passes. The other five sizes
showed small gains in this interleaved test. Neither result establishes
an end-to-end serving improvement.
