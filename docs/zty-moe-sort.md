# Stable prefill routing with zty_dev_moe

This [task](../examples/rocm/zty_moe_sort/TASK.md) isolates the sort
before a pair of expert projections. The [exporter](../examples/rocm/export_zty.py)
checks the Git blobs of the [pinned upstream kernel](https://github.com/zigzagcai/zty_FlyDSL/blob/c9e477e59005a72915c7d3b779761ee6c25bb489/kernels/moe_sorting_kernel.py)
and its license. It leaves the checkout unchanged. The four combinations
are 8192 or 16384 tokens with either 16 picks among 896 routed experts
(Kimi-K3.1-Pro TP8) or 9 among 385 experts (the branch example).
These measurements use synthetic inputs.

## Pick an implementation

All implementations group tokens stably, retain the slot in bits 24–31
and pad each expert to a multiple of 32 rows. The caller supplies distinct
in-range expert IDs per token and full unmasked inputs. The timed kernels
do no host readback to check those values. Do not pass expert masks,
duplicate picks, a padded token batch or an accumulation buffer.

* `serial` retains the four launches of the upstream multiphase path.
  Only the extension of the expert prefix beyond lane 511 is serial.
  The export specializes wave size 64, guards byte stores, initializes
  the unused scan lanes and keeps the scanned counts intact while the
  waves read them. This is the baseline for all native evaluations.
* `parallel` uses a second workgroup scan for the extra experts.
* `reviewed` applies the [ATOM kernel agent edits](../examples/rocm/zty_moe_sort_edits.json)
  to `serial`. It specializes for token count and reuses a zeroed mesh
  per thread, device, stream and shape. The last kernel clears the mesh.
  This experiment used sequential replay. Graphs captured with the same
  workspace must never run concurrently.
* `bitmask` is a separate hand-written three-launch design. It uses the
  branch's DPP and cross-wave scan. Each group of 32 tokens sets one LDS
  mask per expert with `fx.UniversalAtomicOr`. A second pass scans the
  population counts for each expert. A third recovers each slot from
  the original IDs and combines the expert offset, earlier groups and
  lower set bits to find the stable destination. Each call allocates
  independent scratch and fills the entire output capacity. This export
  runs unchanged with both FlyDSL `0.2.2+zty.c9e477e` and `0.6.0`.

## Run the native judge

Follow the [pinned compiler build](flydsl.md#build-the-pinned-worker)
and [one-device setup](flydsl.md#run-the-judge). Keep the same variables
and obtain a GPU allocation. Use new directories for each test.

```bash
export SORT="$(mktemp -d "$WORK/sort.XXXXXX")"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/serial" \
  --moe-sort serial --task "$SORT/zty_moe_sort"
for variant in parallel reviewed bitmask; do
  "$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/$variant" --moe-sort "$variant"
  for mode in cuda_graph eager; do
    "$PY" "$DEMO/judge.py" "$SORT/$variant-$mode" --task zty_moe_sort \
      --mode "$mode" --zty-checkout "$ZTY" --solution "$SORT/$variant"
  done
done
```

The judge independently rebuilds the baseline, checks it against a
[PyTorch stable sort](../examples/rocm/zty_moe_sort/atom_cases.py) on
every shape, refreshes both inputs on graph rebind and requires zero
error in all four vectors. Use `$SORT/zty_moe_sort` to
[stage a cell](flydsl.md#stage-a-development-cell). For the
[ATOM adapter](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/README.md),
use `--atom-reference "$SORT/cases"` in place of `--task` and a new
solution directory. The ATOM focus and guard are 16384 × 16 and 8192 × 9.

One MI355X with HIP 7.18.26481 and the pinned FlyDSL 0.2.2 worker
gave the following geometric mean ratios over all four shapes.

| Export | Graph | Eager | Submission digest |
| --- | ---: | ---: | --- |
| `serial` | baseline | baseline | `a9ea03dc133a86504d2364858623acc4b51f28f97647a4d0bab55b19d71fefd4` |
| `parallel` | 1.055× | 1.057× | `cb58e7f7a05f43c830eea8c6083fc99d43e2636941e716c7bf31949fce13a506` |
| `reviewed` | 1.326× | 1.382× | `c91c5c395eae52408932538b13f9f21c69560cc2e16171e411473eb217082017` |
| `bitmask` | 1.939× | 2.194× | `cdf40dad5523ef4c6e246a64ef6cabf870003e7d920ade1b0d073fadbff23004` |

## Replay against a separate oracle

The [trusted probe](../examples/rocm/bench_zty_sort.py) verifies the
submission digests before import. Use only the exports above. Run one
process per assigned card, with its UUID, render device, index (0–7)
and private cache. Change `base` to `aiter` to measure the same bitmask
code with the [serving image](flydsl.md#build-the-pinned-worker).
Use `variant=reviewed` or `variant=parallel` only with `base=serial`.

```bash
index=0
seed=881353
base=serial
variant=bitmask
render=$("$PY" -c 'from kda.harness import rocm; card, = rocm.visible_devices(); print(card.render)')
out=$(mktemp -d "$SORT/measure.XXXXXX")
image=kda:rocm-flydsl
worker=/opt/kda/.venv/bin/python
args=(--serial /serial)
if [[ $base == aiter ]]; then
  image=$ROCM_IMAGE
  worker=/opt/venv/bin/python
  args=(--aiter)
fi
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e PYTHONPATH=/kda/src \
  -e HOME=/out -e USER=agent -e PYTHONDONTWRITEBYTECODE=1 \
  -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache -e AITER_JIT_DIR=/out/aiter \
  -e AITER_FLYDSL_AOT_WARM_UP_SHAPES=0 -e AITER_FLYDSL_AOT_WARM_UP=0 \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" -v "$out:/out" \
  -v "$SORT/serial:/serial:ro" -v "$SORT/$variant:/solution:ro" \
  --workdir /out --entrypoint "$worker" "$image" /demo/bench_zty_sort.py \
  /solution --mode "$variant" "${args[@]}" --index "$index" \
  --seed-base "$seed" --replays 64 --out /out/report.json
```

For every shape the probe exercises the original routing, boundary
expert IDs, concentrated picks, skewed routing with one always-on expert
and negative zero weights, new uniform picks and restored inputs. It
overwrites all outputs before each replay and compares their bytes to
the PyTorch oracle. AITER only specifies the prefix through the padded
count, including the corresponding expert tiles. The KDA exports also
initialize the rest of the allocation. The probe checks input integrity
and a separate HIP stream.

For timing it cycles through all six orderings of the baseline, the
candidate and a baseline repeat twice. Each round uses four warmups
and 21 HIP event samples. The ratios below are medians across eight
MI355X cards after taking the per-device ratio of median round medians.
Each cell gives the runs with seed bases 881353 and 1741927.

| Tokens × picks | Bitmask over serial, graph | Eager | Bitmask over AITER, graph | Eager |
| --- | ---: | ---: | ---: | ---: |
| 8192 × 16 | 2.029 / 2.025 | 2.188 / 2.207 | 1.111 / 1.108 | 1.120 / 1.123 |
| 16384 × 16 | 2.235 / 2.217 | 2.405 / 2.393 | 1.090 / 1.091 | 1.107 / 1.108 |
| 8192 × 9 | 1.718 / 1.732 | 1.899 / 1.892 | 1.100 / 1.107 | 1.126 / 1.107 |
| 16384 × 9 | 1.916 / 1.917 | 2.084 / 2.083 | 1.098 / 1.104 | 1.117 / 1.123 |

All 98,304 graph checks across the four eight-card runs passed.
Bitmask was faster on every card in each comparison. For 16384 × 16
in the second serving-image run, the graph medians were 25.32 µs for
AITER and 23.21 µs for bitmask. The baseline repeats across the table
were within 0.2% of parity. This measurement excludes GEMMs, reduction,
communication and request scheduling.

The same probe also checked `reviewed` on both seed bases and `parallel`
on 1741927. Another 73,728 replay comparisons passed. At 16384 × 16,
`reviewed` measured 1.305× and 1.300× over serial in graph mode. With
the second seed base, `parallel` measured 1.081× at 16384 × 16 and
0.9997× at 16384 × 9. The 385-expert case fits within one scan.
