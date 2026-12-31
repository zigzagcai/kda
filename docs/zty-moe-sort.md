# Stable prefill routing with zty_dev_moe

This [task](../examples/rocm/zty_moe_sort/TASK.md) isolates the sort
before a pair of expert projections. The [exporter](../examples/rocm/export_zty.py)
checks the Git blobs of the [pinned upstream kernel](https://github.com/zigzagcai/zty_FlyDSL/blob/c9e477e59005a72915c7d3b779761ee6c25bb489/kernels/moe_sorting_kernel.py)
and its license. It leaves the checkout unchanged. The four native judge cases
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
* `dynamic` passes the live token count to both kernels that read the
  routes. It accepts [partial groups](#runtime-token-counts) as well as
  the four fixed judge shapes.
* `dynamic-scatter` replays the [reviewed scatter stage](#reviewed-scatter-stage)
  on top of `dynamic`. The two exports use the same host code.
* `dynamic-counts` replays the [reviewed count stage](#count-and-scatter-together).
  `dynamic-combined` applies both edits to the same launcher. All three
  reviewed exports keep `make_masks` and the host entry unchanged.

## Run the native judge

Follow the [pinned compiler build](flydsl.md#build-the-pinned-worker)
and [one-device setup](flydsl.md#run-the-judge). Keep the same variables
and obtain a GPU allocation. Use new directories for each test.

```bash
export SORT="$(mktemp -d "$WORK/sort.XXXXXX")"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/serial" \
  --moe-sort serial --task "$SORT/zty_moe_sort"
for variant in parallel reviewed bitmask dynamic; do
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
| `dynamic` | 1.944× | 2.178× | `a1479404b8fe0a3eccccf9dfc4ab7c837041563a43b6c3a89c163d053402b7d2` |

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
if [[ $variant == dynamic ]]; then
  args+=(--sweep)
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

## Runtime token counts

Export with `--moe-sort dynamic`. For `1 <= N <= 16384` the two route
matrices have shape `[N, K]`, with the same expert IDs, dtypes, alignment,
device and stream requirements as `bitmask`. Use the real length. Do not
append dummy tokens to reach the next bucket. Output capacity is
`(N * K // 32 + E) * 32` IDs and weights, one expert per 32 rows and
two device counts. Each expert adds at most 31 pad rows, so this covers
even the last partial group. The padding ID is `(K << 24) | N`. The
second count is N. Only the first count includes per-expert padding.

The grid rounds N up to 2048, 4096, 8192 or 16384. For a capacity of
`32 * G` tokens, scratch uses `(2 * G + 1) * E` int32 words per call.
The per-thread cache holds four launchers per GPU and route count.
The two route-reading kernels guard every input access with the live
length. Empty groups contribute zero to the scan. Reuse the launcher
with new buffers, streams and lengths. Capture a separate graph for each
shape and keep the captured addresses alive.

Run the preceding Docker command with `variant=dynamic` and
`--replays 16`. On the pinned worker use `base=serial` and seed 6147871.
On the serving worker use `base=aiter` with seeds 7440383 and 7944829.
The sweep covers both route counts at 1, 31, 32, 33, 2047, 2048, 2049,
4095, 4096, 4097, 8191, 8192, 8193, 12288, 16291, 16383 and 16384 tokens.
It checks the full allocation against PyTorch and requires exactly eight
cached launchers. The serial baseline runs only at 8192 and 16384.
The AITER comparison checks the specified prefix at all lengths.

Three eight-card runs each passed 26,112 candidate graph checks
(34 shapes × 6 input sets × 16 replays × 8 cards). On the branch
compiler the graph ratios over serial were 2.029× and 2.207× for
8192 and 16384 tokens with 16 picks. The serving-image graph ratios
over AITER below are medians of paired per-card ratios. Each column
lists both seeds in order.

| Tokens | 16 of 896 | 9 of 385 |
| ---: | ---: | ---: |
| 32 | 0.939 / 0.940 | 0.942 / 0.938 |
| 2047 | 1.711 / 1.693 | 2.213 / 2.234 |
| 2048 | 0.974 / 0.967 | 0.986 / 0.981 |
| 2049 | 1.127 / 1.123 | 1.044 / 1.037 |
| 4096 | 1.047 / 1.032 | 1.022 / 1.019 |
| 8191 | 1.117 / 1.113 | 1.102 / 1.103 |
| 8192 | 1.117 / 1.112 | 1.102 / 1.100 |
| 8193 | 1.115 / 1.110 | 1.135 / 1.135 |
| 12288 | 1.020 / 1.012 | 1.094 / 1.089 |
| 16383 | 1.221 / 1.213 | 1.260 / 1.260 |
| 16384 | 1.077 / 1.071 | 1.105 / 1.101 |

The serving baseline is faster at small sizes and exactly 2048 tokens.
For 16 picks the first run measured AITER at 28.58 µs for 2047 tokens
and 16.36 µs for 2048. The corresponding dynamic times were 16.76 and
16.72 µs. Measure adjacent lengths before choosing a dispatch policy.

## Reviewed scatter stage

The ATOM kernel agent selected `zty_dyn_mask_scatter_e896_g512.kd`
from a Kimi-K3.1-Pro TP8 profile. Its sixth submission changed only
`scatter_masks` inside the three-launch factory. The [five replacements](../examples/rocm/zty_dynamic_scatter_edits.json)
reconstruct that device source byte for byte. The export digest is
`303d5df2e0c40d619408200f67b873acebc699e7486bc5b80975d65c2bb01e1a`.

Each workgroup rebuilds its membership masks in LDS, packs the padded
expert offsets and local counts into one scan, then stages the picks in
expert order before writing them out. The low ten bits hold up to
32 × 16 picks. The temporary code uses 14 bits for the token and ten for
the expert. The scatter clears the expert bits before writing a slot.
These bounds depend on the existing token and expert limits. Do not
relax them without changing the packing.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/dynamic-scatter" \
  --moe-sort dynamic-scatter
```

To isolate this change, use the [one-device probe](#replay-against-a-separate-oracle)
with `variant=dynamic-scatter`. Keep the same image and worker selection,
mount `"$SORT/dynamic:/base:ro"` in place of the serial mount and set
`args=(--dynamic-base /base --sweep --timing-pattern biased)`. For a second
distribution use `uniform`. Use new output and cache directories each time.
Both compilers support this comparison. The probe verifies both digests,
loads the two factories separately and checks that their compiled keys
differ. Each timing includes all three launches. The biased case takes
the top K of independent unit Gaussian scores plus a Gaussian bias per
expert with standard deviation 1.5 and applies softmax to the selected
scores.

Two completed eight-card runs used seed bases 6981317 and 8061310.
For index `i`, use `j = i % 4` in the first run and `j = (i + 3) % 4`
in the second. Values 0 and 1 use 0.6.0, 2 and 3 use the branch
compiler. Even values use uniform routes. Each arm passed 52,224 graph
checks across the 34 shapes, six input sets, 16 replays and 16 device
runs. An earlier attempt at the second run returned a negative HIP
event interval. The timer rejected it and we repeated the entire run.

These are **synthetic** sort speedups over `dynamic`. Each cell gives
the graph and eager ratios. The first column of results uses the median
of four device ratios at 16,384 tokens. The second takes the geometric
mean of the per-length medians over all 11 tested lengths above 2048.

| Compiler | Picks | Distribution | 16384 | 2049–16384 |
| --- | ---: | --- | ---: | ---: |
| zty | 16 | biased | 1.064 / 1.076 | 1.026 / 1.030 |
| zty | 16 | uniform | 1.027 / 1.015 | 1.021 / 1.023 |
| 0.6.0 | 16 | biased | 1.054 / 1.062 | 1.021 / 1.024 |
| 0.6.0 | 16 | uniform | 1.021 / 1.022 | 1.018 / 1.024 |
| zty | 9 | biased | 0.994 / 0.992 | 0.987 / 0.983 |
| zty | 9 | uniform | 1.013 / 1.023 | 0.998 / 1.002 |
| 0.6.0 | 9 | biased | 0.994 / 0.993 | 0.989 / 0.987 |
| 0.6.0 | 9 | uniform | 1.016 / 1.022 | 1.005 / 1.007 |

For nine biased picks, the original `dynamic` graph was faster at all
11 lengths on both compilers. Keep the scatter change opt-in. The
launcher result alone cannot predict model latency.

## Count and scatter together

The ATOM kernel agent targeted `zty_dyn_mask_counts_e896_g512.kd` in
the same TP8 profile. Its fifth submission changed only `count_masks`.
The [count replacement](../examples/rocm/zty_dynamic_counts_edits.json)
loads four adjacent mask words for 896 experts. It distributes cache
lines across eight XCDs and packs two population counts per 32-bit
scan. Each expert can occur at most once per token. At 16,384 tokens
neither 16-bit field can overflow or affect its neighbor. The odd
385-expert layout uses one word and a linear workgroup index. All
threads in a workgroup take the same branch around the LDS barrier.

The exporter checks the reviewed count module before applying the
scatter edits and verifies the resulting module again. The two export
digests are `a9b98d98336c80fd4978b01c9dd7c8e22db0ab058dbd45ed7b7d08750acc428c`
for counts and `aaa17cd82c366d992d73fee2e2a6b3c401a251ad11f3ca991943938783143bd0`
for the combination.

```bash
for variant in dynamic-counts dynamic-combined; do
  "$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/$variant" --moe-sort "$variant"
done
```

Repeat the [scatter comparison](#reviewed-scatter-stage) with each of
these two variants. Use seed bases 4920502 and 7198381, the same index
rotation and the original `dynamic` as the baseline for each variant.
Each comparison passed 52,224 input-changing graph replays per arm.
Both measurements use the same input seeds. The combined ratios come
from timing the complete launcher directly.

Each cell gives graph / eager speedup. The two ranges use the
geometric mean of the per-length medians across 11 tested lengths.

| Compiler | Picks | Routes | Counts, 2049–16384 | Combined, 2049–16384 | Combined, 16384 |
| --- | ---: | --- | ---: | ---: | ---: |
| zty | 16 | biased | 1.104 / 1.129 | 1.139 / 1.176 | 1.222 / 1.278 |
| zty | 16 | uniform | 1.093 / 1.111 | 1.128 / 1.152 | 1.163 / 1.175 |
| 0.6.0 | 16 | biased | 1.107 / 1.131 | 1.134 / 1.167 | 1.221 / 1.265 |
| 0.6.0 | 16 | uniform | 1.092 / 1.115 | 1.123 / 1.154 | 1.168 / 1.190 |
| zty | 9 | biased | 1.000 / 0.999 | 0.986 / 0.984 | 0.993 / 0.992 |
| zty | 9 | uniform | 1.000 / 0.999 | 0.999 / 0.998 | 1.012 / 1.019 |
| 0.6.0 | 9 | biased | 0.999 / 0.998 | 0.989 / 0.986 | 0.995 / 0.997 |
| 0.6.0 | 9 | uniform | 0.999 / 0.999 | 1.003 / 1.003 | 1.012 / 1.017 |

With 16 picks the lowest per-length median for the combined graph was
1.045× in this range. With nine picks and biased routes the original
`dynamic` remained faster. Use the combined export selectively.

For a different baseline, the [native judge](#run-the-native-judge)
uses the four-launch `serial` sort. The following geometric means
cover both token counts and both expert layouts on the pinned branch
compiler. The ATOM standalone check and its fresh-container replay
also passed for each of the same two export digests.

| Export | Graph over serial | Eager over serial |
| --- | ---: | ---: |
| `dynamic-scatter` | 1.984× | 2.223× |
| `dynamic-combined` | 2.068× | 2.305× |

## Reproduce the concurrent ATOM campaigns

Two new KDA sessions ran on separate MI355X devices against the same
`dynamic` implementation. The [count edit](../examples/rocm/zty_dynamic_fleet_counts_edits.json)
uses aligned groups of four experts and two packed scans. The
[scatter edit](../examples/rocm/zty_dynamic_fleet_scatter_edits.json)
maps adjacent groups to the same XCD and preloads padding counts.
Both sessions were reviewed separately. ATOM combined the two device
bodies and reran the full sort with the original host and workspace.
These sources differ from `dynamic-combined` above.

Use the [original setup](#run-the-native-judge) with a fresh output directory
and the verified `dynamic` export. In each compiler environment, give each
process one allocated MI355X by UUID, pick an index from 0 through 3, and
use a unique output file. Indices 0 and 2 use uniform inputs. Indices 1
and 3 use biased inputs. Keep the same four indices for both compilers.

```bash
for variant in dynamic-fleet-counts dynamic-fleet-scatter dynamic-fleet; do
  "$PY" "$DEMO/export_zty.py" "$ZTY" "$SORT/$variant" --moe-sort "$variant"
done
```

```bash
pattern=uniform
if (( INDEX % 2 )); then pattern=biased; fi
PYTHONDONTWRITEBYTECODE=1 "$PY" "$DEMO/bench_zty_sort.py" "$SORT/dynamic-fleet" \
  --mode dynamic-fleet --dynamic-base "$SORT/dynamic" --index "$INDEX" \
  --seed-base 9412187 --sweep --timing-pattern "$pattern" --replays 24 --out "$REPORT"
```

The ATOM worker used `--mode dynamic-candidate --candidate-digest`
with the Python bundle SHA-256
`543d3f29934dd8d09c1bc379afeac7d6c7fe710a93c8a0b5dbc41ef75b615ba9`.
The named `dynamic-fleet` export reproduces the same bytes. For a new
trusted device edit, obtain the expected digest independently from
`python -m atom.lowering recipe fleet export-sort`. The custom mode
requires the pinned dynamic baseline and an unchanged package layout,
license and launcher. Run proposals only in isolated workers.

The eight Podman processes ran 272 combinations of compiler, input and
shape, with 39,168 checked graph replays per implementation. Each entry
is the median of two graph ratios for 16,384 tokens relative to `dynamic`.

| FlyDSL | 896 experts, 16 uniform | 896 experts, 16 biased | 385 experts, 9 uniform | 385 experts, 9 biased |
| --- | ---: | ---: | ---: | ---: |
| `0.2.2+zty.c9e477e` | 1.282× | 1.227× | 1.091× | 1.032× |
| `0.6.0` | 1.280× | 1.231× | 1.086× | 1.029× |

With nine picks on the branch compiler, five of the 17 lengths in each
distribution were slower. The lowest median was 0.991× at 33 tokens
with uniform inputs. These ratios describe the isolated sort. Evaluate
each model deployment separately.

### Measure each edit separately

Repeat the same command with both the directory name and `--mode` set
to `dynamic-fleet-counts` or `dynamic-fleet-scatter`. Use a fresh
`REPORT` for each run. Each column measures the **entire sort** against
the same unmodified `dynamic` baseline. Each row uses 16,384 tokens,
896 experts and 16 picks. The combined speedup comes from replaying
the combined code.

| FlyDSL | Routing | Count only | Scatter only | Both |
| --- | --- | ---: | ---: | ---: |
| `0.2.2+zty.c9e477e` | Uniform | 1.121× | 1.112× | 1.282× |
| `0.2.2+zty.c9e477e` | Biased | 1.137× | 1.068× | 1.227× |
| `0.6.0` | Uniform | 1.123× | 1.125× | 1.280× |
| `0.6.0` | Biased | 1.134× | 1.066× | 1.231× |

The count edit groups four experts at a time. The 385-expert path
keeps the original scalar implementation. FlyDSL 0.6.0 gave both arms
the same compiled key on this path. The first comparison stopped at
that check. For this exact count bundle against `dynamic`, the new
run checked all 272 cases and timed only the 136 with 896 experts.
On both compilers the 136 scalar controls carry
`"control": "unchanged-scalar-counts"` and empty `samples_ms` and
`median_ms` objects. They contribute no speedup. All timed FlyDSL
comparisons still require distinct compiled keys. Scatter alone
reached 1.085× and 1.029× on the branch compiler at 16,384 tokens
and nine picks (uniform and biased). Its lowest median across the
17 lengths was 0.988×.

## Port a gfx950 wait and retest the entire sort

A later ATOM campaign produced a scatter kernel containing
`fly_rocdl.s_waitcnt(lgkmcnt=0)`. All four serving workers compiled
the package with 0.6.0. All four pinned zty workers rejected that
keyword. The two releases accept the raw positional form
`fly_rocdl.s_waitcnt(0xC07F)` on gfx950. The
[pinned branch](https://github.com/zigzagcai/zty_FlyDSL/blob/c9e477e59005a72915c7d3b779761ee6c25bb489/kernels/flash_attn_fp8_gfx950.py#L672)
uses this value for an LDS handoff. It leaves the vector memory and
export counters at their maxima. Keep the workgroup barrier.

For a trusted ATOM dynamic sort export containing **named** waits,
obtain the original digest from `fleet export-sort` and choose a new
directory. The [CPU converter](../examples/rocm/port_zty_sort.py)
checks the package, license, host launcher and Python digest.
It recognizes the supplied ROCDL import and literal counters in the
three device bodies. It never imports the proposal. The encoding is
specific to gfx950 in this workflow.

```bash
"$PY" "$DEMO/port_zty_sort.py" "$EXPORT" "$SORT/ported" \
  --candidate-digest "$EXPORT_DIGEST" > "$SORT/port.json"
digest=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_digest"])' "$SORT/port.json")
```

Review the diff. Give the new package its own correctness checks and
timing samples. Run the following inside each isolated worker as in
[the concurrent campaigns](#reproduce-the-concurrent-atom-campaigns).
Use four indices per compiler and a fresh `REPORT` per worker.

```bash
pattern=uniform
if (( INDEX % 2 )); then pattern=biased; fi
PYTHONDONTWRITEBYTECODE=1 "$PY" "$DEMO/bench_zty_sort.py" "$SORT/ported" \
  --mode dynamic-candidate --candidate-digest "$digest" \
  --dynamic-base "$SORT/dynamic" --index "$INDEX" --seed-base 12263194 \
  --sweep --timing-pattern "$pattern" --replays 40 --out "$REPORT"
```

One wait changed in the later campaign. The Python digest changed from
`0b4e3eec778660f5aca915824350fe08fd0ea255a2235a1840571a4eadf501ec`
to `0941be52b79ab75532fd547f1d66400575dd53dba4b5c3e75ffdae88af3764ea`.
These identify experimental exports. The named `dynamic-fleet`
export above is the earlier implementation. We also rebuilt the
later counter with the earlier scatter, keeping the launcher and
workspace fixed. That experiment used digest
`a48176c40f860d8becf18c164825ed648b5da07ab13bbd48e4736654e29cdeb0`.

The two independent sweeps used seed bases 12263194 and 19231527,
with 40 and 48 replays respectively. Both variants passed 65,280
and 78,336 input-changing graph checks per arm. Each sweep has
68 groups per layout (17 lengths × two distributions × two
compilers). We took the median of two device ratios per group,
relative to the complete `dynamic` launcher.

| Later count paired with | Picks | Slow groups in each sweep | Lowest graph speedup | Geometric mean over groups |
| --- | ---: | ---: | ---: | ---: |
| Ported scatter | 16 | 25 / 25 | 0.879× / 0.874× | 1.068× / 1.068× |
| Earlier scatter | 16 | 0 / 0 | 1.022× / 1.025× | 1.126× / 1.126× |
| Ported scatter | 9 | 26 / 26 | 0.915× / 0.920× | 1.013× / 1.012× |
| Earlier scatter | 9 | 0 / 0 | 1.001× / 1.002× | 1.036× / 1.034× |

The ported pair reached 1.301× for 16,384 tokens and 16 uniform
picks on the branch compiler in the first sweep. Its short-input
regression also appeared when we restored the earlier count alone.
Retain the earlier scatter for a mixed-length evaluation. Results
close to parity need repeated measurements. Only a fresh model
challenge can establish an end-to-end gain.
