# FlyDSL on AMD Instinct MI355X

Use `--gpu mi355x --language flydsl` for tasks that declare FlyDSL.
KDA stages the [gfx950](../skills/gfx950-hardware/SKILL.md) and
[FlyDSL](../skills/flydsl/SKILL.md) skills, chooses the task's worker and
agent images and uses the [ROCm judge](rocm.md). The controller needs no
FlyDSL, PyTorch, NVML or CUPTI installation. Existing NVIDIA tasks retain
their declared languages and dependencies.

| Example | What the candidate does | Timed baseline |
| --- | --- | --- |
| [residual_pair](../examples/rocm/residual_pair) | Fuse two BF16 additions with intermediate rounding | PyTorch |
| [kimi_k31_reduce](../examples/rocm/kimi_k31_reduce) | Accumulate 16 preweighted BF16 expert outputs of width 3584 in FP32 | Independent Triton implementation |
| [kimi_k31_moe](../examples/rocm/kimi_k31_moe) | Sort routes, run two A16W4 expert projections and reduce the slots on a Kimi-K3.1-Pro TP8 shard | Serving AITER fused MoE with FlyDSL 0.6.0 |
| [kimi_mxfp4](../examples/rocm/kimi_mxfp4) | Decode packed E2M1 values, scatter by inverse index and reduce nine weighted routes | Independent Triton implementation |
| [kimi_moe](../examples/rocm/kimi_moe) | Run routing sort, quantization, two projections, gated SiLU and scatter/reduce | Synchronized FlyDSL implementation exported directly from the pinned commit |
| [kimi_bm16](zty-bm16.md) | Run the small-batch BM16 path with inline quantization and deterministic route reduction | Synchronized FlyDSL with an ordered FP32 sum |
| [zty_fp4_gemm](zty-fp4-gemm.md) | Multiply two dense MXFP4 matrices, four waves per 256 × 256 tile | Pinned four-wave implementation with static M/N and a corrected B1 wait |
| [zty_moe_sort](zty-moe-sort.md) | Group 16 of 896 or 9 of 385 expert picks per token into 32-row tiles | Pinned multiphase sort with a serial scan extension |

The last five tasks target [zigzagcai/zty_FlyDSL on zty_dev_moe](https://github.com/zigzagcai/zty_FlyDSL/tree/c9e477e59005a72915c7d3b779761ee6c25bb489).
The unmasked sort has [fixed and runtime-length implementations](zty-moe-sort.md#runtime-token-counts)
that run unchanged under both the branch compiler and serving FlyDSL 0.6.0.
The runtime version handles 1 to 16384 tokens, including partial 32-token groups.
For the Kimi 16-way path, compare the [reviewed count and scatter stages](zty-moe-sort.md#count-and-scatter-together)
against that same runtime implementation with both uniform and biased routes.
Use `--moe-sort dynamic-combined` to replay both edits.
The dense GEMM includes the branch's 8192³ and 16384³ shapes.
Start from `--fp4-gemm static`. The [reviewed persistent schedule](zty-fp4-gemm.md#reviewed-persistent-schedule)
is an optional replay of a kernel agent experiment.
The MXFP4 scatter, full MoE and BM16 tasks use synthetic inputs with hidden size 7,168, intermediate size 512,
385 experts including one shared expert and nine routes. The scatter and
full MoE tasks use 16,384 tokens. BM16 handles 4, 8, 16, 32, 64 and 128
tokens. The full MoE also supports [five fixed tile configurations](#full-moe-tile-configurations)
from the branch, including BM96 and BM128+64. Kimi-K3.1-Pro has different expert counts, routing
and intermediate dimensions. These numbers describe the branch's kernels
only. Use the actual checkpoint and its own operators to evaluate a model.

The separate `kimi_k31_reduce` task uses the dense BF16 reduction observed
in a TP8 DCP8 prefill trace of [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/c51ef0766d2cef8b78c972f97710245f9866c939).
The routed dimension is 3584 and 16 of 896 experts are selected per token.
The input to this epilogue already incorporates the route weights. Its
two shared experts run on another path. The test recreates the observed
shapes with synthetic data. The [expert shard](#judge-the-kimi-k31-pro-expert-shard)
adds the sort and both projections using the serving ABI. Keep the pinned
zty compiler in its own image.

## Build the pinned worker

Use the same Python ABI and compatible glibc on the build host and worker.
The commands below use Python 3.12, ROCm under `/opt/rocm`, Git, uv, Bash,
the ROCm Clang toolchain, and a **new** build directory. The branch's
LLVM script creates a sibling `llvm-project` checkout and switches it to
`7f77ca0dbda4abbf9af06537b2c475f20ccd6007`. Reserve space for a full
LLVM/MLIR build. Adjust `JOBS` for available RAM.

Run from the KDA root.

```bash
set -euo pipefail
export KDA="$PWD"
export WORK="$(mktemp -d)"
export ZTY="$WORK/zty_FlyDSL"
export JOBS=8
git clone --branch zty_dev_moe https://github.com/zigzagcai/zty_FlyDSL.git "$ZTY"
git -C "$ZTY" checkout --detach c9e477e59005a72915c7d3b779761ee6c25bb489
git -C "$ZTY" submodule update --init --recursive -- thirdparty/dlpack thirdparty/tvm-ffi

(
  uv venv --seed --python 3.12 "$WORK/build-env"
  source "$WORK/build-env/bin/activate"
  export ROCM_PATH=/opt/rocm ROCM_HOME=/opt/rocm HIP_PLATFORM=amd
  export PATH="$ROCM_PATH/llvm/bin:$PATH"
  export CC="$ROCM_PATH/llvm/bin/clang" CXX="$ROCM_PATH/llvm/bin/clang++"
  export LLVM_PACKAGE_INSTALL=0 LLVM_TARGETS_TO_BUILD='X86;AMDGPU'
  export MLIR_PATH="$WORK/llvm-project/build-flydsl"
  python -m pip install 'nanobind>=2.11,<3' 'pybind11>=2.12' numpy \
    'cmake>=3.30,<4' ninja packaging setuptools wheel build \
    'apache-tvm-ffi>=0.1.2' cloudpickle typing_extensions patchelf
  cd "$ZTY"
  bash scripts/build_llvm.sh "-j$JOBS" --no-install
  bash "$KDA/runtimes/build_zty_flydsl.sh" "$ZTY" "$WORK/wheel"
)
(cd "$WORK/wheel" && sha256sum -c SHA256SUMS)
```

If the pinned MLIR build already exists, set `MLIR_PATH` to its absolute
build directory and skip the LLVM step. For an installed MLIR package
without its CMake cache, verify the revision separately. The
[wheel builder](../runtimes/build_zty_flydsl.sh) checks both source
revisions when the LLVM source tree is available. It verifies the two
required submodules, bundles the versioned LLVM 23 APFloat library
required by the MLIR C runner, and records a checksum. The wheel version
is `0.2.2+zty.c9e477e`. The unrelated AITER gitlink in the branch is not
needed. Preserve the wheel and its checksum with your experiment.

The [image layer](../runtimes/Dockerfile.flydsl) verifies the wheel,
installs it into a dedicated directory and tests the import under
`python -I`. Use a new image tag. Recent AITER versions may require a
newer FlyDSL ABI. Keep the model-serving image intact. In particular the
0.2.2 module `flydsl.expr.buffer_ops` is absent in FlyDSL 0.6.0.

```bash
export ROCM_IMAGE=rocm/atom-dev:nightly_202612281448
docker build -f runtimes/Dockerfile.rocm --build-arg BASE_IMAGE="$ROCM_IMAGE" \
  -t kda:rocm .
docker build --network=none -f runtimes/Dockerfile.flydsl \
  -t kda:rocm-flydsl "$WORK/wheel"
```

For a judge-only image based directly on an existing ROCm Python environment,
the second command also accepts `--build-arg BASE_IMAGE="$ROCM_IMAGE"`
and `--build-arg ROCM_VENV=/opt/venv`. In that case pass
`--python /opt/venv/bin/python` to the judge. Agent containers use the
`kda:rocm` base with uv and `/opt/kda/.venv`.

## Run the judge

Obtain a GPU allocation first. Follow the [ROCm admission rules](rocm.md)
and replace the example UUID. Use the Docker daemon on the GPU host.
Only trusted benchmark code belongs in the task directory. Every output
path below must be new.

```bash
uv sync --locked --no-default-groups
export KDA_GPU_BACKEND=rocm
export ROCR_VISIBLE_DEVICES=GPU-0123456789abcdef
export PY="$KDA/.venv/bin/python"
export DEMO="$KDA/examples/rocm"
"$PY" "$DEMO/judge.py" "$WORK/residual" --language flydsl
"$PY" "$DEMO/judge.py" "$WORK/eager" --language flydsl --mode eager
"$PY" "$DEMO/judge.py" "$WORK/k31" --task kimi_k31_reduce

"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/scatter"
"$PY" "$DEMO/judge.py" "$WORK/scatter-score" \
  --task kimi_mxfp4 --solution "$WORK/scatter"

"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/moe" --moe-task "$WORK/kimi_moe"
"$PY" "$DEMO/judge.py" "$WORK/moe-score" --task kimi_moe \
  --zty-checkout "$ZTY" --solution "$WORK/moe"

"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/tuned" --tuned
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/xcd" --xcd
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/skip" --xcd-skip-padding
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/tuned-$mode" --task kimi_moe \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$WORK/tuned"
  "$PY" "$DEMO/judge.py" "$WORK/xcd-$mode" --task kimi_moe \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$WORK/xcd"
  "$PY" "$DEMO/judge.py" "$WORK/skip-$mode" --task kimi_moe \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$WORK/skip"
done
```

Each judge directory includes `report.json`, `ledger.csv`, per-workload
records, the submitted archive and the transport request. To package a
passing submission and rerun the probes with `--hub`, follow the
[local export instructions](huggingface-export.md#local-zty_dev_moe-round-trip).
The full task generated in
`$WORK/kimi_moe` can be staged for agent development. Edit only the
solution copy in `$WORK/moe` and use a new output directory to rescore.
The full judge independently reconstructs the baseline from Git, checks
it against a separate PyTorch implementation once per routing distribution,
and compares the isolated candidate with the baseline at zero tolerance.
The initial candidate and baseline run the same code, so expect a ratio
near 1. A failed correctness check exits nonzero.

`--tuned` exports the full MI355X candidate even without `--moe-task`.
Combining the two options creates a tuned solution and an independent
task with the original synchronized baseline. To inspect the changes,
compare the two exported `kimi_fp4_moe_16384_opt_simplify.py` files
in `$WORK/moe` and `$WORK/tuned`. To repeat the check below, mount
`$WORK/tuned` as the solution.

`--xcd` replays the [five edits](../examples/rocm/zty_xcd_edits.json) from
the ATOM kernel agent on the synchronized baseline. It checks every edit
target and the SHA-256 of the resulting module before writing any files.
`--xcd-skip-padding` replays the [second design](../examples/rocm/zty_xcd_skip_padding_edits.json)
from the same initial package. It schedules GEMM1 tiles on a flat grid,
prefetches sorted row IDs for GEMM2, skips stores for padded rows and
overlaps three scale gathers. Both XCD variants include the GEMM2 retile.
Select a single variant. The judge always builds the synchronized baseline.

`--bm128-storemask` selects the branch's
[pointer-based BM128 implementation](https://github.com/zigzagcai/zty_FlyDSL/blob/c9e477e59005a72915c7d3b779761ee6c25bb489/kimi_fp4_moe_16384_opt_bm128_storemask.py).
It exports `_view_safe` and `_ptr_view_safe` alongside the common helpers,
passes global device pointers to FlyDSL and masks padded GEMM2 stores.
It includes the same GEMM1 synchronization fix as the baseline. The
XCD designs above were developed independently from `opt_simplify`.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/masked" --bm128-storemask \
  --atom-reference "$WORK/masked-cases"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/bm128-reviewed" --bm128-reviewed
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/masked-$mode" --language flydsl --task kimi_moe \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$WORK/masked"
  "$PY" "$DEMO/judge.py" "$WORK/bm128-reviewed-$mode" --language flydsl --task kimi_moe \
    --mode "$mode" --zty-checkout "$ZTY" --solution "$WORK/bm128-reviewed"
done
```

`--bm128-reviewed` rebuilds the synchronized pointer implementation first.
It then applies [19 edits](../examples/rocm/zty_bm128_edits.json) from an
ATOM kernel agent run and checks the SHA-256 of the resulting module.
The first projection assigns tiles across eight XCDs, cycles through
three LDS slots for A and computes the SiLU product before storing the
intermediate. A slot is reused only after the previous iteration's barrier.
The second projection uses 512 persistent workgroups and 128-column tiles.
The route sort uses 128 workgroups and a parallel expert scan.

The [exporter](../examples/rocm/export_zty.py) reads a fixed list of Git
blobs, including the original license, and checks each SHA-256 before
editing the source. It extracts the five constants and
the execution helper required from the sibling mixed AITER implementation.
It does not import the checkout, run the branch's benchmark scripts, choose
GPUs or clear caches. The two-slot GEMM1 adds a workgroup barrier before
the next DMA into an A slot. On two MI355X GPUs the original code differed
from eager results on 32 of 60 graph replays. Draining memory operations
within a wave was insufficient. With the barrier, all 60 replays matched.
The source checkout stays unchanged.

## Compare full MoE in ATOM lowering

Use `--atom-reference` to export a reference package from the same pinned
Git objects as the native judge. This option selects full MoE by default.
For small batches, see the [ordered BM16 example](zty-bm16.md).
The 16,384-token export also accepts `--tuned`, `--xcd`, `--xcd-skip-padding`,
`--bm128-storemask` or `--bm128-reviewed`.
Choose two new, disjoint directories. Only the reference uses rewritten
package-relative imports. This keeps helpers separate when both copies run
in one Python process. The candidate has the same digest as a regular KDA
export. Both directories retain the upstream license.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/atom-solution" --tuned \
  --atom-reference "$WORK/atom-reference"
```

Follow the [ATOM lowering guide](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/README.md)
to prepare a supervised, single-device serving image with this compiler.
From the ATOM checkout, set `FLY_IMAGE` to that image and run the following.
The host Python needs access to ATOM. The GPU image only needs the runtime
dependencies of the exported kernels and PyTorch.

```bash
python3 -m atom.lowering kernel atom/lowering/kda/examples/zty_moe/request.json \
  --out "$WORK/atom-runs" --kda "$KDA" --kda-python "$PY" --language flydsl \
  --cases "$WORK/atom-reference" --solution "$WORK/atom-solution" \
  --image "${FLY_IMAGE:?}"
python3 -m atom.lowering recipe audit_kernel --standalone "$WORK"/atom-runs/*
```

ATOM tests the full synchronized FlyDSL baseline on two seeds with both
the original routing distribution and normalized routed weights. The latter
also uses flat contiguous views of the same E8M0 layout. The native KDA
judge above adds the separate PyTorch comparison. Both workflows check all
BF16 outputs against the synchronized baseline.

To let ATOM design edits to the full package, export a fresh initial
copy without tuning flags. The following command starts a model session
and requires the configured ATOM model service. Append
`--review-edits "$DEMO/zty_xcd_edits.json"` to skip design and independently
score, review and retest the saved candidate. No previous score is reused.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/initial" \
  --atom-reference "$WORK/cases"
python3 -m atom.lowering kernel atom/lowering/kda/examples/zty_moe/request.json \
  --out "$WORK/design" --kda "$KDA" --kda-python "$PY" --language flydsl \
  --cases "$WORK/cases" --initial-solution "$WORK/initial" \
  --image "$FLY_IMAGE" --budget 12
python3 -m atom.lowering recipe audit_kernel --standalone "$WORK"/design/*
```

## Check all rows and graph input changes

Run the [integration probe](../examples/rocm/bench_zty_moe.py) only on a
trusted export. It imports that implementation directly. It uses synthetic
unshuffled weights for a separate PyTorch reference, checks every output row
and 32 graph replays, then changes activations, expert IDs and route weights
in place and replays the same graph. The independent reference allows
cosine similarity ≥ 0.99999 and relative L2 error ≤ 0.003 because FP4
rounding boundaries can change a whole block. Invalid or nonfinite results
fail the check. HIP events time 21 replays separately.

```bash
render=$("$PY" -c 'from kda.harness import rocm; card, = rocm.visible_devices(); print(card.render)')
mkdir "$WORK/probe"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e PYTHONPATH=/kda/src \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" \
  -v "$WORK/moe:/solution:ro" -v "$WORK/probe:/out" \
  --entrypoint /opt/kda/.venv/bin/python kda:rocm-flydsl \
  /demo/bench_zty_moe.py /solution --seed 91002 --balanced --out /out/check.json
```

The [XCD probe](../examples/rocm/bench_zty_xcd.py) checks both trusted
exports in one process. It verifies distinct JIT keys for each modified
kernel, compares outputs bitwise, and checks all rows with the same
PyTorch oracle. It also replays the captured graph on the smallest and
largest possible padded expert populations for these routes. It rejects a
different package digest. Use the isolated judge for other submissions.
Run each index from 0 through 7 on a separately allocated device with a
fresh output and cache directory to reproduce the eight-card results.

```bash
index=0
mkdir "$WORK/check-$index"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e PYTHONPATH=/kda/src \
  -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" \
  -v "$WORK/moe:/baseline:ro" -v "$WORK/xcd:/solution:ro" \
  -v "$WORK/check-$index:/out" --workdir /out \
  --entrypoint /opt/kda/.venv/bin/python kda:rocm-flydsl \
  /demo/bench_zty_xcd.py /baseline /solution --index "$index" --out /out/report.json
```

For a three-way comparison, add the following mount to `docker run`
before `--entrypoint`, and the extra arguments to the probe command
after `/solution`. Use a new output directory for each run.

| Where | Arguments |
| --- | --- |
| Docker | `-v "$WORK/skip:/skip:ro"` |
| Probe | `--skip-padding /skip --seed-base 327631` |

The probe checks the newer candidate on the captured graph and compares
both candidates with the baseline in eager mode. It replaces the shared
expert's weights and scale bytes in both projections, then restores them
without recapturing. With three implementations the probe cycles through
all six permutations twice per timing mode. The report includes each
round of samples, ratios over the synchronized baseline and ratios over
the first XCD candidate. The optional seed base defaults to 95401.

To compare all four implementations, keep the `/skip` mount, add
`-v "$WORK/masked:/masked:ro"` and use
`--skip-padding /skip --bm128-storemask /masked --seed-base 618574`
as the extra probe arguments. Repeat with `--seed-base 1380479` and
fresh output directories. With the pointer implementation present the
probe captures it for the replay checks, verifies the other implementations
in eager mode and reports each control's time divided by the pointer
implementation's time. Each timing mode uses all 24 execution orders once.

To include the reviewed BM128 design, keep all four mounts and add
`-v "$WORK/bm128-reviewed:/reviewed:ro"`. Use
`--skip-padding /skip --bm128-storemask /masked --bm128-reviewed /reviewed --seed-base 918647`.
Repeat with `--seed-base 4218493`. Each timing mode uses all 120 orders.
The captured graph now exercises the reviewed design. The probe requires
its starting point and checks distinct JIT cache keys for the three
modified kernels. `speedup_over_storemask` divides the starting point's
time by the reviewed time. `speedup` uses the synchronized baseline.

## Judge the Kimi-K3.1-Pro expert shard

Use a **separate serving image** for this task. The tested combination
is `rocm/atom-dev:nightly_202612281448`, AITER
`6f76d6716f5d2cd5a73bcf2debcf2218f3995557` and FlyDSL 0.6.0. The
[task contract](../examples/rocm/kimi_k31_moe/TASK.md) covers 8192 tokens
with skewed routing and 16384 tokens with uniform routing, 896 routed
experts, 16 choices per token, latent width 3584 and local intermediate
width 384. Its A16W4 weights are shuffled MXFP4 and the down projection
uses 16 padded E8M0 scale columns. The inputs are synthetic.

From the [ATOM checkout](https://github.com/carlushuang/ATOM-dev/tree/zhcai_atom_lowering_dev1230/atom/lowering/kda),
export the three Python files used by the isolated trial. The default uses
the measured GEMM1 wave hint. Add `--unhinted` for an initial solution
without that hint. Use `--reviewed` to replay the four edits chosen by
the ATOM kernel agent in a separate run. The exporter runs on the CPU. The judge needs an
allocated GPU and Docker. Keep the absolute paths and backend settings
from the single-card example above.

```bash
export SERVING_IMAGE=rocm/atom-dev:nightly_202612281448
python3 atom/lowering/kda/examples/kimi_moe/bench_shard.py export \
  --kda "$KDA" --out "$WORK/k31-shard"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/k31-shard-$mode" --task kimi_k31_moe \
    --solution "$WORK/k31-shard" --mode "$mode" \
    --image "$SERVING_IMAGE" --python /opt/venv/bin/python
done
```

The judge reconstructs the FP4 views in each process and compares
the full BF16 output at zero tolerance. It disables unrelated AITER
warm-up jobs. The candidate builds extensions in a private JIT cache.
With an editable AITER install the worker reads its declared build
resources and exposes the `csrc` namespace inside Landlock. It cannot
list the parent checkout through this grant. The experiment excludes
the two shared experts, attention, collective communication and serving.
See the [real checkpoint measurements](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md)
for those costs.

To compare a shard with [stable bitmask sorting](zty-moe-sort.md),
export the three-launch sort and pass it to the same ATOM exporter.
The resulting five Python files use the serving ABI. The export binds
the upstream license and all module hashes. This path requires distinct
expert IDs within each token and a full, unmasked token batch.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/k31-sort" --moe-sort bitmask
python3 atom/lowering/kda/examples/kimi_moe/bench_shard.py export \
  --kda "$KDA" --zty-sort "$WORK/k31-sort" --out "$WORK/k31-bitmask"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/k31-bitmask-$mode" --task kimi_k31_moe \
    --solution "$WORK/k31-bitmask" --mode "$mode" \
    --image "$SERVING_IMAGE" --python /opt/venv/bin/python
done
```

The submission digest was
`c2363ab1a53448b707861f1a7ae3eb2267b5226744cf6f847932941341a51b2a`.
Using KDA `4b15bd1` on one MI355X, graph replay measured 1.057× at
8192 tokens and 1.042× at 16384 tokens over AITER. Eager execution
measured 1.061× and 1.057× respectively. The ATOM adapter's independent
rerun measured 1.076× and 1.045×. These numbers include changes to the
first projection and the reduction. The [three-way probe](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md)
isolates the smaller change from sorting alone.

The ATOM kernel agent also tested eight changes to the five-file
submission. Its fourth design changed the down projection from 256
to 512 output columns per tile and enabled XCD swizzling. The sort,
up projection and reduction stayed the same. To export the reviewed
submission, use [the ATOM exporter at e7e3e1e3](https://github.com/carlushuang/ATOM-dev/blob/e7e3e1e385d634e89c91920006d454d520214821/atom/lowering/kda/examples/kimi_moe/bench_shard.py)
or a compatible revision in the ATOM checkout above.

```bash
python3 atom/lowering/kda/examples/kimi_moe/bench_shard.py export \
  --kda "$KDA" --zty-sort "$WORK/k31-sort" --wide --out "$WORK/k31-wide"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/k31-wide-$mode" --task kimi_k31_moe \
    --solution "$WORK/k31-wide" --mode "$mode" \
    --image "$SERVING_IMAGE" --python /opt/venv/bin/python
done
```

Both native timing modes, the ATOM adapter and an independent replay of
the two edits produced submission digest
`ba105d9fa94c0730c17fe300103bc9f9f8b08fd97aae933245e0d55047750d40`.
KDA `be6b21d` measured the following times on one MI355X. Both sizes
passed the zero-tolerance checks, including graph input changes.

| HIP timing | Tokens | AITER ms | 512-column shard ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Graph | 8192 | 1.5835 | 1.4217 | 1.114× |
| Graph | 16384 | 3.0786 | 2.7675 | 1.112× |
| Eager | 8192 | 1.5319 | 1.3537 | 1.132× |
| Eager | 16384 | 3.0147 | 2.7337 | 1.103× |

Two independent eight-card runs also compared the two column widths
directly on the same card. At 16384 tokens the median graph speedup
over the 256-column bitmask shard was 1.0590× and 1.0584×. Each
implementation matched AITER bit for bit on all 384 changed-input
replays across both lengths. The [ATOM instructions](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md#重放-agent-选出的-512-列下投影)
include the exact edits, seeds and checkpoint procedure. These timings
cover the routed experts on one rank.

### Score partial tiles in the expert shard

The optional `--runtime-lengths` suite in `judge.py` exercises 11 full
batches of 2049 to 16384 tokens. It includes the boundaries of the three
sort capacities used by the serving experiment, with just one valid token
in the last tile at 2049, 4097 and 8193. It keeps the original 8192 and
16384 cases, zero tolerances and graph input refresh checks. The judge
selects the suite before snapshotting the trusted task. The default still
scores the two fixed lengths.

Use the ATOM checkout with the [runtime-length exporter](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/examples/kimi_moe/bench_shard.py)
and the environment above. Keep the two exports in separate directories.

```bash
"$PY" "$DEMO/export_zty.py" "$ZTY" "$WORK/k31-runtime-sort" --moe-sort dynamic
python3 atom/lowering/kda/examples/kimi_moe/bench_shard.py export \
  --kda "$KDA" --zty-sort "$WORK/k31-runtime-sort" --dynamic --wide \
  --out "$WORK/k31-runtime"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/k31-runtime-$mode" --task kimi_k31_moe \
    --runtime-lengths --solution "$WORK/k31-runtime" --mode "$mode" \
    --image "$SERVING_IMAGE" --python /opt/venv/bin/python
done
```

To give the ATOM kernel agent two non-aligned design cases, assemble
the AITER reference from the same task. The 16291-token focus input
uses uniform routing and the 2049-token guard uses skewed routing. Pass
the directory to `--cases`, and use the ATOM request
`atom/lowering/kda/examples/kimi_moe/shard/dynamic.json`. Use
`--solution` for a single evaluation or `--initial-solution` to let the
agent modify the submitted files.

```bash
mkdir "$WORK/k31-runtime-cases"
cp "$DEMO/kimi_k31_moe/atom_dynamic.py" "$WORK/k31-runtime-cases/kernel.py"
cp "$DEMO/kimi_k31_moe/baseline.py" "$KDA/LICENSE" "$WORK/k31-runtime-cases/"
```

On one MI355X with KDA `d94da19` and ATOM `ee0737fa`, both drivers
scored the same five-file submission, digest
`27a0b77d50637383ee1f53369ec60469f71a8f88aa397b729925820561fdacc3`.
KDA passed all 11 shapes in each mode. The geometric mean over AITER
was 1.0944× for HIP graph replay (range 1.0795–1.1102×) and 1.1257× for
eager execution (range 1.0919–1.1406×). The ATOM driver used two seeds
and alternated the timing order. It measured 1.0948× and 1.1026× on the
focus and guard inputs. A separate replay measured 1.0980× and 1.0910×.
The [eight-card sweep](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md#在运行时传入预填充长度)
also changes activations and routes in each captured graph.

### Include the merged projection

The Kimi TP8 front can merge the shared gate/up, router and latent
projections below 4096 tokens. In that case the 3584 latent columns
start at column 2432 of each 6016-column BF16 row. Transferring only
the slice can hide packing costs because cloning it makes the rows
contiguous. The optional `--merged-front` suite transfers the complete
matrix. It includes the same 11 lengths as `--runtime-lengths`, with
workload IDs `front-t2049` through `front-t16384`. The reference passes
a view into AITER. The FlyDSL submission packs it inside the measured
function. At 4096 tokens and above, both receive packed latent rows.

Use the runtime sorter from the previous section. The ATOM exporter
needs the corresponding `--merged-front` switch. A submission that
assumes 3584 columns at every length cannot serve this input contract.

```bash
python3 atom/lowering/kda/examples/kimi_moe/bench_shard.py export \
  --kda "$KDA" --zty-sort "$WORK/k31-runtime-sort" --dynamic --wide \
  --merged-front --out "$WORK/k31-front"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$WORK/k31-front-$mode" --task kimi_k31_moe \
    --merged-front --solution "$WORK/k31-front" --mode "$mode" \
    --image "$SERVING_IMAGE" --python /opt/venv/bin/python
done
```

The [ATOM reference](../examples/rocm/kimi_k31_moe/atom_front.py)
checks the last merged and first split shapes, 4095 and 4096. Use it
as `kernel.py` with `baseline.py`, `front.py` and the KDA license in the
cases directory. The corresponding ATOM request is
`atom/lowering/kda/examples/kimi_moe/shard/front.json`. Inputs are
synthetic. The first 2432 columns are finite sentinels. These timings
include packing when required and exclude the preceding projection.

With KDA `cbbb5be` and ATOM `40c57508` the six-file submission was
`ab501eb8696ae3a7930b562ffa3409dbdede7819fc1766ccf5464353bbfa9a93`.
On one MI355X it passed all 11 lengths in each KDA mode, including the
independent eager worker. The geometric mean over AITER was 1.0795× for
HIP graph replay (1.0507–1.0947×) and 1.1325× for eager execution
(1.1159–1.1625×). ATOM measured 1.1087× and 1.1077× at 4095 and
4096 tokens, respectively. The independent rerun measured 1.1178× and
1.1132×. The [model verification](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md#在真实权重上验证-zty-路径)
also checks the merged view against the installed AITER implementation
with the actual TP8 weights.

## Check the Kimi-K3.1-Pro reduction against AITER

The [reduction probe](../examples/rocm/bench_k31_reduce.py) checks the
[FlyDSL kernel](../examples/rocm/kimi_k31_solution/kernel.py) and Triton
baseline against 16 sequential PyTorch FP32 additions and a single BF16
conversion. It verifies eager outputs and replays a graph twice after
changing the input, including cancellation and signed zero. The optional
`--aiter` uses the serving image's `_run_moe_reduction` with no mask,
dropped routes or extra weights. This is an internal AITER API tested
at `6f76d6716f5d2cd5a73bcf2debcf2218f3995557` with FlyDSL 0.6.0.

The kernel accepts `run(x)` or `run(x, out=y)`. The latter requires a
separate contiguous, 16-byte aligned BF16 buffer of shape `[tokens, 3584]`
on the same device. The probe changes both pointers and the HIP stream
after compilation, verifies the caller's buffer and checks that an input
alias and a truncated output are rejected. It also records eager latency
in groups of twelve calls so repeated host dispatch costs remain visible.

Use the same assigned MI355X and `render` variable as above. To test the
pinned 0.2.2 worker, replace `/opt/venv/bin/python` with
`/opt/kda/.venv/bin/python`, set the image to `kda:rocm-flydsl`, omit
`--aiter` and choose a fresh output directory.

```bash
mkdir "$WORK/reduce"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e PYTHONPATH=/kda/src \
  -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache -e AITER_JIT_DIR=/out/aiter \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" -v "$WORK/reduce:/out" \
  --entrypoint /opt/venv/bin/python "$ROCM_IMAGE" \
  /demo/bench_k31_reduce.py --seed 730324 --aiter --out /out/check.json
```

## Stage a development cell

Use a [configured agent account](getting-started.md) and the standard host
environment. The launcher selects `kda:rocm-flydsl` and
`kda:rocm-flydsl-agent` from the task. The broker and dedicated backends
support local MI355X workers. For a custom task, declare `flydsl` in
`languages`, set `[runtime].flydsl` and optionally override
`[runtime.agent_images].flydsl`. Port CUDA-only baselines before adding
a language to a task.

```bash
uv sync --locked --python 3.13 --no-group cuda
docker build -f runtimes/Dockerfile --build-arg BASE_IMAGE="$ROCM_IMAGE" \
  --build-arg GPU_TOOLCHAIN=kda:rocm-flydsl -t kda:rocm-flydsl-agent .
run=$(mktemp -d "$WORK/cells.XXXXXX")
.venv/bin/python launcher/stage_cells.py "$run" s1 "$WORK/kimi_moe" \
  --gpu mi355x --language flydsl --hours 1
cell=$(realpath "$run"/*/*/*/s1)
bash launcher/cellctl.sh start "$cell"
# After the experiment
bash launcher/cellctl.sh stop "$cell"
```

The staged baseline is a bundle. Preserve helper modules and license
when adapting it. KDA keeps FlyDSL build caches out of submissions and
assigns the isolated candidate private cache and dump directories.
For a smoke test before starting an agent, open a fresh development
container with the staged workspace mounted at `/workspace`, the boot
files staged in `/workspace/.boot` and one assigned GPU. Run these commands
as the agent user from `/workspace/repo` with an empty solution directory.

```bash
bash /workspace/.boot/agent-entry.sh --check-runtime
uv run --no-sync python -c 'import flydsl, torch; print(flydsl.__file__, torch.version.hip); assert torch.cuda.device_count() == 1'
mkdir -p solution
cp -R dataset/task/baseline/. solution/
bash scripts/bench_kernel.sh solution/kernel.py --fast
```

## Measured examples

Single MI355X, PyTorch HIP 7.18.26481, driver 6.16.13 and the pinned
0.2.2 compiler. These measurements used the judge-only image variant
above. Each row uses three warmups and three trials, with 20 iterations
for the residual and ten for both MoE tasks. Times are in microseconds.

| Graph workload | Baseline | Candidate | Ratio |
| --- | ---: | ---: | ---: |
| BF16 residual, 16 × 7168 | 9.990 | 8.640 | 1.156× |
| BF16 residual, 4096 × 7168 | 77.711 | 68.741 | 1.130× |
| Scatter, no padding | 482.856 | 141.081 | 3.423× |
| Scatter, 48,895 padding rows | 486.226 | 143.682 | 3.384× |
| Full MoE, routed | 1907.623 | 1911.964 | 0.998× |
| Full MoE, normalized | 1904.904 | 1911.424 | 0.997× |

The scatter geometric mean was 3.403×. Both residual shapes also passed
eager evaluation. Omitting an addition and returning zeros for the full
MoE were both rejected. Across 16 synthetic seeds on eight MI355X cards
(100–107 and 91001–91008), 512 of 512 full-MoE replays matched eager.
The second group also passed eight changed-input replays. Its median of
per-card medians was 1.882 ms, ranging from 1.870 to 1.921 ms. Across
all 24 PyTorch comparisons the lowest cosine similarity was 0.99999964,
the highest relative L2 error was 0.00084832 and the largest absolute
difference was 1.0078125. The PyTorch result was not bitwise identical.

We also staged the full task with both Docker and dedicated backends.
The non-root agent image passed both development workloads on one GPU.
In the standard uv worker the full task scored 1.004× against the same
implementation, the judge rejected the all-zero candidate, scatter
scored 3.398× and the residual scored 1.133×.

### Tuned zty_dev_moe down projection

The `--tuned` candidate halves the second projection's N tile from
256 to 128 and its C-shuffle lane count from 32 to 16. It doubles the
persistent grid from 256 to 512 workgroups and gives the specialization
a distinct JIT name. It retains the 128/128 AGPR split, GEMM1 barrier,
quantization and route order. This configuration is specific to the
385-expert task. In a sweep of eight MI355X cards with seeds 92031–92038,
the median GEMM2 graph time went from 0.875 to 0.709 ms. A second sweep
with seeds 93030–93037 also favored this configuration for full MoE.

The standard KDA judge on one MI355X measured the complete pipeline in
milliseconds. Both workloads passed the exact comparison in both modes.

| HIP timing | Routing | Baseline | Tuned | Speedup |
| --- | --- | ---: | ---: | ---: |
| Graph | Original | 1.9173 | 1.7616 | 1.088× |
| Graph | Normalized | 1.9171 | 1.7703 | 1.083× |
| Eager | Original | 1.9118 | 1.7457 | 1.095× |
| Eager | Normalized | 1.9066 | 1.7414 | 1.095× |

In a separate eight-card run, each card used both routing distributions
on different seeds (94041–94048 and 94049–94056 respectively). All 512
graph replays and 16 replays with changed activations, IDs and weights
matched the corresponding synchronized eager baseline bit for bit. Across
32 full PyTorch checks the lowest cosine similarity was 0.99999963
and relative L2 error stayed below 0.000861.

For each card and distribution, we alternated implementation order for
eight rounds, with four warmups and 21 HIP event samples per measurement.
We took the median of round medians for each implementation, then the
median of the 16 paired ratios. Graph replay sped up by 1.088× (range
1.076–1.091×) and eager by 1.091× (range 1.078–1.097×). These are
synthetic full-MoE measurements. They exclude attention, communication
and serving overhead.

The [ATOM adapter](https://github.com/carlushuang/ATOM-dev/commit/80365d2e30deb487a1ce41599fa8f3a73f6ce313)
with KDA `54f503c` verified the same eight-file tuned submission on one
MI355X. The first container scored it after a reference preflight. A fresh
container reran the comparison. Each row uses the median of 12 paired HIP
graph ratios over two seeds, with eight invocations per replay. Both runs
passed bitwise checks and offline verification.

| Measurement | Original routing | Normalized routing and flat scales |
| --- | ---: | ---: |
| KDA evaluation in ATOM | 1.087× | 1.099× |
| Independent ATOM rerun | 1.078× | 1.094× |

### Full zty_dev_moe candidate from the ATOM kernel agent

The agent started from eight synchronized, untuned Python files. In
GEMM1 it grouped the four N tiles of each M block into contiguous tile
ranges per XCD. The 1534 × 4 launch supplies 767 slots to each of eight
XCDs. Both the per-XCD slot index and the logical tile index are guarded.
The candidate also retiled GEMM2 and limited zero stores in the scale
sort to unused chunks. It preserved the LDS barrier.

The initial design session hit its output limit after submitting the
candidate. A new ATOM session replayed its edits, scored them again,
obtained independent model approval and verified the fresh container
rerun. The rerun measured 1.122× for original routing and 1.134× for
normalized routing. The native KDA judge then measured the identical
submission in milliseconds on one MI355X with FlyDSL `0.2.2+zty.c9e477e`.
All four comparisons passed at zero tolerance.

| HIP timing | Routing | Synchronized baseline | `--xcd` | Speedup |
| --- | --- | ---: | ---: | ---: |
| Graph | Original | 1.9218 | 1.7229 | 1.115× |
| Graph | Normalized | 1.9290 | 1.7180 | 1.123× |
| Eager | Original | 1.9270 | 1.7033 | 1.131× |
| Eager | Normalized | 1.9193 | 1.6804 | 1.142× |

On eight MI355X GPUs the XCD probe used seeds 95401–95416, one per
device and routing distribution. Each side ran eight alternating trials
of 21 HIP event samples. The median of the 16 per-case ratios was
**1.132× in graph mode** (range 1.108–1.146×) and **1.139× in eager
mode** (1.119–1.153×). The probe checked distinct JIT cache keys for all
three modified kernels. All 512 repeated replays, 16 changed-input
replays, 128 replays at 1152 and 1533 sorted blocks, and 32 restorations
matched the synchronized FlyDSL implementation bitwise. The 64 full
PyTorch comparisons covered 1,048,576 rows. The minimum cosine similarity
was 0.99999953 and maximum relative L2 error was 0.000968 or less.
These are measurements of one fixed MoE pipeline with synthetic inputs.

### Second full MoE design with masked GEMM2 stores

In a new design run the agent started from the same synchronized code.
All eight submissions passed both ATOM layouts. Submission seven won,
passed independent review and achieved 1.133× and 1.136× in a fresh
container on the original and normalized distributions. Its 15 edits
change only `kimi_fp4_moe_16384_opt_simplify.py`. Masking applies to
the internal GEMM2 output. Padded rows have no consumer in the final
scatter. Compare the full BF16 output on all 16,384 tokens.

On a separate MI355X, the native judge accepted the exported package at
zero tolerance on both distributions. The geometric mean speedups over
the synchronized baseline were 1.123× for graph replay and 1.145× for
eager execution. The first XCD package measured 1.122× and 1.138× in
separate judge runs.

The three-way check used eight MI355X GPUs and two routing distributions
per device. Each entry below is the median of 16 same-device ratios.
Every implementation had 12 rounds of 21 HIP event samples after four
warmups. The development probe and the published probe used independent
seeds.

| Seeds | Mode | Over synchronized | Over `--xcd` | Faster than `--xcd` |
| --- | --- | ---: | ---: | ---: |
| 238341–238356 | Graph | 1.138× | 1.0074× | 16/16 |
| 238341–238356 | Eager | 1.152× | 1.0073× | 16/16 |
| 327631–327646 | Graph | 1.140× | 1.0084× | 16/16 |
| 327631–327646 | Eager | 1.150× | 1.0088× | 15/16 |

Across both runs the 128 PyTorch comparisons checked 2,097,152 token
rows. The minimum cosine similarity was 0.99999976 or higher, and maximum
relative L2 error was below 0.000684. All changed-input and restored
graph outputs matched the synchronized baseline bitwise. In the one
slower eager case the ratio over `--xcd` was 0.9993×. These incremental
differences are small. Retest on your own workload before selecting a
variant.

### Pointer-based BM128 with masked stores

On eight MI355X GPUs, two seed ranges and two routing distributions
produced 32 comparisons per mode. Each implementation used 24 rounds
of 21 HIP event samples after four warmups. The table gives medians of
per-case times and medians of per-case ratios over the synchronized
`opt_simplify` baseline. Each case used a single device and process.

| Full MoE, 16,384 tokens | Graph, ms | Graph speedup | Eager, ms | Eager speedup |
| --- | ---: | ---: | ---: | ---: |
| Synchronized baseline | 1.8924 | 1.000× | 1.8808 | 1.000× |
| `--bm128-storemask` | 1.9549 | 0.969× | 1.9419 | 0.968× |
| `--xcd` | 1.6782 | 1.129× | 1.6558 | 1.138× |
| `--xcd-skip-padding` | 1.6629 | 1.140× | 1.6389 | 1.147× |

All 128 PyTorch checks covered 2,097,152 rows in total, including changed
inputs and both extreme route counts (1,152 and 1,533 blocks). The
minimum cosine similarity exceeded 0.99999960 and the maximum relative
L2 error was below 0.000893. Changed and restored inputs, expert weights
and scale bytes all matched the synchronized implementation bitwise.
The pointer export was slower in every timed case. Its solution digest is
`077e224652557c0e0a8249a58f9d3d7dfd1fac29e1f7f77550b8c585cad1b080`.
These results apply to the branch's 385-expert problem.

### Reviewed BM128 from the ATOM kernel agent

ATOM provided the pointer export as the initial solution and the
synchronized `opt_simplify` export as the baseline. All eight submissions
passed the two ATOM cases. The seventh was selected. Replaying its edits
in a separate review and rebuilding with `--bm128-reviewed` both produced
`f8e6251d6867fbf6c27466d309def7bf7b9bda65f8b01ed7e3d4490fc0227ea4`.
In the independent native KDA judge, the geometric mean speedup over
the synchronized baseline across the two routing distributions was
1.1155× on HIP graph replay and 1.1202× in eager mode.

We repeated the five-way comparison on eight MI355X GPUs using seeds
918647–918662 and 4218493–4218508. Each of the 32 cases used 120 rounds
per mode and implementation, four warmups and 21 timed samples per round.
Each time is the median of per-case times. Each speedup is the median of
the 32 within-case baseline-to-candidate ratios.

| Full MoE, 16,384 tokens | Graph, ms | Graph speedup | Eager, ms | Eager speedup |
| --- | ---: | ---: | ---: | ---: |
| Synchronized baseline | 1.8894 | 1.000× | 1.8774 | 1.000× |
| `--bm128-storemask` | 1.9524 | 0.968× | 1.9408 | 0.968× |
| `--bm128-reviewed` | 1.6866 | 1.120× | 1.6673 | 1.125× |
| `--xcd` | 1.6785 | 1.127× | 1.6531 | 1.136× |
| `--xcd-skip-padding` | 1.6626 | 1.137× | 1.6406 | 1.145× |

The reviewed design beat its pointer starting point in all 32 cases
with median ratios of 1.1573× on graph replay and 1.1637× in eager mode.
`--xcd-skip-padding` was faster in every case in both modes.
The 128 PyTorch comparisons covered 2,097,152 rows, with minimum cosine
similarity above 0.99999963 and maximum relative L2 error below 0.000851.
Inputs, expert weights and scales were changed and restored during replay.
The reviewed outputs matched the synchronized baseline bitwise, including
at 1,152 and 1,533 blocks. These are synthetic 385-expert results. Use
the separate 896-expert task below for the Kimi-K3.1-Pro layout.

### Full MoE tile configurations

`--moe-tiles` selects a pointer-based implementation from the pinned
`zty_dev_moe` checkout. Each export contains the requested module, its
dependencies, the original license and the same GEMM1 barrier before
reusing LDS. The independent task and ATOM reference always use the
synchronized `opt_simplify` implementation. The source paths and their
expected digests are in [export_zty.py](../examples/rocm/export_zty.py).

| `--moe-tiles` | Rows per expert block | GEMM1 / GEMM2 columns | Source file after `kimi_fp4_moe_16384_` |
| --- | ---: | ---: | --- |
| `bm128` | 128 | 256 / 256 | `opt.py` |
| `bm128-bn512` | 128 | 256 / 512 | `opt_bm128_bn512.py` |
| `bm128-bn512-all` | 128 | 512 / 512 | `opt_bm128_bn512_all.py` |
| `bm96` | 96 | 512 / 512 | `opt_bm96.py` |
| `bm128p64` | 192 | 256 / 256 | `opt_bm128p64.py` |

BM96 failed the initial bitwise comparison. Each of its two GEMM2 LDS
scale slots holds three 32-row groups. The original four-wave copy let
wave 3 in slot 0 write into slot 1 and wave 3 in slot 1 write beyond the
allocation. The export predicates the copy on `wave_id < tile_m // 32`,
keeps all four waves at the workgroup barrier and gives the corrected
kernel a distinct name. The source checkout stays unchanged.

To score a single configuration with the native judge, use a new directory
and the allocated GPU and toolchain from the [judge example](#run-the-judge).

```bash
tile=bm96
dir="$WORK/tile-$tile"
"$PY" "$DEMO/export_zty.py" "$ZTY" "$dir/solution" --moe-tiles "$tile" \
  --task "$dir/kimi_moe"
for mode in cuda_graph eager; do
  "$PY" "$DEMO/judge.py" "$dir/$mode" --task kimi_moe --zty-checkout "$ZTY" \
    --solution "$dir/solution" --mode "$mode" --language flydsl
done
```

The judge reconstructs the task independently. For the in-process
[graph checks](#check-all-rows-and-graph-input-changes), mount
`"$dir/kimi_moe/baseline"` at `/baseline` and `"$dir/solution"` at
`/solution`, both read-only. Use a fresh compiler cache for each pair.
Run the probe in the pinned worker with the following arguments.

```bash
index=0
python /demo/bench_zty_xcd.py /baseline /solution --moe-tiles "$tile" \
  --index "$index" --seed-base 5943001 --out /out/check.json
```

Each of eight MI355X GPUs ran all five configurations in a rotating
order with two route distributions per configuration. Indices 0–7 gave
seeds 5943001–5943016. Each implementation ran eight rounds per mode,
four warmups and 21 timed samples per round. The table gives the median
of the eight within-case baseline/candidate time ratios for each
distribution. The first number uses the normal routed weights and the
second uses normalized routed weights.

| Tile | Graph speedup | Eager speedup |
| --- | ---: | ---: |
| `bm128` | 0.9996 / 0.9989 | 0.9998 / 1.0006 |
| `bm128-bn512` | 0.9652 / 0.9637 | 0.9629 / 0.9647 |
| `bm128-bn512-all` | 0.8972 / 0.8951 | 0.8901 / 0.8899 |
| `bm96` | 0.9997 / 1.0027 | 0.9932 / 0.9983 |
| `bm128p64` | 0.9658 / 0.9669 | 0.9650 / 0.9659 |

All 80 cases matched the baseline bitwise, including 3,600 checked graph
replays. The tests changed and restored inputs, expert weights and
scales, and covered both concentrated routes and maximum padding.
The observed block counts were 1,539 and 1,916 for BM96, 1,152 and 1,533
for BM128, and 774 and 1,150 for BM128+64. Across 320 full PyTorch
comparisons, minimum cosine similarity exceeded 0.99999970 and maximum
relative L2 error was below 0.000774. These are optional experiments.
None consistently beat the synchronized baseline across modes.

On a separate MI355X, the ATOM adapter and native judge scored the
same five exports with `0.2.2+zty.c9e477e` and HIP 7.18.26481. The
`artifact_digest` for each package matched across the adapter, its
independent rerun and both native modes. All five passed correctness.
None passed ATOM's microbenchmark speed gate. The native ratios below
are geometric means over `routed` and `balanced`. The ATOM columns
give the focus and guard paired speedups for each run.

| Export | ATOM judge | Independent rerun | Native graph | Native eager |
| --- | ---: | ---: | ---: | ---: |
| `bm96` | 0.993 / 0.993 | 0.985 / 0.997 | 0.991 | 0.987 |
| `bm128` | 0.997 / 1.004 | 1.002 / 1.002 | 1.004 | 0.994 |
| `bm128-bn512` | 0.959 / 0.963 | 0.961 / 0.969 | 0.966 | 0.956 |
| `bm128-bn512-all` | 0.885 / 0.889 | 0.887 / 0.891 | 0.897 | 0.887 |
| `bm128p64` | 0.954 / 0.957 | 0.955 / 0.956 | 0.963 | 0.960 |

The [ATOM native sorter check](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/examples/zty_moe/check_sort.py)
also tests the three embedded device functions. Local atomic increments
can assign different positions within one expert's workgroup segment.
Verify the inverse permutation, the per-workgroup offsets, the actual
and padded counts, every weight and the unused tail. Use 128 workgroups
for `--bm128-reviewed` and 16 for the five exports above. This check
leaves the bitwise final-output comparison unchanged.

### Kimi-K3.1-Pro A16W4 routed shard

One MI355X ran the native KDA judge and the ATOM adapter on a single
three-file submission, without loading model weights. The first
projection sets `waves_per_eu=3`. AITER provides the sort, both
projections and SiTUv2. The custom FlyDSL reduction reads the 16
preweighted BF16 slots in order and accumulates in FP32. The native
results below are in milliseconds. Both workloads passed at zero tolerance.

| HIP timing | Tokens | AITER | Candidate | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Graph | 8192 | 1.6017 | 1.5156 | 1.057× |
| Graph | 16384 | 3.1199 | 2.9819 | 1.046× |
| Eager | 8192 | 1.5714 | 1.4676 | 1.071× |
| Eager | 16384 | 3.0698 | 2.8999 | 1.059× |

The ATOM adapter independently measured 1.065× and 1.051× for 8192
and 16384 tokens, then 1.063× and 1.046× in its fresh container.
Its complete BF16 outputs were bitwise identical to the AITER reference.
The same code was also exercised through the
[checkpoint experiments](https://github.com/carlushuang/ATOM-dev/blob/zhcai_atom_lowering_dev1230/atom/lowering/kda/KIMI_K31.md).

In a separate trial the agent edited the unhinted package and selected
submission eight. The reviewed code grouped seven waves per token into
a 448-thread workgroup, changed the first projection K tile to 256,
set two waves per execution unit for both projections and enabled XCD
swizzling for the second projection. On a fresh ATOM rerun the 8192
and 16384 token ratios over AITER were 1.038× and 1.029×. After adding
graph rebind checks for packed weights, scales and expert IDs, we ran
both candidates again with the same native judge. Both passed at zero
tolerance. The table shows geometric means over the two lengths.

| Shard | Graph | Eager |
| --- | ---: | ---: |
| Default, GEMM1 wave hint 3 | 1.054× | 1.051× |
| Agent design, `--reviewed` | 1.032× | 1.033× |

The default version was faster in these tests. The reviewed variant is
available for replication. The serving trials used the default projection
parameters from the first row when selecting the projection optimization.

### Kimi-K3.1-Pro reduction

The separate Kimi-K3.1-Pro reduction passed the standard judge in both
graph and eager mode. The geometric means against Triton were 1.206×
and 1.185×, respectively. A candidate rounding after each addition was
rejected. In two independent runs we used four MI355X cards per compiler
version, with AITER on the four 0.6.0 cards. All 480 output comparisons
per run were bitwise identical to the PyTorch reference. Each run used
eight sizes per card. The first used development code with seeds
720321–720328, the second used the published probe with seeds 730320–730327.

| Prefill tokens | FlyDSL | Second run, µs | Speedup over Triton, runs 1 / 2 | Speedup over AITER, runs 1 / 2 |
| ---: | --- | ---: | ---: | ---: |
| 8192 | 0.2.2 | 181.322 | 1.203× / 1.196× | — |
| 16384 | 0.2.2 | 361.124 | 1.055× / 1.073× | — |
| 8192 | 0.6.0 | 178.212 | 1.203× / 1.200× | 1.211× / 1.214× |
| 16384 | 0.6.0 | 359.204 | 1.041× / 1.069× | 1.054× / 1.078× |

The probe uses five rounds of 12 timed replays per implementation, each
with three warmups. Order rotates between rounds. Times and ratios are
medians across cards after calculating each card's median time and ratio.
These isolated measurements exclude both GEMMs and communication.

### Cached FlyDSL dispatch

In a third run at [c25462d](https://github.com/zigzagcai/kda/commit/c25462d084b3ecafee7f34b2c3bec973239fd539)
the reduction reused the compiled specialization on each thread. Both
FlyDSL versions execute once when `flyc.compile` receives live buffers.
Reusing the returned callable avoids resolving the specialization again.
Only the generated code is reused. Every call receives the current
arguments and stream. Warm up each shape before capturing it.

All 544 comparisons passed across eight MI355X GPUs, including the
64 added checks with preallocated outputs. Seeds 740320–740323 used
0.2.2 and 740324–740327 used 0.6.0. The independent KDA judge measured
1.201× (graph) and 1.217× (eager) against Triton on the pinned worker.
It rejected rounding the accumulator to BF16 after each addition.

| Tokens | FlyDSL | Graph, µs | Eager, µs | Over Triton, graph / eager | Over AITER, graph / eager |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8192 | 0.2.2 | 181.771 | 161.221 | 1.240× / 1.101× | — |
| 16384 | 0.2.2 | 361.103 | 307.976 | 1.089× / 1.083× | — |
| 8192 | 0.6.0 | 176.401 | 157.066 | 1.231× / 1.070× | 1.243× / 1.089× |
| 16384 | 0.6.0 | 358.183 | 307.896 | 1.079× / 1.081× | 1.088× / 1.105× |

Graph measurements use the HIP timer described above. Eager measurements
record a single event interval around twelve calls after one warmup. Compare
implementations within a column since the timing procedures differ.

### Cache modifiers on the Kimi-K3.1-Pro reduction

An ATOM lowering KDA run targeted the `launch_reduce_routes` launcher from
a real TP8 prefill trace. The candidate changed the cache modifier of the
128-bit buffer loads from 2 to 3 and of the stores from 0 to 3. The
sequential FP32 additions, BF16 rounding, block size and grid stayed fixed.
In the isolated evaluator the 16,384-token median fell from 328.326 to
297.615 µs (1.104×). The 8,192-token guard fell from 163.942 to 149.471 µs
(1.096×). Both input seeds and both execution orders improved.

An independent eight-GPU repeat of the third run with the same seeds,
shapes and compiler split passed all 544 bitwise checks. The standard
0.2.2 KDA judge measured 1.298× in graph mode and 1.289× in eager mode
over Triton. It rejected the deliberately misrounded candidate.

| Tokens | FlyDSL | Graph, µs | Eager, µs | Over Triton, graph / eager | Over AITER, graph / eager |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8192 | 0.2.2 | 164.062 | 154.583 | 1.338× / 1.088× | — |
| 16384 | 0.2.2 | 314.893 | 303.816 | 1.230× / 1.098× | — |
| 8192 | 0.6.0 | 163.931 | 156.483 | 1.348× / 1.096× | 1.360× / 1.116× |
| 16384 | 0.6.0 | 311.323 | 302.775 | 1.239× / 1.103× | 1.251× / 1.121× |

For a separate synthetic TP8 routed-expert shard including both A16W4
projections, the graph ratios over AITER were 1.017× and 1.016× at 8192
and 16384 tokens. The eager ratios were 1.020× and 1.008×. These tests
exclude model communication, attention and request scheduling. They
measure different amounts of work from both the 385-expert task and
end-to-end generation.

### Reproducibility

The reduction source SHA-256 for the third run was
`1bdca435c2e993f6430c67be7ec4e508c18275b28edc493167ea3aee6e0be3c6`.
The tuned reduction SHA-256 is
`51aac417c4a2d3f043dc497fc8fe93dea7693539da6fe0c27e44a48774183eea`.

The synchronized full implementation SHA-256 was
`d51ab3a5a771a54c4bd72ec7965b142e7c0bcfc007587341df3378eb76dc7c75`.
The `--tuned` implementation SHA-256 was
`2c27862d4a997ed68630ef78d14de824586c6a3413d1b8cf4db42805b1887ff4`.
For both tuned judge runs the submission digest was
`bb1553c8194de6ea2475c3011596adba9ea493cdc54b9db077876001e242579e`.
The ATOM run verified that same digest with reference package
`c5f33306a7b7fdffce3e34344e9563bd60867cbe8998bfb3c7e5a714a497f3e0`.
The native KDA benchmark snapshots at `0872c4f` were
`5f1b3473013e43d19532db71d54c2415ddd5ae5f23ff779add71ab5ce7607c48`
for graph and
`f9b698fc9eed3e0b32d6892934b1d235d71ea2b3f697b9f0c868f4b1ca51f396`
for eager.
For `--xcd`, the implementation SHA-256 was
`c6a71df67bbc5fdf16225791d8d3b6ec4c34e9ccf76f8300ed488867d2ac3a15`.
The ATOM and native KDA submission digest was
`18530663c6da159f1e1ddac403f0155476653a7635ad949395a77e2b16335549`.
The native KDA benchmark snapshots at `acb6b0c` were
`e01c93f1cf065c893f54e6c6a4b2f7e02e5184badfdcdfc7955282f0242fe1e1`
for graph and
`7efe6e4b1ccdb816f67d33fa284a3dd94dcdf6704f2768ee1bb3c0078fc5a282`
for eager.

For `--xcd-skip-padding`, the implementation SHA-256 was
`e621e8a95fd6d4b196aaf0b74056f8c2a3f25c1e56f7a401dbff5ca58ddc77ba`
and the ATOM and native submission digest was
`b85d2c23b5bb3216e850669baf9d0c4247d4b75281e3bde6e5f53ee631daae0f`.

The two XCD candidates used native snapshots at `cbb9c35` with digest
`b75ed05f9e31606734f2e149281143ec20b077178106d0708ac35973396351a6`
for graph and
`3e0a935035275d49c25c24b3953df9a7ef65793132dcb7fdf44c637da3189a5c`
for eager in the second comparison.

For `kimi_k31_moe` the submission digest was
`0a81a365d944da6a5611649582660d48be47ce2353d9f4bb7981cdc1fecd503c`.
The native KDA benchmark snapshots at `7ac0e59` were
`9ae933a742784b358c905815d69055fcdbf81644cc4d6904b04887bed9d59ebb`
for graph and
`1bcd996341ef419be100ee4763e31183d5603e36eee0dad94b4e9ed27d66386e`
for eager. The serving image ID was
`sha256:aa02cf26f779e090113207a25da87dfa6c1092503b110fec32414f585533a1be`.

The `--reviewed` shard submission digest was
`ac5d37a0fbd44db15dd39ec253dd99eb88b8f0c3861b495487d2a85b4dba0548`.
Both shard candidates used the following native snapshots at `cbb9c35`
in the second comparison. The graph snapshot was
`b359697c02d084fe01fc440c8dbe89690a6df919fdc8defd44450b732a224130`
and the eager snapshot was
`8071b3455255524118ce95f785f75156a95229d84a1d82ba638bf7e76bdb4f04`.

Include the compiler and image, benchmark snapshot and submission hashes
when sharing new measurements.
