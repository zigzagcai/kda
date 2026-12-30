# AMD Instinct MI355X on ROCm

KDA can run Triton and [FlyDSL](flydsl.md) tasks on MI355X (CDNA 4, `gfx950`) through the local
Docker broker, a dedicated container or the native executor. The example
below needs one allocated GPU. It is independent of model weights and an
agent account. CUDA setups keep the NVIDIA GPU admission and CUPTI timer.

## Run the independent judge

Use a Linux host with Python 3.12+, Docker and an AMDGPU driver. The host
needs readable KFD topology and process accounting under
`/sys/class/kfd/kfd`, DRM device identities under `/sys/class/drm`, and
access to `/dev/kfd` and the allocated render nodes. Use the Docker daemon
on that host. Set `DOCKER_HOST` to its socket if necessary.

Run the following in the repository root. The ROCm worker must include a
matching ROCm PyTorch and Triton, NumPy and safetensors. The example uses
the interpreter already in the worker. Replace the UUID with an allocation
from your scheduler and use a trusted, preferably digest-pinned image.

```sh
uv sync --locked --no-default-groups
export KDA_GPU_BACKEND=rocm
export ROCR_VISIBLE_DEVICES=GPU-0123456789abcdef
export ROCM_IMAGE=rocm/atom-dev:nightly_202612281448
.venv/bin/python -c 'from kda.harness import rocm; print(rocm.visible_devices())'
.venv/bin/python examples/rocm/judge.py experiments/hip-graph \
    --image "$ROCM_IMAGE" --python /opt/venv/bin/python
.venv/bin/python examples/rocm/judge.py experiments/hip-eager \
    --image "$ROCM_IMAGE" --python /opt/venv/bin/python --mode eager
```

Each output directory must be new. `--solution PATH` takes a directory
containing `kernel.py`. The [sample](../examples/rocm/solution/kernel.py)
fuses two BF16 residual additions with a BF16 intermediate rounding step.
The [task](../examples/rocm/residual_pair) fixes its timing mode before
KDA snapshots the benchmark. The judge packs and extracts the submission,
runs the isolated worker on a leased card and verifies signed measurements.
See `report.json`, `ledger.csv` and `workloads/`. A failed numerical check
produces a failed report and a nonzero exit status.

## Stage an agent cell

Use the standard host environment with Python 3.13 and a
[configured agent account](getting-started.md). The ROCm Dockerfile
adapts a preinstalled virtual environment (`ROCM_VENV=/opt/venv` by
default). The full agent image reuses the upstream Humanize and CLI
installation stages. Both builds use the repository root as context.
The agent build needs an Ubuntu base with git, curl and ca-certificates.

```sh
uv sync --locked --python 3.13 --no-group cuda
docker build -f runtimes/Dockerfile.rocm --build-arg BASE_IMAGE="$ROCM_IMAGE" -t kda:rocm .
docker build -f runtimes/Dockerfile --build-arg BASE_IMAGE="$ROCM_IMAGE" \
    --build-arg GPU_TOOLCHAIN=kda:rocm -t kda:rocm-agent .
mkdir -p experiments
run=$(mktemp -d "$PWD/experiments/mi355x.XXXXXX")
.venv/bin/python launcher/stage_cells.py "$run" s1 examples/rocm/residual_pair \
    --gpu mi355x --hours 1
cell=$(realpath "$run"/*/*/*/s1)
bash launcher/cellctl.sh start "$cell"
# After the experiment
bash launcher/cellctl.sh stop "$cell"
```

The MI355X target defaults to Triton and the
[gfx950 hardware skill](../skills/gfx950-hardware/SKILL.md). Use
`--language flydsl` for a declared FlyDSL task with a matching worker.
See [FlyDSL](flydsl.md) for the extra skill, compiler build and Kimi
MXFP4 examples. See [local export](huggingface-export.md#local-zty_dev_moe-round-trip)
to build and reload a verified MI355X FlyDSL submission. The worker
environment uses the image's packages with `uv run --no-sync`. Use a
ROCm-compatible task and image. Custom task authors must port any CUDA-only
baselines, prewarm steps, compiler flags, datasets or extensions themselves.
For `--backend dedicated`, select exactly one visible GPU and use the agent
image with both the GPU toolchain and Humanize. The Slurm and KCoral
launchers still use NVIDIA-specific remote workers.

## Device and measurement contracts

- A host index is the physical GPU ordinal in KFD topology, skipping CPU
  nodes. KDA verifies each KFD unique ID against DRM. `--gpus` can narrow
  the allocation. Prefer physical UUIDs in `ROCR_VISIBLE_DEVICES` and
  avoid combining visibility masks. The child receives the selected UUIDs.
  The ROCm Docker executor maps only `/dev/kfd` and those render nodes.
  A visibility variable alone is not a security boundary.
- The host broker and judge share card locks. KDA checks KFD queues and
  VRAM users, including other users' jobs. KFD can publish counters for
  only the render nodes granted to a process. If a VRAM counter is absent,
  the nonempty `stats_*`, `sdma_*` and `vram_*` device sets must agree
  and exclude that GPU. KDA still checks the process's queues. Incomplete
  or inaccessible accounting fails the check. `--lock-clock` is unsupported
  and exits with code 4.
- Set `KDA_GPU_BACKEND=rocm` on CPU-only controllers. The default `auto`
  recognizes a ROCr or HIP allocation on the host and checks
  `torch.version.hip` in PyTorch. `cuda` explicitly selects NVIDIA.
- The HIP timer uses the current PyTorch stream, warmup and two HIP
  events. A 512 MiB buffer sweep applies cache pressure before the events.
  It does not guarantee eviction. Eager measurements exclude the input
  handshake and output validation. Graph measurements time replay. Invalid
  samples fail the run. Both sides use the same protocol.
- For compatibility, `timing_mode=cuda_graph` names PyTorch's
  `torch.cuda.CUDAGraph` API on both platforms. ROCm reports carry
  `timer_backend=hip_event` and the historical `cuda_version` field
  contains the labelled HIP version. Compare only measurements with the
  same timer, workload, hardware and runtime. Profile with rocprofv3 in
  a separate run.

## Example measurements

One MI355X, PyTorch HIP 7.18.26481, driver 6.16.13. The ROCm image
ID was `sha256:aa02cf26f779e090113207a25da87dfa6c1092503b110fec32414f585533a1be`.
The submitted artifact digest was
`2bf1a5aaa4560f12a70d16355b9b471fd34425f4976c497b42b07eb88d888392`.
The two commands above used three warmup calls, 20 iterations and three
trials. KDA checked both shapes with zero tolerance. A separate submission
that omitted the second addition failed the smoke test and earned no score.

| Mode | Tokens × hidden | PyTorch (µs) | Triton (µs) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Graph | 16 × 7168 | 10.110 | 9.200 | 1.099× |
| Graph | 4096 × 7168 | 78.691 | 71.681 | 1.098× |
| Eager | 16 × 7168 | 7.041 | 5.248 | 1.342× |
| Eager | 4096 × 7168 | 76.987 | 68.541 | 1.123× |

A second test ran the harness directly on eight MI355X GPUs with one
process per GPU. At 4096 tokens the median speedups were 1.118× for graph
replay and 1.113× for eager mode. All 32 measurements across nine shapes
(1, 7, 16, 31, 512, 1024, 4096, 4097 and 16384 tokens) had zero maximum
absolute error. This test used a different local image ID,
`be4640bb5787761856d739c281103cb932e0ec3acdbd29d0cea2fdc2308dbab8`.

These numbers describe one isolated operator derived from a Kimi-K3.1-Pro
pipeline boundary. Model-serving performance requires a separate
end-to-end measurement on a deployment that actually runs the operator.
