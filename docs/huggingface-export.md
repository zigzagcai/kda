# Export a CuTe DSL or MI355X FlyDSL kernel

Use `kda.export` to package an accepted submission for Hugging Face.
It checks the submission ID, task, cell and source digest against the
judge's ledger, then builds from the submitted archive.

Install [kernel-builder 0.19.3](https://github.com/huggingface/kernels/tree/v0.19.3)
on the host and `setuptools` in the Python environment running the exporter.
The builder must provide both `create-pyproject` and `hash`. The exporter
supports Python sources and JSON data. Native GPU and C++ sources require
a separate build. Export creates a local directory and never uploads it.

## Configure the package

Save the following settings in `release.toml`. Set the license and GPU
architectures for your kernel. File paths are relative to this file.
Use a lowercase kernel name starting with a letter. Separate words with
dashes. For a CuTe DSL kernel on CUDA, use the following settings.

```toml
repo_id = "your-org/your-kernel"
version = 1
license = "apache-2.0"
license_file = "LICENSE.txt"
cuda_capabilities = ["10.0"]
python_depends = ["nvidia-cutlass-dsl"]
readme_file = "CARD.md"
```

Omit `readme_file` to generate a kernel card.

For a [FlyDSL kernel on MI355X](flydsl.md), use the exact FlyDSL
distribution version from the tested worker. This produces a
`torch-rocm` build restricted to `gfx950`. It requires a passing HIP
ledger row on MI355X and FlyDSL sources. CUDA settings and NVIDIA
dependencies are rejected. FlyDSL is external to the builder's dependency
registry. The package checks the installed version at import time,
including the local version suffix. The compiler and LLVM are not bundled.

```toml
repo_id = "your-org/kimi-moe"
version = 1
license = "apache-2.0"
license_file = "LICENSE.txt"
rocm_archs = ["gfx950"]
flydsl_version = "0.2.2+zty.c9e477e"
```

## Build and test

Set `run` to the experiment directory. Choose an accepted row in
`$run/.judge/ledger.csv` and set `token` and `id` to its `cell` and
`submission_id`. Choose a fresh output directory.

```sh
submissions="$run/.judge/cells/$token/transport/submissions"
output="$run/exports/$id"
uv run python -m kda.export \
  --submission-dir "$submissions/$token/$id" \
  --ledger "$run/.judge/ledger.csv" \
  --config release.toml --output "$output"
```

The exporter writes the builder project to `source/` and the package
to `hub/`. Set `output` to the same directory in Python. On the target
GPU, test `kernel.run` with the task's inputs, repeated calls, streams
and graph replay. Only load trusted code. A passing score checks the
submission on the tested workloads and offers no sandbox during import.

```python
from pathlib import Path
from kernels import get_local_kernel

kernel = get_local_kernel(Path(output) / "hub", trust_remote_code=True)
```

## Local zty_dev_moe round trip

Follow the [FlyDSL build and judge steps](flydsl.md#run-the-judge)
through the full MoE evaluation. Save the ROCm settings above as
`$WORK/release.toml`. The standalone judge keeps the submitted files in
the same transport format used by cells. Preserve both licenses.

```bash
cat "$KDA/LICENSE" "$WORK/moe/LICENSE" > "$WORK/LICENSE.txt"
score="$WORK/moe-score"
output="$WORK/moe-package"
uv run --no-default-groups --with setuptools python -m kda.export \
  --submission-dir "$score/submissions/rocm-example/kimi_moe" \
  --ledger "$score/ledger.csv" --config "$WORK/release.toml" --output "$output"
```

To package the [tuned down projection](flydsl.md#tuned-zty_dev_moe-down-projection),
select `score="$WORK/tuned-cuda_graph"` and a new output directory. Keep
the ledger and submission from that same successful judge run.

For a Linux x86-64 worker using Python 3.12, prepare the loader in its
own directory. Use the allocated UUID and corresponding `render` node from
the [integration probe](flydsl.md#check-all-rows-and-graph-input-changes).
Keep the worker offline. This example imports the built package through
`kernels.get_local_kernel` with architecture checking enabled.

```bash
uv pip install --python 3.12 --target "$WORK/loader" --only-binary :all: 'kernels==0.19.3'
mkdir "$WORK/readback"
docker run --rm --network none --cap-drop ALL --security-opt=no-new-privileges \
  --device /dev/kfd --device "$render" --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  -e ROCR_VISIBLE_DEVICES -e KDA_GPU_BACKEND -e HOME=/out -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH=/loader:/kda/src -e FLYDSL_RUNTIME_CACHE_DIR=/out/flycache \
  -v "$KDA/src:/kda/src:ro" -v "$DEMO:/demo:ro" -v "$WORK/loader:/loader:ro" \
  -v "$output/hub:/hub:ro" -v "$WORK/readback:/out" \
  --entrypoint /opt/kda/.venv/bin/python kda:rocm-flydsl \
  /demo/bench_zty_moe.py --hub /hub --seed 91013 --balanced --out /out/check.json
```

For the Kimi-K3.1-Pro reduction, change the repo name to `kimi-k31-reduce`,
use `score="$WORK/k31"`, select submission `kimi_k31_reduce`, and choose new
output directories. Use the KDA license and run `/demo/bench_k31_reduce.py
--hub /hub --seed 770320 --out /out/check.json` in the same worker.

On MI355X, the official 0.19.3 loader imported the reduction, residual,
scatter and full MoE together without overwriting the top-level `kernels`
module. The full MoE matched eager on 64 graph replays across seeds 17
and 121. Both changed-input replays matched fresh calls. The lowest
cosine similarity against PyTorch across those four checks was
0.99999984. All four bundles pinned to the zty worker rejected FlyDSL
0.6.0. With seed 91013 the source and packaged MoE reported identical
PyTorch error metrics for both the original and the changed inputs.
The tuned export reproduced those checks on seed 95070 with its own
source. On seed 95071, the loader kept the baseline and tuned packages
in separate namespaces in the same process. The tuned graph matched
the packaged baseline bit for bit across ten input and route changes.
The tests used local packages only.

## Publish

After validation, upload the package to the repository and version
specified in `release.toml`.

```sh
kernel-builder upload "$output/hub" \
  --repo-id your-org/your-kernel --repo-type kernel --branch v1
```

Consumers can load that version with `get_kernel`.

```python
from kernels import get_kernel

kernel = get_kernel("your-org/your-kernel", version=1, trust_remote_code=True)
```
