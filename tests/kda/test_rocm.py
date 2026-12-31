# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for AMD admission, timing and KDA result provenance."""

import hashlib
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda import gpu_clocks, gpu_locks
from kda.backends.docker import DockerExecutor
from kda.backends.executor import ExecRequest, sanitize_env
from kda.harness import hip_timer, rocm
from kda.judge import gpu_lease
from kda.judge.evaluator import RawResult, SubmissionSpec, evaluate
from kda.judge.report import InvalidReport, validate_report
from kda.tasks import Task

ROOT = Path(__file__).resolve().parents[2]
UUIDS = ("GPU-00000000000000ab", "GPU-00000000000000fe")


def test_host_can_install_without_nvidia_packages():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = config["project"]
    assert all("nvidia" not in item for item in project["dependencies"])
    cuda = project["optional-dependencies"]["cuda"]
    assert any(item.startswith("nvidia-ml-py") for item in cuda)
    assert config["dependency-groups"]["cuda"] == cuda
    assert "cuda" in config["tool"]["uv"]["default-groups"]


@pytest.fixture
def hardware(tmp_path, monkeypatch):
    for key in rocm.VISIBILITY:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KDA_GPU_BACKEND", "rocm")
    for field in ("KFD", "DRM", "DEV", "DRIVER_VERSION"):
        monkeypatch.setattr(rocm, field, tmp_path / field)
    rocm.DRIVER_VERSION.write_text("6.16.13\n")
    (rocm.DEV / "dri").mkdir(parents=True)
    (rocm.DEV / "kfd").touch()
    (rocm.KFD / "proc").mkdir(parents=True)
    cpu = rocm.KFD / "topology/nodes/0"
    cpu.mkdir(parents=True)
    (cpu / "gpu_id").write_text("0")
    # KFD order and render-node order need not agree.
    for i, uid in enumerate((0xAB, 0xFE)):
        node = cpu.parent / str(1 + i)
        node.mkdir()
        (node / "gpu_id").write_text(str(40 + i))
        minor = 129 - i
        (node / "properties").write_text(
            f"drm_render_minor {minor}\nunique_id {uid}\ngfx_target_version 90500\n"
        )
        render = f"renderD{minor}"
        (rocm.DEV / "dri" / render).touch()
        path = rocm.DRM / render / "device"
        path.mkdir(parents=True)
        (path / "unique_id").write_text(f"{uid:x}")
        (path / "product_name").write_text("AMD Instinct MI355X")
    return rocm.visible_devices()


def test_hip_build_and_backend_disagreement(monkeypatch):
    for key in (*rocm.VISIBILITY, "KDA_GPU_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    assert not rocm.enabled()
    torch = SimpleNamespace(version=SimpleNamespace(hip="7.2", cuda=None))
    assert rocm.enabled(torch)
    monkeypatch.setenv("KDA_GPU_BACKEND", "cuda")
    with pytest.raises(RuntimeError, match="disagrees"):
        rocm.enabled(torch)
    monkeypatch.setenv("KDA_GPU_BACKEND", "rocm")
    with pytest.raises(RuntimeError, match="disagrees"):
        rocm.enabled(SimpleNamespace(version=SimpleNamespace(hip=None, cuda="13")))
    monkeypatch.setenv("KDA_GPU_BACKEND", "other")
    with pytest.raises(ValueError):
        rocm.enabled()


def test_kfd_identity_masks_and_child(hardware, monkeypatch):
    assert [card.uuid for card in hardware] == list(UUIDS)
    assert [card.arch for card in hardware] == ["gfx950", "gfx950"]
    assert hardware[0].render.name == "renderD129"
    assert rocm.driver_version() == "6.16.13"
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", ",".join(reversed(UUIDS)))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert gpu_lease.visible_gpu_indices() == [1]
    assert gpu_lease.gpu_uuids([1]) == [UUIDS[1]]
    assert gpu_lease.cuda_visible_devices([1]) == UUIDS[1]
    with pytest.raises(ValueError, match="outside"):
        DockerExecutor("test", gpu_indices=(0,))
    env = rocm.child_env([hardware[1]], {"HIP_VISIBLE_DEVICES": "1", "A": "a"})
    assert env["A"] == "a"
    assert env["ROCR_VISIBLE_DEVICES"] == UUIDS[1]
    assert "HIP_VISIBLE_DEVICES" not in env
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="ambiguous"):
        rocm.visible_devices()


@pytest.mark.parametrize("mask", ["0,0", "0," + UUIDS[0], "2", "GPU-bad", "0,"])
def test_no_fallback_on_ambiguous_allocation(hardware, monkeypatch, mask):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError):
        rocm.visible_devices()


def test_kfd_rejects_wrong_drm_mapping_and_missing_mounts(hardware):
    hardware[0].render.unlink()
    assert rocm.visible_devices() == [hardware[1]]
    (hardware[1].sysfs / "unique_id").write_text("1234")
    with pytest.raises(RuntimeError, match="unverified"):
        rocm.visible_devices()
    (rocm.DEV / "kfd").unlink()
    assert rocm.visible_devices() == []


def test_foreign_vram_and_queue_and_missing_accounting(hardware):
    for pid in ("6171", "6172", "6173"):
        proc = rocm.KFD / "proc" / pid
        (proc / "queues").mkdir(parents=True)
        (proc / "vram_40").write_text("1" if pid == "6171" else "0")
        (proc / "vram_41").write_text("0")
    queue = rocm.KFD / "proc/6172/queues/2"
    queue.mkdir()
    (queue / "gpuid").write_text("40")
    assert gpu_locks.foreign_pids(0) == [6171, 6172]
    assert gpu_locks.foreign_pids(1) == []
    (proc / "vram_41").unlink()
    with pytest.raises(FileNotFoundError):
        gpu_locks.foreign_pids(1)


def test_kfd_process_scoped_to_another_render_node(hardware):
    proc = rocm.KFD / "proc/6174"
    (proc / "queues").mkdir(parents=True)
    (proc / "stats_40").mkdir()
    (proc / "sdma_40").write_text("0")
    (proc / "vram_40").write_text("8192")
    assert gpu_locks.foreign_pids(0) == [6174]
    assert gpu_locks.foreign_pids(1) == []
    # Queue evidence is still sufficient even with no target VRAM entry.
    queue = proc / "queues/1"
    queue.mkdir()
    (queue / "gpuid").write_text("41")
    assert gpu_locks.foreign_pids(1) == [6174]


@pytest.mark.parametrize("missing", ["stats_40", "sdma_40", "vram_40", "vram_41"])
def test_incomplete_kfd_process_scope_cannot_prove_idle(hardware, missing):
    proc = rocm.KFD / "proc/6175"
    (proc / "queues").mkdir(parents=True)
    devices = (40, 41) if missing == "vram_41" else (40,)
    for device in devices:
        for kind in ("stats", "sdma", "vram"):
            name = f"{kind}_{device}"
            if name != missing:
                (proc / name).write_text("0")
    with pytest.raises(FileNotFoundError):
        gpu_locks.foreign_pids(1)


def test_scoped_process_does_not_mask_permission_denied(hardware, monkeypatch):
    proc = rocm.KFD / "proc/6176"
    (proc / "queues").mkdir(parents=True)
    (proc / "stats_40").mkdir()
    (proc / "sdma_40").write_text("0")
    (proc / "vram_40").write_text("0")
    original = Path.read_text

    def denied(path, *args, **kwargs):
        if path == proc / "vram_41":
            raise PermissionError
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(PermissionError):
        gpu_locks.foreign_pids(1)


def test_broker_owns_visibility_and_clocks(hardware):
    clean, dropped = sanitize_env(
        {k: "0" for k in (*rocm.VISIBILITY, "KDA_GPU_BACKEND")}
    )
    assert clean == {}
    assert set(dropped) == {*rocm.VISIBILITY, "KDA_GPU_BACKEND"}
    with pytest.raises(gpu_clocks.ClockLockDenied, match="ROCm"):
        gpu_clocks.lock_sm_clock(1, 900)
    assert gpu_clocks.applied_sm_clock(1) is None
    assert not gpu_clocks.reset_sm_clock(1)


@pytest.mark.parametrize("rootless", [False, True])
@pytest.mark.parametrize("judge", [False, True])
def test_scoped_docker_device_and_group(hardware, tmp_path, rootless, judge):
    executor = DockerExecutor("test", gpu_indices=(1,))
    executor._rootless_daemon = rootless
    req = ExecRequest(
        "task",
        work_dir=tmp_path,
        argv=("true",),
        resources_dir=tmp_path / "resources" if judge else None,
    )
    opts = executor._build_container_kwargs(
        req, ["true"], {"ROCR_VISIBLE_DEVICES": UUIDS[0]}, ["1"]
    )
    assert opts["environment"]["ROCR_VISIBLE_DEVICES"] == UUIDS[1]
    assert opts["runtime"] == "runc"
    assert opts["cap_drop"] == ["ALL"]
    assert "device_requests" not in opts and "cap_add" not in opts
    assert opts["devices"] == [
        f"{dev}:{dev}:rw" for dev in [rocm.DEV / "kfd", hardware[1].render]
    ]
    assert opts["group_add"] == [str(os.getgid())]
    assert ("user" not in opts) == rootless
    assert executor._query_gpu_smi("1") == ("AMD Instinct MI355X", "6.16.13")


def test_scoped_kfd_topology_permission(hardware, monkeypatch):
    read = Path.read_text
    hidden = rocm.KFD / "topology/nodes/1/gpu_id"

    def protected(path, *args, **kwargs):
        if path == hidden:
            raise PermissionError
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", protected)
    with pytest.raises(PermissionError):
        rocm.visible_devices()
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", UUIDS[1])
    assert rocm.visible_devices() == [hardware[1]]


def test_lock_and_lease_see_same_rocm_devices(hardware, tmp_path, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", UUIDS[1])
    with gpu_lease.exclusive_gpus(gpu_indices=(0, 1), lock_dir=tmp_path) as gpus:
        assert list(gpus) == [1]
        assert gpu_locks.is_card_locked_elsewhere(1, tmp_path)
        assert not gpu_locks.is_card_locked_elsewhere(0, tmp_path)
    assert not gpu_locks.is_card_locked_elsewhere(1, tmp_path)


def _torch(events, ms=0.025):
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            self.number = len(events)
            events.append("created")

        def record(self, stream):
            assert stream == "gpu-stream"
            events.append(f"event{self.number}")

        def elapsed_time(self, end):
            assert self.number == 0 and end.number == 1
            events.append("elapsed")
            return ms

    def zeros(size, dtype, device):
        assert device == "cuda:0" and size == hip_timer.SWEEP_BYTES
        return SimpleNamespace(add_=lambda n: events.append("sweep"))

    return SimpleNamespace(
        version=SimpleNamespace(hip="7.2"),
        uint8=int,
        zeros=zeros,
        cuda=SimpleNamespace(
            current_stream=lambda device: "gpu-stream",
            Event=Event,
            synchronize=lambda device: events.append("sync"),
        ),
    )


def test_hip_timer_brackets_only_device_operation():
    log = []
    timer = hip_timer.HipTimer(_torch(log), "cuda:0")
    assert log == ["created", "created", "event0", "event1", "sync"]
    log.clear()

    def call():
        log.append("kernel")

    def invoke(measure_call=None):
        log.append("input")
        if measure_call:
            measure_call(call, ())
        else:
            call()
        log.append("validate")

    assert timer.measure_batch(invoke, warmup=1, iters=2) == [0.025, 0.025]
    timed = [
        "input",
        "sweep",
        "event0",
        "kernel",
        "event1",
        "validate",
        "sync",
        "elapsed",
    ]
    assert log == ["input", "kernel", "validate"] + timed * 2
    log.clear()
    assert timer.measure(call, warmup=1, iters=2) == [0.025, 0.025]
    assert (
        log
        == ["kernel", "sync"]
        + ["sweep", "event0", "kernel", "event1", "sync", "elapsed"] * 2
    )


@pytest.mark.parametrize("ms", [0, -1, float("nan"), float("inf")])
def test_hip_timer_rejects_invalid_samples_without_fallback(ms):
    timer = hip_timer.HipTimer(_torch([], ms), "cuda:0")
    with pytest.raises(RuntimeError, match="invalid time"):
        timer.measure(lambda: None, warmup=0, iters=1)


def test_report_uses_hip_version_from_consistent_measurements(tmp_path):
    task = Task.load(ROOT / "examples/rocm/residual_pair", language="triton")
    rows = [
        {
            "id": f"t{n}",
            "axes": {"tokens": n},
            "passed": True,
            "speedup": 1.25,
            "timing_mode": "cuda_graph",
            "timer_backend": "hip_event",
            "torch_hip_version": "7.18.26481",
        }
        for n in [16, 4096]
    ]
    raw = RawResult(rows, "a" * 64, "sha256:" + "b" * 64, "MI355X", "6.16", "unknown")
    (tmp_path / "kernel.py").write_text("def run(*args): pass\n")

    def report():
        return evaluate(
            SubmissionSpec("a", task.spec, "kernel.py"),
            tmp_path,
            ["kernel.py"],
            lambda *a: raw,
            created_at_utc="2026-12-30T00:00:00Z",
        )

    result = report()
    validate_report(result)
    assert result.provenance.timer_backend == "hip_event"
    assert result.provenance.cuda_version == "HIP 7.18.26481"
    rows[0]["timer_backend"] = "cupti"
    with pytest.raises(InvalidReport, match="inconsistent timer_backend"):
        report()
    rows[0]["timer_backend"] = "hip_event"
    rows[0]["torch_hip_version"] = "bad"
    with pytest.raises(InvalidReport, match="inconsistent torch_hip_version"):
        report()
    rows[1]["torch_hip_version"] = "bad"
    with pytest.raises(InvalidReport, match="invalid torch_hip_version"):
        report()


def test_native_worker_keeps_the_grant_and_refuses_clock_control(
    hardware, tmp_path, monkeypatch
):
    import asyncio
    import sys

    from kda.backends.native import NativeExecutor

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", UUIDS[1])
    executor = NativeExecutor(
        sys.executable, lease_gpus=False, env={"HIP_VERSION": "7.2"}
    )
    check = (
        "import os\n"
        "assert os.environ['KDA_GPU_BACKEND'] == 'rocm'\n"
        f"assert os.environ['ROCR_VISIBLE_DEVICES'] == {UUIDS[1]!r}\n"
        "assert 'HIP_VISIBLE_DEVICES' not in os.environ\n"
        "assert 'CUDA_VISIBLE_DEVICES' not in os.environ\n"
    )

    async def run():
        try:
            request = ExecRequest(
                "attempt",
                work_dir=tmp_path,
                argv=(sys.executable, "-c", check),
                env={"ROCR_VISIBLE_DEVICES": UUIDS[0], "KDA_GPU_BACKEND": "cuda"},
            )
            completed = await executor.execute(request)
            assert completed.exit_code == 0
            assert completed.provenance.cuda_version == "HIP 7.2"
            refused = await executor.execute(
                ExecRequest(
                    "clock", work_dir=tmp_path, argv=("true",), lock_clock_mhz=1300
                )
            )
            assert refused.exit_code == 4 and "ROCm" in refused.error_note
        finally:
            await executor.aclose()

    asyncio.run(run())


def test_flydsl_tasks_are_opt_in():
    from kda.tasks import get_language

    rocm_tasks = ROOT / "examples/rocm"
    residual = Task.load(rocm_tasks / "residual_pair", language="flydsl")
    assert residual.runtime_image == "kda:rocm-flydsl"
    assert "HIP stream" in get_language("flydsl").language_rule
    scatter = Task.load(rocm_tasks / "kimi_mxfp4", language="flydsl")
    assert scatter.spec.languages == ("flydsl",)
    assert scatter.agent_image == "kda:rocm-flydsl-agent"
    reduction = Task.load(rocm_tasks / "kimi_k31_reduce", language="flydsl")
    assert reduction.spec.languages == ("flydsl",)
    assert reduction.runtime_image == residual.runtime_image
    assert reduction.agent_image == scatter.agent_image
    shard = Task.load(rocm_tasks / "kimi_k31_moe", language="flydsl")
    assert shard.spec.languages == ("flydsl",)
    assert shard.runtime_image == "kda:rocm"
    assert shard.agent_image == "kda:rocm-agent"
    assert shard.spec.workspace.baseline == "baseline.py"
    with pytest.raises(ValueError, match="triton"):
        Task.load(rocm_tasks / "kimi_k31_reduce", language="triton")
    with pytest.raises(ValueError, match="flydsl"):
        Task.load("moe", language="flydsl")


def test_reduction_reuses_code_with_fresh_pointers_and_streams(monkeypatch):
    import runpy
    import sys

    called = []

    def build(fn, *args):
        called.append(("compile", *args))
        return lambda *current: called.append(("launch", *current))

    flyc = SimpleNamespace(
        compile=build, kernel=lambda **kw: lambda f: f, jit=lambda f: f
    )
    fx = SimpleNamespace(Tensor=object, Int32=int, Stream=object)
    streams = iter([1, 2, 3])
    torch = SimpleNamespace(
        bfloat16="bf16", cuda=SimpleNamespace(current_stream=lambda _: next(streams))
    )
    monkeypatch.setitem(sys.modules, "flydsl", SimpleNamespace(compiler=flyc, expr=fx))
    monkeypatch.setitem(sys.modules, "flydsl.compiler", flyc)
    monkeypatch.setitem(sys.modules, "flydsl.expr", fx)
    monkeypatch.setitem(sys.modules, "torch", torch)
    op = runpy.run_path(str(ROOT / "examples/rocm/kimi_k31_solution/kernel.py"))["run"]

    def tensor(ptr, shape):
        return SimpleNamespace(
            is_cuda=True,
            device=0,
            shape=shape,
            ndim=len(shape),
            dtype="bf16",
            data_ptr=lambda: ptr,
            is_contiguous=lambda: True,
            untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: ptr),
            view=lambda _: ptr,
        )

    x = tensor(16, (1, 16, 3584))
    for invalid in (
        tensor(16, (1, 3584)),
        tensor(34, (1, 3584)),
        tensor(32, (2, 3584)),
    ):
        with pytest.raises(ValueError, match="separate"):
            op(x, out=invalid)
    for i, n in enumerate((1, 1, 2)):
        out = tensor(32 + 32 * i, (n, 3584))
        assert op(tensor(16 + 32 * i, (n, 16, 3584)), out=out) is out
    assert called == [
        ("compile", 16, 32, 1, 1),
        ("launch", 48, 64, 1, 2),
        ("compile", 80, 96, 2, 3),
    ]


def _pin_moe_fixture(script, root, read, group="SOURCES"):
    # These tests operate on miniature Git objects with the same interface.
    for path in script[group]:
        key = f"{script['REVISION']}:{path}"
        data = read(["git", "-C", str(root), "cat-file", "blob", key])
        script[group][path] = hashlib.sha256(data).hexdigest()


def test_zty_export_binds_the_commit_and_skips_benchmark_scripts(tmp_path, monkeypatch):
    import runpy
    import subprocess

    from kda.judge.evaluator import extract_archive
    from kda.judge.packaging import pack_submission

    script = runpy.run_path(str(ROOT / "examples/rocm/export_zty.py"))
    calls = []

    def read(cmd):
        assert cmd[:5] == ["git", "-C", str(tmp_path), "cat-file", "blob"]
        sha, name = cmd[5].split(":")
        assert sha == script["REVISION"]
        calls.append(name)
        if name == "kimi_fp4_moe_16384_opt_simplify.py":
            return (
                b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])"
            )
        if name == "kimi_fp4_moe_16384.py":
            return (
                b"import aiter\nTOKEN=16384\nMODEL_DIM=7168\nINTER_DIM=512\n"
                b"EXPERTS=385\nTOPK=9\ndef _run_compiled(fn,args): fn(*args)\n"
            )
        return f"# {name}\n".encode()

    _pin_moe_fixture(script, tmp_path, read)
    calls.clear()
    monkeypatch.setattr(subprocess, "check_output", read)
    solution = tmp_path / "prepared"
    script["export"](tmp_path, solution)
    assert "kimi_fp4_moe_16384_opt_simplify.py" in calls
    assert set(calls) == set(script["SOURCES"])
    assert not any("bench" in path or "gpu_select" in path for path in calls)
    assert script["REVISION"] in (solution / "kernel.py").read_text()
    archive = tmp_path / "solution.tar.gz"
    pack_submission(solution, archive)
    paths = extract_archive(archive, tmp_path / "extracted")
    helpers = (solution / "kimi_fp4_moe_16384.py").read_text()
    assert "import aiter" not in helpers and "_run_compiled" in helpers
    gemm = (solution / "kimi_fp4_moe_16384_opt_simplify.py").read_text()
    assert "gpu.barrier()\n            dma_x_tile_to_lds" in gemm
    with pytest.raises(ValueError, match="staging sequence"):
        script["_protect_lds"](b"unexpected version")
    with pytest.raises(ValueError, match="staging sequence"):
        script["_protect_lds"](gemm.encode() * 2)
    with pytest.raises(ValueError, match="Missing zty helpers"):
        script["_helpers"](b"TOKEN=16384")
    assert "solution/kernels/layout_utils.py" in paths
    assert "solution/kernel.py" in paths
    with pytest.raises(FileExistsError):
        script["export"](tmp_path, solution)
    assert script["SCATTER"] in (solution / "kernel.py").read_text()
    with pytest.raises(ValueError, match="named kimi_moe"):
        script["export_moe_task"](tmp_path, tmp_path / "wrong")
    full = tmp_path / "kimi_moe"
    script["export_moe_task"](tmp_path, full)
    task = Task.load(full, language="flydsl")
    assert task.runtime_image == "kda:rocm-flydsl"
    assert task.spec.workspace.baseline == "baseline"
    assert script["FULL_MOE"] in (full / "baseline/kernel.py").read_text()
    assert (full / "oracle.py").is_file()


def test_zty_tuned_changes_only_the_submitted_down_projection(tmp_path, monkeypatch):
    import runpy
    import subprocess

    script = runpy.run_path(str(ROOT / "examples/rocm/export_zty.py"))
    module = "kimi_fp4_moe_16384_opt_simplify.py"
    settings = (
        b"    tile_n = 256\n"
        b"    persistent_ctas = 256\n"
        b'    module_name = "gemm_v8_dppamax"\n'
        b"                    cshuffle_nlane=32,\n"
    )
    start = b"def compile_kimi_mxfp4_gemm2_mxfp4out_16384():\n"
    end = b"\ndef kimi_mxfp4_gemm2_mxfp4out_16384(\n"
    stage = b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])\n"
    raw = stage + settings + start + settings + end + settings

    def read(cmd):
        sha, name = cmd[5].split(":")
        assert sha == script["REVISION"]
        if name == module:
            return raw
        if name == "kimi_fp4_moe_16384.py":
            return (
                b"TOKEN=16384\nMODEL_DIM=7168\nINTER_DIM=512\n"
                b"EXPERTS=385\nTOPK=9\ndef _run_compiled(fn,args): fn(*args)\n"
            )
        return b""

    _pin_moe_fixture(script, tmp_path, read)
    monkeypatch.setattr(subprocess, "check_output", read)
    solution = tmp_path / "candidate"
    task = tmp_path / "kimi_moe"
    script["export"](tmp_path, solution, tuned=True)
    script["export_moe_task"](tmp_path, task)
    baseline = task / "baseline"
    assert (baseline / module).read_bytes() == script["_protect_lds"](raw)
    assert script["FULL_MOE"] in (solution / "kernel.py").read_text()
    for name in (*script["SOURCES"], "kernel.py"):
        if name != module:
            assert (solution / name).read_bytes() == (baseline / name).read_bytes()
    tuned = (solution / module).read_bytes()
    assert tuned == (
        script["_protect_lds"](stage) + settings + start + b"    tile_n = 128\n"
        b"    persistent_ctas = 512\n"
        b'    module_name = "gemm_v8_dppamax_tn128"\n'
        b"                    cshuffle_nlane=16,\n" + end + settings
    )
    tune = script["_tune_gemm2"]
    for invalid in (raw.replace(start, b""), raw + end, stage + end + start):
        with pytest.raises(ValueError, match="GEMM2 boundaries"):
            tune(invalid)
    for invalid in (
        tuned,
        raw.replace(end, settings + end),
        raw.replace(b"32,", b"4,"),
    ):
        with pytest.raises(ValueError, match="GEMM2 setting"):
            tune(invalid)


@pytest.mark.parametrize("skip_padding", [False, True])
def test_zty_xcd_replays_only_reviewed_edits(tmp_path, monkeypatch, skip_padding):
    import json
    import runpy
    import subprocess

    demo = ROOT / "examples/rocm"
    script = runpy.run_path(str(demo / "export_zty.py"))
    file = "zty_xcd_skip_padding_edits.json" if skip_padding else "zty_xcd_edits.json"
    edits = json.loads((demo / file).read_bytes())
    module = script["MOE_MODULE"]
    assert {edit["path"] for edit in edits} == {module}
    stage = b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])\n"
    raw, proposal = (
        stage + b"\n".join(edit[field].encode() for edit in edits)
        for field in ("old", "new")
    )
    before, after = map(script["_protect_lds"], (raw, proposal))
    modify = script["_xcd_candidate"]
    for invalid in (before + before, after):
        with pytest.raises(ValueError, match="edit target"):
            modify(invalid, skip_padding=skip_padding)
    with pytest.raises(ValueError, match="module digest"):
        modify(before, skip_padding=skip_padding)
    monkeypatch.setitem(
        modify.__globals__,
        "SKIP_PADDING_MODULE_SHA256" if skip_padding else "XCD_MODULE_SHA256",
        hashlib.sha256(after).hexdigest(),
    )

    def read(cmd):
        sha, name = cmd[5].split(":")
        assert sha == script["REVISION"]
        if name == module:
            return raw
        if name == "kimi_fp4_moe_16384.py":
            return (
                b"TOKEN=16384\nMODEL_DIM=7168\nINTER_DIM=512\n"
                b"EXPERTS=385\nTOPK=9\ndef _run_compiled(fn,args): fn(*args)\n"
            )
        return b""

    _pin_moe_fixture(script, tmp_path, read)
    monkeypatch.setattr(subprocess, "check_output", read)
    task, solution = tmp_path / "kimi_moe", tmp_path / "solution"
    args = [
        str(tmp_path),
        str(solution),
        "--xcd-skip-padding" if skip_padding else "--xcd",
    ]
    with pytest.raises(SystemExit):
        script["main"]([*args, "--tuned"])
    with pytest.raises(ValueError, match="one zty optimization"):
        script["export"](
            tmp_path,
            solution,
            xcd=True,
            tuned=not skip_padding,
            xcd_skip_padding=skip_padding,
        )
    script["main"]([*args, "--moe-task", str(task)])
    assert (solution / module).read_bytes() == after
    assert (task / "baseline" / module).read_bytes() == before
    assert script["FULL_MOE"] in (solution / "kernel.py").read_text()


def test_zty_xcd_grid_covers_every_valid_tile_once():
    # The four N tiles of each M block are distributed over 8 XCDs.
    grid_m = (16384 * 9 + 385 * 127 + 127) // 128
    assert grid_m == 1534
    for active in range(grid_m + 1):
        tiles = active * 4
        per_xcd = (tiles + 7) >> 3
        # Each XCD visits [xcd * per_xcd, (xcd+1) * per_xcd), clipped
        # to the actual tile count. Every slot must exist in the fixed grid.
        assert per_xcd * 8 <= grid_m * 4
        covered = 0
        for xcd in range(8):
            assert min(tiles, xcd * per_xcd) == covered
            covered += max(0, min(tiles - xcd * per_xcd, per_xcd))
        assert covered == tiles


def test_zty_bm128_replays_every_edit_after_lds_protection(tmp_path, monkeypatch):
    import json
    import runpy

    demo = ROOT / "examples/rocm"
    script = runpy.run_path(str(demo / "export_zty.py"))
    edits = json.loads((demo / "zty_bm128_edits.json").read_bytes())
    module = script["STOREMASK_MODULE"]
    assert len(edits) == 19 and all(e["path"] == module for e in edits)
    before, after = (
        b"\n".join(e[field].encode() for e in edits) for field in ("old", "new")
    )
    stage = b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])"
    raw = before.replace(script["_protect_lds"](stage), stage)
    assert before != raw and b"Triple-buffered A" in after
    export = script["export"]
    for data, error in ((raw + raw, "staging sequence"), (raw, "module digest")):
        monkeypatch.setitem(
            export.__globals__,
            "_pinned",
            lambda *_, blob=data: {module: blob, "kimi_fp4_moe_16384.py": b""},
        )
        monkeypatch.setitem(export.__globals__, "_helpers", lambda *a, **kw: b"")
        with pytest.raises(ValueError, match=error):
            export(tmp_path, tmp_path / "bad", bm128_reviewed=True)
    assert not (tmp_path / "bad").exists()
    monkeypatch.setitem(
        export.__globals__, "BM128_REVIEWED_SHA256", hashlib.sha256(after).hexdigest()
    )
    monkeypatch.setitem(
        export.__globals__,
        "_write",
        lambda dest, blobs: dest.write_bytes(blobs[module]),
    )
    args = [str(tmp_path), str(tmp_path / "edited"), "--bm128-reviewed"]
    with pytest.raises(SystemExit):
        script["main"]([*args, "--bm128-storemask"])
    with pytest.raises(ValueError, match="one zty optimization"):
        export(tmp_path, tmp_path / "bad", bm128_reviewed=True, bm128_storemask=True)
    script["main"](args)
    assert (tmp_path / "edited").read_bytes() == after


@pytest.mark.parametrize(
    "option",
    [
        "--tuned",
        "--bm128-storemask",
        "bm128",
        "bm128-bn512",
        "bm128-bn512-all",
        "bm96",
        "bm128p64",
    ],
)
def test_zty_atom_reference_is_independent_of_submission(tmp_path, monkeypatch, option):
    import runpy
    import subprocess

    script = runpy.run_path(str(ROOT / "examples/rocm/export_zty.py"))
    module = "kimi_fp4_moe_16384_opt_simplify.py"
    blobs = {
        module: (
            b"from kernels.layout_utils import x\n"
            b"from kimi_fp4_moe_16384 import TOKEN\n"
            b"def fill():\n    if True:\n        if True:\n"
            b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])\n"
            b"def compile_kimi_mxfp4_gemm2_mxfp4out_16384():\n"
            b"    tile_n = 256\n    persistent_ctas = 256\n"
            b'    module_name = "gemm_v8_dppamax"\n'
            b"    op(\n                    cshuffle_nlane=32,\n    )\n"
            b"def kimi_mxfp4_gemm2_mxfp4out_16384(\n): pass\n"
        ),
        "kimi_fp4_moe_16384.py": (
            b"TOKEN=16384\nMODEL_DIM=7168\nINTER_DIM=512\nEXPERTS=385\nTOPK=9\n"
            b"def _run_compiled(fn,args): fn(*args)\n"
        ),
        "kernels/layout_utils.py": b"from kernels.kernels_common import x\n",
        "LICENSE": b"preserve this notice",
    }
    tile = option in script["MOE_TILES"]
    flags = ["--moe-tiles", option] if tile else [option]
    pointer = option == "--bm128-storemask" or tile
    shared = "kimi_fp4_moe_16384.py"
    submitted = script["STOREMASK_MODULE"] if pointer else module
    if tile:
        submitted = script["MOE_TILES"][option][0]
        with pytest.raises(ValueError, match="one zty optimization"):
            script["export"](
                tmp_path, tmp_path / "bad", moe_tiles=option, bm128_reviewed=True
            )
        with pytest.raises(ValueError, match="unknown zty"):
            script["export"](tmp_path, tmp_path / "bad", moe_tiles="../other")
    if pointer:
        blobs[submitted] = blobs[module].replace(b"TOKEN", b"_ptr_view_safe")
        if option == "bm96":
            blobs[submitted] += (
                b"MXFP4_BLOCK_M = 96\n"
                b"module_name = 'E512_BM96_BN512_v0_spillcheck'\n"
                b"def outer():\n    if True:\n        if True:\n"
                b"            def stage_a_scale_tile(scale_k_tile: int, slot: int):\n"
                b"                lds_idx = slot * scale_slot_dw + wave_id * scale_sub_dw\n"
                b"                vector.store(s, lds_scale_i32, [lds_idx])\n\n"
                b"            def load_a_scale_tile(slot: int):\n"
                b"                return slot\n"
            )
        blobs[shared] += (
            b"_DLPACK_SAFE = (torch.uint8,)\n"
            b"def _view_safe(t): return t\n"
            b"def _ptr_view_safe(t): return flyc.from_c_void_p(fx.Uint8, t.data_ptr())\n"
        )
    reads = []

    def read(cmd):
        sha, name = cmd[5].split(":")
        assert sha == script["REVISION"]
        reads.append(name)
        return blobs.get(name, b"")

    _pin_moe_fixture(script, tmp_path, read)
    group = "STOREMASK_FILES" if pointer else "SOURCES"
    if tile:
        _pin_moe_fixture(script, tmp_path, read, "MOE_COMMON")
        script["MOE_TILES"][option] = (
            submitted,
            hashlib.sha256(blobs[submitted]).hexdigest(),
        )
        expected = [*script["MOE_COMMON"], submitted]
    elif pointer:
        _pin_moe_fixture(script, tmp_path, read, group)
    if not tile:
        expected = list(script[group])
    reads.clear()
    monkeypatch.setattr(subprocess, "check_output", read)
    solution, baseline = tmp_path / "solution", tmp_path / "baseline"
    main = script["main"]
    args = [str(tmp_path), str(solution), *flags, "--atom-reference"]
    for path in (tmp_path, solution, solution / "cases"):
        with pytest.raises(SystemExit):
            main([*args, str(path)])
    assert not reads and not solution.exists()
    main([*args, str(baseline)])
    assert reads == [*expected, *script["SOURCES"]]
    assert "from .atom_cases import make_cases" in (baseline / "kernel.py").read_text()
    assert (baseline / "oracle.py").is_file() and not (solution / "oracle.py").exists()
    assert "from ..kernels." in (baseline / "kernels/layout_utils.py").read_text()
    assert "from .kimi_fp4" in (baseline / module).read_text()
    assert "from .kernels." in (baseline / module).read_text()
    assert "from kernels." in (solution / submitted).read_text()
    assert "from_c_void_p" not in (baseline / shared).read_text()
    if option == "bm96":
        edited = (solution / submitted).read_text()
        compile(edited, submitted, "exec")
        assert "wave_id, arith.constant(tile_m // 32, index=True)" in edited
        assert "E512_BM96_BN512_v1_scales" in edited
        assert "                    vector.store(" in edited
        assert "scf.YieldOp([])\n\n            def load_a_scale_tile" in edited
        for bad in (
            edited.encode(),
            blobs[submitted].replace(b"96\n", b"128\n"),
            blobs[submitted] * 2,
        ):
            with pytest.raises(ValueError, match="BM96"):
                script["_protect_bm96_scales"](bad)
    if pointer:
        assert not (solution / module).exists() and not (baseline / submitted).exists()
        assert "flyc.from_c_void_p" in (solution / shared).read_text()
        assert Path(submitted).stem in (solution / "kernel.py").read_text()
        task = tmp_path / "kimi_moe"
        main([str(tmp_path), str(tmp_path / "second"), *flags, "--task", str(task)])
        assert not (task / "baseline" / submitted).exists()
        assert (task / "baseline" / module).is_file()
    else:
        assert "tile_n = 128" in (solution / module).read_text()
    assert "tile_n = 256" in (baseline / module).read_text()
    for root, src in ((baseline, module), (solution, submitted)):
        assert "gpu.barrier()" in (root / src).read_text()
        assert (root / "LICENSE").read_bytes() == blobs["LICENSE"]
        assert script["FULL_MOE"] in (root / "kernel.py").read_text()
    with pytest.raises(SystemExit):
        main([*args, str(tmp_path / "other")])
    blobs[submitted] += b"# changed\n"
    with pytest.raises(ValueError, match="unexpected zty_dev_moe blob"):
        main([str(tmp_path), str(tmp_path / "other"), *flags])
    assert not (tmp_path / "other").exists()
