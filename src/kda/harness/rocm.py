# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ROCm GPU discovery and admission without importing a GPU runtime on the host.

An index is the GPU ordinal in KFD topology (CPU nodes skipped). A lock is
taken on that index. Child processes receive the corresponding physical UUID,
never a HIP ordinal inherited from a differently scoped parent process.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

KFD = Path("/sys/class/kfd/kfd")
DRM = Path("/sys/class/drm")
DEV = Path("/dev")
DRIVER_VERSION = Path("/sys/module/amdgpu/version")
VISIBILITY = (
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


def enabled(torch=None) -> bool:
    """Allow a CPU launcher to select a target. Inside PyTorch check its build."""
    selected = os.environ.get("KDA_GPU_BACKEND", "auto").lower()
    if selected not in ("auto", "cuda", "rocm"):
        raise ValueError("KDA_GPU_BACKEND must be auto, cuda or rocm")
    if torch is not None:
        version = getattr(torch, "version", None)
        hip = getattr(version, "hip", None)
        cuda = getattr(version, "cuda", None)
        if (selected == "cuda" and hip) or (selected == "rocm" and cuda and not hip):
            raise RuntimeError("KDA_GPU_BACKEND disagrees with the PyTorch build")
        if hip or cuda:
            return bool(hip)
    if selected != "auto":
        return selected == "rocm"
    # A CPU launcher can target other hardware. Only infer ROCm from
    # an AMD allocation, never from another accelerator present on the host.
    return "ROCR_VISIBLE_DEVICES" in os.environ or "HIP_VISIBLE_DEVICES" in os.environ


@dataclass(frozen=True)
class Device:
    index: int
    gpu_id: int
    uuid: str
    render: Path
    sysfs: Path
    arch: str

    def read(self, name: str, default: str | None = None) -> str:
        try:
            return (self.sysfs / name).read_text().strip()
        except OSError:
            if default is None:
                raise
            return default

    @property
    def model(self) -> str:
        return self.read("product_name", f"AMD {self.arch}")

    @property
    def pci_bus(self) -> str:
        return self.sysfs.resolve(strict=True).name


def discover() -> list[Device]:
    """Read physical identities in stable KFD order and verify DRM bindings."""
    nodes = KFD / "topology/nodes"
    result = []
    mask = os.environ.get("ROCR_VISIBLE_DEVICES", "")
    uuid_only = mask and all(
        re.fullmatch("GPU-[0-9a-fA-F]{16}", token.strip()) for token in mask.split(",")
    )
    ordinal = -1
    for node in sorted(nodes.iterdir(), key=lambda p: int(p.name)):
        try:
            gpu_id = int((node / "gpu_id").read_text())
        except PermissionError:
            # KFD hides GPU properties for unmounted DRM nodes in a scoped
            # container. Only an explicit UUID allowlist remains unambiguous.
            if not uuid_only:
                raise
            ordinal += 1
            continue
        if not gpu_id:
            continue
        ordinal += 1
        props = dict(
            line.split()[:2]
            for line in (node / "properties").read_text().splitlines()
            if len(line.split()) >= 2
        )
        render = f"renderD{int(props['drm_render_minor'])}"
        sysfs = DRM / render / "device"
        uid = int(props["unique_id"])
        if not 0 < uid < 2**64 or uid != int((sysfs / "unique_id").read_text(), 16):
            raise RuntimeError(f"unverified KFD/DRM identity on {render}")
        major, minor = divmod(int(props["gfx_target_version"]), 10000)
        digit, step = divmod(minor, 100)
        device = Device(
            ordinal,
            gpu_id,
            f"GPU-{uid:016x}",
            DEV / "dri" / render,
            sysfs,
            f"gfx{major}{digit}{step:x}",
        )
        if any(
            d.uuid == device.uuid or d.gpu_id == gpu_id or d.render == device.render
            for d in result
        ):
            raise RuntimeError(f"ambiguous KFD topology at {render}")
        result.append(device)
    return result


def _restrict(cards: list[Device], mask: str) -> list[Device]:
    if mask.strip() in ("", "-1"):
        return []
    by_id = {key: d for i, d in enumerate(cards) for key in (str(i), d.uuid.lower())}
    try:
        selected = [by_id[token.strip().lower()] for token in mask.split(",")]
    except KeyError as exc:
        raise ValueError(f"unknown or unavailable ROCm GPU {exc.args[0]!r}") from exc
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate ROCm GPU in visibility mask")
    return selected


def visible_devices() -> list[Device]:
    """Respect device mounts and visibility at both the ROCr and HIP layers."""
    if not (DEV / "kfd").exists():
        return []
    cards = [d for d in discover() if d.render.exists()]
    if "ROCR_VISIBLE_DEVICES" in os.environ:
        cards = _restrict(cards, os.environ["ROCR_VISIBLE_DEVICES"])
    masks = {os.environ[k] for k in VISIBILITY[1:] if k in os.environ}
    if len(masks) > 1:
        raise ValueError(
            "ambiguous HIP device masks. Use ROCR_VISIBLE_DEVICES with physical UUIDs"
        )
    if masks:
        cards = _restrict(cards, masks.pop())
    return cards


def selected_devices(gpus: Iterable[int | str]) -> list[Device]:
    """An explicit list can only narrow the visible allocation."""
    allowed = {d.index: d for d in visible_devices()}
    try:
        cards = [allowed[int(g)] for g in gpus]
    except KeyError as exc:
        raise ValueError(
            f"ROCm GPU {exc.args[0]} is outside the visible allocation"
        ) from exc
    if not cards or len(set(cards)) != len(cards):
        raise ValueError("expected a nonempty, distinct ROCm GPU allocation")
    return cards


def child_env(cards: list[Device], env: Mapping[str, str]) -> dict[str, str]:
    if not cards:
        raise ValueError("empty ROCm GPU allocation")
    return {
        # Keep thread pools small unless the operator specified a limit.
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        **{k: v for k, v in env.items() if k not in VISIBILITY},
        "KDA_GPU_BACKEND": "rocm",
        "ROCR_VISIBLE_DEVICES": ",".join(d.uuid for d in cards),
    }


def device_paths(cards: list[Device]) -> list[Path]:
    return [DEV / "kfd", *(d.render for d in cards)]


def docker_kwargs(gpus: Iterable[int | str], env: Mapping[str, str]) -> dict:
    """Grant only /dev/kfd and the selected render nodes. No privileged mode."""
    cards = selected_devices(gpus)
    paths = device_paths(cards)
    return {
        "environment": child_env(cards, env),
        "devices": [f"{p}:{p}:rw" for p in paths],
        "group_add": sorted({str(p.stat().st_gid) for p in paths}),
    }


def _process_vram(process: Path, gpu_id: int) -> int:
    try:
        return int((process / f"vram_{gpu_id}").read_text())
    except FileNotFoundError:
        # KFD creates these three entries per *process device*. In a
        # render-node-scoped container this can be a strict subset of the
        # host's GPUs. A missing counter alone cannot establish exclusion.
        devices = {"stats": set(), "sdma": set(), "vram": set()}
        for entry in process.iterdir():
            kind, _, suffix = entry.name.partition("_")
            if kind in devices and suffix.isdecimal():
                devices[kind].add(int(suffix))
        scope = devices["stats"]
        if (
            not scope
            or gpu_id in scope
            or scope != devices["sdma"]
            or scope != devices["vram"]
        ):
            raise
        return 0


def compute_pids(card: Device) -> list[int]:
    """Live KFD contexts with VRAM or a queue on this GPU, in the host namespace.

    Ignore exits during enumeration. Permission errors and missing KFD process
    accounting propagate to the caller, since they cannot attest an idle GPU.
    """
    pids = []
    for process in (KFD / "proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            usage = _process_vram(process, card.gpu_id)
            if usage or _has_queue(process, card.gpu_id):
                pids.append(int(process.name))
        except (FileNotFoundError, ProcessLookupError):
            if process.exists():
                raise
    return sorted(pids)


def _has_queue(process: Path, gpu_id: int) -> bool:
    for queue in (process / "queues").iterdir():
        try:
            if int((queue / "gpuid").read_text()) == gpu_id:
                return True
        except (FileNotFoundError, ProcessLookupError):
            if queue.exists():
                raise
    return False


def driver_version() -> str:
    try:
        return DRIVER_VERSION.read_text().strip()
    except FileNotFoundError:
        # An in-tree amdgpu driver is versioned with the kernel.
        return f"amdgpu Linux {os.uname().release}"


def runtime_version(env: Mapping[str, str]) -> str | None:
    """Use a labelled value in KDA's historical cuda_version column."""
    for name in ("HIP_VERSION", "ROCM_VERSION", "ROCM_VERSION_FULL"):
        if match := re.match(r"\d+\.\d+(?:\.\d+)*", env.get(name, "")):
            return f"{'HIP' if name == 'HIP_VERSION' else 'ROCm'} {match[0]}"
    return None
