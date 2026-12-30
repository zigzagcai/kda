# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from kda import export
from kda.judge.evaluator import artifact_digest
from kda.judge.packaging import pack_submission


def _submission(root, files=None, entrypoint="solution/kernel.py", **row_changes):
    solution = root / "workspace/solution"
    solution.mkdir(parents=True)
    for name, content in (files or {"kernel.py": "def run(): return 7\n"}).items():
        path = solution / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    submission = root / "submissions/cell-a/submission-1"
    submission.mkdir(parents=True)
    paths = pack_submission(solution, submission / "submission.tar.gz")
    (submission / "request.json").write_text(
        json.dumps(
            {
                "submission_id": submission.name,
                "kernel": "example",
                "token": submission.parent.name,
                "entrypoint": entrypoint,
            }
        )
    )
    row = {
        "submission_id": submission.name,
        "cell": submission.parent.name,
        "kernel": "example",
        "source": "authoritative",
        "correctness_passed": "True",
        "artifact_digest": artifact_digest(solution.parent, paths),
        **row_changes,
    }
    ledger = root / "ledger.csv"
    with ledger.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    (root / "LICENSE.txt").write_text("Example license text\n")
    config = root / "release.toml"
    config.write_text(
        'repo_id = "example/demo-kernel"\nversion = 1\n'
        'license = "apache-2.0"\nlicense_file = "LICENSE.txt"\n'
        'cuda_capabilities = ["10.0"]\n'
    )
    return submission, ledger, config, root / "export"


@pytest.fixture
def fake_builder(monkeypatch):
    def build(source_dir, kernel_builder, unique_id, *, backend="cuda"):
        package = next((source_dir / "torch-ext").iterdir())
        variant = source_dir / f"build/torch-{backend}"
        shutil.copytree(package, variant)
        (variant / "metadata.json").write_text(
            json.dumps({"id": f"_demo_{unique_id}", "digest": {"files": {}}})
        )

    monkeypatch.setattr(export, "_build", build)


def _load(hub_dir, backend="cuda"):
    variant = hub_dir / f"build/torch-{backend}"
    metadata = json.loads((variant / "metadata.json").read_text())
    spec = importlib.util.spec_from_file_location(
        metadata["id"], variant / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[metadata["id"]] = module
    spec.loader.exec_module(module)
    return module


def test_export_preserves_inputs_and_separates_same_named_modules(
    tmp_path, fake_builder
):
    modules = []
    search_path = sys.path.copy()
    for value in (1, 2):
        root = tmp_path / str(value)
        arguments = _submission(
            root,
            {
                "kernel.py": (
                    "import helper\n\ndef run(): return helper.VALUE\ndef prepare(): return run\n"
                ),
                "helper.py": f"VALUE = {value}\n",
            },
        )
        original = (arguments[0] / "submission.tar.gz").read_bytes()
        hub_dir = export.export_huggingface(*arguments)
        modules.append(_load(hub_dir))
        assert (arguments[0] / "submission.tar.gz").read_bytes() == original
        assert (
            (root / "workspace/solution/kernel.py")
            .read_text()
            .startswith("import helper")
        )
    assert [module.run() for module in modules] == [1, 2]
    assert all(
        module.__all__ == ["run"] and not hasattr(module, "prepare")
        for module in modules
    )
    assert sys.path == search_path


@pytest.mark.parametrize(
    "entrypoint",
    [
        "solution/kernel.py",
        "solution/package/kernel.py",
        "solution/package/__init__.py",
    ],
)
def test_entrypoints_and_local_import_roots(tmp_path, fake_builder, entrypoint):
    relative = Path(entrypoint).relative_to("solution")
    arguments = _submission(
        tmp_path,
        {
            relative.as_posix(): "from helper import VALUE\n\ndef run(): return VALUE\n",
            (relative.parent / "helper.py").as_posix(): "VALUE = 9\n",
        },
        entrypoint=entrypoint,
    )
    assert _load(export.export_huggingface(*arguments)).run() == 9


@pytest.mark.parametrize(
    ("source", "path", "expected"),
    [
        (
            "import os, helper as local\n",
            "kernel.py",
            "import os; from . import helper as local\n",
        ),
        (
            "from helper import value as result\n",
            "nested/module.py",
            "from ..helper import value as result\n",
        ),
        (
            "import helper.child as local\n",
            "kernel.py",
            "from .helper import child as local\n",
        ),
        (
            "if True: import helper; result = helper.VALUE\n",
            "kernel.py",
            "if True: from . import helper; result = helper.VALUE\n",
        ),
        (
            'text = "汉字"; import helper\n',
            "kernel.py",
            'text = "汉字"; from . import helper\n',
        ),
    ],
)
def test_rewrite_imports_preserves_binding_and_surrounding_code(source, path, expected):
    assert (
        export._rewrite_imports(source, Path(path), Path("."), {"helper"}) == expected
    )


@pytest.mark.parametrize(
    "source",
    [
        "import helper.child\n",
        "__import__('helper')\n",
        "importlib.import_module(name)\n",
    ],
)
def test_unsupported_imports_are_reported(source):
    with pytest.raises(ValueError, match="kernel.py:1"):
        export._rewrite_imports(source, Path("kernel.py"), Path("."), {"helper"})


@pytest.mark.parametrize(
    "changes",
    [
        {"correctness_passed": "False"},
        {"source": "advisory"},
        {"cell": "another-cell"},
        {"kernel": "another-task"},
        {"artifact_digest": "modified"},
    ],
)
def test_export_rejects_unverified_or_mismatched_artifacts(tmp_path, changes):
    arguments = _submission(tmp_path, **changes)
    with pytest.raises(ValueError):
        export.export_huggingface(*arguments)
    assert not arguments[3].exists()


def test_archive_changes_after_judging_are_rejected(tmp_path):
    arguments = _submission(tmp_path)
    (tmp_path / "workspace/solution/kernel.py").write_text("def run(): return 99\n")
    pack_submission(tmp_path / "workspace/solution", arguments[0] / "submission.tar.gz")
    with pytest.raises(ValueError, match="artifact_digest"):
        export.export_huggingface(*arguments)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("version = 1", "version = true"),
        ("version = 1", "version = 0"),
        ('cuda_capabilities = ["10.0"]', "cuda_capabilities = []"),
        ('repo_id = "example/demo-kernel"', 'repo_id = "example/../outside"'),
        ('repo_id = "example/demo-kernel"', 'repo_id = "example/class"'),
        ("demo-kernel", "demo_kernel"),
        ("demo-kernel", "Demo-kernel"),
        ("demo-kernel", "demo-"),
        ("demo-kernel", "x"),
    ],
)
def test_invalid_configuration(tmp_path, original, replacement):
    arguments = _submission(tmp_path)
    arguments[2].write_text(arguments[2].read_text().replace(original, replacement))
    with pytest.raises(ValueError):
        export.export_huggingface(*arguments)


def test_native_sources_require_a_different_build(tmp_path):
    arguments = _submission(
        tmp_path, {"kernel.py": "def run(): pass\n", "kernel.cu": "source"}
    )
    with pytest.raises(ValueError, match="native sources"):
        export.export_huggingface(*arguments)


def test_build_failure_leaves_no_partial_output(tmp_path, monkeypatch):
    arguments = _submission(tmp_path)

    def fail(*args):
        raise subprocess.CalledProcessError(1, "kernel-builder")

    monkeypatch.setattr(export, "_build", fail)
    with pytest.raises(subprocess.CalledProcessError):
        export.export_huggingface(*arguments)
    assert not arguments[3].exists()
    assert not list(tmp_path.glob(".kda-export-*"))


def test_existing_output_is_not_overwritten(tmp_path):
    arguments = _submission(tmp_path)
    arguments[3].mkdir()
    with pytest.raises(ValueError, match="already exists"):
        export.export_huggingface(*arguments)


@pytest.mark.parametrize("custom_card", [False, True])
def test_export_includes_card_for_official_upload(tmp_path, fake_builder, custom_card):
    arguments = _submission(tmp_path)
    if custom_card:
        (tmp_path / "CARD.md").write_text("# Custom kernel card\n")
        with arguments[2].open("a") as config:
            config.write('readme_file = "CARD.md"\n')
    hub_dir = export.export_huggingface(*arguments)
    readme = (hub_dir / "README.md").read_text()
    assert (hub_dir / "build/CARD.md").read_text() == readme
    if custom_card:
        assert readme == "# Custom kernel card\n"
    else:
        assert "# demo-kernel" in readme


def test_builder_separates_cuda_and_general_dependencies(tmp_path, fake_builder):
    arguments = _submission(tmp_path)
    with arguments[2].open("a") as config:
        config.write('python_depends = ["einops", "nvidia-cutlass-dsl"]\n')
    export.export_huggingface(*arguments)
    build = tomllib.loads((arguments[3] / "source/build.toml").read_text())
    assert build["general"]["python-depends"] == ["einops"]
    assert build["general"]["cuda"]["python-depends"] == ["nvidia-cutlass-dsl"]
    assert build["torch-noarch"]["cuda_capabilities"] == ["10.0"]


def test_builder_does_not_claim_parent_repository_provenance(tmp_path, monkeypatch):
    commands = []
    metadata_path = tmp_path / "metadata-cuda.json"

    def run(command, **kwargs):
        commands.append(command)
        if "create-pyproject" in command:
            metadata_path.write_text(
                json.dumps(
                    {
                        "provenance": {
                            "kernel": {"commit": "unrelated"},
                            "kernel-builder": {"version": "test"},
                        }
                    }
                )
            )

    monkeypatch.setattr(subprocess, "run", run)
    export._build(tmp_path, "kernel-builder", "example")
    metadata = json.loads(metadata_path.read_text())
    assert metadata["provenance"] == {"kernel-builder": {"version": "test"}}
    assert len(commands) == 3


def test_real_kernel_builder_round_trip(tmp_path):
    builder = shutil.which("kernel-builder")
    if builder is None:
        pytest.skip("kernel-builder is not installed")
    arguments = _submission(
        tmp_path,
        {
            "kernel.py": "from helper import VALUE\n\ndef run(): return VALUE\n",
            "helper.py": "VALUE = 37\n",
        },
    )
    hub_dir = export.export_huggingface(*arguments, kernel_builder=builder)
    assert _load(hub_dir).run() == 37
    assert (hub_dir / "build/CARD.md").read_text() == (
        hub_dir / "README.md"
    ).read_text()
    variant = hub_dir / "build/torch-cuda"
    metadata = json.loads((variant / "metadata.json").read_text())
    assert metadata["backend"] == {"type": "cuda", "archs": ["10.0"]}
    assert metadata["python-depends"] == ["nvidia-cutlass-dsl"]
    # kernel-builder 0.19.3 adds provenance in a separate step.
    assert "kernel" not in metadata.get("provenance", {})
    for relative_path, digest in metadata["digest"]["files"].items():
        observed = hashlib.sha256((variant / relative_path).read_bytes()).digest()
        assert base64.b64encode(observed).decode() == digest


def _flydsl_submission(root, **kwargs):
    args = _submission(
        root,
        files=kwargs.pop(
            "files", {"kernel.py": "import flydsl\ndef run(): return 17\n"}
        ),
        **{"gpu_model": "AMD Instinct MI355 OAM", "cuda_version": "HIP 7.18", **kwargs},
    )
    config = args[2]
    config.write_text(
        config.read_text().replace(
            'cuda_capabilities = ["10.0"]',
            'rocm_archs = ["gfx950"]\nflydsl_version = "0.2.2+zty.c9e477e"',
        )
    )
    return args


def test_flydsl_build_is_rocm_only_and_pins_the_installed_abi(
    tmp_path, fake_builder, monkeypatch
):
    args = _flydsl_submission(tmp_path)
    hub = export.export_huggingface(*args)
    build = tomllib.loads((args[-1] / "source/build.toml").read_text())
    assert build["general"]["backends"] == ["rocm"]
    assert build["general"]["python-depends"] == []
    assert "cuda" not in build["general"]
    assert build["torch-noarch"] == {"rocm_archs": ["gfx950"]}
    readme = (hub / "README.md").read_text()
    assert "flydsl==0.2.2+zty.c9e477e" in readme and "cuda" not in readme
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.6.0")
    with pytest.raises(ImportError, match="requires flydsl"):
        _load(hub, "rocm")
    monkeypatch.setitem(sys.modules, "flydsl", object())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.2.2+zty.c9e477e")
    assert _load(hub, "rocm").run() == 17


@pytest.mark.parametrize(
    "change",
    [
        {"gpu_model": "AMD Instinct MI300X"},
        {"cuda_version": "12.8"},
        {"files": {"kernel.py": "def run(): return 0\n"}},
        {"correctness_passed": "False"},
    ],
)
def test_flydsl_rejects_wrong_device_language_or_verdict(tmp_path, change):
    args = _flydsl_submission(tmp_path, **change)
    with pytest.raises(ValueError):
        export.export_huggingface(*args)
    assert not args[-1].exists()


def test_flydsl_rejects_explicit_triton_language(tmp_path):
    args = _flydsl_submission(tmp_path)
    path = args[0] / "request.json"
    request = json.loads(path.read_text())
    path.write_text(json.dumps(dict(request, language="triton")))
    with pytest.raises(ValueError, match="MI355X FlyDSL"):
        export.export_huggingface(*args)
    assert not args[-1].exists()


def test_flydsl_bundle_keeps_zty_helpers_private(tmp_path, fake_builder, monkeypatch):
    # zty_dev_moe uses the same package name as the Hugging Face loader.
    args = _flydsl_submission(
        tmp_path,
        files={
            "kernel.py": "from impl import run\n",
            "impl.py": "from kernels.helpers import value\ndef run(): return value\n",
            "kernels/helpers.py": "from flydsl import value\n",
        },
    )
    loader = object()
    monkeypatch.setitem(sys.modules, "kernels", loader)
    monkeypatch.setitem(sys.modules, "flydsl", type("DSL", (), {"value": 17}))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.2.2+zty.c9e477e")
    assert _load(export.export_huggingface(*args), "rocm").run() == 17
    assert sys.modules["kernels"] is loader
    assert "kernels.helpers" not in sys.modules


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("gfx950", "gfx942"),
        ('flydsl_version = "0.2.2+zty.c9e477e"', ""),
        ("0.2.2+zty.c9e477e", "latest"),
        ("rocm_archs", 'cuda_capabilities = ["10.0"]\nrocm_archs'),
        ("rocm_archs", 'python_depends = ["nvidia-cutlass-dsl"]\nrocm_archs'),
        ("rocm_archs", 'python_depends = ["flydsl"]\nrocm_archs'),
    ],
)
def test_flydsl_config_is_explicit(tmp_path, old, new):
    _, _, config, _ = _flydsl_submission(tmp_path)
    config.write_text(config.read_text().replace(old, new))
    with pytest.raises(ValueError):
        export.ExportConfig.read(config)


def test_real_rocm_kernel_builder_round_trip(tmp_path):
    builder = shutil.which("kernel-builder")
    if builder is None:
        pytest.skip("kernel-builder is not installed")
    args = _flydsl_submission(tmp_path)
    hub = export.export_huggingface(*args, kernel_builder=builder)
    variant = hub / "build/torch-rocm"
    metadata = json.loads((variant / "metadata.json").read_text())
    assert metadata["backend"] == {"type": "rocm", "archs": ["gfx950"]}
    assert metadata["python-depends"] == []
    assert "kernel" not in metadata.get("provenance", {})
    assert not (hub / "build/torch-cuda").exists()
    assert "LICENSE.txt" in metadata["digest"]["files"]
    assert (variant / "LICENSE.txt").read_bytes() == (
        tmp_path / "LICENSE.txt"
    ).read_bytes()
    for path, digest in metadata["digest"]["files"].items():
        observed = hashlib.sha256((variant / path).read_bytes()).digest()
        assert base64.b64encode(observed).decode() == digest
