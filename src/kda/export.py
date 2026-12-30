# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export an accepted submission without changing its development workspace."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import keyword
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .judge.evaluator import artifact_digest, extract_archive


@dataclass(frozen=True)
class ExportConfig:
    repo_id: str
    version: int
    license: str
    license_file: Path
    cuda_capabilities: tuple[str, ...] = ()
    python_depends: tuple[str, ...] = ("nvidia-cutlass-dsl",)
    readme_file: Path | None = None
    rocm_archs: tuple[str, ...] = ()
    flydsl_version: str | None = None

    @property
    def name(self) -> str:
        return self.repo_id.split("/")[1]

    @classmethod
    def read(cls, path: Path) -> ExportConfig:
        path = Path(path).resolve()
        data = tomllib.loads(path.read_text())
        for field in ("license_file", "readme_file"):
            if field in data:
                data[field] = (path.parent / data[field]).resolve()
        for field in ("cuda_capabilities", "rocm_archs", "python_depends"):
            if field in data:
                values = data[field]
                if not isinstance(values, list) or not all(
                    isinstance(value, str) and value for value in values
                ):
                    raise ValueError(f"{field} must be a list of nonempty strings")
                data[field] = tuple(values)
        if "rocm_archs" in data:
            if "cuda_capabilities" in data or data["rocm_archs"] != ("gfx950",):
                raise ValueError('MI355X export requires only rocm_archs = ["gfx950"]')
            version = data.get("flydsl_version")
            if not isinstance(version, str) or not re.fullmatch(
                r"[0-9]+(?:\.[0-9]+){2}(?:[a-zA-Z0-9.+_-]*[a-zA-Z0-9])?", version
            ):
                raise ValueError(
                    "pin flydsl_version to the tested distribution version"
                )
            # The zty compiler embeds its build-time dependencies. Do not
            # require a separate tvm_ffi Python installation in the worker.
            data.setdefault("python_depends", ())
            if any(
                name.startswith("nvidia-") or name == "flydsl"
                for name in data["python_depends"]
            ):
                raise ValueError(
                    "FlyDSL is supplied by the ROCm runtime, use flydsl_version"
                )
        elif "flydsl_version" in data:
            raise ValueError("flydsl_version requires rocm_archs")
        config = cls(**data)
        if not re.fullmatch(r"[\w-]+/[A-Za-z_][\w-]*", config.repo_id):
            raise ValueError("repo_id must be an owner/name with a Python module name")
        if not re.fullmatch(r"[a-z][a-z0-9-]*[a-z0-9]", config.name):
            raise ValueError(
                "kernel-builder requires a lowercase, dash-separated kernel name "
                "of at least two characters starting with a letter and ending "
                "with a letter or digit"
            )
        if keyword.iskeyword(config.name.replace("-", "_")):
            raise ValueError("the kernel name must not be a Python keyword")
        if type(config.version) is not int or config.version < 1:
            raise ValueError("version must be a positive integer")
        if not config.rocm_archs and (
            not config.cuda_capabilities
            or not all(
                re.fullmatch(r"\d+\.\d+[af]?", capability)
                for capability in config.cuda_capabilities
            )
        ):
            raise ValueError("cuda_capabilities must explicitly list supported GPUs")
        if not isinstance(config.license, str) or not config.license.strip():
            raise ValueError("license must be explicitly specified")
        if not config.license_file.read_text().strip():
            raise ValueError("license_file must contain the license text")
        return config


def _submission_record(submission_dir: Path, ledger_path: Path) -> tuple[dict, dict]:
    request = json.loads((submission_dir / "request.json").read_text())
    if request.get("submission_id") != submission_dir.name:
        raise ValueError("submission_id does not match its directory")
    if request.get("token") != submission_dir.parent.name:
        raise ValueError("submission token does not match its directory")
    with ledger_path.open(newline="") as ledger:
        rows = [
            row
            for row in csv.DictReader(ledger)
            if row.get("submission_id") == request["submission_id"]
            and row.get("cell") == request["token"]
            and row.get("kernel") == request.get("kernel")
        ]
    if len(rows) != 1:
        raise ValueError("expected one matching submission in the authoritative ledger")
    row = rows[0]
    if row.get("source") != "authoritative" or row.get("correctness_passed") != "True":
        raise ValueError(
            "only correctness-passing authoritative submissions can export"
        )
    return request, row


def _relative_prefix(source_dir: Path, import_root: Path) -> str:
    common = 0
    for source_part, root_part in zip(source_dir.parts, import_root.parts):
        if source_part != root_part:
            break
        common += 1
    parents = "." * (len(source_dir.parts) - common + 1)
    destination = ".".join(import_root.parts[common:])
    return parents + (destination + "." if destination else "")


def _rewrite_imports(
    source: str, relative_path: Path, import_root: Path, local_modules: set[str]
) -> str:
    tree = ast.parse(source, filename=str(relative_path))
    prefix = _relative_prefix(relative_path.parent, import_root)
    lines = source.encode().splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    replacements = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dynamic = (
                isinstance(node.func, ast.Name) and node.func.id == "__import__"
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"import_module", "spec_from_file_location"}
            )
            if dynamic:
                raise ValueError(
                    f"{relative_path}:{node.lineno}: dynamic imports require manual packaging"
                )
        replacement = None
        if isinstance(node, ast.Import):
            statements = []
            changed = False
            for alias in node.names:
                if alias.name.split(".")[0] not in local_modules:
                    statements.append(f"import {ast.unparse(alias)}")
                    continue
                changed = True
                if "." in alias.name:
                    if alias.asname is None:
                        raise ValueError(
                            f"{relative_path}:{node.lineno}: dotted local imports need an alias"
                        )
                    parent, name = alias.name.rsplit(".", 1)
                    statements.append(
                        f"from {prefix}{parent} import {name} as {alias.asname}"
                    )
                else:
                    statements.append(
                        f"from {prefix.rstrip('.') or prefix} import {ast.unparse(alias)}"
                    )
            if changed:
                replacement = "; ".join(statements)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.split(".")[0] in local_modules
        ):
            names = ", ".join(ast.unparse(alias) for alias in node.names)
            replacement = f"from {prefix}{node.module} import {names}"
        if replacement is not None:
            start = starts[node.lineno - 1] + node.col_offset
            end = starts[node.end_lineno - 1] + node.end_col_offset
            replacements.append((start, end, replacement.encode()))
    encoded = source.encode()
    for start, end, replacement in sorted(replacements, reverse=True):
        encoded = encoded[:start] + replacement + encoded[end:]
    rewritten = encoded.decode()
    ast.parse(rewritten, filename=str(relative_path))
    return rewritten


def _package_solution(solution: Path, entrypoint: Path, package: Path) -> None:
    import_root = entrypoint.parent
    local_modules = {
        path.stem if path.is_file() else path.name
        for path in (solution / import_root).iterdir()
        if path.suffix == ".py" or path.is_dir()
    }
    adapted = package / "_solution"
    shutil.copytree(solution, adapted)
    for path in sorted(adapted.rglob("*.py")):
        relative = path.relative_to(adapted)
        if any(
            not part.isidentifier() or keyword.iskeyword(part)
            for part in relative.with_suffix("").parts
        ):
            raise ValueError(f"not a Python module path: {relative}")
        source = path.read_text()
        rewritten = _rewrite_imports(source, relative, import_root, local_modules)
        if rewritten != source:
            path.write_text(rewritten)
        for parent in path.parents:
            if not parent.is_relative_to(adapted):
                break
            initializer = parent / "__init__.py"
            if not initializer.exists():
                initializer.touch()
    module_parts = ["_solution", *entrypoint.with_suffix("").parts]
    if module_parts[-1] == "__init__":
        module_parts.pop()
    parent = "." + ".".join(module_parts[:-1])
    (package / "__init__.py").write_text(
        f"from {parent} import {module_parts[-1]} as _entrypoint\n"
        '\nrun = _entrypoint.run\n__all__ = ["run"]\n'
    )


def _build(
    source_dir: Path, kernel_builder: str, unique_id: str, *, backend: str = "cuda"
) -> None:
    subprocess.run(
        [kernel_builder, "create-pyproject", "--unique-id", unique_id, str(source_dir)],
        check=True,
    )
    metadata_path = source_dir / f"metadata-{backend}.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.get("provenance", {}).pop("kernel", None)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    subprocess.run(
        [sys.executable, "-B", "setup.py", "build_kernel", f"--backends={backend}"],
        cwd=source_dir,
        check=True,
    )
    subprocess.run([kernel_builder, "hash", str(source_dir)], check=True)


def _flydsl_package(package: Path, version: str) -> None:
    # The builder's dependency registry does not contain FlyDSL. Pin the
    # external distribution in the package, including its local version.
    def uses_flydsl(path):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import) and any(
                item.name.split(".")[0] == "flydsl" for item in node.names
            ):
                return True
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and (node.module or "").split(".")[0] == "flydsl"
            ):
                return True
        return False

    if not any(uses_flydsl(p) for p in (package / "_solution").rglob("*.py")):
        raise ValueError("expected a FlyDSL import in the submitted sources")
    initializer = package / "__init__.py"
    initializer.write_text(
        "from importlib.metadata import version as _distribution_version\n"
        f"if _distribution_version('flydsl') != {version!r}:\n"
        f"    raise ImportError('This kernel requires flydsl=={version}')\n"
        + initializer.read_text()
    )


def export_huggingface(
    submission_dir: Path,
    ledger_path: Path,
    config_path: Path,
    output_dir: Path,
    *,
    kernel_builder: str = "kernel-builder",
) -> Path:
    """Package an accepted CuTe or MI355X FlyDSL submission for local testing."""
    submission_dir = Path(submission_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    config = ExportConfig.read(config_path)
    request, row = _submission_record(submission_dir, Path(ledger_path))
    rocm = bool(config.rocm_archs)
    if rocm != row.get("cuda_version", "").startswith("HIP "):
        raise ValueError("export backend does not match the authoritative ledger")
    if rocm and (
        not re.search(r"\bMI355X?\b", row.get("gpu_model", ""), re.IGNORECASE)
        or request.get("language", "flydsl") != "flydsl"
    ):
        raise ValueError("expected an MI355X FlyDSL submission")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".kda-export-", dir=output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        extracted = staging / "extracted"
        relpaths = extract_archive(submission_dir / "submission.tar.gz", extracted)
        digest = artifact_digest(extracted, relpaths)
        if digest != row["artifact_digest"]:
            raise ValueError(
                "submission artifact_digest does not match the authoritative ledger"
            )
        entrypoint = Path(request["entrypoint"])
        if entrypoint.as_posix() not in relpaths or entrypoint.suffix != ".py":
            raise ValueError("entrypoint must be a submitted Python file")
        if any(
            Path(path).suffix != ".py" and Path(path).suffix != ".json"
            for path in relpaths
        ):
            raise ValueError(
                "export supports Python and JSON files; native sources need a separate build"
            )
        export_root = staging / "export"
        source_dir = export_root / "source"
        package = source_dir / "torch-ext" / config.name.replace("-", "_")
        package.mkdir(parents=True)
        _package_solution(
            extracted / "solution", entrypoint.relative_to("solution"), package
        )
        shutil.copyfile(config.license_file, package / "LICENSE.txt")
        if config.flydsl_version:
            _flydsl_package(package, config.flydsl_version)
        backend = "rocm" if rocm else "cuda"
        capabilities = (
            f"rocm_archs = {json.dumps(config.rocm_archs)}\n"
            if rocm
            else f"cuda_capabilities = {json.dumps(config.cuda_capabilities)}\n"
        )
        cuda_deps = (
            ""
            if rocm
            else "[general.cuda]\n"
            f"python-depends = {json.dumps([name for name in config.python_depends if name == 'nvidia-cutlass-dsl'])}\n\n"
        )
        build_config = (
            "[general]\n"
            f"name = {json.dumps(config.name)}\n"
            f"version = {config.version}\nedition = 5\n"
            f"license = {json.dumps(config.license)}\n"
            f'backends = ["{backend}"]\n'
            f"python-depends = {json.dumps([name for name in config.python_depends if name != 'nvidia-cutlass-dsl'])}\n\n"
            f"{cuda_deps}"
            "[general.hub]\n"
            f"repo-id = {json.dumps(config.repo_id)}\n\n"
            "[torch-noarch]\n"
            f"{capabilities}"
        )
        (source_dir / "build.toml").write_text(build_config)
        identity = hashlib.sha256(
            (
                "kda-export-1\n" + digest + build_config + (config.flydsl_version or "")
            ).encode()
        ).hexdigest()[:16]
        if rocm:
            _build(source_dir, kernel_builder, identity, backend="rocm")
        else:
            _build(source_dir, kernel_builder, identity)
        hub_dir = export_root / "hub"
        shutil.copytree(source_dir / "build", hub_dir / "build")
        tags = "rocm, flydsl, gfx950" if rocm else "cuda, cute-dsl"
        language = "FlyDSL" if rocm else "CuTe-DSL"
        readme = (
            config.readme_file.read_text()
            if config.readme_file
            else (
                "---\nlibrary_name: kernels\n"
                f"license: {json.dumps(config.license)}\n"
                f"tags: [{tags}]\n---\n\n"
                f"# {config.name}\n\n"
                f"{language} kernel for `{request['kernel']}`.\n\n"
                "Exposes the submission's `run` function.\n"
            )
        )
        if rocm:
            readme += (
                "\n\nRequires AMD Instinct MI355X (gfx950), ROCm PyTorch and "
                f"a preinstalled `flydsl=={config.flydsl_version}` distribution.\n"
            )
        (hub_dir / "README.md").write_text(readme)
        (hub_dir / "build/CARD.md").write_text(readme)
        export_root.rename(output_dir)
    return output_dir / "hub"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-builder", default="kernel-builder")
    args = parser.parse_args(argv)
    try:
        hub_dir = export_huggingface(
            args.submission_dir,
            args.ledger,
            args.config,
            args.output,
            kernel_builder=args.kernel_builder,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        SyntaxError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(
        f"Packaged kernel: {hub_dir}\nValidate the exported package before publishing."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
