# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The portable proposal is a new export, produced without importing FlyDSL."""

import ast
import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2] / "examples/rocm"
SOURCE = """from flydsl.expr import rocdl as fly_rocdl
@flyc.kernel(name="test")
def scatter_masks():
    label = '间隔'; fly_rocdl.s_waitcnt(lgkmcnt=0)  # LDS only
    fly_rocdl.s_barrier()
    fly_rocdl.s_waitcnt(
        vmcnt=17, expcnt=1, lgkmcnt=None,
    )
    fly_rocdl.s_waitcnt(0)
""".encode()


@pytest.fixture()
def util(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return SimpleNamespace(**runpy.run_path(str(ROOT / "port_zty_sort.py")))


def test_positional_wait_preserves_other_bytes_and_counters(util):
    source = SOURCE.replace(b"\n", b"\r\n")
    result, count = util.rewrite(source)
    assert count == 2
    expected = source.replace(b"lgkmcnt=0", b"0xC07F").replace(
        b"\r\n        vmcnt=17, expcnt=1, lgkmcnt=None,\r\n    ", b"0x4F11"
    )
    assert result == expected
    with pytest.raises(ValueError, match="no named"):
        util.rewrite(result)
    with pytest.raises(ValueError, match="outside"):
        util.rewrite(SOURCE + b"fly_rocdl.s_waitcnt(lgkmcnt=0)\n")
    with pytest.raises(ValueError, match="import"):
        util.rewrite(SOURCE.split(b"\n", 1)[1])
    for vm in range(64):
        call = ast.parse(f"wait(vmcnt={vm}, lgkmcnt=0, expcnt=0)", mode="eval").body
        encoded = util.encode_wait(call)
        assert encoded & 0x3FF0 == 0
        assert (encoded >> 14) * 16 + (encoded & 15) == vm


@pytest.mark.parametrize(
    "args",
    [
        "vmcnt=64",
        "lgkmcnt=16",
        "expcnt=8",
        "vmcnt=-1",
        "vmcnt=False",
        "vmcnt=unknown",
        "**values",
        "other=1",
        "0,lgkmcnt=1",
        "expcnt=0,expcnt=0",
    ],
)
def test_only_unambiguous_literal_counters(util, args):
    with pytest.raises(ValueError):
        util.rewrite(SOURCE.replace(b"lgkmcnt=0", args.encode()))


def test_port_requires_frozen_inputs_and_new_destination(util, tmp_path, monkeypatch):
    src, dest = tmp_path / "source", tmp_path / "ported"
    blobs = {
        "LICENSE": b"license",
        "kernels/__init__.py": b"",
        "kernel.py": b"host",
        util.SORT_MODULE: SOURCE,
    }
    for name, data in blobs.items():
        path = src / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        if name == "kernel.py":
            monkeypatch.setitem(util.port.__globals__, "DYNAMIC_HOST_SHA256", sha)
        else:
            monkeypatch.setitem(util.SORT_FILES, name, sha)
    original = util.digest(blobs)
    with pytest.raises(ValueError, match="digest"):
        util.port(src, dest, "0" * 64)
    with pytest.raises(ValueError, match="outside"):
        util.port(src, src / "nested", original)
    (src / "link").symlink_to(src / "kernel.py")
    with pytest.raises(ValueError, match="entry"):
        util.port(src, dest, original)
    (src / "link").unlink()
    (src / "LICENSE").write_bytes(b"changed")
    with pytest.raises(ValueError, match="support"):
        util.port(src, dest, original)
    (src / "LICENSE").write_bytes(blobs["LICENSE"])
    assert not dest.exists()
    result = util.port(src, dest, original)
    assert result["source_digest"] == original
    assert result["candidate_digest"] != original
    assert result["waits"] == 2
    assert (src / util.SORT_MODULE).read_bytes() == SOURCE
    assert (dest / "kernel.py").read_bytes() == blobs["kernel.py"]
    with pytest.raises(FileExistsError):
        util.port(src, dest, original)
