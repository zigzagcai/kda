# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make a new gfx950 sort proposal using the two FlyDSL releases' common API.

Only use trusted dynamic exports. Never import a proposal or transfer an
earlier score to the result. The new package requires a fresh review and run.
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

from export_zty import DYNAMIC_HOST_SHA256, SORT_FILES, SORT_MODULE, _write


def encode_wait(call):
    # Same defaults and packing as FlyDSL 0.6.0 rocdl.cdna3.s_waitcnt for gfx950.
    limits = {"vmcnt": 63, "expcnt": 7, "lgkmcnt": 15}
    fields = {}
    if call.args or not call.keywords:
        raise ValueError("expected named gfx950 wait counters only")
    for item in call.keywords:
        key, value = item.arg, item.value
        if key not in limits or key in fields or not isinstance(value, ast.Constant):
            raise ValueError("expected distinct literal wait counters")
        count = limits[key] if value.value is None else value.value
        if type(count) is not int or not 0 <= count <= limits[key]:
            raise ValueError(f"invalid gfx950 {key} immediate")
        fields[key] = count
    counters = limits | fields
    vm = counters["vmcnt"]
    return (
        (vm & 15)
        | ((vm & 48) << 10)
        | (counters["expcnt"] << 4)
        | (counters["lgkmcnt"] << 8)
    )


def rewrite(source):
    tree = ast.parse(source.decode("utf-8"))
    if not any(
        isinstance(node, ast.ImportFrom)
        and not node.level
        and node.module == "flydsl.expr"
        and any(a.name == "rocdl" and a.asname == "fly_rocdl" for a in node.names)
        for node in tree.body
    ):
        raise ValueError("missing zty sort ROCDL import")
    # Python AST columns are UTF-8 byte offsets. Keep the remaining bytes,
    # including comments and the host launch sequence, exactly as supplied.
    offsets = [0, *(m.end() for m in re.finditer(rb"\r\n?|\n", source))]
    device_calls = {
        node
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        and fn.name in ("make_masks", "count_masks", "scatter_masks")
        and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "flyc.kernel"
            for d in fn.decorator_list
        )
        for stmt in fn.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
    }
    edits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.keywords:
            continue
        if ast.unparse(node.func) != "fly_rocdl.s_waitcnt":
            continue
        if node not in device_calls:
            raise ValueError("named wait outside a zty device body")
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        edits.append(
            (start, end, f"fly_rocdl.s_waitcnt(0x{encode_wait(node):04X})".encode())
        )
    if not edits:
        raise ValueError("no named zty wait to convert")
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    compile(source, SORT_MODULE, "exec")
    return source, len(edits)


def digest(files):
    h = hashlib.sha256()
    for key in sorted(files):
        if key.endswith(".py"):
            h.update(f"solution/{key}\0".encode() + files[key] + b"\0")
    return h.hexdigest()


def port(source, out, expected):
    known = {**SORT_FILES, "kernel.py": DYNAMIC_HOST_SHA256}
    if source.is_symlink() or not source.is_dir():
        raise ValueError("expected a regular sort package")
    for path in source.rglob("*"):
        if path.is_symlink() or not (
            (path.is_file() and str(path.relative_to(source)) in known)
            or (path.is_dir() and path == source / "kernels")
        ):
            raise ValueError("unexpected sort package entry")
    files = {name: (source / name).read_bytes() for name in known}
    for name, sha in known.items():
        if name != SORT_MODULE and hashlib.sha256(files[name]).hexdigest() != sha:
            raise ValueError(f"changed dynamic support file {name}")
    if digest(files) != expected:
        raise ValueError("wrong candidate digest")
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("write outside the input package")
    files[SORT_MODULE], count = rewrite(files[SORT_MODULE])
    _write(out, files)
    return {
        "source_digest": expected,
        "candidate_digest": digest(files),
        "waits": count,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--candidate-digest", required=True)
    args = cli.parse_args()
    print(json.dumps(port(args.source, args.out, args.candidate_digest)))
