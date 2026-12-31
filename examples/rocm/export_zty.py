# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export an integration sample from a pinned local zty_dev_moe Git tree."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from string import Template

REVISION = "c9e477e59005a72915c7d3b779761ee6c25bb489"
ROOT = Path(__file__).resolve().parent
SCATTER = "kimi_mxfp4_scatter_reduce_q_16384"
FULL_MOE = "run_kimi_fp4_mxfp4_moe_16384_all_flydsl"
MOE_MODULE = "kimi_fp4_moe_16384_opt_simplify.py"
STOREMASK_MODULE = "kimi_fp4_moe_16384_opt_bm128_storemask.py"
BM128_REVIEWED_SHA256 = (
    "f3252999690881a96844ef7f1b9635a1718a2c676b56162a0c46497a4ba4e3a4"
)
GEMM_MODULE = "kernels/fp4_gemm_4wave.py"
GEMM_REVIEWED_SHA256 = (
    "90ad1d22d3cf8e1be260856885f6bd429c176a2daeaf9010762c184f5ad7e66b"
)
GEMM_FILES = {
    "LICENSE": "4b2afd32fc489b828501b55833768c0f649ab3626498c1f58f07466f14d425b4",
    "kernels/__init__.py": "3a9627c4d08bb841e745d7186f9151ddce0cd4539b5c663efdb7eabc85b68e7b",
    GEMM_MODULE: "b031da1d958e5c279a7dfea1a8f3263eaddc1700c0bfd218ebc26f4a6ab57f64",
    "kernels/fp8_gemm_utils.py": "5e46ffc4b11563f8b6a14ed580c7645e44e17acb1ef02421ff8bceacde1a052a",
}
SORT_MODULE = "kernels/moe_sorting_kernel.py"
DYNAMIC_HOST_SHA256 = "c76d1d0e866408c4da126d38a9b8c7383b99f25bb58ea7d228a83b388903de7b"
# Each stage was reviewed separately against dynamic. Also pin the result
# of applying the non-overlapping edits together.
DYNAMIC_EDITS = {
    "dynamic-scatter": (
        "dynamic",
        "scatter",
        "7dd39755055d9fbd0b7616513e36d574d0ad63b6b715a10ea92d96870f48bf48",
    ),
    "dynamic-counts": (
        "dynamic",
        "counts",
        "c51cb4f4edf233268f4fb0c6abba62944297ed14479d356bf75a3f04779f24be",
    ),
    "dynamic-combined": (
        "dynamic-counts",
        "scatter",
        "ebf61072b8900998e7c12e3b891cf1a05263637b4bdffa31aface112b6e4b527",
    ),
    "dynamic-fleet-scatter": (
        "dynamic",
        "fleet_scatter",
        "7cc73ae4ee8969714db3a15e7bef59a7717780b1b80113bc56ced66f44da7651",
    ),
    "dynamic-fleet-counts": (
        "dynamic",
        "fleet_counts",
        "65ff5126af15d1b65c104c780a4197e3b945e5d937685294616d08483e5263c5",
    ),
    "dynamic-fleet": (
        "dynamic-fleet-counts",
        "fleet_scatter",
        "d5049967c13365fbf5cfc4f8c3c1e5d8b7c915182b78b010c5b2cb18f28a635b",
    ),
}
SORT_MODES = ("serial", "parallel", "bitmask", "dynamic", *DYNAMIC_EDITS, "reviewed")
SORT_REVIEWED_SHA256 = {
    SORT_MODULE: "d73db57d855b558a6353e02e5b0d0489da28961eb5d25cc51e917b1ae952b288",
    "kernel.py": "fe5eb8204099ce1ad24a9e90fae6ec7b691e491d6402e387b3a1f32d1e7e03c0",
}
SORT_FILES = {
    "LICENSE": GEMM_FILES["LICENSE"],
    "kernels/__init__.py": GEMM_FILES["kernels/__init__.py"],
    SORT_MODULE: "c640f2395c604912a22fb5a8429735001d794486ba932c5619ac37d2e63e1fcf",
}
BM16_MODULE = "kimi_fp4_moe_small_bm16.py"
BM16_HELPERS = "kimi_fp4_moe_16384_opt.py"
BM16_REVIEWED_SHA256 = (
    "19695a4a016a655b9ce761a51a8aacce8d7cc2a5e0a1fb8b1da1b508b87aa342"
)
XCD_MODULE_SHA256 = "c6a71df67bbc5fdf16225791d8d3b6ec4c34e9ccf76f8300ed488867d2ac3a15"
SKIP_PADDING_MODULE_SHA256 = (
    "e621e8a95fd6d4b196aaf0b74056f8c2a3f25c1e56f7a401dbff5ca58ddc77ba"
)
MOE_COMMON = {
    "LICENSE": GEMM_FILES["LICENSE"],
    "kimi_fp4_moe_16384.py": "615949a8f53301c73c1eab350a5f2474475d625b25a8f6749affab46cf3956c1",
    "kernels/__init__.py": GEMM_FILES["kernels/__init__.py"],
    "kernels/kernels_common.py": "93536cf7039256d26b8900f65562bef1024c7d730c7f052ab476ffbd94691af3",
    "kernels/layout_utils.py": "44b9463aef6c996c84537a87de6290e65f05d25340808594332e06c8589bdf1c",
    "kernels/mfma_epilogues.py": "071457932daed25a3f7a5b74afe91c765c496b982ce08787521df38cf13e2bcf",
    "kernels/mfma_preshuffle_pipeline.py": "f1e522e8cb46578e2013f2f90955f44b1eb3cd51c4fc7e1deae1169abb8aa8d5",
}
SOURCES = {
    **MOE_COMMON,
    MOE_MODULE: "2fa487e9b0047b982f71f9c1b62ea848c867e7d4833e473478e0931f20c0767c",
}
STOREMASK_FILES = {
    **MOE_COMMON,
    STOREMASK_MODULE: "9d1923ff7c7a2b0a02ef434f527478c382927f21f3001133bba82dccdbe6f2e4",
}
BM16_FILES = {
    **MOE_COMMON,
    BM16_HELPERS: "b9468e75bec79ab9831865088181a73a2eb401e1daca160f00539d30a0b00201",
    BM16_MODULE: "2c0694866f3c1270afae380453978874cf507c3663b3afe0f92b73e4ec4ecc1f",
}
# Pointer-based, full 16384-token MoE implementations. Keep the source
# identity separate from the synchronized export used for judging.
MOE_TILES = {
    "bm128": (BM16_HELPERS, BM16_FILES[BM16_HELPERS]),
    "bm128-bn512": (
        "kimi_fp4_moe_16384_opt_bm128_bn512.py",
        "e91ccfe86edac9b008853a88f33055b5ba551fa1c6eb7e3fd14649c8556bbb83",
    ),
    "bm128-bn512-all": (
        "kimi_fp4_moe_16384_opt_bm128_bn512_all.py",
        "0f49a2753a25eec183b8bebbbb4eb0fe7aedfbdd3f3217977e59b663bbbcd4ff",
    ),
    "bm96": (
        "kimi_fp4_moe_16384_opt_bm96.py",
        "98ce12eb9b50d7e9ff9ebdba6913b30e621ff3aba5e084453b73f01e6ab3c0a1",
    ),
    "bm128p64": (
        "kimi_fp4_moe_16384_opt_bm128p64.py",
        "5949bb0819e7d19466dc312ce3ddfcb202906a65b6ad22783f7b5988e1b781bf",
    ),
}


def _helpers(data: bytes, *, bm16=False, pointers=False) -> bytes:
    """Extract only dependencies of the all-FlyDSL module, without importing AITER.

    Its sibling also defines an unrelated mixed AITER/FlyDSL path. Recent AITER
    builds require a different FlyDSL ABI and reject this pinned compiler.
    """
    text = data.decode()
    names = {"TOKEN", "MODEL_DIM", "INTER_DIM", "EXPERTS", "TOPK", "_run_compiled"}
    parts = [f"# Extracted from zigzagcai/zty_FlyDSL@{REVISION}, kimi_fp4_moe_16384.py"]
    if bm16 or pointers:
        names.update({"_DLPACK_SAFE", "_view_safe", "_ptr_view_safe"})
        parts.extend(
            (
                "from __future__ import annotations",
                "import torch",
                "import flydsl.compiler as flyc",
                "import flydsl.expr as fx",
            )
        )
    if bm16:
        names.add("_barrier")
        parts.append("from flydsl._mlir.dialects import llvm")
    for stmt in ast.parse(text).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
        elif isinstance(stmt, ast.FunctionDef):
            name = stmt.name
        else:
            continue
        if name in names:
            parts.append(ast.get_source_segment(text, stmt))
            names.remove(name)
    if names:
        raise ValueError(f"Missing zty helpers: {sorted(names)}")
    return ("\n".join(parts) + "\n").encode()


def _protect_lds(data: bytes) -> bytes:
    """Keep all four waves' reads ahead of the next fill of the same A slot."""
    before = b"            dma_x_tile_to_lds(next_a_tile, lds_x_slots[next_a_slot])"
    if data.count(before) != 1:
        raise ValueError("Unexpected zty GEMM1 staging sequence")
    return data.replace(
        before,
        b"            # KDA modification: finish all waves' LDS reads before slot reuse.\n"
        b"            gpu.barrier()\n" + before,
    )


def _tune_gemm2(data: bytes) -> bytes:
    """Retile only the pinned MI355X down projection and give it a new JIT name."""
    start = b"\ndef compile_kimi_mxfp4_gemm2_mxfp4out_16384():\n"
    end = b"\ndef kimi_mxfp4_gemm2_mxfp4out_16384(\n"
    if (
        data.count(start) != 1
        or data.count(end) != 1
        or data.index(start) >= data.index(end)
    ):
        raise ValueError("Unexpected zty GEMM2 boundaries")
    head, _, rest = data.partition(start)
    body, _, tail = rest.partition(end)
    # Halve the N tile and its C-shuffle width together. Double the persistent
    # grid to cover the additional tiles while keeping the same AGPR split.
    for old, new in (
        (b"    tile_n = 256\n", b"    tile_n = 128\n"),
        (b"    persistent_ctas = 256\n", b"    persistent_ctas = 512\n"),
        (
            b"                    cshuffle_nlane=32,\n",
            b"                    cshuffle_nlane=16,\n",
        ),
        (b'_v8_dppamax"\n', b'_v8_dppamax_tn128"\n'),
    ):
        if body.count(old) != 1:
            raise ValueError(f"Unexpected zty GEMM2 setting {old!r}")
        body = body.replace(old, new)
    return head + start + body + end + tail


def _replay(
    blobs: dict[str, bytes], edits: str, expected: dict[str, str]
) -> dict[str, bytes]:
    """Apply the reviewed ATOM agent edits only to the allowed modules."""
    result = blobs.copy()
    for edit in json.loads((ROOT / edits).read_bytes()):
        module = edit["path"]
        old, new = edit["old"].encode(), edit["new"].encode()
        data = result.get(module, b"")
        if (
            module not in expected
            or not old
            or old not in data
            or data.find(old) != data.rfind(old)
        ):
            raise ValueError(f"Unexpected {module} edit target")
        result[module] = data.replace(old, new, 1)
    for module, digest in expected.items():
        if module not in result or hashlib.sha256(result[module]).hexdigest() != digest:
            raise ValueError(f"Unexpected {module} module digest")
    return result


def _reviewed(data: bytes, module: str, edits: str, expected: str) -> bytes:
    return _replay({module: data}, edits, {module: expected})[module]


def _xcd_candidate(data: bytes, *, skip_padding=False) -> bytes:
    edits, expected = (
        ("zty_xcd_skip_padding_edits.json", SKIP_PADDING_MODULE_SHA256)
        if skip_padding
        else ("zty_xcd_edits.json", XCD_MODULE_SHA256)
    )
    return _reviewed(data, MOE_MODULE, edits, expected)


def _section(source: str, start: str, end: str, *, label: str = "BM16") -> str:
    """Refuse to splice a different revision or an ambiguous region."""
    if (
        source.count(start) != 1
        or source.count(end) != 1
        or source.index(start) >= source.index(end)
    ):
        raise ValueError(f"unexpected zty {label} section {start!r}")
    return source[source.index(start) : source.index(end)]


def _protect_bm96_scales(data: bytes) -> bytes:
    """Keep the fourth wave out of GEMM2's three 32-row scale subtiles."""
    source = data.decode()
    start = "            def stage_a_scale_tile(scale_k_tile: int, slot: int):\n"
    stop = "\n            def load_a_scale_tile(slot: int):"
    section = _section(source, start, stop, label="BM96")
    symbol = "E512_BM96_BN512_v0_spillcheck"
    if (
        source.count(symbol) != 1
        or "MXFP4_BLOCK_M = 96\n" not in source
        or section.count("+ wave_id * scale_sub_dw") != 1
        or section.count("vector.store(") != 1
    ):
        raise ValueError("unexpected zty BM96 scale staging")
    # Wave 3 in slot 0 would overwrite slot 1, and in slot 1 it would
    # write past the scale allocation. Leave the later barrier converged.
    guarded = (
        start
        + "                # KDA: BM96 has three scale subtiles per slot.\n"
        + "                active = arith.cmpi(CmpIPredicate.ult, wave_id, arith.constant(tile_m // 32, index=True))\n"
        + "                copy = scf.IfOp(active)\n"
        + "                with ir.InsertionPoint(copy.then_block):\n"
        + textwrap.indent(section.removeprefix(start), "    ")
        + "                    scf.YieldOp([])\n"
    )
    return (
        source.replace(section, guarded)
        .replace(symbol, "E512_BM96_BN512_v1_scales")
        .encode()
    )


def _bm16(blobs: dict[str, bytes], mode: str) -> None:
    """Keep only the all-FlyDSL path. Optionally split the atomic epilogue."""
    template = ROOT / "kimi_bm16"
    helpers = blobs[BM16_HELPERS].decode()
    helpers = helpers[: helpers.index("MXFP4_BLOCK_M =")] + _section(
        helpers, "def _ptr_buffer_resource(", "def _dpp_xor_f32("
    )
    blobs[BM16_HELPERS] = helpers.encode()
    original = blobs[BM16_MODULE].decode()
    prefix = "def run_kimi_fp4_mxfp4_moe_small_bm16_"
    source = original[: original.index(prefix + "flydsl_gemm1_aiter_gemm2(")]
    # All four waves read the A tile. The epilogue overwrites the same
    # allocation with the accumulator tile, even on the original atomic path.
    last_read = "            acc = compute_kt(acc, 1, 1, b1, a_scale1, b_scale1)"
    if source.count(last_read) != 1 or source.count("BM16_ATOMIC_NT_v11") != 1:
        raise ValueError("unexpected zty BM16 GEMM2 LDS reuse")
    source = source.replace(
        last_read,
        last_read
        + "\n            # KDA: finish reading A before reusing LDS.\n            gpu.barrier()",
    ).replace("BM16_ATOMIC_NT_v11", "BM16_ATOMIC_NT_v11_sync")
    if mode == "atomic":
        source += _section(
            original, prefix + "all_flydsl(", prefix + "flydsl_sort_aiter_gemm("
        )
    else:
        # Sorting packs the route in the high byte and the token in the
        # low 24 bits. The original token guard already excludes padding.
        atomic = _section(
            source,
            "                        llvm.AtomicRMWOp(",
            "                    scf.YieldOp([])\n\n        if_valid = scf.IfOp(do_gemm)",
        )
        doc = _section(
            source,
            '    """Run the local FlyDSL BM16 atomic GEMM2.',
            "    if w2.element_size()",
        )
        for old, new in (
            ("BM16_ATOMIC_NT_v11_sync", "BM16_KDA_SLOTS_v11_sync"),
            ("    out_nbytes = 128 * MODEL_DIM * 2\n", ""),
            (
                "token_id * arith.constant(MODEL_DIM, type=i32)",
                "(token_id * arith.constant(TOPK, type=i32) + (packed >> arith.constant(24, type=i32))) * arith.constant(MODEL_DIM, type=i32)",
            ),
            (
                atomic,
                "                        llvm.StoreOp(frag_v, atomic_ptr, alignment=4)\n",
            ),
            (
                doc,
                '    """Write each weighted BF16 pair into its own [M, 9, 7168] slot."""\n',
            ),
        ):
            if source.count(old) != 1:
                raise ValueError(f"unexpected zty BM16 epilogue {old[:64]!r}")
            source = source.replace(old, new)
        head, tail = source.split("def compile_kimi_mxfp4_gemm2_atomic_bm16():")
        tail = tail.replace("gemm2_atomic", "gemm2_slots").replace(
            "atomic_output", "slots"
        )
        source = head + "def compile_kimi_mxfp4_gemm2_slots_bm16():" + tail
        source = (
            "# KDA modification: store each weighted route separately for an ordered sum.\n"
            + source
        )
    data = source.encode()
    if mode == "reviewed":
        data = _reviewed(data, BM16_MODULE, "zty_bm16_edits.json", BM16_REVIEWED_SHA256)
        mode = "ordered"
    compile(data, BM16_MODULE, "exec")
    blobs[BM16_MODULE] = data
    blobs["kernel.py"] = (template / f"{mode}.py").read_bytes()
    blobs["bm16_layout.py"] = (template / "layout.py").read_bytes()


def _protect_first_b1(data: bytes) -> bytes:
    """The prologue consumes both halves of B before the first loop step."""
    wait = b"wait_barrier((3 * N_TILES_A) + (3 * N_TILES_B))"
    # A0, B0, B1, A1, next A0, next B0, next B1, next A1. Only
    # the last five groups may still be outstanding at the B1 read.
    if data.count(wait) != 1:
        raise ValueError("unexpected four-wave prologue")
    return data.replace(
        wait,
        b"# KDA: drain B1 as well as B0 before seeding both fragments.\n"
        b"        wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))",
    )


def _pinned(checkout: Path, files: dict[str, str]) -> dict[str, bytes]:
    blobs = {}
    for name, digest in files.items():
        data = subprocess.check_output(
            ["git", "-C", str(checkout), "cat-file", "blob", f"{REVISION}:{name}"]
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected zty_dev_moe blob for {name}")
        blobs[name] = data
    return blobs


def _write(solution: Path, blobs: dict[str, bytes]) -> None:
    solution.mkdir(parents=True)
    for name, data in blobs.items():
        path = solution / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def export_gemm(checkout: Path, solution: Path, mode: str = "static") -> None:
    """Export the dense kernel with the B1 wait fixed on both sides."""
    if mode not in ("static", "runtime", "reviewed"):
        raise ValueError("expected static, runtime or reviewed GEMM")
    blobs = _pinned(checkout, GEMM_FILES)
    blobs[GEMM_MODULE] = _protect_first_b1(blobs[GEMM_MODULE])
    if mode == "reviewed":
        blobs[GEMM_MODULE] = _reviewed(
            blobs[GEMM_MODULE],
            GEMM_MODULE,
            "zty_fp4_gemm_edits.json",
            GEMM_REVIEWED_SHA256,
        )
    entry = (ROOT / "zty_fp4_gemm/kernel.py").read_bytes()
    if mode == "runtime":
        if entry.count(b"STATIC_MN = True") != 1:
            raise ValueError("expected one four-wave specialization setting")
        entry = entry.replace(b"STATIC_MN = True", b"STATIC_MN = False")
    blobs["kernel.py"] = entry
    _write(solution, blobs)


def _sort_body(data: bytes, *, parallel: bool) -> bytes:
    """Keep the four-launch path and its helpers, without EP or buffer clearing."""
    s = data.decode()

    def replace(start: str, end: str, text: str = "") -> None:
        nonlocal s
        s = s.replace(_section(s, start, end, label="sort"), text, 1)

    # Preserve upstream notices and keep only the large-T non-EP path.
    replace(
        '"""MoE token sorting kernel',
        "import functools",
        '"""KDA adaptation of zty_dev_moe unmasked prefill sorting on gfx950."""\n\n',
    )
    replace("from kernels.kernels_common", "BLOCK_SIZE = 256")
    s = s.replace("WARP_SIZE = get_warp_size()", "WARP_SIZE = 64")
    replace("@flyc.jit\ndef _zero_moe_buf_grid_stride", "def _extend_prefix_sum_serial")
    replace(
        "@flyc.jit\ndef _write_expert_id_blocks", "@flyc.jit\ndef _fill_sentinel_slots"
    )
    replace("# AOT-compiled dispatch caches", "# FlyDSL GPU kernels — multiphase path")
    s = s[: s.index("    return launch_clear_ws,")] + "    return launch_4k_fused\n"
    replace(
        '    """Compile the multiphase MoE sorting kernels',
        "    arch = get_hip_arch()",
        '    """Clear, scatter, count and group picks for a 32-row non-EP GEMM."""\n',
    )
    replace(
        "    @flyc.jit\n    def _extend_local_idx_for_extra_experts",
        "    @flyc.jit\n    def _p23_scatter_mesh",
        "    if has_mask or E not in (385, 896) or unit_size != 32:\n        raise ValueError('unsupported sorting layout')\n\n",
    )
    replace("    @flyc.jit\n    def launch_clear_ws(", "    # --- K2:")
    replace("    @flyc.jit\n    def launch_p1(", "    # --- K4:")
    replace(
        "    @flyc.jit\n    def launch_p23(", "    @flyc.jit\n    def launch_4k_fused("
    )
    replace(
        "        is_zero_block = bid >= c_E",
        "        # ================ PARALLEL PREFIX-SUM",
    )
    # Keep invalid IDs out of the workspace even for a malformed caller.
    replace(
        "            if valid:\n                buffer_ops.buffer_store(val_i8",
        "    # --- K3:",
        "            if valid & (eid >= c_zero) & (eid < fx.Int32(E)):\n"
        "                buffer_ops.buffer_store(val_i8, ws_rsrc, byte_offset, offset_is_bytes=True)\n\n",
    )
    s = s.replace(
        "valid.select(gid, c_zero)", "valid.select(gid, fx.Int32(0x7FFFFFFF))"
    )
    replace(
        "            # EP: load this thread's own mask",
        "            for _chunk in range_constexpr(0, E, K4_BLOCK):",
    )
    replace(
        "                if has_mask:\n                    chunk_mask",
        "                raw_store_idx = expert_idx + c_one",
    )
    # With no EP remapping the block ID already is the local expert.
    # Do not overwrite the scanned counts while other waves read them.
    replace(
        "            # Hoist before if/else:",
        "            # Block 0, thread 0 writes num_valid_ids",
    )
    replace(
        "            # Step 3: Write sorted_expert_ids",
        "            # Step 4: Mesh-based scatter",
        "            # At most 16384 / 32 tiles per expert and 512 threads.\n"
        "            sorted_e_rsrc = buffer_ops.create_buffer_resource(sorted_expert_ids, max_size=True)\n"
        "            tile = my_start // c_unit + tid\n"
        "            target = (tile < my_end // c_unit).select(tile, c_oob_idx)\n"
        "            buffer_ops.buffer_store(my_expert, sorted_e_rsrc, target)\n\n",
    )
    replace(
        "                raw_store_idx = expert_idx + c_one",
        "            val = _lds_load_raw(cumsum_mr, tid + c_one)",
        "                # Zero the unused lanes of the first scan for E=385.\n"
        "                if expert_idx < fx.Int32(k4_smem_cols - 1):\n"
        "                    _lds_store_raw(cumsum_mr, padded, expert_idx + c_one)\n"
        "            gpu.barrier()\n\n",
    )
    tag = "parallel" if parallel else "serial"
    s = s.replace(
        "@flyc.kernel(known_block_size=[K4_BLOCK,",
        f'@flyc.kernel(name=f"zty_sort_{tag}_e{{E}}_k{{topk}}", known_block_size=[K4_BLOCK,',
    )
    if parallel:
        replace("def _extend_prefix_sum_serial(", "@flyc.jit\ndef _fill_sentinel_slots")
        replace(
            "            # For E > K4_BLOCK: thread 0 serially",
            "            # Read my_start and my_end",
            (ROOT / "zty_moe_sort/parallel.py.in").read_text() + "\n",
        )
    compile(s, SORT_MODULE, "exec")
    return s.encode()


def _bitmask_sort(
    original: bytes, host: bytes, *, dynamic: bool = False
) -> tuple[bytes, bytes]:
    """Use the pinned wave scan with a compact per-32-token bitmap."""
    text = original.decode()
    scan = _section(
        text,
        "# DPP constants for prefix sum",
        "@flyc.jit\ndef _zero_moe_buf_grid_stride",
        label="sort",
    )
    folder = ROOT / "zty_moe_sort"
    # Keep the fixed-length launch ABI and submission bytes stable. In the
    # runtime variant only the workspace and grids depend on the bucket.
    # All input accesses and the output limits use the actual token count.
    arg = ", n" if dynamic else ""
    template = Template((folder / "bitmask.py.in").read_text()).substitute(
        prefix="dyn_" if dynamic else "",
        capacities=(2048, 4096, 8192, 16384) if dynamic else (8192, 16384),
        length_param=", n: fx.Int32" if dynamic else "",
        length_arg=arg,
        length="n" if dynamic else "fx.Int32(tokens)",
        row_constant=(
            "# The smallest grid has 64 * 512 lanes for at most 32 * E tail rows."
            if dynamic
            else "ROWS = tokens * K + 32 * E"
        ),
        bound="\n        valid = valid & (index < n * fx.Int32(K))" if dynamic else "",
        sentinel="fx.Int32(K << 24) | n" if dynamic else "fx.Int32((K << 24) | tokens)",
        tile_count=(
            "\n        capacity = (n * fx.Int32(K) >> fx.Int32(5)) + fx.Int32(E)"
            if dynamic
            else ""
        ),
        row_limit="capacity * fx.Int32(32)" if dynamic else "fx.Int32(ROWS)",
        tile_limit="capacity" if dynamic else "fx.Int32(ROWS // 32)",
    )
    marker = "# The exporter inserts the pinned DPP and cross-wave scan here."
    start = b"    rows = n * k + 32 * e\n    mesh = e * n // 4\n"
    layout = "tokens not in (8192, 16384)"
    if (
        template.count(marker) != 1
        or host.count(start) != 1
        or host.count(layout.encode()) != 1
    ):
        raise ValueError("unexpected bitmask template")
    notice = text[: text.index('"""MoE token sorting kernel')]
    device = notice + template.replace(marker, "WARP_SIZE = 64\n" + scan.rstrip())
    entry = host[: host.index(start)].decode()
    if dynamic:
        entry = entry.replace(layout, "not 1 <= tokens <= 16384").replace(
            "8192 or 16384 tokens", "1..16384 tokens"
        )
    launch = (folder / "bitmask_host.py.in").read_text().split("\n\n", 1)[1]
    entry += Template(launch).substitute(
        limits=(
            "capacity = max(2048, 1 << (n - 1).bit_length())\n"
            "    rows = (n * k // 32 + e) * 32"
            if dynamic
            else "rows = n * k + 32 * e"
        ),
        capacity="capacity" if dynamic else "n",
        length_arg=arg,
    )
    compile(device, SORT_MODULE, "exec")
    compile(entry, "kernel.py", "exec")
    return device.encode(), entry.encode()


def _dynamic_device(data: bytes, mode: str) -> bytes:
    if mode == "dynamic":
        return data
    base, stage, digest = DYNAMIC_EDITS[mode]
    return _reviewed(
        _dynamic_device(data, base),
        SORT_MODULE,
        f"zty_dynamic_{stage}_edits.json",
        digest,
    )


def export_sort(checkout: Path, solution: Path, mode: str = "serial") -> None:
    if mode not in SORT_MODES:
        raise ValueError("expected expert scan mode from " + ", ".join(SORT_MODES))
    blobs = _pinned(checkout, SORT_FILES)
    blobs["kernel.py"] = (ROOT / "zty_moe_sort/kernel.py").read_bytes()
    if mode in ("bitmask", "dynamic", *DYNAMIC_EDITS):
        blobs[SORT_MODULE], blobs["kernel.py"] = _bitmask_sort(
            blobs[SORT_MODULE], blobs["kernel.py"], dynamic=mode != "bitmask"
        )
        if mode in DYNAMIC_EDITS:
            if hashlib.sha256(blobs["kernel.py"]).hexdigest() != DYNAMIC_HOST_SHA256:
                raise ValueError("unexpected dynamic sort launcher")
            blobs[SORT_MODULE] = _dynamic_device(blobs[SORT_MODULE], mode)
    else:
        blobs[SORT_MODULE] = _sort_body(blobs[SORT_MODULE], parallel=mode == "parallel")
        if mode == "reviewed":
            blobs = _replay(blobs, "zty_moe_sort_edits.json", SORT_REVIEWED_SHA256)
    _write(solution, blobs)


def export(
    checkout: Path,
    solution: Path,
    *,
    full_moe: bool = False,
    tuned: bool = False,
    xcd: bool = False,
    xcd_skip_padding: bool = False,
    bm128_storemask: bool = False,
    bm128_reviewed: bool = False,
    bm16: str | None = None,
    moe_tiles: str | None = None,
) -> None:
    if bm16 not in (None, "atomic", "ordered", "reviewed"):
        raise ValueError("expected atomic, ordered or reviewed BM16")
    if moe_tiles is not None and moe_tiles not in MOE_TILES:
        raise ValueError("unknown zty MoE tile configuration")
    if (
        sum(
            (
                tuned,
                xcd,
                xcd_skip_padding,
                bm128_storemask,
                bm128_reviewed,
                bool(bm16),
                bool(moe_tiles),
            )
        )
        > 1
    ):
        raise ValueError("Choose one zty optimization")
    # Never import the checkout or execute its GPU selection or benchmark scripts.
    pointer = bm128_storemask or bm128_reviewed or bool(moe_tiles)
    if moe_tiles:
        module, expected = MOE_TILES[moe_tiles]
        files = {**MOE_COMMON, module: expected}
    else:
        module = STOREMASK_MODULE if pointer else MOE_MODULE
        files = STOREMASK_FILES if pointer else SOURCES
    blobs = _pinned(checkout, BM16_FILES if bm16 else files)
    shared = "kimi_fp4_moe_16384.py"
    blobs[shared] = _helpers(blobs[shared], bm16=bool(bm16), pointers=pointer)
    if bm16:
        _bm16(blobs, bm16)
        _write(solution, blobs)
        return
    blobs[module] = _protect_lds(blobs[module])
    if moe_tiles == "bm96":
        blobs[module] = _protect_bm96_scales(blobs[module])
    if tuned:
        blobs[MOE_MODULE] = _tune_gemm2(blobs[MOE_MODULE])
    if xcd or xcd_skip_padding:
        blobs[MOE_MODULE] = _xcd_candidate(
            blobs[MOE_MODULE], skip_padding=xcd_skip_padding
        )
    if bm128_reviewed:
        blobs[module] = _reviewed(
            blobs[module], module, "zty_bm128_edits.json", BM128_REVIEWED_SHA256
        )
    use_full = full_moe or tuned or xcd or xcd_skip_padding or pointer
    entry = FULL_MOE if use_full else SCATTER
    blobs["kernel.py"] = (
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Source: zigzagcai/zty_FlyDSL@{REVISION}\n"
        f"from {Path(module).stem} import (\n"
        f"    {entry} as run,\n"
        ")\n"
    ).encode()
    _write(solution, blobs)


def export_task(checkout: Path, task: Path) -> None:
    independent = {"zty_fp4_gemm": export_gemm, "zty_moe_sort": export_sort}
    if task.name not in independent:
        export_moe_task(checkout, task)
        return
    template = ROOT / task.name
    task.mkdir(parents=True)
    independent[task.name](checkout, task / "baseline")
    for name in ("TASK.md", "eval.py", "atom_cases.py"):
        shutil.copyfile(template / name, task / name)
    shutil.copyfile(template / "task.toml.in", task / "task.toml")


def export_moe_task(checkout: Path, task: Path) -> None:
    """Build the trusted task directly from Git, independently of the submission."""
    if task.name not in ("kimi_moe", "kimi_bm16"):
        raise ValueError("the task directory must be named kimi_moe or kimi_bm16")
    template = ROOT / task.name
    mode = "ordered" if task.name == "kimi_bm16" else None
    task.mkdir(parents=True)
    export(checkout, task / "baseline", full_moe=True, bm16=mode)
    if mode:
        shutil.copyfile(template / "atom_cases.py", task / "atom_cases.py")
    for name in ("TASK.md", "eval.py"):
        shutil.copyfile(template / name, task / name)
    shutil.copyfile(ROOT / "bench_zty_moe.py", task / "oracle.py")
    shutil.copyfile(template / "task.toml.in", task / "task.toml")


def export_atom_reference(
    checkout: Path, reference: Path, *, bm16=False, gemm=False, sort=False
) -> None:
    """Keep the pinned baseline's imports separate from the submitted modules."""
    from kda.export import _rewrite_imports

    if sum((bm16, gemm, sort)) > 1:
        raise ValueError("choose one reference")
    if gemm:
        export_gemm(checkout, reference)
        task = ROOT / "zty_fp4_gemm"
    elif sort:
        export_sort(checkout, reference)
        task = ROOT / "zty_moe_sort"
    else:
        export(checkout, reference, full_moe=True, bm16="ordered" if bm16 else None)
        task = ROOT / ("kimi_bm16" if bm16 else "kimi_moe")
    local = {
        path.stem
        for path in reference.iterdir()
        if path.suffix == ".py" or path.is_dir()
    }
    for path in sorted(reference.rglob("*.py")):
        source = path.read_text()
        rewritten = _rewrite_imports(
            source, path.relative_to(reference), Path("."), local
        )
        if rewritten != source:
            path.write_text(rewritten)
    if not (gemm or sort):
        shutil.copyfile(ROOT / "bench_zty_moe.py", reference / "oracle.py")
    shutil.copyfile(task / "atom_cases.py", reference / "atom_cases.py")
    with (reference / "kernel.py").open("a") as f:
        f.write("from .atom_cases import make_cases\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("solution", type=Path)
    companion = parser.add_mutually_exclusive_group()
    companion.add_argument(
        "--moe-task",
        "--task",
        type=Path,
        help="stage a KDA task with an independent baseline in a new directory",
    )
    companion.add_argument(
        "--atom-reference",
        type=Path,
        help="export an independent reference directory for ATOM --cases",
    )
    optimization = parser.add_mutually_exclusive_group()
    optimization.add_argument(
        "--tuned",
        action="store_true",
        help="export full MoE with MI355X GEMM2 tuning in the candidate only",
    )
    optimization.add_argument(
        "--xcd",
        action="store_true",
        help="export the full MoE agent candidate with XCD tile scheduling, retiled GEMM2 and scale sorting",
    )
    optimization.add_argument(
        "--xcd-skip-padding",
        action="store_true",
        help="export the second full MoE design with XCD scheduling, pipelined scales and masked GEMM2 output",
    )
    optimization.add_argument(
        "--bm128-storemask",
        action="store_true",
        help="export the branch's pointer-based BM128 MoE with masked GEMM2 output stores",
    )
    optimization.add_argument(
        "--bm128-reviewed",
        action="store_true",
        help="replay the reviewed pointer-based BM128 design with triple-buffered GEMM1",
    )
    optimization.add_argument(
        "--moe-tiles",
        choices=tuple(MOE_TILES),
        help="export a pointer-based full MoE schedule from zty_dev_moe",
    )
    optimization.add_argument(
        "--bm16",
        choices=("ordered", "reviewed", "atomic"),
        help="small MoE at 4..128 tokens, ordered baseline, reviewed candidate or atomic diagnostic",
    )
    optimization.add_argument(
        "--fp4-gemm",
        choices=("static", "runtime", "reviewed"),
        help="four-wave dense GEMM with static M/N, runtime M/N or the reviewed persistent schedule",
    )
    optimization.add_argument(
        "--moe-sort",
        choices=SORT_MODES,
        help="stable 32-row expert grouping for 385 or 896 experts",
    )
    args = parser.parse_args(argv)
    task_name = "kimi_bm16" if args.bm16 else "kimi_moe"
    if args.fp4_gemm:
        task_name = "zty_fp4_gemm"
    elif args.moe_sort:
        task_name = "zty_moe_sort"
    if args.moe_task is not None and args.moe_task.name != task_name:
        parser.error(f"--task requires a new directory named {task_name}")
    baseline = args.moe_task or args.atom_reference
    if baseline and args.bm16 == "atomic":
        parser.error(
            "use --bm16 ordered or reviewed for scored tasks and ATOM references"
        )
    for path in (args.solution, baseline):
        if path is not None and (path.exists() or path.is_symlink()):
            parser.error(f"expected a new output directory: {path}")
    if baseline is not None:
        a, b = args.solution.resolve(), baseline.resolve()
        if a.is_relative_to(b) or b.is_relative_to(a):
            parser.error(
                "the two outputs must be separate, non-overlapping directories"
            )
    if args.fp4_gemm:
        export_gemm(args.checkout, args.solution, args.fp4_gemm)
    elif args.moe_sort:
        export_sort(args.checkout, args.solution, args.moe_sort)
    else:
        export(
            args.checkout,
            args.solution,
            full_moe=baseline is not None,
            tuned=args.tuned,
            xcd=args.xcd,
            xcd_skip_padding=args.xcd_skip_padding,
            bm128_storemask=args.bm128_storemask,
            bm128_reviewed=args.bm128_reviewed,
            bm16=args.bm16,
            moe_tiles=args.moe_tiles,
        )
    if args.moe_task is not None:
        export_task(args.checkout, args.moe_task)
    if args.atom_reference is not None:
        export_atom_reference(
            args.checkout,
            args.atom_reference,
            bm16=bool(args.bm16),
            gemm=bool(args.fp4_gemm),
            sort=bool(args.moe_sort),
        )
    print(f"{REVISION} -> {args.solution}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parents[1] / "src"))
    main()
