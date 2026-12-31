#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The comp_tdm_ring validation cases both rule sets must agree on.

tile_engine's mx_tdm_ring.py (validate_instance, MxTdmRingSpec.validate) and the C++ policy,
pipeline and kernel (Policy::GetReason, the pipeline's GetUnsupportedReason, then the kernel's
check of E) implement the same rules. Each row here is checked by both:
dispatcher/tests/test_mx_gemm_tdm_ring.py runs the Python spec, and test_mx_gemm_tdm_ring_host.cpp
includes the rows as parity_cases.inc, which CMake generates in the build tree with this script
(--output).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CK = _HERE.parents[3]


def load_spec_module():
    """tile_engine's mx_tdm_ring module (shared with gemm_validation_utils' loader)."""
    name = "mx_tdm_ring"
    if name not in sys.modules:
        path = _CK / "tile_engine" / "ops" / "gemm" / "mx_gemm" / "mx_tdm_ring.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _tile(tile_m, tile_n, tile_k=256, warp_m=2, warp_n=2, atom_m=16, atom_n=16):
    return {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "warp_m": warp_m,
        "warp_n": warp_n,
        "warp_k": 1,
        "warp_tile_m": atom_m,
        "warp_tile_n": atom_n,
        "warp_tile_k": 128,
    }


T256X256 = _tile(256, 256)
T256X128 = _tile(256, 128)
T128X128 = _tile(128, 128)
T128X256 = _tile(128, 256)
#: The tunings of a 4x4 cluster (example 56's MAF instance), a 2x4 cluster and one without a
#: cluster.
C4X4 = {"cluster_dim": (4, 4)}
C2X4 = {"cluster_dim": (2, 4)}
NO_CLUSTER = {"cluster_dim": (1, 1)}
TAIL = {**NO_CLUSTER, "tail_steps": 1}
WIDE_A = {**NO_CLUSTER, "wide_a": True}


def _row(
    name,
    tile,
    reason,
    a="fp6",
    b=None,
    out="bf16",
    tuning=None,
    mnk=(0, 0, 0),
    scheduler="intrawave",
):
    return {
        "name": name,
        "tile": tile,
        "a": a,
        "b": b or a,
        "out": out,
        "tuning": tuning or {},
        "mnk": mnk,
        "scheduler": scheduler,
        "reason": reason,
    }


#: M, N, K of 0: an instance row (Policy::GetReason / validate_instance). Otherwise a problem row
#: on a valid instance (the pipeline's GetUnsupportedReason / MxTdmRingSpec.validate).
PARITY_CASES = [
    # Instances: each ring tile, each E type, the traits and a GL2 prefetch distance the ring
    # takes, then one instance per rule of GetReason.
    _row("t256x256_c4x4", T256X256, "ok", tuning=C4X4),
    _row("t256x128_c2x4", T256X128, "ok", tuning=C2X4),
    _row("t128x128_fp16", T128X128, "ok", out="fp16"),
    _row("t128x256_fp8", T128X256, "ok", out="fp8e4m3"),
    _row("tail", T256X256, "ok", tuning=TAIL),
    _row("wide", T256X256, "ok", tuning={**C4X4, "wide": True}),
    _row("gl2_2", T256X256, "ok", tuning={**C4X4, "gl2_prefetch_distance": 2}),
    _row("in_fp8", T256X256, "dtype", a="fp8"),
    _row("fp6_x_fp4", T256X256, "dtype", b="fp4"),
    _row("out_f32", T256X256, "out_dtype", out="fp32"),
    _row("tile_n_64", _tile(256, 64), "tile"),
    _row("tile_k_512", _tile(256, 256, tile_k=512), "tile"),
    _row("waves_4x1", _tile(256, 256, warp_m=4, warp_n=1), "wave_group"),
    _row("atom_32x16", _tile(256, 256, atom_m=32), "mma"),
    _row("tail_steps_2", T256X256, "traits", tuning={"tail_steps": 2}),
    _row("interwave", T256X256, "scheduler", scheduler="interwave"),
    _row("gl2_9", T256X256, "gl2_distance", tuning={"gl2_prefetch_distance": 9}),
    _row("cluster_1x0", T256X256, "cluster_dim", tuning={"cluster_dim": (1, 0)}),
    _row("cluster_8x4", T256X256, "cluster_size", tuning={"cluster_dim": (8, 4)}),
    # Problems: the MAF shapes on their instance and 2048 x 2048 x 65536 on the 2x4 cluster,
    # then one problem per rule of GetUnsupportedReason, and each rule a trait lifts.
    _row("maf_3072", T256X256, "ok", tuning=C4X4, mnk=(3072, 4096, 65536)),
    _row("maf_4096", T256X256, "ok", tuning=C4X4, mnk=(4096, 4096, 65536)),
    _row("c2x4_2048", T256X256, "ok", tuning=C2X4, mnk=(2048, 2048, 65536)),
    _row("t128_256x256x2048", T128X128, "ok", tuning=NO_CLUSTER, mnk=(256, 256, 2048)),
    _row("m_0", T256X256, "shape", tuning=NO_CLUSTER, mnk=(0, 256, 2048)),
    _row("k_negative", T256X256, "shape", tuning=NO_CLUSTER, mnk=(256, 256, -2048)),
    _row("m_250", T256X256, "m_tile", tuning=NO_CLUSTER, mnk=(250, 256, 2048)),
    _row("t128_m_192", T128X128, "m_tile", tuning=NO_CLUSTER, mnk=(192, 256, 2048)),
    _row("n_384", T256X256, "n_tile", tuning=NO_CLUSTER, mnk=(256, 384, 2048)),
    _row("k_2176", T256X256, "k_period", tuning=NO_CLUSTER, mnk=(256, 256, 2048 + 128)),
    _row("k_1024", T256X256, "k_period", tuning=NO_CLUSTER, mnk=(256, 256, 1024)),
    _row("tail_k_16", T256X256, "ok", tuning=TAIL, mnk=(256, 256, 16)),
    _row("tail_k_2064", T256X256, "ok", tuning=TAIL, mnk=(256, 256, 2048 + 16)),
    _row("tail_k_2056", T256X256, "k_multiple", tuning=TAIL, mnk=(256, 256, 2048 + 8)),
    # A K tail instance also runs whole periods.
    _row("tail_k_2048", T256X256, "ok", tuning=TAIL, mnk=(256, 256, 2048)),
    _row("grid_2x2_c4x4", T256X256, "cluster_grid", tuning=C4X4, mnk=(512, 512, 2048)),
    _row("grid_4x2_c4x4", T256X256, "cluster_grid", tuning=C4X4, mnk=(1024, 512, 2048)),
    # The 2x4 cluster is 2 N tiles by 4 M tiles: a grid of 2 M tiles by 4 N tiles takes it the
    # other way round only.
    _row(
        "grid_c2x4_m2_n4", T256X256, "cluster_grid", tuning=C2X4, mnk=(512, 1024, 2048)
    ),
    # A of 11008 rows: just under 2^31 bytes at 127 periods of K, past it at 128.
    _row(
        "a_11008_k127", T256X256, "ok", tuning=NO_CLUSTER, mnk=(11008, 256, 2048 * 127)
    ),
    _row(
        "a_11008", T256X256, "wide_a", tuning=NO_CLUSTER, mnk=(11008, 256, 2048 * 128)
    ),
    _row("a_11008_wide_a", T256X256, "ok", tuning=WIDE_A, mnk=(11008, 256, 2048 * 128)),
    _row(
        "b_11008", T256X256, "wide_b", tuning=NO_CLUSTER, mnk=(256, 11008, 2048 * 128)
    ),
    _row(
        "b_11008_wide_a",
        T256X256,
        "wide_b",
        tuning=WIDE_A,
        mnk=(256, 11008, 2048 * 128),
    ),
    # E's offsets are in elements: 32768 x 33024 bf16 (past 2^31 bytes) runs, 46592 x 46592 (past
    # 2^31 elements) needs an epilogue that rebases E (wide_e) in any E type, exactly 2^31
    # elements runs.
    _row("e_bf16", T256X256, "ok", tuning=NO_CLUSTER, mnk=(32768, 33024, 2048)),
    _row("e_2e31", T256X256, "ok", tuning=NO_CLUSTER, mnk=(32768, 65536, 2048)),
    _row("e_46592", T256X256, "wide_e", tuning=NO_CLUSTER, mnk=(46592, 46592, 2048)),
    _row(
        "e_46592_fp8",
        T256X256,
        "wide_e",
        out="fp8e4m3",
        tuning=NO_CLUSTER,
        mnk=(46592, 46592, 2048),
    ),
    _row(
        "e_46592_wide_e",
        T256X256,
        "ok",
        tuning={**NO_CLUSTER, "wide_e": True},
        mnk=(46592, 46592, 2048),
    ),
    # 52.5 GiB of A on a WideA instance: its scales pass 2^31 bytes. At 262144 rows they are
    # exactly 2^31 bytes at K = 262144 (48 GiB of A), which runs.
    _row(
        "a_262144_scales",
        T256X256,
        "scale_span",
        tuning=WIDE_A,
        mnk=(262144, 256, 2048 * 140),
    ),
    _row(
        "a_262144_scales_2e31",
        T256X256,
        "ok",
        tuning=WIDE_A,
        mnk=(262144, 256, 2048 * 128),
    ),
]

#: Reasons no row reaches, with why.
HOST_UNREACHABLE = {
    # The largest ring tile, 256x256, takes 297984 bytes of the 327680.
    "lds_capacity": "every ring tile fits in LDS",
}

_CPP_DTYPES = {
    "fp4": "ck_tile::pk_fp4_t",
    "fp6": "ck_tile::pk_fp6x16_t",
    "fp8": "ck_tile::fp8_t",
    "fp16": "ck_tile::half_t",
    "fp8e4m3": "ck_tile::fp8_t",
    "bf16": "ck_tile::bf16_t",
    "fp32": "float",
}
_CPP_SCHEDULERS = {
    "intrawave": "ck_tile::GemmPipelineScheduler::Intrawave",
    "interwave": "ck_tile::GemmPipelineScheduler::Interwave",
}


def row_spec(row):
    """The MxTdmRingSpec of a row."""
    ring = load_spec_module()
    m, n, k = row["mnk"]
    return ring.spec_from_tile(
        row["tile"],
        row["tuning"],
        row["a"],
        row["b"],
        row["out"],
        m,
        n,
        k,
        scheduler=row["scheduler"],
    )


def python_reason(row):
    """The Python spec's reason for a row."""
    ring = load_spec_module()
    spec = row_spec(row)
    if row["mnk"] == (0, 0, 0):
        return ring.validate_instance(spec, row["tuning"])
    return spec.validate(check_shape=True)


def _cpp_traits(row):
    """The row's traits: the ring's MxTdmRingGemmTraits, or for a TailSteps that alias cannot
    spell (a row of the traits rule) the shared MxTdmGemmTraits."""
    ring = load_spec_module()
    spec = row_spec(row)
    if spec.tail_steps in (0, 1):
        return ring.cpp_kernel_traits(spec, row["tuning"])
    flags = ", ".join(
        "true" if flag else "false" for flag in (spec.wide_a, spec.wide_b)
    )
    return f"ck_tile::MxTdmGemmTraits<false, false, {flags}, {spec.tail_steps}>"


def _cpp_row(row):
    ring = load_spec_module()
    t, tuning = row["tile"], row["tuning"]
    shape = (
        f"ck_tile::ClusterTileGemmShape<{ring.cpp_cluster_sequence(tuning)}, "
        f"ck_tile::sequence<{t['tile_m']}, {t['tile_n']}, {t['tile_k']}>, "
        f"ck_tile::sequence<{t['warp_m']}, {t['warp_n']}, {t['warp_k']}>, "
        f"ck_tile::sequence<{t['warp_tile_m']}, {t['warp_tile_n']}, {t['warp_tile_k']}>>"
    )
    problem = (
        f"ck_tile::MxGemmTdmProblem<{_CPP_DTYPES[row['a']]}, "
        f"{_CPP_DTYPES[row['b']]}, {_CPP_DTYPES[row['out']]}, {shape}, "
        f"{_cpp_traits(row)}, "
        f"{_CPP_SCHEDULERS[row['scheduler']]}>"
    )
    policy = ring.cpp_policy_type(tuning)
    if row["mnk"] == (0, 0, 0):
        check = f'check_instance<P, RowPolicy>("{row["name"]}", "{row["reason"]}");'
    else:
        m, n, k = row["mnk"]
        rebase_e = "true" if row_spec(row).wide_e else "false"
        check = (
            f'check_problem<P, RowPolicy, {rebase_e}>("{row["name"]}", {m}, {n}, {k}, '
            f'"{row["reason"]}");'
        )
    return [
        "{",
        f"    using P = {problem};",
        f"    using RowPolicy = {policy};",
        f"    {check}",
        "}",
    ]


def render_inc():
    """parity_cases.inc: the rows as C++ blocks, included in a TEST body."""
    lines = [
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier: MIT",
        "",
        "// Generated by parity_cases.py from PARITY_CASES at build time.",
    ]
    for row in PARITY_CASES:
        lines += _cpp_row(row)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="parity_cases.inc to write"
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_inc())


if __name__ == "__main__":
    main()
