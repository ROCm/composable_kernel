#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The comp_tdm_scheduled validation cases both rule sets must agree on.

tile_engine's mx_tdm_scheduled.py (validate_instance, MxTdmScheduledSpec.validate, trait_reason)
and the C++ policy, pipeline and kernel (Policy::Validate, the pipeline's
GetUnsupportedReasonCode, then the kernel's check of E) implement the same rules. Each row here
is checked by both: dispatcher/tests/test_mx_gemm_tdm_scheduled.py runs the Python spec, and
test_mx_gemm_tdm_scheduled_host.cpp includes the rows as parity_cases.inc, which CMake generates in
the build tree with this script (--output).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CK = _HERE.parents[3]


def load_spec_module():
    """tile_engine's mx_tdm_scheduled module (shared with gemm_validation_utils' loader)."""
    name = "mx_tdm_scheduled"
    if name not in sys.modules:
        path = _CK / "tile_engine" / "ops" / "gemm" / "mx_gemm" / "mx_tdm_scheduled.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _tile(tile_m, tile_n, tile_k, warp_m, warp_n, atom_m):
    return {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "warp_m": warp_m,
        "warp_n": warp_n,
        "warp_k": 1,
        "warp_tile_m": atom_m,
        "warp_tile_n": 16,
        "warp_tile_k": 128,
    }


T256X256X512 = _tile(256, 256, 512, 2, 2, 32)
T128X16X512 = _tile(128, 16, 512, 4, 1, 16)
T128X128X256 = _tile(128, 128, 256, 2, 2, 16)
T64X128X512 = _tile(64, 128, 512, 2, 2, 16)
T256X16X512 = _tile(256, 16, 512, 4, 1, 16)
T128X128X512 = _tile(128, 128, 512, 2, 2, 16)
T64X64X128 = _tile(64, 64, 128, 4, 1, 16)
NO_CLUSTER = {"cluster_dim": (1, 1)}
#: The FP6 tunings of 64x128x512 (small: GL2 distance 2, PrefetchLdsRead, no SplitBLdsRead, regions
#: not interleaved) and 256x16x512 4x1 (MAB: 1x2 cluster, no GL2 prefetch, no PrefetchLdsRead, no
#: SplitBLdsRead).
FP6_SMALL = {
    "gl2_prefetch_distance": 2,
    "split_b_lds_read": False,
    "interleave_lds_regions": False,
}
FP6_MAB = {
    "cluster_dim": (1, 2),
    "gl2_prefetch_distance": 0,
    "prefetch_lds_read": False,
    "split_b_lds_read": False,
}
#: An FP6 tuning with RegisterScales: no cluster, no GL2 prefetch, direct reads (no
#: PrefetchLdsRead, no SplitBLdsRead).
FP6_SREG = {
    "cluster_dim": (1, 1),
    "gl2_prefetch_distance": 0,
    "prefetch_lds_read": False,
    "split_b_lds_read": False,
    "register_scales": True,
}
#: The FP6 tuning of 128x128x512 (medium: 2x4 cluster, PrefetchLdsRead, no SplitBLdsRead, regions
#: not interleaved, 3 LDS buffers).
FP6_MEDIUM = {
    "cluster_dim": (2, 4),
    "split_b_lds_read": False,
    "interleave_lds_regions": False,
    "lds_buffers": 3,
}


def _row(
    name,
    tile,
    reason,
    a="fp4",
    b=None,
    out="fp8e4m3",
    tuning=None,
    mnk=(0, 0, 0),
    fit=True,
):
    return {
        "name": name,
        "tile": tile,
        "a": a,
        "b": b or a,
        "out": out,
        "tuning": tuning or {},
        "mnk": mnk,
        "reason": reason,
        "fit": fit,
    }


#: M, N, K of 0: an instance row (Policy::Validate / validate_instance). Otherwise a problem row
#: on a valid instance (GetUnsupportedReasonCode / MxTdmScheduledSpec.validate, then
#: trait_reason), built with the problem's shape traits (shape_tuning), or with the row's
#: (fit=False).
PARITY_CASES = [
    _row("t256x256x512", T256X256X512, "ok"),
    _row(
        "t128x16x512",
        T128X16X512,
        "ok",
        out="fp16",
        tuning={
            "cluster_dim": (1, 4),
            "gl2_prefetch_distance": 0,
            "prefetch_lds_read": False,
            "split_b_lds_read": False,
        },
    ),
    _row("out_f32", T256X256X512, "out_dtype", out="fp32"),
    _row("tile_m_48", _tile(48, 256, 512, 2, 2, 32), "tile_mn"),
    _row("in_f16", T256X256X512, "dtype", a="fp16"),
    _row("fp4_x_fp8", T256X256X512, "dtype_width", b="fp8"),
    _row("fp6_x_fp8", T128X128X256, "dtype_width", a="fp6", b="fp8"),
    _row("fp8_tile_k_512", T256X256X512, "tile_k", a="fp8"),
    _row("fp6_tile_k_1024", _tile(64, 128, 1024, 2, 2, 16), "tile_k", a="fp6"),
    _row("waves_2x1", _tile(256, 256, 512, 2, 1, 32), "wave_group"),
    _row("fp8_atom_32", _tile(128, 128, 256, 2, 2, 32), "mma", a="fp8"),
    _row("fp6_atom_32", _tile(128, 128, 256, 2, 2, 32), "mma", a="fp6"),
    # FP6 read-ahead takes wave repeats of at most 8; direct reads and 8-bit types take 16.
    _row(
        "fp6_read_ahead_repeat_m16",
        _tile(256, 64, 128, 1, 4, 16),
        "fp6_read_ahead_repeat",
        a="fp6",
        tuning={"split_b_lds_read": False},
    ),
    _row(
        "fp6_read_ahead_repeat_n16",
        _tile(64, 256, 128, 4, 1, 16),
        "fp6_read_ahead_repeat",
        a="fp6",
    ),
    _row(
        "fp6_direct_repeat_m16",
        _tile(256, 64, 128, 1, 4, 16),
        "ok",
        a="fp6",
        tuning={"split_b_lds_read": False, "prefetch_lds_read": False},
    ),
    _row(
        "fp8_read_ahead_repeat_m16",
        _tile(256, 64, 128, 1, 4, 16),
        "ok",
        a="fp8",
        tuning={"split_b_lds_read": False},
    ),
    _row(
        "fp6_read_ahead_repeat_8",
        _tile(256, 128, 128, 2, 2, 16),
        "ok",
        a="fp6",
        tuning={"split_b_lds_read": False},
    ),
    _row("tile_16x16", _tile(16, 16, 128, 2, 2, 32), "tile_atoms"),
    _row(
        "split_b_no_prefetch",
        T256X256X512,
        "split_b_read",
        tuning={"prefetch_lds_read": False},
    ),
    _row("gl2_1", T256X256X512, "gl2_distance", tuning={"gl2_prefetch_distance": 1}),
    _row("cluster_1x0", T256X256X512, "cluster_dim", tuning={"cluster_dim": (1, 0)}),
    _row("cluster_8x4", T256X256X512, "cluster_size", tuning={"cluster_dim": (8, 4)}),
    _row(
        "interleave_4x1_m32",
        _tile(128, 16, 128, 4, 1, 32),
        "interleave_repeat",
        tuning={"split_b_lds_read": False},
    ),
    _row(
        "interleave_b_split",
        _tile(16, 256, 1024, 1, 4, 16),
        "interleave_baseline_split",
    ),
    _row("lds_64x256x1024", _tile(64, 256, 1024, 2, 2, 32), "lds_capacity"),
    _row(
        "fp6_interleave_64x256x512",
        _tile(64, 256, 512, 2, 2, 16),
        "interleave_capacity",
        a="fp6",
    ),
    _row("t256x256x512_1024", T256X256X512, "ok", mnk=(1024, 1024, 1024)),
    _row("fp6_small", T64X128X512, "ok", a="fp6", out="bf16", tuning=FP6_SMALL),
    _row("fp6_mab", T256X16X512, "ok", a="fp6", out="bf16", tuning=FP6_MAB),
    _row(
        "fp6_small_256x2048x2048",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SMALL,
        mnk=(256, 2048, 2048),
    ),
    _row(
        "fp6_mab_wide_65536x16x65536",
        T256X16X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "wide": True},
        mnk=(65536, 16, 65536),
        fit=False,
    ),
    # FP6 K: a multiple of 16 (the last scale may cover 16 values), shorter than tile_k too (the K
    # tail is the only tile; 400 of 512 is a partial tile of every K step, run in the loop); the
    # other types take K a multiple of 32 and at least tile_k.
    _row(
        "fp6_k_2064",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "tail_steps": 1},
        mnk=(256, 2048, 2048 + 16),
        fit=False,
    ),
    _row(
        "fp6_k_2056",
        T64X128X512,
        "k_scale_block",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "tail_steps": 1},
        mnk=(256, 2048, 2048 + 8),
        fit=False,
    ),
    _row(
        "fp6_k_256",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "tail_steps": 2},
        mnk=(256, 2048, 256),
        fit=False,
    ),
    _row(
        "fp6_mab_k_48",
        T256X16X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "tail_steps": 1},
        mnk=(1024, 16, 48),
        fit=False,
    ),
    _row(
        "fp6_mab_k_400",
        T256X16X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_MAB,
        mnk=(1024, 16, 400),
    ),
    _row(
        "fp8_k_48",
        T128X128X256,
        "k_scale_block",
        a="fp8",
        tuning={"split_b_lds_read": False, "tail_steps": 1},
        mnk=(1024, 1024, 48),
        fit=False,
    ),
    _row(
        "fp8_k_2064",
        T128X128X256,
        "k_scale_block",
        a="fp8",
        tuning={"split_b_lds_read": False, "tail_steps": 1},
        mnk=(1024, 1024, 2048 + 16),
        fit=False,
    ),
    _row(
        "fp8_k_160",
        T128X128X256,
        "k_short",
        a="fp8",
        tuning={"split_b_lds_read": False, "tail_steps": 0},
        mnk=(1024, 1024, 160),
        fit=False,
    ),
    _row("m_0", T256X256X512, "shape_positive", tuning=NO_CLUSTER, mnk=(0, 256, 512)),
    # A shape rule comes before the traits: these run on the default instance, which lacks
    # the K tail (k_1040) or wide A (m_4m_k_64k, k_near_i32_max) the problem needs.
    _row(
        "k_1040",
        T256X256X512,
        "k_scale_block",
        tuning=NO_CLUSTER,
        mnk=(256, 256, 1040),
        fit=False,
    ),
    _row(
        "m_4m_k_64k",
        T256X256X512,
        "scale_span",
        tuning=NO_CLUSTER,
        mnk=(1 << 22, 256, 1 << 16),
        fit=False,
    ),
    _row("k_256", T256X256X512, "k_short", tuning=NO_CLUSTER, mnk=(256, 256, 256)),
    _row(
        "k_near_i32_max",
        _tile(32, 32, 256, 2, 2, 16),
        "k_long",
        a="fp8",
        tuning={"cluster_dim": (1, 1), "split_b_lds_read": False},
        mnk=(32, 32, 2147482368),
        fit=False,
    ),
    _row(
        "k_tail_160",
        T128X128X256,
        "ok",
        a="fp8",
        tuning={"split_b_lds_read": False},
        mnk=(1024, 1024, 2048 + 160),
    ),
    _row("grid_3x3_cluster_4x4", T256X256X512, "cluster_grid", mnk=(768, 768, 1024)),
    # LdsBuffers: 3 buffers at the FP6 small tile; rows that divide a GL2 line (FP8 at tile_k 128:
    # 128 B) need 2, shorter rows that do not (FP6 at tile_k 128: 96 B) take 3; the FP6 MAB tile
    # does not fit 3, aligned (interleaved) or not; the refill looks 3 tiles ahead, so K =
    # 2^31 - 1024 is too long with 3 buffers and runs with 2.
    _row("lds_buffers_4", T256X256X512, "lds_buffers", tuning={"lds_buffers": 4}),
    _row(
        "fp8_128b_rows_lb3",
        _tile(128, 128, 128, 2, 2, 16),
        "lds_buffers_row",
        a="fp8",
        tuning={"lds_buffers": 3},
    ),
    _row(
        "fp6_96b_rows_lb3",
        _tile(64, 128, 128, 2, 2, 16),
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "lds_buffers": 3},
    ),
    _row(
        "fp6_small_lb3",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "lds_buffers": 3},
    ),
    _row(
        "fp6_small_lb3_256x2048x2048",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "lds_buffers": 3},
        mnk=(256, 2048, 2048),
    ),
    _row(
        "fp6_mab_lb3",
        T256X16X512,
        "interleave_capacity",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "lds_buffers": 3},
    ),
    _row(
        "fp6_mab_lb3_lsi0",
        T256X16X512,
        "lds_capacity",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "interleave_lds_regions": False, "lds_buffers": 3},
    ),
    _row(
        "k_long_lb3",
        _tile(32, 32, 256, 2, 2, 16),
        "k_long",
        a="fp8",
        tuning={
            "cluster_dim": (1, 1),
            "gl2_prefetch_distance": 0,
            "split_b_lds_read": False,
            "interleave_lds_regions": False,
            "lds_buffers": 3,
        },
        mnk=(32, 32, 2147482624),
    ),
    # GroupLdsReads: the FP6 small (3 buffers) and medium tunings with grouped reads, each at the
    # problem it is tuned for, FP8, and FP4 with the 16x16 atom; rejected without PrefetchLdsRead
    # (the FP6 MAB tuning), with SplitBLdsRead and with the 32x16 atom. The rule sits after
    # SplitBRead (a tuning breaking both reports split_b_read) and before Gl2Distance (a tuning
    # breaking both reports grouped_reads).
    _row(
        "fp6_small_lb3_rg_256x2048x2048",
        T64X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "lds_buffers": 3, "group_lds_reads": True},
        mnk=(256, 2048, 2048),
    ),
    _row(
        "fp6_medium_rg",
        T128X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_MEDIUM, "group_lds_reads": True},
    ),
    _row(
        "fp6_medium_rg_2048x2048x65536",
        T128X128X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_MEDIUM, "group_lds_reads": True},
        mnk=(2048, 2048, 65536),
    ),
    _row(
        "fp8_rg",
        T128X128X256,
        "ok",
        a="fp8",
        tuning={"split_b_lds_read": False, "group_lds_reads": True},
    ),
    _row(
        "rg_no_prefetch",
        T256X16X512,
        "grouped_reads",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "group_lds_reads": True},
    ),
    _row(
        "rg_split_b",
        T128X128X256,
        "grouped_reads",
        a="fp8",
        tuning={"group_lds_reads": True},
    ),
    _row(
        "rg_fp4_32x16",
        T256X256X512,
        "grouped_reads",
        tuning={"split_b_lds_read": False, "group_lds_reads": True},
    ),
    _row(
        "fp4_16x16_rg",
        T128X128X512,
        "ok",
        tuning={"split_b_lds_read": False, "group_lds_reads": True},
    ),
    _row(
        "rg_split_b_no_prefetch",
        T256X256X512,
        "split_b_read",
        tuning={"prefetch_lds_read": False, "group_lds_reads": True},
    ),
    _row(
        "rg_gl2_1",
        T256X256X512,
        "grouped_reads",
        tuning={"gl2_prefetch_distance": 1, "group_lds_reads": True},
    ),
    # RegisterScales: direct reads with the 16x16 atom, FP6 on a 4x1 64x64x128 tile (no cluster, no
    # GL2 prefetch), also at K 400, whose partial last tile runs in the loop; the FP6 MAB tuning at
    # the problem it is tuned for, and FP8 and FP4; wave repeats of 8 along M, along N and 8 x 2;
    # rejected with PrefetchLdsRead, with the 32x16 atom and with 16 wave repeats along M (FP6) or
    # N (FP8: unlike Fp6ReadAheadRepeat, the cap holds for every type).
    # Without scale regions the FP6 MAB tile takes 3 LDS buffers with its regions not interleaved,
    # which do not fit with the scales in LDS (fp6_mab_lb3_lsi0); interleaved, 3 still do not fit
    # (fp6_mab_sreg_lb3). The rule sits after Fp6ReadAheadRepeat (a tuning breaking both reports
    # fp6_read_ahead_repeat) and before Gl2Distance (a tuning breaking both reports
    # register_scales); a tuning that also breaks SplitBRead reports split_b_read.
    _row(
        "fp6_sreg_t64x64x128",
        T64X64X128,
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
    ),
    _row(
        "fp6_sreg_t64x64x128_k_400",
        T64X64X128,
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
        mnk=(512, 1024, 400),
    ),
    _row(
        "fp6_mab_sreg_49152x16x32768",
        T256X16X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "register_scales": True},
        mnk=(49152, 16, 32768),
    ),
    _row(
        "fp6_mab_sreg_lb3_lsi0",
        T256X16X512,
        "ok",
        a="fp6",
        out="bf16",
        tuning={
            **FP6_MAB,
            "interleave_lds_regions": False,
            "lds_buffers": 3,
            "register_scales": True,
        },
    ),
    _row(
        "fp6_mab_sreg_lb3",
        T256X16X512,
        "interleave_capacity",
        a="fp6",
        out="bf16",
        tuning={**FP6_MAB, "lds_buffers": 3, "register_scales": True},
    ),
    _row(
        "fp6_sreg_repeat_8x1",
        _tile(128, 64, 128, 1, 4, 16),
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
    ),
    _row(
        "fp6_sreg_repeat_1x8",
        _tile(64, 128, 128, 4, 1, 16),
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
    ),
    _row(
        "fp6_sreg_repeat_8x2",
        _tile(128, 128, 128, 1, 4, 16),
        "ok",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
    ),
    _row(
        "sreg_fp6_repeat_16x1",
        _tile(256, 64, 128, 1, 4, 16),
        "register_scales",
        a="fp6",
        out="bf16",
        tuning=FP6_SREG,
    ),
    _row(
        "sreg_fp8_repeat_1x16",
        _tile(64, 256, 128, 4, 1, 16),
        "register_scales",
        a="fp8",
        tuning=FP6_SREG,
    ),
    _row(
        "fp8_sreg",
        T128X128X256,
        "ok",
        a="fp8",
        tuning={
            "prefetch_lds_read": False,
            "split_b_lds_read": False,
            "register_scales": True,
        },
    ),
    _row(
        "fp4_16x16_sreg",
        T128X128X512,
        "ok",
        tuning={
            "prefetch_lds_read": False,
            "split_b_lds_read": False,
            "register_scales": True,
        },
    ),
    _row(
        "sreg_prefetch",
        T64X128X512,
        "register_scales",
        a="fp6",
        out="bf16",
        tuning={**FP6_SMALL, "register_scales": True},
    ),
    _row(
        "sreg_fp4_32x16",
        T256X256X512,
        "register_scales",
        tuning={
            "prefetch_lds_read": False,
            "split_b_lds_read": False,
            "register_scales": True,
        },
    ),
    _row(
        "sreg_fp6_read_ahead_repeat_m16",
        _tile(256, 64, 128, 1, 4, 16),
        "fp6_read_ahead_repeat",
        a="fp6",
        tuning={"split_b_lds_read": False, "register_scales": True},
    ),
    _row(
        "sreg_split_b_no_prefetch",
        T256X256X512,
        "split_b_read",
        tuning={"prefetch_lds_read": False, "register_scales": True},
    ),
    _row(
        "sreg_gl2_1",
        T128X128X256,
        "register_scales",
        a="fp8",
        tuning={
            "split_b_lds_read": False,
            "gl2_prefetch_distance": 1,
            "register_scales": True,
        },
    ),
    # A problem on an instance that lacks a shape trait it needs (the pipeline's
    # GetUnsupportedReasonCode, trait_reason).
    _row(
        "needs_edge_m",
        T256X256X512,
        "edge_m",
        tuning={**NO_CLUSTER, "edge": False},
        mnk=(300, 256, 1024),
        fit=False,
    ),
    _row(
        "needs_edge_n",
        T256X256X512,
        "edge_n",
        tuning={**NO_CLUSTER, "edge": False},
        mnk=(256, 300, 1024),
        fit=False,
    ),
    _row(
        "needs_wide_a",
        T256X16X512,
        "wide_a",
        tuning={
            **NO_CLUSTER,
            "gl2_prefetch_distance": 0,
            "prefetch_lds_read": False,
            "split_b_lds_read": False,
        },
        mnk=(131072, 16, 65536),
        fit=False,
    ),
    _row(
        "needs_wide_b",
        _tile(16, 256, 512, 1, 4, 16),
        "wide_b",
        tuning={**NO_CLUSTER, "interleave_lds_regions": False},
        mnk=(16, 131072, 65536),
        fit=False,
    ),
    _row(
        "needs_wide_e",
        T256X256X512,
        "wide_e",
        tuning=NO_CLUSTER,
        mnk=(65536, 65536, 512),
        fit=False,
    ),
    _row(
        "needs_k_tail",
        T256X256X512,
        "k_tail",
        tuning=NO_CLUSTER,
        mnk=(256, 256, 640),
        fit=False,
    ),
    # An instance whose TailSteps is not below its tile's K steps (GetReason, validate_instance).
    _row("tail_steps_4", T256X256X512, "tail_steps", tuning={"tail_steps": 4}),
    # Instances that lack only one of the traits: edge M or edge N alone off, and a K tail longer
    # than the problem's.
    _row(
        "no_edge_m",
        T256X256X512,
        "edge_m",
        tuning={**NO_CLUSTER, "edge_m": False},
        mnk=(1000, 1024, 1024),
        fit=False,
    ),
    _row(
        "no_edge_n",
        T256X256X512,
        "edge_n",
        tuning={**NO_CLUSTER, "edge_n": False},
        mnk=(1024, 1000, 1024),
        fit=False,
    ),
    _row(
        "tail_2_on_tail_1",
        T256X256X512,
        "k_tail",
        tuning={**NO_CLUSTER, "tail_steps": 2},
        mnk=(1024, 1024, 1024 + 128),
        fit=False,
    ),
]

#: Reasons no row reaches, with why.
HOST_UNREACHABLE = {
    # The pads are derived from the tile, and every valid tile derives encodable ones.
    "lds_pad": "derived pads always encode",
    # At most 512 accumulators: 256x256 with a 2x2 wave group, 32x16 atoms (4 x 8 x 16).
    "accumulators": "valid tiles hold at most 512 accumulators per lane",
    # The rows build TailNumber::Full instances, which take every tile count.
    "tail_num": "parity instances take every K tile count (TailNumber::Full)",
}

_CPP_DTYPES = {
    "fp4": "ck_tile::pk_fp4_t",
    "fp6": "ck_tile::pk_fp6x16_t",
    "fp8": "ck_tile::fp8_t",
    "bf8": "ck_tile::bf8_t",
    "fp16": "ck_tile::half_t",
    "fp8e4m3": "ck_tile::fp8_t",
    "bf16": "ck_tile::bf16_t",
    "fp32": "float",
}


def row_spec(row):
    """The MxTdmScheduledSpec of a row."""
    sched = load_spec_module()
    m, n, k = row["mnk"]
    return sched.spec_from_tile(
        row["tile"], row["tuning"], row["a"], row["b"], row["out"], m, n, k
    )


def instance_tuning(row):
    """The tuning of a row's instance: a problem row's with exactly the problem's shape traits
    (shape_tuning) unless fit=False, else the row's as given."""
    if row["mnk"] != (0, 0, 0) and row["fit"]:
        return load_spec_module().shape_tuning(row_spec(row), row["tuning"])
    return row["tuning"]


def python_reason(row):
    """The Python spec's reason for a row."""
    sched = load_spec_module()
    spec = row_spec(row)
    tuning = instance_tuning(row)
    if row["mnk"] == (0, 0, 0):
        return sched.validate_instance(spec, tuning)
    reason = spec.validate(check_shape=True)
    return sched.trait_reason(spec, tuning) if reason == "ok" else reason


def _cpp_row(row):
    sched = load_spec_module()
    t, tuning = row["tile"], instance_tuning(row)
    shape = (
        f"ck_tile::ClusterTileGemmShape<{sched.cpp_cluster_sequence(tuning)}, "
        f"ck_tile::sequence<{t['tile_m']}, {t['tile_n']}, {t['tile_k']}>, "
        f"ck_tile::sequence<{t['warp_m']}, {t['warp_n']}, 1>, "
        f"ck_tile::sequence<{t['warp_tile_m']}, 16, 128>>"
    )
    problem = (
        f"ck_tile::MxGemmTdmProblem<{_CPP_DTYPES[row['a']]}, "
        f"{_CPP_DTYPES[row['b']]}, {_CPP_DTYPES[row['out']]}, {shape}, "
        f"{sched.cpp_kernel_traits(row_spec(row), tuning)}>"
    )
    policy = sched.cpp_policy_type(tuning)
    if row["mnk"] == (0, 0, 0):
        check = f'check_instance<P, Policy>("{row["name"]}", "{row["reason"]}");'
    else:
        m, n, k = row["mnk"]
        rebase_e = "true" if sched.normalize_tuning(tuning)["wide_e"] else "false"
        check = (
            f'check_problem<P, Policy, {rebase_e}>("{row["name"]}", {m}, {n}, {k}, '
            f'"{row["reason"]}");'
        )
    return [
        "{",
        f"    using P = {problem};",
        f"    using Policy = {policy};",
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
