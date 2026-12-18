# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""comp_tdm_scheduled in Python: spec, validator, names, tuning.

The Python side of MxGemmPipelineAgBgCrCompTDMScheduledPolicy's compile-time rules (in
include/ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_comp_tdm_scheduled_policy.hpp) and
the pipeline's problem rules (MxGemmPipelineAgBgCrCompTDMScheduled::GetUnsupportedReasonCode:
validate()'s shape rules, then trait_reason()'s shape traits); the two must agree.

The tuning knobs (TUNING_DEFAULTS) are the policy's template parameters and the cluster, which
tile_engine's ``tuning_config`` (or ``pipeline_tuning_config.comp_tdm_scheduled``) section and the dispatcher's config
carry; the rest comes from the
tile config and the data types.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _load_common():
    """mx_tdm_common.py beside this file, the rules and helpers both MX TDM pipelines' modules
    share, loaded by its path as this module is."""
    name = "mx_tdm_common"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("mx_tdm_common.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_common = _load_common()

#: The warp tile K (WMMA K) the pipeline supports (the policy's kAtomK): one K step.
WMMA_K = 128
WAVE = 32
WAVES = 4
BLOCK_K = 32
#: K values in an FP6 pack (12 bytes): FP6 K is a multiple of this (GetKMultiple).
FP6_PACK_K = 16
#: The K of a scale row: four E8M0 scales of BLOCK_K values each ([ceil(K / 128)][MN][4]).
SCALE_PACK_K = 4 * BLOCK_K
DATA_PAD_BYTES = 16
BANK_CYCLE_BYTES = 256
MXS_BLOCK_BYTES = 256
MXS_PAD_BYTES = 16
SEGMENT_BYTES = 1 << 16
TDM_PAD_PERIOD_MIN = 8
TDM_PAD_PERIOD_MAX = 1024
TDM_PAD_MAX_BYTES = 128 * 4
LDS_PAD_STEP_BYTES = 8
I32_SPAN = _common.I32_SPAN
LDS_CAPACITY_BYTES = 327680
VGPRS = 1024
LANE_GROUPS = 2
#: The largest s_wait_dscnt immediate (the policy's kDscntMax).
DSCNT_MAX = 63
#: The widest LDS read of a lane, in bytes (the policy's kLdsReadMaxBytes).
LDS_READ_MAX_BYTES = 16

MX_DTYPES = ("fp4", "fp6", "fp8", "bf8")
#: Bits per K value of an A or B type (the policy's GetElemBits); "fp6" is pk_fp6x16_t.
DTYPE_BITS = {"fp4": 4, "fp6": 6, "fp8": 8, "bf8": 8}
OUT_DTYPES = ("fp8e4m3", "fp16", "bf16")
#: The LDS buffer counts (the policy's LdsBuffers).
LDS_BUFFERS = (2, 3)
#: The GL2 prefetch's granule (the policy's kGl2LineBytes).
GL2_LINE_BYTES = 256
#: The largest FP6 wave repeat along M or N with prefetch_lds_read (the policy's
#: kFp6ReadAheadRepeatMax).
FP6_READ_AHEAD_REPEAT_MAX = 8
#: The largest wave repeat along M or N with register_scales (the policy's
#: kRegisterScalesRepeatMax).
REGISTER_SCALES_REPEAT_MAX = 8

#: The tuning knobs and their defaults: the cluster and the policy's template parameters
#: (Gl2PrefetchDistance, PrefetchLdsRead, SplitBLdsRead, InterleaveLdsRegions, LdsBuffers,
#: GroupLdsReads, RegisterScales).
TUNING_DEFAULTS: Dict[str, object] = {
    "cluster_dim": (4, 4, 1),
    "gl2_prefetch_distance": 4,
    "prefetch_lds_read": True,
    "split_b_lds_read": True,
    "interleave_lds_regions": True,
    "lds_buffers": 2,
    "group_lds_reads": False,
    "register_scales": False,
}

#: Shape-dependent code paths of an instance (the Problem's MxTdmGemmTraits<EdgeM, EdgeN, WideA,
#: WideB, TailSteps>, and wide_e the epilogue's RebaseE, MxTdmStoreEpilogue<P, RebaseE>): an
#: instance fixes them and runs every problem they cover. The defaults run any M and N (edge on),
#: narrow offsets and no K tail; they are not MxTdmGemmTraits<>'s, whose edge is off.
#: shape_tuning sets them from a problem. Every instance runs any tile count (the pipeline's
#: TailNumber picks the variant).
SHAPE_DEFAULTS: Dict[str, object] = {
    "edge_m": True,
    "edge_n": True,
    "wide_a": False,
    "wide_b": False,
    "wide_e": False,
    "tail_steps": 0,
}

_EDGE_KEYS = ("edge_m", "edge_n")
_WIDE_KEYS = ("wide_a", "wide_b", "wide_e")
#: The earlier single traits, still accepted: each sets all the traits it stands for.
SHAPE_ALIASES: Dict[str, Tuple[str, ...]] = {"edge": _EDGE_KEYS, "wide": _WIDE_KEYS}

# The short reason codes (MxTdmScheduledReason): validate()'s, in its order, then
# validate_instance()'s tail_steps, then trait_reason()'s pipeline traits, then tail_num, which no
# Python check returns (the TailNumber variant, which a tuning does not choose).
REASONS = (
    "ok",
    "shape_positive",
    "k_scale_block",
    "out_dtype",
    "tile_mn",
    "dtype",
    "dtype_width",
    "tile_k",
    "wave_group",
    "mma",
    "tile_atoms",
    "scale_span",
    "k_short",
    "k_long",
    "split_b_read",
    "grouped_reads",
    "fp6_read_ahead_repeat",
    "register_scales",
    "gl2_distance",
    "lds_buffers",
    "lds_buffers_row",
    "cluster_dim",
    "cluster_size",
    "cluster_grid",
    "lds_pad",
    "accumulators",
    "interleave_repeat",
    "interleave_baseline_split",
    "interleave_capacity",
    "lds_capacity",
    "tail_steps",
    "edge_m",
    "edge_n",
    "wide_a",
    "wide_b",
    "k_tail",
    "tail_num",
)

#: The kernel's reason codes (MxGemmKernel::GetUnsupportedReason), after the pipeline's: wide_e,
#: E past 2^31 elements on an epilogue that does not rebase E (kMxTdmWideEReasonCode).
KERNEL_REASONS = ("wide_e",)


_round_up = _common.round_up
_ceil_div = _common.ceil_div


def _pow2_ceil(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


def _is_pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def _is_pad_period(block_bytes: int) -> bool:
    """Whether the TDM pads every block_bytes itself (the policy's IsPadPeriod): a power of two
    of 8..1024 B. A data load with another padded block runs in iterate mode."""
    return TDM_PAD_PERIOD_MIN <= block_bytes <= TDM_PAD_PERIOD_MAX and _is_pow2(
        block_bytes
    )


@dataclass(frozen=True)
class Pad:
    """pad_bytes of LDS padding after every block_bytes written."""

    pad_bytes: int = 0
    block_bytes: int = 0

    @property
    def on(self) -> bool:
        return self.pad_bytes > 0


@dataclass(frozen=True)
class Operand:
    """One operand's place in an LDS buffer (MxTdmScheduledOperand)."""

    rows: int = 0
    base: int = 0
    stride: int = 0
    pad_bytes: int = 0
    block_bytes: int = 0
    iterate_rows: int = 0
    iterate_stride: int = 0

    def as_list(self) -> List[int]:
        return [
            self.rows,
            self.base,
            self.stride,
            self.pad_bytes,
            self.block_bytes,
            self.iterate_rows,
            self.iterate_stride,
        ]


@dataclass(frozen=True)
class LdsLayout:
    reason: str = "ok"
    row_bytes: int = 0
    k_steps: int = 0
    a: Operand = Operand()
    b: Operand = Operand()
    a_scale: Operand = Operand()
    b_scale: Operand = Operand()
    buffer_bytes: int = 0
    buffer_stride: int = 0
    lds_bytes: int = 0


@dataclass(frozen=True)
class _Placement:
    reason: str = "ok"
    a_base: int = 0
    a_stride: int = 0
    b_base: int = 0
    b_stride: int = 0
    scale_base: int = 0
    aligned: bool = False
    span: int = 0


def _place(
    first_is_b, comp_first, stride, second_stride, scale_base, aligned=False, span=0
):
    if first_is_b:
        return _Placement(
            "ok", comp_first, second_stride, 0, stride, scale_base, aligned, span
        )
    return _Placement(
        "ok", 0, stride, comp_first, second_stride, scale_base, aligned, span
    )


@dataclass(frozen=True)
class MxTdmScheduledSpec:
    """One comp_tdm_scheduled kernel: problem, tile and tuning."""

    M: int = 0
    N: int = 0
    K: int = 0
    out_dtype: str = "fp8e4m3"
    tile_m: int = 256
    tile_n: int = 256
    tile_k: int = 512
    wave_group: Tuple[int, int] = (2, 2)
    cluster_dim: Tuple[int, int, int] = (4, 4, 1)
    gl2_prefetch_distance: int = 4
    prefetch_lds_read: bool = True
    split_b_lds_read: bool = True
    interleave_lds_regions: bool = True
    lds_buffers: int = 2
    group_lds_reads: bool = False
    register_scales: bool = False
    mma: str = "32x16"
    warp_tile_k: int = WMMA_K
    a_dtype: str = "fp4"
    b_dtype: str = "fp4"

    # The WMMA atom.
    @property
    def warp_m(self) -> int:
        return self.wave_group[0]

    @property
    def warp_n(self) -> int:
        return self.wave_group[1]

    @property
    def atom_m(self) -> int:
        return 32 if self.mma == "32x16" else 16

    atom_n = 16

    @property
    def c_frag_len(self) -> int:
        return 16 if self.mma == "32x16" else 8

    @property
    def a_rows(self) -> int:
        return 2 if self.mma == "32x16" else 1

    @staticmethod
    def dtype_bits(t: str) -> int:
        return DTYPE_BITS[t]

    @property
    def elem_bits(self) -> int:
        return self.dtype_bits(self.a_dtype)

    def k_bytes(self, k: int) -> int:
        """Bytes of k K values of an A or B row (the policy's GetKBytes): 6-bit elements take
        3 bytes per 4 values."""
        return _common.packed_k(k, self.elem_bits)

    @property
    def step_bytes(self) -> int:
        return self.k_bytes(self.warp_tile_k)

    @property
    def chunk_bytes(self) -> int:
        """Bytes of a lane's K chunk of a row and K step (the policy's GetChunkBytes)."""
        return 24 if self.elem_bits == 6 else 16

    @property
    def chunks_per_lane(self) -> int:
        return self.step_bytes // (LANE_GROUPS * self.chunk_bytes)

    @property
    def reads_per_fragment(self) -> int:
        """ds_loads per lane of a row fragment of a K step (the policy's GetReadsPerFragment):
        the fewest that carry its chunks' bytes, at most LDS_READ_MAX_BYTES each (FP6: three).
        """
        return self.chunks_per_lane * self.chunk_bytes // LDS_READ_MAX_BYTES

    @property
    def region_align(self) -> int:
        """The alignment of the LDS regions, in bytes (the policy's GetRegionAlign)."""
        return 256 if self.elem_bits == 8 else 512

    @property
    def wave_repeat_m(self) -> int:
        return self.tile_m // (self.warp_m * self.atom_m)

    @property
    def wave_repeat_n(self) -> int:
        return self.tile_n // (self.warp_n * self.atom_n)

    @property
    def k_steps(self) -> int:
        return self.tile_k // self.warp_tile_k

    @property
    def tail_steps(self) -> int:
        """The K steps of the K tail (MxTdmSelectTraits): 0 without one, and 0 for a
        partial tile of every K step, which the loop runs as a whole tile (full_tiles).
        """
        tail = self.K % self.tile_k
        if tail > self.tile_k - self.warp_tile_k:
            return 0
        return _ceil_div(tail, self.warp_tile_k)

    @property
    def full_tiles(self) -> int:
        """The K tiles the loop runs (the pipeline's GetFullTiles): the whole tiles, and a
        partial tile of every K step."""
        return self.K // self.tile_k + (
            self.K % self.tile_k > self.tile_k - self.warp_tile_k
        )

    @property
    def edge_m(self) -> bool:
        return self.M % self.tile_m != 0

    @property
    def edge_n(self) -> bool:
        return self.N % self.tile_n != 0

    @property
    def packed_k(self) -> int:
        return self.k_bytes(self.K)

    @property
    def spans(self) -> _common.Spans:
        """The problem's extents that bound the offsets (MxTdmProblemSpans)."""
        return _common.spans(
            self.M, self.N, self.K, self.tile_m, self.tile_n, self.elem_bits
        )

    @property
    def wide_a(self) -> bool:
        return self.spans.wide_a()

    @property
    def wide_b(self) -> bool:
        return self.spans.wide_b()

    @property
    def wide_e(self) -> bool:
        return self.spans.wide_e()

    @property
    def has_cluster(self) -> bool:
        return not (self.cluster_dim[0] == 1 and self.cluster_dim[1] == 1)

    @property
    def half_b(self) -> bool:
        return self.prefetch_lds_read and self.split_b_lds_read

    @property
    def uses_register_scales(self) -> bool:
        """Whether the scale words bypass LDS (the policy's GetRegisterScales): register_scales
        with prefetch_lds_read off."""
        return self.register_scales and not self.prefetch_lds_read

    @property
    def a_scale_reads(self) -> int:
        """LDS reads of a K step's A scales (A's part of the policy's GetScaleReads): none with
        register_scales."""
        return 0 if self.uses_register_scales else max(1, self.wave_repeat_m // 4)

    @property
    def b_scale_reads(self) -> int:
        """LDS reads of a K step's B scales (B's part of the policy's GetScaleReads): none with
        register_scales."""
        return 0 if self.uses_register_scales else max(1, self.wave_repeat_n // 4)

    @property
    def reads_per_step(self) -> int:
        """LDS reads of a K step, clamped to the s_wait_dscnt immediate (the policy's
        GetReadsPerStep)."""
        reads = (
            self.a_scale_reads
            + self.b_scale_reads
            + self.reads_per_fragment
            * (self.a_rows * self.wave_repeat_m + self.wave_repeat_n)
        )
        return min(reads, DSCNT_MAX)

    @property
    def late_pending_reads(self) -> int:
        return self.reads_per_step if self.prefetch_lds_read else 0

    @property
    def grid(self) -> Tuple[int, int]:
        """Workgroups along x (N tiles) and y (M tiles)."""
        return _ceil_div(self.N, self.tile_n), _ceil_div(self.M, self.tile_m)

    # LDS layout.
    def derived_pads(self) -> Dict[str, Pad]:
        k_bytes = self.k_bytes(self.tile_k)

        def data_block(repeat: int) -> int:
            """The policy's GetDataPadBlock: lcm(lane step, bank cycle), the lanes of a lane group
            reading rows `repeat` apart."""
            step = repeat * k_bytes
            return step * BANK_CYCLE_BYTES // math.gcd(step, BANK_CYCLE_BYTES)

        def scale_pad(repeat: int) -> Pad:
            per_block = (SCALE_PACK_K // BLOCK_K) * repeat
            if repeat < 4 or per_block % 16 or (per_block // 16) & 1:
                return Pad()
            return Pad(MXS_PAD_BYTES, MXS_BLOCK_BYTES)

        rm, rn = self.wave_repeat_m, self.wave_repeat_n
        # With register_scales the scales have no LDS region and no padding.
        return {
            "a": Pad(DATA_PAD_BYTES, data_block(rm)),
            "b": Pad(DATA_PAD_BYTES, data_block(rn)),
            "a_scale": Pad() if self.uses_register_scales else scale_pad(rm),
            "b_scale": Pad() if self.uses_register_scales else scale_pad(rn),
        }

    def _interleave_placement(
        self, comp_a, comp_b, data_a, data_b, scales
    ) -> _Placement:
        seg = SEGMENT_BYTES
        lanes = min(self.atom_m, self.atom_n)

        def coarse(is_b: bool) -> bool:
            tile = self.tile_n if is_b else self.tile_m
            waves = self.warp_n if is_b else self.warp_m
            repeat = self.wave_repeat_n if is_b else self.wave_repeat_m
            return lanes * repeat >= tile // waves

        if self.warp_m == 1 or self.warp_n == 1:
            active_b = self.warp_n > 1
            comp_act = comp_b if active_b else comp_a
            comp_share = comp_a if active_b else comp_b
            data_act = data_b if active_b else data_a
            if not coarse(active_b):
                return _Placement("interleave_repeat")
            if active_b and data_b <= seg and comp_b >= seg:
                return _Placement("interleave_baseline_split")
            stride = comp_act + 2 * comp_share
            if stride // seg > (data_act - 1) // seg:
                return _place(active_b, comp_act, stride, comp_share, stride + comp_act)
            pre = _round_up(stride, seg)
            span = pre + comp_act
            return _place(
                active_b, comp_act, pre, comp_share, span, True, span + scales
            )
        if not coarse(True):
            return _Placement("interleave_repeat")
        a_cols = self.atom_m * self.warp_m * self.wave_repeat_m
        a_readable = coarse(False) or (self.tile_m // 2) % a_cols == 0
        if not a_readable:
            stride = comp_b + 2 * comp_a
            if stride >= seg:
                return _place(True, comp_b, stride, comp_a, stride + comp_b)
            pre = _round_up(stride, seg)
            span = pre + comp_b
            return _place(True, comp_b, pre, comp_a, span, True, span + scales)
        pair = comp_a + comp_b
        if pair < seg:
            span = seg + pair
            return _place(True, comp_b, seg, seg, span, True, span + scales)
        return _place(True, comp_b, pair, pair, 2 * pair)

    def lds_layout(self) -> LdsLayout:
        """The LDS layout of a spec whose tile, types and wave group are valid (the policy's
        GetLdsLayout); with register_scales the scale regions are empty, both starting at the B
        scales' base, with components of 0 bytes."""
        pads = self.derived_pads()
        row_bytes = self.k_bytes(self.tile_k)
        steps = self.k_steps
        a_rows, b_rows = self.tile_m // 2, self.tile_n // 2

        def data_component(rows: int, pad: Pad) -> Tuple[int, int, int]:
            if pad.on and not _is_pad_period(pad.block_bytes):
                iterate_rows = pad.block_bytes // row_bytes
                stride = pad.block_bytes + pad.pad_bytes
                return _ceil_div(rows, iterate_rows) * stride, iterate_rows, stride
            size = rows * row_bytes
            if pad.on:
                size += size // pad.block_bytes * pad.pad_bytes
            return size, 0, 0

        def scale_region(rows: int, pad: Pad) -> int:
            if self.uses_register_scales:
                return 0
            size = 2 * rows * steps * 4
            return (
                size // pad.block_bytes * (pad.block_bytes + pad.pad_bytes)
                if pad.on
                else size
            )

        def scale_component(rows: int, pad: Pad) -> int:
            if self.uses_register_scales:
                return 0
            size = steps * rows * 4
            return size + (size // pad.block_bytes * pad.pad_bytes if pad.on else 0)

        a_bytes, a_it_rows, a_it_stride = data_component(a_rows, pads["a"])
        b_bytes, b_it_rows, b_it_stride = data_component(b_rows, pads["b"])
        align = self.region_align
        b_scale_region = _round_up(scale_region(b_rows, pads["b_scale"]), align)
        a_scale_region = _round_up(scale_region(a_rows, pads["a_scale"]), align)
        b_end = _round_up(2 * b_bytes, align)
        a_base = b_end + b_scale_region + a_scale_region
        placement = _Placement("ok", a_base, a_bytes, 0, b_bytes, b_end)
        baseline_span = a_base + 2 * a_bytes
        natural_stride = a_base + _round_up(2 * a_bytes, align)
        if self.interleave_lds_regions:
            placement = self._interleave_placement(
                a_bytes,
                b_bytes,
                a_rows * row_bytes,
                b_rows * row_bytes,
                b_scale_region + a_scale_region,
            )
            if placement.reason != "ok":
                return LdsLayout(reason=placement.reason)
        # Buffer i starts i * buffer_stride in (the policy's GetLdsLayout): not aligned, the
        # stride is natural_stride rounded up to a power of two when the last buffer still fits;
        # aligned, always a power of two, and lds_buffers strides must fit.
        buffers = self.lds_buffers
        if placement.aligned:
            buffer_stride = _pow2_ceil(max(natural_stride, placement.span))
            if buffers * buffer_stride > LDS_CAPACITY_BYTES:
                return LdsLayout(reason="interleave_capacity")
            last = (buffers - 1) * buffer_stride
            lds_bytes = max(last + baseline_span, last + placement.span)
        else:
            buffer_stride = natural_stride
            pow2 = _pow2_ceil(natural_stride)
            if (buffers - 1) * pow2 + natural_stride <= LDS_CAPACITY_BYTES:
                buffer_stride = pow2
            lds_bytes = (buffers - 1) * buffer_stride + baseline_span
        b_scale_base = placement.scale_base
        a_scale_base = b_scale_base + b_scale_region
        a_scale_comp = scale_component(a_rows, pads["a_scale"])
        b_scale_comp = scale_component(b_rows, pads["b_scale"])
        pa, pb, pas, pbs = pads["a"], pads["b"], pads["a_scale"], pads["b_scale"]
        return LdsLayout(
            reason="ok",
            row_bytes=row_bytes,
            k_steps=steps,
            a=Operand(
                a_rows,
                placement.a_base,
                placement.a_stride,
                pa.pad_bytes,
                pa.block_bytes,
                a_it_rows,
                a_it_stride,
            ),
            b=Operand(
                b_rows,
                placement.b_base,
                placement.b_stride,
                pb.pad_bytes,
                pb.block_bytes,
                b_it_rows,
                b_it_stride,
            ),
            a_scale=Operand(
                a_rows, a_scale_base, a_scale_comp, pas.pad_bytes, pas.block_bytes
            ),
            b_scale=Operand(
                b_rows, b_scale_base, b_scale_comp, pbs.pad_bytes, pbs.block_bytes
            ),
            buffer_bytes=max(
                placement.a_base + placement.a_stride + a_bytes,
                placement.b_base + placement.b_stride + b_bytes,
                a_scale_base + 2 * a_scale_comp,
                b_scale_base + 2 * b_scale_comp,
            ),
            buffer_stride=buffer_stride,
            lds_bytes=lds_bytes,
        )

    # Validation.
    @staticmethod
    def _pad_reason(pad: Pad, row_bytes: int, rows: int, chunk: int) -> str:
        if pad.pad_bytes < 0 or pad.block_bytes < 0:
            return "lds_pad"
        if not pad.on:
            return "ok"
        if pad.pad_bytes % LDS_PAD_STEP_BYTES or pad.pad_bytes > TDM_PAD_MAX_BYTES:
            return "lds_pad"
        # A block that is not a pad period needs iterate mode: data only (row_bytes 0 for the
        # scales), at least one row, whole rows per block and whole blocks per component.
        block = pad.block_bytes
        if not _is_pad_period(block) and (
            row_bytes == 0
            or block < row_bytes
            or block % row_bytes
            or rows % (block // row_bytes)
        ):
            return "lds_pad"
        if block % chunk:
            return "lds_pad"
        return "ok"

    def validate(self, check_shape: bool = True) -> str:
        """ "ok" if the spec builds, else the code of the first rule broken (GetReason, then
        GetUnsupportedReason for the rules that need M, N and K).

        check_shape: check the rules that need M, N and K (off for a tile-only instance).
        """
        # FP6 takes any K that is a multiple of 16, below tile_k too (GetKMultiple,
        # IsKShortAllowed).
        fp6 = self.a_dtype == "fp6"
        if check_shape:
            if self.M <= 0 or self.N <= 0 or self.K <= 0:
                return "shape_positive"
            if self.K % (FP6_PACK_K if fp6 else BLOCK_K):
                return "k_scale_block"
        if self.out_dtype not in OUT_DTYPES:
            return "out_dtype"
        valid_mn = (16, 32, 64, 128, 256)
        if self.tile_m not in valid_mn or self.tile_n not in valid_mn:
            return "tile_mn"
        if self.a_dtype not in MX_DTYPES or self.b_dtype not in MX_DTYPES:
            return "dtype"
        if self.dtype_bits(self.b_dtype) != self.elem_bits:
            return "dtype_width"
        fp4 = self.a_dtype == "fp4"
        if not (
            self.tile_k in (128, 256)
            or ((fp4 or fp6) and self.tile_k == 512)
            or (fp4 and self.tile_k == 1024)
        ):
            return "tile_k"
        if tuple(self.wave_group) not in ((2, 2), (4, 1), (1, 4)):
            return "wave_group"
        if not (self.mma == "16x16" or (fp4 and self.mma == "32x16")):
            return "mma"
        if self.tile_m % (self.warp_m * self.atom_m) or self.tile_n % (
            self.warp_n * self.atom_n
        ):
            return "tile_atoms"
        rm, rn = self.wave_repeat_m, self.wave_repeat_n
        if check_shape:
            if self.spans.scale_span():
                return "scale_span"
            if self.K < self.tile_k and not fp6:
                return "k_short"
            # The loads look max(gl2_prefetch_distance, lds_buffers) + 1 tiles past K in i32.
            lookahead = (
                max(self.gl2_prefetch_distance, self.lds_buffers) + 1
            ) * self.tile_k
            if self.K > I32_SPAN - 1 - lookahead:
                return "k_long"
        if self.split_b_lds_read and (not self.prefetch_lds_read or rn % 2):
            return "split_b_read"
        if self.group_lds_reads and (
            not self.prefetch_lds_read or self.split_b_lds_read or self.atom_m != 16
        ):
            return "grouped_reads"
        if fp6 and self.prefetch_lds_read and max(rm, rn) > FP6_READ_AHEAD_REPEAT_MAX:
            return "fp6_read_ahead_repeat"
        if self.register_scales and (
            self.prefetch_lds_read
            or self.atom_m != 16
            or max(rm, rn) > REGISTER_SCALES_REPEAT_MAX
        ):
            return "register_scales"
        if self.gl2_prefetch_distance != 0 and not 2 <= self.gl2_prefetch_distance <= 8:
            return "gl2_distance"
        if self.lds_buffers not in LDS_BUFFERS:
            return "lds_buffers"
        # The GL2 prefetch of rows that divide a line follows the tile index's parity, which a
        # tile's buffer gives at compile time only with two buffers.
        row_bytes = self.k_bytes(self.tile_k)
        if (
            self.lds_buffers != 2
            and row_bytes < GL2_LINE_BYTES
            and GL2_LINE_BYTES % row_bytes == 0
        ):
            return "lds_buffers_row"
        cx, cy, cz = self.cluster_dim
        if cx < 1 or cy < 1 or cz < 1:
            return "cluster_dim"
        if cz != 1 or cx * cy > 16:
            return "cluster_size"
        if check_shape and not _common.cluster_divides_grid(
            self.M, self.N, self.tile_m, self.tile_n, self.cluster_dim
        ):
            return "cluster_grid"
        pads = self.derived_pads()
        checks = (
            (pads["a"], self.tile_m // 2, 16, True),
            (pads["b"], self.tile_n // 2, 16, True),
            (pads["a_scale"], self.tile_m // 2, min(16, 4 * rm), False),
            (pads["b_scale"], self.tile_n // 2, min(16, 4 * rn), False),
        )
        for pad, rows, chunk, data in checks:
            reason = self._pad_reason(pad, row_bytes if data else 0, rows, chunk)
            if reason != "ok":
                return reason
            if (
                data
                and pad.on
                and _is_pad_period(pad.block_bytes)
                and (pad.block_bytes % row_bytes)
            ):
                return "lds_pad"
        if rm * rn * self.c_frag_len > VGPRS:
            return "accumulators"
        layout = self.lds_layout()
        if layout.reason != "ok":
            return layout.reason
        if layout.lds_bytes > LDS_CAPACITY_BYTES:
            return "lds_capacity"
        return "ok"

    # Names.
    def tuning_name(self, with_shape_parts: bool = True) -> str:
        """The kernel name after the tile: cluster, then each non-default value (the policy's GetTuningName)."""
        cx, cy, _ = self.cluster_dim
        name = f"_c{cx}x{cy}"
        if with_shape_parts and self.out_dtype != "fp8e4m3":
            name += f"_{self.out_dtype}"
        if with_shape_parts and tuple(self.wave_group) != (2, 2):
            name += f"_wg{self.warp_m}x{self.warp_n}"
        if self.gl2_prefetch_distance != 4:
            name += f"_pf{self.gl2_prefetch_distance}"
        if not self.prefetch_lds_read:
            name += "_lp0"
        if not self.split_b_lds_read:
            name += "_hplrnone"
        if not self.interleave_lds_regions:
            name += "_lsi0"
        if self.lds_buffers != 2:
            name += f"_lb{self.lds_buffers}"
        if self.group_lds_reads:
            name += "_rg"
        if self.register_scales:
            name += "_sreg"
        if with_shape_parts and self.mma == "16x16":
            name += "_mma16"
        return name


# tile_engine / dispatcher configs.


def normalize_tuning(tuning: Optional[Dict]) -> Dict[str, object]:
    """A complete tuning dict: the defaults for missing keys; unknown keys are an error. An
    alias (SHAPE_ALIASES: edge, wide) sets every trait it stands for, and is an error next to
    one of them."""
    tuning = dict(tuning or {})
    unknown = (
        set(tuning) - set(TUNING_DEFAULTS) - set(SHAPE_DEFAULTS) - set(SHAPE_ALIASES)
    )
    if unknown:
        raise ValueError(f"unknown comp_tdm_scheduled tuning keys: {sorted(unknown)}")
    tuning = _common.spread_aliases("comp_tdm_scheduled", tuning, SHAPE_ALIASES)
    out = dict(TUNING_DEFAULTS)
    out.update(SHAPE_DEFAULTS)
    out.update(tuning)
    out["cluster_dim"] = _common.cluster_dim("comp_tdm_scheduled", out["cluster_dim"])
    for key in (
        "prefetch_lds_read",
        "split_b_lds_read",
        "interleave_lds_regions",
        "group_lds_reads",
        "register_scales",
        *_EDGE_KEYS,
        *_WIDE_KEYS,
    ):
        out[key] = bool(out[key])
    buffers = out["lds_buffers"]
    if isinstance(buffers, bool) or int(buffers) != buffers:
        raise ValueError(
            f"comp_tdm_scheduled lds_buffers must be an integer: {buffers!r}"
        )
    out["lds_buffers"] = int(buffers)
    out["tail_steps"] = int(out["tail_steps"])
    return out


def is_default_tuning(tuning: Optional[Dict]) -> bool:
    t = normalize_tuning(tuning)
    return all(t[k] == normalize_tuning({})[k] for k in t)


def schedule_tunings() -> List[Dict[str, object]]:
    """Tunings that reach every tile-dependent outcome of validate() (the defaults first): the
    knobs a tile's validity turns on are SplitBLdsRead, PrefetchLdsRead, InterleaveLdsRegions,
    LdsBuffers, GroupLdsReads and RegisterScales.
    """
    return [
        normalize_tuning(
            {
                "split_b_lds_read": split_b,
                "prefetch_lds_read": prefetch,
                "interleave_lds_regions": interleave,
                "lds_buffers": buffers,
                "group_lds_reads": grouped,
                "register_scales": registers,
            }
        )
        for registers, grouped, buffers, split_b, prefetch, interleave in itertools.product(
            (False, True),
            (False, True),
            LDS_BUFFERS,
            (True, False),
            (True, False),
            (True, False),
        )
    ]


def expand_tuning_config(tuning_config: Optional[Dict]) -> List[Dict[str, object]]:
    """The product of a sweep's comp_tdm_scheduled tuning section (``tuning_config`` or
    ``pipeline_tuning_config.comp_tdm_scheduled``: {"key": {"values": [...]}}), normalized."""
    return _common.expand_tuning_config(
        tuning_config, normalize_tuning, label="comp_tdm_scheduled tuning "
    )


#: tile_engine / dispatcher output datatype names to the spec's.
TE_OUT_DTYPES = {"fp8": "fp8e4m3", "fp16": "fp16", "bf16": "bf16"}


def spec_from_tile(
    tile_config: Dict,
    tuning: Optional[Dict],
    a_dtype: str = "fp4",
    b_dtype: Optional[str] = None,
    out_dtype: str = "fp8e4m3",
    M: int = 0,
    N: int = 0,
    K: int = 0,
) -> MxTdmScheduledSpec:
    """The spec of a tile_engine tile config with a tuning (M, N, K 0: the instance alone)."""
    t = normalize_tuning(tuning)
    if tile_config.get("warp_k", 1) != 1:
        raise ValueError("comp_tdm_scheduled needs warp_k 1")
    warp_tile_k = tile_config.get("warp_tile_k", WMMA_K)
    if tile_config.get("warp_tile_n", 16) != 16 or warp_tile_k != WMMA_K:
        raise ValueError(
            f"comp_tdm_scheduled needs a warp tile of 32x16x{WMMA_K} or 16x16x{WMMA_K}"
        )
    mma = {32: "32x16", 16: "16x16"}.get(tile_config.get("warp_tile_m"))
    if mma is None:
        raise ValueError("comp_tdm_scheduled needs warp_tile_m 32 or 16")
    return MxTdmScheduledSpec(
        M=M,
        N=N,
        K=K,
        out_dtype=out_dtype,
        tile_m=tile_config["tile_m"],
        tile_n=tile_config["tile_n"],
        tile_k=tile_config["tile_k"],
        wave_group=(tile_config["warp_m"], tile_config["warp_n"]),
        cluster_dim=t["cluster_dim"],
        gl2_prefetch_distance=t["gl2_prefetch_distance"],
        prefetch_lds_read=t["prefetch_lds_read"],
        split_b_lds_read=t["split_b_lds_read"],
        interleave_lds_regions=t["interleave_lds_regions"],
        lds_buffers=t["lds_buffers"],
        group_lds_reads=t["group_lds_reads"],
        register_scales=t["register_scales"],
        mma=mma,
        warp_tile_k=warp_tile_k,
        a_dtype=a_dtype,
        b_dtype=b_dtype or a_dtype,
    )


def instance_name_suffix(spec: MxTdmScheduledSpec, tuning: Optional[Dict]) -> str:
    """What a comp_tdm_scheduled instance adds to the tile_engine kernel name: the tuning suffix without the
    parts the name already carries, then the shape traits that are not the defaults, in the
    earlier single traits' names where they apply: _noedge (edge_m and edge_n off), else
    _edgem or _edgen (only that one on); _tail<n>; _wide (wide_a, wide_b and wide_e on),
    else _wide with the wide operands (_widea, _wideab, ...)."""
    t = normalize_tuning(tuning)
    suffix = spec.tuning_name(with_shape_parts=False)
    edges = "".join(k[-1] for k in _EDGE_KEYS if t[k])
    if not edges:
        suffix += "_noedge"
    elif len(edges) < len(_EDGE_KEYS):
        suffix += f"_edge{edges}"
    if t["tail_steps"]:
        suffix += f"_tail{t['tail_steps']}"
    wides = "".join(k[-1] for k in _WIDE_KEYS if t[k])
    if len(wides) == len(_WIDE_KEYS):
        suffix += "_wide"
    elif wides:
        suffix += f"_wide{wides}"
    return suffix


def shape_tuning(spec: MxTdmScheduledSpec, tuning: Optional[Dict]) -> Dict[str, object]:
    """The tuning of the instance that runs spec's M x N x K problem (MxTdmSelectTraits):
    the tuning's knobs with exactly the edge and wide traits and the tail_steps the problem
    needs. The tuning's own shape traits are replaced, not kept. Whether the instance runs
    the problem at all is spec.validate()'s (k_short, k_long, ...)."""
    t = normalize_tuning(tuning)
    for key in (*_EDGE_KEYS, *_WIDE_KEYS):
        t[key] = bool(getattr(spec, key))
    t["tail_steps"] = spec.tail_steps
    return t


def validate_instance(spec: MxTdmScheduledSpec, tuning: Optional[Dict]) -> str:
    """ "ok" if the tile and tuning make a comp_tdm_scheduled instance (the compile-time rules plus the traits)."""
    reason = spec.validate(check_shape=False)
    if reason != "ok":
        return reason
    t = normalize_tuning(tuning)
    if not 0 <= t["tail_steps"] < spec.k_steps:
        return "tail_steps"
    return "ok"


def trait_reason(spec: MxTdmScheduledSpec, tuning: Optional[Dict]) -> str:
    """ "ok" if the instance of a tuning has the shape traits spec's M x N x K problem needs, else
    the first it lacks, in the order of the pipeline's GetUnsupportedReasonCode (its last check,
    tail_num, is the TailNumber variant, which a tuning does not choose), then the kernel's
    wide_e (MxGemmKernel::GetUnsupportedReason). The pipeline checks the traits only on a problem
    its shape rules take: call it when spec.validate() is "ok"."""
    t = normalize_tuning(tuning)
    for trait in (*_EDGE_KEYS, "wide_a", "wide_b"):
        if getattr(spec, trait) and not t[trait]:
            return trait
    if spec.tail_steps != t["tail_steps"]:
        return "k_tail"
    if spec.wide_e and not t["wide_e"]:
        return "wide_e"
    return "ok"


def cpp_cluster_sequence(tuning: Optional[Dict]) -> str:
    """The ClusterTileGemmShape cluster of a tuning: (M tiles, N tiles, 1) = (y, x, 1)."""
    return _common.cpp_cluster_sequence(normalize_tuning(tuning)["cluster_dim"])


def cpp_policy_type(tuning: Optional[Dict]) -> str:
    """The MxGemmPipelineAgBgCrCompTDMScheduledPolicy<...> spelling of a tuning's other knobs.
    The defaulted parameters after InterleaveLdsRegions (LdsBuffers 2, GroupLdsReads false,
    RegisterScales false) are spelled up to the last one that is not its default, as C++ fills
    in the rest."""
    t = normalize_tuning(tuning)
    knobs = ("prefetch_lds_read", "split_b_lds_read", "interleave_lds_regions")
    args = [str(t["gl2_prefetch_distance"])]
    args += ["true" if t[k] else "false" for k in knobs]
    # (spelling, default spelling) of the defaulted parameters, in the policy's order.
    defaulted = [
        (str(t["lds_buffers"]), "2"),
        ("true" if t["group_lds_reads"] else "false", "false"),
        ("true" if t["register_scales"] else "false", "false"),
    ]
    while defaulted and defaulted[-1][0] == defaulted[-1][1]:
        defaulted.pop()
    args += [spelling for spelling, _ in defaulted]
    return f"ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<{', '.join(args)}>"


def cpp_kernel_traits(spec: MxTdmScheduledSpec, tuning: Optional[Dict]) -> str:
    """The MxTdmGemmTraits<...> spelling of a tuning's shape traits (wide_e is the epilogue's,
    cpp_epilogue_type)."""
    t = normalize_tuning(tuning)
    keys = (*_EDGE_KEYS, "wide_a", "wide_b")
    flags = ", ".join("true" if t[k] else "false" for k in keys)
    return f"ck_tile::MxTdmGemmTraits<{flags}, {t['tail_steps']}>"


def cpp_epilogue_type(
    spec: MxTdmScheduledSpec, tuning: Optional[Dict], pipeline: str = "P"
) -> str:
    """The MxTdmStoreEpilogue<...> spelling of a tuning on pipeline type `pipeline`: with wide_e
    its RebaseE is on."""
    if normalize_tuning(tuning)["wide_e"]:
        return f"ck_tile::MxTdmStoreEpilogue<{pipeline}, true>"
    return f"ck_tile::MxTdmStoreEpilogue<{pipeline}>"


__all__ = [
    "KERNEL_REASONS",
    "MxTdmScheduledSpec",
    "LdsLayout",
    "Operand",
    "Pad",
    "REASONS",
    "SHAPE_ALIASES",
    "SHAPE_DEFAULTS",
    "TUNING_DEFAULTS",
    "cpp_cluster_sequence",
    "cpp_epilogue_type",
    "cpp_kernel_traits",
    "cpp_policy_type",
    "expand_tuning_config",
    "instance_name_suffix",
    "is_default_tuning",
    "normalize_tuning",
    "schedule_tunings",
    "shape_tuning",
    "spec_from_tile",
    "trait_reason",
    "validate_instance",
]
