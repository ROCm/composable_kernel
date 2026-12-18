# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""comp_tdm_ring in Python: spec, validator, names, tuning.

The Python side of MxGemmPipelineAgBgCrCompTDMRingPolicy's compile-time rules (GetReason, in
include/ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_comp_tdm_ring_policy.hpp) and the
pipeline's shape rules (MxGemmPipelineAgBgCrCompTDMRing::GetUnsupportedReason, in
mx_gemm_pipeline_ag_bg_cr_comp_tdm_ring.hpp); the two must agree.

The ring runs FP6 A and B on 2x2 waves of 16x16x128 WMMAs, with tile_m and tile_n of 128 or 256
and tile_k 256, on the shared MxGemmTdmProblem and MxGemmKernel. Its tuning knobs
(TUNING_DEFAULTS) are the cluster and the policy's one template parameter, the GL2 prefetch
distance; its shape traits (SHAPE_DEFAULTS) are its MxTdmRingGemmTraits (MxTdmGemmTraits without
edge paths). tile_engine's ``pipeline_tuning_config.comp_tdm_ring`` section carries the knobs and
tail_steps, and fitting to each problem sets the wide traits (FITTED_KEYS); the dispatcher's config
carries both. The rest comes from the tile config and the data types.
"""

from __future__ import annotations

import importlib.util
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

ATOM_K = 128
#: The ring's K tile (the policy's kTileK).
TILE_K = 256
#: tile_m and tile_n of a ring instance (the policy's IsRingTileMN).
TILE_MN = (128, 256)
#: K values of a period of the ring (the policy's kPeriodK): the K of an instance without a K
#: tail is a multiple of it.
PERIOD_K = 2048
#: K values of an FP6 pack (the policy's kTailKMultiple): the K of a K tail instance is a
#: multiple of it.
FP6_PACK_K = 16
LDS_CAPACITY_BYTES = 327680
# The LDS layout (the policy's Layout): two 256-byte line slots per row, 16 bytes of pad after
# every group of a part's rows, 16 groups per part; per part a scale ring of 2 tiles of 8 K steps,
# 4 bytes per row and step, 16 bytes of pad after every 256.
PITCH_BYTES = 512
ROW_PAD_BYTES = 16
GROUPS = 16
SCALE_STEPS = 8
SCALE_SLOTS = 2
SCALE_BLOCK_BYTES = 256
SCALE_PAD_BYTES = 16
#: Workgroups of a cluster at most.
CLUSTER_MAX = 16
#: The largest GL2 prefetch distance of a tuning, in lines.
GL2_DISTANCE_MAX = 8

#: The A and B types the ring runs; "fp6" is pk_fp6x16_t.
MX_DTYPES = ("fp6",)
OUT_DTYPES = ("fp8e4m3", "fp16", "bf16")

#: The tuning knobs and their defaults: the cluster (x N tiles by y M tiles) and the policy's
#: Gl2PrefetchDistance.
TUNING_DEFAULTS: Dict[str, object] = {
    "cluster_dim": (4, 4, 1),
    "gl2_prefetch_distance": 4,
}

#: Shape-dependent code paths of an instance (the Problem's MxTdmRingGemmTraits, one key per
#: trait the ring takes, and the epilogue's RebaseE): tail_steps 1 runs any K that is a multiple
#: of 16, 0 only K a multiple of 2048; wide_a and wide_b take 64-bit offsets for A and B past 2^31
#: bytes, wide_e (MxTdmStoreEpilogue<P, RebaseE>) for E past 2^31 elements.
SHAPE_DEFAULTS: Dict[str, object] = {
    "tail_steps": 0,
    "wide_a": False,
    "wide_b": False,
    "wide_e": False,
}

#: Keys that set several shape traits at once; an alias next to one of its traits is an error.
SHAPE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "wide": ("wide_a", "wide_b", "wide_e"),
}

#: The keys fitting a tuning to a problem sets (shape_tuning): the wide traits and their alias. A
#: K tail kernel also runs K a multiple of the period, so tail_steps stays a tuning choice.
FITTED_KEYS: Tuple[str, ...] = (*SHAPE_ALIASES["wide"], "wide")

# The short reason codes, in the order of MxTdmRingReason (mx_tdm_ring_reason_code).
REASONS = (
    "ok",
    "dtype",
    "out_dtype",
    "tile",
    "wave_group",
    "mma",
    "traits",
    "scheduler",
    "lds_capacity",
    "gl2_distance",
    "cluster_dim",
    "cluster_size",
    "shape",
    "m_tile",
    "n_tile",
    "k_period",
    "k_multiple",
    "cluster_grid",
    "wide_a",
    "wide_b",
    "scale_span",
)

#: The kernel's reason codes (MxGemmKernel::GetUnsupportedReason), after the pipeline's: wide_e,
#: E past 2^31 elements on an epilogue that does not rebase E (kMxTdmWideEReasonCode).
KERNEL_REASONS = ("wide_e",)


@dataclass(frozen=True)
class RingLayout:
    """The LDS layout of a ring (the policy's Layout): of each pair, A's value, then B's."""

    group_rows: Tuple[int, int] = (0, 0)
    part_rows: Tuple[int, int] = (0, 0)
    group_bytes: Tuple[int, int] = (0, 0)
    part_bytes: Tuple[int, int] = (0, 0)
    scale_step_bytes: Tuple[int, int] = (0, 0)
    scale_tile_bytes: Tuple[int, int] = (0, 0)
    scale_ring_bytes: Tuple[int, int] = (0, 0)
    lds_bytes: int = 0


def make_layout(tile_m: int, tile_n: int) -> RingLayout:
    """The policy's MakeLayout<tile_m, tile_n>: a part is one wave's tile / 2 rows, 16 groups of
    tile / 32 rows; the scale rings of A's two parts and B's two, then A's two parts and B's
    two."""

    def side(tile: int) -> Tuple[int, ...]:
        group_rows = tile // 32
        group_bytes = group_rows * PITCH_BYTES + ROW_PAD_BYTES
        step = tile // 2 * 4
        step_bytes = step + step // SCALE_BLOCK_BYTES * SCALE_PAD_BYTES
        return (
            group_rows,
            tile // 2,
            group_bytes,
            GROUPS * group_bytes,
            step_bytes,
            SCALE_STEPS * step_bytes,
            SCALE_SLOTS * SCALE_STEPS * step_bytes,
        )

    names = (
        "group_rows",
        "part_rows",
        "group_bytes",
        "part_bytes",
        "scale_step_bytes",
        "scale_tile_bytes",
        "scale_ring_bytes",
    )
    pairs = dict(zip(names, zip(side(tile_m), side(tile_n))))
    lds_bytes = 2 * sum(pairs["scale_ring_bytes"]) + 2 * sum(pairs["part_bytes"])
    return RingLayout(**pairs, lds_bytes=lds_bytes)


@dataclass(frozen=True)
class MxTdmRingSpec:
    """One comp_tdm_ring kernel: problem, tile, tuning and shape traits."""

    M: int = 0
    N: int = 0
    K: int = 0
    out_dtype: str = "fp8e4m3"
    tile_m: int = 256
    tile_n: int = 256
    tile_k: int = TILE_K
    wave_group: Tuple[int, int, int] = (2, 2, 1)
    warp_tile: Tuple[int, int, int] = (16, 16, ATOM_K)
    cluster_dim: Tuple[int, int, int] = (4, 4, 1)
    gl2_prefetch_distance: int = 4
    tail_steps: int = 0
    wide_a: bool = False
    wide_b: bool = False
    wide_e: bool = False
    scheduler: str = "intrawave"
    a_dtype: str = "fp6"
    b_dtype: str = "fp6"

    @property
    def has_tail(self) -> bool:
        """Whether the instance runs a K tail (the traits' kHasTail)."""
        return self.tail_steps != 0

    def layout(self) -> RingLayout:
        return make_layout(self.tile_m, self.tile_n)

    # Validation.
    def instance_reason(self) -> str:
        """ "ok" if the instance builds, else the code of the first rule of the policy's
        GetReason it breaks (the spec's EdgeM and EdgeN are always off)."""
        if self.a_dtype not in MX_DTYPES or self.b_dtype not in MX_DTYPES:
            return "dtype"
        if self.out_dtype not in OUT_DTYPES:
            return "out_dtype"
        if (
            self.tile_m not in TILE_MN
            or self.tile_n not in TILE_MN
            or self.tile_k != TILE_K
        ):
            return "tile"
        if tuple(self.wave_group) != (2, 2, 1):
            return "wave_group"
        if tuple(self.warp_tile) != (16, 16, ATOM_K):
            return "mma"
        if not 0 <= self.tail_steps <= 1:
            return "traits"
        if self.scheduler != "intrawave":
            return "scheduler"
        if self.layout().lds_bytes > LDS_CAPACITY_BYTES:
            return "lds_capacity"
        if not 0 <= self.gl2_prefetch_distance <= GL2_DISTANCE_MAX:
            return "gl2_distance"
        cx, cy, cz = self.cluster_dim
        if cx < 1 or cy < 1 or cz < 1:
            return "cluster_dim"
        if cz != 1 or cx * cy > CLUSTER_MAX:
            return "cluster_size"
        return "ok"

    def shape_reason(self) -> str:
        """ "ok" if the instance runs the M x N x K problem, else the code of the first rule of
        the pipeline's GetUnsupportedReason it breaks, then of the kernel's (wide_e): the byte
        offsets of A and B are 32-bit unless the traits widen them, and E's element offsets
        unless the epilogue rebases E; the scales' byte offsets always are."""
        M, N, K = self.M, self.N, self.K
        if M <= 0 or N <= 0 or K <= 0:
            return "shape"
        if M % self.tile_m:
            return "m_tile"
        if N % self.tile_n:
            return "n_tile"
        if self.has_tail and K % FP6_PACK_K:
            return "k_multiple"
        if not self.has_tail and K % PERIOD_K:
            return "k_period"
        if not _common.cluster_divides_grid(
            M, N, self.tile_m, self.tile_n, self.cluster_dim
        ):
            return "cluster_grid"
        need = _common.spans(M, N, K, self.tile_m, self.tile_n, 6)
        if not self.wide_a and need.wide_a():
            return "wide_a"
        if not self.wide_b and need.wide_b():
            return "wide_b"
        if need.scale_span():
            return "scale_span"
        if not self.wide_e and need.wide_e():
            return "wide_e"
        return "ok"

    def validate(self, check_shape: bool = True) -> str:
        """ "ok" if the spec builds (and runs its problem), else the code of the first rule
        broken: GetReason, then GetUnsupportedReason.

        check_shape: check the rules that need M, N and K (off for a tile-only instance).
        """
        reason = self.instance_reason()
        if reason != "ok" or not check_shape:
            return reason
        return self.shape_reason()

    # Names.
    def tuning_name(self) -> str:
        """The cluster, then pf<N> for a GL2 prefetch distance other than 4 (the policy's
        GetTuningName)."""
        cx, cy, _ = self.cluster_dim
        name = f"_c{cx}x{cy}"
        if self.gl2_prefetch_distance != 4:
            name += f"_pf{self.gl2_prefetch_distance}"
        return name


# tile_engine / dispatcher configs.


def normalize_tuning(tuning: Optional[Dict]) -> Dict[str, object]:
    """A complete tuning dict: the defaults for missing keys; unknown keys are an error. An alias
    (SHAPE_ALIASES: wide) sets every trait it stands for, and is an error next to one of them."""
    tuning = dict(tuning or {})
    unknown = (
        set(tuning) - set(TUNING_DEFAULTS) - set(SHAPE_DEFAULTS) - set(SHAPE_ALIASES)
    )
    if unknown:
        raise ValueError(f"unknown comp_tdm_ring tuning keys: {sorted(unknown)}")
    out = dict(TUNING_DEFAULTS)
    out.update(SHAPE_DEFAULTS)
    out.update(_common.spread_aliases("comp_tdm_ring", tuning, SHAPE_ALIASES))
    out["cluster_dim"] = _common.cluster_dim("comp_tdm_ring", out["cluster_dim"])
    for key in ("gl2_prefetch_distance", "tail_steps"):
        out[key] = _common.integer("comp_tdm_ring", key, out[key])
    if out["tail_steps"] < 0:
        raise ValueError(
            f"comp_tdm_ring tail_steps must not be negative: {out['tail_steps']}"
        )
    for trait in SHAPE_ALIASES["wide"]:
        out[trait] = bool(out[trait])
    return out


def is_default_tuning(tuning: Optional[Dict]) -> bool:
    return normalize_tuning(tuning) == normalize_tuning({})


def expand_tuning_config(tuning_config: Optional[Dict]) -> List[Dict[str, object]]:
    """The product of a sweep's ``pipeline_tuning_config.comp_tdm_ring`` section
    ({"key": {"values": [...]}}), normalized."""
    return _common.expand_tuning_config(
        tuning_config, normalize_tuning, label="comp_tdm_ring tuning "
    )


#: tile_engine / dispatcher output datatype names to the spec's.
TE_OUT_DTYPES = {"fp8": "fp8e4m3", "fp16": "fp16", "bf16": "bf16"}


def spec_from_tile(
    tile_config: Dict,
    tuning: Optional[Dict],
    a_dtype: str = "fp6",
    b_dtype: Optional[str] = None,
    out_dtype: str = "fp8e4m3",
    M: int = 0,
    N: int = 0,
    K: int = 0,
    scheduler: str = "intrawave",
) -> MxTdmRingSpec:
    """The spec of a tile_engine tile config with a tuning (M, N, K 0: the instance alone)."""
    t = normalize_tuning(tuning)
    return MxTdmRingSpec(
        M=M,
        N=N,
        K=K,
        out_dtype=out_dtype,
        tile_m=tile_config["tile_m"],
        tile_n=tile_config["tile_n"],
        tile_k=tile_config["tile_k"],
        wave_group=(
            tile_config["warp_m"],
            tile_config["warp_n"],
            tile_config.get("warp_k", 1),
        ),
        warp_tile=(
            tile_config.get("warp_tile_m", 16),
            tile_config.get("warp_tile_n", 16),
            tile_config.get("warp_tile_k", ATOM_K),
        ),
        cluster_dim=t["cluster_dim"],
        gl2_prefetch_distance=t["gl2_prefetch_distance"],
        tail_steps=t["tail_steps"],
        wide_a=t["wide_a"],
        wide_b=t["wide_b"],
        wide_e=t["wide_e"],
        scheduler=scheduler,
        a_dtype=a_dtype,
        b_dtype=b_dtype or a_dtype,
    )


def instance_name_suffix(spec: MxTdmRingSpec, tuning: Optional[Dict] = None) -> str:
    """What a comp_tdm_ring instance adds to the tile_engine kernel name: the tuning suffix, then
    the shape traits that are not the defaults (_tail for a K tail; _wide for all three operands,
    else _wide and the letters of those that are, _widea, ...). The traits come from the spec;
    tuning is taken for the call shape of mx_tdm_scheduled.instance_name_suffix."""
    suffix = spec.tuning_name()
    if spec.has_tail:
        suffix += "_tail"
    flags = {"wide_a": spec.wide_a, "wide_b": spec.wide_b, "wide_e": spec.wide_e}
    wide = "".join(name[-1] for name in SHAPE_ALIASES["wide"] if flags[name])
    if wide:
        suffix += "_wide" if len(wide) == len(SHAPE_ALIASES["wide"]) else f"_wide{wide}"
    return suffix


def shape_tuning(spec: MxTdmRingSpec, tuning: Optional[Dict]) -> Dict[str, object]:
    """The tuning that runs spec's M x N x K problem: the tuning's knobs and tail_steps with
    exactly the wide traits the problem needs (MxTdmRingSelectTraits). Whether the instance runs
    the problem at all is spec.validate()'s (k_period without a K tail, cluster_grid, ...)."""
    t = normalize_tuning(tuning)
    need = _common.spans(spec.M, spec.N, spec.K, spec.tile_m, spec.tile_n, 6)
    t.update({trait: getattr(need, trait)() for trait in SHAPE_ALIASES["wide"]})
    return t


def validate_instance(spec: MxTdmRingSpec, tuning: Optional[Dict] = None) -> str:
    """ "ok" if the tile, types, tuning and traits make a comp_tdm_ring instance."""
    return spec.validate(check_shape=False)


def cpp_cluster_sequence(tuning: Optional[Dict]) -> str:
    """The ClusterTileGemmShape cluster of a tuning: (M tiles, N tiles, 1) = (y, x, 1)."""
    return _common.cpp_cluster_sequence(normalize_tuning(tuning)["cluster_dim"])


def cpp_policy_type(tuning: Optional[Dict]) -> str:
    """The MxGemmPipelineAgBgCrCompTDMRingPolicy<...> spelling of a tuning."""
    t = normalize_tuning(tuning)
    return (
        f"ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<{t['gl2_prefetch_distance']}>"
    )


def cpp_kernel_traits(spec: MxTdmRingSpec, tuning: Optional[Dict] = None) -> str:
    """The MxTdmRingGemmTraits<WideA, WideB, KTail> spelling of a spec's shape traits (wide_e is
    the epilogue's, cpp_epilogue_type)."""
    if spec.tail_steps not in (0, 1):
        raise ValueError(
            f"comp_tdm_ring tail_steps is 0 or 1 (a K tail flag), got {spec.tail_steps}"
        )
    flags = ", ".join(
        "true" if flag else "false"
        for flag in (spec.wide_a, spec.wide_b, spec.has_tail)
    )
    return f"ck_tile::MxTdmRingGemmTraits<{flags}>"


def cpp_epilogue_type(
    spec: MxTdmRingSpec, tuning: Optional[Dict] = None, pipeline: str = "P"
) -> str:
    """The MxTdmStoreEpilogue<...> spelling of a spec on pipeline type `pipeline`: with wide_e its
    RebaseE is on. tuning is taken for the call shape of mx_tdm_scheduled.cpp_epilogue_type."""
    if spec.wide_e:
        return f"ck_tile::MxTdmStoreEpilogue<{pipeline}, true>"
    return f"ck_tile::MxTdmStoreEpilogue<{pipeline}>"


__all__ = [
    "FITTED_KEYS",
    "KERNEL_REASONS",
    "MxTdmRingSpec",
    "REASONS",
    "RingLayout",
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
    "make_layout",
    "normalize_tuning",
    "shape_tuning",
    "spec_from_tile",
    "validate_instance",
]
