#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
MX-GEMM dispatcher utilities (TileEngine -> Dispatcher bridge).

Three-layer Python bridge for the dispatcher's microscaling-GEMM path
(fp4/fp8 A.B with per-32-K e8m0 block scales, gfx950 and gfx1250; fp6 on the
gfx1250 TDM pipelines comp_tdm, comp_tdm_v2, comp_tdm_scheduled and comp_tdm_ring):

  MxGemmKernelConfig       -- describes one kernel; .name is byte-exact with the
                              codegen KERNEL_NAME (obtained by shelling the codegen
                              CLI with --list-name so utils and codegen never drift)
  MxGemmDispatcherLib      -- thin ctypes wrapper around a compiled .so
  GpuMxGemmRunner          -- high-level runner: generates quantized inputs, calls the
                              kernel, and provides a numpy microscaled reference

Build helper (self-contained):
  setup_multiple_mx_gemm_dispatchers(configs, ...) : codegen -> hipcc -> .so paths
  expand_mx_sweep(config_json, arch, dtype)        : TE sweep JSON -> [MxGemmKernelConfig]

Data types (verified against ck_tile headers / example/ck_tile/42_mx_gemm):
  fp8 : ck_tile::fp8_t  == float8_e4m3_t (OCP e4m3, bias 7, on gfx950/gfx1250)
  fp4 : ck_tile::pk_fp4_t == pk_float4_e2m1_t (two e2m1 values packed per byte;
        low nibble = even-K element, high nibble = odd-K element)
  fp6 : ck_tile::pk_fp6x16_t (sixteen e2m3 values in 12 bytes; value k of a row at
        bits 6k..6k+5 of its bytes, least significant first); K a multiple of 16
  K   : a whole number of A and B storage elements (k_multiple: any K for fp8, even for
        fp4, a multiple of 16 for fp6), the last e8m0 scale covering the K % 32 values
        left. TDM V1/V2 run every such K; comp_tdm_scheduled the K its shape traits allow
        (fp6 a multiple of 16, fp4/fp8 a multiple of 32 and at least the tile K, with the
        instance's K tail); comp_tdm_ring (fp6 only) a multiple of 2048, or of 16 with a K
        tail; the other pipelines K a multiple of the tile K (and of 128 on gfx1250). A
        kernel that does not run a K returns unsupported (rc -2).
        MxGemmProblem.run_k pads K with zero A and B values (storage_k, or the
        library's run_k: the smallest K the kernel runs); C stays the K product.
  C   : ck_tile::fp16_t by default; c_datatype bf16 (ck_tile::bf16_t) or fp8 (OCP e4m3,
        saturating at 448) for the pipelines that write them (every C type for
        comp_tdm_scheduled and comp_tdm_ring, bf16 from fp6 for TDM V1/V2)
  scale: ck_tile::e8m0_t (biased exponent, byte e decodes to 2^(e-127); 127 == 1.0)
"""

from dispatcher_common import (
    arch_feature_defines,
    normalize_arch,
    unified_framework_flags,
)
import concurrent.futures
import ctypes
import functools
import hashlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

_CODEGEN_SCRIPT = (
    Path(__file__).parent.parent / "codegen" / "unified_mx_gemm_codegen.py"
)
_CTYPES_LIB_SRC = (
    Path(__file__).parent.parent / "bindings" / "ctypes" / "mx_gemm_ctypes_lib.cpp"
)
# ck root == the composablekernel dir (three levels up from dispatcher/python).
_CK_ROOT = Path(__file__).parent.parent.parent
_HIPCC = os.environ.get("CK_TILE_HIPCC", "/opt/rocm/bin/hipcc")


@functools.lru_cache(maxsize=1)
def _mx_codegen():
    """Use the same architecture and tile validation as kernel generation."""
    spec = importlib.util.spec_from_file_location("mx_bridge_codegen", _CODEGEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def _mx_pipeline_extensions():
    """tile_engine's mx_pipeline_extensions module (the codegen's)."""
    return _mx_codegen().load_mx_pipeline_extensions()


def mx_pipeline_extension(pipeline: Optional[str]):
    """The MxPipelineExtension of a pipeline (its tuning, rules, name suffix, flags and
    problem fitting), or None if the shared configs describe it."""
    return _mx_pipeline_extensions().extension(pipeline)


@functools.lru_cache(maxsize=None)
def _default_epilogue(pipeline: str) -> str:
    """The codegen's mx_default_epilogue (gemm_validation_utils)."""
    return _mx_codegen().mx_default_epilogue(pipeline)


def _get_arch() -> str:
    """Detect GPU arch via rocminfo and validate; raise on failure. Never defaults."""
    import subprocess

    arch = ""
    try:
        out = subprocess.check_output(
            ["rocminfo"], text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            if "Name:" in line and "gfx" in line:
                arch = line.split()[-1].strip()
                break
    except Exception:
        arch = ""
    if not arch:
        raise RuntimeError(
            "Could not detect GPU architecture from rocminfo; refusing to default. Pass gfx_arch explicitly."
        )
    arch = normalize_arch(arch)
    _supported = ("gfx950", "gfx1250")
    if arch not in _supported:
        raise ValueError(
            f"mx_gemm supports {list(_supported)}; detected {arch!r} is not supported"
        )
    return arch


# MX GEMM scales every 32 K-elements with one e8m0 byte.
SCALE_BLOCK = 32
# K values in an fp6 pack (12 bytes): fp6 K is a multiple of this.
FP6_PACK_K = 16
# K values in an A/B storage element: one fp8 byte, two fp4 values a byte, an fp6 pack.
_K_PER_STORAGE_ELEMENT = {"fp8": 1, "fp4": 2, "fp6": FP6_PACK_K}


def k_multiple(dtype: str) -> int:
    """The multiple K must be for an A/B type: whole storage elements (1 for fp8, 2 for fp4,
    16 for fp6). Which of those K a kernel runs, the kernel decides (rc -2 when it does not)."""
    return _K_PER_STORAGE_ELEMENT[dtype]


def storage_k(K: int, dtype: str) -> int:
    """K rounded up to whole A/B storage elements: the K a problem of the type is padded to."""
    m = k_multiple(dtype)
    return -(-K // m) * m


# Bits of one A/B value: value k of a packed row sits at bits k * bits .. (k + 1) * bits - 1 of
# the row's bytes, least significant first.
_BITS_PER_VALUE = {"fp8": 8, "fp4": 4, "fp6": 6}


def pad_rows_k(rows: np.ndarray, dtype: str, from_k: int, to_k: int) -> np.ndarray:
    """Packed A or B rows of from_k values each, extended with zero values to to_k values (both a
    whole number of storage elements, as storage_k gives)."""
    extra = (to_k - from_k) * _BITS_PER_VALUE[dtype] // 8
    return np.pad(rows, ((0, 0), (0, extra))) if extra else rows


def pad_scales_k(scales: np.ndarray, from_k: int, to_k: int) -> np.ndarray:
    """E8M0 scale rows for from_k values, extended to ceil(to_k / 32) columns with 1.0 (127): the
    scales of zero values, which only need to be finite."""
    extra = -(-to_k // SCALE_BLOCK) - -(-from_k // SCALE_BLOCK)
    return (
        np.pad(scales, ((0, 0), (0, extra)), constant_values=E8M0_ONE)
        if extra
        else scales
    )


def zero_past_k(rows: np.ndarray, dtype: str, K: int) -> np.ndarray:
    """Packed A or B rows ([rows, bytes] uint8) with every value at k >= K set to code 0 (+0 in
    E4M3, E2M1 and E2M3), in place: the zero padding of a K padded for a kernel. Returns rows."""
    byte, bit = divmod(_BITS_PER_VALUE[dtype] * K, 8)
    if byte < rows.shape[1]:
        if bit:
            rows[:, byte] &= (1 << bit) - 1
            byte += 1
        rows[:, byte:] = 0
    return rows


# e8m0 byte for scale == 1.0 (2^(127-127)).
E8M0_ONE = 127

#: The C types (MxGemmKernelConfig.c_datatype; fp16 is the default).
C_DTYPES = ("fp16", "bf16", "fp8")
#: The numpy buffer the kernel writes C into: bf16 and fp8 as their raw bits.
_C_BUFFER_DTYPES = {"fp16": np.float16, "bf16": np.uint16, "fp8": np.uint8}
#: --verify's default tolerance (max|out - ref| / max|ref|) for a C type whose rounding step
#: exceeds the sweep's default: one e4m3 step at the largest magnitude for fp8.
C_DTYPE_VERIFY_TOL = {"fp8": 0.125}

# =============================================================================
# fp4 (e2m1) exact value grid, byte codes match pk_fp4 e2m1_to_fp32_table.
# index -> value ;  index is the 4-bit e2m1 code.
# =============================================================================
_FP4_E2M1_VALUES = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)
# value -> 4-bit code (skip -0.0; +0.0 code 0 covers zero).
_FP4_VALUE_TO_CODE = {
    0.0: 0,
    0.5: 1,
    1.0: 2,
    1.5: 3,
    2.0: 4,
    3.0: 5,
    4.0: 6,
    6.0: 7,
    -0.5: 9,
    -1.0: 10,
    -1.5: 11,
    -2.0: 12,
    -3.0: 13,
    -4.0: 14,
    -6.0: 15,
}

# =============================================================================
# fp6 (e2m3) values by 6-bit code (pk_fp6x16_t::fp6_e2m3_to_float): bit 5 the sign,
# bits 4-3 the exponent (bias 1), bits 2-0 the mantissa; exponent 0 is m / 8.
# =============================================================================
_FP6_E2M3_VALUES = np.array(
    [
        (-1.0 if code & 0x20 else 1.0)
        * (
            ((code & 0x7) / 8.0)
            if not (code >> 3) & 0x3
            else (1.0 + (code & 0x7) / 8.0) * 2.0 ** (((code >> 3) & 0x3) - 1)
        )
        for code in range(64)
    ],
    dtype=np.float32,
)
# value -> 6-bit code (skip -0.0, code 32; +0.0 code 0 covers zero).
_FP6_VALUE_TO_CODE = {
    float(v): code for code, v in enumerate(_FP6_E2M3_VALUES) if code != 0x20
}

# =============================================================================
# fp8 (e4m3, OCP) raw-byte codec for the exact grid we test on.
#
# PRECONDITION (hard): the byte codes below are OCP e4m3 (bias 7). They are ONLY
# a valid reference for a kernel compiled with CK_TILE_USE_OCP_FP8 == 1. This is
# the gfx950 default (see include/ck_tile/core/config.hpp: OCP is selected for
# __gfx950__ / __gfx12__ and the bridge compiles the lib with
# CK_TILE_USE_OCP_FP8=1 for both host and device compilation). On any arch where CK
# defaults to (or is built for) FNUZ e4m3 (bias 8), the DEVICE bytes for the same
# float value differ, so this numpy reference would SILENTLY disagree with the
# kernel. Callers that target a non-OCP arch must not use this codec.
#
# The grid values are exactly representable in BOTH OCP and FNUZ, but their
# RAW BYTES are not the same between the two formats, which is why the codec is
# OCP-specific. Bytes verified against pk_fp4 e2m1_to_fp8_table (OCP branch) +
# hand-derived grid entries (sign|exp4|mant3, bias 7).
# =============================================================================
_FP8_OCP_VALUE_TO_BYTE = {
    0.0: 0x00,
    0.5: 0x30,
    1.0: 0x38,
    1.5: 0x3C,
    2.0: 0x40,
    2.5: 0x42,
    3.0: 0x44,
    4.0: 0x48,
    6.0: 0x4C,
    -0.5: 0xB0,
    -1.0: 0xB8,
    -1.5: 0xBC,
    -2.0: 0xC0,
    -2.5: 0xC2,
    -3.0: 0xC4,
    -4.0: 0xC8,
    -6.0: 0xCC,
}
_FP8_OCP_BYTE_TO_VALUE = {b: v for v, b in _FP8_OCP_VALUE_TO_BYTE.items()}
# 256-entry byte -> value LUT for vectorized dequantize_fp8. Untested bytes stay
# NaN (they cannot come from quantize_fp8, so a NaN result flags a foreign byte).
_FP8_OCP_BYTE_LUT = np.full(256, np.nan, dtype=np.float32)
for _b, _v in _FP8_OCP_BYTE_TO_VALUE.items():
    _FP8_OCP_BYTE_LUT[_b] = np.float32(_v)


def fp8_ocp_is_default_for_arch(arch: str) -> bool:
    """True iff CK_TILE_USE_OCP_FP8 defaults to 1 for `arch`.

    Mirrors include/ck_tile/core/config.hpp: OCP e4m3 is the device default only
    for gfx950 and gfx12; every other arch defaults to FNUZ e4m3. The bridge
    compiles with CK_TILE_USE_OCP_FP8=1 for both supported architectures. Use this to guard the fp8
    numpy reference (see assert_fp8_ocp_supported / quantize_fp8).
    """
    a = (arch or "").lower()
    return a.startswith("gfx950") or a.startswith("gfx12")


def assert_fp8_ocp_supported(arch: Optional[str] = None) -> None:
    """Fail loudly if the fp8 OCP codec would silently disagree with the device.

    The fp8 quantize/dequantize helpers emit/decode OCP e4m3 bytes; that is only
    correct when the kernel is compiled with CK_TILE_USE_OCP_FP8 == 1 (see the
    codec precondition above). Raise instead of producing bytes that mismatch a
    FNUZ-built kernel.
    """
    arch = arch or _get_arch()
    if not fp8_ocp_is_default_for_arch(arch):
        raise ValueError(
            f"fp8 mx_gemm reference is OCP e4m3 only, but arch '{arch}' defaults to "
            "FNUZ e4m3. The MX bridge requires OCP fp8 (gfx950/gfx12)."
        )


def e8m0_to_float(byte) -> np.ndarray:
    """Decode e8m0 bytes to float: 2^(e-127); e==255 is NaN."""
    b = np.asarray(byte, dtype=np.int32)
    out = np.exp2((b - 127).astype(np.float32))
    out = np.where(b == 255, np.nan, out)
    return out.astype(np.float32)


def float_to_e8m0(scale) -> np.ndarray:
    """Encode a strictly-positive power-of-two float scale to an e8m0 byte.

    The e8m0 format only encodes 2^(e-127) for e in [0, 254] (255 == NaN), so
    the contract is a positive, finite input. A non-positive or non-finite value
    is a caller bug (e.g. a zeroed/garbage scale); fail loudly rather than
    silently substituting 1.0, which would emit a wrong scale byte.
    """
    s = np.asarray(scale, dtype=np.float32)
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError(
            "float_to_e8m0 requires strictly positive, finite scales "
            "(power-of-two); got a non-positive or non-finite value"
        )
    e = np.rint(np.log2(s)).astype(np.int32) + 127
    e = np.clip(e, 0, 254).astype(np.uint8)
    return e


# =============================================================================
# Config
# =============================================================================


@dataclass
class MxGemmKernelConfig:
    datatype: str = "fp8"  # fp8 | fp4 | fp6 (fp6: the gfx1250 TDM pipelines)
    c_datatype: Optional[str] = None  # None (fp16) | fp16 | bf16 | fp8
    layout: str = "rcr"  # a/b/c ; only rcr supported by mx_gemm
    gpu_target: Optional[str] = None
    pipeline: Optional[str] = None
    epilogue: Optional[str] = None
    scheduler: str = "intrawave"
    pad_m: bool = False
    pad_n: bool = False
    pad_k: bool = False
    persistent: bool = False

    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 128
    warp_m: int = 2
    warp_n: int = 2
    warp_k: int = 1
    warp_tile_m: int = 16
    warp_tile_n: int = 16
    warp_tile_k: int = 128

    k_block_per_cu: int = 1

    # The tuning of a pipeline with an extension (mx_pipeline_extension(pipeline).tuning_keys;
    # missing keys take the defaults). Other pipelines take none.
    tuning: Optional[Dict[str, Any]] = None

    # cached name so we do not re-shell the codegen repeatedly.
    _name_cache: Optional[str] = field(default=None, repr=False, compare=False)

    def to_codegen_config(self) -> dict:
        arch = normalize_arch(self.gpu_target or _get_arch())
        pipeline = self.pipeline or ("comp_tdm" if arch == "gfx1250" else "comp_async")
        epilogue = self.epilogue or _default_epilogue(pipeline)
        # Normalized here: the codegen picks only the keys it knows, so a misspelled key
        # would otherwise build the default tuning under the requested name.
        tuning = {}
        if self.tuning:
            extension = mx_pipeline_extension(pipeline)
            if extension is None:
                raise ValueError(f"{pipeline} takes no tuning")
            tuning = {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in extension.normalize_tuning(self.tuning).items()
            }
        return {
            **tuning,
            **({"c_datatype": self.c_datatype} if self.c_datatype else {}),
            "datatype": self.datatype,
            "layout": self.layout,
            "gpu_target": arch,
            "pipeline": pipeline,
            "epilogue": epilogue,
            "scheduler": self.scheduler,
            "pad_m": self.pad_m,
            "pad_n": self.pad_n,
            "pad_k": self.pad_k,
            "persistent": self.persistent,
            "tile_config": {
                "tile_m": self.tile_m,
                "tile_n": self.tile_n,
                "tile_k": self.tile_k,
                "warp_m": self.warp_m,
                "warp_n": self.warp_n,
                "warp_k": self.warp_k,
                "warp_tile_m": self.warp_tile_m,
                "warp_tile_n": self.warp_tile_n,
                "warp_tile_k": self.warp_tile_k,
            },
            "k_block_per_cu": self.k_block_per_cu,
        }

    @property
    def name(self) -> str:
        """Byte-exact kernel name from the codegen CLI (--list-name).

        The codegen owns the canonical name format; we never reconstruct it here
        to avoid drift. Falls back to a locally computed name if the codegen script
        is absent, fails or times out (so utils stays import/unit testable before the
        codegen component lands).
        """
        if self._name_cache is not None:
            return self._name_cache
        if _CODEGEN_SCRIPT.exists():
            try:
                r = subprocess.run(
                    [
                        sys.executable,
                        str(_CODEGEN_SCRIPT),
                        "--output-dir",
                        tempfile.gettempdir(),
                        "--config-json",
                        json.dumps(self.to_codegen_config()),
                        "--list-name",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if r.returncode == 0 and r.stdout.strip():
                    self._name_cache = r.stdout.strip().splitlines()[-1].strip()
                    return self._name_cache
                log.warning(
                    "codegen --list-name failed for %s:\n%s",
                    self._fallback_name(),
                    r.stderr[-800:],
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("codegen --list-name error: %s", exc)
        self._name_cache = self._fallback_name()
        return self._name_cache

    def _fallback_name(self) -> str:
        """Local reconstruction mirroring the documented codegen name format.

        Format (per contract):
          mx_gemm_{dtype}_{layout}_comp_async_cshuffle_intrawave_
          {PadM}_{PadN}_{PadK}[_{Persistent}]_
          {tileM}x{tileN}x{tileK}_{warpM}x{warpN}x{warpK}_{wtM}x{wtN}x{wtK}
          [a pipeline with an extension: its tuning suffix]
        Used when the codegen script is absent, fails or times out. The name keys the
        .so cache and the dedup, so different tunings must never share one.
        """
        arch = normalize_arch(self.gpu_target)
        pipeline = self.pipeline or ("comp_tdm" if arch == "gfx1250" else "comp_async")
        parts = [
            "mx_gemm",
            self.datatype,
            self.layout,
            pipeline,
            self.epilogue
            or (
                "tdm"
                if pipeline
                in ("comp_tdm", "comp_tdm_v2", "comp_tdm_scheduled", "comp_tdm_ring")
                else "cshuffle"
            ),
            self.scheduler,
            str(self.pad_m),
            str(self.pad_n),
            str(self.pad_k),
        ]
        if self.persistent:
            parts.append(str(self.persistent))
        parts.append(f"{self.tile_m}x{self.tile_n}x{self.tile_k}")
        parts.append(f"{self.warp_m}x{self.warp_n}x{self.warp_k}")
        parts.append(f"{self.warp_tile_m}x{self.warp_tile_n}x{self.warp_tile_k}")
        name = "_".join(parts)
        if self.c_datatype and self.c_datatype != "fp16":
            name += f"_c{self.c_datatype}"
        try:
            extension = mx_pipeline_extension(pipeline)
        except Exception:  # noqa: BLE001  (the codegen, which loads the extensions, is absent)
            extension = None
        if extension is not None or self.tuning:
            name += self._fallback_tuning_suffix(extension)
        return name

    def _fallback_tuning_suffix(self, extension) -> str:
        """The codegen's tuning suffix of the pipeline's extension, else (no extension loaded,
        or its suffix fails) a hash of the tuning."""
        if extension is not None:
            try:
                return extension.name_suffix(
                    self._tile_config(),
                    self.tuning,
                    self.datatype,
                    self.datatype,
                    self.c_datatype or "fp16",
                )
            except Exception:  # noqa: BLE001
                pass
        key = json.dumps(self.tuning or {}, sort_keys=True, default=list)
        return "_t" + hashlib.sha1(key.encode()).hexdigest()[:8]

    def is_valid(self) -> bool:
        # Unbound configs can be checked without detecting or selecting a device.
        # Generation still requires an explicit or detected architecture.
        arches = (self.gpu_target,) if self.gpu_target else ("gfx950", "gfx1250")
        for arch in arches:
            try:
                _mx_codegen()._validate(
                    replace(self, gpu_target=arch).to_codegen_config()
                )
                return True
            except (ValueError, TypeError):
                continue
        return False

    def _tile_config(self) -> Dict[str, int]:
        return {
            k: getattr(self, k)
            for k in (
                "tile_m",
                "tile_n",
                "tile_k",
                "warp_m",
                "warp_n",
                "warp_k",
                "warp_tile_m",
                "warp_tile_n",
                "warp_tile_k",
            )
        }


# =============================================================================
# Problem / result
# =============================================================================


@dataclass
class MxGemmProblem:
    M: int
    N: int
    K: int
    k_batch: int = 1

    # The multiple the K the kernel runs must be: whole scale groups by default, which every
    # pipeline runs at whole tiles; k_multiple(dtype) for any K the A/B type stores (TDM V1/V2 K
    # tails, fp6).
    k_multiple: int = SCALE_BLOCK
    # The K the kernel runs (None: K). A larger one pads K with zero A and B values, which leaves
    # C the M x N x K product: storage_k for a K the type cannot store, a library's run_k for a K
    # the kernel does not run.
    run_k: Optional[int] = None

    def __post_init__(self):
        if self.run_k is None:
            self.run_k = self.K
        if self.K <= 0 or self.run_k < self.K:
            raise ValueError(
                f"MX GEMM requires 0 < K <= run_k, got K={self.K}, run_k={self.run_k}"
            )
        if self.run_k % self.k_multiple != 0:
            k = "K" if self.run_k == self.K else "run_k"
            raise ValueError(
                f"MX GEMM requires {k} % {self.k_multiple} == 0, got {k}={self.run_k}"
            )

    @property
    def scale_k(self) -> int:
        """E8M0 scales per row of the M x N x K product: ceil(K / 32)."""
        return -(-self.K // SCALE_BLOCK)

    @property
    def run_scale_k(self) -> int:
        """E8M0 scales per row the kernel reads: ceil(run_k / 32)."""
        return -(-self.run_k // SCALE_BLOCK)

    @property
    def flops(self) -> int:
        """The M x N x K product's: padding K adds no flops a caller asked for."""
        return 2 * self.M * self.N * self.K


@dataclass
class MxGemmResult:
    C: object
    time_ms: float
    kernel_name: str


# =============================================================================
# ctypes wrapper
# =============================================================================


class MxGemmDispatcherLib:
    def __init__(
        self, so_path: Path, dtype: Optional[str] = None, arch: Optional[str] = None
    ):
        self.so_path = Path(so_path)
        if not self.so_path.exists():
            raise FileNotFoundError(f"mx_gemm .so not found: {self.so_path}")
        self._lib = ctypes.CDLL(str(self.so_path))
        self._dtype = dtype
        self._arch = arch
        self._setup()
        # Contract exposes both dispatcher_initialize() and dispatcher_init().
        init = getattr(self._lib, "dispatcher_initialize", None)
        if init is None:
            init = self._lib.dispatcher_init
        if init() != 0:
            raise RuntimeError("dispatcher_initialize failed")

    def _setup(self):
        lib = self._lib
        for fn in ("dispatcher_initialize", "dispatcher_init"):
            f = getattr(lib, fn, None)
            if f is not None:
                f.restype = ctypes.c_int
        lib.dispatcher_get_kernel_name.restype = ctypes.c_char_p
        if hasattr(lib, "dispatcher_get_kernel_count"):
            lib.dispatcher_get_kernel_count.restype = ctypes.c_int
        lib.dispatcher_cleanup.restype = None
        # Libraries built before dispatcher_mx_run_k lack it (run_k then raises).
        run_k = getattr(lib, "dispatcher_mx_run_k", None)
        if run_k is not None:
            run_k.restype = ctypes.c_int
            run_k.argtypes = [ctypes.c_int] * 3
        lib.dispatcher_run_mx_gemm.restype = ctypes.c_int
        lib.dispatcher_run_mx_gemm.argtypes = [
            ctypes.c_void_p,  # A
            ctypes.c_void_p,  # B
            ctypes.c_void_p,  # C
            ctypes.POINTER(ctypes.c_uint8),  # scale_a
            ctypes.POINTER(ctypes.c_uint8),  # scale_b
            ctypes.c_int,  # M
            ctypes.c_int,  # N
            ctypes.c_int,  # K
            ctypes.c_int,  # k_batch
            ctypes.POINTER(ctypes.c_float),  # time_ms
        ]

    def kernel_name(self) -> str:
        raw = self._lib.dispatcher_get_kernel_name()
        return raw.decode() if raw else ""

    def run_k(self, M: int, N: int, K: int) -> int:
        """The smallest K' >= K the kernel runs for an M x N x K' problem (dispatcher_mx_run_k),
        or -2 if padding K cannot make it run the problem."""
        run_k = getattr(self._lib, "dispatcher_mx_run_k", None)
        if run_k is None:
            raise RuntimeError(
                f"{self.so_path.name} has no dispatcher_mx_run_k: rebuild the library"
            )
        return int(run_k(int(M), int(N), int(K)))

    def kernel_count(self) -> int:
        if hasattr(self._lib, "dispatcher_get_kernel_count"):
            return int(self._lib.dispatcher_get_kernel_count())
        return 1

    def run(self, A, B, C, scale_a, scale_b, prob: MxGemmProblem) -> float:
        # Guard: fp8 OCP bytes only match the device on gfx950/gfx12.  If the lib
        # was constructed with dtype="fp8", fail loudly now rather than silently
        # diverging from the numpy reference on an FNUZ arch.
        if self._dtype == "fp8":
            assert_fp8_ocp_supported(self._arch or _get_arch())
        A = np.ascontiguousarray(A)
        B = np.ascontiguousarray(B)
        # C is the OUTPUT buffer: the kernel writes results into it in place via a
        # raw pointer. ascontiguousarray() would silently redirect the write into a
        # throwaway copy and leave the caller's array unchanged -- a surprising bug
        # for an output API. Require a contiguous, writeable ndarray instead.
        if not isinstance(C, np.ndarray):
            raise TypeError(f"C output must be a numpy.ndarray, got {type(C).__name__}")
        if not C.flags["C_CONTIGUOUS"]:
            raise ValueError(
                "C output must be C-contiguous (results are written in place)"
            )
        if not C.flags["WRITEABLE"]:
            raise ValueError(
                "C output must be writeable (results are written in place)"
            )
        sa = np.ascontiguousarray(scale_a, dtype=np.uint8)
        sb = np.ascontiguousarray(scale_b, dtype=np.uint8)
        # The library reads every buffer at prob.run_k: [M or N, run_k values] packed A and B (when
        # the type is known), [M or N, ceil(run_k / 32)] scales, and writes an [M, N] C of its own
        # C type (the bytes it copies, whatever C's numpy dtype).
        c_type = library_c_dtype(self.kernel_name())
        c_bytes = np.dtype(_C_BUFFER_DTYPES[c_type]).itemsize
        want = {
            "scale_a": (sa.nbytes, prob.M * prob.run_scale_k),
            "scale_b": (sb.nbytes, prob.N * prob.run_scale_k),
            "C": (C.nbytes, prob.M * prob.N * c_bytes),
        }
        if self._dtype in _BITS_PER_VALUE:
            row = prob.run_k * _BITS_PER_VALUE[self._dtype] // 8
            want.update(A=(A.nbytes, prob.M * row), B=(B.nbytes, prob.N * row))
        short = [f"{k} {got} < {need}" for k, (got, need) in want.items() if got < need]
        if short:
            raise ValueError(
                f"buffers too small for K={prob.run_k}: {', '.join(short)}"
            )
        tms = ctypes.c_float(0.0)
        rc = self._lib.dispatcher_run_mx_gemm(
            A.ctypes.data_as(ctypes.c_void_p),
            B.ctypes.data_as(ctypes.c_void_p),
            C.ctypes.data_as(ctypes.c_void_p),
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(prob.M),
            int(prob.N),
            int(prob.run_k),
            int(prob.k_batch),
            ctypes.byref(tms),
        )
        if rc != 0:
            raise RuntimeError(
                f"dispatcher_run_mx_gemm rc={rc} "
                f"({'unsupported' if rc == -2 else 'error'})"
            )
        return tms.value

    def cleanup(self):
        try:
            self._lib.dispatcher_cleanup()
        except Exception:  # noqa: BLE001
            pass

    def __del__(self):
        self.cleanup()


# =============================================================================
# Quantization helpers (host-side; produce the exact bytes the kernel expects)
# =============================================================================


# Tolerance for on-grid membership in _map_grid_to_bytes. The quantization grid
# entries are all exactly representable in float32 (0, +/-0.5, +/-1.0, ...), so
# grid-exact inputs match to the bit; this epsilon only absorbs the last few ULPs
# of float-repr noise (e.g. a value stored via float64 -> float32). Any input
# farther than this from the nearest grid point is a genuine off-grid value and
# is rejected. Values like 0.5004 (0.0004 off the 0.5 grid point) exceed this and
# now raise, matching the documented "rejects off-grid values" contract.
_GRID_MATCH_EPS = np.float32(1e-4)


def _map_grid_to_bytes(
    vals: np.ndarray, value_to_byte: dict, grid_name: str
) -> np.ndarray:
    """Vectorized exact-grid float -> byte code lookup (uint8, flattened).

    The inputs are drawn from a small fixed grid (see make_inputs), so instead of
    a per-element Python loop -- which dominates runtime for realistic M*K -- we
    snap each input to the nearest grid point via a single searchsorted and index
    a sorted LUT. An input is accepted only if it lies within _GRID_MATCH_EPS
    (1e-4) of that nearest grid point; anything farther off (e.g. 0.5004) is a
    caller contract violation and raises (mirrors the old dict-KeyError) rather
    than silently snapping to a neighbour.
    """
    keys = np.array(sorted(value_to_byte), dtype=np.float32)
    byts = np.array([value_to_byte[float(k)] for k in keys], dtype=np.uint8)

    v = np.asarray(vals, dtype=np.float32) + np.float32(0.0)  # collapse -0.0 -> +0.0
    flat = v.reshape(-1)

    # Nearest grid key for each value: searchsorted gives the insertion point;
    # the closer of the two straddling keys is the nearest grid point.
    pos = np.clip(np.searchsorted(keys, flat), 1, keys.size - 1)
    left = keys[pos - 1]
    right = keys[pos]
    nearest = np.where(np.abs(flat - left) <= np.abs(flat - right), left, right)

    if not np.all(np.abs(flat - nearest) <= _GRID_MATCH_EPS):
        off = np.abs(flat - nearest) > _GRID_MATCH_EPS
        bad = flat[off]
        raise KeyError(
            f"{grid_name}: value(s) not on the exact quantization grid "
            f"(tolerance {float(_GRID_MATCH_EPS):g}): {np.unique(bad)[:8].tolist()}"
        )
    idx = np.searchsorted(keys, nearest)
    return byts[idx]


def quantize_fp8(vals: np.ndarray) -> np.ndarray:
    """Grid float values -> raw OCP e4m3 bytes (uint8), one per element.

    Values MUST come from the exact e4m3 grid (see _FP8_OCP_VALUE_TO_BYTE) so the
    mapping is lossless; that keeps the numpy reference unambiguous.

    PRECONDITION: OCP e4m3 only. These bytes match the device only for a kernel
    compiled with CK_TILE_USE_OCP_FP8 == 1 (gfx950/gfx12 default). See the codec
    comment above and assert_fp8_ocp_supported(); GpuMxGemmRunner enforces this.
    """
    return _map_grid_to_bytes(vals, _FP8_OCP_VALUE_TO_BYTE, "fp8 e4m3").reshape(
        vals.shape
    )


def dequantize_fp8(bytes_arr: np.ndarray) -> np.ndarray:
    """Raw OCP e4m3 bytes (uint8) -> float grid values, preserving shape.

    Vectorized LUT-gather (consistent with dequantize_fp4_packed) instead of a
    per-element Python loop, so this stays fast if ever applied to large buffers.
    Bytes outside the tested grid map to NaN (they cannot appear from quantize_fp8,
    which only emits grid codes, so a NaN here flags a corrupt/foreign buffer).
    """
    b = np.asarray(bytes_arr, dtype=np.uint8)
    return _FP8_OCP_BYTE_LUT[b]


def quantize_fp4_packed(vals: np.ndarray) -> np.ndarray:
    """[M,K] grid floats -> packed pk_fp4 bytes [M,K//2].

    Low nibble holds the even-K element, high nibble the odd-K element, matching
    pk_fp4 _pack(x0,x1) = (x1<<4)|(x0&0xF) and the reference unpack<0>=lo.

    Returns the physically-packed pk_fp4 buffer ([M, K//2] bytes, one byte == two
    fp4). mx_gemm_ctypes_lib sizes the A/B device buffer via
    HostTensor::get_element_space_size_in_bytes(), which divides the logical
    element count by numeric_traits<pk_fp4_t>::PackedSize==2, so this packed layout
    is exactly what it expects (fp8 with PackedSize==1 is the 1 byte/element case).
    """
    M, K = vals.shape
    assert K % 2 == 0, "fp4 packs two K elements per byte"
    codes = _map_grid_to_bytes(vals, _FP4_VALUE_TO_CODE, "fp4 e2m1").reshape(M, K)
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    return ((hi << 4) | (lo & 0x0F)).astype(np.uint8)


def quantize_fp6_packed(vals: np.ndarray) -> np.ndarray:
    """[M,K] grid floats -> packed pk_fp6x16_t bytes [M,3K//4].

    Value k of a row sits at bits 6k..6k+5 of the row's bytes, least significant first,
    so every 4 values fill 3 bytes and every 16 values one 12-byte pk_fp6x16_t.
    """
    M, K = vals.shape
    assert K % FP6_PACK_K == 0, "fp6 packs 16 K elements in 12 bytes"
    codes = _map_grid_to_bytes(vals, _FP6_VALUE_TO_CODE, "fp6 e2m3")
    c = codes.reshape(M, K // 4, 4).astype(np.uint32)
    word = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    out = np.stack([word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF], axis=-1)
    return out.astype(np.uint8).reshape(M, 3 * K // 4)


def dequantize_fp6_packed(packed: np.ndarray, K: int) -> np.ndarray:
    """Packed pk_fp6x16_t bytes [M,3K//4] -> [M,K] float values."""
    p = np.asarray(packed, dtype=np.uint8)
    M = p.shape[0]
    b = p.reshape(M, K // 4, 3).astype(np.uint32)
    word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    codes = np.stack([(word >> (6 * j)) & 0x3F for j in range(4)], axis=-1)
    return _FP6_E2M3_VALUES[codes.reshape(M, K)]


def dequantize_fp4_packed(packed: np.ndarray, K: int) -> np.ndarray:
    """Packed pk_fp4 bytes [M,K//2] -> [M,K] float grid values."""
    p = np.asarray(packed, dtype=np.uint8)
    M = p.shape[0]
    lo = (p & 0x0F).astype(np.int32)
    hi = ((p >> 4) & 0x0F).astype(np.int32)
    out = np.empty((M, K), dtype=np.float32)
    out[:, 0::2] = _FP4_E2M1_VALUES[lo]
    out[:, 1::2] = _FP4_E2M1_VALUES[hi]
    return out


# =============================================================================
# Numpy microscaled reference
# =============================================================================


def round_to_bf16(x) -> np.ndarray:
    """float32 values rounded to bf16 (to nearest, ties to even), as float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def bf16_bits_to_float(bits) -> np.ndarray:
    """Raw bf16 bits (uint16) -> float32 values, preserving shape."""
    b = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32)
    return (b << 16).view(np.float32)


def round_to_fp8_e4m3(x) -> np.ndarray:
    """float32 values rounded to OCP e4m3 (to nearest, ties to even, saturating at 448), as
    float32: a step of 2^(e - 3) in the binade of 2^e, 2^-9 below 2^-6."""
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x), np.float32(448.0))
    e = np.floor(np.log2(np.maximum(a, np.float32(2.0**-6))))
    step = np.exp2(e - 3).astype(np.float32)
    q = np.minimum(np.round(a / step) * step, np.float32(448.0))
    return np.copysign(q, x).astype(np.float32)


def decode_fp8_e4m3(bytes_arr) -> np.ndarray:
    """Raw OCP e4m3 bytes (uint8) -> float32 values, every code (0x7F and 0xFF are NaN)."""
    b = np.asarray(bytes_arr, dtype=np.uint8).astype(np.int32)
    exp = (b >> 3) & 0xF
    man = (b & 0x7).astype(np.float32)
    mag = np.where(
        exp == 0, man / 8.0 * 2.0**-6, (1.0 + man / 8.0) * np.exp2(exp - 7.0)
    )
    mag = np.where((exp == 15) & (man == 7), np.nan, mag)
    return np.where(b >> 7, -mag, mag).astype(np.float32)


def round_to_c(C, c_dtype: Optional[str] = "fp16") -> np.ndarray:
    """float32 C rounded as the kernel stores it: float16 for fp16 (or None, the default C),
    else float32 values on the C type's grid."""
    c_dtype = c_dtype or "fp16"
    if c_dtype == "fp16":
        return np.asarray(C, dtype=np.float32).astype(np.float16)
    if c_dtype == "bf16":
        return round_to_bf16(C)
    if c_dtype == "fp8":
        return round_to_fp8_e4m3(C)
    raise ValueError(f"c_dtype must be one of {C_DTYPES}, got {c_dtype!r}")


def decode_c(buffer, c_dtype: Optional[str] = "fp16") -> np.ndarray:
    """The kernel's C buffer as values: the float16 buffer itself for fp16 (or None), else
    float32."""
    c_dtype = c_dtype or "fp16"
    if c_dtype == "fp16":
        return buffer
    if c_dtype == "bf16":
        return bf16_bits_to_float(buffer)
    if c_dtype == "fp8":
        return decode_fp8_e4m3(buffer)
    raise ValueError(f"c_dtype must be one of {C_DTYPES}, got {c_dtype!r}")


def mx_gemm_reference(
    A_deq,
    B_deq,
    scale_a_byte,
    scale_b_byte,
    prob: MxGemmProblem,
    c_dtype: Optional[str] = "fp16",
):
    """C[m,n] = sum_kb sa[m,kb]*sb[n,kb] * sum_{j in block} A[m,kb*32+j]*B[kb*32+j,n].

    A_deq: [M,K] dequantized floats (logical, unscaled A values).
    B_deq: [K,N] dequantized floats (logical, unscaled B values).
    scale_a_byte: e8m0 bytes [M, ceil(K/32)] ; scale_b_byte: e8m0 bytes [N, ceil(K/32)];
    a last, partial group's scale covers the K % 32 values left. Columns past ceil(K/32) (the
    scales of a padded K, prob.run_scale_k) are ignored.
    Accumulated in fp32, rounded to the C type (round_to_c: fp16 as float16).
    """
    M, N, K = prob.M, prob.N, prob.K
    nkb = prob.scale_k
    A = np.asarray(A_deq, dtype=np.float32).reshape(M, K)
    B = np.asarray(B_deq, dtype=np.float32).reshape(K, N)
    sa = e8m0_to_float(
        np.asarray(scale_a_byte).reshape(M, -1)[:, :nkb]
    )  # [M, ceil(K/32)]
    sb = e8m0_to_float(
        np.asarray(scale_b_byte).reshape(N, -1)[:, :nkb]
    )  # [N, ceil(K/32)]

    # Scale A per (m, K-block) and B per (n, K-block). Expand block scales to K.
    sa_k = np.repeat(sa, SCALE_BLOCK, axis=1)[:, :K]  # [M, K]
    sb_k = np.repeat(sb, SCALE_BLOCK, axis=1)[:, :K]  # [N, K]
    A_scaled = A * sa_k  # [M, K]
    B_scaled = (B.T * sb_k).T  # [K, N]
    C = A_scaled.astype(np.float32) @ B_scaled.astype(np.float32)  # [M, N]
    return round_to_c(C, c_dtype)


# =============================================================================
# Runner
# =============================================================================


def library_c_dtype(kernel_name: str) -> str:
    """The C type of a kernel from its name's _c<type> token (the codegen's non-default C
    suffix), else fp16."""
    match = re.search(r"_c(bf16|fp8)(?=_|$)", kernel_name)
    return match.group(1) if match else "fp16"


class GpuMxGemmRunner:
    def __init__(
        self,
        so_path: Path,
        dtype: str = "fp8",
        arch: Optional[str] = None,
        c_dtype: Optional[str] = None,
    ):
        # The fp8 numpy reference (quantize_fp8/dequantize_fp8) emits OCP e4m3
        # bytes; that only matches the device when the lib was compiled with
        # CK_TILE_USE_OCP_FP8 == 1 (the gfx950 default). Guard loudly so an
        # FNUZ arch can't silently diverge from the reference.
        arch = arch or _get_arch()
        self._lib = MxGemmDispatcherLib(so_path, dtype=dtype, arch=arch)
        # The C type the library was built with: its kernel name's _c<type> token (none for
        # fp16). A c_dtype given must match it: the library writes M * N elements of its type.
        built = library_c_dtype(self._lib.kernel_name())
        if c_dtype is not None and c_dtype != built:
            raise ValueError(
                f"c_dtype {c_dtype!r} does not match the library's C type {built!r}"
            )
        if dtype == "fp8" or built == "fp8":
            assert_fp8_ocp_supported(arch)
        self.dtype = dtype
        self.arch = arch
        self.c_dtype = built

    @property
    def kernel_name(self) -> str:
        return self._lib.kernel_name()

    def run_k(self, M: int, N: int, K: int) -> int:
        """The smallest K' >= K the kernel runs for an M x N x K' problem, or -2 (run_k of the
        library)."""
        return self._lib.run_k(M, N, K)

    def make_inputs(self, prob: MxGemmProblem, scale: float = 1.0, seed: int = 0):
        """Generate grid-exact A/B and e8m0 scales.

        Returns (A_deq[M,K], B_deq[K,N], A_bytes, B_bytes, sa_bytes[M,ceil(run_k/32)],
        sb_bytes[N,ceil(run_k/32)]). A_bytes/B_bytes are the raw device buffers, rows of
        prob.run_k values with zeros past K.
        scale is a single power-of-two applied uniformly (1.0 == e8m0 byte 127).
        """
        M, N, K = prob.M, prob.N, prob.K
        rng = np.random.default_rng(seed)
        # Draw from a small grid that is exact in fp8 e4m3, fp6 e2m3 and fp4 e2m1.
        grid = np.array(
            [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32
        )
        A_deq = rng.choice(grid, size=(M, K)).astype(np.float32)
        B_deq = rng.choice(grid, size=(K, N)).astype(np.float32)
        pad = ((0, 0), (0, prob.run_k - K))
        A_run = np.pad(A_deq, pad) if prob.run_k > K else A_deq  # [M, run_k]
        # B stored col-major (rcr) => [N, run_k] row-major values.
        B_run = np.pad(B_deq.T, pad) if prob.run_k > K else B_deq.T

        if self.dtype == "fp8":
            A_bytes = quantize_fp8(A_run)  # [M,run_k] uint8
            B_bytes = quantize_fp8(B_run)  # [N,run_k] uint8
        elif self.dtype == "fp4":
            A_bytes = quantize_fp4_packed(A_run)  # [M,run_k//2] uint8
            B_bytes = quantize_fp4_packed(B_run)  # [N,run_k//2] uint8
        elif self.dtype == "fp6":
            A_bytes = quantize_fp6_packed(A_run)  # [M,3run_k//4] uint8
            B_bytes = quantize_fp6_packed(B_run)  # [N,3run_k//4] uint8
        else:
            raise ValueError(f"unsupported dtype {self.dtype}")

        sbyte = int(float_to_e8m0(np.float32(scale)))
        sa_bytes = np.full((M, prob.run_scale_k), sbyte, dtype=np.uint8)
        sb_bytes = np.full((N, prob.run_scale_k), sbyte, dtype=np.uint8)
        return A_deq, B_deq, A_bytes, B_bytes, sa_bytes, sb_bytes

    def run(self, prob: MxGemmProblem, A_bytes, B_bytes, sa_bytes, sb_bytes):
        """C as values: float16 for an fp16 C, else float32 (decode_c)."""
        C = np.zeros((prob.M, prob.N), dtype=_C_BUFFER_DTYPES[self.c_dtype])
        t = self._lib.run(A_bytes, B_bytes, C, sa_bytes, sb_bytes, prob)
        return MxGemmResult(
            C=decode_c(C, self.c_dtype), time_ms=t, kernel_name=self.kernel_name
        )

    def reference(self, A_deq, B_deq, sa_bytes, sb_bytes, prob: MxGemmProblem):
        return mx_gemm_reference(
            A_deq, B_deq, sa_bytes, sb_bytes, prob, c_dtype=self.c_dtype
        )


# =============================================================================
# Build pipeline
# =============================================================================


def _generate_kernel(cfg: MxGemmKernelConfig, headers_dir: Path) -> Optional[Path]:
    cmd = [
        sys.executable,
        str(_CODEGEN_SCRIPT),
        "--output-dir",
        str(headers_dir),
        "--config-json",
        json.dumps(cfg.to_codegen_config()),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        log.error("codegen failed for %s:\n%s", cfg.name, r.stderr[-1500:])
        return None
    hpp = headers_dir / f"{cfg.name}.hpp"
    return hpp if hpp.exists() else None


# AMDGPU codegen / optimization flags that Old-TE compiles the mx_gemm device
# kernel with. They MUST match Old-TE flag-for-flag: the generated device-kernel
# header is byte-identical, so any flag difference (inlining, register
# allocation, occupancy) shows up as a large perf gap. Compiling with only
# "-O3 -std=c++17" made bridge fp8 kernels run ~30% slower than Old-TE.
#
# Source of truth: projects/composablekernel/CMakeLists.txt add_compile_options()
# (inherited by tile_engine/ops/gemm/mx_gemm) + mx_gemm/CMakeLists.txt's
# --offload-compress. This mirrors gemm_utils._tile_engine_codegen_flags so the
# two bridges stay consistent.
#
# Unconditional set (CK CMake adds these on every supported toolchain):
_MX_CODEGEN_FLAGS = (
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
    "-mllvm",
    "--lsr-drop-solution=1",
    "-mllvm",
    "-enable-post-misched=0",
    "-fno-offload-uniform-block",
    "--offload-compress",
)
# Probe-gated set: CK's CMake only adds these when check_cxx_compiler_flag
# passes (newer -mllvm options some clang builds reject, e.g. ROCm 7.2 does not
# know -amdgpu-coerce-illegal-types). Mirror that probe so the bridge matches
# Old-TE wherever the compiler accepts it and stays buildable where it does not.
_MX_PROBED_CODEGEN_FLAGS = (("-mllvm", "-amdgpu-coerce-illegal-types=1"),)


@functools.lru_cache(maxsize=None)
def _hipcc_accepts(flag_tuple: Tuple[str, ...]) -> bool:
    """Mirror CMake check_cxx_compiler_flag: does hipcc compile a trivial TU with
    these flags? Cached so the probe runs at most once per distinct flag set."""
    try:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "probe.cpp"
            src.write_text("int main(){}\n")
            r = subprocess.run(
                [_HIPCC, *flag_tuple, "-c", str(src), "-o", str(Path(d) / "probe.o")],
                capture_output=True,
                timeout=120,
            )
            return r.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _mx_codegen_flags() -> Tuple[str, ...]:
    """Old-TE's mx_gemm codegen flags plus any probe-gated flags the compiler
    accepts -- the exact backend flag set the TE benchmark TU is built with."""
    flags = list(_MX_CODEGEN_FLAGS)
    for pair in _MX_PROBED_CODEGEN_FLAGS:
        if _hipcc_accepts(pair):
            flags = list(pair) + flags
    return tuple(flags)


def _compile_kernel(hpp: Path, so: Path, arch: str, pipeline: str = "") -> bool:
    extension = mx_pipeline_extension(pipeline)
    inc = [
        f"-I{_CK_ROOT}/include",
        f"-I{_CK_ROOT}",
        f"-I{_CK_ROOT}/tile_engine/ops",
        f"-I{_CK_ROOT}/tile_engine/ops/gemm",
        f"-I{_CK_ROOT}/tile_engine/ops/gemm/mx_gemm",
    ]
    cmd = [
        # -std=c++20 matches CK_CXX_STANDARD; codegen flags match Old-TE (see
        # _mx_codegen_flags above). Without them the byte-identical fp8 device
        # kernel ran ~30% slower than Old-TE.
        _HIPCC,
        "-shared",
        "-fPIC",
        "-O3",
        "-std=c++20",
        *_mx_codegen_flags(),
        *(extension.compile_flags if extension else ()),
        *inc,
        "-DCK_TILE_SINGLE_KERNEL_INCLUDE",
        f"-include{hpp}",
        *arch_feature_defines(arch),
        "-D__HIP_PLATFORM_AMD__",
        f"--offload-arch={arch}",
        f'-DGFX_ARCH="{arch}"',
        *unified_framework_flags(arch),
        "-Wno-undefined-func-template",
        "-Wno-float-equal",
        str(_CTYPES_LIB_SRC),
        "-o",
        str(so),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        log.error("compile failed for %s:\n%s", so.name, r.stderr[-3000:])
        return False
    return True


def setup_multiple_mx_gemm_dispatchers(
    configs: List[MxGemmKernelConfig],
    output_dir: Optional[Path] = None,
    gfx_arch: Optional[str] = None,
    parallel: bool = True,
    max_workers: Optional[int] = None,
) -> List[Optional[Path]]:
    """codegen -> hipcc -> .so for each config. Returns paths aligned with
    `configs` (None on failure). Dedups by .name; per-arch .so cache."""
    if not configs:
        return []
    arch = normalize_arch(gfx_arch or configs[0].gpu_target or _get_arch())
    if arch not in ("gfx950", "gfx1250"):
        raise ValueError(f"mx_gemm supports gfx950 and gfx1250; requested {arch!r}")
    for config in configs:
        if gfx_arch is None and normalize_arch(config.gpu_target) not in ("", arch):
            raise ValueError(
                "Build MX GEMM configurations for one architecture at a time"
            )
        # Resolve automatic pipeline/epilogue defaults using the same target as hipcc.
        if config.gpu_target != arch:
            config.gpu_target = arch
            config._name_cache = None
    base = (
        Path(output_dir)
        if output_dir
        else Path(tempfile.mkdtemp(prefix="mx_gemm_bridge_"))
    )
    headers = base / "generated_kernels"
    libs = base / "libs"
    headers.mkdir(parents=True, exist_ok=True)
    libs.mkdir(parents=True, exist_ok=True)

    seen: Dict[str, int] = {}
    deduped: List[Tuple[int, MxGemmKernelConfig]] = []
    for i, c in enumerate(configs):
        if c.name not in seen:
            seen[c.name] = i
            deduped.append((i, c))
    results: List[Optional[Path]] = [None] * len(configs)

    def build_one(idx: int, cfg: MxGemmKernelConfig):
        so = libs / f"lib_{cfg.name}_{arch}.so"
        if so.exists():
            return idx, so
        hpp = _generate_kernel(cfg, headers)
        if hpp is None:
            return idx, None
        return idx, (so if _compile_kernel(hpp, so, arch, cfg.pipeline) else None)

    if parallel and len(deduped) > 1:
        workers = max_workers or min(len(deduped), os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(build_one, i, c): i for i, c in deduped}
            for f in concurrent.futures.as_completed(futs):
                idx, so = f.result()
                results[idx] = so
    else:
        for i, c in deduped:
            _, so = build_one(i, c)
            results[i] = so

    # Propagate deduped results to duplicate slots.
    for i, c in enumerate(configs):
        if results[i] is None and seen.get(c.name, i) != i:
            results[i] = results[seen[c.name]]
    built = sum(1 for r in results if r)
    log.info("built %d/%d mx_gemm kernels for %s", built, len(configs), arch)
    return results


def expand_mx_sweep(
    config_path,
    gfx_arch: str,
    dtype: str = "fp4",
    layout: str = "rcr",
    max_instances: Optional[int] = None,
    seed: Optional[int] = None,
    c_datatype: Optional[str] = None,
) -> List[MxGemmKernelConfig]:
    """TE JSON sweep config -> [MxGemmKernelConfig].

    Enumerates with the Old-TE MxGemmKernelBuilder (the validated and sampled
    list its CMake --list_kernels step builds), so a bridge sweep runs exactly
    the kernels of an Old-TE build of the same JSON, dtype and max_instances.
    c_datatype (None: fp16) drops the kernels whose pipeline does not write it.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"mx_gemm sweep config not found: {config_path}")
    arch = normalize_arch(gfx_arch)
    codegen = _mx_codegen()
    with tempfile.TemporaryDirectory(prefix="mx_gemm_sweep_") as work_dir:
        builder = codegen._load_mx_builder()(
            codegen.KERNEL_NAME_PREFIX,
            work_dir,
            arch,
            dtype,
            layout,
            config_json=str(config_path),
            max_instances=max_instances,
            seed=seed,
            c_datatype=c_datatype,
        )
        kernels = builder._get_sampled_kernel_list()
    k_block_per_cu = int(builder.config.get("k_block_per_cu", 1))

    configs = []
    for kernel in kernels:
        pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent = (
            builder._normalize_trait_combo(kernel["trait_combo"])
        )
        cfg = MxGemmKernelConfig(
            datatype=dtype,
            c_datatype=c_datatype,
            layout=layout,
            gpu_target=arch,
            pipeline=pipeline,
            epilogue=epilogue,
            scheduler=scheduler,
            pad_m=pad_m,
            pad_n=pad_n,
            pad_k=pad_k,
            persistent=persistent,
            k_block_per_cu=k_block_per_cu,
            tuning=kernel.get("tuning"),
            **kernel["tile_config"],
        )
        if cfg.is_valid():
            configs.append(cfg)
        else:
            log.warning("dropping %s: rejected by the bridge codegen", kernel["name"])
    return configs


def default_fp8_config(
    gfx_arch: Optional[str] = None, pipeline: Optional[str] = None
) -> MxGemmKernelConfig:
    gfx_arch = normalize_arch(gfx_arch) if gfx_arch else None
    cfg = MxGemmKernelConfig(
        datatype="fp8",
        layout="rcr",
        gpu_target=gfx_arch,
        pipeline=pipeline,
        scheduler="intrawave",
        tile_m=128,
        tile_n=128,
        tile_k=128,
        warp_m=2,
        warp_n=2,
        warp_k=1,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=128,
    )
    if gfx_arch == "gfx1250" and pipeline in (
        "comp_async",
        "comp_async_eight_waves",
        "weight_preshuffle",
    ):
        cfg.pad_m = True
        cfg.pad_n = True
    if pipeline == "comp_async_eight_waves":
        cfg.tile_n = 256
        cfg.warp_m = 4
    elif pipeline == "weight_preshuffle":
        cfg.tile_n = 256
        cfg.tile_k = 256
        cfg.warp_m = 1
        cfg.warp_n = 4
    return cfg


def default_fp4_config(
    gfx_arch: Optional[str] = None, pipeline: Optional[str] = None
) -> MxGemmKernelConfig:
    cfg = default_fp8_config(gfx_arch, pipeline)
    cfg.datatype = "fp4"
    if pipeline == "weight_preshuffle":
        cfg.tile_n = 512
    cfg._name_cache = None
    return cfg
