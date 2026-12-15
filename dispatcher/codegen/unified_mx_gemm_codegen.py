# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
MX GEMM code generator (TileEngine -> Dispatcher bridge).

Emits ONE self-contained .hpp per concrete kernel config for the dispatcher's
ctypes path. To guarantee byte-identical kernels with Old-TE (the parity
contract), this generator does NOT re-implement the C++ header assembly -- it
directly reuses the Old-TE builder:

    tile_engine/ops/gemm/mx_gemm/mx_gemm_instance_builder.py
        -> MxGemmKernelBuilder._generate_kernel_instance(tile_config, trait_combo)

The generated instance defines, at GLOBAL scope, a ``SelectedKernel`` struct with
a static ``launch(const MxGemmHostArgs&, const ck_tile::stream_config&)``, the
``KERNEL_NAME`` string, and the ADataType/BDataType/CDataType/AccDataType/
ScaleType/MxGemmHostArgs/ALayout/BLayout/CLayout aliases the ctypes lib expects.

Each header is compiled per-kernel via force-include:

    hipcc -include <kernel.hpp> -DCK_TILE_SINGLE_KERNEL_INCLUDE mx_gemm_ctypes_lib.cpp

mx_gemm is microscaling GEMM (fp4/fp8 A*B, per-32-K e8m0 block scales; fp6 on the
gfx1250 TDM pipelines: TDM V1, V2, comp_tdm_scheduled and comp_tdm_ring), gfx950 and
gfx1250. Both targets provide async, eight-wave async, and weight-preshuffle pipelines with
CShuffle; gfx1250 also provides TDM V1 and V2 with the TDM epilogue, and comp_tdm_scheduled
and the FP6-only comp_tdm_ring (K-major scales, the TDM epilogue).
Only the pipelines with an extension (tile_engine's mx_gemm/mx_pipeline_extensions.py) take
tuning keys, at the top level of the config; the extension also owns their rules, name suffix
and C++ instance. The optional "c_datatype" (fp16, the default, bf16 or fp8) picks C:
comp_tdm_scheduled and comp_tdm_ring write each; TDM V1 and V2 write fp16, and bf16 from
fp6; the other pipelines write fp16. fp6 takes no M or N padding.
Both use intrawave scheduling. The default warp tile is 16x16x128;
gfx1250 TDM V1/V2 also expose 32x32x128 and FP4 32x16x128. Native pipeline
compilation determines instruction support; codegen does not distinguish A0/B0.
"""

import argparse
import contextlib
import functools
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Iterator, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# =============================================================================
# Robust import of the Old-TE builder (independent of CWD).
# dispatcher/codegen/  ->  ../../tile_engine/ops/gemm/mx_gemm
# =============================================================================

_THIS_DIR = Path(__file__).resolve().parent
_GEMM_DIR = (_THIS_DIR / ".." / ".." / "tile_engine" / "ops" / "gemm").resolve()
_MX_GEMM_DIR = _GEMM_DIR / "mx_gemm"

for _p in (str(_THIS_DIR), str(_GEMM_DIR), str(_MX_GEMM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codegen_common import normalize_gfx_arch  # noqa: E402
from gemm_validation_utils import (  # noqa: E402
    GEMM_MX_PIPELINES_BY_ARCH,
    is_tile_config_valid,
    load_mx_pipeline_extensions,
    mx_datatype_pipeline_reject_reason,
    mx_default_epilogue,
    mx_pipeline_extension,
    mx_pipeline_reject_reason,
    validate_gemm_mx_warp_tile_combination,
)

_EXTENSIONS = load_mx_pipeline_extensions().EXTENSIONS
#: The tuning keys of every extension (rejected on the pipelines without one).
TUNING_KEYS = tuple(
    dict.fromkeys(k for ext in _EXTENSIONS.values() for k in ext.tuning_keys)
)


@functools.lru_cache(maxsize=None)
def _load_mx_builder_module():
    """Import the Old-TE ops tree's mx_gemm_instance_builder module (once)."""
    import importlib.util

    mx_path = _MX_GEMM_DIR / "mx_gemm_instance_builder.py"
    spec = importlib.util.spec_from_file_location(
        "mx_gemm_instance_builder", str(mx_path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_mx_builder():
    """MxGemmKernelBuilder from the Old-TE ops tree."""
    return _load_mx_builder_module().MxGemmKernelBuilder


def _c_datatype(cfg: dict) -> str:
    """The C type of a config: its c_datatype, else the MX default."""
    return cfg.get("c_datatype") or _load_mx_builder_module().MX_DEFAULT_C_DATATYPE


# =============================================================================
# Config validation for the supported architecture-specific MX pipelines
# =============================================================================

KERNEL_NAME_PREFIX = "mx_gemm"

VALID_DATATYPES = {"fp4", "fp6", "fp8"}
VALID_LAYOUT = "rcr"
ARCH_TRAITS = {
    "gfx950": ("comp_async", "cshuffle"),
    "gfx1250": ("comp_tdm", "tdm"),
}
VALID_SCHEDULER = "intrawave"


def _tuning_from_cfg(cfg: dict) -> Optional[dict]:
    """The tuning of a config's pipeline extension (normalized), or None for a pipeline
    without one."""
    extension = mx_pipeline_extension(cfg.get("pipeline"))
    if extension is None:
        given = sorted(k for k in TUNING_KEYS if k in cfg)
        if given:
            raise ValueError(
                f"tuning keys {given} are only for {', '.join(sorted(_EXTENSIONS))}"
            )
        return None
    # Another extension's tuning keys would otherwise be dropped from this pipeline's config.
    foreign = sorted(
        k for k in TUNING_KEYS if k in cfg and k not in extension.tuning_keys
    )
    if foreign:
        raise ValueError(f"{extension.pipeline} takes no tuning keys {foreign}")
    return extension.normalize_tuning(
        {k: cfg[k] for k in extension.tuning_keys if k in cfg}
    )


_REQUIRED_TILE_KEYS = (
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


def _validate(cfg: dict) -> None:
    datatype = cfg.get("datatype")
    if datatype not in VALID_DATATYPES:
        raise ValueError(
            f"datatype must be one of {sorted(VALID_DATATYPES)}, got {datatype!r}"
        )

    layout = cfg.get("layout")
    if layout != VALID_LAYOUT:
        raise ValueError(f"layout must be {VALID_LAYOUT!r}, got {layout!r}")

    arch = normalize_gfx_arch(cfg.get("gpu_target") or "")
    if arch not in ARCH_TRAITS:
        raise ValueError("mx_gemm requires explicit gpu_target gfx950 or gfx1250")
    default_pipeline, valid_epilogue = ARCH_TRAITS[arch]
    pipeline = cfg.get("pipeline", default_pipeline)
    if pipeline not in GEMM_MX_PIPELINES_BY_ARCH[arch]:
        raise ValueError(
            f"pipeline must be one of {GEMM_MX_PIPELINES_BY_ARCH[arch]} on {arch}, got {pipeline!r}"
        )
    datatype_reason = mx_datatype_pipeline_reject_reason(pipeline, datatype)
    if datatype_reason:
        raise ValueError(datatype_reason)

    valid_epilogue = mx_default_epilogue(pipeline)
    epilogue = cfg.get("epilogue", valid_epilogue)
    if epilogue != valid_epilogue:
        raise ValueError(
            f"epilogue must be {valid_epilogue!r} for mx_gemm, got {epilogue!r}"
        )

    scheduler = cfg.get("scheduler", VALID_SCHEDULER)
    if scheduler != VALID_SCHEDULER:
        raise ValueError(
            f"scheduler must be {VALID_SCHEDULER!r} for mx_gemm, got {scheduler!r}"
        )

    tc = cfg.get("tile_config")
    if not isinstance(tc, dict):
        raise ValueError("config must contain a 'tile_config' object")
    missing = [k for k in _REQUIRED_TILE_KEYS if k not in tc]
    if missing:
        raise ValueError(f"tile_config missing keys: {missing}")

    for block, waves, warp in (
        ("tile_m", "warp_m", "warp_tile_m"),
        ("tile_n", "warp_n", "warp_tile_n"),
        ("tile_k", "warp_k", "warp_tile_k"),
    ):
        if any(
            not isinstance(tc[key], int) or tc[key] <= 0 for key in (block, waves, warp)
        ):
            raise ValueError("tile and warp dimensions must be positive integers")
        if tc[block] % (tc[waves] * tc[warp]):
            raise ValueError("block tiles must be divisible by their warp arrangement")
    if arch == "gfx1250":
        if cfg.get("persistent") or cfg.get("pad_k"):
            raise ValueError(
                "gfx1250 MX GEMM does not support persistent execution or K padding"
            )
    if (
        datatype in _load_mx_builder_module().MX_UNPADDED_DATATYPES
        and mx_pipeline_extension(pipeline) is None
        and (cfg.get("pad_m") or cfg.get("pad_n"))
    ):
        raise ValueError(f"{datatype} takes no M or N padding on {pipeline}")
    tuning = _tuning_from_cfg(cfg)
    c_datatype = _c_datatype(cfg)
    c_reason = _load_mx_builder_module().mx_c_datatype_reason(
        pipeline, datatype, c_datatype
    )
    if c_reason:
        raise ValueError(c_reason)
    extension = mx_pipeline_extension(pipeline)
    if extension is not None:
        reason = extension.trait_reject_reason(
            epilogue,
            bool(cfg.get("persistent")),
            (cfg.get("pad_m"), cfg.get("pad_n"), cfg.get("pad_k")),
        ) or mx_pipeline_reject_reason(
            extension,
            {key: tc[key] for key in _REQUIRED_TILE_KEYS},
            datatype,
            datatype,
            c_datatype,
            arch,
            tuning,
        )
        if reason:
            raise ValueError(reason)
        return
    if not is_tile_config_valid(
        *(tc[key] for key in _REQUIRED_TILE_KEYS),
        datatype,
        datatype,
        c_datatype,
        pipeline,
        layout,
        arch,
        KERNEL_NAME_PREFIX,
    ):
        # Preserve the shared validator's architecture/dtype-specific diagnostic.
        _, warp_error = validate_gemm_mx_warp_tile_combination(
            tc["warp_tile_m"],
            tc["warp_tile_n"],
            tc["warp_tile_k"],
            datatype,
            datatype,
            c_datatype,
            arch,
        )
        raise ValueError(
            warp_error or f"unsupported MX tile configuration for {arch}/{pipeline}"
        )


def _tile_config_from_cfg(cfg: dict) -> dict:
    tc = cfg["tile_config"]
    return {k: int(tc[k]) for k in _REQUIRED_TILE_KEYS}


def _trait_combo_from_cfg(cfg: dict) -> Tuple:
    """7-tuple: (pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent)."""
    valid_pipeline, _ = ARCH_TRAITS[normalize_gfx_arch(cfg["gpu_target"])]
    pipeline = cfg.get("pipeline", valid_pipeline)
    valid_epilogue = mx_default_epilogue(pipeline)
    return (
        cfg.get("pipeline", valid_pipeline),
        cfg.get("epilogue", valid_epilogue),
        cfg.get("scheduler", VALID_SCHEDULER),
        bool(cfg.get("pad_m", False)),
        bool(cfg.get("pad_n", False)),
        bool(cfg.get("pad_k", False)),
        bool(cfg.get("persistent", False)),
    )


# =============================================================================
# Builder driver
# =============================================================================

_AUTOGEN_BANNER = """\
// Auto-generated MX GEMM kernel instance -- DO NOT EDIT.
// Regenerate via dispatcher/codegen/unified_mx_gemm_codegen.py
// This header is force-included into the ctypes translation unit:
//   hipcc -include <this.hpp> -DCK_TILE_SINGLE_KERNEL_INCLUDE mx_gemm_ctypes_lib.cpp
// It defines at global scope: SelectedKernel, KERNEL_NAME, ADataType/BDataType/
// CDataType/AccDataType/ScaleType, MxGemmHostArgs, and ALayout/BLayout/CLayout.
"""


@contextlib.contextmanager
def _make_builder(cfg: dict) -> Iterator["object"]:
    """Yield an MxGemmKernelBuilder bound to a self-cleaning temp working dir.

    The Old-TE __init__ loads config_json only when it is an existing FILE path,
    and _generate_kernel_instance reads config.get("k_block_per_cu"). So we write
    a minimal config file (carrying k_block_per_cu) and hand its path to the
    builder. The builder's own side-effect .hpp lands in the working dir (ignored).

    This is a context manager (not a plain factory) because it owns a temp dir:
    kernel_name()/generate_kernel() are shelled frequently (e.g. --list-name), so
    a leaked mkdtemp() per call would pile up mx_gemm_codegen_* dirs under /tmp.
    The builder is only used inside the `with` block, so cleanup on exit is safe.
    """
    MxGemmKernelBuilder = _load_mx_builder()

    with tempfile.TemporaryDirectory(prefix="mx_gemm_codegen_") as work_dir_str:
        work_dir = Path(work_dir_str)
        tmp_cfg = {"k_block_per_cu": int(cfg.get("k_block_per_cu", 1))}
        cfg_path = work_dir / "mx_gemm_codegen_config.json"
        cfg_path.write_text(json.dumps(tmp_cfg))

        gpu_target = normalize_gfx_arch(cfg.get("gpu_target") or "")
        if not gpu_target:
            raise ValueError(
                "mx_gemm codegen requires an explicit 'gpu_target' in the config; "
                "do not default to a specific GPU architecture."
            )
        yield MxGemmKernelBuilder(
            KERNEL_NAME_PREFIX,
            work_dir,
            gpu_target,
            cfg["datatype"],
            cfg["layout"],
            config_json=str(cfg_path),
            c_datatype=cfg.get("c_datatype"),
        )


def _fix_includes(code: str) -> str:
    """Drop the Old-TE builder's stale ``ck_tile/ops/gemm_mx.hpp`` umbrella include.

    That umbrella does not exist on develop; the mx kernel + comp_async pipeline
    are already pulled in by ``ck_tile/ops/gemm.hpp`` (also emitted in the same
    header), and the host-side preshuffle helper by ``ck_tile/host.hpp`` in the
    ctypes TU. Removing the stale line keeps the generated header self-contained.
    """
    out_lines = []
    for line in code.splitlines(keepends=True):
        if '#include "ck_tile/ops/gemm_mx.hpp"' in line:
            continue
        out_lines.append(line)
    return "".join(out_lines)


def _generate(cfg: dict) -> Tuple[str, str]:
    """Return (kernel_name, instance_code) for the given concrete config."""
    _validate(cfg)
    tile_config = _tile_config_from_cfg(cfg)
    trait_combo = _trait_combo_from_cfg(cfg)
    with _make_builder(cfg) as builder:
        name, code = builder._generate_kernel_instance(
            tile_config, trait_combo, tuning=_tuning_from_cfg(cfg)
        )
    return name, _fix_includes(code)


def kernel_name(cfg: dict) -> str:
    """Compute the kernel name without generating/writing code."""
    _validate(cfg)
    tile_config = _tile_config_from_cfg(cfg)
    trait_combo = _trait_combo_from_cfg(cfg)
    tuning = _tuning_from_cfg(cfg)
    with _make_builder(cfg) as builder:
        name = builder._format_kernel_name(trait_combo, tile_config)
        if tuning is not None:
            name += builder.pipeline_name_suffix(trait_combo[0], tile_config, tuning)
        return name


def generate_kernel(output_dir: Path, cfg: dict) -> Optional[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    name, code = _generate(cfg)
    out = output_dir / f"{name}.hpp"
    out.write_text(_AUTOGEN_BANNER + code)
    log.info("wrote %s", out.name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="MX GEMM kernel header generator")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--config", type=Path, help="path to a config JSON file")
    ap.add_argument("--config-json", type=str, help="inline config JSON string")
    ap.add_argument(
        "--list-name",
        action="store_true",
        help="print the kernel name only; write no file",
    )
    args = ap.parse_args()

    if args.config_json:
        cfg = json.loads(args.config_json)
    elif args.config:
        cfg = json.loads(Path(args.config).read_text())
    else:
        ap.error("one of --config-json or --config is required")

    if args.list_name:
        print(kernel_name(cfg))
        return 0

    if not args.output_dir:
        ap.error("--output-dir is required unless --list-name is given")

    return 0 if generate_kernel(args.output_dir, cfg) else 1


if __name__ == "__main__":
    raise SystemExit(main())
