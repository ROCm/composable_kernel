#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Full MX GEMM (fp4/fp6/fp8 microscaling) benchmark sweep driven through the
Dispatcher bridge. fp6 builds the gfx1250 TDM kernels only (comp_tdm, comp_tdm_v2,
comp_tdm_scheduled and comp_tdm_ring).

Same three phases as gemm_full_benchmark.py, whose multi-GPU Phase 3 runner it
reuses:
  Phase 1: Expand the Tile Engine MX sweep JSON, with --shape-specialize fit the
           configs whose pipeline has shape traits to each problem's shape, and
           compile every kernel to a .so (parallel, no GPU)
  Phase 2: Load problems (M, N, K shapes; read in Phase 1 when fitting)
  Phase 3: Benchmark via subprocess isolation across all visible GPUs

A sweep JSON's "tuning_config" (comp_tdm_scheduled's knobs and shape traits) is
built as configured, and every kernel runs on every problem. A
"pipeline_tuning_config" ({pipeline: section}, none of the keys its pipeline's
fitting sets, the extension's shape_keys) is fitted per problem and needs
--shape-specialize, which a tuning_config sweep cannot take.

The sweep JSON is the one the Old-TE mx_gemm CMake build reads
(mx_gemm/configs/, tile_config/trait_config schema). The kernel list comes from
the Old-TE MxGemmKernelBuilder, so a bridge sweep runs exactly the kernels of an
Old-TE build of the same JSON. Kernels need gfx950 or gfx1250.

Examples:
    # Default: fp4, the arch's CI sweep config + example problems, all GPUs.
    python mx_gemm_full_benchmark.py

    # Full fp8 sweep with verification on 4 GPUs:
    python mx_gemm_full_benchmark.py mx_gemm/configs/default_config.json \\
        --dtype fp8 --verify --devices 4 --csv mx_out.csv

    # FP6 with a bf16 C on the comp_tdm_scheduled kernels for compute-bound problems, each
    # kernel fitted to the problem's shape traits:
    python mx_gemm_full_benchmark.py comp_tdm_scheduled_fp6_comp_gfx1250.json \\
        --dtype fp6 --c-dtype bf16 --shape-specialize --problems my_problems.json --verify

    # FP6 with a bf16 C on TDM V1 and V2 (the gfx1250 full sweep):
    python mx_gemm_full_benchmark.py default_config_gfx1250.json \\
        --dtype fp6 --c-dtype bf16 --verify

    # Small problems with any K, 200 of the small config's tunings, each fitted to the
    # problem's edge and K tail:
    python mx_gemm_full_benchmark.py comp_tdm_scheduled_fp6_small_gfx1250.json \\
        --dtype fp6 --c-dtype bf16 --shape-specialize --max-instances 200 \\
        --problems my_problems.json

A bare config file name is looked up in mx_gemm/configs/. When no config is
given the driver uses bridge_ci_config_<arch>.json, a small sweep covering every
MX pipeline of the arch; default_config[_<arch>].json is the Old-TE full sweep.
"""

import argparse
import os
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_CONFIG_DIR = _THIS_DIR / "mx_gemm" / "configs"

import gemm_full_benchmark as gfb  # noqa: E402  (also sets up sys.path)
from dispatcher_common import normalize_arch  # noqa: E402
from mx_gemm_shape_fit import (  # noqa: E402
    has_shape_traits,
    specialize_configs,
    sweep_shape_keys,
    sweep_tuning_format,
)
from mx_gemm_utils import (  # noqa: E402
    C_DTYPE_VERIFY_TOL,
    C_DTYPES,
    _get_arch,
    expand_mx_sweep,
    setup_multiple_mx_gemm_dispatchers,
)

SUPPORTED_DTYPES = ("fp4", "fp6", "fp8")
EXAMPLE_PROBLEMS = _CONFIG_DIR / "example_problems.json"


def resolve_configs(configs, arch):
    """Positional configs (paths or bare names in mx_gemm/configs/) -> paths."""
    if not configs:
        names = (f"bridge_ci_config_{arch}.json", "default_ci_config.json")
        return [next(_CONFIG_DIR / n for n in names if (_CONFIG_DIR / n).exists())]
    return [Path(c) if Path(c).exists() else _CONFIG_DIR / c for c in configs]


def specialize_sweep(configs, problems):
    """Fit the configs whose pipeline has shape traits to each problem (--shape-specialize).

    Returns (build_configs, config_pairs, dropped, unrunnable): build_configs are the other
    configs and then the fitted ones; config_pairs[i] lists the build_configs indexes that run
    problems[i]; dropped[i] counts the configs fitting dropped for problems[i]; unrunnable
    lists the problem indexes no config can run.
    """
    other = [c for c in configs if not has_shape_traits(c)]
    fitted, shaped_pairs, dropped = specialize_configs(
        [c for c in configs if has_shape_traits(c)], problems
    )
    build_configs = other + fitted
    config_pairs = [
        list(range(len(other))) + [len(other) + i for i in indices]
        for indices in shaped_pairs
    ]
    unrunnable = [i for i, indices in enumerate(config_pairs) if not indices]
    return build_configs, config_pairs, dropped, unrunnable


def keep_first_kernels(build_configs, config_pairs, n):
    """specialize_sweep's build_configs and config_pairs with only the first n kernels."""
    return build_configs[:n], [[i for i in idx if i < n] for idx in config_pairs]


def built_kernel_indices(configs, lib_paths, built_kernels):
    """The built_kernels index of each config's kernel (None for a failed build)."""
    index = {
        gfb.built_kernel_key(cfg, lib): i for i, (cfg, lib) in enumerate(built_kernels)
    }
    return [
        None if lib is None else index[gfb.built_kernel_key(cfg, lib)]
        for cfg, lib in zip(configs, lib_paths)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="MX GEMM Benchmark Sweep (via Dispatcher)"
    )
    parser.add_argument(
        "configs",
        nargs="*",
        help="TE MX sweep config JSON files (default: bridge_ci_config_<arch>.json)",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="gfx950 or gfx1250. Auto-detected via rocminfo when omitted.",
    )
    parser.add_argument("--dtype", default="fp4", choices=SUPPORTED_DTYPES)
    parser.add_argument(
        "--c-dtype",
        default="fp16",
        choices=C_DTYPES,
        help="C type of the kernels (default fp16); the kernels of pipelines that do not "
        "write it are left out (comp_tdm_scheduled and comp_tdm_ring write every one; "
        "comp_tdm and comp_tdm_v2 write bf16 from fp6)",
    )
    parser.add_argument(
        "--problems",
        default=str(EXAMPLE_PROBLEMS),
        help="JSON file of M,N,K problems (default: mx_gemm/configs/example_problems.json)",
    )
    parser.add_argument("--csv", type=str, default="mx_gemm_results.csv")
    parser.add_argument("--workers", type=int, default=8, help="Parallel build workers")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Build dir for generated headers and .so files; reusing it skips "
        "rebuilding kernels (default: a fresh temp dir)",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="GPUs to use: int count (e.g. 4) or comma-list (e.g. 0,2,5); "
        "bare digit is a count, not an id; default auto-detects all visible",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Kernels per subprocess (overhead vs fault isolation)",
    )
    parser.add_argument(
        "--kernel-timeout", type=int, default=60, help="Per-kernel timeout (s)"
    )
    parser.add_argument(
        "--max-kernels",
        type=int,
        default=0,
        help="Limit to first N kernels (0=all); with --shape-specialize, the first N "
        "kernels after fitting",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Sample at most N kernels per config, like the Old-TE "
        "MX_GEMM_MAX_INSTANCES CMake option (same Sobol/LHS sampler); with "
        "--shape-specialize, sampled before fitting, which can then build more or fewer",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Sampling seed for --max-instances"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check each kernel's output against the numpy microscaled "
        "reference (global max|out-ref|/max|ref|; for an fp8 C, also every element "
        "within one e4m3 step); a mismatch counts as a failure",
    )
    parser.add_argument(
        "--verify-tol",
        type=float,
        default=None,
        help=f"Relative tolerance for --verify (default {gfb.DEFAULT_VERIFY_TOL}; "
        f"for an fp8 C, {C_DTYPE_VERIFY_TOL['fp8']}: one e4m3 step at the largest value)",
    )
    parser.add_argument(
        "--init",
        choices=("grid", "trig", "random"),
        default="grid",
        help="A, B and scale data: grid (exact fp4/fp6/fp8 grid values, scales 2^-3..2^2), "
        "trig (fp4 only: example 56's -data=trig, E2M1 codes of sin/cos of the "
        "element index, scales 2^-3..2^3) or random (fp6 only: example 56's fp6 bench data, "
        "random E2M3 codes with the exponent's top bit clear, scales 2^-3..2^3)",
    )
    parser.add_argument(
        "--pad-k",
        choices=("storage", "kernel"),
        default="storage",
        help="The K each kernel runs: storage pads a problem's K to whole A and B storage "
        "elements (fp6 to a multiple of 16, fp4 to an even K); kernel pads it further to "
        "the smallest K the kernel runs, so kernels without the problem's K tail run it too. "
        "With --shape-specialize the fitted kernels already run the problem's K tail, so "
        "kernel only changes the configs that are not fitted (pipelines without shape traits). "
        "The padding is zeros: C, --verify and the TFLOPS are the problem's own K; the CSV "
        "column run_k gives the K run",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Run Phase 1 only (compile all kernels, skip benchmarking); with "
        "--shape-specialize, only the kernels fitted to --problems",
    )
    parser.add_argument(
        "--shape-specialize",
        action="store_true",
        help="Fit the shape traits of each config whose pipeline has them to each "
        "problem, and skip the configs that cannot run it. Needs the sweep's tuning "
        "in pipeline_tuning_config (default: run every kernel on every problem as "
        "configured)",
    )
    args = parser.parse_args()
    for init, dtype in (("trig", "fp4"), ("random", "fp6")):
        if args.init == init and args.dtype != dtype:
            parser.error(f"--init {init} supports --dtype {dtype} only")
    if args.verify_tol is None:
        args.verify_tol = C_DTYPE_VERIFY_TOL.get(args.c_dtype, gfb.DEFAULT_VERIFY_TOL)

    arch = normalize_arch(args.arch) if args.arch else _get_arch()
    config_paths = resolve_configs(args.configs, arch)
    for cfg_path in config_paths:
        try:
            tuning_format = sweep_tuning_format(cfg_path)
        except ValueError as e:
            parser.error(str(e))
        if args.shape_specialize and tuning_format == "tuning_config":
            parser.error(
                f"{cfg_path}: --shape-specialize fits pipeline_tuning_config sections; "
                "this file uses tuning_config, so convert it or drop --shape-specialize"
            )
        if not args.shape_specialize and tuning_format == "pipeline_tuning_config":
            parser.error(
                f"{cfg_path}: pipeline_tuning_config is fitted per problem; "
                "pass --shape-specialize (or use tuning_config)"
            )
        keys = sweep_shape_keys(cfg_path)
        if keys:
            parser.error(
                f"{cfg_path}: {', '.join(keys)} are set per problem by fitting; "
                "remove them"
            )
    devices = gfb.resolve_devices(args.devices)
    if not args.compile_only and not devices:
        parser.error("No GPUs detected; set --devices explicitly or use --compile-only")

    # ========================================================================
    # Phase 1: Compile kernels (parallel, no GPU)
    # ========================================================================
    print(f"\n{'=' * 80}")
    print("Phase 1: Compile MX GEMM kernels")
    print(f"{'=' * 80}")
    print(f"  Configs: {', '.join(map(str, config_paths))}")
    print(f"  Arch: {arch}  Dtype: {args.dtype}  C: {args.c_dtype}  Layout: rcr")

    all_configs = []
    for cfg_path in config_paths:
        all_configs.extend(
            expand_mx_sweep(
                cfg_path,
                arch,
                dtype=args.dtype,
                max_instances=args.max_instances,
                seed=args.seed,
                c_datatype=args.c_dtype,
            )
        )
    specialize = args.shape_specialize and any(map(has_shape_traits, all_configs))
    if args.max_kernels > 0 and not specialize:
        all_configs = all_configs[: args.max_kernels]

    print(f"  Expanded configs: {len(all_configs)}")
    if not all_configs:
        print(
            f"  ERROR: 0 configs expanded for {args.dtype} with a {args.c_dtype} C on {arch}"
        )
        return 1

    problems = None
    build_configs = all_configs
    dropped = []
    if specialize:
        problems = gfb.load_problems(args.problems, gfb.DEFAULT_VARIANT)
        build_configs, config_pairs, dropped, unrunnable = specialize_sweep(
            all_configs, problems
        )
        n_pairs = len(all_configs) * len(problems)
        print(
            f"  Shape-specialized: {len(all_configs)} configs x {len(problems)} problems "
            f"= {n_pairs} (config, problem) pairs, {n_pairs - sum(dropped)} run, "
            f"{sum(dropped)} dropped"
        )
        print(
            f"  Kernels to build: {len(build_configs)} (pairs that need the same shape "
            "traits share a kernel)"
        )
        if 0 < args.max_kernels < len(build_configs):
            print(
                f"  --max-kernels {args.max_kernels}: building the first "
                f"{args.max_kernels} of {len(build_configs)} kernels"
            )
            build_configs, config_pairs = keep_first_kernels(
                build_configs, config_pairs, args.max_kernels
            )
        for i in unrunnable:
            p = problems[i]
            print(
                f"  SKIPPED {p['M']}x{p['N']}x{p['K']}: no kernel can run it "
                f"({dropped[i]} configs dropped by fitting)"
            )
        if not build_configs:
            print("  No kernel to build for these problems")
            return 0
    print(f"  Build workers: {args.workers}")

    t0 = time.perf_counter()
    lib_paths = setup_multiple_mx_gemm_dispatchers(
        build_configs,
        output_dir=args.output_dir,
        gfx_arch=arch,
        max_workers=args.workers,
    )
    build_time = time.perf_counter() - t0
    built_kernels, duplicate_count = gfb.unique_built_kernels(build_configs, lib_paths)
    n_build_fail = sum(lib is None for lib in lib_paths)

    print(
        f"\n  Built {len(build_configs)} configs -> {len(built_kernels)} unique kernels "
        f"({duplicate_count} duplicates filtered, {n_build_fail} build failures) "
        f"in {build_time:.0f}s"
    )
    if not built_kernels:
        print("  ERROR: No kernels built successfully")
        return 1
    if args.compile_only:
        print("\n  --compile-only: skipping benchmark phases")
        return 1 if n_build_fail else 0

    # ========================================================================
    # Phase 2: Load problems
    # ========================================================================
    print(f"\n{'=' * 80}")
    print("Phase 2: Load test problems")
    print(f"{'=' * 80}")

    if problems is None:
        problems = gfb.load_problems(args.problems, gfb.DEFAULT_VARIANT)
    print(f"  Problems: {len(problems)}  Init: {args.init}  Pad K: {args.pad_k}")
    if specialize:
        kernel_of = built_kernel_indices(build_configs, lib_paths, built_kernels)
        pairs = []
        for indices in config_pairs:
            kernels = []
            for i in indices:
                if kernel_of[i] is not None and kernel_of[i] not in kernels:
                    kernels.append(kernel_of[i])
            pairs.append(kernels)
        print(f"  Total measurements: {sum(map(len, pairs))}")
    else:
        pairs = [range(len(built_kernels))] * len(problems)
        print(
            f"  Total measurements: {len(built_kernels)} x {len(problems)} = "
            f"{len(built_kernels) * len(problems)}"
        )

    base_env = os.environ.copy()
    base_env["GEMM_PYPATH"] = os.pathsep.join(
        [str(gfb._DISPATCHER_ROOT / "python"), str(_THIS_DIR)]
    )
    csv_path = Path(args.csv)
    stats = gfb.benchmark_on_devices(
        problems,
        pairs,
        built_kernels,
        devices,
        args,
        _THIS_DIR / "run_one_mx_gemm_kernel.py",
        base_env,
        csv_path,
        extra={
            "dtype": args.dtype,
            "c_dtype": args.c_dtype,
            "arch": arch,
            "init": args.init,
            "pad_k": args.pad_k,
        },
        extra_fields=("run_k",),
    )
    # A pair fitting dropped is the SKIPPED (unsupported problem) a kernel reports at run time.
    stats["skipped"] += sum(dropped)
    gfb.print_summary(build_time, stats, devices, csv_path)
    if n_build_fail:
        print(f"  Build failures: {n_build_fail}")
    return 1 if stats["failures"] or n_build_fail else 0


if __name__ == "__main__":
    sys.exit(main())
