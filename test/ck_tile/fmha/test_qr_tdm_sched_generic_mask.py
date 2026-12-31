# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Device compile checks for qr_tdm_sched forward kernels with the generic mask.

The default codegen emits SimplifiedGenericAttentionMask kernels; generate.py -m generic
emits the same pipelines with GenericAttentionMask. The dedicated generic-forward suites
numerically check the masked (mc/mg) D64/D128/D192 M128 instances and the masked (mc) plus
unmasked (nmask) D128 M128xN256 instances (test_qr_tdm_sched_generic_fwd), as well as the
masked group-mode M64 instances (test_qr_tdm_sched_generic_m64_fwd). This module generates
the -m generic qr_tdm_sched blobs, runs device-side semantic analysis (-fsyntax-only) on
one blob per pipeline path across the remaining generic specializations, and runs full
device codegen compiles (--offload-device-only -c: -O3 -UNDEBUG with CK top-level flags,
plus builds omitting CK's top-level -amdgpu-function-calls=false / -amdgpu-early-inline-all
flags at -O3, -Os, -UNDEBUG, -O1, and -O0 across generic NoMask/CausalMask and default
SimplifiedGenericAttentionMask M128xN256 blobs) to guard debug assertions and SGPR inline-asm
operands through register allocation. No GPU work is launched.
"""

import argparse
from typing import Tuple
import concurrent.futures
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# One blob per pipeline path that reaches the generic-mask predicate across countdown-loop
# geometries (D64, D128, D192 M128 and M64/N96/N256), K-padding, group mode, and fp16, plus
# a dedicated sink-enabled (!kUseCountdownLoop) GenericAttentionMask syntax check below.
# Pin both D64 tile widths so filename ordering cannot replace N64 causal coverage with N128,
# and the group tile heights so "b128x" sorting before "b64x" cannot hide the M64 tiles.
_SELECTED_BLOBS = {
    "d64_countdown_window": (
        r"^fmha_fwd_d64_bf16_batch_b128x64x.*_npad_.*_nbias_mg_lse_",
        "GenericMask",
    ),
    "d64_padded_causal": (
        r"^fmha_fwd_d64_bf16_batch_b128x64x.*_pssk_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d64_n128_padded_causal": (
        r"^fmha_fwd_d64_bf16_batch_b128x128x.*_pssk_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_countdown_window": (
        r"^fmha_fwd_d128_bf16_batch_b128x128x.*_nbias_mg_lse_",
        "GenericMask",
    ),
    "d128_m128n256_batch_causal": (
        r"^fmha_fwd_d128_bf16_batch_b128x256x.*_o1_qr_tdm_asm_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m128n256_group_causal": (
        r"^fmha_fwd_d128_bf16_group_b128x256x.*_o1_qr_tdm_asm_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m128n256_batch_unmasked": (
        r"^fmha_fwd_d128_bf16_batch_b128x256x.*_o1_qr_tdm_asm_.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m128n256_group_unmasked": (
        r"^fmha_fwd_d128_bf16_group_b128x256x.*_o1_qr_tdm_asm_.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m128n256_fp16_unmasked_nlse": (
        r"^fmha_fwd_d128_fp16_batch_b128x256x.*_o1_hc4_qr_tdm_asm_.*_nbias_nmask_nlse_",
        "NoMask",
    ),
    "d128_m128n256_fp16_unmasked_lse": (
        r"^fmha_fwd_d128_fp16_batch_b128x256x.*_o1_qr_tdm_asm_.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m128n128_o2_fp16_causal": (
        r"^fmha_fwd_d128_fp16_batch_b128x128x.*_o2_qr_tdm_asm_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m128_batch_unmasked": (
        r"^fmha_fwd_d128_bf16_batch_b128x128x.*_o1_qr_tdm_sched_.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_group_causal": (
        r"^fmha_fwd_d128_bf16_group_b128x128x.*_o1_qr_tdm_sched_.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m64_window": (
        r"^fmha_fwd_d128_bf16_group_b64x128x.*_nbias_mg_lse_",
        "GenericMask",
    ),
    "d64_m64_causal": (
        r"^fmha_fwd_d64_bf16_group_b64x128x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d192_n64_countdown_window": (
        r"^fmha_fwd_d192_bf16_batch_b128x64x.*_nbias_mg_lse_",
        "GenericMask",
    ),
    "d192_n128_countdown_causal": (
        r"^fmha_fwd_d192_bf16_batch_b128x128x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d192_n64_fp16_causal": (
        r"^fmha_fwd_d192_fp16_batch_b128x64x.*_nbias_mc_nlse_",
        "CausalMask",
    ),
    "d192_n96_group_causal": (
        r"^fmha_fwd_d192_bf16_group_b128x96x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d64_m64_n256_causal": (
        r"^fmha_fwd_d64_bf16_group_b64x256x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m64_n256_causal": (
        r"^fmha_fwd_d128_bf16_group_b64x256x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d192_m64_n64_causal": (
        r"^fmha_fwd_d192_bf16_group_b64x64x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d192_m64_n128_causal": (
        r"^fmha_fwd_d192_bf16_group_b64x128x.*_nbias_mc_lse_",
        "CausalMask",
    ),
}
_ERROR_LINE = re.compile(r"^.*(?:: (?:fatal )?error:|LLVM ERROR:).*$", re.MULTILINE)

# Standard HIP codegen flags shared by full device -c regression checks.
_FULL_CODEGEN_BASE_FLAGS = (
    "-fgpu-flush-denormals-to-zero",
    "-fno-offload-uniform-block",
)
# Top-level CK (CMakeLists.txt:580,593) and 01_fmha (CMakeLists.txt:256) tuning
# flags. Intentionally omitted in test_m128n256_codegen_without_no_function_calls to
# mirror downstream builds (e.g. Meta CI) that compile generated FMHA blobs with
# only per-source options rather than CK's top-level CMakeLists.txt.
_CK_TOPLEVEL_TUNING_MLLVM_FLAGS = (
    "-mllvm",
    "--lsr-drop-solution=1",
    "-mllvm",
    "-enable-post-misched=0",
    "-mllvm",
    "-amdgpu-kernarg-preload-count=15",
)
# Top-level CK forced-inlining flags (CMakeLists.txt:604-605). Intentionally
# omitted in test_m128n256_codegen_without_no_function_calls so generated
# M128xN256 ASM blobs compile cleanly without CK's top-level forced-inlining flags.
_CK_TOPLEVEL_INLINE_MLLVM_FLAGS = (
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
)


def _query_fmha_source_flags(ck_root: Path, blob_name: str) -> Tuple[str, ...]:
    """Query exact per-source flags from fmha_fwd_source_flags.cmake via CMake."""
    source_flags_cmake = (
        ck_root
        / "example"
        / "ck_tile"
        / "01_fmha"
        / "cmake"
        / "fmha_fwd_source_flags.cmake"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        script = Path(tmpdir) / "query_flags.cmake"
        script.write_text(
            f'include("{source_flags_cmake}")\n'
            f'ck_tile_fmha_fwd_get_source_compile_options("{blob_name}" opts)\n'
            'string(JOIN "\\n" out ${opts})\n'
            'message(STATUS "FMHA_FLAGS_BEGIN")\n'
            'message(STATUS "${out}")\n'
            'message(STATUS "FMHA_FLAGS_END")\n',
            encoding="utf-8",
        )
        res = subprocess.run(
            ["cmake", "-P", str(script)],
            check=True,
            capture_output=True,
            text=True,
        )
        lines = []
        in_block = False
        for line in res.stdout.splitlines():
            cleaned = line[3:] if line.startswith("-- ") else line
            if cleaned == "FMHA_FLAGS_BEGIN":
                in_block = True
                continue
            if cleaned == "FMHA_FLAGS_END":
                break
            if in_block and cleaned:
                lines.append(cleaned)
        return tuple(lines)


class TestQrTdmSchedGenericMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (cls.ck_root / "include" / "ck_tile").is_dir():
            raise RuntimeError(f"CK headers not found under {cls.ck_root}")
        if not (cls.ck_build / "include" / "ck" / "config.h").is_file():
            raise RuntimeError(
                f"Configured ck/config.h not found under {cls.ck_build / 'include'}"
            )
        cls.directory = tempfile.TemporaryDirectory(prefix="ck_qr_tdm_sched_generic_")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.blob_dir = Path(cls.directory.name)
        example = cls.ck_root / "example" / "ck_tile" / "01_fmha"
        argv = [
            sys.executable,
            str(example / "generate.py"),
            "--targets",
            cls.gpu_target,
            "--api",
            "fwd",
            "--optdim",
            "64,128,192",
            "--filter",
            "*qr_tdm_sched*|*qr_tdm_asm*",
            "-m",
            "generic",
            "--output_dir",
            str(cls.blob_dir),
        ]
        result = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"{shlex.join(argv)} failed:\n{result.stdout}")
        blobs = sorted(path.name for path in cls.blob_dir.glob("fmha_fwd_d*.cpp"))
        cls.selected = {}
        for name, (pattern, _) in _SELECTED_BLOBS.items():
            if "_qr_tdm_asm_" in pattern and not cls.gpu_target.startswith("gfx1250"):
                continue
            matches = [blob for blob in blobs if re.search(pattern, blob)]
            if not matches:
                raise RuntimeError(f"No -m generic blob matches {name}: {pattern}")
            cls.selected[name] = cls.blob_dir / matches[0]
        with concurrent.futures.ThreadPoolExecutor(max_workers=cls.jobs) as pool:
            futures = {
                name: pool.submit(cls.compile_blob, path)
                for name, path in cls.selected.items()
            }
            cls.results = {name: future.result() for name, future in futures.items()}

    @classmethod
    def _build_device_compile_argv(
        cls, path, *, extra_flags=(), strip_ndebug=False, obj_out=None
    ):
        defines = (
            [d for d in cls.defines if d != "NDEBUG" and not d.startswith("NDEBUG=")]
            if strip_ndebug
            else list(cls.defines)
        )
        argv = [
            cls.compiler,
            "-x",
            "hip",
            "-std=c++20",
            f"--offload-arch={cls.gpu_target}",
            "--offload-device-only",
            *extra_flags,
            "-fno-color-diagnostics",
            "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
            *("-D" + define for define in defines),
            "-I" + str(cls.ck_build / "include"),
            "-I" + str(cls.ck_root / "include"),
            "-I" + str(cls.ck_root / "library" / "include"),
            "-I" + str(cls.ck_root / "example" / "ck_tile" / "01_fmha"),
        ]
        if obj_out is None:
            argv.extend(["-fsyntax-only", str(path)])
        else:
            argv.extend(["-c", str(path), "-o", str(obj_out)])
        return argv

    @classmethod
    def _run_device_compile(cls, argv):
        try:
            result = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=900,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Could not run {shlex.join(argv)}: {error}") from error
        result.stdout = f"Command: {shlex.join(argv)}\n" + result.stdout
        return result

    @classmethod
    def compile_blob(cls, path):
        return cls._run_device_compile(cls._build_device_compile_argv(path))

    def _assert_compile_ok(self, result, obj_out=None):
        errors = "\n".join(_ERROR_LINE.findall(result.stdout)[:10])
        self.assertEqual(result.returncode, 0, errors or result.stdout[-4000:])
        if obj_out is not None:
            self.assertTrue(obj_out.is_file() and obj_out.stat().st_size > 0)

    def check(self, name):
        if name not in self.selected:
            self.skipTest(f"{name} requires gfx1250 qr_tdm_asm ({self.gpu_target})")
        source = self.selected[name].read_text(encoding="utf-8")
        # Guard against a codegen change that silently stops emitting the generic mask.
        alias = _SELECTED_BLOBS[name][1]
        self.assertIn(
            f"using fmha_mask = FmhaMasks::{alias};", source, self.selected[name].name
        )
        self._assert_compile_ok(self.results[name])

    def test_d64_countdown_window(self):
        self.check("d64_countdown_window")

    def test_d64_padded_causal(self):
        self.check("d64_padded_causal")

    def test_d64_n128_padded_causal(self):
        self.check("d64_n128_padded_causal")

    def test_d128_countdown_window(self):
        self.check("d128_countdown_window")

    def test_d128_m128n256_batch_causal(self):
        self.check("d128_m128n256_batch_causal")

    def test_d128_m128n256_group_causal(self):
        self.check("d128_m128n256_group_causal")

    def test_d128_m128n256_batch_unmasked(self):
        self.check("d128_m128n256_batch_unmasked")

    def test_d128_m128n256_group_unmasked(self):
        self.check("d128_m128n256_group_unmasked")

    def test_d128_m128n256_fp16_unmasked_nlse(self):
        self.check("d128_m128n256_fp16_unmasked_nlse")

    def test_d128_m128n256_fp16_unmasked_lse(self):
        self.check("d128_m128n256_fp16_unmasked_lse")

    def test_d128_m128n128_o2_fp16_causal(self):
        self.check("d128_m128n128_o2_fp16_causal")

    def test_d128_m128_batch_unmasked(self):
        self.check("d128_m128_batch_unmasked")

    def test_d128_group_causal(self):
        self.check("d128_group_causal")

    def test_d128_m64_window(self):
        self.check("d128_m64_window")

    def test_d64_m64_causal(self):
        self.check("d64_m64_causal")

    def test_d192_n64_countdown_window(self):
        self.check("d192_n64_countdown_window")

    def test_d192_n128_countdown_causal(self):
        self.check("d192_n128_countdown_causal")

    def test_d192_n64_fp16_causal(self):
        self.check("d192_n64_fp16_causal")

    def test_d192_n96_group_causal(self):
        self.check("d192_n96_group_causal")

    def test_d64_m64_n256_causal(self):
        self.check("d64_m64_n256_causal")

    def test_d128_m64_n256_causal(self):
        self.check("d128_m64_n256_causal")

    def test_d192_m64_n64_causal(self):
        self.check("d192_m64_n64_causal")

    def test_d192_m64_n128_causal(self):
        self.check("d192_m64_n128_causal")

    def test_index_loop_generic_mask_sink_instantiation(self):
        sink_src = self.blob_dir / "index_loop_generic_mask_sink.cpp"
        sink_src.write_text(
            """#include "fmha_fwd.hpp"
using Shape = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, 128, 32, 192>,
                                     ck_tile::sequence<4, 1, 1>,
                                     ck_tile::sequence<16, 16, 32>,
                                     ck_tile::sequence<4, 1, 1>,
                                     ck_tile::sequence<16, 16, 32>,
                                     true>;
using Traits = ck_tile::TileFmhaTraits<true, true, true, true, false,
                                       ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                       false, true, false,
                                       ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                       1, false, true>;
using Problem = ck_tile::BlockFmhaPipelineProblem<
    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t, float, float, ck_tile::bf16_t,
    std::uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t, Shape, false,
    ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
    ck_tile::GenericAttentionMask<true, true>, false, Traits>;
using Policy = ck_tile::FmhaTdmSchedPolicyFor<Problem>;
static_assert(!Policy::UseCountdownLoop<Problem>());
using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Problem, Policy>;
using Epilogue = ck_tile::Default2DEpilogue<
    ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, true>>;
using Kernel = ck_tile::FmhaFwdKernel<Pipeline, Epilogue>;
__global__ void instantiate_index_loop_generic_mask(Kernel::Kargs kargs) { Kernel{}(kargs); }
""",
            encoding="utf-8",
        )
        self._assert_compile_ok(self.compile_blob(sink_src))

    def test_m128n256_unmasked_non_ndebug_codegen(self):
        if not self.gpu_target.startswith("gfx1250"):
            self.skipTest(
                f"M128xN256 non-NDEBUG codegen check is gfx1250-specific ({self.gpu_target})"
            )
        src_path = self.selected["d128_m128n256_batch_unmasked"]
        per_source_flags = _query_fmha_source_flags(self.ck_root, src_path.name)
        obj_out = self.blob_dir / "d128_m128n256_batch_unmasked_non_ndebug.o"
        argv = self._build_device_compile_argv(
            src_path,
            extra_flags=(
                "-O3",
                "-UNDEBUG",
                *_FULL_CODEGEN_BASE_FLAGS,
                *_CK_TOPLEVEL_TUNING_MLLVM_FLAGS,
                *_CK_TOPLEVEL_INLINE_MLLVM_FLAGS,
                *per_source_flags,
            ),
            strip_ndebug=True,
            obj_out=obj_out,
        )
        self._assert_compile_ok(self._run_device_compile(argv), obj_out)

    def test_m128n256_codegen_without_no_function_calls(self):
        if not self.gpu_target.startswith("gfx1250"):
            self.skipTest(
                f"M128xN256 SGPR inline-asm codegen check is gfx1250-specific ({self.gpu_target})"
            )
        # Also generate one default-shipping SimplifiedGenericAttentionMask M128xN256 masked blob
        # so the regression matrix covers both -m generic and shipping -m simplified paths.
        simp_dir = self.blob_dir / "simplified_m128n256"
        simp_dir.mkdir(exist_ok=True)
        example = self.ck_root / "example" / "ck_tile" / "01_fmha"
        gen_argv = [
            sys.executable,
            str(example / "generate.py"),
            "--targets",
            self.gpu_target,
            "--api",
            "fwd",
            "--optdim",
            "128",
            "--filter",
            "*bf16_batch_b128x256*o1_hc4_qr_tdm_asm*nbias_mask_lse*",
            "-m",
            "simplified",
            "--output_dir",
            str(simp_dir),
        ]
        gen_res = subprocess.run(
            gen_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(gen_res.returncode, 0, gen_res.stdout[-4000:])
        simp_matches = sorted(simp_dir.glob("fmha_fwd_d128_*.cpp"))
        self.assertEqual(
            len(simp_matches),
            1,
            f"Expected 1 simplified M256 blob, got {simp_matches}",
        )
        simp_mask_blob = simp_matches[0]
        self.assertIn(
            "using fmha_mask = ck_tile::SimplifiedGenericAttentionMask<true>;",
            simp_mask_blob.read_text(encoding="utf-8"),
            simp_mask_blob.name,
        )

        # Verify generated M128xN256 ASM blobs compile cleanly using only the exact per-source
        # flags from fmha_fwd_source_flags.cmake (without CK's top-level inlining or tuning flags)
        # across batch NoMask (-O3), group padded NoMask (-Os, -O0), CausalMask (-O3 -UNDEBUG,
        # -Os, -O1, -O0), and default-shipping SimplifiedGenericAttentionMask (-O1).
        cases = (
            (
                self.selected["d128_m128n256_batch_unmasked"],
                ("-O3", "-DNDEBUG"),
                "unmasked_o3_ndebug",
            ),
            (
                self.selected["d128_m128n256_group_unmasked"],
                ("-Os", "-DNDEBUG"),
                "group_unmasked_os_ndebug",
            ),
            (
                self.selected["d128_m128n256_group_unmasked"],
                ("-O0", "-DNDEBUG"),
                "group_unmasked_o0_ndebug",
            ),
            (
                self.selected["d128_m128n256_batch_causal"],
                ("-O3", "-UNDEBUG"),
                "causal_o3_undebug",
            ),
            (
                self.selected["d128_m128n256_batch_causal"],
                ("-Os", "-DNDEBUG"),
                "causal_os_ndebug",
            ),
            (
                self.selected["d128_m128n256_batch_causal"],
                ("-O1", "-DNDEBUG"),
                "causal_o1_ndebug",
            ),
            (
                self.selected["d128_m128n256_batch_causal"],
                ("-O0", "-DNDEBUG"),
                "causal_o0_ndebug",
            ),
            (simp_mask_blob, ("-O1", "-DNDEBUG"), "simplified_mask_o1_ndebug"),
        )

        def _compile_case(src_path, opt_flags, tag):
            obj_out = self.blob_dir / f"d128_m256_no_fc_{tag}.o"
            per_source_flags = _query_fmha_source_flags(self.ck_root, src_path.name)
            argv = self._build_device_compile_argv(
                src_path,
                extra_flags=(
                    *opt_flags,
                    *_FULL_CODEGEN_BASE_FLAGS,
                    *per_source_flags,
                ),
                strip_ndebug=True,
                obj_out=obj_out,
            )
            return tag, self._run_device_compile(argv), obj_out

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.jobs) as pool:
            futures = [
                pool.submit(_compile_case, src_path, opt_flags, tag)
                for src_path, opt_flags, tag in cases
            ]
            compiled = [future.result() for future in futures]

        for tag, result, obj_out in compiled:
            with self.subTest(case=tag):
                self._assert_compile_ok(result, obj_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compiler", required=True, help="Configured CMAKE_HIP_COMPILER"
    )
    parser.add_argument(
        "--ck-root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument(
        "--ck-build", required=True, type=Path, help="Configured CK build directory"
    )
    parser.add_argument(
        "--gpu-target", default="gfx1250", help="gfx125x target to compile for"
    )
    parser.add_argument(
        "--defines-file",
        type=Path,
        help="Configure-level compile definitions, one per line (the GPU feature macros)",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Parallel compilations")
    arguments, unittest_arguments = parser.parse_known_args()
    TestQrTdmSchedGenericMask.compiler = arguments.compiler
    TestQrTdmSchedGenericMask.ck_root = arguments.ck_root.resolve()
    TestQrTdmSchedGenericMask.ck_build = arguments.ck_build.resolve()
    TestQrTdmSchedGenericMask.gpu_target = arguments.gpu_target
    TestQrTdmSchedGenericMask.jobs = max(1, arguments.jobs)
    TestQrTdmSchedGenericMask.defines = (
        [
            line.strip()
            for line in arguments.defines_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if arguments.defines_file
        else []
    )
    unittest.main(argv=[sys.argv[0], *unittest_arguments])
