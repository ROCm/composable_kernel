# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Device compile checks for qr_tdm_sched forward kernels with the generic mask.

The default codegen emits SimplifiedGenericAttentionMask kernels; generate.py -m generic
emits the same pipelines with GenericAttentionMask. The dedicated generic-forward suites
numerically check the masked (mc/mg) D64/D128/D192 M128 instances and the masked (mc) plus
unmasked (nmask) D128 M256xN128 instances (test_qr_tdm_sched_generic_fwd), as well as the
masked group-mode M64 instances (test_qr_tdm_sched_generic_m64_fwd). This module generates
the -m generic qr_tdm_sched blobs, runs device-side semantic analysis (-fsyntax-only) on
one blob per pipeline path across the remaining generic specializations, and runs a full
device codegen compile (-O3 -UNDEBUG -c) on unmasked M256 blobs to guard debug assertions
through register allocation. No GPU work is launched.
"""

import argparse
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
    "d128_m256_batch_causal": (
        r"^fmha_fwd_d128_bf16_batch_b256x128x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m256_group_causal": (
        r"^fmha_fwd_d128_bf16_group_b256x128x.*_nbias_mc_lse_",
        "CausalMask",
    ),
    "d128_m256_batch_unmasked": (
        r"^fmha_fwd_d128_bf16_batch_b256x128x.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m256_group_unmasked": (
        r"^fmha_fwd_d128_bf16_group_b256x128x.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m256_fp16_unmasked_nlse": (
        r"^fmha_fwd_d128_fp16_batch_b256x128x.*_nbias_nmask_nlse_",
        "NoMask",
    ),
    "d128_m256_fp16_unmasked_lse": (
        r"^fmha_fwd_d128_fp16_batch_b256x128x.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_m128_batch_unmasked": (
        r"^fmha_fwd_d128_bf16_batch_b128x128x.*_nbias_nmask_lse_",
        "NoMask",
    ),
    "d128_group_causal": (
        r"^fmha_fwd_d128_bf16_group_b128x128x.*_nbias_mc_lse_",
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
_ERROR_LINE = re.compile(r"^.*: (?:fatal )?error: .*$", re.MULTILINE)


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
            "*qr_tdm_sched*",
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
    def compile_blob(cls, path):
        argv = [
            cls.compiler,
            "-x",
            "hip",
            "-std=c++20",
            f"--offload-arch={cls.gpu_target}",
            "--offload-device-only",
            "-fsyntax-only",
            "-fno-color-diagnostics",
            "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
            *("-D" + define for define in cls.defines),
            "-I" + str(cls.ck_build / "include"),
            "-I" + str(cls.ck_root / "include"),
            "-I" + str(cls.ck_root / "library" / "include"),
            "-I" + str(cls.ck_root / "example" / "ck_tile" / "01_fmha"),
            str(path),
        ]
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

    def check(self, name):
        source = self.selected[name].read_text(encoding="utf-8")
        # Guard against a codegen change that silently stops emitting the generic mask.
        alias = _SELECTED_BLOBS[name][1]
        self.assertIn(
            f"using fmha_mask = FmhaMasks::{alias};", source, self.selected[name].name
        )
        result = self.results[name]
        errors = "\n".join(_ERROR_LINE.findall(result.stdout)[:10])
        self.assertEqual(result.returncode, 0, errors or result.stdout[-4000:])

    def test_d64_countdown_window(self):
        self.check("d64_countdown_window")

    def test_d64_padded_causal(self):
        self.check("d64_padded_causal")

    def test_d64_n128_padded_causal(self):
        self.check("d64_n128_padded_causal")

    def test_d128_countdown_window(self):
        self.check("d128_countdown_window")

    def test_d128_m256_batch_causal(self):
        self.check("d128_m256_batch_causal")

    def test_d128_m256_group_causal(self):
        self.check("d128_m256_group_causal")

    def test_d128_m256_batch_unmasked(self):
        self.check("d128_m256_batch_unmasked")

    def test_d128_m256_group_unmasked(self):
        self.check("d128_m256_group_unmasked")

    def test_d128_m256_fp16_unmasked_nlse(self):
        self.check("d128_m256_fp16_unmasked_nlse")

    def test_d128_m256_fp16_unmasked_lse(self):
        self.check("d128_m256_fp16_unmasked_lse")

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
        result = self.compile_blob(sink_src)
        errors = "\n".join(_ERROR_LINE.findall(result.stdout)[:10])
        self.assertEqual(result.returncode, 0, errors or result.stdout[-4000:])

    def test_m256_unmasked_non_ndebug_codegen(self):
        if not self.gpu_target.startswith("gfx125"):
            self.skipTest(f"M256 wave-uniform ballot assert check is gfx125-specific ({self.gpu_target})")
        obj_out = self.blob_dir / "d128_m256_batch_unmasked_non_ndebug.o"
        filtered_defines = [d for d in self.defines if d != "NDEBUG" and not d.startswith("NDEBUG=")]
        argv = [
            self.compiler,
            "-x",
            "hip",
            "-std=c++20",
            f"--offload-arch={self.gpu_target}",
            "--offload-device-only",
            "-O3",
            "-UNDEBUG",
            "-fno-color-diagnostics",
            "-fgpu-flush-denormals-to-zero",
            "-fno-offload-uniform-block",
            "-mllvm",
            "--lsr-drop-solution=1",
            "-mllvm",
            "-enable-post-misched=0",
            "-mllvm",
            "-amdgpu-early-inline-all=true",
            "-mllvm",
            "-amdgpu-function-calls=false",
            "-mllvm",
            "-amdgpu-kernarg-preload-count=15",
            "-mllvm",
            "-amdgpu-expert-scheduling-mode",
            "-mllvm",
            "-structurizecfg-skip-uniform-regions",
            "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
            *("-D" + define for define in filtered_defines),
            "-I" + str(self.ck_build / "include"),
            "-I" + str(self.ck_root / "include"),
            "-I" + str(self.ck_root / "library" / "include"),
            "-I" + str(self.ck_root / "example" / "ck_tile" / "01_fmha"),
            "-c",
            str(self.selected["d128_m256_batch_unmasked"]),
            "-o",
            str(obj_out),
        ]
        result = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=900,
            check=False,
        )
        errors = "\n".join(_ERROR_LINE.findall(result.stdout)[:10])
        self.assertEqual(result.returncode, 0, errors or result.stdout[-4000:])
        self.assertTrue(obj_out.is_file() and obj_out.stat().st_size > 0)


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
