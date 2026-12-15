#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for the microscaling (mx) GEMM TileEngine -> Dispatcher bridge.

Locks the config name format, the codegen-JSON projection, the dtype/layout/warp-tile
validity gate, the e8m0 scale codec, the fp8/fp4 quantization round-trips, and the numpy
microscaled reference. Also covers build entry points, target normalization, and
Tile Engine configuration validation. No GPU or hipcc is required.
"""

import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

_DISP = Path(__file__).resolve().parent.parent
_CK = _DISP.parent
sys.path.insert(0, str(_DISP / "python"))
sys.path.insert(0, str(_DISP / "codegen"))

import mx_gemm_utils as mx  # noqa: E402
import unified_mx_gemm_codegen as codegen  # noqa: E402
from dispatcher_common import arch_feature_defines, unified_framework_flags  # noqa: E402

from mx_gemm_utils import (  # noqa: E402
    SCALE_BLOCK,
    E8M0_ONE,
    MxGemmKernelConfig,
    MxGemmProblem,
    default_fp8_config,
    default_fp4_config,
    e8m0_to_float,
    float_to_e8m0,
    quantize_fp8,
    dequantize_fp8,
    quantize_fp4_packed,
    dequantize_fp4_packed,
    mx_gemm_reference,
)


class TestConfigName(unittest.TestCase):
    def test_fallback_name_prefix(self):
        cfg = default_fp8_config()
        self.assertTrue(cfg._fallback_name().startswith("mx_gemm_fp8_rcr_"))

    def test_fallback_name_encodes_tiles(self):
        cfg = MxGemmKernelConfig(
            datatype="fp4",
            tile_m=64,
            tile_n=128,
            tile_k=256,
            warp_m=1,
            warp_n=2,
            warp_k=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=128,
        )
        name = cfg._fallback_name()
        self.assertIn("_fp4_rcr_", name)
        self.assertIn("64x128x256", name)
        self.assertIn("1x2x1", name)
        self.assertIn("16x16x128", name)
        self.assertNotIn(" ", name)

    def test_persistent_suffix_only_when_set(self):
        self.assertNotIn("True", default_fp8_config()._fallback_name())
        cfg = default_fp8_config()
        cfg.persistent = True
        self.assertIn("True", cfg._fallback_name())

    def _without_the_codegen(self):
        caches = (mx._mx_codegen, mx._mx_pipeline_extensions, mx._default_epilogue)

        def clear():
            for cache in caches:
                cache.cache_clear()

        clear()
        self.addCleanup(clear)
        missing = (
            Path(tempfile.gettempdir()) / "no_such_dir" / "unified_mx_gemm_codegen.py"
        )
        return patch.object(mx, "_CODEGEN_SCRIPT", missing)

    def test_name_without_the_codegen(self):
        with self._without_the_codegen():
            cfg = MxGemmKernelConfig(
                gpu_target="gfx950", datatype="fp8", pipeline="comp_async"
            )
            self.assertEqual(
                cfg.name,
                "mx_gemm_fp8_rcr_comp_async_cshuffle_intrawave_False_False_False_"
                "128x128x128_2x2x1_16x16x128",
            )
            tdm = MxGemmKernelConfig(gpu_target="gfx1250", pipeline="comp_tdm")
            self.assertIn("_comp_tdm_tdm_", tdm.name)
            scheduled = {
                MxGemmKernelConfig(
                    gpu_target="gfx1250",
                    datatype="fp4",
                    pipeline="comp_tdm_scheduled",
                    tuning={"cluster_dim": c},
                ).name
                for c in ((1, 1), (2, 2))
            }
        self.assertEqual(len(scheduled), 2)
        for name in scheduled:
            self.assertIn("_comp_tdm_scheduled_tdm_", name)

    def test_fallback_epilogues_agree_with_the_codegen(self):
        pipelines = {p for ps in codegen.GEMM_MX_PIPELINES_BY_ARCH.values() for p in ps}
        expected = {p: codegen.mx_default_epilogue(p) for p in pipelines}
        with self._without_the_codegen():
            for pipeline in sorted(pipelines):
                with self.subTest(pipeline=pipeline):
                    name = MxGemmKernelConfig(pipeline=pipeline).name
                    self.assertIn(f"_{pipeline}_{expected[pipeline]}_", name)


class TestCodegenJson(unittest.TestCase):
    def test_projection_roundtrip(self):
        cfg = MxGemmKernelConfig(
            datatype="fp8",
            tile_m=128,
            tile_n=128,
            tile_k=128,
            warp_m=2,
            warp_n=2,
            warp_k=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=128,
            k_block_per_cu=3,
            # Pin the arch so to_codegen_config() does not shell out to rocminfo;
            # keeps this a CPU-only test on non-ROCm runners.
            gpu_target="gfx950",
        )
        j = cfg.to_codegen_config()
        self.assertEqual(j["datatype"], "fp8")
        self.assertEqual(j["layout"], "rcr")
        self.assertEqual(j["tile_config"]["tile_k"], 128)
        self.assertEqual(j["tile_config"]["warp_tile_k"], 128)
        self.assertEqual(j["k_block_per_cu"], 3)


class TestValidity(unittest.TestCase):
    def test_default_configs_valid(self):
        self.assertTrue(default_fp8_config().is_valid())
        self.assertTrue(default_fp4_config().is_valid())

    def test_non_rcr_rejected(self):
        cfg = default_fp8_config()
        cfg.layout = "rrr"
        self.assertFalse(cfg.is_valid())

    def test_bad_dtype_rejected(self):
        cfg = default_fp8_config()
        cfg.datatype = "bf16"
        self.assertFalse(cfg.is_valid())

    def test_bf8_rejected(self):
        # Old-TE argparse (choices=["fp4","fp8"]) + validate_gemm_mx never
        # compile bf8/e5m2 for mx_gemm, so the bridge must reject it too. Assert
        # both the config-level gate (is_valid) and, when importable, the
        # codegen-level gate (_validate) refuse dtype="bf8".
        cfg = default_fp8_config()
        cfg.datatype = "bf8"
        # Pin the arch so to_codegen_config() below stays CPU-only (no rocminfo).
        cfg.gpu_target = "gfx950"
        self.assertFalse(cfg.is_valid())

        try:
            from unified_mx_gemm_codegen import _validate  # noqa: E402
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"codegen import unavailable: {exc}")
        with self.assertRaises(Exception):
            _validate(cfg.to_codegen_config())

    def test_wrong_warp_tile_rejected(self):
        cfg = default_fp8_config()
        cfg.warp_tile_k = 64
        self.assertFalse(cfg.is_valid())

    def test_indivisible_tile_rejected(self):
        cfg = default_fp8_config()
        cfg.tile_m = 100  # not a multiple of warp_m * warp_tile_m (2*16=32)
        self.assertFalse(cfg.is_valid())


class TestProblem(unittest.TestCase):
    def test_scale_k_and_flops(self):
        p = MxGemmProblem(M=64, N=128, K=256)
        self.assertEqual(p.scale_k, 256 // SCALE_BLOCK)
        self.assertEqual(p.flops, 2 * 64 * 128 * 256)

    def test_k_not_multiple_of_32_raises(self):
        with self.assertRaises(ValueError):
            MxGemmProblem(M=32, N=32, K=48)


class TestE8m0Codec(unittest.TestCase):
    def test_one_is_byte_127(self):
        self.assertEqual(int(float_to_e8m0(np.float32(1.0))), E8M0_ONE)
        self.assertEqual(float(e8m0_to_float(E8M0_ONE)), 1.0)

    def test_power_of_two_roundtrip(self):
        for s in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            b = float_to_e8m0(np.float32(s))
            self.assertAlmostEqual(float(e8m0_to_float(b)), s, places=6)

    def test_255_is_nan(self):
        with np.errstate(over="ignore"):
            self.assertTrue(np.isnan(float(e8m0_to_float(255))))

    def test_non_positive_raises(self):
        # Contract is a strictly-positive power-of-two; a 0.0/negative scale is a
        # caller bug and must fail loudly rather than silently encode 1.0.
        for bad in (0.0, -1.0, -0.0):
            with self.assertRaises(ValueError):
                float_to_e8m0(np.float32(bad))
        with self.assertRaises(ValueError):
            float_to_e8m0(np.array([1.0, 0.0, 2.0], np.float32))

    def test_non_finite_raises(self):
        with np.errstate(invalid="ignore"):
            for bad in (np.inf, np.nan):
                with self.assertRaises(ValueError):
                    float_to_e8m0(np.float32(bad))


class TestFp8Codec(unittest.TestCase):
    def test_known_bytes(self):
        self.assertEqual(int(quantize_fp8(np.array([1.0], np.float32))[0]), 0x38)
        self.assertEqual(int(quantize_fp8(np.array([-2.0], np.float32))[0]), 0xC0)

    def test_roundtrip_grid(self):
        grid = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], np.float32)
        vals = np.tile(grid, (4, 1))
        self.assertTrue(np.array_equal(dequantize_fp8(quantize_fp8(vals)), vals))

    def test_off_grid_raises(self):
        # The vectorized codec must reject values not on the exact e4m3 grid
        # instead of snapping them to a neighbour byte.
        with self.assertRaises(KeyError):
            quantize_fp8(np.array([[0.3]], np.float32))

    def test_neg_zero_collapses_to_zero_byte(self):
        self.assertEqual(int(quantize_fp8(np.array([-0.0], np.float32))[0]), 0x00)

    def test_shape_preserved_2d(self):
        vals = np.full((3, 5), 1.0, np.float32)
        self.assertEqual(quantize_fp8(vals).shape, (3, 5))


class TestFp4Codec(unittest.TestCase):
    def test_pack_two_per_byte(self):
        # one row, K=2 -> a single packed byte; low nibble even-K, high nibble odd-K.
        vals = np.array([[1.0, 2.0]], np.float32)  # codes: 1.0->2, 2.0->4
        packed = quantize_fp4_packed(vals)
        self.assertEqual(packed.shape, (1, 1))
        self.assertEqual(int(packed[0, 0]), (4 << 4) | 2)

    def test_roundtrip_grid(self):
        grid = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], np.float32)
        rng = np.random.default_rng(0)
        vals = rng.choice(grid, size=(4, 8)).astype(np.float32)
        packed = quantize_fp4_packed(vals)
        self.assertEqual(packed.shape, (4, 4))
        self.assertTrue(np.array_equal(dequantize_fp4_packed(packed, 8), vals))

    def test_off_grid_raises(self):
        # 2.5 exists in fp8 e4m3 but NOT in the fp4 e2m1 grid -> must reject.
        with self.assertRaises(KeyError):
            quantize_fp4_packed(np.array([[2.5, 1.0]], np.float32))


class TestReference(unittest.TestCase):
    def _inputs(self, M, N, K, seed=0):
        rng = np.random.default_rng(seed)
        grid = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], np.float32)
        A = rng.choice(grid, size=(M, K)).astype(np.float32)
        B = rng.choice(grid, size=(K, N)).astype(np.float32)
        return A, B

    def test_unit_scales_equals_plain_matmul(self):
        M, N, K = 4, 3, 32
        A, B = self._inputs(M, N, K)
        prob = MxGemmProblem(M=M, N=N, K=K)
        one = int(float_to_e8m0(np.float32(1.0)))
        sa = np.full((M, prob.scale_k), one, np.uint8)
        sb = np.full((N, prob.scale_k), one, np.uint8)
        ref = mx_gemm_reference(A, B, sa, sb, prob).astype(np.float32)
        plain = (A @ B).astype(np.float16).astype(np.float32)
        self.assertTrue(np.allclose(ref, plain, atol=1e-2))

    def test_power_of_two_scale_multiplies(self):
        M, N, K = 4, 3, 32
        A, B = self._inputs(M, N, K, seed=1)
        prob = MxGemmProblem(M=M, N=N, K=K)
        two = int(float_to_e8m0(np.float32(2.0)))
        sa = np.full((M, prob.scale_k), two, np.uint8)
        sb = np.full((N, prob.scale_k), two, np.uint8)
        ref = mx_gemm_reference(A, B, sa, sb, prob).astype(np.float32)
        # scale_a=2 and scale_b=2 -> product scaled by 4.
        expected = (4.0 * (A @ B)).astype(np.float16).astype(np.float32)
        self.assertTrue(np.allclose(ref, expected, atol=1e-1))


class TestCodegenNameContract(unittest.TestCase):
    """Optional: byte-exact name parity when the Old-TE builder is importable."""

    def test_codegen_name_matches_config(self):
        try:
            from unified_mx_gemm_codegen import kernel_name
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"codegen import unavailable: {exc}")
        cfg = default_fp8_config()
        # Pin the arch so to_codegen_config() stays CPU-only (no rocminfo).
        cfg.gpu_target = "gfx950"
        try:
            name = kernel_name(cfg.to_codegen_config())
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Old-TE builder unavailable: {exc}")
        self.assertTrue(name.startswith("mx_gemm_fp8_rcr_"))


from mx_gemm_utils import fp8_ocp_is_default_for_arch  # noqa: E402


class TestGfx1250MxEnablement(unittest.TestCase):
    def test_fp8_ocp_default_for_gfx1250(self):
        # gfx1250 defaults to OCP e4m3, so the fp8 numpy reference codec is valid.
        self.assertTrue(fp8_ocp_is_default_for_arch("gfx1250"))

    def test_default_fp8_config_accepts_gfx1250(self):
        cfg = default_fp8_config("gfx1250")
        self.assertEqual(cfg.gpu_target, "gfx1250")
        self.assertEqual(cfg.datatype, "fp8")

    def test_default_fp4_config_accepts_gfx1250(self):
        cfg = default_fp4_config("gfx1250")
        self.assertEqual(cfg.gpu_target, "gfx1250")
        self.assertEqual(cfg.datatype, "fp4")

    def test_warp_tile_is_wmma_mx_shape(self):
        # gfx1250 WMMA MX and gfx950 XDL MX share the 16x16x128 warp tile, so the
        # single mx warp-tile config is arch-portable.
        cfg = default_fp8_config("gfx1250")
        self.assertEqual(
            (cfg.warp_tile_m, cfg.warp_tile_n, cfg.warp_tile_k), (16, 16, 128)
        )

    def test_gfx1250_codegen_name_fp8(self):
        try:
            from unified_mx_gemm_codegen import kernel_name
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"codegen import unavailable: {exc}")
        cfg = default_fp8_config("gfx1250")
        try:
            name = kernel_name(cfg.to_codegen_config())
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Old-TE builder unavailable: {exc}")
        self.assertTrue(name.startswith("mx_gemm_fp8_rcr_"))
        self.assertIn("16x16x128", name)

    def test_gfx1250_codegen_name_fp4(self):
        try:
            from unified_mx_gemm_codegen import kernel_name
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"codegen import unavailable: {exc}")
        cfg = default_fp4_config("gfx1250")
        try:
            name = kernel_name(cfg.to_codegen_config())
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Old-TE builder unavailable: {exc}")
        self.assertTrue(name.startswith("mx_gemm_fp4_rcr_"))


class TestMxArchitectureKernels(unittest.TestCase):
    def test_gfx1250_filters_persistent_and_k_padding(self):
        config = _CK / "tile_engine/ops/gemm/mx_gemm/configs/default_config.json"
        with tempfile.TemporaryDirectory() as tmp:
            for arch in ("gfx950", "gfx1250", "gfx1250:xnack-"):
                builder = codegen._load_mx_builder()(
                    "mx_gemm", tmp, arch, "fp8", "rcr", str(config)
                )
                builder.config["trait_config"]["pad_k"]["values"] = [False, True]
                traits = builder._generate_trait_combinations()
                with self.subTest(arch=arch):
                    self.assertEqual(
                        {t[0] for t in traits},
                        {"comp_async", "comp_async_eight_waves", "weight_preshuffle"},
                    )
                    flags = {(t[5], t[6]) for t in traits}
                    self.assertEqual(
                        flags,
                        {(False, False), (False, True), (True, False), (True, True)}
                        if arch == "gfx950"
                        else {(False, False)},
                    )

    def test_build_arch_matches_config(self):
        from unittest.mock import patch
        from mx_gemm_utils import setup_multiple_mx_gemm_dispatchers
        import tempfile

        cfg = default_fp8_config("gfx1250")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "mx_gemm_utils._get_arch",
                side_effect=AssertionError("unexpected detection"),
            ),
            patch(
                "mx_gemm_utils._generate_kernel", return_value=Path(tmp) / "kernel.hpp"
            ),
            patch("mx_gemm_utils._compile_kernel", return_value=True) as compile_kernel,
        ):
            result = setup_multiple_mx_gemm_dispatchers(
                [cfg], output_dir=Path(tmp), parallel=False
            )
            self.assertIsNotNone(result[0])
            self.assertEqual(compile_kernel.call_args.args[2], "gfx1250")
            with self.assertRaisesRegex(ValueError, "one architecture"):
                setup_multiple_mx_gemm_dispatchers([cfg, default_fp8_config("gfx950")])

    def test_shared_builder_parity(self):
        from unified_mx_gemm_codegen import (
            _generate,
            _make_builder,
            _trait_combo_from_cfg,
        )
        import contextlib
        import io

        for arch in ("gfx950", "gfx1250"):
            for dtype in ("fp8", "fp4"):
                with (
                    self.subTest(arch=arch, dtype=dtype),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    cfg = MxGemmKernelConfig(
                        datatype=dtype, gpu_target=arch
                    ).to_codegen_config()
                    name, code = _generate(cfg)
                    with _make_builder(cfg) as builder:
                        te_name, te_code = builder._generate_kernel_instance(
                            cfg["tile_config"], _trait_combo_from_cfg(cfg)
                        )
                    self.assertEqual((name, code), (te_name, te_code))
                    if arch == "gfx1250":
                        self.assertIn("GemmPipelineAgBgCrCompTDMV1", code)
                        self.assertIn("MxGemmPipelineProblem", code)
                        self.assertIn("ck_tile::TdmEpilogue<", code)
                    else:
                        self.assertIn("GemmPipelineAgBgCrCompAsync", code)
                        self.assertIn("ck_tile::CShuffleEpilogue<", code)

    def test_architecture_and_trait_rejections(self):
        from unified_mx_gemm_codegen import _validate
        from dataclasses import replace

        cfg = default_fp8_config("gfx1250")
        for changes in (
            {"gpu_target": "gfx1200"},
            {"pipeline": "mx_flatmm"},
            {"epilogue": "cshuffle"},
            {"persistent": True},
            {"pad_k": True},
            {"warp_m": 0},
            {"warp_tile_m": 32},
            {"scheduler": "interwave"},
        ):
            with self.subTest(changes=changes):
                invalid = replace(cfg, **changes)
                self.assertFalse(invalid.is_valid())
                with self.assertRaises(ValueError):
                    _validate(invalid.to_codegen_config())

    def test_gfx1250_ci_config_enumerates_real_kernels(self):
        from unified_mx_gemm_codegen import _load_mx_builder
        import tempfile

        config = (
            _DISP.parent
            / "tile_engine/ops/gemm/mx_gemm/configs/default_ci_config_gfx1250.json"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for dtype in ("fp8", "fp4"):
                builder = _load_mx_builder()(
                    "mx_gemm",
                    Path(tmp),
                    "gfx1250",
                    dtype,
                    "rcr",
                    config_json=str(config),
                )
                tiles = builder._get_tile_configs()
                traits = builder._generate_trait_combinations()
                self.assertEqual(len(tiles), 4)
                self.assertEqual(
                    traits,
                    [
                        (pipeline, "tdm", "intrawave", False, False, False, False)
                        for pipeline in ("comp_tdm", "comp_tdm_v2")
                    ],
                )

    def test_all_native_mx_pipeline_defaults_and_codegen(self):
        from unified_mx_gemm_codegen import (
            _generate,
            _make_builder,
            _trait_combo_from_cfg,
        )
        import contextlib
        import io

        pipelines = {
            "gfx950": {
                "comp_async": "GemmPipelineAgBgCrCompAsync",
                "comp_async_eight_waves": "GemmPipelineAgBgCrCompAsyncEightWaves",
                "weight_preshuffle": "MXGemmPreshufflePipelineAGmemBGmemCRegV1",
            },
            "gfx1250": {
                "comp_tdm": "GemmPipelineAgBgCrCompTDMV1",
                "comp_tdm_v2": "GemmPipelineAgBgCrCompTDMV2",
                "comp_async": "GemmPipelineAgBgCrCompAsync",
                "comp_async_eight_waves": "GemmPipelineAgBgCrCompAsyncEightWaves",
                "weight_preshuffle": "MXGemmPreshufflePipelineAGmemBGmemCRegV1",
            },
        }
        for arch, implementations in pipelines.items():
            for pipeline, implementation in implementations.items():
                for make_config in (default_fp4_config, default_fp8_config):
                    cfg = make_config(arch, pipeline)
                    with self.subTest(arch=arch, pipeline=pipeline, dtype=cfg.datatype):
                        self.assertTrue(cfg.is_valid())
                        config = cfg.to_codegen_config()
                        with contextlib.redirect_stdout(io.StringIO()):
                            name, code = _generate(config)
                            with _make_builder(config) as builder:
                                te_name, te_code = builder._generate_kernel_instance(
                                    config["tile_config"], _trait_combo_from_cfg(config)
                                )
                        self.assertEqual((name, code), (te_name, te_code))
                        self.assertIn(f"ck_tile::{implementation}<", code)
                        self.assertIn("MxGemmPipelineProblem", code)
                        self.assertIn(
                            "Preshuffle = true;"
                            if pipeline == "weight_preshuffle"
                            else "Preshuffle = false;",
                            code,
                        )

    def test_gfx1250_tdm_optional_warp_tiles(self):
        import contextlib
        import io
        from dataclasses import replace
        from unified_mx_gemm_codegen import (
            _generate,
            _make_builder,
            _trait_combo_from_cfg,
        )

        for pipeline in ("comp_tdm", "comp_tdm_v2"):
            for make_config, warp_n in (
                (default_fp4_config, 16),
                (default_fp4_config, 32),
                (default_fp8_config, 32),
            ):
                cfg = replace(
                    make_config("gfx1250", pipeline), warp_tile_m=32, warp_tile_n=warp_n
                )
                with self.subTest(pipeline=pipeline, dtype=cfg.datatype, warp_n=warp_n):
                    self.assertTrue(cfg.is_valid())
                    config = cfg.to_codegen_config()
                    with contextlib.redirect_stdout(io.StringIO()):
                        name, code = _generate(config)
                        with _make_builder(config) as builder:
                            builder.config["tile_config"] = {
                                key: {"values": [value]}
                                for key, value in config["tile_config"].items()
                            }
                            builder.config["trait_config"] = {
                                key: {"values": [config[key]]}
                                for key in (
                                    "pipeline",
                                    "epilogue",
                                    "scheduler",
                                    "pad_m",
                                    "pad_n",
                                    "pad_k",
                                    "persistent",
                                )
                            }
                            sampled = builder._get_sampled_kernel_list()
                            self.assertEqual(len(sampled), 1)
                            self.assertEqual(
                                sampled[0]["tile_config"], config["tile_config"]
                            )
                            native = builder._generate_kernel_instance(
                                config["tile_config"], _trait_combo_from_cfg(config)
                            )
                    self.assertEqual((name, code), native)
                    self.assertIn(f"_32x{warp_n}x128", name)
                    self.assertIn("WarpTileM = 32;", code)
                    self.assertIn(f"WarpTileN = {warp_n};", code)
                    self.assertIn("MxGemmPipelineProblem", code)

    def test_32x32_rejected_outside_gfx1250_tdm(self):
        from dataclasses import replace
        from unified_mx_gemm_codegen import _validate

        for arch in ("gfx950", "gfx1250"):
            for pipeline in (
                "comp_async",
                "comp_async_eight_waves",
                "weight_preshuffle",
            ):
                for make_config in (default_fp4_config, default_fp8_config):
                    cfg = replace(
                        make_config(arch, pipeline), warp_tile_m=32, warp_tile_n=32
                    )
                    with self.subTest(arch=arch, pipeline=pipeline, dtype=cfg.datatype):
                        self.assertFalse(cfg.is_valid())
                        diagnostic = (
                            "gfx950:.*16, 16, 128" if arch == "gfx950" else arch
                        )
                        with self.assertRaisesRegex(ValueError, diagnostic):
                            _validate(cfg.to_codegen_config())

    def test_fp4_32x16_rejected_on_gfx950(self):
        from dataclasses import replace
        from unified_mx_gemm_codegen import _validate

        cfg = replace(default_fp4_config("gfx950"), warp_tile_m=32)
        self.assertFalse(cfg.is_valid())
        with self.assertRaisesRegex(ValueError, "gfx950:.*16, 16, 128"):
            _validate(cfg.to_codegen_config())

    def test_pipeline_architecture_and_tile_rejections(self):
        from dataclasses import replace
        from unified_mx_gemm_codegen import _validate

        invalid = [
            replace(default_fp8_config("gfx1250", "comp_async"), warp_m=1),
            default_fp8_config("gfx950", "comp_tdm_v2"),
            replace(default_fp8_config("gfx1250", "weight_preshuffle"), tile_k=128),
            replace(default_fp4_config("gfx950", "comp_async"), tile_m=192, tile_n=512),
            replace(
                default_fp8_config("gfx950", "comp_async"),
                tile_m=64,
                tile_n=256,
                tile_k=256,
            ),
            replace(default_fp8_config("gfx950", "comp_async_eight_waves"), warp_m=2),
            replace(default_fp4_config("gfx950", "comp_async_eight_waves"), tile_n=384),
            replace(
                default_fp4_config("gfx950", "comp_async_eight_waves"),
                tile_n=512,
                tile_k=256,
            ),  # Native LDS allocation is 168960 bytes, above gfx950's 163840.
            replace(default_fp4_config("gfx950", "comp_async_eight_waves"), tile_k=384),
            replace(default_fp8_config("gfx950", "weight_preshuffle"), warp_m=2),
            replace(default_fp4_config("gfx950", "weight_preshuffle"), tile_n=256),
            replace(default_fp8_config("gfx950", "weight_preshuffle"), tile_k=128),
            replace(default_fp8_config("gfx1250", "comp_tdm_v2"), persistent=True),
            replace(default_fp8_config("gfx1250", "comp_tdm_v2"), pad_k=True),
            replace(default_fp8_config("gfx1250", "comp_tdm_v2"), epilogue="cshuffle"),
        ]
        for cfg in invalid:
            with self.subTest(cfg=cfg):
                self.assertFalse(cfg.is_valid())
                with self.assertRaises(ValueError):
                    _validate(cfg.to_codegen_config())

    def test_gfx1250_default_covers_both_tdm_pipelines(self):
        from collections import Counter
        from unified_mx_gemm_codegen import _load_mx_builder
        import tempfile

        config = (
            _DISP.parent
            / "tile_engine/ops/gemm/mx_gemm/configs/default_config_gfx1250.json"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for dtype in ("fp4", "fp8"):
                builder = _load_mx_builder()(
                    "mx_gemm", Path(tmp), "gfx1250", dtype, "rcr", str(config)
                )
                kernels = builder._get_sampled_kernel_list()
                self.assertEqual(
                    Counter(k["trait_combo"][0] for k in kernels),
                    {"comp_tdm": 32, "comp_tdm_v2": 32},
                )

    def test_benchmark_metadata_preserves_pipeline_names(self):
        from mx_gemm_benchmark import MxGemmBenchmark
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            benchmark = MxGemmBenchmark(tmp)
            for arch, pipelines in (
                (
                    "gfx950",
                    ("comp_async", "comp_async_eight_waves", "weight_preshuffle"),
                ),
                (
                    "gfx1250",
                    (
                        "comp_tdm",
                        "comp_tdm_v2",
                        "comp_async",
                        "comp_async_eight_waves",
                        "weight_preshuffle",
                    ),
                ),
            ):
                for pipeline in pipelines:
                    cfg = default_fp8_config(arch, pipeline)
                    info = benchmark.extract_kernel_info(
                        Path(tmp) / ("benchmark_" + cfg.name)
                    )
                    with self.subTest(pipeline=pipeline):
                        self.assertEqual(info["pipeline"], pipeline)
                        self.assertEqual(info["scheduler"], "intrawave")
                        self.assertEqual(
                            info["epilogue"],
                            "tdm"
                            if pipeline in ("comp_tdm", "comp_tdm_v2")
                            else "cshuffle",
                        )


class TestMxLdsCapacity(unittest.TestCase):
    def test_tdm_output_lds_boundary(self):
        for pipeline in ("comp_tdm", "comp_tdm_v2"):
            for factory in (mx.default_fp4_config, mx.default_fp8_config):
                for n, expected in ((320, True), (352, False), (512, False)):
                    cfg = replace(
                        factory("gfx1250", pipeline), tile_m=512, tile_n=n, tile_k=128
                    )
                    with self.subTest(pipeline=pipeline, dtype=cfg.datatype, n=n):
                        self.assertEqual(cfg.is_valid(), expected)
                        if expected:
                            codegen._validate(cfg.to_codegen_config())
                        else:
                            with self.assertRaises(ValueError):
                                codegen._validate(cfg.to_codegen_config())

    def test_tile_engine_capacity_matches_dispatcher(self):
        from unified_mx_gemm_codegen import _load_mx_builder
        from arch_specs_generated import LDS_TOTAL_CAPACITY_BY_ARCH

        _load_mx_builder()
        from gemm_validation_utils import LDS_SIZE_MAP

        self.assertEqual(LDS_SIZE_MAP["gfx1250"], 320 * 1024)
        for arch, capacity in LDS_SIZE_MAP.items():
            with self.subTest(arch=arch):
                self.assertEqual(capacity, LDS_TOTAL_CAPACITY_BY_ARCH[arch])

    def test_all_mx_pipelines_use_gfx1250_capacity(self):
        from dataclasses import replace
        from unified_mx_gemm_codegen import _validate
        from gemm_validation_utils import is_tile_config_valid, validate_lds_capacity

        # Each tile needs more than 64 KiB but fits in gfx1250's 320 KiB,
        # including both buffers and async descriptor padding.
        for pipeline in (
            "comp_tdm",
            "comp_tdm_v2",
            "comp_async",
            "comp_async_eight_waves",
            "weight_preshuffle",
        ):
            for make_config in (default_fp4_config, default_fp8_config):
                cfg = replace(
                    make_config("gfx1250", pipeline),
                    tile_m=256,
                    tile_n=512 if pipeline == "weight_preshuffle" else 256,
                    tile_k=512 if make_config == default_fp4_config else 256,
                )
                for factor, expected in ((1, True), (4, False)):
                    candidate = replace(cfg, tile_k=cfg.tile_k * factor)
                    with self.subTest(
                        pipeline=pipeline, dtype=cfg.datatype, factor=factor
                    ):
                        self.assertEqual(candidate.is_valid(), expected)
                        if expected:
                            _validate(candidate.to_codegen_config())
                        else:
                            with self.assertRaises(ValueError):
                                _validate(candidate.to_codegen_config())
                        for arch in ("gfx1250", "gfx1250:xnack-"):
                            valid, error = validate_lds_capacity(
                                candidate.tile_m,
                                candidate.tile_n,
                                candidate.tile_k,
                                cfg.datatype,
                                cfg.datatype,
                                pipeline,
                                arch,
                            )
                            self.assertEqual(valid, expected, error)
                            self.assertEqual(
                                is_tile_config_valid(
                                    candidate.tile_m,
                                    candidate.tile_n,
                                    candidate.tile_k,
                                    cfg.warp_m,
                                    cfg.warp_n,
                                    cfg.warp_k,
                                    16,
                                    16,
                                    128,
                                    cfg.datatype,
                                    cfg.datatype,
                                    "fp16",
                                    pipeline,
                                    "rcr",
                                    arch,
                                    "mx_gemm",
                                ),
                                expected,
                            )

    def test_tdm_padding_is_included_at_capacity_boundary(self):
        from dataclasses import replace
        from unified_mx_gemm_codegen import _validate
        from gemm_validation_utils import validate_lds_capacity

        for pipeline in ("comp_tdm", "comp_tdm_v2"):
            for make_config in (default_fp4_config, default_fp8_config):
                for n, expected in ((320, True), (352, False)):
                    cfg = replace(
                        make_config("gfx1250", pipeline),
                        tile_m=256,
                        tile_n=n,
                        tile_k=512 if make_config == default_fp4_config else 256,
                    )
                    with self.subTest(pipeline=pipeline, dtype=cfg.datatype, n=n):
                        # Both raw tiles fit. With padding, the two buffers
                        # need 313280 bytes for N=320 and 330688 for N=352.
                        self.assertEqual(cfg.is_valid(), expected)
                        if expected:
                            _validate(cfg.to_codegen_config())
                        else:
                            with self.assertRaises(ValueError):
                                _validate(cfg.to_codegen_config())
                        for arch in ("gfx1250", "gfx1250:xnack-"):
                            valid, error = validate_lds_capacity(
                                cfg.tile_m,
                                cfg.tile_n,
                                cfg.tile_k,
                                cfg.datatype,
                                cfg.datatype,
                                pipeline,
                                arch,
                            )
                            self.assertEqual(valid, expected, error)

    def test_other_arch_double_buffer_boundary_and_unknown_arch(self):
        from unified_mx_gemm_codegen import _load_mx_builder

        _load_mx_builder()
        from gemm_validation_utils import validate_lds_capacity

        for pipeline in ("comp_tdm", "comp_tdm_v2"):
            for arch, single_buffer_bytes in (
                ("gfx950", 80 * 1024),
                ("gfx942", 32 * 1024),
                ("unknown", 32 * 1024),
            ):
                for extra, expected in ((0, True), (1, False)):
                    with self.subTest(pipeline=pipeline, arch=arch, extra=extra):
                        # FP8: (M + N) * K bytes per buffer, two buffers.
                        valid, error = validate_lds_capacity(
                            64,
                            single_buffer_bytes // 256 - 64 + extra,
                            256,
                            "fp8",
                            "fp8",
                            pipeline,
                            arch,
                        )
                        self.assertEqual(valid, expected, error)


class TestMxBuildEntryPoints(unittest.TestCase):
    def test_direct_tile_engine_listing_without_pythonpath(self):
        mx_dir = _CK / "tile_engine/ops/gemm/mx_gemm"
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as tmp:
            for cwd in (mx_dir, Path(tmp)):
                with self.subTest(cwd=cwd):
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(mx_dir / "mx_gemm_instance_builder.py"),
                            "--working_path",
                            tmp,
                            "--gpu_target",
                            "gfx1250:xnack-",
                            "--datatype",
                            "fp8",
                            "--layout",
                            "rcr",
                            "--list_kernels",
                            "--config_json",
                            str(mx_dir / "configs/default_ci_config_gfx1250.json"),
                        ],
                        cwd=cwd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertEqual(
                        (Path(tmp) / "mx_gemm_kernel_count.txt").read_text(), "8"
                    )

    def test_suffixed_targets_match_bare_codegen_and_defaults(self):
        for arch, target in (
            ("gfx950", "gfx950:sramecc+:xnack-"),
            ("gfx1250", "gfx1250:xnack-"),
        ):
            for pipeline in (
                None,
                "comp_async",
                "comp_async_eight_waves",
                "weight_preshuffle",
            ):
                with self.subTest(arch=arch, pipeline=pipeline):
                    bare = mx.default_fp8_config(arch, pipeline)
                    suffixed = mx.default_fp8_config(target, pipeline)
                    self.assertEqual(
                        bare.to_codegen_config(), suffixed.to_codegen_config()
                    )
                    # Bypass factory normalization to exercise direct config/codegen callers.
                    raw_config = replace(bare, gpu_target=target)
                    self.assertEqual(raw_config._fallback_name(), bare._fallback_name())
                    raw = bare.to_codegen_config()
                    raw["gpu_target"] = target
                    self.assertEqual(
                        codegen._generate(raw),
                        codegen._generate(bare.to_codegen_config()),
                    )
                    self.assertEqual(codegen.kernel_name(raw), bare.name)
                    self.assertEqual(raw["gpu_target"], target)

    def test_detection_and_setup_normalize_target_suffixes(self):
        for arch, target in (
            ("gfx950", "gfx950:sramecc+:xnack-"),
            ("gfx1250", "gfx1250:xnack-"),
        ):
            with self.subTest(arch=arch):
                with patch(
                    "mx_gemm_utils.subprocess.check_output",
                    return_value=f"Name: {target}\n",
                ):
                    self.assertEqual(mx._get_arch(), arch)
                for explicit in (None, target):
                    configs = [
                        replace(mx.default_fp8_config(arch), gpu_target=target),
                        mx.default_fp8_config(arch),
                    ]
                    with (
                        tempfile.TemporaryDirectory() as tmp,
                        patch(
                            "mx_gemm_utils._compile_kernel", return_value=True
                        ) as compile_kernel,
                    ):
                        results = mx.setup_multiple_mx_gemm_dispatchers(
                            configs, Path(tmp), gfx_arch=explicit, parallel=False
                        )
                        self.assertEqual(results[0], results[1])
                        self.assertIsNotNone(results[0])
                        self.assertEqual(compile_kernel.call_count, 1)
                        self.assertEqual(compile_kernel.call_args.args[2], arch)
                        self.assertTrue(all(cfg.gpu_target == arch for cfg in configs))
        with self.assertRaisesRegex(ValueError, "one architecture"):
            mx.setup_multiple_mx_gemm_dispatchers(
                [
                    replace(
                        mx.default_fp8_config("gfx950"), gpu_target="gfx950:xnack-"
                    ),
                    replace(
                        mx.default_fp8_config("gfx1250"), gpu_target="gfx1250:xnack-"
                    ),
                ]
            )

    def test_standalone_compiler_uses_arch_feature_definitions(self):
        for arch in ("gfx950", "gfx1250"):
            with (
                self.subTest(arch=arch),
                patch("mx_gemm_utils._mx_codegen_flags", return_value=()),
                patch("mx_gemm_utils.subprocess.run") as run,
            ):
                run.return_value.returncode = 0
                self.assertTrue(
                    mx._compile_kernel(Path("kernel.hpp"), Path("kernel.so"), arch)
                )
                command = run.call_args.args[0]
                for flag in arch_feature_defines(arch) + unified_framework_flags(arch):
                    self.assertIn(flag, command)
                self.assertIn(f"--offload-arch={arch}", command)
                self.assertIn(f'-DGFX_ARCH="{arch}"', command)


_MX_TE = _CK / "tile_engine" / "ops" / "gemm"
_MX_CONFIGS = _MX_TE / "mx_gemm" / "configs"


class TestSweepExpansion(unittest.TestCase):
    """expand_mx_sweep must run exactly the Old-TE kernel list of a sweep JSON."""

    def _old_te_names(self, cfg, arch, dtype):
        with tempfile.TemporaryDirectory() as work_dir:
            builder = codegen._load_mx_builder()(
                "mx_gemm", work_dir, arch, dtype, "rcr", config_json=str(cfg)
            )
            return [k["name"] for k in builder._get_sampled_kernel_list()]

    def test_names_match_old_te(self):
        for arch in ("gfx950", "gfx1250"):
            for dtype in ("fp4", "fp8"):
                for cfg in (
                    _MX_CONFIGS / f"bridge_ci_config_{arch}.json",
                    _MX_CONFIGS / "default_ci_config.json",
                ):
                    with self.subTest(arch=arch, dtype=dtype, cfg=cfg.name):
                        got = [c.name for c in mx.expand_mx_sweep(cfg, arch, dtype)]
                        self.assertEqual(got, self._old_te_names(cfg, arch, dtype))

    def test_bridge_ci_configs_cover_every_pipeline(self):
        # Every pipeline of the arch that takes the type: comp_tdm_ring runs fp6 only, and fp6
        # runs on the gfx1250 TDM pipelines only.
        gfx1250 = set(codegen.GEMM_MX_PIPELINES_BY_ARCH["gfx1250"])
        fp6 = {"comp_tdm", "comp_tdm_v2", "comp_tdm_scheduled", "comp_tdm_ring"}
        for arch, dtype, want in (
            ("gfx950", "fp4", set(codegen.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])),
            ("gfx950", "fp8", set(codegen.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])),
            ("gfx1250", "fp4", gfx1250 - {"comp_tdm_ring"}),
            ("gfx1250", "fp6", fp6),
            ("gfx1250", "fp8", gfx1250 - {"comp_tdm_ring"}),
        ):
            cfgs = mx.expand_mx_sweep(
                _MX_CONFIGS / f"bridge_ci_config_{arch}.json", arch, dtype
            )
            self.assertEqual({c.pipeline for c in cfgs}, want, f"{arch} {dtype}")
        self.assertTrue(fp6 <= gfx1250)

    def test_max_instances_caps_the_sweep(self):
        cfg = _MX_CONFIGS / "default_config.json"
        got = mx.expand_mx_sweep(cfg, "gfx950", "fp4", max_instances=5, seed=1)
        self.assertEqual(len(got), 5)

    def test_missing_config_raises(self):
        with self.assertRaises(FileNotFoundError):
            mx.expand_mx_sweep(_MX_CONFIGS / "no_such.json", "gfx950", "fp4")

    def test_example_problems_fit_every_ci_tile(self):
        problems = json.loads((_MX_CONFIGS / "example_problems.json").read_text())
        for arch in ("gfx950", "gfx1250"):
            cfgs = mx.expand_mx_sweep(
                _MX_CONFIGS / f"bridge_ci_config_{arch}.json", arch, "fp4"
            )
            for p in problems["problems"]:
                for c in cfgs:
                    self.assertEqual(
                        (p["M"] % c.tile_m, p["N"] % c.tile_n, p["K"] % c.tile_k),
                        (0, 0, 0),
                        f"{p} vs {c.name}",
                    )


class TestSweepWorker(unittest.TestCase):
    """run_one_mx_gemm_kernel.py verdicts, with the ctypes lib replaced by a
    host model of an exact kernel."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(_MX_TE))
        import run_one_mx_gemm_kernel

        cls.worker = run_one_mx_gemm_kernel

    def _run(
        self,
        run_impl,
        dtype="fp4",
        init="grid",
        c_dtype="fp16",
        K=128,
        pad_k="storage",
        run_k=None,
    ):
        class FakeRunner(mx.GpuMxGemmRunner):
            def __init__(self, so_path, dtype="fp8", arch=None, c_dtype="fp16"):
                self.dtype, self.arch, self.c_dtype = dtype, arch, c_dtype

            kernel_name = "fake"
            run = run_impl

            def run_k(self, M, N, K):
                return run_k

        self.worker._inputs.clear()
        item = {
            "so_path": "x.so",
            "kernel_name": "k",
            "problem": {"M": 64, "N": 32, "K": K},
        }
        with (
            patch.object(self.worker, "GpuMxGemmRunner", FakeRunner),
            patch("builtins.print") as out,
        ):
            self.worker._run_one(
                0,
                item,
                dtype,
                "gfx950",
                True,
                0.125 if c_dtype == "fp8" else 2e-2,
                init,
                c_dtype,
                pad_k,
            )
        return json.loads(out.call_args[0][0])

    def test_trig_codes_match_example_56(self):
        # Example 56's e2m1_rne, line for line.
        mid = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

        def e2m1_rne(x):
            a, code = abs(x), 7
            for c, m in enumerate(mid):
                if a < m:
                    code = c
                    break
                if not a > m:
                    code = c if c % 2 == 0 else c + 1
                    break
            return (8 if math.copysign(1.0, x) < 0 else 0) | code

        K = 256
        for use_cos, f in ((False, math.sin), (True, math.cos)):
            data, scales = self.worker._trig_fp4(
                np.random.default_rng(0), 3, K, use_cos
            )
            self.assertEqual(data.shape, (3, K // 2))
            self.assertTrue(((scales >= 124) & (scales <= 130)).all())
            for r in range(3):
                for k in range(K):
                    x = float(np.float32(f(float(r * K + k))))
                    got = (int(data[r, k // 2]) >> (4 * (k % 2))) & 15
                    self.assertEqual(got, e2m1_rne(x), (use_cos, r, k))

    def test_trig_exact_kernel_verifies(self):
        def run(self, prob, a, b, sa, sb):
            a_deq = mx.dequantize_fp4_packed(a, prob.K)
            b_deq = mx.dequantize_fp4_packed(b, prob.K).T
            c = mx_gemm_reference(a_deq, b_deq, sa, sb, prob)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        res = self._run(run, init="trig")
        self.assertTrue(res["ok"] and res["verified"], res)

    def test_trig_rejects_fp8(self):
        res = self._run(lambda *a: None, dtype="fp8", init="trig")
        self.assertFalse(res["ok"])
        self.assertIn("fp4 only", res["error"])

    def test_exact_kernel_verifies_with_random_scales(self):
        cache = self.worker._inputs

        def run(self, prob, a, b, sa, sb):
            a_deq, b_deq = next(iter(cache.values()))[:2]
            c = mx_gemm_reference(a_deq, b_deq, sa, sb, prob)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        res = self._run(run)
        self.assertTrue(res["ok"] and res["verified"], res)
        self.assertGreater(len(np.unique(next(iter(cache.values()))[4])), 1)
        self.assertAlmostEqual(res["tflops"], 2 * 64 * 32 * 128 / 0.5e9)

    def test_wrong_kernel_mismatches(self):
        def run(self, prob, a, b, sa, sb):
            c = np.ones((prob.M, prob.N), dtype=np.float16)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        res = self._run(run)
        self.assertTrue(res["ok"])
        self.assertFalse(res["verified"])

    def test_random_fp6_inputs(self):
        # Example 56's FP6 bench data: every code's exponent top bit clear, scales 2^-3..2^3,
        # ceil(K / 32) of them; --verify dequantizes the packed rows.
        rng = np.random.default_rng(7)
        data, scales = self.worker._random_fp6(rng, 5, 80)
        self.assertEqual((data.shape, scales.shape), ((5, 60), (5, 3)))
        values = mx.dequantize_fp6_packed(data, 80)
        self.assertLessEqual(float(np.abs(values).max()), 1.875)
        self.assertGreater(len(np.unique(values)), 16)
        self.assertTrue(np.all((scales >= 124) & (scales <= 130)))
        cache = self.worker._inputs

        def run(self, prob, a, b, sa, sb):
            a_deq = mx.dequantize_fp6_packed(a, prob.K)
            b_deq = mx.dequantize_fp6_packed(b, prob.K).T
            c = mx_gemm_reference(a_deq, b_deq, sa, sb, prob)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        res = self._run(run, dtype="fp6", init="random")
        self.assertTrue(res["ok"] and res["verified"], res)
        self.assertEqual(next(iter(cache.values()))[2].shape, (64, 96))
        res = self._run(lambda *a: None, dtype="fp4", init="random")
        self.assertIn("fp6 only", res["error"])

    def test_fp8_c_checks_every_element(self):
        # An fp8 C passes within one e4m3 step per element, with scales that keep it under 448;
        # three steps off on one element near 2 fails, though the global max_rel stays small.
        cache = self.worker._inputs

        def reference(prob, sa, sb):
            a_deq, b_deq = next(iter(cache.values()))[:2]
            return mx_gemm_reference(a_deq, b_deq, sa, sb, prob, c_dtype="fp8")

        def exact(self, prob, a, b, sa, sb):
            return mx.MxGemmResult(
                C=reference(prob, sa, sb), time_ms=0.5, kernel_name="k"
            )

        def off(self, prob, a, b, sa, sb):
            c = reference(prob, sa, sb).copy()
            i = np.unravel_index(np.argmin(np.abs(np.abs(c) - 2.0)), c.shape)
            c[i] += 3 * np.exp2(np.floor(np.log2(np.abs(c[i]))) - 3)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="k")

        res = self._run(exact, c_dtype="fp8")
        self.assertTrue(res["ok"] and res["verified"], res)
        self.assertLess(np.max(np.abs(reference(*self._last_scales()))), 448.0)
        res = self._run(off, c_dtype="fp8")
        self.assertTrue(res["ok"], res)
        self.assertLess(res["max_rel"], 0.125)
        self.assertFalse(res["verified"])

    def _last_scales(self):
        _, _, _, _, sa, sb, _ = next(iter(self.worker._inputs.values()))
        return mx.MxGemmProblem(64, 32, 128), sa, sb

    def test_unsupported_shape_is_skipped_not_failed(self):
        def run(self, prob, a, b, sa, sb):
            raise RuntimeError("dispatcher_run_mx_gemm rc=-2 (unsupported)")

        res = self._run(run)
        self.assertTrue(res["skipped"])
        self.assertFalse(res["ok"])

    def test_k_tails_reach_the_kernel(self):
        # K need only be whole storage elements: an fp8 K of 33, an fp4 K of 90 and an fp6 K of
        # 48 run as given (the library decides), with ceil(K / 32) scales.
        cache = self.worker._inputs
        scale_shapes = []

        def run(runner, prob, a, b, sa, sb):
            a_deq, b_deq = next(iter(cache.values()))[:2]
            scale_shapes.append(sa.shape)
            c = mx_gemm_reference(a_deq, b_deq, sa, sb, prob)
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        for dtype, K in (("fp8", 33), ("fp4", 90), ("fp6", 48)):
            with self.subTest(dtype=dtype, K=K):
                res = self._run(run, dtype=dtype, K=K)
                self.assertTrue(res["ok"] and res["verified"], res)
                self.assertEqual(scale_shapes[-1], (64, -(-K // 32)))
                self.assertEqual(res["run_k"], K)

    def test_padding_modes(self):
        # storage pads a K the type cannot store (fp6 24 -> 32, fp4 91 -> 92); kernel pads to the
        # library's run_k, or reports the kernel skipped when padding cannot help. The padded
        # product is the problem's: the kernel model computes it from the padded rows.
        def padded_kernel(runner, prob, a, b, sa, sb):
            deq = {"fp6": mx.dequantize_fp6_packed, "fp4": mx.dequantize_fp4_packed}[
                runner.dtype
            ]
            full = MxGemmProblem(prob.M, prob.N, prob.run_k, k_multiple=1)
            c = mx_gemm_reference(
                deq(a, prob.run_k), deq(b, prob.run_k).T, sa, sb, full
            )
            return mx.MxGemmResult(C=c, time_ms=0.5, kernel_name="fake")

        for dtype, K, pad_k, run_k, want in (
            ("fp6", 24, "storage", None, 32),
            ("fp4", 91, "storage", None, 92),
            ("fp6", 24, "kernel", 128, 128),
        ):
            with self.subTest(dtype=dtype, K=K, pad_k=pad_k):
                res = self._run(
                    padded_kernel, dtype=dtype, K=K, pad_k=pad_k, run_k=run_k
                )
                self.assertTrue(res["ok"] and res["verified"], res)
                self.assertEqual(res["run_k"], want)
                self.assertAlmostEqual(res["tflops"], 2 * 64 * 32 * K / 0.5e9)
        res = self._run(padded_kernel, dtype="fp6", K=24, pad_k="kernel", run_k=-2)
        self.assertTrue(res["skipped"])
        self.assertIn("padding K", res["error"])

    def test_padded_bench_inputs_are_zero_past_k(self):
        # The fp4 trig and fp6 random inputs at a padded K: zero past K, ceil(run_k / 32) scales.
        rng = np.random.default_rng(3)
        data, scales = self.worker._random_fp6(rng, 4, 104, run_k=112)
        self.assertEqual((data.shape, scales.shape), ((4, 84), (4, 4)))
        values = mx.dequantize_fp6_packed(data, 112)
        self.assertFalse(values[:, 104:].any())
        self.assertTrue(values[:, :104].any())
        data, scales = self.worker._trig_fp4(rng, 4, 90, False, run_k=128)
        self.assertEqual((data.shape, scales.shape), ((4, 64), (4, 4)))
        same, _ = self.worker._trig_fp4(rng, 4, 90, False)
        values = mx.dequantize_fp4_packed(data, 128)
        self.assertFalse(values[:, 90:].any())
        self.assertTrue(
            np.array_equal(values[:, :90], mx.dequantize_fp4_packed(same, 90))
        )


class TestPaddedK(unittest.TestCase):
    """The problem's own K against the K a kernel runs: zero padding in the inputs, the
    reference and the TFLOPS of the problem's K, the worker's padding modes and the run_k
    CSV column."""

    def test_problem_run_k(self):
        p = MxGemmProblem(4, 8, 24, k_multiple=16, run_k=32)
        self.assertEqual((p.K, p.run_k, p.scale_k, p.run_scale_k), (24, 32, 1, 1))
        self.assertEqual(p.flops, 2 * 4 * 8 * 24)
        self.assertEqual(
            MxGemmProblem(4, 8, 520, k_multiple=16, run_k=528).run_scale_k, 17
        )
        self.assertEqual(MxGemmProblem(4, 8, 64).run_k, 64)
        for kw in (dict(run_k=16), dict(run_k=40)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                MxGemmProblem(4, 8, 24, k_multiple=16, **kw)
        self.assertEqual(
            [mx.storage_k(k, t) for k, t in ((24, "fp6"), (91, "fp4"), (33, "fp8"))],
            [32, 92, 33],
        )

    def test_zero_past_k(self):
        # Every value from K on becomes code 0, those before it stay, for each packing.
        rng = np.random.default_rng(5)
        grid = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], np.float32)
        for dtype, run_k, K, quant, deq in (
            ("fp8", 40, 33, quantize_fp8, lambda b, k: dequantize_fp8(b)),
            ("fp4", 48, 37, quantize_fp4_packed, dequantize_fp4_packed),
            ("fp6", 48, 37, mx.quantize_fp6_packed, mx.dequantize_fp6_packed),
            ("fp6", 112, 104, mx.quantize_fp6_packed, mx.dequantize_fp6_packed),
        ):
            with self.subTest(dtype=dtype, K=K):
                values = rng.choice(grid, size=(3, run_k)).astype(np.float32)
                rows = mx.zero_past_k(quant(values), dtype, K)
                got = deq(rows, run_k)
                self.assertTrue(np.array_equal(got[:, :K], values[:, :K]))
                self.assertFalse(got[:, K:].any())

    def test_inputs_and_reference_of_a_padded_k(self):
        # A and B run at run_k with zeros past K; the full padded product equals the reference of
        # the problem's K, whose scale columns past ceil(K / 32) are ignored.
        runner = mx.GpuMxGemmRunner.__new__(mx.GpuMxGemmRunner)
        runner.c_dtype = "fp16"
        for dtype, deq in (
            ("fp6", mx.dequantize_fp6_packed),
            ("fp4", dequantize_fp4_packed),
            ("fp8", lambda b, k: dequantize_fp8(b)),
        ):
            with self.subTest(dtype=dtype):
                runner.dtype = dtype
                prob = MxGemmProblem(8, 6, 24, k_multiple=1, run_k=80)
                a_deq, b_deq, a, b, sa, sb = runner.make_inputs(prob, seed=2)
                self.assertEqual((a_deq.shape, b_deq.shape), ((8, 24), (24, 6)))
                self.assertEqual((sa.shape, sb.shape), ((8, 3), (6, 3)))
                a_run, b_run = deq(a, 80), deq(b, 80)
                self.assertFalse(a_run[:, 24:].any() or b_run[:, 24:].any())
                sa[:] = np.random.default_rng(1).integers(124, 130, sa.shape)
                sb[:] = np.random.default_rng(2).integers(124, 130, sb.shape)
                full = mx_gemm_reference(
                    a_run, b_run.T, sa, sb, MxGemmProblem(8, 6, 80, k_multiple=1)
                )
                ref = mx_gemm_reference(a_deq, b_deq, sa, sb, prob)
                self.assertTrue(np.array_equal(full, ref))

    def test_library_call_runs_run_k(self):
        # The library is called with run_k and buffers of run_k; short ones are refused first,
        # C by the bytes of the library's C type (bf16 here), not by its element count.
        calls = []

        class FakeCdll:
            def dispatcher_get_kernel_name(self):
                return b"mx_gemm_fp6_rcr_comp_tdm_scheduled_tdm_intrawave_64x64x128_cbf16_c1x1"

            def dispatcher_run_mx_gemm(self, *args):
                calls.append(args[5:9])
                return 0

        lib = mx.MxGemmDispatcherLib.__new__(mx.MxGemmDispatcherLib)
        lib._lib, lib._dtype, lib._arch = FakeCdll(), "fp6", "gfx1250"
        prob = MxGemmProblem(4, 8, 24, k_multiple=16, run_k=48)
        c = np.zeros((4, 8), np.uint16)
        a, b = np.zeros((4, 36), np.uint8), np.zeros((8, 36), np.uint8)
        sa, sb = np.zeros((4, 2), np.uint8), np.zeros((8, 2), np.uint8)
        lib.run(a, b, c, sa, sb, prob)
        self.assertEqual(calls, [(4, 8, 48, 1)])
        for short, args in (
            ("scale_a", (a, b, c, sa[:, :1], sb)),
            ("A", (a[:, :18], b, c, sa, sb)),
            ("C", (a, b, c[:, :4].copy(), sa, sb)),
            ("C", (a, b, np.zeros((4, 8), np.uint8), sa, sb)),
        ):
            with self.subTest(short=short), self.assertRaisesRegex(ValueError, short):
                lib.run(*args, prob)
        self.assertEqual(len(calls), 1)

    @unittest.skipUnless(
        mx._hipcc_accepts(("--offload-arch=gfx1250", "-x", "hip")),
        "requires a hipcc that compiles for gfx1250",
    )
    def test_library_run_k(self):
        # dispatcher_mx_run_k of built libraries (host code, no device): FP6 comp_tdm takes every
        # K of whole packs; an FP6 comp_tdm_scheduled instance with tile_k 256 and tail_steps 1
        # takes a K whose tail is 1 to 128 values; gfx1250 comp_async takes whole 128-wide tiles;
        # an FP6 comp_tdm_ring instance without a K tail takes whole periods of 2048, 8 K tiles.
        fp6 = dict(datatype="fp6", gpu_target="gfx1250", warp_tile_m=16, warp_tile_n=16)
        cases = {
            "tdm": (
                MxGemmKernelConfig(pipeline="comp_tdm", **fp6),
                {24: 32, 520: 528, 1840: 1840},
            ),
            "scheduled": (
                MxGemmKernelConfig(
                    pipeline="comp_tdm_scheduled",
                    c_datatype="bf16",
                    tile_m=64,
                    tile_k=256,
                    tuning={"cluster_dim": (1, 1), "tail_steps": 1},
                    **fp6,
                ),
                {24: 32, 200: 272, 256: 272, 65536: 65552},
            ),
            "async": (
                default_fp8_config("gfx1250", "comp_async"),
                {24: 128, 520: 640, 1840: 1920},
            ),
            "ring": (
                MxGemmKernelConfig(
                    pipeline="comp_tdm_ring",
                    c_datatype="bf16",
                    tile_k=256,
                    tuning={"cluster_dim": (1, 1)},
                    **fp6,
                ),
                {24: 2048, 1000: 2048, 2048: 2048, 2064: 4096},
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            libs = mx.setup_multiple_mx_gemm_dispatchers(
                [cfg for cfg, _ in cases.values()], output_dir=Path(tmp)
            )
            for (name, (_, want)), so in zip(cases.items(), libs):
                with self.subTest(name=name):
                    self.assertIsNotNone(so)
                    lib = mx.MxGemmDispatcherLib(so)
                    got = {k: lib.run_k(128, 2048, k) for k in want}
                    self.assertEqual(got, want)
                    self.assertEqual(lib.run_k(0, 2048, 24), -1)

    def test_extra_csv_fields(self):
        # The shared runner copies the named result keys into its rows, and only those.
        import gemm_full_benchmark as gfb

        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker.py"
            worker.write_text(
                "import json, sys\n"
                "sys.stdin.read()\n"
                'print(json.dumps({"idx": 0, "ok": True, "ms": 1.0, "tflops": 2.0, '
                '"non_zero": 1, "run_k": 32}))\n'
            )

            class Cfg:
                name = "k"

            args = type(
                "A", (), {"verify": False, "verify_tol": 0.02, "kernel_timeout": 60}
            )
            unit = (0, {"M": 1, "N": 2, "K": 24}, [(0, Cfg(), "x.so")])
            for fields, want in (((), None), (("run_k",), 32)):
                with self.subTest(fields=fields):
                    rows, _, n_fail, n_skip = gfb._run_batch_on_device(
                        "0", unit, args, worker, dict(os.environ), extra_fields=fields
                    )
                    self.assertEqual((len(rows), n_fail, n_skip), (1, 0, 0))
                    self.assertEqual(rows[0].get("run_k"), want)


class TestTdmFp6AndKTails(unittest.TestCase):
    """FP6 on TDM V1 and V2 (comp_tdm, comp_tdm_v2), and the K rules of the bridge."""

    def _fp6(self, pipeline, **kw):
        return replace(
            default_fp8_config("gfx1250", pipeline),
            datatype="fp6",
            _name_cache=None,
            **kw,
        )

    def test_codegen(self):
        for pipeline, (c_type, c_name) in itertools.product(
            ("comp_tdm", "comp_tdm_v2"),
            ((None, "fp16"), ("bf16", "bf16")),
        ):
            with self.subTest(pipeline=pipeline, c=c_name):
                cfg = self._fp6(pipeline, c_datatype=c_type)
                self.assertTrue(cfg.is_valid())
                name = codegen.kernel_name(cfg.to_codegen_config())
                self.assertTrue(
                    name.startswith(f"mx_gemm_fp6_rcr_{pipeline}_tdm_"), name
                )
                self.assertEqual(name.endswith("_cbf16"), c_type == "bf16")
                with tempfile.TemporaryDirectory() as out:
                    header = codegen.generate_kernel(
                        Path(out), cfg.to_codegen_config()
                    ).read_text()
                self.assertIn("using ADataType = ck_tile::pk_fp6x16_t;", header)
                self.assertIn("using BDataType = ck_tile::pk_fp6x16_t;", header)
                self.assertIn(f"using CDataType = ck_tile::{c_name}_t;", header)
                v = "V2" if pipeline == "comp_tdm_v2" else "V1"
                self.assertIn(f"ck_tile::GemmPipelineAgBgCrCompTDM{v}<", header)

    def test_rejections(self):
        cfg = self._fp6("comp_tdm")
        for case, kw, message in (
            ("32x32 warp tile", dict(warp_tile_m=32, warp_tile_n=32), "warp tile"),
            ("pad_m", dict(pad_m=True), "no M or N padding"),
            ("pad_n", dict(pad_n=True), "no M or N padding"),
            ("fp8 C", dict(c_datatype="fp8"), "does not write fp8 from fp6"),
            ("comp_async", dict(pipeline="comp_async"), "fp6 runs on"),
            ("weight_preshuffle", dict(pipeline="weight_preshuffle"), "fp6 runs on"),
            ("bf16 from fp8", dict(datatype="fp8", c_datatype="bf16"), "bf16 from fp8"),
            ("bf16 from fp4", dict(datatype="fp4", c_datatype="bf16"), "bf16 from fp4"),
        ):
            with self.subTest(case=case):
                bad = replace(cfg, _name_cache=None, **kw)
                self.assertFalse(bad.is_valid())
                with self.assertRaisesRegex(ValueError, message):
                    codegen._validate(bad.to_codegen_config())
        on_gfx950 = replace(cfg, gpu_target="gfx950", pipeline="comp_async")
        self.assertFalse(on_gfx950.is_valid())

    def test_sweep(self):
        # The gfx1250 full sweep builds fp6 on both TDM pipelines, unpadded, with fp16 or bf16 C,
        # and the same tiles as fp8.
        path = _MX_CONFIGS / "default_config_gfx1250.json"
        fp8 = {
            c.name.replace("_fp8_", "_", 1)
            for c in mx.expand_mx_sweep(path, "gfx1250", "fp8")
        }
        for c_type in (None, "bf16"):
            with self.subTest(c=c_type):
                cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype=c_type)
                self.assertEqual(
                    {c.pipeline for c in cfgs}, {"comp_tdm", "comp_tdm_v2"}
                )
                self.assertFalse(any(c.pad_m or c.pad_n for c in cfgs))
                suffix = "_cbf16" if c_type else ""
                self.assertEqual(
                    {
                        c.name.replace("_fp6_", "_", 1).removesuffix(suffix)
                        for c in cfgs
                    },
                    fp8,
                )
        self.assertEqual(
            mx.expand_mx_sweep(path, "gfx1250", "fp8", c_datatype="bf16"), []
        )

    def test_lds_rows_unpadded(self):
        # FP6 rows are whole 12-byte packs, never padded: 256 x 160 x 512 takes 2 x 159744 bytes
        # of A and B and fits; 256 x 192 x 512 (2 x 172032) does not.
        from gemm_validation_utils import validate_lds_capacity

        for n, expected in ((160, True), (192, False)):
            with self.subTest(n=n):
                valid, error = validate_lds_capacity(
                    256, n, 512, "fp6", "fp6", "comp_tdm", "gfx1250"
                )
                self.assertEqual(valid, expected, error)
                cfg = self._fp6("comp_tdm", tile_m=256, tile_n=n, tile_k=512)
                self.assertEqual(cfg.is_valid(), expected)

    def test_k_multiple_and_partial_scale_groups(self):
        self.assertEqual(
            [mx.k_multiple(t) for t in ("fp8", "fp4", "fp6")], [1, 2, mx.FP6_PACK_K]
        )
        prob = MxGemmProblem(2, 3, 33, k_multiple=mx.k_multiple("fp8"))
        self.assertEqual(prob.scale_k, 2)
        with self.assertRaises(ValueError):
            MxGemmProblem(2, 3, 91, k_multiple=mx.k_multiple("fp4"))
        with self.assertRaises(ValueError):
            MxGemmProblem(2, 3, 33)
        # The second scale covers the one value left: 32 x 1 + 1 x (2 x 2) = 36.
        a = np.ones((2, 33), np.float32)
        b = np.ones((33, 3), np.float32)
        sa = np.array([[127, 128]] * 2, np.uint8)
        sb = np.array([[127, 128]] * 3, np.uint8)
        self.assertTrue(np.all(mx_gemm_reference(a, b, sa, sb, prob) == 36.0))


if __name__ == "__main__":
    unittest.main()
