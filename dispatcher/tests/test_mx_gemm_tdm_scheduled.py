#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of comp_tdm_scheduled in tile_engine and the dispatcher.

The tuning, the validation rules, the dispatcher codegen and the compile flags, and that the
tile_engine CMake builder rejects the pipeline (it runs through the dispatcher). No GPU or hipcc
is required.
"""

import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

_DISP = Path(__file__).resolve().parent.parent
_CK = _DISP.parent
_GEMM = _CK / "tile_engine" / "ops" / "gemm"
_MX = _GEMM / "mx_gemm"
_HOST_TEST = _CK / "test" / "ck_tile" / "gemm_mx" / "tdm_scheduled"
_POLICY_HPP = (
    _CK
    / "include"
    / "ck_tile"
    / "ops"
    / "gemm"
    / "pipeline"
    / "mx_gemm_pipeline_ag_bg_cr_comp_tdm_scheduled_policy.hpp"
)
for _p in (_DISP / "python", _DISP / "codegen", _GEMM, _MX, _HOST_TEST):
    sys.path.insert(0, str(_p))

import gemm_validation_utils as vu  # noqa: E402
import mx_gemm_full_benchmark as driver  # noqa: E402
import mx_gemm_shape_fit as shape_fit  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402
import parity_cases  # noqa: E402
import unified_mx_gemm_codegen as codegen  # noqa: E402

sched = vu.load_mx_pipeline_extensions().mx_tdm_scheduled
EXT = vu.mx_pipeline_extension("comp_tdm_scheduled")
BUILDER = _MX / "mx_gemm_instance_builder.py"
TILE = {
    "tile_m": 256,
    "tile_n": 256,
    "tile_k": 512,
    "warp_m": 2,
    "warp_n": 2,
    "warp_k": 1,
    "warp_tile_m": 32,
    "warp_tile_n": 16,
    "warp_tile_k": 128,
}


class TestTuning(unittest.TestCase):
    def test_unknown_key(self):
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"gl2": 4})
        # The tile-count parity is the pipeline's TailNumber, not an instance trait.
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"odd_tiles": 1})
        # TdmEpilogue stores E with no vector width.
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"store_width": 1})

    def test_shape_defaults_and_aliases(self):
        shape = ("edge_m", "edge_n", "wide_a", "wide_b", "wide_d", "tail_steps")

        def traits(tuning):
            t = sched.normalize_tuning(tuning)
            return tuple(t[k] for k in shape)

        # Edge on, narrow offsets, no K tail, as the earlier single traits defaulted.
        self.assertEqual(traits({}), (True, True, False, False, False, 0))
        # edge and wide set every trait they stand for, and leave no key of their own.
        self.assertEqual(
            traits({"edge": False}), (False, False, False, False, False, 0)
        )
        self.assertEqual(traits({"wide": True}), (True, True, True, True, True, 0))
        self.assertNotIn("edge", sched.normalize_tuning({"edge": True}))
        # An alias next to a trait it stands for is ambiguous.
        for tuning in (
            {"edge": True, "edge_m": False},
            {"wide": False, "wide_d": True},
        ):
            with self.assertRaisesRegex(ValueError, "set one or the other"):
                sched.normalize_tuning(tuning)

    def test_instance_rules(self):
        def reason(t):
            return sched.validate_instance(
                sched.spec_from_tile(TILE, t, out_dtype="fp16"), t
            )

        self.assertEqual(reason({}), "ok")
        self.assertEqual(reason({"prefetch_lds_read": False}), "split_b_read")
        self.assertEqual(reason({"tail_steps": 4}), "tail_steps")
        self.assertEqual(reason({"cluster_dim": [8, 4]}), "cluster_size")
        self.assertEqual(reason({"gl2_prefetch_distance": 1}), "gl2_distance")
        # 8-bit types on the 32x16 FP4 atom, with a tile_k the 8-bit types allow.
        fp8_tile = {**TILE, "tile_m": 128, "tile_n": 128, "tile_k": 256}
        self.assertEqual(
            sched.validate_instance(
                sched.spec_from_tile(fp8_tile, {}, a_dtype="fp8", out_dtype="fp16"), {}
            ),
            "mma",
        )

    def test_k_limit(self):
        # K plus (4 + 1) tiles of 256 must fit in i32; M = N = 32 keeps the
        # scales under 2^31.
        tile = {**TILE, "tile_m": 32, "tile_n": 32, "tile_k": 256, "warp_tile_m": 16}
        t = {"cluster_dim": [1, 1], "split_b_lds_read": False}

        def reason(K):
            return sched.spec_from_tile(
                tile, t, a_dtype="fp8", out_dtype="fp16", M=32, N=32, K=K
            ).validate()

        self.assertNotEqual(reason(2147482336), "k_long")
        self.assertEqual(reason(2147482368), "k_long")

    def test_long_k_tail(self):
        # A K tail has fewer K steps than a tile (K mod tile_k at most tile_k - 128); a partial
        # tile of every K step runs in the loop as a whole tile, on an instance without a tail.
        fp8 = {**TILE, "tile_m": 128, "tile_n": 128, "tile_k": 256, "warp_tile_m": 16}

        def spec(K, tile, **kw):
            return sched.spec_from_tile(
                tile, {}, out_dtype="fp16", M=1024, N=1024, K=K, **kw
            )

        for K, tile, kw, tail_steps, full_tiles in (
            (2048, fp8, {"a_dtype": "fp8"}, 0, 8),
            (2048 + 96, fp8, {"a_dtype": "fp8"}, 1, 8),
            (2048 + 128, fp8, {"a_dtype": "fp8"}, 1, 8),
            (2048 + 160, fp8, {"a_dtype": "fp8"}, 0, 9),
            (2048 + 224, fp8, {"a_dtype": "fp8"}, 0, 9),
            (1024 + 32, {**fp8, "tile_k": 128}, {"a_dtype": "fp8"}, 0, 9),
            (2048 + 384, TILE, {}, 3, 4),
            (2048 + 416, TILE, {}, 0, 5),
        ):
            s = spec(K, tile, **kw)
            self.assertEqual(s.validate(), "ok", K)
            self.assertEqual((s.tail_steps, s.full_tiles), (tail_steps, full_tiles), K)

    def test_cpp_spelling(self):
        t = {
            "cluster_dim": [2, 2],
            "interleave_lds_regions": False,
        }
        spec = sched.spec_from_tile(TILE, t, out_dtype="fp16")
        self.assertEqual(sched.cpp_cluster_sequence(t), "ck_tile::sequence<2, 2, 1>")
        self.assertEqual(
            sched.cpp_cluster_sequence({"cluster_dim": [1, 4]}),
            "ck_tile::sequence<4, 1, 1>",
        )
        self.assertEqual(
            sched.cpp_policy_type(t),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, false>",
        )
        self.assertEqual(
            sched.cpp_kernel_traits(spec, {"tail_steps": 2}),
            "ck_tile::MxTdmScheduledGemmTraits<true, true, false, false, false, 2>",
        )
        self.assertEqual(
            sched.cpp_kernel_traits(
                spec, {"edge_m": False, "wide_a": True, "wide_d": 1}
            ),
            "ck_tile::MxTdmScheduledGemmTraits<false, true, true, false, true, 0>",
        )
        self.assertEqual(
            sched.instance_name_suffix(spec, {**t, "tail_steps": 2}), "_c2x2_lsi0_tail2"
        )
        # Every trait combination names its own kernel.
        flags = ("edge_m", "edge_n", "wide_a", "wide_b", "wide_d")
        suffixes = {
            sched.instance_name_suffix(spec, dict(zip(flags, on)))
            for on in itertools.product((False, True), repeat=len(flags))
        }
        self.assertEqual(len(suffixes), 2 ** len(flags))
        # The earlier single traits' names where they apply; the split traits' otherwise.
        for tuning, suffix in (
            ({}, ""),
            ({"edge": False}, "_noedge"),
            ({"edge_n": False}, "_edgem"),
            ({"edge_m": False}, "_edgen"),
            ({"wide": True}, "_wide"),
            ({"wide_b": True}, "_wideb"),
            ({"wide_a": True, "wide_d": True}, "_widead"),
            ({"edge": False, "tail_steps": 1, "wide": True}, "_noedge_tail1_wide"),
        ):
            with self.subTest(tuning=tuning):
                self.assertEqual(
                    sched.instance_name_suffix(spec, {**t, **tuning}),
                    "_c2x2_lsi0" + suffix,
                )


class TestShapeTuning(unittest.TestCase):
    """shape_tuning and the dispatcher's per-problem specialization."""

    SHAPE_KEYS = ("edge_m", "edge_n", "wide_a", "wide_b", "wide_d", "tail_steps")

    def traits(self, M, N, K, tile=TILE, tuning=None, **kw):
        spec = sched.spec_from_tile(tile, tuning, M=M, N=N, K=K, **kw)
        t = sched.shape_tuning(spec, tuning)
        return None if t is None else {k: t[k] for k in self.SHAPE_KEYS}

    def on(self, *keys, tail_steps=0):
        return {
            **{k: k in keys for k in self.SHAPE_KEYS[:-1]},
            "tail_steps": tail_steps,
        }

    def test_traits_of_the_shape(self):
        self.assertEqual(self.traits(4096, 4096, 65536), self.on())
        self.assertEqual(self.traits(1920, 512, 6784), self.on("edge_m", tail_steps=1))
        self.assertEqual(
            self.traits(640, 8064, 615552),
            self.on("edge_m", "edge_n", "wide_b", tail_steps=1),
        )
        self.assertEqual(
            self.traits(7680, 2304, 830336), self.on("wide_a", tail_steps=3)
        )
        self.assertEqual(
            self.traits(44416, 56832, 1280), self.on("edge_m", "wide_d", tail_steps=2)
        )

    def test_configured_traits(self):
        # The tuning's shape traits are replaced by the problem's; its knobs are kept.
        tuning = {
            "cluster_dim": [2, 2],
            "edge_m": True,
            "wide_b": True,
            "tail_steps": 2,
        }
        self.assertEqual(self.traits(4096, 4096, 65536, tuning=tuning), self.on())
        self.assertEqual(
            self.traits(1920, 512, 6784, tuning=tuning), self.on("edge_m", tail_steps=1)
        )
        spec = sched.spec_from_tile(TILE, tuning, M=4096, N=4096, K=65536)
        self.assertEqual(sched.shape_tuning(spec, tuning)["cluster_dim"], (2, 2, 1))

    def test_short_k_rejected_by_validate(self):
        # tile_k 512 > K 256: shape_tuning still fits it; validate() rejects it as k_short.
        spec = sched.spec_from_tile(TILE, None, M=1024, N=1024, K=256)
        shaped = sched.spec_from_tile(
            TILE, sched.shape_tuning(spec, None), M=1024, N=1024, K=256
        )
        self.assertEqual(shaped.validate(), "k_short")
        self.assertIsNone(shape_fit.fit_to_problem(_kernel_config(), 1024, 1024, 256))

    def test_cluster_must_divide_the_tile_grid(self):
        # 7040x6528 in 256x256 tiles is a 26 (N) x 28 (M) grid: cluster_dim (x, y) runs
        # where x divides 26 and y divides 28, and the launcher (rc=-2) rejects the rest.
        def fits(cluster, **tuning):
            cfg = _kernel_config(tuning={"cluster_dim": cluster, **tuning})
            return shape_fit.fit_to_problem(cfg, 7040, 6528, 5632) is not None

        self.assertTrue(fits([2, 2]))
        self.assertTrue(fits([2, 4]))
        self.assertFalse(fits([4, 2]))
        self.assertFalse(fits([4, 4]))
        # An instance the spec rejects whatever the shape is dropped.
        self.assertFalse(fits([2, 2], split_b_lds_read=True, prefetch_lds_read=False))

    def test_specialize(self):
        base = _kernel_config()
        other = mx.MxGemmKernelConfig(
            datatype="fp4",
            gpu_target="gfx1250",
            pipeline="comp_async_eight_waves",
            tile_k=1024,
        )
        problems = [
            {"M": 4096, "N": 4096, "K": 65536},
            {"M": 2048, "N": 2048, "K": 8192},
            # A 4 x 8 tile grid, which the c4x4 cluster divides.
            {"M": 1920, "N": 1024, "K": 6784},
            {"M": 1024, "N": 1024, "K": 256},
        ]
        unique, per_problem, dropped = shape_fit.specialize_configs([base], problems)
        # The first two need no trait and share one kernel; the third needs edge_m and a tail.
        self.assertEqual(len(unique), 2)
        self.assertEqual(per_problem[0], per_problem[1])
        fitted = unique[per_problem[2][0]]
        self.assertEqual(
            {k: fitted.tuning[k] for k in self.SHAPE_KEYS},
            self.on("edge_m", tail_steps=1),
        )
        self.assertIsNone(fitted._name_cache)
        self.assertIsNone(base.tuning)
        # tile_k 512 > K 256: the config is dropped there.
        self.assertEqual(dropped, [0, 0, 0, 1])
        self.assertEqual(per_problem[3], [])
        # Other pipelines are not specialized.
        with self.assertRaisesRegex(ValueError, "comp_async_eight_waves"):
            shape_fit.fit_to_problem(other, 1024, 1024, 256)
        with self.assertRaisesRegex(ValueError, "comp_async_eight_waves"):
            shape_fit.specialize_configs([base, other], problems)

    def test_drops(self):
        configs = [_kernel_config(), _kernel_config(tuning={"cluster_dim": [1, 1]})]
        problems = [
            {
                "M": 7040,
                "N": 6528,
                "K": 5632,
            },  # a 26 x 28 tile grid: c4x4 does not divide it
            {"M": 1024, "N": 1024, "K": 256},  # tile_k 512 > K
            {"M": 1024, "N": 1024, "K": 1040},  # K not a multiple of the scale block
        ]
        _, per_problem, dropped = shape_fit.specialize_configs(configs, problems)
        self.assertEqual([len(i) for i in per_problem], [1, 0, 0])
        self.assertEqual(dropped, [1, 2, 2])
        # A tile spec_from_tile rejects is dropped.
        self.assertIsNone(
            shape_fit.fit_to_problem(
                replace(_kernel_config(), warp_tile_n=32), 4096, 4096, 65536
            )
        )

    def test_sweep_shape_keys(self):
        config = _maf_sweep(nested=True, shape_keys=False)
        config["pipeline_tuning_config"]["comp_tdm_scheduled"].update(
            {"edge_m": {"values": [True]}, "wide": {"values": [False]}}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sweep.json"
            path.write_text(json.dumps(config))
            self.assertEqual(
                shape_fit.sweep_shape_keys(path),
                ["comp_tdm_scheduled.edge_m", "comp_tdm_scheduled.wide"],
            )
        # The sweep driver rejects them before the build.
        run = _run_sweep_driver(config, "--shape-specialize")
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("set per problem by fitting; remove them", run.stderr)

    def test_sweep_format_and_flag(self):
        # A tuning_config sweep is built as configured, a pipeline_tuning_config sweep is
        # fitted: either one with the other mode stops before the build.
        for config, flags, error in (
            (
                _maf_sweep(),
                ("--shape-specialize",),
                "convert it or drop --shape-specialize",
            ),
            (
                _maf_sweep(nested=True, shape_keys=False),
                (),
                "pass --shape-specialize (or use tuning_config)",
            ),
            ({**_maf_sweep(), "pipeline_tuning_config": {}}, (), "not both"),
        ):
            with self.subTest(error=error):
                run = _run_sweep_driver(config, *flags)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(error, run.stderr)

    def test_specialize_sweep(self):
        configs = [_kernel_config(), _kernel_config(tuning={"cluster_dim": [1, 1]})]
        problems = [
            {"M": 4096, "N": 4096, "K": 65536},
            {"M": 1024, "N": 1024, "K": 256},  # tile_k 512 > K: no config runs it
            {"M": 1920, "N": 1024, "K": 6784},  # edge_m and a K tail
        ]
        build, pairs, dropped, unrunnable = driver.specialize_sweep(configs, problems)
        self.assertEqual((len(build), dropped, unrunnable), (4, [0, 2, 0], [1]))
        self.assertEqual(pairs, [[0, 1], [], [2, 3]])
        # --max-kernels keeps the first N fitted kernels; the problems it empties are not
        # unrunnable (a kernel could run them).
        build, pairs = driver.keep_first_kernels(build, pairs, 2)
        self.assertEqual(len(build), 2)
        self.assertEqual(pairs, [[0, 1], [], []])

    def test_sweep_reports_unrunnable_problems(self):
        # The reviewer's maf case: 512x7168x2048 is a 2 x 28 tile grid, which no cluster of
        # the sweep (4x4) divides. It is reported in Phase 1 (so with --compile-only too), and
        # with nothing to build the driver stops there with exit code 0.
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp) / "problems.json"
            problems.write_text(
                json.dumps({"problems": [{"M": 512, "N": 7168, "K": 2048}]})
            )
            run = _run_sweep_driver(
                _maf_sweep(nested=True, shape_keys=False),
                "--shape-specialize",
                "--problems",
                str(problems),
            )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn(
            "1 configs x 1 problems = 1 (config, problem) pairs, 0 run, 1 dropped",
            run.stdout,
        )
        self.assertIn("Kernels to build: 0", run.stdout)
        self.assertIn(
            "SKIPPED 512x7168x2048: no kernel can run it (1 configs dropped by fitting)",
            run.stdout,
        )
        self.assertIn("No kernel to build", run.stdout)


class TestParity(unittest.TestCase):
    """The Python half of parity_cases.py; test_mx_gemm_tdm_scheduled_host.cpp checks the C++ half."""

    def test_rows(self):
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(parity_cases.python_reason(row), row["reason"])

    def test_render_inc(self):
        # CMake generates the C++ half at build time: one check per row.
        inc = parity_cases.render_inc()
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(inc.count(f'("{row["name"]}", '), 1)
                self.assertIn(f'"{row["reason"]}");', inc)

    def test_every_reason_covered(self):
        rows = {row["reason"] for row in parity_cases.PARITY_CASES}
        traits = set(parity_cases.TRAIT_REASONS.values())
        unreachable = set(parity_cases.HOST_UNREACHABLE)
        self.assertFalse(rows & unreachable)
        self.assertEqual((rows - traits) | unreachable, set(sched.REASONS))
        self.assertLessEqual(traits, rows)
        self.assertFalse(parity_cases.PYTHON_ONLY & set(sched.REASONS))
        self.assertFalse(traits & set(sched.REASONS))

    def test_enum_matches_reasons(self):
        text = _POLICY_HPP.read_text()
        enum = re.search(
            r"enum class MxTdmScheduledReason : int\s*\{(.*?)\};", text, re.S
        )
        names = re.findall(r"\b(\w+)\b", enum.group(1))
        start = text.index("mx_tdm_scheduled_reason_code(MxTdmScheduledReason r)")
        end = text.index("mx_tdm_scheduled_reason_message(MxTdmScheduledReason r)")
        cases = re.findall(
            r'case MxTdmScheduledReason::(\w+): return "(\w+)";', text[start:end]
        )
        self.assertEqual([name for name, _ in cases], names)
        self.assertEqual(tuple(code for _, code in cases), sched.REASONS)


class TestValidationUtils(unittest.TestCase):
    def test_registered_for_gfx1250_only(self):
        self.assertIn("comp_tdm_scheduled", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx1250"])
        self.assertNotIn("comp_tdm_scheduled", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])
        self.assertIn(
            "gfx1250",
            vu.mx_pipeline_reject_reason(EXT, TILE, "fp4", "fp4", "fp16", "gfx950"),
        )

    def test_traits(self):
        ok = vu.is_trait_combination_valid
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "direct",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertTrue(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "cshuffle",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                True,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                True,
                False,
                False,
            )
        )
        self.assertFalse(ok("comp_tdm", "direct", "intrawave", False, "mx_gemm", "rcr"))

    def test_tiles(self):
        def valid(**tile):
            dims = [{**TILE, **tile}[k] for k in TILE]
            return vu.is_tile_config_valid(
                *dims,
                "fp4",
                "fp4",
                "fp16",
                "comp_tdm_scheduled",
                "rcr",
                "gfx1250",
                "mx_gemm",
            )

        self.assertTrue(valid())
        # Valid without SplitBLdsRead only: kept for the tuning_config product to decide.
        self.assertTrue(valid(tile_n=64, warp_m=1, warp_n=4))
        self.assertTrue(
            valid(tile_m=128, tile_n=16, warp_m=4, warp_n=1, warp_tile_m=16)
        )
        dims = [{**TILE, "tile_n": 64, "warp_m": 1, "warp_n": 4}[k] for k in TILE]
        self.assertIn(
            "split_b_read",
            vu.mx_pipeline_reject_reason(
                EXT, dict(zip(TILE, dims)), "fp4", "fp4", "fp16", "gfx1250", {}
            ),
        )
        self.assertEqual(
            vu.mx_pipeline_reject_reason(
                EXT,
                dict(zip(TILE, dims)),
                "fp4",
                "fp4",
                "fp16",
                "gfx1250",
                {"split_b_lds_read": False},
            ),
            "",
        )
        self.assertFalse(valid(tile_k=1024))  # LDS
        self.assertFalse(valid(warp_tile_n=32))
        self.assertFalse(valid(warp_k=2))


class TestTileEngine(unittest.TestCase):
    def test_builder_rejects_comp_tdm_scheduled(self):
        config = _MX / "configs" / "comp_tdm_scheduled_maf_gfx1250.json"
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--working_path",
                    tmp,
                    "--datatype",
                    "fp4",
                    "--layout",
                    "rcr",
                    "--config_json",
                    str(config),
                    "--gpu_target",
                    "gfx1250",
                    "--list_kernels",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("mx_gemm_full_benchmark.py", result.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))


def _cfg(**extra):
    return {
        "datatype": "fp4",
        "layout": "rcr",
        "gpu_target": "gfx1250",
        "pipeline": "comp_tdm_scheduled",
        "tile_config": dict(TILE),
        **extra,
    }


def _kernel_config(**extra):
    return mx.MxGemmKernelConfig(
        datatype="fp4",
        gpu_target="gfx1250",
        pipeline="comp_tdm_scheduled",
        **TILE,
        **extra,
    )


def _maf_sweep(nested=False, shape_keys=True):
    """The in-tree maf sweep (a flat tuning_config, as on develop); nested, its section under
    pipeline_tuning_config, without the shape keys unless shape_keys."""
    config = json.loads(
        (_MX / "configs" / "comp_tdm_scheduled_maf_gfx1250.json").read_text()
    )
    if not nested:
        return config
    section = config.pop("tuning_config")
    if not shape_keys:
        section = {k: v for k, v in section.items() if k not in EXT.shape_keys}
    return {**config, "pipeline_tuning_config": {"comp_tdm_scheduled": section}}


def _run_sweep_driver(config, *flags):
    """The sweep driver on a config dict, with --compile-only and no GPU."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sweep.json"
        path.write_text(json.dumps(config))
        return subprocess.run(
            [
                sys.executable,
                str(_GEMM / "mx_gemm_full_benchmark.py"),
                str(path),
                "--arch",
                "gfx1250",
                "--compile-only",
                *flags,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )


class TestDispatcher(unittest.TestCase):
    def test_names(self):
        base = "mx_gemm_fp4_rcr_comp_tdm_scheduled_tdm_intrawave_False_False_False_False_256x256x512_2x2x1_32x16x128"
        self.assertEqual(codegen.kernel_name(_cfg()), base + "_c4x4")
        self.assertEqual(
            codegen.kernel_name(
                _cfg(cluster_dim=[2, 2], gl2_prefetch_distance=2, tail_steps=1)
            ),
            base + "_c2x2_pf2_tail1",
        )
        # The earlier edge and wide keys build what they say.
        self.assertEqual(codegen.kernel_name(_cfg(edge=False)), base + "_c4x4_noedge")
        self.assertEqual(codegen.kernel_name(_cfg(wide=True)), base + "_c4x4_wide")
        with self.assertRaisesRegex(ValueError, "set one or the other"):
            codegen.kernel_name(_cfg(edge=True, edge_m=False))

    def test_rejects(self):
        with self.assertRaisesRegex(ValueError, "split_b_read"):
            codegen.kernel_name(_cfg(prefetch_lds_read=False))
        with self.assertRaisesRegex(ValueError, "only for comp_tdm_scheduled"):
            codegen.kernel_name(_cfg(pipeline="comp_tdm", cluster_dim=[2, 2]))
        for epilogue in ("cshuffle", "direct"):
            with self.assertRaisesRegex(ValueError, "epilogue"):
                codegen.kernel_name(_cfg(epilogue=epilogue))
        with self.assertRaisesRegex(ValueError, "gfx950"):
            codegen.kernel_name(_cfg(gpu_target="gfx950"))

    def test_header(self):
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), _cfg(cluster_dim=[2, 2]))
            header = path.read_text()
        self.assertTrue(path.name.endswith("_c2x2.hpp"))
        self.assertIn("using Cluster = ck_tile::sequence<2, 2, 1>;", header)
        self.assertIn(
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, true>",
            header,
        )
        self.assertIn("KMajorScales = true", header)
        self.assertIn("_comp_tdm_scheduled_tdm_", path.name)
        self.assertIn("ck_tile::MxTdmStoreEpilogue<P>", header)

    def test_kernel_config(self):
        cfg = _kernel_config(
            tuning={"cluster_dim": (2, 2), "gl2_prefetch_distance": 2}
        ).to_codegen_config()
        self.assertEqual(cfg["epilogue"], "tdm")
        self.assertEqual(cfg["cluster_dim"], [2, 2, 1])
        self.assertTrue(codegen.kernel_name(cfg).endswith("_c2x2_pf2"))

    def test_fallback_name_carries_the_tuning(self):
        for tuning, suffix in (
            (None, "_c4x4"),
            ({"cluster_dim": (2, 2), "gl2_prefetch_distance": 2}, "_c2x2_pf2"),
        ):
            with self.subTest(tuning=tuning):
                cfg = _kernel_config(tuning=tuning)
                name = codegen.kernel_name(cfg.to_codegen_config())
                self.assertTrue(name.endswith(suffix), name)
                self.assertTrue(cfg._fallback_name().endswith(suffix))
        # Without the spec module: a hash of the tuning, still distinct per tuning.
        with mock.patch.object(mx, "_mx_codegen", side_effect=ImportError):
            hashed = {
                _kernel_config(tuning={"cluster_dim": c})._fallback_name()
                for c in ((1, 1), (2, 2))
            }
        self.assertEqual(len(hashed), 2)

    def test_name_falls_back_per_tuning(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="boom")
        with mock.patch.object(mx.subprocess, "run", return_value=failed):
            names = [
                _kernel_config(tuning={"cluster_dim": c}).name for c in ((1, 1), (2, 2))
            ]
        self.assertNotEqual(names[0], names[1])
        self.assertTrue(names[0].endswith("_c1x1"), names[0])
        self.assertTrue(names[1].endswith("_c2x2"), names[1])

    def test_kernel_config_tuning_keys(self):
        typo = _kernel_config(tuning={"cluster": (2, 2)})
        self.assertFalse(typo.is_valid())
        with self.assertRaisesRegex(ValueError, "unknown"):
            typo.to_codegen_config()
        for tuning, suffix in (({"cluster_dim": (2, 2)}, "_c2x2"), (None, "_c4x4")):
            with self.subTest(tuning=tuning):
                cfg = _kernel_config(tuning=tuning)
                self.assertTrue(cfg.is_valid())
                name = codegen.kernel_name(cfg.to_codegen_config())
                self.assertTrue(name.endswith(suffix), name)

    def test_tuning_config(self):
        path = _MX / "configs" / "comp_tdm_scheduled_tuning_gfx1250.json"
        tuning_config = json.loads(path.read_text())["tuning_config"]
        # Every tuning knob and the earlier shape keys; built as configured.
        self.assertEqual(
            set(tuning_config), {*sched.TUNING_DEFAULTS, "edge", "tail_steps", "wide"}
        )
        for case in ("tuning", "maf", "medium", "mab"):
            path_of_case = _MX / "configs" / f"comp_tdm_scheduled_{case}_gfx1250.json"
            self.assertEqual(
                shape_fit.sweep_tuning_format(path_of_case), "tuning_config", case
            )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp4")
        self.assertTrue(cfgs)
        self.assertEqual({c.pipeline for c in cfgs}, {"comp_tdm_scheduled"})
        self.assertEqual({c.epilogue for c in cfgs}, {"tdm"})
        names = [c.name for c in cfgs]
        self.assertEqual(len(set(names)), len(names))
        problems = json.loads(
            (_MX / "configs" / "comp_tdm_scheduled_problems.json").read_text()
        )["problems"]
        self.assertTrue(problems)
        for p in problems:
            self.assertEqual(set(p), {"M", "N", "K"})
        # Its _pipeline_tuning_config, renamed as its _comment says, is a fitted sweep of the
        # same knobs: the same kernels before fitting, as tuning_config's shape keys are the
        # defaults.
        config = json.loads(path.read_text())
        config["pipeline_tuning_config"] = config.pop("_pipeline_tuning_config")
        del config["tuning_config"]
        with tempfile.TemporaryDirectory() as tmp:
            fitted_path = Path(tmp) / "sweep.json"
            fitted_path.write_text(json.dumps(config))
            self.assertEqual(
                shape_fit.sweep_tuning_format(fitted_path), "pipeline_tuning_config"
            )
            self.assertEqual(shape_fit.sweep_shape_keys(fitted_path), [])
            self.assertEqual(
                [c.name for c in mx.expand_mx_sweep(fitted_path, "gfx1250", "fp4")],
                names,
            )

    def test_pipeline_tuning_config_sections(self):
        flat = _maf_sweep()
        section = flat["tuning_config"]
        nested = _maf_sweep(nested=True)
        with tempfile.TemporaryDirectory() as tmp:
            # Both formats build the same kernels from the same section.
            names = {}
            for label, config in (("flat", flat), ("nested", nested)):
                path = Path(tmp) / f"{label}.json"
                path.write_text(json.dumps(config))
                names[label] = [
                    c.name for c in mx.expand_mx_sweep(path, "gfx1250", "fp4")
                ]
            self.assertEqual(names["flat"], names["nested"])
            self.assertTrue(names["flat"][0].endswith("_noedge"), names["flat"])
            self.assertEqual(
                shape_fit.sweep_tuning_format(path), "pipeline_tuning_config"
            )
            for bad, error in (
                ({**nested, "tuning_config": section}, "not both"),
                (
                    {
                        **nested,
                        "pipeline_tuning_config": {
                            **nested["pipeline_tuning_config"],
                            "comp_async_eight_waves": {},
                        },
                    },
                    "take no tuning",
                ),
            ):
                with self.subTest(error=error):
                    path = Path(tmp) / "bad.json"
                    path.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError, error):
                        mx.expand_mx_sweep(path, "gfx1250", "fp4")
                    if error == "not both":
                        with self.assertRaisesRegex(ValueError, error):
                            shape_fit.sweep_tuning_format(path)

    def test_tuned_instance_configs(self):
        # Example 56's maf, medium and mab256.
        expect = {
            "maf": "256x256x512_2x2x1_32x16x128_c4x4_hplrnone_noedge",
            "medium": "128x128x1024_2x2x1_16x16x128_c4x4_hplrnone_noedge",
            "mab": "256x16x512_4x1x1_16x16x128_c1x4_pf0_lp0_hplrnone_noedge",
        }
        for case, suffix in expect.items():
            with self.subTest(case=case):
                path = _MX / "configs" / f"comp_tdm_scheduled_{case}_gfx1250.json"
                cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp4")
                self.assertEqual(len(cfgs), 1)
                self.assertTrue(cfgs[0].name.endswith(suffix), cfgs[0].name)


class TestCompileFlags(unittest.TestCase):
    def test_sched_flags_only_for_comp_tdm_scheduled(self):
        flags = EXT.compile_flags
        for pipeline, expect in (("comp_tdm_scheduled", True), ("comp_tdm", False)):
            run_result = mock.Mock(returncode=0, stderr="")
            with mock.patch.object(mx, "_mx_codegen_flags", return_value=()):
                with mock.patch.object(
                    mx.subprocess, "run", return_value=run_result
                ) as run:
                    self.assertTrue(
                        mx._compile_kernel(
                            Path("k.hpp"), Path("k.so"), "gfx1250", pipeline
                        )
                    )
            cmd = run.call_args.args[0]
            for flag in flags[1::2]:
                self.assertEqual(flag in cmd, expect, (pipeline, flag))


if __name__ == "__main__":
    unittest.main()
