#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of comp_tdm_ring in tile_engine and the dispatcher.

The Python rules (one case per reason) and their parity rows with the C++ policy and pipeline,
the LDS layout, the tuning, the dispatcher codegen, configuration validation and kernel names,
the sweep configurations, the sweep driver's choice of problems per kernel, and that the
tile_engine CMake builder rejects the pipeline (it runs through the dispatcher). No GPU or hipcc
is required.
"""

import contextlib
import importlib.util
import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_DISP = Path(__file__).resolve().parent.parent
_CK = _DISP.parent
_GEMM = _CK / "tile_engine" / "ops" / "gemm"
_MX = _GEMM / "mx_gemm"
_CONFIGS = _MX / "configs"
_HOST_TEST = _CK / "test" / "ck_tile" / "gemm_mx" / "tdm_ring"
_POLICY_HPP = (
    _CK
    / "include"
    / "ck_tile"
    / "ops"
    / "gemm"
    / "pipeline"
    / "mx_gemm_pipeline_ag_bg_cr_comp_tdm_ring_policy.hpp"
)
for _p in (_DISP / "python", _DISP / "codegen", _GEMM, _MX):
    sys.path.insert(0, str(_p))

import gemm_validation_utils as vu  # noqa: E402
import mx_gemm_shape_fit as shape_fit  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402
import unified_mx_gemm_codegen as codegen  # noqa: E402


def _load_parity_cases():
    """The ring's parity_cases.py, by its path under its own name: comp_tdm_scheduled's host
    tests have a parity_cases.py too, which its suite imports by that name."""
    name = "tdm_ring_parity_cases"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, _HOST_TEST / "parity_cases.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


parity_cases = _load_parity_cases()

ring = vu.load_mx_pipeline_extensions().mx_tdm_ring
EXT = vu.mx_pipeline_extension("comp_tdm_ring")
BUILDER = _MX / "mx_gemm_instance_builder.py"
TILE = {
    "tile_m": 256,
    "tile_n": 256,
    "tile_k": 256,
    "warp_m": 2,
    "warp_n": 2,
    "warp_k": 1,
    "warp_tile_m": 16,
    "warp_tile_n": 16,
    "warp_tile_k": 128,
}
BASE = (
    "mx_gemm_fp6_rcr_comp_tdm_ring_tdm_intrawave_False_False_False_False_"
    "256x256x256_2x2x1_16x16x128"
)
#: The FP6 problems of the sweep driver tests: 256 x 2048 x 2048, the two MAB,
#: 2048 x 2048 x 65536 and the two MAF.
FP6_PROBLEMS = [
    {"M": 256, "N": 2048, "K": 2048},
    {"M": 49152, "N": 16, "K": 32768},
    {"M": 65536, "N": 16, "K": 65536},
    {"M": 2048, "N": 2048, "K": 65536},
    {"M": 3072, "N": 4096, "K": 65536},
    {"M": 4096, "N": 4096, "K": 65536},
]
#: comp_tdm_scheduled's FP6 kernels for compute-bound and memory-bound problems.
FP6_COMP = _CONFIGS / "comp_tdm_scheduled_fp6_comp_gfx1250.json"
FP6_MEM = _CONFIGS / "comp_tdm_scheduled_fp6_mem_gfx1250.json"


def _ring_config(clusters=((4, 4),), tail_steps=(0,)):
    """A comp_tdm_ring sweep JSON of the 256 x 256 x 256 tile with GL2 prefetch distance 4 on the
    given clusters and K tail settings (example 56's MAF instance is 4 x 4), in a
    pipeline_tuning_config section: fitting sets the wide traits per problem."""
    return {
        "tile_config": {key: {"values": [value]} for key, value in TILE.items()},
        "trait_config": {
            "pipeline": {"values": ["comp_tdm_ring"]},
            "scheduler": {"values": ["intrawave"]},
            "epilogue": {"values": ["tdm"]},
            "pad_m": {"values": [False]},
            "pad_n": {"values": [False]},
            "pad_k": {"values": [False]},
            "persistent": {"values": [False]},
        },
        "pipeline_tuning_config": {
            "comp_tdm_ring": {
                "cluster_dim": {"values": [list(c) for c in clusters]},
                "gl2_prefetch_distance": {"values": [4]},
                "tail_steps": {"values": list(tail_steps)},
            }
        },
        "k_block_per_cu": 1,
    }


def _write_ring_config(
    directory, clusters=((4, 4),), tail_steps=(0,), name="ring.json"
):
    """_ring_config(clusters, tail_steps) written to directory/name; its path."""
    path = Path(directory) / name
    path.write_text(json.dumps(_ring_config(clusters, tail_steps)))
    return path


def _spec(tile=None, tuning=None, out="bf16", mnk=(0, 0, 0), **kw):
    return ring.spec_from_tile(
        {**TILE, **(tile or {})},
        tuning,
        out_dtype=out,
        M=mnk[0],
        N=mnk[1],
        K=mnk[2],
        **kw,
    )


class TestRules(unittest.TestCase):
    def test_instance_reasons(self):
        # One instance per rule of the policy's GetReason, in its order, then the tuning's limits.
        for kw, reason in (
            ({}, "ok"),
            ({"tile": {"tile_m": 128}}, "ok"),
            ({"tile": {"tile_n": 128}, "out": "fp16"}, "ok"),
            ({"out": "fp8e4m3"}, "ok"),
            ({"a_dtype": "fp8"}, "dtype"),
            ({"a_dtype": "fp4"}, "dtype"),
            ({"b_dtype": "fp4"}, "dtype"),
            ({"out": "fp32"}, "out_dtype"),
            ({"tile": {"tile_n": 64}}, "tile"),
            ({"tile": {"tile_m": 512}}, "tile"),
            ({"tile": {"tile_k": 512}}, "tile"),
            ({"tile": {"tile_k": 128}}, "tile"),
            ({"tile": {"warp_m": 4, "warp_n": 1}}, "wave_group"),
            ({"tile": {"warp_k": 2}}, "wave_group"),
            ({"tile": {"warp_tile_m": 32}}, "mma"),
            ({"tile": {"warp_tile_k": 64}}, "mma"),
            ({"tuning": {"tail_steps": 2}}, "traits"),
            ({"scheduler": "interwave"}, "scheduler"),
            ({"tuning": {"gl2_prefetch_distance": -1}}, "gl2_distance"),
            ({"tuning": {"gl2_prefetch_distance": 9}}, "gl2_distance"),
            ({"tuning": {"cluster_dim": (1, 0)}}, "cluster_dim"),
            ({"tuning": {"cluster_dim": (8, 4)}}, "cluster_size"),
            ({"tuning": {"cluster_dim": (2, 2, 2)}}, "cluster_size"),
        ):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                spec = _spec(**kw)
                self.assertEqual(ring.validate_instance(spec, kw.get("tuning")), reason)
        # Every GL2 prefetch distance of 0 to 8 and every cluster of up to 16 workgroups.
        for gl2 in range(9):
            self.assertEqual(
                _spec(tuning={"gl2_prefetch_distance": gl2}).validate(False), "ok"
            )
        for cx, cy in itertools.product(range(1, 17), repeat=2):
            want = "ok" if cx * cy <= 16 else "cluster_size"
            got = _spec(tuning={"cluster_dim": (cx, cy)}).validate(False)
            self.assertEqual(got, want, (cx, cy))

    def test_shape_reasons(self):
        # One problem per rule of the pipeline's GetUnsupportedReason, in its order.
        c1 = {"cluster_dim": (1, 1)}
        tail = {**c1, "tail_steps": 1}
        for tuning, mnk, reason in (
            ({}, (3072, 4096, 65536), "ok"),
            ({}, (4096, 4096, 65536), "ok"),
            ({"cluster_dim": (2, 4)}, (2048, 2048, 65536), "ok"),
            (c1, (256, 256, 2048), "ok"),
            (c1, (0, 256, 2048), "shape"),
            (c1, (256, 0, 2048), "shape"),
            (c1, (256, 256, 0), "shape"),
            (c1, (256, 256, -2048), "shape"),
            (c1, (250, 256, 2048), "m_tile"),
            (c1, (256, 384, 2048), "n_tile"),
            (c1, (256, 256, 2048 + 128), "k_period"),
            (c1, (256, 256, 16), "k_period"),
            (tail, (256, 256, 16), "ok"),
            (tail, (256, 256, 2048 + 16), "ok"),
            (tail, (256, 256, 2048 + 8), "k_multiple"),
            # M not a multiple of the tile comes first.
            (tail, (250, 256, 2048 + 8), "m_tile"),
            ({}, (512, 512, 2048), "cluster_grid"),
            ({}, (1024, 512, 2048), "cluster_grid"),
            ({}, (512, 1024, 2048), "cluster_grid"),
            (c1, (11008, 256, 2048 * 127), "ok"),
            (c1, (11008, 256, 2048 * 128), "wide_a"),
            (c1, (256, 11008, 2048 * 128), "wide_b"),
            (c1, (32768, 33024, 2048), "ok"),
            (c1, (46592, 46592, 2048), "wide_e"),
            ({**c1, "wide_a": True}, (262144, 256, 2048 * 140), "scale_span"),
        ):
            with self.subTest(tuning=tuning, mnk=mnk):
                self.assertEqual(_spec(tuning=tuning, mnk=mnk).validate(), reason)

    def test_traits_lift_rules(self):
        c1 = {"cluster_dim": (1, 1)}
        for tuning, mnk in (
            ({**c1, "wide_a": True}, (11008, 256, 2048 * 128)),
            ({**c1, "wide_b": True}, (256, 11008, 2048 * 128)),
            ({**c1, "wide_e": True}, (46592, 46592, 2048)),
            ({**c1, "wide": True}, (65536, 256, 2048 * 128)),
            ({**c1, "tail_steps": 1}, (256, 256, 4096)),
        ):
            with self.subTest(tuning=tuning, mnk=mnk):
                self.assertEqual(_spec(tuning=tuning, mnk=mnk).validate(), "ok")
        # E's offsets are in elements, whatever its type: exactly 2^31 of them run.
        self.assertEqual(
            _spec(tuning=c1, out="fp8e4m3", mnk=(46592, 46592, 2048)).validate(),
            "wide_e",
        )
        self.assertEqual(_spec(tuning=c1, mnk=(32768, 65536, 2048)).validate(), "ok")
        # A wide instance takes only the operands it widens.
        self.assertEqual(
            _spec(
                tuning={**c1, "wide_a": True}, mnk=(256, 11008, 2048 * 128)
            ).validate(),
            "wide_b",
        )


class TestLayout(unittest.TestCase):
    """The Python half of the host test's Layout (test_mx_gemm_tdm_ring_host.cpp)."""

    def test_tiles(self):
        big = ring.make_layout(256, 256)
        self.assertEqual(big.group_bytes, (8 * 512 + 16, 8 * 512 + 16))
        self.assertEqual(big.scale_step_bytes, (544, 544))
        self.assertEqual(big.lds_bytes, 297984)
        wide = ring.make_layout(256, 128)
        self.assertEqual(wide.group_bytes[1], 4 * 512 + 16)
        self.assertEqual(wide.scale_step_bytes[1], 272)
        self.assertEqual(wide.part_rows, (128, 64))
        self.assertLessEqual(
            2 * ring.make_layout(128, 128).lds_bytes, ring.LDS_CAPACITY_BYTES
        )
        for tile_m, tile_n in itertools.product(ring.TILE_MN, repeat=2):
            with self.subTest(tile_m=tile_m, tile_n=tile_n):
                self.assertLessEqual(
                    ring.make_layout(tile_m, tile_n).lds_bytes, ring.LDS_CAPACITY_BYTES
                )


class TestTuning(unittest.TestCase):
    def test_keys(self):
        with self.assertRaisesRegex(ValueError, "unknown comp_tdm_ring tuning keys"):
            ring.normalize_tuning({"lds_buffers": 2})
        # The ring has no edge paths, so it takes no edge keys.
        for key in ("edge", "edge_m", "edge_n"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ring.normalize_tuning({key: False})
        t = ring.normalize_tuning({"cluster_dim": [2, 4], "wide": True})
        self.assertEqual(t["cluster_dim"], (2, 4, 1))
        self.assertEqual(
            [t[k] for k in ("wide_a", "wide_b", "wide_e")], [True, True, True]
        )
        self.assertNotIn("wide", t)
        # The alias next to one of its traits is an error, as in comp_tdm_scheduled.
        for extra in ({"wide_b": False}, ring.normalize_tuning({})):
            with self.subTest(extra=extra), self.assertRaisesRegex(
                ValueError,
                "comp_tdm_ring tuning sets 'wide' and .*set one or the other",
            ):
                ring.normalize_tuning({**extra, "wide": True})
        self.assertTrue(ring.is_default_tuning(None))
        self.assertTrue(ring.is_default_tuning({"cluster_dim": [4, 4]}))
        self.assertFalse(ring.is_default_tuning({"tail_steps": 1}))

    def test_integers(self):
        self.assertEqual(ring.normalize_tuning({"tail_steps": 1.0})["tail_steps"], 1)
        for key, value in (
            ("tail_steps", 0.5),
            ("tail_steps", True),
            ("tail_steps", -1),
            ("gl2_prefetch_distance", "4"),
            ("gl2_prefetch_distance", 2.5),
            ("cluster_dim", [2.5, 2]),
            ("cluster_dim", [True, True]),
            ("cluster_dim", ["2", "2"]),
            ("cluster_dim", [2]),
            ("cluster_dim", [1, 1, 1, 1]),
            ("cluster_dim", "22"),
            ("cluster_dim", 4),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(
                ValueError, f"comp_tdm_ring {key} must "
            ):
                ring.normalize_tuning({key: value})
        self.assertEqual(
            ring.normalize_tuning({"cluster_dim": [2.0, 4.0]})["cluster_dim"], (2, 4, 1)
        )

    def test_names_and_spelling(self):
        # wide_e is the epilogue's RebaseE, not a traits argument.
        for tuning, suffix, policy, traits in (
            ({}, "_c4x4", "<4>", "<false, false, false>"),
            (
                {"cluster_dim": (2, 4), "gl2_prefetch_distance": 2},
                "_c2x4_pf2",
                "<2>",
                "<false, false, false>",
            ),
            (
                {"tail_steps": 1},
                "_c4x4_tail",
                "<4>",
                "<false, false, true>",
            ),
            (
                {"wide": True},
                "_c4x4_wide",
                "<4>",
                "<true, true, false>",
            ),
            (
                {"wide_a": True},
                "_c4x4_widea",
                "<4>",
                "<true, false, false>",
            ),
            (
                {"tail_steps": 1, "wide_b": True, "wide_e": True},
                "_c4x4_tail_widebe",
                "<4>",
                "<false, true, true>",
            ),
        ):
            with self.subTest(tuning=tuning):
                spec = _spec(tuning=tuning)
                self.assertEqual(ring.instance_name_suffix(spec, tuning), suffix)
                self.assertEqual(
                    ring.cpp_policy_type(tuning),
                    f"ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy{policy}",
                )
                self.assertEqual(
                    ring.cpp_kernel_traits(spec, tuning),
                    f"ck_tile::MxTdmRingGemmTraits{traits}",
                )
                self.assertEqual(
                    ring.cpp_epilogue_type(spec, tuning),
                    "ck_tile::MxTdmStoreEpilogue<P, true>"
                    if spec.wide_e
                    else "ck_tile::MxTdmStoreEpilogue<P>",
                )
        # The alias takes a K tail flag: no TailSteps of 2.
        with self.assertRaisesRegex(ValueError, "tail_steps is 0 or 1"):
            ring.cpp_kernel_traits(_spec(tuning={"tail_steps": 2}))
        self.assertEqual(
            ring.cpp_cluster_sequence({"cluster_dim": (2, 4)}),
            "ck_tile::sequence<4, 2, 1>",
        )

    def test_expand(self):
        tunings = ring.expand_tuning_config(
            {"cluster_dim": {"values": [[4, 4], [2, 4]]}, "tail_steps": [0, 1]}
        )
        self.assertEqual(len(tunings), 4)
        self.assertEqual(
            {(t["cluster_dim"], t["tail_steps"]) for t in tunings},
            {((4, 4, 1), 0), ((4, 4, 1), 1), ((2, 4, 1), 0), ((2, 4, 1), 1)},
        )
        with self.assertRaisesRegex(
            ValueError, "comp_tdm_ring tuning tail_steps must be"
        ):
            ring.expand_tuning_config({"tail_steps": {"values": []}})


class TestParity(unittest.TestCase):
    """The Python half of parity_cases.py; test_mx_gemm_tdm_ring_host.cpp checks the C++ half."""

    def test_rows(self):
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(parity_cases.python_reason(row), row["reason"])

    def test_render_inc(self):
        # CMake generates the C++ half at build time: one check per row.
        inc = parity_cases.render_inc()
        names = [row["name"] for row in parity_cases.PARITY_CASES]
        self.assertEqual(len(set(names)), len(names))
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(inc.count(f'("{row["name"]}", '), 1)
                self.assertIn(f'"{row["reason"]}");', inc)
        self.assertIn("ck_tile::GemmPipelineScheduler::Interwave>", inc)

    def test_every_reason_covered(self):
        rows = {row["reason"] for row in parity_cases.PARITY_CASES}
        unreachable = set(parity_cases.HOST_UNREACHABLE)
        self.assertFalse(rows & unreachable)
        self.assertEqual(
            rows | unreachable, set(ring.REASONS) | set(ring.KERNEL_REASONS)
        )

    def test_unreachable_reasons_are_unreachable(self):
        # Every FP6 tile the ring's rules name (tile_m and tile_n 16 to 512, tile_k 128 to 512) with
        # its wave group and atom: lds_capacity never comes back.
        sizes = (16, 32, 64, 128, 256, 512)
        for tile_m, tile_n, tile_k in itertools.product(sizes, sizes, (128, 256, 512)):
            reason = _spec(
                tile={"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k}
            ).validate(False)
            self.assertNotIn(reason, parity_cases.HOST_UNREACHABLE)

    def test_problem_rows_sit_on_valid_instances(self):
        # check_problem instantiates the pipeline, whose static_assert needs the policy's
        # GetReason to be Ok.
        for row in parity_cases.PARITY_CASES:
            if row["mnk"] == (0, 0, 0):
                continue
            with self.subTest(row=row["name"]):
                spec = parity_cases.row_spec(row)
                self.assertEqual(ring.validate_instance(spec, row["tuning"]), "ok")

    def test_enum_matches_reasons(self):
        text = _POLICY_HPP.read_text()
        enum = re.search(r"enum class MxTdmRingReason : int\s*\{(.*?)\};", text, re.S)
        names = re.findall(r"\b([A-Z]\w*)\b", enum.group(1))
        start = text.index("mx_tdm_ring_reason_code(MxTdmRingReason r)")
        end = text.index("mx_tdm_ring_reason_message(MxTdmRingReason r)")
        cases = re.findall(
            r'case MxTdmRingReason::(\w+): return "(\w+)";', text[start:end]
        )
        self.assertEqual([name for name, _ in cases], names)
        self.assertEqual(tuple(code for _, code in cases), ring.REASONS)
        # The kernel's reasons follow the pipeline's (MxGemmKernel::GetUnsupportedReason).
        problem = _POLICY_HPP.with_name("mx_gemm_tdm_problem.hpp").read_text()
        kernel = re.findall(r'kMxTdm\w+ReasonCode = "(\w+)";', problem)
        self.assertEqual(tuple(kernel), ring.KERNEL_REASONS)


class TestValidationUtils(unittest.TestCase):
    def test_registered_for_gfx1250_only(self):
        self.assertIn("comp_tdm_ring", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx1250"])
        self.assertNotIn("comp_tdm_ring", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])
        self.assertIn(
            "gfx1250", EXT.reject_reason(TILE, "fp6", "fp6", "fp16", "gfx950")
        )

    def test_reject_reason(self):
        def reason(*types, tuning=None, **tile):
            return EXT.reject_reason({**TILE, **tile}, *types, "gfx1250", tuning)

        self.assertEqual(reason("fp6", "fp6", "bf16"), "")
        self.assertEqual(reason("fp6", "fp6", "fp8"), "")
        self.assertIn("dtype", reason("fp4", "fp4", "fp16"))
        self.assertIn("does not support", reason("fp6", "fp6", "fp32"))
        self.assertIn("tile", reason("fp6", "fp6", "bf16", tile_k=512))
        self.assertIn("traits", reason("fp6", "fp6", "bf16", tuning={"tail_steps": 2}))
        self.assertIn("unknown", reason("fp6", "fp6", "bf16", tuning={"edge": False}))

    def test_traits(self):
        ok = vu.is_trait_combination_valid
        args = ("mx_gemm", "rcr")
        self.assertTrue(
            ok("comp_tdm_ring", "tdm", "intrawave", False, *args, False, False, False)
        )
        for combo in (
            ("cshuffle", "intrawave", False, False),
            ("tdm", "interwave", False, False),
            ("tdm", "intrawave", True, False),
            ("tdm", "intrawave", False, True),
        ):
            epilogue, scheduler, persistent, pad = combo
            with self.subTest(combo=combo):
                self.assertFalse(
                    ok(
                        "comp_tdm_ring",
                        epilogue,
                        scheduler,
                        persistent,
                        *args,
                        pad,
                        pad,
                        False,
                    )
                )

    def test_tiles(self):
        def valid(dtype="fp6", **tile):
            dims = [{**TILE, **tile}[k] for k in TILE]
            return vu.is_tile_config_valid(
                *dims,
                dtype,
                dtype,
                "fp16",
                "comp_tdm_ring",
                "rcr",
                "gfx1250",
                "mx_gemm",
            )

        self.assertTrue(valid())
        self.assertTrue(valid(tile_m=128, tile_n=128))
        self.assertFalse(valid(dtype="fp4"))
        self.assertFalse(valid(tile_n=64))
        self.assertFalse(valid(tile_k=512))
        self.assertFalse(valid(warp_m=4, warp_n=1))
        self.assertFalse(valid(warp_tile_m=32))


class TestTileEngine(unittest.TestCase):
    def test_builder_rejects_comp_tdm_ring(self):
        with tempfile.TemporaryDirectory() as cfg_dir, tempfile.TemporaryDirectory() as tmp:
            config = _write_ring_config(cfg_dir)
            result = subprocess.run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--working_path",
                    tmp,
                    "--datatype",
                    "fp8",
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
            self.assertIn("comp_tdm_ring runs through the dispatcher", result.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_pipeline_tuning_config_sections(self):
        # pipeline_tuning_config tunes each pipeline of a sweep from its own section; a flat
        # tuning_config is comp_tdm_scheduled's, and the ring then takes its defaults.
        config = _ring_config(clusters=((2, 4),))
        config["trait_config"]["pipeline"]["values"] = [
            "comp_tdm_scheduled",
            "comp_tdm_ring",
        ]
        config["pipeline_tuning_config"]["comp_tdm_scheduled"] = {
            "cluster_dim": {"values": [[2, 2]]}
        }

        def clusters(cfg_json):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "both.json"
                path.write_text(json.dumps(cfg_json))
                cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
            return sorted(
                {(c.pipeline, tuple(c.tuning["cluster_dim"][:2])) for c in cfgs}
            )

        self.assertEqual(
            clusters(config),
            [("comp_tdm_ring", (2, 4)), ("comp_tdm_scheduled", (2, 2))],
        )
        config["tuning_config"] = config.pop("pipeline_tuning_config")[
            "comp_tdm_scheduled"
        ]
        self.assertEqual(
            clusters(config),
            [("comp_tdm_ring", (4, 4)), ("comp_tdm_scheduled", (2, 2))],
        )
        # Without comp_tdm_scheduled in the sweep, a flat tuning_config would tune nothing.
        config["trait_config"]["pipeline"]["values"] = ["comp_tdm_ring"]
        config["tuning_config"] = {"cluster_dim": {"values": [[2, 4]]}}
        with self.assertRaisesRegex(ValueError, "the sweep does not build"):
            clusters(config)

    def test_ring_takes_fp6_only(self):
        reason = codegen.mx_datatype_pipeline_reject_reason
        self.assertEqual(reason("comp_tdm_ring", "fp6"), "")
        self.assertEqual(reason("comp_tdm_scheduled", "fp6"), "")
        self.assertEqual(reason("comp_tdm_ring", "fp4"), "comp_tdm_ring runs fp6 only")
        self.assertEqual(
            reason("comp_async", "fp6"),
            "fp6 runs on comp_tdm, comp_tdm_v2, comp_tdm_scheduled, comp_tdm_ring only",
        )
        for dtype in ("fp4", "fp8"):
            cfgs = mx.expand_mx_sweep(
                _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json", "gfx1250", dtype
            )
            self.assertEqual(cfgs, [], dtype)


def _cfg(**extra):
    return {
        "datatype": "fp6",
        "layout": "rcr",
        "gpu_target": "gfx1250",
        "pipeline": "comp_tdm_ring",
        "tile_config": dict(TILE),
        **extra,
    }


def _kernel_config(**extra):
    return mx.MxGemmKernelConfig(
        datatype="fp6", gpu_target="gfx1250", pipeline="comp_tdm_ring", **TILE, **extra
    )


class TestDispatcher(unittest.TestCase):
    def test_names(self):
        self.assertEqual(codegen.kernel_name(_cfg()), BASE + "_c4x4")
        self.assertEqual(
            codegen.kernel_name(
                _cfg(c_datatype="bf16", cluster_dim=[2, 4], gl2_prefetch_distance=2)
            ),
            BASE + "_cbf16_c2x4_pf2",
        )
        self.assertEqual(
            codegen.kernel_name(_cfg(tail_steps=1, wide_a=True)),
            BASE + "_c4x4_tail_widea",
        )

    def test_rejects(self):
        for cfg, pattern in (
            (_cfg(datatype="fp4"), "comp_tdm_ring runs fp6 only"),
            (_cfg(tail_steps=2), "traits"),
            (_cfg(cluster_dim=[8, 4]), "cluster_size"),
            (_cfg(pad_m=True), "comp_tdm_ring takes no padding$"),
            # comp_tdm_scheduled's tuning keys are not the ring's.
            (
                _cfg(lds_buffers=3),
                r"comp_tdm_ring takes no tuning keys \['lds_buffers'\]",
            ),
            (_cfg(edge_m=False), r"comp_tdm_ring takes no tuning keys \['edge_m'\]"),
            (_cfg(register_scales=True), "comp_tdm_ring takes no tuning keys"),
            (_cfg(epilogue="cshuffle"), "epilogue"),
            (_cfg(gpu_target="gfx950"), "gfx950"),
            (_cfg(c_datatype="fp32"), "c_datatype must be one of"),
            (_cfg(tile_config={**TILE, "tile_k": 512}), "tile"),
            (_cfg(tile_config={**TILE, "tile_n": 64}), "tile"),
            (
                _cfg(pipeline="comp_tdm", datatype="fp4", cluster_dim=[2, 2]),
                "only for comp_tdm_ring, comp_tdm_scheduled",
            ),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(
                ValueError, pattern
            ):
                codegen.kernel_name(cfg)

    def test_header(self):
        cfg = _cfg(
            c_datatype="bf16",
            cluster_dim=[2, 4],
            tail_steps=1,
            wide=True,
            tile_config={**TILE, "tile_n": 128},
        )
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), cfg)
            header = path.read_text()
        self.assertTrue(
            path.name.endswith("_256x128x256_2x2x1_16x16x128_cbf16_c2x4_tail_wide.hpp")
        )
        self.assertIn("_comp_tdm_ring_tdm_", path.name)
        self.assertIn("// comp_tdm_ring (MxGemmPipelineAgBgCrCompTDMRing)", header)
        self.assertIn("using Cluster = ck_tile::sequence<4, 2, 1>;", header)
        self.assertIn(
            "using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<4>;", header
        )
        self.assertIn(
            "using Traits = ck_tile::MxTdmRingGemmTraits<true, true, true>;",
            header,
        )
        self.assertIn(
            "using Pipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMRing<", header
        )
        self.assertIn("ck_tile::MxGemmTdmProblem<", header)
        self.assertIn("ck_tile::MxTdmStoreEpilogue<P, true>>;", header)
        self.assertIn(
            "return KernelOf<Pipeline>::GetUnsupportedReason(m, n, k) == nullptr;",
            header,
        )
        self.assertIn("KMajorScales = true", header)
        self.assertIn("using ADataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using BDataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using CDataType = ck_tile::bf16_t;", header)

    def test_kernel_config(self):
        kcfg = _kernel_config(
            c_datatype="bf16", tuning={"cluster_dim": (2, 4), "wide": True}
        )
        cfg = kcfg.to_codegen_config()
        self.assertEqual(cfg["epilogue"], "tdm")
        self.assertEqual(cfg["cluster_dim"], [2, 4, 1])
        self.assertNotIn("lds_buffers", cfg)
        self.assertTrue(kcfg.is_valid())
        name = codegen.kernel_name(cfg)
        self.assertEqual(name, BASE + "_cbf16_c2x4_wide")
        # The local fallback name carries the same tuning suffix.
        self.assertTrue(kcfg._fallback_name().endswith("_cbf16_c2x4_wide"))
        # A key of comp_tdm_scheduled's tuning is not the ring's.
        typo = _kernel_config(tuning={"split_b_lds_read": False})
        self.assertFalse(typo.is_valid())
        with self.assertRaisesRegex(ValueError, "unknown comp_tdm_ring tuning keys"):
            typo.to_codegen_config()
        fp8 = mx.MxGemmKernelConfig(
            datatype="fp8", gpu_target="gfx1250", pipeline="comp_tdm_ring", **TILE
        )
        self.assertFalse(fp8.is_valid())

    def test_name_falls_back_per_tuning(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="boom")
        with mock.patch.object(mx.subprocess, "run", return_value=failed):
            names = [
                _kernel_config(tuning={"cluster_dim": c}).name for c in ((1, 1), (2, 4))
            ]
        self.assertNotEqual(names[0], names[1])
        self.assertTrue(names[0].endswith("_16x16x128_c1x1"), names[0])
        self.assertTrue(names[1].endswith("_16x16x128_c2x4"), names[1])

    def test_fit_to_problem(self):
        # Fitting keeps the tuning's K tail, sets the wide traits a problem needs and drops the
        # problems the instance cannot run.
        def fit(cfg, M, N, K):
            fitted = shape_fit.fit_to_problem(cfg, M, N, K)
            return fitted and fitted.tuning

        maf = _kernel_config(c_datatype="bf16")
        self.assertFalse(fit(maf, 3072, 4096, 65536)["wide_a"])
        self.assertIsNone(fit(maf, 49152, 16, 32768))  # N 16 is not a whole tile
        self.assertIsNone(
            fit(maf, 256, 2048, 2048)
        )  # the cluster does not divide the grid
        self.assertIsNone(fit(maf, 2048, 2048, 2048 + 16))  # K is not a whole period
        wide = fit(maf, 2048, 2048, (1 << 21) + 2048 * 16)
        self.assertEqual(
            (wide["wide_a"], wide["wide_b"], wide["wide_e"]), (True, True, False)
        )
        tail = _kernel_config(tuning={"cluster_dim": (1, 1), "tail_steps": 1})
        self.assertEqual(fit(tail, 256, 2048, 2048 + 16)["tail_steps"], 1)
        self.assertEqual(fit(tail, 256, 2048, 2048)["tail_steps"], 1)
        # Fitting sets exactly the wide traits a problem needs: it narrows a wide tuning too.
        narrowed = fit(_kernel_config(tuning={"wide": True}), 3072, 4096, 65536)
        self.assertEqual(
            (narrowed["wide_a"], narrowed["wide_b"], narrowed["wide_e"]),
            (False, False, False),
        )
        c1 = _kernel_config(tuning={"cluster_dim": (1, 1)})
        self.assertIsNone(fit(c1, 250, 256, 2048))  # M is not a whole tile
        self.assertIsNone(
            fit(c1, 262144, 256, 2048 * 140)
        )  # the scales pass 2^31 bytes
        # A tuning the rules reject runs no problem; an invalid tuning is an error.
        bad = _kernel_config(tuning={"cluster_dim": (1, 1), "tail_steps": 2})
        self.assertIsNone(fit(bad, 256, 256, 2048))
        with self.assertRaisesRegex(ValueError, "unknown comp_tdm_ring tuning keys"):
            EXT.fit_to_problem(TILE, {"gl2_distance": 2}, "fp6", 256, 256, 2048)
        with self.assertRaisesRegex(ValueError, "cluster_dim must be"):
            EXT.fit_to_problem(TILE, {"cluster_dim": [2.5, 2]}, "fp6", 256, 256, 2048)

    def test_compile_flags(self):
        run_result = mock.Mock(returncode=0, stderr="")
        with mock.patch.object(mx, "_mx_codegen_flags", return_value=()):
            with mock.patch.object(
                mx.subprocess, "run", return_value=run_result
            ) as run:
                self.assertTrue(
                    mx._compile_kernel(
                        Path("k.hpp"), Path("k.so"), "gfx1250", "comp_tdm_ring"
                    )
                )
        cmd = run.call_args.args[0]
        self.assertIn("-amdgpu-expert-scheduling-mode", cmd)
        for flag in EXT.compile_flags[1::2]:
            self.assertIn(flag, cmd)


class TestConfigs(unittest.TestCase):
    def test_tuned_instance_in_tuning_config(self):
        # The tuning sweep holds example 56's ring instance (MAF) with a K tail, here with a
        # bf16 C.
        path = _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype="bf16")
        [cfg] = [c for c in cfgs if c.name == BASE + "_cbf16_c4x4_tail"]
        with tempfile.TemporaryDirectory() as out:
            header = codegen.generate_kernel(
                Path(out), cfg.to_codegen_config()
            ).read_text()
        self.assertIn("using Cluster = ck_tile::sequence<4, 4, 1>;", header)
        self.assertIn("CompTDMRingPolicy<4>;", header)
        self.assertIn("MxTdmRingGemmTraits<false, false, true>;", header)
        self.assertIn("ck_tile::MxTdmStoreEpilogue<P>>;", header)

    def test_tuning_config(self):
        path = _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json"
        config = json.loads(path.read_text())
        tuning_config = config["pipeline_tuning_config"]["comp_tdm_ring"]
        # Every tuning key the ring takes, but the wide traits fitting sets per problem.
        self.assertEqual(
            set(tuning_config),
            {*ring.TUNING_DEFAULTS, *ring.SHAPE_DEFAULTS} - set(ring.FITTED_KEYS),
        )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        self.assertEqual(
            {(c.datatype, c.pipeline) for c in cfgs}, {("fp6", "comp_tdm_ring")}
        )
        # Every tile and every value listed survives the rules: the full product.
        tiles = {(c.tile_m, c.tile_n) for c in cfgs}
        self.assertEqual(tiles, set(itertools.product(ring.TILE_MN, repeat=2)))
        product = 1
        for entry in tuning_config.values():
            product *= len(entry["values"])
        self.assertEqual(len(cfgs), len(tiles) * product)
        # 4 tiles, 11 clusters, 3 GL2 prefetch distances, every kernel with a K tail.
        self.assertEqual(len(cfgs), 132)
        self.assertEqual({c.tuning["tail_steps"] for c in cfgs}, {1})
        for key, entry in tuning_config.items():
            with self.subTest(key=key):
                want = {ring.normalize_tuning({key: v})[key] for v in entry["values"]}
                self.assertEqual({c.tuning[key] for c in cfgs}, want)
        names = [c.name for c in cfgs]
        self.assertEqual(len(set(names)), len(names))

    def test_bridge_ci_config(self):
        path = _CONFIGS / "bridge_ci_config_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        ring_cfgs = [c for c in cfgs if c.pipeline == "comp_tdm_ring"]
        self.assertEqual(
            sorted((c.tile_m, c.tile_n) for c in ring_cfgs), [(128, 128), (128, 256)]
        )
        # The example problems each ring kernel runs.
        problems = json.loads((_CONFIGS / "example_problems.json").read_text())[
            "problems"
        ]
        for c in ring_cfgs:
            with self.subTest(name=c.name):
                self.assertTrue(
                    any(
                        shape_fit.fit_to_problem(c, p["M"], p["N"], p["K"])
                        for p in problems
                    )
                )


class TestSweepDriver(unittest.TestCase):
    """mx_gemm_full_benchmark.py --shape-specialize with the builds and the measurements
    replaced: the ring's kernels, fitted to each problem, run beside comp_tdm_scheduled's on the
    problems the ring's rules take, and a ring kernel that runs none of the problems is not
    built."""

    @classmethod
    def setUpClass(cls):
        import mx_gemm_full_benchmark

        cls.drv = mx_gemm_full_benchmark
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fp6_problems = Path(cls._tmp.name) / "fp6_problems.json"
        cls.fp6_problems.write_text(json.dumps({"problems": FP6_PROBLEMS}))
        # Two ring kernels: clusters 4 x 4 (example 56's MAF instance) and 2 x 4.
        cls.ring_config = _write_ring_config(cls._tmp.name, ((4, 4), (2, 4)))
        # comp_tdm_scheduled's compute-bound FP6 kernels, fitted per problem as the ring's are.
        cls.fp6_comp = FP6_COMP

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _main(self, *configs, problems=None, extra=()):
        drv = self.drv
        problems = problems or self.fp6_problems
        built, measured = [], {}

        def build(configs, **kwargs):
            built.extend(configs)
            return [Path(f"/nonexistent/{c.name}.so") for c in configs]

        def bench(problems, pairs, kernels, *args, **kwargs):
            measured.update(problems=problems, pairs=pairs, kernels=kernels)
            return {"measurements": 0, "failures": 0, "skipped": 0, "seconds": 0.0}

        argv = [
            "mx_gemm_full_benchmark.py",
            *map(str, configs),
            "--arch",
            "gfx1250",
            "--dtype",
            "fp6",
            "--c-dtype",
            "bf16",
            "--problems",
            str(problems),
            "--devices",
            "0,",
            "--shape-specialize",
            *extra,
        ]
        with contextlib.ExitStack() as stack:
            for patch in (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(drv, "setup_multiple_mx_gemm_dispatchers", build),
                mock.patch.object(drv.gfb, "resolve_devices", return_value=["0"]),
                mock.patch.object(drv.gfb, "benchmark_on_devices", bench),
                mock.patch.object(drv.gfb, "print_summary"),
                mock.patch("builtins.print"),
            ):
                stack.enter_context(patch)
            rc = drv.main()
        return rc, built, measured

    def test_side_by_side(self):
        rc, built, measured = self._main(self.fp6_comp, self.ring_config)
        self.assertEqual(rc, 0)
        self.assertEqual(
            sorted(
                c.name.rsplit("_", 1)[-1]
                for c in built
                if c.pipeline == "comp_tdm_ring"
            ),
            ["c2x4", "c4x4"],
        )
        self.assertGreater(sum(c.pipeline == "comp_tdm_scheduled" for c in built), 0)
        names = [cfg.name for cfg, _ in measured["kernels"]]
        shapes = [(p["M"], p["N"], p["K"]) for p in measured["problems"]]
        ring_ran = {
            shape: {
                names[i].rsplit("_", 1)[-1]
                for i in idx
                if "_comp_tdm_ring_" in names[i]
            }
            for shape, idx in zip(shapes, measured["pairs"])
        }
        # MAF and 2048 x 2048 x 65536 on both ring kernels (both clusters divide their tile
        # grids); 256 x 2048 x 2048 and the MAB shapes on none: 256 x 2048 has one M tile, which
        # neither cluster divides, and N 16 is not a whole ring tile.
        for shape in ((3072, 4096, 65536), (4096, 4096, 65536), (2048, 2048, 65536)):
            self.assertEqual(ring_ran[shape], {"c4x4", "c2x4"}, shape)
        for shape in ((256, 2048, 2048), (49152, 16, 32768), (65536, 16, 65536)):
            self.assertEqual(ring_ran[shape], set(), shape)

    def test_k_tail(self):
        # A K that is not a multiple of the ring's period: a ring kernel runs it only with a K
        # tail, and is not built otherwise.
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp) / "k.json"
            problems.write_text(
                json.dumps({"problems": [{"M": 3072, "N": 4096, "K": 65000}]})
            )
            for tails in ((0,), (0, 1)):
                with self.subTest(tails=tails):
                    config = _write_ring_config(
                        tmp, tail_steps=tails, name=f"r{len(tails)}.json"
                    )
                    rc, built, measured = self._main(config, problems=problems)
                    self.assertEqual(rc, 0)
                    self.assertEqual(
                        [c.tuning["tail_steps"] for c in built],
                        [1] if 1 in tails else [],
                    )

    def test_ring_kernels_running_no_problem_are_not_built(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp) / "mab.json"
            problems.write_text(
                json.dumps({"problems": [{"M": 49152, "N": 16, "K": 32768}]})
            )
            rc, built, measured = self._main(
                self.ring_config, problems=problems, extra=("--compile-only",)
            )
        self.assertEqual(rc, 0)
        self.assertEqual(built, [])
        self.assertEqual(measured, {})


if __name__ == "__main__":
    unittest.main()
