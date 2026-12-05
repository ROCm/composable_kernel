# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of the 58_gdpa code generator: the instance inventory, the dispatch
constraints, and the generated dispatcher compiled for the host against stub
kernels (which instance a call selects)."""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_CK_ROOT = Path(__file__).resolve().parents[3]
_GDPA_DIR = _CK_ROOT / "example" / "ck_tile" / "58_gdpa"
sys.path.insert(0, str(_GDPA_DIR))

from codegen.ops import gdpa_fwd  # noqa: E402

_TILE = "b128x32x32x128x32x128_r4x1x1_r4x1x1_w16x16x32_w16x16x32"

# The instances: batch mode has unpadded ones only, which take any length.
_EXPECTED_BLOBS = sorted(
    f"gdpa_fwd_d128_{dtype}_{mode}_{_TILE}_{path}_{pad}_fast_gelu_gfx125.cpp"
    for dtype in ("fp16", "bf16")
    for mode, pad in (("batch", "npad"), ("group", "pssk"))
    for path in (
        *(
            f"o1_mega{norms}{args}{keys}"
            for norms in ("", "_qres", "_ln", "_qres_ln")
            for args in ("", "_affine")
            for keys in ("", "_stream")
        ),
        *(
            f"o1_mega{norms}_affine_stream_resq"
            for norms in ("", "_qres", "_ln", "_qres_ln")
        ),
        "o1_resident",
        "qloop",
    )
)

_GFX125_GDPA_RESIDENT = (
    "a.max_seqlen_k > 0 && a.max_seqlen_k <= 384 && "
    "1LL * a.batch * a.nhead_q * ((a.max_seqlen_q + 12287) / 12288) >= 2LL * num_cus"
)

_O_LAYOUT = (
    "a.hdim_q == 128 && a.hdim_v == 128 && reinterpret_cast<uintptr_t>(a.o_ptr) % 16 == 0 && "
    "a.stride_o >= 0 && a.stride_o % 8 == 0 && a.nhead_stride_o % 8 == 0 && "
    "(t.is_group_mode || a.batch_stride_o % 8 == 0) && "
    "127 * static_cast<uint64_t>(a.stride_o) * 2 + 256 <= (uint64_t{1} << 32)"
)


class TestInventory(unittest.TestCase):
    def test_inventory(self):
        kernels = gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None)
        self.assertEqual(sorted(k.filename for k in kernels), _EXPECTED_BLOBS)

    def test_no_instances_without_gfx125(self):
        self.assertEqual(gdpa_fwd.get_gdpa_fwd_blobs(["gfx942"], None), [])

    def test_filter(self):
        kernels = gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], "*_bf16_group_*")
        self.assertEqual(
            sorted(k.filename for k in kernels),
            [b for b in _EXPECTED_BLOBS if "_bf16_group_" in b],
        )

    def test_list_blobs_matches_write_blobs(self):
        with tempfile.TemporaryDirectory() as d:
            listed = Path(d) / "list.txt"
            gdpa_fwd.list_blobs(["gfx1250"], listed, None)
            out = Path(d) / "out"
            out.mkdir()
            gdpa_fwd.write_blobs(["gfx1250"], out, None)
            names = sorted(Path(p).name for p in listed.read_text().split())
            self.assertEqual(names, sorted(_EXPECTED_BLOBS + ["gdpa_fwd_api.cpp"]))
            self.assertEqual(sorted(p.name for p in out.iterdir()), names)


class TestConstraints(unittest.TestCase):
    def test_resident_constraint(self):
        self.assertEqual(gdpa_fwd.GFX125_GDPA_RESIDENT, _GFX125_GDPA_RESIDENT)
        for k in gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None):
            cond = k.dispatch_condition()
            self.assertIn(_O_LAYOUT, cond, k.filename)
            self.assertEqual(
                _GFX125_GDPA_RESIDENT in cond, "resident" in k.filename, k.filename
            )

    def test_resident_instance_uses_team_size_4(self):
        for k in gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None):
            src = k.render()
            resident = "resident" in k.filename
            mega = "_mega" in k.filename
            self.assertEqual(
                src.startswith("#define CK_TILE_WARP_TEAM_SIZE 4\n"), resident or mega
            )
            policy = (
                "GdpaResidentPolicy"
                if resident
                else (
                    "GdpaQLoopPolicy"
                    if not mega
                    else "GdpaMegaPolicy<{}, {}, {}, {}, {}>".format(
                        "true" if "_qres" in k.filename else "false",
                        "true" if "_ln_" in k.filename else "false",
                        "true" if "_affine" in k.filename else "false",
                        "true" if "_stream" in k.filename else "false",
                        "true" if "_resq" in k.filename else "false",
                    )
                )
            )
            self.assertIn(f"ck_tile::BlockFmhaPipelineQRKSVSTdm{policy}", src)
            self.assertIn("ck_tile::BlockAttentionActivationEnum::FAST_GELU", src)


class TestNoFmhaImport(unittest.TestCase):
    def test_no_fmha_import(self):
        files = list(_GDPA_DIR.glob("codegen/**/*.py")) + [_GDPA_DIR / "generate.py"]
        self.assertTrue(files)
        for f in files:
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for n in names:
                    self.assertNotIn("fmha", n, f"{f} imports {n}")
            self.assertNotIn("01_fmha", f.read_text(), str(f))


# The stub gdpa_fwd.hpp gives the generated dispatcher its types; each instance's
# gdpa_fwd_ prints its trait, so a run tells which instance a call selected.
_HOST_HIP_STUB = """#pragma once
#include <cstdlib>
constexpr int hipSuccess = 0;
struct hipDeviceProp_t { int multiProcessorCount = 256; };
inline int hipGetDeviceCount(int* n) { *n = 1; return hipSuccess; }
inline int hipGetDevice(int* device) { *device = 0; return hipSuccess; }
inline int hipGetDeviceProperties(hipDeviceProp_t* props, int) {
    const char* value = std::getenv("GDPA_TEST_NUM_CUS");
    if(value != nullptr) props->multiProcessorCount = std::atoi(value);
    return hipSuccess;
}
"""

_HOST_GDPA_STUB = """#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <typeinfo>
namespace ck_tile {
using index_t = int;
struct stream_config {};
struct gfx125_t {};
enum class BlockAttentionActivationEnum { SOFTMAX = 0, FAST_GELU = 1 };
inline std::string get_device_name() {
    const char* value = std::getenv("GDPA_TEST_DEVICE");
    return value == nullptr ? "gfx1250" : value;
}
}
struct GdpaFwdFp16 {};
struct GdpaFwdBf16 {};
struct gdpa_fwd_traits {
    int hdim_q; int hdim_v; std::string data_type; bool is_group_mode;
    ck_tile::BlockAttentionActivationEnum activation;
    bool fused_rms_norm = false; bool fused_q_residual_add = false; bool fused_layernorm = false;
};
struct gdpa_fwd_args {
    const void* o_ptr; int batch; int max_seqlen_q; int max_seqlen_k; int hdim_q; int hdim_v;
        int nhead_q; int nhead_k; long stride_o; long nhead_stride_o; long batch_stride_o;
    const void* rms_norm_weight_ptr = nullptr; const void* layernorm_weight_ptr = nullptr;
    const void* layernorm_bias_ptr = nullptr; const void* norm_residual_ptr = nullptr;
    const void* q_ptr = nullptr; long stride_q = 0; long nhead_stride_q = 0; long batch_stride_q = 0;
    int seqlen_q = 0; int seqlen_k = 0; float scale_s = 1;
};
template <ck_tile::index_t HDim_, typename DataType_, bool kIsGroupMode_, ck_tile::index_t kBlockPerCu_,
          bool kPadS_, bool kPadSK_, ck_tile::BlockAttentionActivationEnum Activation_,
          bool kRmsNorm_ = false, bool kQResidual_ = false, bool kLayerNorm_ = false,
          bool kAffine_ = false, bool kStreamKV_ = false, bool kQKept_ = false>
struct gdpa_fwd_traits_ {};
template <typename Traits_, typename Arch_>
float gdpa_fwd_(const ck_tile::stream_config&, gdpa_fwd_args) {
    std::printf("%s\\n", __PRETTY_FUNCTION__);
    return 0;
}
float gdpa_fwd(gdpa_fwd_traits, gdpa_fwd_args, const ck_tile::stream_config&);
"""

_HOST_MAIN = """#include "gdpa_fwd.hpp"
int main(int argc, char** argv) {
    // dtype hdim group activation batch nhead max_seqlen_q max_seqlen_k o_misalign nhead_k
        // norms (1: RMS norm, 2: Q residual, 4: layer norm; arguments: 8: an RMS norm weight,
    // 16: a layer norm weight, 32: a layer norm bias, 64: a residual, 128: the residual is Q,
    // 256: ... at another row stride)
    gdpa_fwd_traits t{std::atoi(argv[2]), std::atoi(argv[2]), argv[1], std::atoi(argv[3]) != 0,
                      static_cast<ck_tile::BlockAttentionActivationEnum>(std::atoi(argv[4]))};
    const int norms = std::atoi(argv[11]);
    t.fused_rms_norm = norms & 1; t.fused_q_residual_add = norms & 2; t.fused_layernorm = norms & 4;
    alignas(16) static char o[64];
    const int nhead = std::atoi(argv[6]);
    gdpa_fwd_args a{o + std::atoi(argv[9]), std::atoi(argv[5]), std::atoi(argv[7]), std::atoi(argv[8]),
                    t.hdim_q, t.hdim_v, nhead, std::atoi(argv[10]), 128L * nhead, 128L,
                    128L * nhead * std::atoi(argv[7])};
        if(norms & 8) a.rms_norm_weight_ptr = o;
    if(norms & 16) a.layernorm_weight_ptr = o;
    if(norms & 32) a.layernorm_bias_ptr = o;
    if(norms & 64) a.norm_residual_ptr = o;
    a.seqlen_q = a.max_seqlen_q; a.seqlen_k = a.max_seqlen_k;
    a.q_ptr = (norms & 128) ? o : o + 32;
    a.stride_q = a.stride_o + ((norms & 256) ? 8 : 0);
    a.nhead_stride_q = a.nhead_stride_o; a.batch_stride_q = a.batch_stride_o;
    if(gdpa_fwd(t, a, ck_tile::stream_config{}) < 0) std::printf("none\\n");
    return 0;
}
"""

_HOST_CXX = shutil.which("c++")


@unittest.skipIf(_HOST_CXX is None, "no host C++ compiler")
class TestDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        d = Path(cls._dir.name)
        (d / "hip").mkdir()
        (d / "hip" / "hip_runtime.h").write_text(_HOST_HIP_STUB)
        (d / "gdpa_fwd.hpp").write_text(_HOST_GDPA_STUB)
        (d / "main.cpp").write_text(_HOST_MAIN)
        api = gdpa_fwd.render_api(gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None))
        (d / "gdpa_fwd_api.cpp").write_text(api)
        cls._exe = d / "dispatch"
        subprocess.run(
            [
                _HOST_CXX,
                "-std=c++17",
                "-I",
                str(d),
                str(d / "main.cpp"),
                str(d / "gdpa_fwd_api.cpp"),
                "-o",
                str(cls._exe),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def select(
        self,
        dtype="bf16",
        hdim=128,
        group=1,
        activation=1,
        batch=768,
        nhead=3,
        seqlen_q=5253,
        seqlen_k=256,
        o_misalign=0,
        nhead_k=None,
        num_cus=256,
        device="gfx1250",
        norms=0,
    ):
        env = dict(os.environ, GDPA_TEST_NUM_CUS=str(num_cus), GDPA_TEST_DEVICE=device)
        out = subprocess.run(
            [
                str(self._exe),
                dtype,
                str(hdim),
                str(group),
                str(activation),
                str(batch),
                str(nhead),
                str(seqlen_q),
                str(seqlen_k),
                str(o_misalign),
                str(nhead if nhead_k is None else nhead_k),
                str(norms),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()
        if out == "none":
            return None
        m = re.search(
            r"gdpa_fwd_traits_<128, (GdpaFwd\w+), (\w+), (-?\d+), (\w+), (\w+), "
            r"ck_tile::BlockAttentionActivationEnum::FAST_GELU, "
            r"(\w+), (\w+), (\w+), (\w+), (\w+), (\w+)>",
            out,
        )
        self.assertIsNotNone(m, out)
        dt, grp, occ, pad_s, pad_sk, rms, qres, ln, affine, stream, kept = m.groups()
        mega = (
            "mega"
            + ("_qres" if qres == "true" else "")
            + ("_ln" if ln == "true" else "")
            + ("_affine" if affine == "true" else "")
            + ("_stream" if stream == "true" else "")
            + ("_resq" if kept == "true" else "")
        )
        return (
            dt,
            grp == "true",
            mega if rms == "true" else "resident" if occ == "1" else "qloop",
            pad_s == "true",
            pad_sk == "true",
        )

    def test_big_grid_selects_resident(self):
        for seqlen_q in (5252, 5253):
            self.assertEqual(
                self.select(seqlen_q=seqlen_q),
                ("GdpaFwdBf16", True, "resident", True, True),
            )
        self.assertEqual(
            self.select(dtype="fp16"), ("GdpaFwdFp16", True, "resident", True, True)
        )

    def test_long_queries_select_resident(self):
        self.assertEqual(self.select(seqlen_q=12288)[2], "resident")

    def test_batch_mode_selects_unpadded(self):
        self.assertEqual(
            self.select(group=0), ("GdpaFwdBf16", False, "resident", False, False)
        )
        self.assertEqual(
            self.select(group=0, seqlen_k=385),
            ("GdpaFwdBf16", False, "qloop", False, False),
        )

    def test_long_keys_select_qloop(self):
        self.assertEqual(self.select(seqlen_k=384)[2], "resident")
        self.assertEqual(self.select(seqlen_k=385)[2], "qloop")

    def test_small_grid_selects_qloop(self):
        # 2 * 256 CUs: 512 blocks of 12288 rows at least
        self.assertEqual(self.select(batch=256, nhead=2, seqlen_q=1000)[2], "resident")
        self.assertEqual(self.select(batch=255, nhead=2, seqlen_q=1000)[2], "qloop")
        self.assertEqual(self.select(batch=128, nhead=2, seqlen_q=12289)[2], "resident")
        self.assertEqual(self.select(batch=256, nhead=2, num_cus=257)[2], "qloop")

    def test_norms_select_mega(self):
        # the RMS norm (1), with the Q residual (2) and the layer norm (4): the mega kernel
        # of that combination on any grid, with three heads only; up to 128 keys a batch
        # staged, more streaming
        for norms, path in (
            (1, "mega"),
            (3, "mega_qres"),
            (5, "mega_ln"),
            (7, "mega_qres_ln"),
        ):
            self.assertEqual(
                self.select(norms=norms, seqlen_k=128),
                ("GdpaFwdBf16", True, path, True, True),
            )
            self.assertEqual(
                self.select(norms=norms, seqlen_k=129)[2], path + "_stream"
            )
            self.assertEqual(
                self.select(norms=norms, batch=1, seqlen_k=1000)[2], path + "_stream"
            )
            self.assertEqual(
                self.select(norms=norms, group=0, dtype="fp16", seqlen_k=1)[2], path
            )
            self.assertIsNone(self.select(norms=norms, nhead=2))
            self.assertIsNone(self.select(norms=norms, nhead=6, nhead_k=3))
        self.assertEqual(self.select(norms=1, nhead_k=1, seqlen_k=64)[2], "mega")
        # the Q residual and the layer norm come with the RMS norm only
        for norms in (2, 4, 6):
            self.assertIsNone(self.select(norms=norms))
        # ... and the norms' arguments with their norm: the RMS norm's weight (8) and the
        # residual (64), the layer norm's weight (16) and bias (32)
        # (the instances with the arguments' code: any of them given)
        self.assertEqual(self.select(norms=1 + 8 + 64)[2], "mega_affine_stream")
        self.assertEqual(self.select(norms=1 + 64, seqlen_k=100)[2], "mega_affine")
        self.assertEqual(self.select(norms=3 + 8, seqlen_k=100)[2], "mega_qres_affine")
        self.assertEqual(
            self.select(norms=7 + 8 + 16 + 32 + 64)[2], "mega_qres_ln_affine_stream"
        )
        self.assertEqual(self.select(norms=5 + 32, seqlen_k=128)[2], "mega_ln_affine")
        # a residual that is Q, in Q's layout: the instance that keeps Q, whatever the keys
        for seqlen_k in (1, 128, 129, 1000):
            self.assertEqual(
                self.select(norms=1 + 64 + 128, seqlen_k=seqlen_k)[2],
                "mega_affine_stream_resq",
            )
        self.assertEqual(
            self.select(norms=7 + 8 + 16 + 32 + 64 + 128, seqlen_k=100)[2],
            "mega_qres_ln_affine_stream_resq",
        )
        # ... as do arguments without a residual on streaming keys
        self.assertEqual(
            self.select(norms=1 + 8, seqlen_k=300)[2], "mega_affine_stream_resq"
        )
        self.assertEqual(
            self.select(norms=7 + 8 + 16 + 32, seqlen_k=129)[2],
            "mega_qres_ln_affine_stream_resq",
        )
        # (Q's pointer without the residual, or another row stride: not that instance)
        self.assertEqual(self.select(norms=1 + 8 + 128, seqlen_k=100)[2], "mega_affine")
        self.assertEqual(
            self.select(norms=1 + 64 + 128 + 256, seqlen_k=100)[2], "mega_affine"
        )
        for norms in (8, 64, 16, 32, 1 + 16, 1 + 32, 3 + 16):
            self.assertIsNone(self.select(norms=norms), norms)

    def test_unsupported_select_nothing(self):
        self.assertIsNone(self.select(hdim=64))
        self.assertIsNone(self.select(dtype="fp8"))
        self.assertIsNone(self.select(activation=0))
        self.assertIsNone(self.select(o_misalign=8))
        self.assertIsNone(self.select(device="gfx950"))

    def test_invalid_arguments_select_nothing(self):
        # (a call with no K/V heads would divide by zero building the kernel arguments)
        self.assertIsNone(self.select(nhead_k=0))
        self.assertIsNone(self.select(nhead=4, nhead_k=3))
        self.assertIsNone(self.select(nhead=0, nhead_k=1))
        self.assertIsNone(self.select(batch=-1))
        self.assertIsNone(self.select(seqlen_q=-1))
        self.assertIsNone(self.select(seqlen_k=-1))
        self.assertEqual(self.select(nhead=4, nhead_k=2)[2], "resident")


if __name__ == "__main__":
    unittest.main()
