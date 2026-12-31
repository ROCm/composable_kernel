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
        # the fused norms, the pre-norm block: the keys staged, and Q kept in LDS
        "o1_prenorm",
        "o1_prenorm_qkept",
        "o1_resident",
        "rotating",
    )
)


class TestInventory(unittest.TestCase):
    def test_inventory(self):
        kernels = gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None)
        self.assertEqual(sorted(k.filename for k in kernels), _EXPECTED_BLOBS)

    def test_python_build_check_builds_a_kernel(self):
        # (script/check_python_build.sh builds the extension with the instances its filter
        # selects: one at least)
        script = (_GDPA_DIR / "script" / "check_python_build.sh").read_text()
        m = re.search(
            r'(?:^FILTER="|GDPA_FWD_INSTANCE_FILTER=)(gdpa_fwd[^"]*)"', script, re.M
        )
        self.assertIsNotNone(m)
        kernels = gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], m.group(1))
        self.assertGreater(len(kernels), 0)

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
    def test_resident_instance_uses_team_size_4(self):
        for k in gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None):
            src = k.render()
            resident = "resident" in k.filename
            prenorm = "_prenorm" in k.filename
            self.assertEqual(
                src.startswith("#define CK_TILE_WARP_TEAM_SIZE 4\n"),
                resident or prenorm,
            )
            policy = (
                "GdpaResidentPolicy"
                if resident
                else (
                    "GdpaRotatingPolicy"
                    if not prenorm
                    else "GdpaPreNormPolicy<{}>".format(
                        "true" if "_qkept" in k.filename else "false"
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
    bool fused_prenorm = false;
};
struct gdpa_fwd_args {
    const void* o_ptr; int batch; int max_seqlen_q; int max_seqlen_k; int hdim_q; int hdim_v;
        int nhead_q; int nhead_k; long stride_o; long nhead_stride_o; long batch_stride_o;
    const void* rms_norm_weight_ptr = nullptr; const void* layernorm_weight_ptr = nullptr;
    const void* layernorm_bias_ptr = nullptr; bool prenorm_residual = false;
    void* norm_scratch_ptr = nullptr;
    const void* q_ptr = nullptr; long stride_q = 0; long nhead_stride_q = 0; long batch_stride_q = 0;
    int seqlen_q = 0; int seqlen_k = 0; float scale_s = 1;
    static constexpr int kQEncodings = 5;
    const void* q_encoding_ptr[kQEncodings] = {};
    const int* q_encoding_bucket_ptr[kQEncodings] = {};
    float out_scale = 1;
    const int32_t* kv_batch_ptr = nullptr; const int32_t* seqstart_o_ptr = nullptr;
    bool seqstart_pairs = false; bool broadcast_q = false;
    const uint32_t* attn_mask_ptr = nullptr; const int32_t* attn_mask_seqstart_ptr = nullptr;
    int attn_mask_ktiles = 0; int key_batches = 0;
};
template <ck_tile::index_t HDim_, typename DataType_, bool kIsGroupMode_, ck_tile::index_t kBlockPerCu_,
          bool kPadS_, bool kPadSK_, ck_tile::BlockAttentionActivationEnum Activation_,
          bool kPreNorm_ = false, bool kQKept_ = false>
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
    // norms (1: the pre-norm block; arguments: 8: an RMS norm weight,
    // 16: a layer norm weight, 32: a layer norm bias, 64: the block's residual, Q,
    // 256: Q at another row stride than O, 512: a Q encoding table, 1024: its buckets,
    // 2048: an out_scale of 0, 4096: a key batch a batch, 8192: the batches' rows of O,
    // 16384: (start, end) pairs, 32768: one batch of queries for every batch,
    // 65536: a bit mask, 131072: its batches' first records, 262144: records too short,
    // 524288: sixteen batches a key batch, 1048576: fifteen)
    gdpa_fwd_traits t{std::atoi(argv[2]), std::atoi(argv[2]), argv[1], std::atoi(argv[3]) != 0,
                      static_cast<ck_tile::BlockAttentionActivationEnum>(std::atoi(argv[4]))};
    const int norms = std::atoi(argv[11]);
    t.fused_prenorm = norms & 1;
    alignas(16) static char o[64];
    const int nhead = std::atoi(argv[6]);
    gdpa_fwd_args a{o + std::atoi(argv[9]), std::atoi(argv[5]), std::atoi(argv[7]), std::atoi(argv[8]),
                    t.hdim_q, t.hdim_v, nhead, std::atoi(argv[10]), 128L * nhead, 128L,
                    128L * nhead * std::atoi(argv[7])};
        if(norms & 8) a.rms_norm_weight_ptr = o;
    if(norms & 16) a.layernorm_weight_ptr = o;
    if(norms & 32) a.layernorm_bias_ptr = o;
    if(norms & 64) a.prenorm_residual = true;
    a.seqlen_q = a.max_seqlen_q; a.seqlen_k = a.max_seqlen_k;
    a.q_ptr = o + 32;
    a.stride_q = a.stride_o + ((norms & 256) ? 8 : 0);
    a.nhead_stride_q = a.nhead_stride_o; a.batch_stride_q = a.batch_stride_o;
    static int buckets[4];
    if(norms & 512) a.q_encoding_ptr[1] = o;
    if(norms & 1024) a.q_encoding_bucket_ptr[1] = buckets;
    static int32_t ints[4];
    if(norms & 2048) a.out_scale = 0;
    if(norms & 4096) a.kv_batch_ptr = ints;
    if(norms & 8192) a.seqstart_o_ptr = ints;
    if(norms & 16384) a.seqstart_pairs = true;
    if(norms & 32768) a.broadcast_q = true;
    static uint32_t words[4];
    if(norms & 65536) { a.attn_mask_ptr = words; a.attn_mask_ktiles = (a.max_seqlen_k + 31) / 32; }
    if(norms & 131072) a.attn_mask_seqstart_ptr = ints;
    if(norms & 262144) a.attn_mask_ktiles -= 1;
    if(norms & 524288) { a.kv_batch_ptr = ints; a.key_batches = a.batch / 16; }
    if(norms & 1048576) { a.kv_batch_ptr = ints; a.key_batches = a.batch / 15; }
    if(gdpa_fwd(t, a, ck_tile::stream_config{}) < 0) std::printf("none\\n");
    return 0;
}
"""

_HOST_CXX = shutil.which("c++")


class TestDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # (the dispatcher is compiled for the host: without a compiler these tests fail
        # instead of skipping)
        if _HOST_CXX is None:
            raise RuntimeError("TestDispatch needs a host C++ compiler (c++)")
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
            r"(\w+), (\w+)>",
            out,
        )
        self.assertIsNotNone(m, out)
        dt, grp, occ, pad_s, pad_sk, prenorm, kept = m.groups()
        path = (
            "prenorm" + ("_qkept" if kept == "true" else "")
            if prenorm == "true"
            else "resident"
            if occ == "1"
            else "rotating"
        )
        return (
            dt,
            grp == "true",
            path,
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
            ("GdpaFwdBf16", False, "rotating", False, False),
        )

    def test_long_keys_select_rotating(self):
        self.assertEqual(self.select(seqlen_k=384)[2], "resident")
        self.assertEqual(self.select(seqlen_k=385)[2], "rotating")

    def test_small_grid_selects_rotating(self):
        # 2 * 256 CUs: 512 blocks of 12288 rows at least
        self.assertEqual(self.select(batch=256, nhead=2, seqlen_q=2000)[2], "resident")
        self.assertEqual(self.select(batch=255, nhead=2, seqlen_q=2000)[2], "rotating")
        self.assertEqual(self.select(batch=128, nhead=2, seqlen_q=12289)[2], "resident")
        self.assertEqual(self.select(batch=256, nhead=2, num_cus=257)[2], "rotating")

    def test_short_batches_select_rotating(self):
        # under GFX125_GDPA_RESIDENT_MIN_ROWS queries a batch
        self.assertEqual(self.select(seqlen_q=1536)[2], "resident")
        self.assertEqual(self.select(seqlen_q=1535)[2], "rotating")
        self.assertEqual(self.select(batch=6144, seqlen_q=128)[2], "rotating")

    def test_short_batches_on_shared_keys_select_resident(self):
        # sixteen batches a key batch (524288), up to 384 queries a batch
        shared = dict(batch=6150, norms=524288)
        self.assertEqual(self.select(seqlen_q=128, **shared)[2], "resident")
        self.assertEqual(self.select(seqlen_q=384, **shared)[2], "resident")
        self.assertEqual(self.select(seqlen_q=385, **shared)[2], "rotating")
        # fifteen a key batch (1048576), a key batch a batch (4096)
        for norms in (1048576, 4096):
            self.assertEqual(
                self.select(batch=6150, seqlen_q=128, norms=norms)[2], "rotating"
            )

    def test_prenorm_selects_its_kernels(self):
        # The pre-norm block (1), with the norms' arguments or none. The keys staged at 65
        # to 128 keys and 1024 queries or more without the residual; Q kept for the residual (64: Q and O of one layout, else
        # no instance) and for rotating keys.
        def sel(**kw):
            r = self.select(**kw)
            return None if r is None else r[2]

        staged, kept = "prenorm", "prenorm_qkept"
        for args in (0, 8, 8 + 16 + 32):
            self.assertEqual(sel(norms=1 + args, seqlen_k=128), staged)
            self.assertEqual(sel(norms=1 + args, seqlen_k=65), staged)
            self.assertEqual(sel(norms=1 + args, seqlen_k=64), kept)
            self.assertEqual(sel(norms=1 + args, seqlen_k=128, seqlen_q=1024), staged)
            self.assertEqual(sel(norms=1 + args, seqlen_k=128, seqlen_q=1023), kept)
            self.assertEqual(sel(norms=1 + args, seqlen_k=129), kept)
            self.assertEqual(sel(norms=1 + args + 64, seqlen_k=100), kept)
            self.assertEqual(sel(norms=1 + args + 64, seqlen_k=1000), kept)
            for seqlen_k in (100, 300):
                self.assertIsNone(sel(norms=1 + args + 64 + 256, seqlen_k=seqlen_k))
        # the norms' arguments come with the block
        for norms in (8, 16, 64):
            self.assertIsNone(sel(norms=norms), norms)
        # one to three heads in the workgroup; more are a cluster of workgroups, which needs
        # the caller's scratch for the rows' sums (norm_scratch_ptr: none here)
        self.assertEqual(sel(norms=1, nhead=2), kept)
        self.assertIsNone(sel(norms=1, nhead=6, nhead_k=3))
        # without the norms: the plain kernels
        self.assertEqual(sel(), "resident")

    def test_q_encodings_select_the_kernels(self):
        # a Q encoding table (512) with its buckets (1024): the kernels without the fused norms
        self.assertEqual(self.select(norms=512 + 1024)[2], "resident")
        self.assertEqual(self.select(norms=512 + 1024, seqlen_k=385)[2], "rotating")
        self.assertIsNone(self.select(norms=512))
        # ... and the fused norms' kernels
        self.assertEqual(self.select(norms=1 + 512 + 1024, seqlen_k=128)[2], "prenorm")
        self.assertEqual(
            self.select(norms=1 + 512 + 1024, seqlen_k=129)[2], "prenorm_qkept"
        )
        self.assertIsNone(self.select(norms=1 + 512))

    def test_out_scale_next_to_0_takes_no_prenorm_kernel(self):
        # (the pre-norm kernels that start O at Q' over the scales would overflow)
        for seqlen_k in (128, 129):
            self.assertIsNone(self.select(norms=1 + 2048, seqlen_k=seqlen_k))
            self.assertIsNotNone(self.select(norms=1, seqlen_k=seqlen_k))
        self.assertEqual(self.select(norms=2048)[2], "resident")

    def test_batch_maps_are_group_mode_s(self):
        # a key batch a batch (4096), the batches' rows of O (8192), (start, end) pairs
        # (16384), one batch of queries for every batch (32768)
        for maps in (4096, 8192, 16384, 32768 + 8192):
            self.assertIsNone(self.select(group=0, norms=maps), maps)
            self.assertEqual(self.select(norms=maps)[2], "resident", maps)
        # one batch of queries for several batches needs every batch's rows of O
        self.assertIsNone(self.select(norms=32768))
        self.assertIsNotNone(self.select(norms=32768, batch=1))

    def test_bit_mask_arguments(self):
        # a bit mask (65536) with each batch's first record (131072, group mode: needed),
        # records with room for the keys (262144: a key tile short)
        self.assertIsNotNone(self.select(norms=65536 + 131072))
        self.assertIsNone(self.select(norms=65536))
        self.assertIsNotNone(self.select(group=0, norms=65536))
        self.assertIsNone(self.select(norms=65536 + 131072 + 262144))
        self.assertIsNone(self.select(norms=131072))

    def test_every_instance_is_selected(self):
        # Every generated instance takes some call: none sits behind the instances the
        # dispatcher tries first, and the dispatcher names no instance outside the inventory.
        calls = dict(
            resident=dict(),
            rotating=dict(seqlen_k=385),
            prenorm=dict(norms=1, seqlen_k=128),
            prenorm_qkept=dict(norms=1, seqlen_k=64),
        )
        selected = set()
        for dtype in ("fp16", "bf16"):
            for group in (0, 1):
                for path, call in calls.items():
                    r = self.select(dtype=dtype, group=group, **call)
                    self.assertIsNotNone(r, (dtype, group, path))
                    self.assertEqual(r[2], path, (dtype, group))
                    selected.add(r)
        generated = {
            (
                f"GdpaFwd{k.dtype.capitalize()}",
                k.mode == "group",
                k.path + ("_qkept" if k.kept else ""),
                k.mode == "group",  # (group mode's instances pad both lengths,
                k.mode == "group",  # batch mode's neither: _EXPECTED_BLOBS)
            )
            for k in gdpa_fwd.get_gdpa_fwd_blobs(["gfx1250"], None)
        }
        self.assertEqual(len(generated), len(_EXPECTED_BLOBS))
        self.assertEqual(selected, generated)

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
