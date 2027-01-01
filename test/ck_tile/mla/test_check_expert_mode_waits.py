#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""check_expert_mode_waits.py on short pieces of assembly."""

import unittest

from check_expert_mode_waits import find_hazards, scratch_bytes


def fields(*code):
    return sorted(field for _, _, field in find_hazards(list(enumerate(code, 1))))


class Waits(unittest.TestCase):
    def test_missing_waits(self):
        self.assertEqual(
            fields("v_mov_b32_e32 v5, 0", "ds_store_b32 v1, v5", "s_endpgm"),
            ["va_vdst"],
        )
        self.assertEqual(
            fields("v_mov_b32_e32 v0, v5", "ds_load_b32 v5, v1", "s_endpgm"),
            ["va_vdst"],
        )
        self.assertEqual(
            fields("ds_store_b32 v1, v5", "v_mov_b32_e32 v5, 0", "s_endpgm"),
            ["vm_vsrc"],
        )

    def test_waits(self):
        write_read = ("v_mov_b32_e32 v5, 0", "%s", "ds_store_b32 v1, v5", "s_endpgm")
        read_write = ("ds_store_b32 v1, v5", "%s", "v_mov_b32_e32 v5, 0", "s_endpgm")
        for code, wait in (
            (write_read, "s_wait_alu depctr_va_vdst(0)"),
            (read_write, "s_wait_alu depctr_vm_vsrc(0)"),
            (read_write, "s_wait_dscnt 0x0"),
            (read_write, "s_wait_loadcnt_dscnt 0x3f00"),
        ):
            self.assertEqual(fields(*(c.replace("%s", wait) for c in code)), [], wait)
        # the load counter says nothing about an LDS store
        self.assertEqual(
            fields(*(c.replace("%s", "s_wait_loadcnt_dscnt 0x3f") for c in read_write)),
            ["vm_vsrc"],
        )

    # Later instructions of another kind can finish first: they do not count, later WMMAs do.
    def test_counted_valu_waits(self):
        wmma = "v_wmma_f32_16x16x32_bf16 v[0:7], v[20:27], v[30:37], v[0:7]"
        other = "v_wmma_f32_16x16x32_bf16 v[8:15], v[60:67], v[30:37], v[8:15]"
        fma, exp = "v_fma_f32 v40, v41, v42, v43", "v_exp_f32_e32 v44, v45"
        wait, load = "s_wait_alu depctr_va_vdst(1)", "ds_load_b128 v[20:23], v50"
        self.assertEqual(fields(wmma, fma, wait, load, "s_endpgm"), ["va_vdst"])
        self.assertEqual(fields(wmma, exp, wait, load, "s_endpgm"), ["va_vdst"])
        self.assertEqual(fields(wmma, other, wait, load, "s_endpgm"), [])
        load = "ds_load_b128 v[40:43], v50"
        self.assertEqual(fields(fma, exp, wait, load, "s_endpgm"), ["va_vdst"])
        self.assertEqual(fields(fma, other, wait, load, "s_endpgm"), [])

    def test_run_time_index_reaches_later_registers(self):
        self.assertEqual(
            fields("v_movreld_b32_e32 v4, v9", "ds_store_b32 v1, v7", "s_endpgm"),
            ["va_vdst"],
        )

    def test_prefetch_needs_no_wait(self):
        self.assertEqual(
            fields("global_prefetch_b8 v5, s[0:1]", "v_mov_b32_e32 v5, 0", "s_endpgm"),
            [],
        )

    # On one path the store of v5 has fewer LDS instructions behind it, on the other one fewer
    # memory instructions: the wait covers the first path only.
    def test_paths_differ_in_both_distances(self):
        near = ("ds_store_b32 v1, v5", "ds_store_b32 v1, v6")
        far = ("ds_store_b32 v1, v5",) + 3 * ("global_store_b32 v[2:3], v7, off",)
        for one, other in ((near, far), (far, near)):
            code = (
                "s_cbranch_scc1 .LBB0_2",
                *one,
                "s_branch .LBB0_3",
                ".LBB0_2:",
                *other,
            )
            code += (
                ".LBB0_3:",
                "s_wait_alu depctr_vm_vsrc(2)",
                "v_mov_b32_e32 v5, 0",
                "s_endpgm",
            )
            self.assertEqual(fields(*code), ["vm_vsrc"])

    # No distance is enough, and no counted wait.
    def test_results_of_transcendentals(self):
        exp, read = "v_exp_f32_e32 v5, v6", "v_add_f32_e32 v7, v5, v5"
        far = tuple(f"v_mov_b32_e32 v{r}, 0" for r in range(20, 40))
        hazard = ["va_vdst(0) after TRANS"]
        self.assertEqual(fields(exp, read, "s_endpgm"), hazard)
        self.assertEqual(fields(exp, *far, read, "s_endpgm"), hazard)
        for count, expected in ((1, hazard), (0, [])):
            wait = f"s_wait_alu depctr_va_vdst({count})"
            self.assertEqual(fields(exp, wait, read, "s_endpgm"), expected)
        self.assertEqual(fields(exp, "v_mov_b32_e32 v5, 0", read, "s_endpgm"), [])
        # on one of two paths
        code = (exp, "s_cbranch_scc1 .LBB0_1", "s_wait_alu depctr_va_vdst(0)")
        self.assertEqual(fields(*code, ".LBB0_1:", read, "s_endpgm"), hazard)

    # The destination is an operand too, in either half of a dual instruction.
    def test_instructions_that_read_their_destination(self):
        exp, wait = "v_exp_f32_e32 v5, v6", "s_wait_alu depctr_va_vdst(0)"
        for read in (
            "v_fmac_f32_e32 v5, v1, v2",
            "v_dual_fmac_f32 v5, v1, v2 :: v_dual_mul_f32 v8, v1, v2",
            "v_dual_mul_f32 v8, v1, v2 :: v_dual_fmac_f32 v5, v1, v2",
            "v_dot2c_f32_f16_e32 v5, v1, v2",
            "v_writelane_b32 v5, s0, 1",
        ):
            self.assertEqual(
                fields(exp, read, "s_endpgm"), ["va_vdst(0) after TRANS"], read
            )
            self.assertEqual(fields(exp, wait, read, "s_endpgm"), [], read)
        self.assertEqual(fields(exp, "v_mul_f32_e32 v5, v1, v2", "s_endpgm"), [])

    # The comment names the register of a 16-bit half as well: v261 is not v5.
    def test_halves_of_high_registers(self):
        exp, read = "v_exp_f32_e32 v5, v6", "v_mul_f32_e32 v7, v5, v1"
        write = "v_mov_b16_e32 v5.l /*v261.l*/, 0"
        self.assertEqual(
            fields(exp, write, read, "s_endpgm"), ["va_vdst(0) after TRANS"]
        )
        self.assertEqual(fields("v_exp_f32_e32 v5 /*v261*/, v6", write, "s_endpgm"), [])

    # A packed instruction can take one register of a pair for both of its halves.
    def test_packed_instructions_read_what_they_select(self):
        for which, first in ((":[0,1]", "v5"), (":[1,1]", "v5"), (":[0,1]", "v4")):
            code = (
                f"v_exp_f32_e32 {first}, v6",
                f"v_pk_mul_f32 v[8:9], v[4:5], v[2:3] op_sel_hi{which}",
            )
            clean = first == "v5" and which == ":[0,1]"
            self.assertEqual(
                fields(*code, "s_endpgm"), [] if clean else ["va_vdst(0) after TRANS"]
            )

    def test_scratch_memory_is_found(self):
        code = "\t.amdhsa_kernel _Z1a\n\t\t.amdhsa_private_segment_fixed_size 0\n"
        code += "\t.amdhsa_kernel _Z1b\n\t\t.amdhsa_private_segment_fixed_size 36"
        self.assertEqual(scratch_bytes(code.split("\n")), {"_Z1a": 0, "_Z1b": 36})


if __name__ == "__main__":
    unittest.main()
