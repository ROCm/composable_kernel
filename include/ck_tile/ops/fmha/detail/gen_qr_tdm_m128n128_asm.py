#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Deterministic Python inline-ASM generator for gfx1250 qr_tdm_asm FMHA Forward:
  M=128, N=128, D=128, BF16/FP16, 4 waves/WG (occ=2, 512 VGPRs across Banks 0-1,
  142 KiB total LDS = 140 KiB double-buffered ring + 2 KiB bridge = 145,408 B <= 160 KiB),
  Exact Online Softmax (1x per N=128), hc4 TDM Multicast & hc1 unclustered variants.

Key architecture features:
  1. Bank-Grouped 4-WMMA Steady Schedule (n_pair x kc_pair in QK, 4 d_loc in PV):
       - Sub-phase 1 (m=cur, 4 WMMAs): pure Bank cur (0x00 or 0x55) -> WMMA + EXP/ADD/CVT/RowMax
       - Sub-phase 2 (m=nxt, 4 WMMAs): cross MSB (0x54 or 0x01) -> WMMA + 8 ds_loads + FMA(src0=SGPR) + O_rescale(src0=V_RSC_X)
       - Transition at i=7 (last WMMA of Sub-phase 2) flips ONCE into next stage's pure Bank nxt (0x55/0x00)!
       - 4ds2 DS pacing keeps total steady instructions ~845/128 WMMAs (~6.60/WMMA),
         sustaining 2 waves/SIMD (occ=2) well below the 2,048-cycle Matrix ceiling.
  2. Periodic Promoted ClusterSync (S_CSYNC_MASK): promotes K-phase -1 barrier to -3/0xfffd on hc=4.
  3. Prologue Intercept Cut:
       - Grouped WSM=2 QK(0)
       - Overlapped QK(1) || Soft(0) (n=2..7 hidden 100% inside QK(1), plus inline RowMax(1)[0..5] & V(0) preload!)
       - Direct N == 2 fast path into .L_steady_exit (zero cold loop for N == 2!)
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from qr_tdm_asm_common import (  # noqa: E402
    _BR_LOAD_BLOCKS,
    AsmEmitter,
    _audit_lds_flush_safety,
    _br_vslot,
    _audit_wsm2_hazards,
    _format_macro_body,
    _parse_vregs_for_audit as _parse_vregs_for_audit,
    _strip_asm_variant,
    _uniquify_asm_labels,
    format_wsm2_hazard_contract,
)

K_STRIDE_BYTES = 272
V_STRIDE_BYTES = 288
LDS_K0 = 0
LDS_K1 = 34816
LDS_V0 = 69632
LDS_V1 = 106496
LDS_BRIDGE = 143360
LDS_TOTAL = 145408
LDS_K = (LDS_K0, LDS_K1)
LDS_V = (LDS_V0, LDS_V1)

BR_K_TDM_G0 = 0
BR_K_TDM_G1 = 16
BR_V_TDM_G0 = 64
BR_V_TDM_G1 = 80
BR_K_STEP_LO = 128
BR_K_STEP_HI = 132
BR_V_STEP_LO = 136
BR_V_STEP_HI = 140
BR_K_START = 144
BR_NUM_TILES = 148
BR_NUM_LEFT = 152
BR_NUM_STEADY = 156
BR_SEQLEN_K = 160
BR_Q_ORIGIN = 164
BR_LEFT_MASK_OFF = 168
BR_RIGHT_MASK_OFF = 172
BR_SCALE_LOG2E = 176
BR_SMEM_BASE = 180
BR_CSYNC_MASK = 184
# Bytes 188..191: dedicated non-TDM scratch dword for ds_or_b32 LDS write-queue flush
# (also keeps BR_O_TDM_G0 16-byte aligned at 192).
BR_FLUSH_SCRATCH = 188
BR_O_TDM_G0 = 192
assert BR_CSYNC_MASK + 4 <= BR_FLUSH_SCRATCH and BR_FLUSH_SCRATCH + 4 <= BR_O_TDM_G0
BR_O_TDM_G1 = 208
BR_ML_OUT = 256
BR_ML_M0_OFF = 0
BR_ML_M1_OFF = 64
BR_ML_L0_OFF = 512
BR_ML_L1_OFF = 576

assert (
    BR_K_TDM_G0,
    BR_K_TDM_G1,
    BR_K_TDM_G1 + 16,
    BR_V_TDM_G0,
    BR_V_TDM_G1,
    BR_V_TDM_G1 + 16,
    BR_K_STEP_LO & ~15,
    BR_K_START & ~15,
    BR_SEQLEN_K & ~15,
    BR_SCALE_LOG2E & ~15,
) == _BR_LOAD_BLOCKS


def _bank_base(b: int) -> int:
    assert b in (0, 1)
    return b * 256


# Bank 1 local 0..2 (v256..v258) are unused by the ASM body; callers must still keep
# compiler-allocated VGPRs out of Bank 1 (v256..v511, enforced by check_qr_tdm_sched_resources.cmake).
V_LANE = 256 + 3
V_WAVE_ID = 256 + 4
V_HALF_BIT = 256 + 5
V_Q_ROW0 = 256 + 6
V_Q_ROW1 = 256 + 7
V_K_LO0 = 256 + 8
V_K_LO1 = 256 + 9
V_K_HI0 = 256 + 10
V_K_HI1 = 256 + 11


def V_RTMP(b: int, i: int) -> int:
    assert 0 <= i < 5
    return _bank_base(b) + (12 + i if i < 4 else 127)


def V_RSC_X(b: int) -> int:
    """2-aligned cross-bank mirror of the OTHER bank's [rescale, rescale] at local 14..15 (free in steady!)."""
    return _bank_base(b) + 14


def V_K_ADDR(b: int, slot: int) -> int:
    assert slot in (0, 1)
    return _bank_base(b) + 16 + slot


def V_V_ADDR(b: int, slot: int) -> int:
    assert slot in (0, 1)
    return _bank_base(b) + 18 + slot


def V_MSCL(b: int) -> int:
    return _bank_base(b) + 20


def V_RSC(b: int) -> int:
    return _bank_base(b) + 22


def V_LSUM_A(b: int) -> int:
    return _bank_base(b) + 24


def V_LSUM_B(b: int) -> int:
    return _bank_base(b) + 26


def V_S(m: int, n: int) -> int:
    assert m in (0, 1) and 0 <= n < 8
    r = _bank_base(m) + 28 + n * 8
    assert (r % 8) == 4
    return r


def V_P(m: int, pk: int) -> int:
    assert m in (0, 1) and 0 <= pk < 4
    r = _bank_base(m) + 92 + pk * 8
    assert (r % 8) == 4
    return r


def V_RM(b: int) -> int:
    return _bank_base(b) + 124


def V_M_STATE(b: int) -> int:
    return _bank_base(b) + 125


def V_L_STATE(b: int) -> int:
    return _bank_base(b) + 126


def V_O(m: int, d: int) -> int:
    assert m in (0, 1) and 0 <= d < 8
    r = _bank_base(m) + 128 + d * 8
    assert (r % 8) == 0
    return r


def V_Q(m: int, kc: int) -> int:
    assert m in (0, 1) and 0 <= kc < 4
    r = _bank_base(m) + 192 + kc * 8
    assert (r % 8) == 0
    return r


def V_KVBUF(buf: int, slot4: int) -> int:
    assert buf in (0, 1) and 0 <= slot4 < 4
    r = _bank_base(buf) + 224 + slot4 * 8
    assert (r % 8) == 0
    return r


# Pack ASM SGPRs into s44..s100 (57 SGPRs), leaving s0..s43 (44 SGPRs!) + s101..s105 free for LLVM -> 0 SGPR spills!
S_K_G0 = 44
S_K_G1 = 48
S_V_G0 = 56
S_V_G1 = 60
S_K_STEP_LO = 68
S_K_STEP_HI = 69
S_V_STEP_LO = 70
S_V_STEP_HI = 71
S_TILE_IDX = 72
S_K_TILE = 73
S_NUM_TILES = 74
S_NUM_LEFT = 75
S_STEADY_END = 76
S_K_ISSUED = 77
S_V_ISSUED = 78
S_NEG_SCALE = 79
S_SCALE = 80
S_SCALE_HI = 81
S_PERM_LO = 82
S_PERM_HI = 83
S_SMEM_BASE = 84
S_WAVE_ID = 85
S_BR_ADDR = 86
S_SUB_STAGE = 87
S_SUB_RET = 88
S_SUB_FLAG = 89
S_STEADY_LIM = 90
S_NEG_INF = 91
S_ONE_F32 = 92
S_SEQLEN_K = 93
S_CSYNC_MASK = 94
S_TMP0 = 95
S_TMP1 = 96
S_TMP2 = 97
S_TMP3 = 98
S_TMP4 = 99
S_TMP5 = 100
ALL_CLOBBERED_SGPRS = list(range(44, 101))


def emit_wsm_set(e: AsmEmitter, mode: int) -> None:
    assert mode in (0, 2)
    if mode == 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw(f"s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), {mode}")
    e.raw("s_nop 0")


def emit_tdm_issue_single(e: AsmEmitter, is_k: bool, slot: int, lbl: str) -> None:
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    issued = S_K_ISSUED if is_k else S_V_ISSUED
    owner_w = 0 if is_k else 1
    lds_off = LDS_K[slot] if is_k else LDS_V[slot]

    e.raw(f"s_cmp_lt_i32 s{issued}, s{S_NUM_TILES}")
    e.raw(f"s_cbranch_scc0 {lbl}_done")
    e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, {lds_off}")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, {owner_w}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
    e.raw(f"{lbl}_skip:")
    e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
    e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
    e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
    e.raw(f"s_add_co_i32 s{issued}, s{issued}, 1")
    e.raw(f"{lbl}_done:")


def emit_tdm_issue_single_dyn(
    e: AsmEmitter, is_k: bool, slot_sgpr: int, lbl: str
) -> None:
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    issued = S_K_ISSUED if is_k else S_V_ISSUED
    owner_w = 0 if is_k else 1
    lds0, lds1 = LDS_K if is_k else LDS_V

    e.raw(f"s_cmp_lt_i32 s{issued}, s{S_NUM_TILES}")
    e.raw(f"s_cbranch_scc0 {lbl}_done")
    e.raw(f"s_mov_b32 s{S_TMP0}, {lds0}")
    e.raw(f"s_cmp_eq_u32 s{slot_sgpr}, 0")
    e.raw(f"s_cselect_b32 s{S_TMP0}, s{S_TMP0}, {lds1}")
    e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, s{S_TMP0}")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, {owner_w}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
    e.raw(f"{lbl}_skip:")
    e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
    e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
    e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
    e.raw(f"s_add_co_i32 s{issued}, s{issued}, 1")
    e.raw(f"{lbl}_done:")


def emit_wave_wait_tensorcnt(e: AsmEmitter, wave_id: int, cnt: int, lbl: str) -> None:
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, {wave_id}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw(f"s_wait_tensorcnt 0x{cnt:x}")
    e.raw(f"{lbl}_skip:")


def emit_promoted_barrier_signal(e: AsmEmitter, lbl: str) -> None:
    """Always signal intra-WG -1; on HasClusterSync (hc4), also Wave-0-only cluster signal -3 on csync tiles."""
    e.raw("s_barrier_signal -1")
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_WAVE_ID}")
    e.raw(f"s_cbranch_scc1 {lbl}_csig_skip")
    e.raw("s_barrier_signal -3")
    e.raw(f"{lbl}_csig_skip:")
    e.raw("// @CSYNC_END")


def emit_promoted_barrier_wait(e: AsmEmitter, lbl: str) -> None:
    """Always wait intra-WG -1; on HasClusterSync (hc4), also wait cluster -3 on csync tiles."""
    e.raw("s_barrier_wait -1")
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_cbranch_scc1 {lbl}_cwt_skip")
    e.raw("s_barrier_wait -3")
    e.raw(f"{lbl}_cwt_skip:")
    e.raw("// @CSYNC_END")


def emit_cluster_sync_full_if_enabled(e: AsmEmitter, lbl: str) -> None:
    """After an intra-WG -1 barrier, execute full cluster barrier -3 when HasClusterSync is compiled in."""
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_cwt")
    e.raw("s_barrier_signal -3")
    e.raw(f"{lbl}_cwt:")
    e.raw("s_barrier_wait -3")
    e.raw("// @CSYNC_END")


def emit_softmax_update_state_cold(e: AsmEmitter, is_first_tile: bool) -> None:
    for b in (0, 1):
        e.set_msb_bank(b)
        rm = V_RM(b) & 255
        vm = V_M_STATE(b) & 255
        vl = V_L_STATE(b) & 255
        mscl = V_MSCL(b) & 255
        rsc = V_RSC(b) & 255
        t0 = V_RTMP(b, 0) & 255
        t1 = V_RTMP(b, 1) & 255
        e.raw(f"v_permlanex16_b32 v{t0}, v{rm}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_max_num_f32 v{rm}, v{rm}, v{t0}")
        if is_first_tile:
            e.raw(f"v_mov_b32 v{vm}, v{rm}")
            e.raw(f"v_mul_f32_e32 v{mscl}, s{S_NEG_SCALE}, v{vm}")
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{vm}")
            e.raw(f"v_cndmask_b32_e64 v{mscl}, v{mscl}, 0, vcc_lo")
            e.raw(f"v_mov_b32 v{mscl + 1}, v{mscl}")
            e.raw(f"v_mov_b32 v{rsc}, s{S_ONE_F32}")
            e.raw(f"v_mov_b32 v{rsc + 1}, s{S_ONE_F32}")
        else:
            e.raw(f"v_max_num_f32 v{t0}, v{vm}, v{rm}")
            e.raw(f"v_sub_f32 v{t1}, v{vm}, v{t0}")
            e.raw(f"v_mov_b32 v{vm}, v{t0}")
            e.raw(f"v_mul_f32_e32 v{mscl}, s{S_NEG_SCALE}, v{t0}")
            e.raw(f"v_mul_f32_e32 v{t1}, s{S_SCALE}, v{t1}")
            e.raw(f"v_exp_f32 v{rsc}, v{t1}")
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{t0}")
            e.raw(f"v_cndmask_b32_e64 v{mscl}, v{mscl}, 0, vcc_lo")
            e.raw(f"v_cndmask_b32_e64 v{rsc}, v{rsc}, 0, vcc_lo")
            e.raw(f"v_mov_b32 v{mscl + 1}, v{mscl}")
            e.raw(f"v_mul_f32 v{vl}, v{vl}, v{rsc}")
            e.raw(f"v_mov_b32 v{rsc + 1}, v{rsc}")


def emit_apply_mask_and_rowmax(e: AsmEmitter) -> None:
    s_b, s_klo_max, s_khi_min, s_c0, s_c1 = S_TMP0, S_TMP1, S_TMP2, S_TMP3, S_TMP4
    for b in (0, 1):
        e.set_msb_bank(1)
        v_klo = V_K_LO0 if b == 0 else V_K_LO1
        v_khi = V_K_HI0 if b == 0 else V_K_HI1
        e.v_mov_v(V_RTMP(b, 0), v_klo)
        e.v_mov_v(V_RTMP(b, 1), v_khi)
        e.v_mov_v(V_RTMP(b, 2), V_HALF_BIT)
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{s_b}, {b}")
        e.raw("s_branch .L_msk_body")
        e.label(f".L_msk_b{b}")
        e.msb = [b, b, b, b]
    e.raw("s_branch .L_msk_all_done")

    e.label(".L_msk_body")
    e.msb = [0, 0, 0, 0]
    start_idx = len(e.lines)
    r_klo = V_RTMP(0, 0) & 255
    r_khi = V_RTMP(0, 1) & 255
    r_hbit = V_RTMP(0, 2) & 255
    r_wid = V_RTMP(0, 3) & 255
    r_cur = V_RTMP(0, 4) & 255
    kbuf_loc = V_KVBUF(0, 0) & 255
    r_rel = kbuf_loc + 24

    e.raw(f"v_sub_nc_u32 v{r_wid}, v{r_khi}, v{r_klo}")
    e.raw(f"v_add_nc_u32 v{r_wid}, 1, v{r_wid}")
    e.raw(f"v_cmp_lt_i32_e32 vcc_lo, v{r_khi}, v{r_klo}")
    e.raw(f"v_cndmask_b32_e64 v{r_wid}, v{r_wid}, 0, vcc_lo")
    e.raw(f"v_sub_nc_u32 v{r_rel}, v{r_hbit}, v{r_klo}")

    e.raw(f"v_readlane_b32 s{s_klo_max}, v{r_klo}, 0")
    e.raw(f"v_readlane_b32 s{s_c0}, v{r_klo}, 15")
    e.raw(f"s_max_i32 s{s_klo_max}, s{s_klo_max}, s{s_c0}")
    e.raw(f"v_readlane_b32 s{s_khi_min}, v{r_khi}, 0")
    e.raw(f"v_readlane_b32 s{s_c0}, v{r_khi}, 15")
    e.raw(f"s_min_i32 s{s_khi_min}, s{s_khi_min}, s{s_c0}")

    e.raw(f"s_add_co_i32 s{s_c1}, s{S_K_TILE}, 127")
    e.raw(f"v_readlane_b32 s{s_c0}, v{r_klo}, 0")
    e.raw(f"s_cmp_lt_i32 s{s_c1}, s{s_c0}")
    e.raw("s_cbranch_scc1 .L_msk_bank_masked")
    e.raw(f"v_readlane_b32 s{s_c0}, v{r_khi}, 15")
    e.raw(f"s_cmp_gt_i32 s{S_K_TILE}, s{s_c0}")
    e.raw("s_cbranch_scc1 .L_msk_bank_masked")
    e.raw(f"s_cmp_ge_i32 s{S_K_TILE}, s{s_klo_max}")
    e.raw("s_cbranch_scc0 .L_msk_check_n")
    e.raw(f"s_cmp_le_i32 s{s_c1}, s{s_khi_min}")
    e.raw("s_cbranch_scc1 .L_msk_bank_valid")

    e.raw(".L_msk_check_n:")
    for n_loc in range(8):
        s_base = V_S(0, n_loc) & 255
        e.raw(f"s_add_co_i32 s{s_c0}, s{S_K_TILE}, {n_loc * 16}")
        e.raw(f"s_add_co_i32 s{s_c1}, s{s_c0}, 15")
        e.raw(f"s_cmp_ge_i32 s{s_c0}, s{s_klo_max}")
        e.raw(f"s_cbranch_scc0 .L_msk_n{n_loc}_elem")
        e.raw(f"s_cmp_le_i32 s{s_c1}, s{s_khi_min}")
        e.raw(f"s_cbranch_scc1 .L_msk_n{n_loc}_done")
        e.raw(f".L_msk_n{n_loc}_elem:")
        e.raw(f"v_add_nc_u32 v{r_cur}, s{s_c0}, v{r_rel}")
        for i in range(8):
            if i > 0:
                e.raw(f"v_add_nc_u32 v{r_cur}, 1, v{r_cur}")
            e.raw(f"v_cmp_gt_u32_e32 vcc_lo, v{r_wid}, v{r_cur}")
            e.raw(
                f"v_cndmask_b32_e32 v{s_base + i}, s{S_NEG_INF}, v{s_base + i}, vcc_lo"
            )
        e.raw(f".L_msk_n{n_loc}_done:")

    e.raw(".L_msk_bank_valid:")
    emit_wsm_set(e, 2)
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max3_num_f32 v{kbuf_loc + n_loc}, v{s + 0}, v{s + 1}, v{s + 2}")
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max3_num_f32 v{kbuf_loc + 8 + n_loc}, v{s + 3}, v{s + 4}, v{s + 5}")
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max_num_f32 v{kbuf_loc + 16 + n_loc}, v{s + 6}, v{s + 7}")
    for n_loc in range(8):
        e.raw(
            f"v_max3_num_f32 v{kbuf_loc + n_loc}, v{kbuf_loc + n_loc}, v{kbuf_loc + 8 + n_loc}, v{kbuf_loc + 16 + n_loc}"
        )
    t0, t1, t2 = V_RTMP(0, 0) & 255, V_RTMP(0, 1) & 255, V_RTMP(0, 2) & 255
    e.raw(f"v_max3_num_f32 v{t0}, v{kbuf_loc + 0}, v{kbuf_loc + 1}, v{kbuf_loc + 2}")
    e.raw(f"v_max3_num_f32 v{t1}, v{kbuf_loc + 3}, v{kbuf_loc + 4}, v{kbuf_loc + 5}")
    emit_wsm_set(e, 0)
    e.raw(f"v_max_num_f32 v{t2}, v{kbuf_loc + 6}, v{kbuf_loc + 7}")
    e.raw(f"v_max3_num_f32 v{V_RM(0) & 255}, v{t0}, v{t1}, v{t2}")
    e.raw("s_branch .L_msk_body_ret")

    e.raw(".L_msk_bank_masked:")
    emit_wsm_set(e, 2)
    for n_loc in range(8):
        s_base = V_S(0, n_loc) & 255
        for i in range(8):
            e.raw(f"v_mov_b32 v{s_base + i}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_RM(0) & 255}, s{S_NEG_INF}")
    emit_wsm_set(e, 0)

    e.raw(".L_msk_body_ret:")
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[start_idx:])
    e.raw(f"s_cmp_eq_u32 s{s_b}, 0")
    e.raw("s_cbranch_scc1 .L_msk_b0")
    e.raw(f"s_cmp_eq_u32 s{s_b}, 1")
    e.raw("s_cbranch_scc1 .L_msk_b1")
    e.raw(f"s_cmp_eq_u32 s{s_b}, 2")
    e.raw("s_cbranch_scc1 .L_rm_b0")
    e.raw("s_branch .L_rm_b1")

    e.label(".L_sub_rowmax_all")
    for b in (0, 1):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{s_b}, {2 + b}")
        e.raw("s_branch .L_msk_bank_valid")
        e.label(f".L_rm_b{b}")
        e.msb = [b, b, b, b]

    e.label(".L_msk_all_done")
    e.msb = None


def emit_softmax_exp_pack_standalone(e: AsmEmitter) -> None:
    for b in (0, 1):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_sxp_body")
        e.label(f".L_sxp_b{b}")
    e.raw("s_branch .L_sxp_done")

    e.label(".L_sxp_body")
    e.msb = [0, 0, 0, 0]
    start_idx = len(e.lines)
    emit_wsm_set(e, 2)
    la = V_LSUM_A(0) & 255
    lb = V_LSUM_B(0) & 255
    mscl = V_MSCL(0) & 255
    e.raw(f"v_mov_b32 v{la}, 0")
    e.raw(f"v_mov_b32 v{la + 1}, 0")
    e.raw(f"v_mov_b32 v{lb}, 0")
    e.raw(f"v_mov_b32 v{lb + 1}, 0")
    for n in range(8):
        s = V_S(0, n)
        for p in range(0, 8, 2):
            e.v_pk_fma_scale(s + p, s + p, mscl)
    for i in range(8):
        for n in range(8):
            e.v_exp(V_S(0, n) + i, V_S(0, n) + i)
    for pk in range(4):
        p_base = V_P(0, pk)
        for sub in range(2):
            s = V_S(0, 2 * pk + sub)
            for p in range(0, 8, 2):
                acc = V_LSUM_A(0) if ((p // 2) & 1) == 0 else V_LSUM_B(0)
                e.v_pk_add(acc, acc, s + p)
            for j in range(4):
                e.v_cvt_pk_bf16(p_base + sub * 4 + j, s + 2 * j, s + 2 * j + 1)
    emit_wsm_set(e, 0)
    e.v_pk_add(V_LSUM_A(0), V_LSUM_A(0), V_LSUM_B(0))
    t0, t1 = V_RTMP(0, 0) & 255, V_RTMP(0, 1) & 255
    vl = V_L_STATE(0) & 255
    e.raw(f"v_add_f32 v{t0}, v{la}, v{la + 1}")
    e.raw(f"v_permlanex16_b32 v{t1}, v{t0}, s{S_PERM_LO}, s{S_PERM_HI}")
    e.raw(f"v_add_f32 v{t0}, v{t0}, v{t1}")
    e.raw(f"v_add_f32 v{vl}, v{vl}, v{t0}")
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[start_idx:])
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw("s_cbranch_scc1 .L_sxp_b0")
    e.raw("s_branch .L_sxp_b1")
    e.label(".L_sxp_done")
    e.msb = None


def emit_soft0_peel_n01(e: AsmEmitter) -> None:
    """Peel Soft(0) for n=0,1 ONLY (16 v_exp/bank in WSM=2), freeing V_S[0..1] for overlapped QK(1) || Soft(0)!"""
    for b in (0, 1):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_peel01_body")
        e.label(f".L_peel01_b{b}")
    e.raw("s_branch .L_peel01_done")

    e.label(".L_peel01_body")
    e.msb = [0, 0, 0, 0]
    p_s = len(e.lines)
    emit_wsm_set(e, 2)
    la = V_LSUM_A(0) & 255
    lb = V_LSUM_B(0) & 255
    mscl = V_MSCL(0) & 255
    e.raw(f"v_mov_b32 v{la}, 0")
    e.raw(f"v_mov_b32 v{la + 1}, 0")
    e.raw(f"v_mov_b32 v{lb}, 0")
    e.raw(f"v_mov_b32 v{lb + 1}, 0")
    for n in (0, 1):
        s = V_S(0, n)
        for p in range(0, 8, 2):
            e.v_pk_fma_scale(s + p, s + p, mscl)
    for i in range(8):
        for n in (0, 1):
            e.v_exp(V_S(0, n) + i, V_S(0, n) + i)
    p_base = V_P(0, 0)
    for n in (0, 1):
        s = V_S(0, n)
        for p in range(0, 8, 2):
            acc = V_LSUM_A(0) if ((p // 2) & 1) == 0 else V_LSUM_B(0)
            e.v_pk_add(acc, acc, s + p)
        for j in range(4):
            e.v_cvt_pk_bf16(p_base + n * 4 + j, s + 2 * j, s + 2 * j + 1)
    emit_wsm_set(e, 0)
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[p_s:])
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw("s_cbranch_scc1 .L_peel01_b0")
    e.raw("s_branch .L_peel01_b1")
    e.label(".L_peel01_done")
    e.msb = None


def _qk_stage_coords(qst: int) -> list[tuple[int, int]]:
    np = qst // 2
    kp = qst & 1
    return [
        (2 * np + 0, 2 * kp + 0),
        (2 * np + 1, 2 * kp + 0),
        (2 * np + 0, 2 * kp + 1),
        (2 * np + 1, 2 * kp + 1),
    ]


def _emit_grouped_slot_ops(
    e: AsmEmitter,
    ops: list[tuple],
    ds_ops: list[tuple] | None = None,
    flip_bank_after_wmma: int | None = None,
    ds_at_end: bool = False,
    allow_b2b_exp: bool = False,
) -> None:
    def _emit_ds_list() -> None:
        if not ds_ops:
            return
        for op in ds_ops:
            _, _, kind, p = op
            if kind == "ds_k":
                e.ds_load_b128(p[0], p[1], p[2])
            elif kind == "ds_v":
                e.ds_load_tr16_b128(p[0], p[1], p[2])
            else:
                raise ValueError(kind)

    if ds_ops and not ds_at_end:
        _emit_ds_list()

    if flip_bank_after_wmma is not None:
        e.set_msb_bank(flip_bank_after_wmma)

    if not ops:
        if ds_ops and ds_at_end:
            _emit_ds_list()
        return

    def _emit_one(op: tuple) -> None:
        _, _, kind, p = op
        if kind == "fma":
            s, mscl = p
            e.v_pk_fma_scale(s, s, mscl)
        elif kind == "exp":
            (s,) = p
            e.v_exp(s, s)
        elif kind == "add":
            acc, s = p
            e.v_pk_add(acc, acc, s)
        elif kind == "cvt":
            dst, s0, s1 = p
            e.v_cvt_pk_bf16(dst, s0, s1)
        elif kind == "mul_x":
            base, rsc_x = p
            e.v_pk_mul(base, rsc_x, base)
        elif kind == "mov_x":
            dst, src = p
            e.v_mov_v(dst, src)
        elif kind == "max3":
            dst, s0, s1, s2 = p
            e.v_max3_num(dst, s0, s1, s2)
        elif kind == "max2":
            dst, s0, s1 = p
            e.v_max_num(dst, s0, s1)
        elif kind == "raw_b":
            b_raw, lines_raw = p
            e.set_msb_bank(b_raw)
            for ln in lines_raw:
                e.raw(ln)
        else:
            raise ValueError(f"Unknown op kind: {kind}")

    # Order cross-friendly VALU (mul_x, fma, mov_x) BEFORE pure-bank VALU (add, cvt, max3)
    # so cross-bank slots stay in cross MSB for ds_load + mul_x/fma and flip to pure bank AT MOST ONCE!
    va_cross = [
        o for o in ops if o[1] in ("lval", "hval") and o[2] in ("mul_x", "fma", "mov_x")
    ]
    va_pure = [
        o
        for o in ops
        if o[1] in ("lval", "hval") and o[2] not in ("mul_x", "fma", "mov_x")
    ]
    va_l = va_cross + va_pure
    ex_l = [o for o in ops if o[1] == "exp"]
    raw_l = [o for o in ops if o[1] == "raw"]

    had_sep = bool(ds_ops and not ds_at_end)
    last_was_exp = False
    if ex_l and not had_sep and not va_l and raw_l:
        _emit_one(raw_l.pop(0))
        had_sep = True
        last_was_exp = False

    vi = ei = 0
    while vi < len(va_l) or ei < len(ex_l):
        rem_v = len(va_l) - vi
        rem_e = len(ex_l) - ei
        if had_sep and not last_was_exp and rem_e > rem_v and rem_e > 0:
            _emit_one(ex_l[ei])
            ei += 1
            last_was_exp = True
            if vi < len(va_l):
                _emit_one(va_l[vi])
                vi += 1
                last_was_exp = False
            elif ei < len(ex_l) and raw_l:
                _emit_one(raw_l.pop(0))
                last_was_exp = False
            elif ei < len(ex_l) and not allow_b2b_exp:
                raise AssertionError(f"EXP->EXP violation: ops={ops}")
            continue
        if vi < len(va_l):
            _emit_one(va_l[vi])
            vi += 1
            had_sep = True
            last_was_exp = False
        if ei < len(ex_l):
            if not allow_b2b_exp:
                assert had_sep and not last_was_exp, (
                    f"WMMA/EXP->EXP violation: ops={ops}"
                )
            _emit_one(ex_l[ei])
            ei += 1
            last_was_exp = True
            if ei < len(ex_l):
                if vi < len(va_l):
                    _emit_one(va_l[vi])
                    vi += 1
                    last_was_exp = False
                elif raw_l:
                    _emit_one(raw_l.pop(0))
                    last_was_exp = False
                elif not allow_b2b_exp:
                    raise AssertionError(f"EXP->EXP violation: ops={ops}")
    for ro in raw_l:
        _emit_one(ro)
    if ds_ops and ds_at_end:
        _emit_ds_list()


class BankGroupedPlanner:
    def __init__(self, n_stages: int) -> None:
        self.n_slots = n_stages * 8
        self.mode: list[tuple[str, int]] = []
        self.has_ds: list[bool] = []
        for st in range(n_stages):
            cur = st & 1
            nxt = 1 - cur
            for i in range(8):
                if i < 4:
                    self.mode.append(("pure", cur))
                    self.has_ds.append(False)
                elif i < 7:
                    self.mode.append(("cross", nxt))
                    self.has_ds.append(i in (4, 5))
                else:
                    self.mode.append(("pure", nxt))
                    self.has_ds.append(False)
        self.ops: list[list[tuple]] = [[] for _ in range(self.n_slots)]
        self.valu_cnt = [0] * self.n_slots
        self.exp_cnt = [0] * self.n_slots
        self.nonexp_v = [0] * self.n_slots
        self.lsum_slots: dict[tuple[int, int], set[int]] = {}

    def matching_slots(
        self, bank: int, lo: int, hi: int, allow_cross: bool
    ) -> list[int]:
        if lo > hi:
            return []
        lo = max(0, lo)
        hi = min(self.n_slots - 1, hi)
        return [
            s
            for s in range(lo, hi + 1)
            if self.mode[s][1] == bank and (allow_cross or self.mode[s][0] != "cross")
        ]

    def next_slot(self, bank: int, lo: int, allow_cross: bool) -> int | None:
        for s in range(max(0, lo), self.n_slots):
            if self.mode[s][1] == bank and (allow_cross or self.mode[s][0] != "cross"):
                return s
        return None

    def add(
        self, slot: int, op: tuple, valu_cost: int = 1, is_exp: bool = False
    ) -> None:
        self.ops[slot].append(op)
        self.valu_cnt[slot] += valu_cost
        if is_exp:
            self.exp_cnt[slot] += 1
        else:
            self.nonexp_v[slot] += valu_cost

    def pick_slot(
        self,
        bank: int,
        lo: int,
        hi: int,
        allow_cross: bool = False,
        prefer_cross: bool = False,
        is_exp: bool = False,
        max_exp: int = 1,
        lsum_key: tuple[int, int] | None = None,
        prefer_late: bool = False,
    ) -> int:
        assert 0 <= lo <= hi < self.n_slots, f"Invalid window [{lo}, {hi}]"
        base_cands = self.matching_slots(bank, lo, hi, allow_cross)
        if lsum_key is not None and base_cands:
            used = self.lsum_slots.get(lsum_key, set())
            cands = [s for s in base_cands if all(abs(s - u) >= 2 for u in used)]
            if not cands:
                cands = [s for s in base_cands if s not in used]
            if not cands:
                cands = base_cands
        else:
            cands = base_cands
        assert cands, (
            f"No matching slots for bank={bank}, allow_cross={allow_cross} in [{lo},{hi}]"
        )

        def _key(s: int) -> tuple:
            mk, _ = self.mode[s]
            cross_pen = (
                (0 if mk == "cross" else 1)
                if prefer_cross
                else (0 if mk == "pure" else 1)
            )
            pos_tie = -s if prefer_late else s
            if is_exp:
                # A ds_load before VALU counts as separator for the first exp!
                ds_sep = 1 if (self.has_ds[s] and mk != "pure") else 0
                need_sep = self.exp_cnt[s] + 1
                sep_def = max(0, need_sep - (self.nonexp_v[s] + ds_sep))
                over_e = 0 if self.exp_cnt[s] < max_exp else 1
                over_e2 = 0 if self.exp_cnt[s] < max(2, max_exp) else 1
                over_v = 0 if self.valu_cnt[s] < 4 else 1
                return (
                    sep_def,
                    over_e2,
                    over_e,
                    self.exp_cnt[s],
                    over_v,
                    self.valu_cnt[s],
                    cross_pen,
                    pos_tie,
                )
            else:
                over_v4 = 0 if self.valu_cnt[s] < 4 else 1
                over_v5 = 0 if self.valu_cnt[s] < 5 else 1
                return (over_v5, over_v4, self.valu_cnt[s], cross_pen, pos_tie)

        return min(cands, key=_key)


def emit_cold_qk_grouped_dyn(e: AsmEmitter, lbl: str) -> None:
    e.comment(f"=== Bank-Grouped Cold WSM=2 QK ({lbl}) ===")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_k0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR(b, 1))
    e.raw(f"s_branch {lbl}_kready")
    e.label(f"{lbl}_k0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR(b, 0))
    e.label(f"{lbl}_kready")

    e.set_msb_bank(0)
    for slot4, (n, kc) in enumerate(_qk_stage_coords(0)):
        off = n * 16 * K_STRIDE_BYTES + kc * 64
        dst = V_KVBUF(0, slot4)
        e.ds_load_b128(dst, V_RTMP(0, 3), off)
        e.ds_load_b128(dst + 4, V_RTMP(0, 3), off + 32)

    emit_wsm_set(e, 2)
    for qst in range(8):
        cur = qst & 1
        nxt = 1 - cur
        coords = _qk_stage_coords(qst)
        nxt_coords = _qk_stage_coords(qst + 1) if qst < 7 else None
        e.set_msb_bank(cur)
        for i in range(4):
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            n, kc = coords[i]
            e.wmma(
                V_S(cur, n),
                V_KVBUF(cur, i),
                V_Q(cur, kc),
                None if kc == 0 else V_S(cur, n),
            )
        for i in range(4):
            n, kc = coords[i]
            e.wmma(
                V_S(nxt, n),
                V_KVBUF(cur, i),
                V_Q(nxt, kc),
                None if kc == 0 else V_S(nxt, n),
            )
            if nxt_coords is not None and i in (0, 1):
                for sub_s in (2 * i, 2 * i + 1):
                    nn, nkc = nxt_coords[sub_s]
                    off = nn * 16 * K_STRIDE_BYTES + nkc * 64
                    dst = V_KVBUF(nxt, sub_s)
                    e.ds_load_b128(dst, V_RTMP(cur, 3), off)
                    e.ds_load_b128(dst + 4, V_RTMP(cur, 3), off + 32)
    emit_wsm_set(e, 0)


def _make_stage_ds_ops(
    kind: str,
    nxt: int,
    cur: int,
    addr_reg: int,
    k_or_v_items: list[tuple[int, int, int]],
    sub_indices: list[tuple[int, int]],
) -> list[tuple]:
    """Build ds_ops for given (slot4, hi) pairs: k_or_v_items[slot4] = (dst_base, off_lo, off_hi)."""
    out = []
    for slot4, hi in sub_indices:
        dst_base, off_lo, off_hi = k_or_v_items[slot4]
        out.append(
            (nxt, "ds", kind, (dst_base + hi * 4, addr_reg, off_hi if hi else off_lo))
        )
    return out


def emit_entry_qk1_overlapped_soft0(e: AsmEmitter) -> None:
    """64-WMMA Bank-Grouped QK(1) || Soft(0)[n=2..7] + RowSumFinalize(0) + RowMax(1)[0..5] + Preload V(0)."""
    e.comment("=== Entry QK(1) || Soft(0)[n=2..7] + RowMax(1)[0..5] + Preload V(0) ===")
    pl = BankGroupedPlanner(n_stages=8)
    rm_windows = [
        (0, 16, 23),
        (1, 18, 25),
        (2, 32, 39),
        (3, 34, 41),
        (4, 48, 55),
        (5, 50, 57),
    ]
    for rm_n, b0_s, b1_s in rm_windows:
        for m, s1 in ((0, b0_s), (1, b1_s)):
            s = V_S(m, rm_n)
            rm = V_RM(m)
            t0, t1 = V_RTMP(m, 0), V_RTMP(m, 1)
            pl.add(s1, (m, "lval", "max3", (t0, s + 0, s + 1, s + 2)))
            pl.add(s1, (m, "lval", "max3", (t1, s + 3, s + 4, s + 5)))
            if rm_n == 0:
                pl.add(s1, (m, "lval", "max2", (rm, s + 6, s + 7)))
            else:
                pl.add(s1, (m, "lval", "max3", (rm, s + 6, s + 7, rm)))
            pl.add(s1 + 1, (m, "lval", "max3", (rm, rm, t0, t1)))

    for m, s_base in ((0, 48), (1, 56)):
        la = V_LSUM_A(m) & 255
        lb = V_LSUM_B(m) & 255
        vl = V_L_STATE(m) & 255
        pl.add(s_base + 0, (m, "hval", "add", (V_LSUM_A(m), V_LSUM_B(m))))
        pl.add(
            s_base + 1, (m, "raw", "raw_b", (m, [f"v_add_f32 v{la}, v{la}, v{la + 1}"]))
        )
        pl.add(
            s_base + 2,
            (
                m,
                "raw",
                "raw_b",
                (m, [f"v_permlanex16_b32 v{lb}, v{la}, s{S_PERM_LO}, s{S_PERM_HI}"]),
            ),
        )
        pl.add(
            s_base + 3,
            (
                m,
                "raw",
                "raw_b",
                (
                    m,
                    [
                        f"v_add_f32 v{la}, v{la}, v{lb}",
                        f"v_add_f32 v{vl}, v{vl}, v{la}",
                    ],
                ),
            ),
            valu_cost=2,
        )

    e_fma: dict[tuple[int, int, int], int] = {}
    e_ac: dict[tuple[int, int, int], int] = {}
    for m in (0, 1):
        rowsum_lim = 46 if m == 0 else 54
        for n in range(2, 8):
            s = V_S(m, n)
            pk = n // 2
            sub = n & 1
            p_base = V_P(m, pk) + sub * 4
            s_over = pk * 16 + (0 if m == 0 else 4)
            # QK writes n=2*pk at s_over and n=2*pk+1 at s_over+1
            hard_hi = min(rowsum_lim, s_over + sub - 1)
            for j in range(4):
                if n in (2, 3):
                    fs = -2
                else:
                    ac_max_cands = pl.matching_slots(m, 0, hard_hi, True)
                    assert ac_max_cands
                    max_ac = ac_max_cands[-1]
                    exp_max_cands = pl.matching_slots(m, 0, max_ac - 2, True)
                    assert exp_max_cands
                    max_fma_hi = exp_max_cands[-1] - 2
                    # Seed early slots (0..3 for m=0, 4..7 for m=1) with FMAs so n=2,3 EXPs have 4 VALU separators!
                    fma_hi_use = (
                        min(max_fma_hi, 3 if m == 0 else 11)
                        if n in (4, 5, 6, 7)
                        else max_fma_hi
                    )
                    if not pl.matching_slots(m, 0, fma_hi_use, True):
                        fma_hi_use = max_fma_hi
                    fs = pl.pick_slot(
                        m,
                        0,
                        fma_hi_use,
                        allow_cross=True,
                        prefer_cross=False,
                    )
                    pl.add(fs, (m, "hval", "fma", (s + 2 * j, V_MSCL(m))))
                e_fma[(m, n, j)] = fs
                exp_first = pl.next_slot(m, max(0, fs + 2), True)
                assert exp_first is not None, (
                    f"Entry no EXP slot after fs={fs} for m={m}"
                )
                ac_min = max(2, fs + 4, exp_first + 2)
                if n in (2, 3):
                    # Keep n=2,3 ADD/CVT out of slots 0..3 (m=0) and 4..7 (m=1) so EXPs spread cleanly!
                    ac_min = max(ac_min, 12 if m == 0 else 8)
                if not pl.matching_slots(m, ac_min, hard_hi, True):
                    ac_min = max(2, fs + 4, exp_first + 1)
                as_ = pl.pick_slot(
                    m,
                    ac_min,
                    hard_hi,
                    allow_cross=True,
                    lsum_key=(m, j & 1),
                    prefer_late=True,
                )
                acc = V_LSUM_A(m) if (j & 1) == 0 else V_LSUM_B(m)
                pl.add(as_, (m, "hval", "add", (acc, s + 2 * j)))
                pl.lsum_slots.setdefault((m, j & 1), set()).add(as_)
                cs = pl.pick_slot(
                    m, ac_min, hard_hi, allow_cross=True, prefer_late=True
                )
                pl.add(cs, (m, "lval", "cvt", (p_base + j, s + 2 * j, s + 2 * j + 1)))
                e_ac[(m, n, j)] = min(as_, cs)
    for m in (0, 1):
        for n in range(2, 8):
            s = V_S(m, n)
            for j in range(4):
                elo = max(0, e_fma[(m, n, j)] + 2)
                ehi = e_ac[(m, n, j)] - 2
                if not pl.matching_slots(m, elo, ehi, True):
                    ehi = e_ac[(m, n, j)] - 1
                assert pl.matching_slots(m, elo, ehi, True), (
                    f"Entry empty EXP window m={m} n={n} j={j}: [{elo},{ehi}]"
                )
                for sub_k in (0, 1):
                    es = pl.pick_slot(
                        m, elo, ehi, allow_cross=True, is_exp=True, max_exp=2
                    )
                    pl.add(
                        es,
                        (m, "exp", "exp", (s + 2 * j + sub_k,)),
                        valu_cost=1,
                        is_exp=True,
                    )

    # Prime K(1)[qst=0] from LDS_K[0] into KVBUF[0], hiding FMA(n=2,3) underneath!
    e.set_msb_bank(0)
    for slot4, (n, kc) in enumerate(_qk_stage_coords(0)):
        off = n * 16 * K_STRIDE_BYTES + kc * 64
        dst = V_KVBUF(0, slot4)
        e.ds_load_b128(dst, V_K_ADDR(0, 0), off)
        e.ds_load_b128(dst + 4, V_K_ADDR(0, 0), off + 32)
    emit_wsm_set(e, 2)
    for b in (0, 1):
        e.set_msb_bank(b)
        for n in (2, 3):
            s = V_S(b, n)
            for j in range(4):
                e.v_pk_fma_scale(s + 2 * j, s + 2 * j, V_MSCL(b))

    half16_off = 16 * V_STRIDE_BYTES
    for qst in range(8):
        cur = qst & 1
        nxt = 1 - cur
        coords = _qk_stage_coords(qst)
        nxt_coords = _qk_stage_coords(qst + 1) if qst < 7 else None
        if nxt_coords is not None:
            ds_kind = "ds_k"
            ds_addr = V_K_ADDR(cur, 0)
            ds_items = [
                (
                    V_KVBUF(nxt, s4),
                    nn * 16 * K_STRIDE_BYTES + nkc * 64,
                    nn * 16 * K_STRIDE_BYTES + nkc * 64 + 32,
                )
                for s4, (nn, nkc) in enumerate(nxt_coords)
            ]
        else:
            ds_kind = "ds_v"
            ds_addr = V_V_ADDR(1, 0)
            ds_items = [
                (V_KVBUF(0, s4), s4 * 32, half16_off + s4 * 32) for s4 in range(4)
            ]
        e.set_msb_bank(cur)
        for i in range(4):
            slot = qst * 8 + i
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            n, kc = coords[i]
            e.wmma(
                V_S(cur, n),
                V_KVBUF(cur, i),
                V_Q(cur, kc),
                None if kc == 0 else V_S(cur, n),
            )
            _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=[], ds_at_end=False)
        for i in range(4):
            slot = qst * 8 + 4 + i
            n, kc = coords[i]
            e.wmma(
                V_S(nxt, n),
                V_KVBUF(cur, i),
                V_Q(nxt, kc),
                None if kc == 0 else V_S(nxt, n),
            )
            ds_l = (
                _make_stage_ds_ops(
                    ds_kind,
                    nxt,
                    cur,
                    ds_addr,
                    ds_items,
                    [(2 * i, 0), (2 * i, 1), (2 * i + 1, 0), (2 * i + 1, 1)],
                )
                if i in (0, 1)
                else []
            )
            if i < 3:
                _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=ds_l)
            else:
                _emit_grouped_slot_ops(
                    e, pl.ops[slot], ds_ops=ds_l, flip_bank_after_wmma=nxt
                )


def emit_cold_pv_nosoft_grouped_dyn(e: AsmEmitter, lbl: str) -> None:
    e.comment(
        f"=== Bank-Grouped Cold WSM=2 Final PV No-Softmax + Hidden Epilogue ({lbl}) ==="
    )
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_v0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR(b, 1))
    e.raw(f"s_branch {lbl}_vready")
    e.label(f"{lbl}_v0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR(b, 0))
    e.label(f"{lbl}_vready")

    half16_off = 16 * V_STRIDE_BYTES
    e.set_msb_bank(0)
    for d_loc in range(4):
        dst = V_KVBUF(0, d_loc)
        e.ds_load_tr16_b128(dst, V_RTMP(0, 3), d_loc * 32)
        e.ds_load_tr16_b128(dst + 4, V_RTMP(0, 3), half16_off + d_loc * 32)

    # Mirror V_RSC(1) into V_MSCL(0) (dead in Cold PV NoSoft; disjoint from V_RTMP!) for ZERO-MSB O(1, 4..7) rescale!
    e.v_mov_v(V_MSCL(0), V_RSC(1))
    e.v_mov_v(V_MSCL(0) + 1, V_RSC(1) + 1)

    emit_wsm_set(e, 2)
    # Pre-loop: rescale ONLY d=0..3 (hidden behind st=0 V ds_loads!); d=4..7 hidden inside st=0!
    e.raw(f"s_cmp_eq_u32 s{S_SUB_FLAG}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_no_orsc")
    for b in (0, 1):
        e.set_msb_bank(b)
        rsc = V_RSC(b)
        for d in range(4):
            base = V_O(b, d)
            for p in range(0, 8, 2):
                e.v_pk_mul(base + p, base + p, rsc)
    e.label(f"{lbl}_no_orsc")

    vl0, t0_0, t1_0, rsc0 = (
        V_L_STATE(0) & 255,
        V_RTMP(0, 0) & 255,
        V_RTMP(0, 1) & 255,
        V_RSC(0) & 255,
    )
    vl1, t0_1, t1_1, t2_1, rsc1 = (
        V_L_STATE(1) & 255,
        V_RTMP(1, 0) & 255,
        V_RTMP(1, 1) & 255,
        V_RTMP(1, 2) & 255,
        V_RSC(1) & 255,
    )

    for st in range(8):
        pk = st // 2
        dh = st & 1
        cur = dh
        nxt = 1 - cur
        nxt_pk = (st + 1) // 2
        nxt_dh = (st + 1) & 1
        nxt_base_off = nxt_pk * 32 * V_STRIDE_BYTES
        e.set_msb_bank(cur)
        for i in range(4):
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            if st == 4 and i == 0:
                emit_wave_wait_tensorcnt(e, 0, 0, f"{lbl}_wtk")
                e.raw("s_barrier_signal -1")
            if st == 6 and i == 0:
                e.raw("s_barrier_wait -1")
            d = dh * 4 + i
            e.wmma(V_O(cur, d), V_KVBUF(cur, i), V_P(cur, pk), V_O(cur, d))
            # Hide O_rescale(d=4..7), inv_l, epilogue LDS addrs, and O(1, 0..3) norm+cvt in pure-bank slots!
            if st == 0:
                # O(0, 4+i) rescale (safe unconditionally: for N==1, O==0 and V_RSC==1.0)
                ob = V_O(0, 4 + i)
                for p in range(0, 8, 2):
                    e.v_pk_mul(ob + p, ob + p, V_RSC(0))
            elif st == 1:
                if i == 0:
                    e.raw(f"v_rcp_f32 v{t0_1}, v{vl1}")
                elif i == 2:
                    e.raw(f"v_fma_f32 v{t1_1}, -v{vl1}, v{t0_1}, s{S_ONE_F32}")
                elif i == 3:
                    e.raw(f"v_fma_f32 v{rsc1}, v{t0_1}, v{t1_1}, v{t0_1}")
            elif st == 2:
                if i == 0:
                    e.raw(f"v_rcp_f32 v{t0_0}, v{vl0}")
                elif i == 2:
                    e.raw(f"v_fma_f32 v{t1_0}, -v{vl0}, v{t0_0}, s{S_ONE_F32}")
                elif i == 3:
                    e.raw(f"v_fma_f32 v{rsc0}, v{t0_0}, v{t1_0}, v{t0_0}")
            elif st == 3:
                if i == 0:
                    e.raw(f"v_cmp_eq_f32_e32 vcc_lo, 0, v{vl1}")
                    e.raw(f"v_and_b32 v{t0_1}, 15, v{V_LANE & 255}")
                    e.raw(f"v_lshrrev_b32 v{t1_1}, 4, v{V_LANE & 255}")
                    e.raw(f"v_lshlrev_b32 v{t2_1}, 5, v{V_WAVE_ID & 255}")
                elif i == 1:
                    e.raw(f"v_cndmask_b32_e64 v{rsc1}, v{rsc1}, 0, vcc_lo")
                    e.raw(f"v_add_nc_u32 v{t2_1}, v{t2_1}, v{t0_1}")
                elif i == 2:
                    e.raw(f"v_mov_b32 v{rsc1 + 1}, v{rsc1}")
                    e.raw(f"v_mul_lo_u32 v{t0_1}, v{t2_1}, {K_STRIDE_BYTES}")
                    e.raw(f"v_lshlrev_b32 v{t2_1}, 2, v{t2_1}")
                elif i == 3:
                    e.raw(f"v_lshl_add_u32 v{t0_1}, v{t1_1}, 4, v{t0_1}")
            elif st == 4:
                if i == 0:
                    e.raw(f"v_cmp_eq_f32_e32 vcc_lo, 0, v{vl0}")
                elif i == 1:
                    e.raw(f"v_cndmask_b32_e64 v{rsc0}, v{rsc0}, 0, vcc_lo")
                elif i == 2:
                    e.raw(f"v_mov_b32 v{rsc0 + 1}, v{rsc0}")
            elif st == 5:
                if i == 0:
                    e.raw(
                        f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, {LDS_BRIDGE + BR_ML_OUT}"
                    )
                    e.raw(f"v_add_nc_u32 v{t1_1}, s{S_SMEM_BASE}, v{t0_1}")
                    e.raw(f"v_add_nc_u32 v{t2_1}, s{S_TMP0}, v{t2_1}")
                elif i == 1:
                    e.raw(f"v_add_nc_u32 v{t0_1}, {16 * K_STRIDE_BYTES}, v{t1_1}")
            elif st == 7:
                # O(1, 0..3) finished at st=6 i=4..7 (4+ WMMAs ago!) -> normalize + pack in pure Bank 1!
                ob = V_O(1, i)
                for p in range(0, 8, 2):
                    e.v_pk_mul(ob + p, ob + p, V_RSC(1))
                if i > 0:
                    ob_prev = V_O(1, i - 1)
                    sp_prev = V_S(1, i - 1)
                    for j in range(4):
                        e.v_cvt_pk_bf16(
                            sp_prev + j, ob_prev + 2 * j, ob_prev + 2 * j + 1
                        )
        for i in range(4):
            d = dh * 4 + i
            e.wmma(V_O(nxt, d), V_KVBUF(cur, i), V_P(nxt, pk), V_O(nxt, d))
            if st == 0:
                # Cross 0x54: O(1, 4+i) rescale via V_MSCL(0) -> ZERO MSB switch!
                ob = V_O(1, 4 + i)
                for p in range(0, 8, 2):
                    e.v_pk_mul(ob + p, V_MSCL(0), ob + p)
            elif st == 5 and i == 2:
                # Cross 0x01: mirror Bank-0 O addr & m/l addr -> ZERO MSB switch!
                e.v_mov_v(V_RTMP(0, 0), V_RTMP(1, 1))
                e.v_mov_v(V_RTMP(0, 2), V_RTMP(1, 2))
            elif st == 6 and i == 2:
                # Cross 0x54: mirror inv_l(0) into V_MSCL(1) (disjoint from V_RTMP!) -> ZERO MSB switch!
                e.v_mov_v(V_MSCL(1), V_RSC(0))
                e.v_mov_v(V_MSCL(1) + 1, V_RSC(0) + 1)
            elif st == 7:
                # Cross 0x01: O(0, 0..3) finished at st=6 i=0..3 -> normalize via V_MSCL(1) with ZERO MSB switch!
                ob = V_O(0, i)
                for p in range(0, 8, 2):
                    e.v_pk_mul(ob + p, V_MSCL(1), ob + p)
            if st < 7 and i in (0, 1):
                for sub_s in (2 * i, 2 * i + 1):
                    nd = nxt_dh * 4 + sub_s
                    dst = V_KVBUF(nxt, sub_s)
                    e.ds_load_tr16_b128(dst, V_RTMP(cur, 3), nxt_base_off + nd * 32)
                    e.ds_load_tr16_b128(
                        dst + 4, V_RTMP(cur, 3), nxt_base_off + half16_off + nd * 32
                    )
    # Keep WSM=2 into streamlined .L_epilogue_norm (switched back to 0 right before final ds_wait/O TDM)!


def emit_cold_pv_with_softmax_grouped_dyn(e: AsmEmitter, lbl: str) -> None:
    e.comment(f"=== Bank-Grouped Cold WSM=2 PV(t-1) || Softmax(t) ({lbl}, 4ds2) ===")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_v0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR(b, 1))
    e.raw(f"s_branch {lbl}_vready")
    e.label(f"{lbl}_v0")
    for b in (0, 1):
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR(b, 0))
    e.label(f"{lbl}_vready")

    half16_off = 16 * V_STRIDE_BYTES
    e.set_msb_bank(0)
    for d_loc in range(4):
        dst = V_KVBUF(0, d_loc)
        e.ds_load_tr16_b128(dst, V_RTMP(0, 3), d_loc * 32)
        e.ds_load_tr16_b128(dst + 4, V_RTMP(0, 3), half16_off + d_loc * 32)

    for b in (0, 1):
        e.set_msb_bank(b)
        la = V_LSUM_A(b) & 255
        lb = V_LSUM_B(b) & 255
        e.raw(f"v_mov_b32 v{la}, 0")
        e.raw(f"v_mov_b32 v{la + 1}, 0")
        e.raw(f"v_mov_b32 v{lb}, 0")
        e.raw(f"v_mov_b32 v{lb + 1}, 0")
        for n in (0, 1):
            s = V_S(b, n)
            for j in range(4):
                e.v_pk_fma_scale(s + 2 * j, s + 2 * j, V_MSCL(b))

    # Smoothly schedule ALL n=0..7 FMA -> EXP -> ADD (and CVT for n=0..5) across all 64 PV slots!
    # Only CVT(n=6, 7) (waiting on P(m, 3) dead after st=7) + RowSumFinalize remain after PV.
    pl = BankGroupedPlanner(n_stages=8)
    c_fma: dict[tuple[int, int, int], int] = {}
    c_ac: dict[tuple[int, int, int], int] = {}
    for m in (0, 1):
        hard_hi = 63
        ac_max_cands = pl.matching_slots(m, 0, hard_hi, True)
        max_ac = ac_max_cands[-1]
        exp_max_cands = pl.matching_slots(m, 0, max_ac - 2, True)
        max_fma_hi = exp_max_cands[-1] - 2
        for n in range(8):
            s = V_S(m, n)
            pk = n // 2
            sub = n & 1
            p_base = V_P(m, pk) + sub * 4
            p_dead = (pk + 1) * 16
            for j in range(4):
                if n in (0, 1):
                    fs = -2
                else:
                    f_lo = 20 if n >= 6 else 0
                    f_hi = min(max_fma_hi, 39 if n >= 6 else (19 if m == 0 else 23))
                    fs = pl.pick_slot(
                        m, f_lo, f_hi, allow_cross=True, prefer_cross=False
                    )
                    pl.add(fs, (m, "hval", "fma", (s + 2 * j, V_MSCL(m))))
                c_fma[(m, n, j)] = fs
                exp_first = pl.next_slot(m, max(0, fs + 2), True)
                assert exp_first is not None
                add_floor = (16, 24, 36, 48)[pk]
                add_min = max(2, fs + 4, exp_first + 2, add_floor)
                as_ = pl.pick_slot(
                    m,
                    add_min,
                    hard_hi,
                    allow_cross=True,
                    lsum_key=(m, j & 1),
                    prefer_late=True,
                )
                acc = V_LSUM_A(m) if (j & 1) == 0 else V_LSUM_B(m)
                pl.add(as_, (m, "hval", "add", (acc, s + 2 * j)))
                pl.lsum_slots.setdefault((m, j & 1), set()).add(as_)
                if pk < 3:
                    cvt_min = max(add_min, p_dead)
                    cs = pl.pick_slot(
                        m,
                        cvt_min,
                        hard_hi,
                        allow_cross=True,
                        prefer_late=True,
                    )
                    pl.add(
                        cs, (m, "lval", "cvt", (p_base + j, s + 2 * j, s + 2 * j + 1))
                    )
                    c_ac[(m, n, j)] = min(as_, cs)
                else:
                    c_ac[(m, n, j)] = as_
    for m in (0, 1):
        for n in range(8):
            s = V_S(m, n)
            for j in range(4):
                elo = max(0, c_fma[(m, n, j)] + 2)
                ehi = c_ac[(m, n, j)] - 2
                assert pl.matching_slots(m, elo, ehi, True), (
                    f"ColdPV empty EXP window m={m} n={n} j={j}: [{elo},{ehi}]"
                )
                for sub_k in (0, 1):
                    es = pl.pick_slot(
                        m, elo, ehi, allow_cross=True, is_exp=True, max_exp=3
                    )
                    pl.add(
                        es,
                        (m, "exp", "exp", (s + 2 * j + sub_k,)),
                        valu_cost=1,
                        is_exp=True,
                    )

    emit_wsm_set(e, 2)
    for st in range(8):
        pk = st // 2
        dh = st & 1
        cur = dh
        nxt = 1 - cur
        nxt_pk = (st + 1) // 2
        nxt_dh = (st + 1) & 1
        nxt_base_off = nxt_pk * 32 * V_STRIDE_BYTES
        ds_items = (
            [
                (
                    V_KVBUF(nxt, s4),
                    nxt_base_off + (nxt_dh * 4 + s4) * 32,
                    nxt_base_off + half16_off + (nxt_dh * 4 + s4) * 32,
                )
                for s4 in range(4)
            ]
            if st < 7
            else []
        )
        e.set_msb_bank(cur)
        for i in range(4):
            slot = st * 8 + i
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            d = dh * 4 + i
            e.wmma(V_O(cur, d), V_KVBUF(cur, i), V_P(cur, pk), V_O(cur, d))
            _emit_grouped_slot_ops(
                e,
                pl.ops[slot],
                ds_ops=[],
                ds_at_end=False,
                allow_b2b_exp=True,
            )
        for i in range(4):
            slot = st * 8 + 4 + i
            d = dh * 4 + i
            e.wmma(V_O(nxt, d), V_KVBUF(cur, i), V_P(nxt, pk), V_O(nxt, d))
            ds_l = (
                _make_stage_ds_ops(
                    "ds_v",
                    nxt,
                    cur,
                    V_RTMP(cur, 3),
                    ds_items,
                    [(2 * i, 0), (2 * i, 1), (2 * i + 1, 0), (2 * i + 1, 1)],
                )
                if st < 7 and i in (0, 1)
                else []
            )
            if i < 3:
                _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=ds_l, allow_b2b_exp=True)
            else:
                _emit_grouped_slot_ops(
                    e,
                    pl.ops[slot],
                    ds_ops=ds_l,
                    flip_bank_after_wmma=nxt,
                    allow_b2b_exp=True,
                )
    emit_wsm_set(e, 0)

    # Only CVT(n=6, 7) + RowSumFinalize remain! All 128 EXPs and ADDs already finished during PV!
    for b in (0, 1):
        e.set_msb_bank(b)
        s6 = V_S(b, 6)
        s7 = V_S(b, 7)
        p6 = V_P(b, 3)
        for j in range(4):
            e.v_cvt_pk_bf16(p6 + j, s6 + 2 * j, s6 + 2 * j + 1)
        p7 = V_P(b, 3) + 4
        for j in range(4):
            e.v_cvt_pk_bf16(p7 + j, s7 + 2 * j, s7 + 2 * j + 1)
        e.v_pk_add(V_LSUM_A(b), V_LSUM_A(b), V_LSUM_B(b))
        la = V_LSUM_A(b) & 255
        t0, t1 = V_RTMP(b, 0) & 255, V_RTMP(b, 1) & 255
        vl = V_L_STATE(b) & 255
        e.raw(f"v_add_f32 v{t0}, v{la}, v{la + 1}")
        e.raw(f"v_permlanex16_b32 v{t1}, v{t0}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_add_f32 v{t0}, v{t0}, v{t1}")
        e.raw(f"v_add_f32 v{vl}, v{vl}, v{t0}")


def plan_steady_128_grouped() -> BankGroupedPlanner:
    pl = BankGroupedPlanner(n_stages=16)

    # 1. RowMax(6, 7) + SoftStateUpdate(t) + Cross-Bank V_RSC_X mirror!
    rm0, vm0, vl0 = V_RM(0) & 255, V_M_STATE(0) & 255, V_L_STATE(0) & 255
    t0_0, t1_0 = V_RTMP(0, 0) & 255, V_RTMP(0, 1) & 255
    mscl0, rsc0 = V_MSCL(0) & 255, V_RSC(0) & 255
    la0, lb0 = V_LSUM_A(0) & 255, V_LSUM_B(0) & 255
    s6_0, s7_0 = V_S(0, 6), V_S(0, 7)
    pl.add(0, (0, "lval", "max3", (V_RTMP(0, 0), s6_0 + 0, s6_0 + 1, s6_0 + 2)))
    pl.add(0, (0, "lval", "max3", (V_RTMP(0, 1), s6_0 + 3, s6_0 + 4, s6_0 + 5)))
    pl.add(0, (0, "lval", "max3", (V_RM(0), s6_0 + 6, s6_0 + 7, V_RM(0))))
    pl.add(1, (0, "lval", "max3", (V_RM(0), V_RM(0), V_RTMP(0, 0), V_RTMP(0, 1))))
    pl.add(1, (0, "lval", "max3", (V_RTMP(0, 0), s7_0 + 0, s7_0 + 1, s7_0 + 2)))
    pl.add(1, (0, "lval", "max3", (V_RTMP(0, 1), s7_0 + 3, s7_0 + 4, s7_0 + 5)))
    pl.add(1, (0, "lval", "max3", (V_RM(0), s7_0 + 6, s7_0 + 7, V_RM(0))))
    pl.add(2, (0, "lval", "max3", (V_RM(0), V_RM(0), V_RTMP(0, 0), V_RTMP(0, 1))))
    pl.add(
        2,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_permlanex16_b32 v{t0_0}, v{rm0}, s{S_PERM_LO}, s{S_PERM_HI}",
                    f"v_mov_b32 v{la0}, 0",
                    f"v_mov_b32 v{la0 + 1}, 0",
                ],
            ),
        ),
        valu_cost=3,
    )
    pl.add(
        3,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_max_num_f32 v{rm0}, v{rm0}, v{t0_0}",
                    f"v_max_num_f32 v{t0_0}, v{vm0}, v{rm0}",
                    f"v_sub_f32 v{t1_0}, v{vm0}, v{t0_0}",
                    f"v_mov_b32 v{vm0}, v{t0_0}",
                ],
            ),
        ),
        valu_cost=4,
    )
    pl.add(
        12,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_mul_f32_e32 v{mscl0}, s{S_NEG_SCALE}, v{t0_0}",
                    f"v_mul_f32_e32 v{t1_0}, s{S_SCALE}, v{t1_0}",
                    f"v_mov_b32 v{lb0}, 0",
                    f"v_mov_b32 v{lb0 + 1}, 0",
                ],
            ),
        ),
        valu_cost=4,
    )
    pl.add(
        13,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_mov_b32 v{mscl0 + 1}, v{mscl0}",
                    f"v_exp_f32 v{rsc0}, v{t1_0}",
                ],
            ),
        ),
        valu_cost=2,
        is_exp=True,
    )
    pl.add(
        15,
        (0, "raw", "raw_b", (0, [f"v_mul_f32 v{vl0}, v{vl0}, v{rsc0}"])),
        valu_cost=1,
    )
    pl.add(
        15, (0, "raw", "raw_b", (0, [f"v_mov_b32 v{rsc0 + 1}, v{rsc0}"])), valu_cost=1
    )
    pl.add(22, (1, "lval", "mov_x", (V_RSC_X(1), V_RSC(0))))
    pl.add(22, (1, "lval", "mov_x", (V_RSC_X(1) + 1, V_RSC(0) + 1)))

    rm1, vm1, vl1 = V_RM(1) & 255, V_M_STATE(1) & 255, V_L_STATE(1) & 255
    t0_1, t1_1 = V_RTMP(1, 0) & 255, V_RTMP(1, 1) & 255
    mscl1, rsc1 = V_MSCL(1) & 255, V_RSC(1) & 255
    la1, lb1 = V_LSUM_A(1) & 255, V_LSUM_B(1) & 255
    s6_1, s7_1 = V_S(1, 6), V_S(1, 7)
    pl.add(7, (1, "lval", "max3", (V_RTMP(1, 0), s6_1 + 0, s6_1 + 1, s6_1 + 2)))
    pl.add(7, (1, "lval", "max3", (V_RTMP(1, 1), s6_1 + 3, s6_1 + 4, s6_1 + 5)))
    pl.add(7, (1, "lval", "max3", (V_RM(1), s6_1 + 6, s6_1 + 7, V_RM(1))))
    pl.add(8, (1, "lval", "max3", (V_RM(1), V_RM(1), V_RTMP(1, 0), V_RTMP(1, 1))))
    pl.add(8, (1, "lval", "max3", (V_RTMP(1, 0), s7_1 + 0, s7_1 + 1, s7_1 + 2)))
    pl.add(8, (1, "lval", "max3", (V_RTMP(1, 1), s7_1 + 3, s7_1 + 4, s7_1 + 5)))
    pl.add(8, (1, "lval", "max3", (V_RM(1), s7_1 + 6, s7_1 + 7, V_RM(1))))
    pl.add(9, (1, "lval", "max3", (V_RM(1), V_RM(1), V_RTMP(1, 0), V_RTMP(1, 1))))
    pl.add(
        9,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_permlanex16_b32 v{t0_1}, v{rm1}, s{S_PERM_LO}, s{S_PERM_HI}",
                    f"v_mov_b32 v{la1}, 0",
                    f"v_mov_b32 v{la1 + 1}, 0",
                ],
            ),
        ),
        valu_cost=3,
    )
    pl.add(
        10,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_max_num_f32 v{rm1}, v{rm1}, v{t0_1}",
                    f"v_max_num_f32 v{t0_1}, v{vm1}, v{rm1}",
                    f"v_sub_f32 v{t1_1}, v{vm1}, v{t0_1}",
                    f"v_mov_b32 v{vm1}, v{t0_1}",
                ],
            ),
        ),
        valu_cost=4,
    )
    pl.add(
        11,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_mul_f32_e32 v{mscl1}, s{S_NEG_SCALE}, v{t0_1}",
                    f"v_mul_f32_e32 v{t1_1}, s{S_SCALE}, v{t1_1}",
                    f"v_mov_b32 v{lb1}, 0",
                    f"v_mov_b32 v{lb1 + 1}, 0",
                ],
            ),
        ),
        valu_cost=4,
    )
    pl.add(
        20,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_mov_b32 v{mscl1 + 1}, v{mscl1}",
                    f"v_exp_f32 v{rsc1}, v{t1_1}",
                ],
            ),
        ),
        valu_cost=2,
        is_exp=True,
    )
    pl.add(
        23,
        (1, "raw", "raw_b", (1, [f"v_mul_f32 v{vl1}, v{vl1}, v{rsc1}"])),
        valu_cost=1,
    )
    pl.add(
        23, (1, "raw", "raw_b", (1, [f"v_mov_b32 v{rsc1 + 1}, v{rsc1}"])), valu_cost=1
    )
    pl.add(30, (0, "lval", "mov_x", (V_RSC_X(0), V_RSC(1))))
    pl.add(30, (0, "lval", "mov_x", (V_RSC_X(0) + 1, V_RSC(1) + 1)))

    # 2. Inline RowMax(0..5) of QK(t+1)
    for rm_n, b0_s, b1_s in (
        (0, 80, 87),
        (1, 82, 89),
        (2, 96, 103),
        (3, 98, 105),
        (4, 112, 119),
        (5, 114, 121),
    ):
        for m, s1 in ((0, b0_s), (1, b1_s)):
            s = V_S(m, rm_n)
            rm = V_RM(m)
            t0, t1 = V_RTMP(m, 0), V_RTMP(m, 1)
            pl.add(s1, (m, "lval", "max3", (t0, s + 0, s + 1, s + 2)))
            pl.add(s1, (m, "lval", "max3", (t1, s + 3, s + 4, s + 5)))
            if rm_n == 0:
                pl.add(s1, (m, "lval", "max2", (rm, s + 6, s + 7)))
            else:
                pl.add(s1, (m, "lval", "max3", (rm, s + 6, s + 7, rm)))
            pl.add(s1 + 1, (m, "lval", "max3", (rm, rm, t0, t1)))

    # 3. RowSumFinalize(t)
    for m, s_base in ((0, 112), (1, 119)):
        la = V_LSUM_A(m) & 255
        lb = V_LSUM_B(m) & 255
        vl = V_L_STATE(m) & 255
        pl.add(s_base + 0, (m, "hval", "add", (V_LSUM_A(m), V_LSUM_B(m))))
        pl.add(
            s_base + 1, (m, "raw", "raw_b", (m, [f"v_add_f32 v{la}, v{la}, v{la + 1}"]))
        )
        pl.add(
            s_base + 2,
            (
                m,
                "raw",
                "raw_b",
                (m, [f"v_permlanex16_b32 v{lb}, v{la}, s{S_PERM_LO}, s{S_PERM_HI}"]),
            ),
        )
        pl.add(
            s_base + 3,
            (
                m,
                "raw",
                "raw_b",
                (
                    m,
                    [
                        f"v_add_f32 v{la}, v{la}, v{lb}",
                        f"v_add_f32 v{vl}, v{vl}, v{la}",
                    ],
                ),
            ),
            valu_cost=2,
        )

    b1_orsc_slots = [68, 69, 70, 84, 85, 86, 100, 101, 102, 116, 117, 118]
    b0_orsc_slots = [76, 77, 78, 92, 93, 94, 108, 109, 110, 124, 125, 126]
    for m, qk_slist in ((1, b1_orsc_slots), (0, b0_orsc_slots)):
        rsc_x = V_RSC_X(1 - m)
        for d in range(8):
            base = V_O(m, d)
            cands = ([60, 61, 62] + qk_slist) if (m == 0 and d < 4) else qk_slist
            for p in range(0, 8, 2):
                w = min(cands, key=lambda s: (pl.valu_cnt[s], s))
                pl.add(w, (m, "hval", "mul_x", (base + p, rsc_x)))

    # 5. Smooth 128-slot Softmax(t) FMA -> EXP -> ADD + CVT!
    fma_s: dict[tuple[int, int, int], int] = {}
    ac_s: dict[tuple[int, int, int], int] = {}
    for m in (0, 1):
        lo_base = 14 if m == 0 else 21
        rowsum_lim = 110 if m == 0 else 117
        for n in range(8):
            pk = n // 2
            sub = n & 1
            p_dead = (pk + 1) * 16
            s_over = 64 + pk * 16 + (0 if m == 0 else 4)
            hard_hi = min(rowsum_lim, s_over - 3)
            s = V_S(m, n)
            mscl = V_MSCL(m)
            p_base = V_P(m, pk) + sub * 4
            ac_cands_max = pl.matching_slots(m, max(lo_base + 4, p_dead), hard_hi, True)
            assert ac_cands_max, (
                f"No AC slots for m={m} n={n} in [{max(lo_base + 4, p_dead)},{hard_hi}]"
            )
            max_ac = ac_cands_max[-1]
            exp_cands_max = pl.matching_slots(m, lo_base + 2, max_ac - 2, True)
            assert exp_cands_max, (
                f"No EXP slots for m={m} n={n} in [{lo_base + 2},{max_ac - 2}]"
            )
            # Keep FMAs early (first ~24 slots) and ADD/CVT late (trailing ~22 slots before hard_hi)
            # so EXP has wide 25-50 slot windows spanning [16..107] -> <= 2 EXP/slot everywhere!
            fma_cap = min(exp_cands_max[-1] - 2, lo_base + 16 * pk + 12)
            fma_hi = max(lo_base, fma_cap)
            if not pl.matching_slots(m, lo_base, fma_hi, True):
                fma_hi = exp_cands_max[-1] - 2
            for j in range(4):
                fs = pl.pick_slot(
                    m, lo_base, fma_hi, allow_cross=True, prefer_cross=(n < 2)
                )
                pl.add(fs, (m, "hval", "fma", (s + 2 * j, mscl)))
                fma_s[(m, n, j)] = fs
                exp_first = pl.next_slot(m, fs + 2, True)
                assert exp_first is not None, (
                    f"No EXP slot after fs={fs} for m={m} n={n}"
                )
                late_floor = max(lo_base + 4, hard_hi - 22)
                add_lo = max(fs + 4, exp_first + 2, late_floor)
                if not pl.matching_slots(m, add_lo, hard_hi, True):
                    add_lo = max(fs + 4, lo_base + 4, exp_first + 2)
                cvt_lo = max(add_lo, p_dead)
                if not pl.matching_slots(m, cvt_lo, hard_hi, True):
                    cvt_lo = max(fs + 4, p_dead, exp_first + 2)
                as_ = pl.pick_slot(
                    m,
                    add_lo,
                    hard_hi,
                    allow_cross=True,
                    lsum_key=(m, j & 1),
                    prefer_late=True,
                )
                acc = V_LSUM_A(m) if (j & 1) == 0 else V_LSUM_B(m)
                pl.add(as_, (m, "hval", "add", (acc, s + 2 * j)))
                pl.lsum_slots.setdefault((m, j & 1), set()).add(as_)
                cs = pl.pick_slot(
                    m, cvt_lo, hard_hi, allow_cross=True, prefer_late=True
                )
                pl.add(cs, (m, "lval", "cvt", (p_base + j, s + 2 * j, s + 2 * j + 1)))
                ac_s[(m, n, j)] = min(as_, cs)

    for m in (0, 1):
        for n in range(8):
            s = V_S(m, n)
            for j in range(4):
                e_lo = fma_s[(m, n, j)] + 2
                e_hi = ac_s[(m, n, j)] - 2
                assert pl.matching_slots(m, e_lo, e_hi, True), (
                    f"Empty EXP window m={m} n={n} j={j}: [{e_lo},{e_hi}] (fs={fma_s[(m, n, j)]}, ac={ac_s[(m, n, j)]})"
                )
                for sub_k in (0, 1):
                    es = pl.pick_slot(
                        m,
                        e_lo,
                        e_hi,
                        allow_cross=True,
                        is_exp=True,
                        max_exp=1,
                    )
                    pl.add(
                        es,
                        (m, "exp", "exp", (s + 2 * j + sub_k,)),
                        valu_cost=1,
                        is_exp=True,
                    )

    return pl


def emit_steady_step_grouped(
    e: AsmEmitter, pl: BankGroupedPlanner, is_u1: bool, lbl: str
) -> None:
    v_slot = 0 if is_u1 else 1
    v_nxt = 1 - v_slot
    k_slot = 1 if is_u1 else 0
    k_refill = 1 - k_slot
    half16_off = 16 * V_STRIDE_BYTES
    e.comment(
        f"=== Bank-Grouped Steady {'u1 (odd t)' if is_u1 else 'u0 (even t)'} (4ds2): v={v_slot}->vn={v_nxt}, k={k_slot}->kr={k_refill} ==="
    )

    # --- Phase A: PV(t-1) (st = 0..7, slots 0..63) ---
    for st in range(8):
        pk = st // 2
        dh = st & 1
        cur = dh
        nxt = 1 - cur
        nxt_pk = (st + 1) // 2
        nxt_dh = (st + 1) & 1
        nxt_base_off = nxt_pk * 32 * V_STRIDE_BYTES
        if st < 7:
            ds_kind = "ds_v"
            ds_addr = V_V_ADDR(cur, v_slot)
            ds_items = [
                (
                    V_KVBUF(nxt, s4),
                    nxt_base_off + (nxt_dh * 4 + s4) * 32,
                    nxt_base_off + half16_off + (nxt_dh * 4 + s4) * 32,
                )
                for s4 in range(4)
            ]
        else:
            ds_kind = "ds_k"
            ds_addr = V_K_ADDR(1, k_slot)
            k0_coords = _qk_stage_coords(0)
            ds_items = [
                (
                    V_KVBUF(0, s4),
                    nn * 16 * K_STRIDE_BYTES + nkc * 64,
                    nn * 16 * K_STRIDE_BYTES + nkc * 64 + 32,
                )
                for s4, (nn, nkc) in enumerate(k0_coords)
            ]

        e.set_msb_bank(cur)
        for i in range(4):
            slot = st * 8 + i
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            if st == 5 and i == 0:
                emit_wave_wait_tensorcnt(e, 0, 0, f"{lbl}_wtk")
                emit_promoted_barrier_signal(e, f"{lbl}_barA")
            if st == 7 and i == 0:
                emit_promoted_barrier_wait(e, f"{lbl}_barA")
                emit_tdm_issue_single(e, True, k_refill, f"{lbl}_kref")
            d = dh * 4 + i
            e.wmma(V_O(cur, d), V_KVBUF(cur, i), V_P(cur, pk), V_O(cur, d))
            _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=[], ds_at_end=False)

        for i in range(4):
            slot = st * 8 + 4 + i
            d = dh * 4 + i
            e.wmma(V_O(nxt, d), V_KVBUF(cur, i), V_P(nxt, pk), V_O(nxt, d))
            ds_l = (
                _make_stage_ds_ops(
                    ds_kind,
                    nxt,
                    cur,
                    ds_addr,
                    ds_items,
                    [(2 * i, 0), (2 * i, 1), (2 * i + 1, 0), (2 * i + 1, 1)],
                )
                if i in (0, 1)
                else []
            )
            if i < 3:
                _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=ds_l)
            else:
                _emit_grouped_slot_ops(
                    e, pl.ops[slot], ds_ops=ds_l, flip_bank_after_wmma=nxt
                )

    # --- Phase B: QK(t+1) (qst = 0..7, slots 64..127) ---
    for qst in range(8):
        st = 8 + qst
        cur = qst & 1
        nxt = 1 - cur
        coords = _qk_stage_coords(qst)
        nxt_coords = _qk_stage_coords(qst + 1) if qst < 7 else None
        if nxt_coords is not None:
            ds_kind = "ds_k"
            ds_addr = V_K_ADDR(cur, k_slot)
            ds_items = [
                (
                    V_KVBUF(nxt, s4),
                    nn * 16 * K_STRIDE_BYTES + nkc * 64,
                    nn * 16 * K_STRIDE_BYTES + nkc * 64 + 32,
                )
                for s4, (nn, nkc) in enumerate(nxt_coords)
            ]
        else:
            ds_kind = "ds_v"
            ds_addr = V_V_ADDR(1, v_nxt)
            ds_items = [
                (V_KVBUF(0, s4), s4 * 32, half16_off + s4 * 32) for s4 in range(4)
            ]

        e.set_msb_bank(cur)
        for i in range(4):
            slot = st * 8 + i
            if i == 0:
                e.raw("s_wait_dscnt 0x04")
            elif i == 2:
                e.raw("s_wait_dscnt 0x00")
            if qst == 5 and i == 0:
                emit_wave_wait_tensorcnt(e, 1, 0, f"{lbl}_wtv")
                e.raw("s_barrier_signal -1")
            if qst == 7 and i == 0:
                e.raw("s_barrier_wait -1")
                emit_tdm_issue_single(e, False, v_slot, f"{lbl}_vref")
            n, kc = coords[i]
            e.wmma(
                V_S(cur, n),
                V_KVBUF(cur, i),
                V_Q(cur, kc),
                None if kc == 0 else V_S(cur, n),
            )
            _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=[], ds_at_end=False)

        for i in range(4):
            slot = st * 8 + 4 + i
            n, kc = coords[i]
            e.wmma(
                V_S(nxt, n),
                V_KVBUF(cur, i),
                V_Q(nxt, kc),
                None if kc == 0 else V_S(nxt, n),
            )
            ds_l = (
                _make_stage_ds_ops(
                    ds_kind,
                    nxt,
                    cur,
                    ds_addr,
                    ds_items,
                    [(2 * i, 0), (2 * i, 1), (2 * i + 1, 0), (2 * i + 1, 1)],
                )
                if i in (0, 1)
                else []
            )
            if i < 3:
                _emit_grouped_slot_ops(e, pl.ops[slot], ds_ops=ds_l)
            else:
                _emit_grouped_slot_ops(
                    e, pl.ops[slot], ds_ops=ds_l, flip_bank_after_wmma=nxt
                )

    e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_i32 s{S_K_TILE}, s{S_K_TILE}, 128")


def build_mainloop_asm() -> str:
    e = AsmEmitter(max_vgprs=512, scale_sreg=S_SCALE, scale_in_src0=True)
    pl = plan_steady_128_grouped()

    emit_wsm_set(e, 0)
    e.reset_msb(0x00)

    e.raw(f"s_mov_b32 s{S_BR_ADDR}, %[br]")
    e.raw(f"s_mov_b32 s{S_PERM_LO}, 0x76543210")
    e.raw(f"s_mov_b32 s{S_PERM_HI}, 0xfedcba98")
    e.raw(f"s_mov_b32 s{S_NEG_INF}, 0xFF800000")
    e.raw(f"s_mov_b32 s{S_ONE_F32}, 0x3F800000")

    e.set_msb(dst=1, src0=0)
    e.raw(f"v_and_b32 v{V_LANE & 255}, 31, %[tid]")
    e.raw(f"v_lshrrev_b32 v{V_WAVE_ID & 255}, 5, %[tid]")
    e.set_msb_bank(1)
    e.raw(f"v_readfirstlane_b32 s{S_WAVE_ID}, v{V_WAVE_ID & 255}")
    e.raw(f"v_lshrrev_b32 v{V_RTMP(1, 1) & 255}, 4, v{V_LANE & 255}")
    e.raw(f"v_lshlrev_b32 v{V_HALF_BIT & 255}, 3, v{V_RTMP(1, 1) & 255}")

    e.set_msb_bank(0)
    e.raw(f"v_mov_b32 v{V_RTMP(0, 0)}, s{S_BR_ADDR}")
    br = V_S(0, 0)
    for idx, off in enumerate(_BR_LOAD_BLOCKS):
        e.ds_load_b128(br + idx * 4, V_RTMP(0, 0), off)
    e.raw("s_wait_dscnt 0x0")

    k_g0_v = _br_vslot(br, BR_K_TDM_G0)
    k_g1_v = _br_vslot(br, BR_K_TDM_G1)
    v_g0_v = _br_vslot(br, BR_V_TDM_G0)
    v_g1_v = _br_vslot(br, BR_V_TDM_G1)
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{k_g0_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{k_g1_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{k_g1_v + 4 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{v_g0_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{v_g1_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{v_g1_v + 4 + i}")
    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_LO}, v{_br_vslot(br, BR_K_STEP_LO)}")
    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_HI}, v{_br_vslot(br, BR_K_STEP_HI)}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_LO}, v{_br_vslot(br, BR_V_STEP_LO)}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_HI}, v{_br_vslot(br, BR_V_STEP_HI)}")
    e.raw(f"v_readfirstlane_b32 s{S_K_TILE},    v{_br_vslot(br, BR_K_START)}")
    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{_br_vslot(br, BR_NUM_TILES)}")
    e.raw(f"v_readfirstlane_b32 s{S_NUM_LEFT},  v{_br_vslot(br, BR_NUM_LEFT)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP0},      v{_br_vslot(br, BR_NUM_STEADY)}")
    e.raw(f"s_add_co_i32 s{S_STEADY_END}, s{S_NUM_LEFT}, s{S_TMP0}")
    e.raw(f"v_readfirstlane_b32 s{S_SEQLEN_K},  v{_br_vslot(br, BR_SEQLEN_K)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1},      v{_br_vslot(br, BR_Q_ORIGIN)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2},      v{_br_vslot(br, BR_LEFT_MASK_OFF)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP3},      v{_br_vslot(br, BR_RIGHT_MASK_OFF)}")
    e.raw(f"v_readfirstlane_b32 s{S_SCALE},     v{_br_vslot(br, BR_SCALE_LOG2E)}")
    e.raw(f"s_mov_b32 s{S_SCALE_HI}, s{S_SCALE}")
    e.raw(f"s_xor_b32 s{S_NEG_SCALE}, s{S_SCALE}, 0x80000000")
    e.raw(f"v_readfirstlane_b32 s{S_SMEM_BASE}, v{_br_vslot(br, BR_SMEM_BASE)}")
    e.raw(f"v_readfirstlane_b32 s{S_CSYNC_MASK}, v{_br_vslot(br, BR_CSYNC_MASK)}")

    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_min_i32 s{S_STEADY_LIM}, s{S_STEADY_END}, s{S_TMP0}")
    e.raw(f"s_mov_b32 s{S_K_ISSUED}, 1")
    e.raw(f"s_mov_b32 s{S_V_ISSUED}, 1")
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 0")

    e.set_msb_bank(1)
    t0, t1, t2, t3 = (
        V_RTMP(1, 0) & 255,
        V_RTMP(1, 1) & 255,
        V_RTMP(1, 2) & 255,
        V_RTMP(1, 3) & 255,
    )
    e.raw(f"v_and_b32 v{t0}, 15, v{V_LANE & 255}")
    e.raw(f"v_lshlrev_b32 v{t2}, 5, v{V_WAVE_ID & 255}")
    e.raw(f"v_add_nc_u32 v{t2}, v{t2}, v{t0}")
    e.raw(f"v_add_nc_u32 v{V_Q_ROW0 & 255}, s{S_TMP1}, v{t2}")
    e.raw(f"v_add_nc_u32 v{V_Q_ROW1 & 255}, 16, v{V_Q_ROW0 & 255}")
    e.raw(f"v_add_nc_u32 v{t3}, s{S_TMP2}, v{V_Q_ROW0 & 255}")
    e.raw(f"v_max_i32 v{V_K_LO0 & 255}, 0, v{t3}")
    e.raw(f"v_add_nc_u32 v{t3}, s{S_TMP2}, v{V_Q_ROW1 & 255}")
    e.raw(f"v_max_i32 v{V_K_LO1 & 255}, 0, v{t3}")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_SEQLEN_K}, 1")
    e.raw(f"v_add_nc_u32 v{t3}, s{S_TMP3}, v{V_Q_ROW0 & 255}")
    e.raw(f"v_min_i32 v{V_K_HI0 & 255}, s{S_TMP0}, v{t3}")
    e.raw(f"v_add_nc_u32 v{t3}, s{S_TMP3}, v{V_Q_ROW1 & 255}")
    e.raw(f"v_min_i32 v{V_K_HI1 & 255}, s{S_TMP0}, v{t3}")

    e.raw(f"v_mul_lo_u32 v{t3}, v{t0}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{t3}, v{t1}, 4, v{t3}")
    e.raw(f"v_add_nc_u32 v{V_K_ADDR(1, 0) & 255}, s{S_SMEM_BASE}, v{t3}")
    e.raw(f"v_add_nc_u32 v{V_K_ADDR(1, 1) & 255}, {LDS_K[1]}, v{V_K_ADDR(1, 0) & 255}")

    e.raw(f"v_and_b32 v{t3}, 7, v{V_LANE & 255}")
    e.raw(f"v_lshl_add_u32 v{t3}, v{t1}, 3, v{t3}")
    e.raw(f"v_mul_lo_u32 v{t3}, v{t3}, {V_STRIDE_BYTES}")
    e.raw(f"v_bfe_u32 v{t0}, v{V_LANE & 255}, 3, 1")
    e.raw(f"v_lshl_add_u32 v{t3}, v{t0}, 4, v{t3}")
    e.raw(f"v_add_nc_u32 v{t3}, s{S_SMEM_BASE}, v{t3}")
    e.raw(f"v_add_nc_u32 v{V_V_ADDR(1, 0) & 255}, {LDS_V[0]}, v{t3}")
    e.raw(f"v_add_nc_u32 v{V_V_ADDR(1, 1) & 255}, {LDS_V[1]}, v{t3}")

    e.raw(f"v_mul_lo_u32 v{t0}, v{t2}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{t0}, v{t1}, 4, v{t0}")
    e.raw(f"v_add_nc_u32 v{V_RTMP(1, 0) & 255}, s{S_SMEM_BASE}, v{t0}")

    e.v_mov_v(V_K_ADDR(0, 0), V_K_ADDR(1, 0))
    e.v_mov_v(V_K_ADDR(0, 1), V_K_ADDR(1, 1))
    e.v_mov_v(V_V_ADDR(0, 0), V_V_ADDR(1, 0))
    e.v_mov_v(V_V_ADDR(0, 1), V_V_ADDR(1, 1))
    e.v_mov_v(V_RTMP(0, 0), V_RTMP(1, 0))

    for b in (0, 1):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_ozero_body")
        e.label(f".L_ozero_b{b}")
    e.raw("s_branch .L_ozero_done")
    e.label(".L_ozero_body")
    e.msb = [0, 0, 0, 0]
    oz_s = len(e.lines)
    e.raw(f"v_mov_b32 v{V_M_STATE(0) & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_L_STATE(0) & 255}, 0")
    e.raw(f"v_mov_b32 v{V_RSC(0) & 255}, s{S_ONE_F32}")
    e.raw(f"v_mov_b32 v{(V_RSC(0) + 1) & 255}, s{S_ONE_F32}")
    for d in range(8):
        base = V_O(0, d)
        for i in range(8):
            e.v_mov_imm(base + i, "0")
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[oz_s:])
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw("s_cbranch_scc1 .L_ozero_b0")
    e.raw("s_branch .L_ozero_b1")
    e.label(".L_ozero_done")
    e.set_msb_bank(0)

    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, 1")
    e.raw("s_cbranch_scc1 .L_pro_w1_wt")
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_branch .L_pro_wt_done")
    e.label(".L_pro_w1_wt")
    e.raw("s_wait_tensorcnt 0x1")
    e.label(".L_pro_wt_done")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.set_msb_bank(0)
    for kc in range(4):
        dst = V_Q(0, kc)
        e.ds_load_b128(dst, V_RTMP(0, 0), kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(0, 0), kc * 64 + 32)
    e.set_msb_bank(1)
    m1_off = 16 * K_STRIDE_BYTES
    for kc in range(4):
        dst = V_Q(1, kc)
        e.ds_load_b128(dst, V_RTMP(1, 0), m1_off + kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(1, 0), m1_off + kc * 64 + 32)
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    emit_tdm_issue_single(e, True, 0, ".L_prime_k1")

    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_0")

    e.raw(f"s_cmp_gt_i32 s{S_NUM_LEFT}, 0")
    e.raw("s_cbranch_scc1 .L_t0_do_mask")
    e.raw(f"s_cmp_eq_i32 s{S_STEADY_END}, 0")
    e.raw("s_cbranch_scc1 .L_t0_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_rowmax_all")
    e.label(".L_t0_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_shared_mask_rowmax")
    e.label(".L_mask_ret_0")

    emit_softmax_update_state_cold(e, is_first_tile=True)

    # Fast-Path Check: N >= 2 && num_left <= 1 && S_STEADY_LIM >= 1 -> Overlapped QK(1) || Soft(0)[n=2..7]!
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_n_eq_1")
    e.raw(f"s_cmp_le_i32 s{S_NUM_LEFT}, 1")
    e.raw("s_cbranch_scc0 .L_n_ge_2_cold")
    e.raw(f"s_cmp_ge_i32 s{S_STEADY_LIM}, 1")
    e.raw("s_cbranch_scc0 .L_n_ge_2_cold")

    emit_soft0_peel_n01(e)
    emit_wave_wait_tensorcnt(e, 0, 0, ".L_fp_wtk1")
    emit_wave_wait_tensorcnt(e, 1, 0, ".L_fp_wtv0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    emit_cluster_sync_full_if_enabled(e, ".L_fp_csync")
    emit_tdm_issue_single(e, False, 1, ".L_fp_v1")
    emit_tdm_issue_single(e, True, 1, ".L_fp_k2")
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_i32 s{S_K_TILE}, s{S_K_TILE}, 128")

    emit_entry_qk1_overlapped_soft0(e)
    e.raw(f"s_cmp_gt_i32 s{S_STEADY_LIM}, 1")
    e.raw("s_cbranch_scc0 .L_steady_exit")

    # === STEADY 2x-UNROLLED BANK-GROUPED RING LOOP ===
    e.label(".L_steady_u1")
    e.msb = [0, 0, 0, 0]
    emit_steady_step_grouped(e, pl, is_u1=True, lbl=".L_st_u1")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_steady_exit")

    e.label(".L_steady_u0")
    e.msb = [0, 0, 0, 0]
    emit_steady_step_grouped(e, pl, is_u1=False, lbl=".L_st_u0")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc1 .L_steady_u1")

    # === Steady Exit Drain ===
    e.label(".L_steady_exit")
    emit_wsm_set(e, 0)
    e.raw("s_wait_dscnt 0x0")

    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_cmp_eq_i32 s{S_TILE_IDX}, s{S_TMP0}")
    e.raw("s_cbranch_scc0 .L_cold_loop_from_steady")

    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc0 .L_exit_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_rowmax_all")
    e.label(".L_exit_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_shared_mask_rowmax")
    e.label(".L_mask_ret_1")

    emit_softmax_update_state_cold(e, is_first_tile=False)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_TILE_IDX}, 1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TMP0}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_pv_soft")
    e.label(".L_cpvs_ret_0")

    emit_wave_wait_tensorcnt(e, 1, 0, ".L_exit_wtvn")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_FLAG}, 1")
    e.raw("s_branch .L_sub_cold_pv_nosoft")

    # === Cold Paths ===
    e.label(".L_n_eq_1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_0")
    emit_wave_wait_tensorcnt(e, 1, 0, ".L_n1_wtv0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_mov_b32 s{S_SUB_FLAG}, 0")
    e.raw("s_branch .L_sub_cold_pv_nosoft")

    e.label(".L_n_ge_2_cold")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_1")
    emit_wave_wait_tensorcnt(e, 0, 0, ".L_t1_wtk1")
    emit_wave_wait_tensorcnt(e, 1, 0, ".L_t1_wtv0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    emit_cluster_sync_full_if_enabled(e, ".L_t1_csync")
    emit_tdm_issue_single(e, False, 1, ".L_prime_v1")
    emit_tdm_issue_single(e, True, 1, ".L_prime_k2")
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_i32 s{S_K_TILE}, s{S_K_TILE}, 128")
    e.raw("s_branch .L_cold_loop")

    e.label(".L_cold_loop_from_steady")
    e.raw("s_branch .L_cold_have_s")

    e.label(".L_cold_loop")
    e.raw(f"s_add_co_i32 s{S_TMP0}, s{S_TILE_IDX}, 1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TMP0}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_1")

    e.label(".L_cold_have_s")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_cold_do_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_cold_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_rowmax_all")
    e.label(".L_cold_do_mask")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_shared_mask_rowmax")
    e.label(".L_mask_ret_2")

    emit_softmax_update_state_cold(e, is_first_tile=False)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_TILE_IDX}, 1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TMP0}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_pv_soft")
    e.label(".L_cpvs_ret_1")

    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_cmp_eq_i32 s{S_TILE_IDX}, s{S_TMP0}")
    e.raw("s_cbranch_scc0 .L_cold_next_tile")
    emit_wave_wait_tensorcnt(e, 1, 0, ".L_cold_wtvn")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_FLAG}, 1")
    e.raw("s_branch .L_sub_cold_pv_nosoft")

    e.label(".L_cold_next_tile")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_o_rescale_all")
    e.label(".L_orsc_ret_0")
    emit_wave_wait_tensorcnt(e, 0, 0, ".L_cold_wtk")
    emit_wave_wait_tensorcnt(e, 1, 0, ".L_cold_wtv")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    emit_cluster_sync_full_if_enabled(e, ".L_cold_csync")
    e.raw(f"s_add_co_i32 s{S_TMP5}, s{S_TILE_IDX}, 1")
    e.raw(f"s_and_b32 s{S_TMP5}, s{S_TMP5}, 1")
    emit_tdm_issue_single_dyn(e, True, S_TMP5, ".L_cold_kref")
    e.raw(f"s_sub_co_i32 s{S_TMP5}, s{S_TILE_IDX}, 1")
    e.raw(f"s_and_b32 s{S_TMP5}, s{S_TMP5}, 1")
    emit_tdm_issue_single_dyn(e, False, S_TMP5, ".L_cold_vref")
    e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_i32 s{S_K_TILE}, s{S_K_TILE}, 128")
    e.raw("s_branch .L_cold_loop")

    # === Final PV No-Softmax -> Epilogue ===
    e.label(".L_sub_cold_pv_nosoft")
    emit_cold_pv_nosoft_grouped_dyn(e, ".L_cpv_ns")

    e.label(".L_epilogue_norm")
    # Bank 1 first: O(1, 0..2) already cvt'd, O(1, 3) already normalized, O(1, 4..7) finished at st=7 i=0..3!
    e.set_msb_bank(1)
    for j in range(4):
        e.v_cvt_pk_bf16(V_S(1, 3) + j, V_O(1, 3) + 2 * j, V_O(1, 3) + 2 * j + 1)
    for d in range(4, 8):
        ob = V_O(1, d)
        for p in range(0, 8, 2):
            e.v_pk_mul(ob + p, ob + p, V_RSC(1))
    for d in range(4, 8):
        ob = V_O(1, d)
        sp = V_S(1, d)
        for j in range(4):
            e.v_cvt_pk_bf16(sp + j, ob + 2 * j, ob + 2 * j + 1)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for d in range(8):
        e.ds_store_b128(V_RTMP(1, 0), V_S(1, d), d * 32)
    e.ds_store_b32(V_RTMP(1, 2), V_M_STATE(1), BR_ML_M1_OFF)
    e.ds_store_b32(V_RTMP(1, 2), V_L_STATE(1), BR_ML_L1_OFF)

    # Bank 0: O(0, 0..3) already normalized at st=7 i=4..7; cvt(0..3) hides O(0, 4..7) WMMA drain!
    e.set_msb_bank(0)
    for d in range(4):
        ob = V_O(0, d)
        sp = V_S(0, d)
        for j in range(4):
            e.v_cvt_pk_bf16(sp + j, ob + 2 * j, ob + 2 * j + 1)
    for d in range(4, 8):
        ob = V_O(0, d)
        for p in range(0, 8, 2):
            e.v_pk_mul(ob + p, ob + p, V_RSC(0))
    for d in range(4, 8):
        ob = V_O(0, d)
        sp = V_S(0, d)
        for j in range(4):
            e.v_cvt_pk_bf16(sp + j, ob + 2 * j, ob + 2 * j + 1)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for d in range(8):
        e.ds_store_b128(V_RTMP(0, 0), V_S(0, d), d * 32)
    e.ds_store_b32(V_RTMP(0, 2), V_M_STATE(0), BR_ML_M0_OFF)
    e.ds_store_b32(V_RTMP(0, 2), V_L_STATE(0), BR_ML_L0_OFF)

    emit_wsm_set(e, 0)
    # Wave 0 preloads O TDM descriptor (12 dwords at LDS_BRIDGE + BR_O_TDM_G0) overlapped with O ds_store drain!
    # Use V_RTMP(0, 1) (not V_RTMP(0, 0)) so we never overwrite the in-flight O ds_store address VGPR
    # before s_wait_dscnt 0x0 drains pending DS reads.
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, 0")
    e.raw("s_cbranch_scc0 .L_epi_otdm_skip_ld")
    e.set_msb_bank(0)
    e.raw(f"v_mov_b32 v{V_RTMP(0, 1)}, s{S_BR_ADDR}")
    ot = V_P(0, 0)
    e.ds_load_b128(ot + 0, V_RTMP(0, 1), BR_O_TDM_G0 + 0)
    e.ds_load_b128(ot + 4, V_RTMP(0, 1), BR_O_TDM_G1 + 0)
    e.ds_load_b128(ot + 8, V_RTMP(0, 1), BR_O_TDM_G1 + 16)
    e.label(".L_epi_otdm_skip_ld")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, 0")
    e.raw("s_cbranch_scc0 .L_epi_otdm_skip_rfl")
    e.set_msb_bank(0)
    ot = V_P(0, 0)
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{ot + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{ot + 4 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{ot + 8 + i}")
    e.label(".L_epi_otdm_skip_rfl")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID}, 0")
    e.raw("s_cbranch_scc0 .L_asm_exit")
    # Flush queued LDSI stores from all waves in the WG before TXA tensor_store_from_lds (arch.hpp lds_flush).
    # Target the dedicated non-TDM bridge scratch dword (LDS_BRIDGE + BR_FLUSH_SCRATCH) so ds_or_b32
    # never touches any TDM load/store buffer.
    e.set_msb_bank(0)
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_BR_ADDR}, {BR_FLUSH_SCRATCH}")
    e.raw(f"v_mov_b32 v{V_RTMP(0, 0)}, s{S_TMP0}")
    e.raw(f"v_mov_b32 v{V_RTMP(0, 1)}, 0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw(f"s_mov_b32 s{S_TMP0}, exec_lo")
    e.raw("s_mov_b32 exec_lo, 0x3f")
    e.raw(f"ds_or_b32 v{V_RTMP(0, 0)}, v{V_RTMP(0, 1)}")
    e.raw(f"s_mov_b32 exec_lo, s{S_TMP0}")
    e.raw("s_wait_dscnt 0x0")
    e.raw(
        f"tensor_store_from_lds s[{S_K_G0}:{S_K_G0 + 3}], s[{S_K_G1}:{S_K_G1 + 7}] th:TH_STORE_NT"
    )
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_branch .L_asm_exit")

    # === Out-of-Line Shared Subroutines ===
    e.label(".L_sub_o_rescale_all")
    for b in (0, 1):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_orsc_body")
        e.label(f".L_orsc_b{b}")
    e.raw("s_branch .L_orsc_ret_0")
    e.label(".L_orsc_body")
    e.msb = [0, 0, 0, 0]
    or_s = len(e.lines)
    rsc0 = V_RSC(0)
    for d in range(8):
        base = V_O(0, d)
        for p in range(0, 8, 2):
            e.v_pk_mul(base + p, base + p, rsc0)
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[or_s:])
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw("s_cbranch_scc1 .L_orsc_b0")
    e.raw("s_branch .L_orsc_b1")

    e.label(".L_shared_mask_rowmax")
    emit_apply_mask_and_rowmax(e)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_mask_ret_0")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
    e.raw("s_cbranch_scc1 .L_mask_ret_1")
    e.raw("s_branch .L_mask_ret_2")

    e.label(".L_sub_softmax_exp_pack")
    emit_softmax_exp_pack_standalone(e)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_sxp_ret_0")
    e.raw("s_branch .L_sxp_ret_1")

    e.label(".L_sub_cold_qk")
    emit_cold_qk_grouped_dyn(e, ".L_cqk")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cqk_ret_0")
    e.raw("s_branch .L_cqk_ret_1")

    e.label(".L_sub_cold_pv_soft")
    emit_cold_pv_with_softmax_grouped_dyn(e, ".L_cpvs")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cpvs_ret_0")
    e.raw("s_branch .L_cpvs_ret_1")

    e.label(".L_asm_exit")
    e.reset_msb(0x00)
    # Unique exit sentinel surviving into llvm-objdump disassembly for check_qr_tdm_sched_resources.cmake
    # so post-ASM high-VGPR leak scanning never slides onto a compiler-emitted s_set_vgpr_msb 0.
    e.raw("s_mov_b32 s82, 0x7654321f")
    return "\n".join(e.lines)


def _audit_steady(asm_body: str, quiet: bool = False) -> None:
    lines = asm_body.splitlines()
    u1_i = next(i for i, ln in enumerate(lines) if ln.strip() == ".L_steady_u1:")
    u0_i = next(i for i, ln in enumerate(lines) if ln.strip() == ".L_steady_u0:")
    u1 = [
        ln.strip()
        for ln in lines[u1_i:u0_i]
        if ln.strip()
        and not ln.strip().startswith("//")
        and not ln.strip().endswith(":")
    ]
    n_wmma = sum(1 for ln in u1 if ln.startswith("v_wmma_"))
    n_msb = sum(1 for ln in u1 if ln.startswith("s_set_vgpr_msb"))
    n_ds = sum(1 for ln in u1 if ln.startswith("ds_load"))
    n_exp = sum(1 for ln in u1 if ln.startswith("v_exp_f32"))
    n_wds = sum(1 for ln in u1 if ln.startswith("s_wait_dscnt"))
    n_walu = sum(1 for ln in u1 if ln.startswith("s_wait_alu"))
    slots, cur = [], []
    for ln in u1:
        if ln.startswith("v_wmma_"):
            if cur:
                slots.append(cur)
            cur = [ln]
        elif cur:
            cur.append(ln)
    if cur:
        slots.append(cur)
    vs = [
        sum(1 for x in s if x.startswith("v_") and not x.startswith("v_wmma_"))
        for s in slots
    ]
    es = [sum(1 for x in s if x.startswith("v_exp_f32")) for s in slots]
    wmma_to_exp = exp_to_exp = 0
    prev_v = ""
    for ln in u1:
        if ln.startswith("s_") or ln.startswith("tensor_"):
            continue
        if ln.startswith("v_exp_f32"):
            if prev_v.startswith("v_wmma_"):
                wmma_to_exp += 1
            if prev_v.startswith("v_exp_f32"):
                exp_to_exp += 1
        if ln.startswith("v_") or ln.startswith("ds_"):
            prev_v = ln
    if not quiet:
        print(
            f"M128xN128 occ=2 (4ds2) Steady u1 audit: total={len(u1)} inst ({len(u1) / n_wmma:.2f}/WMMA) | "
            f"wmma={n_wmma} msb={n_msb} ({n_msb / n_wmma:.2f}/WMMA) w_ds={n_wds} ds={n_ds} "
            f"exp={n_exp} w_alu={n_walu}"
        )
        print(
            f"  valu/slot hist ({len(slots)} slots): { {k: vs.count(k) for k in sorted(set(vs))} }"
        )
        print(
            f"  exp/slot  hist ({len(slots)} slots): { {k: es.count(k) for k in sorted(set(es))} }"
        )
        print(f"  EXP ordering audit: wmma->exp={wmma_to_exp}, exp->exp={exp_to_exp}")
    assert n_wmma == 128
    assert n_wds == 32, f"Expected 32 s_wait_dscnt, got {n_wds}"
    assert n_walu == 0
    assert wmma_to_exp == 0 and exp_to_exp == 0


def render_header(quiet: bool = False) -> str:
    asm_body = build_mainloop_asm()
    for variant_tag, drop_tag in (("hc4", "NOCSYNC"), ("hc1", "CSYNC")):
        variant_asm = _strip_asm_variant(asm_body, drop_tag)
        variant_name = f"M128xN128[{variant_tag}]"
        _audit_steady(variant_asm, quiet=quiet)
        _audit_wsm2_hazards(variant_asm, quiet=quiet, name=variant_name)
        _audit_lds_flush_safety(
            variant_asm,
            smem_base_sreg=S_SMEM_BASE,
            br_base_sreg=S_BR_ADDR,
            lds_bridge=LDS_BRIDGE,
            bridge_size=LDS_TOTAL - LDS_BRIDGE,
            tdm_ranges=(
                ("LDS_K[0]", LDS_K0, LDS_K1),
                ("LDS_K[1]", LDS_K1, LDS_V0),
                ("LDS_V[0]", LDS_V0, LDS_V1),
                ("LDS_V[1]", LDS_V1, LDS_BRIDGE),
            ),
            name=variant_name,
        )
    asm_body = _uniquify_asm_labels(asm_body)
    macro_lines = _format_macro_body(asm_body, allow_nocsync=False)
    vgpr_clob = [f'"v{i}"' for i in range(12, 256)]
    sgpr_clob = [f'"s{i}"' for i in ALL_CLOBBERED_SGPRS]
    all_clob = vgpr_clob + sgpr_clob + ['"vcc"', '"scc"', '"memory"']
    rows = [
        "            " + ", ".join(all_clob[i : i + 12])
        for i in range(0, len(all_clob), 12)
    ]
    clobber_str = ",\n".join(rows)
    return f"""// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// AUTO-GENERATED by gen_qr_tdm_m128n128_asm.py -- DO NOT HAND-EDIT
//
// WAVE_SCHED_MODE=2 hazard contract (full-CFG fixpoint audit at generation time; tracks mode-0
// producers into WSM=2, uses concurrent-issue lower bound age = max(wmma_cycles, other_cycles)
// with WMMA=8c, TRANS=4c, VALU/DS=1c, models depctr_va_vdst/depctr_vm_vsrc/scalar-wait
// and FIFO s_wait_dscnt N granularity, and fails closed on unruled RAW/RAW_ACC/WAR/WAW kinds):
{format_wsm2_hazard_contract()}

#pragma once

#include "ck_tile/core/config.hpp"

#include <cstdint>

namespace ck_tile {{
namespace detail {{
namespace qr_tdm_m128n128_asm {{

inline constexpr std::uint32_t kKStrideElems    = {K_STRIDE_BYTES // 2}u;
inline constexpr std::uint32_t kKStrideBytes    = {K_STRIDE_BYTES}u;
inline constexpr std::uint32_t kVStrideBytes    = {V_STRIDE_BYTES}u;
inline constexpr std::uint32_t kKPadInterval    = {int(256).bit_length() - 1 - 3}u;
inline constexpr std::uint32_t kKPadAmount      = {(K_STRIDE_BYTES - 256) // 4 - 1}u;
inline constexpr std::uint32_t kVPadInterval    = {int(256).bit_length() - 1 - 3}u;
inline constexpr std::uint32_t kVPadAmount      = {(V_STRIDE_BYTES - 256) // 4 - 1}u;
inline constexpr std::uint32_t kKSlotBytes      = {LDS_K1 - LDS_K0}u;
inline constexpr std::uint32_t kVSlotBytes      = {LDS_V1 - LDS_V0}u;
inline constexpr std::uint32_t kLdsK0           = {LDS_K0}u;
inline constexpr std::uint32_t kLdsK1           = {LDS_K1}u;
inline constexpr std::uint32_t kLdsV0           = {LDS_V0}u;
inline constexpr std::uint32_t kLdsV1           = {LDS_V1}u;
inline constexpr std::uint32_t kLdsBridge       = {LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsBridgeBytes  = {LDS_TOTAL - LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsTotalBytes   = {LDS_TOTAL}u;
inline constexpr std::uint32_t kBrKTdmG0        = {BR_K_TDM_G0}u;
inline constexpr std::uint32_t kBrKTdmG1        = {BR_K_TDM_G1}u;
inline constexpr std::uint32_t kBrVTdmG0        = {BR_V_TDM_G0}u;
inline constexpr std::uint32_t kBrVTdmG1        = {BR_V_TDM_G1}u;
inline constexpr std::uint32_t kBrKStepLo       = {BR_K_STEP_LO}u;
inline constexpr std::uint32_t kBrKStepHi       = {BR_K_STEP_HI}u;
inline constexpr std::uint32_t kBrVStepLo       = {BR_V_STEP_LO}u;
inline constexpr std::uint32_t kBrVStepHi       = {BR_V_STEP_HI}u;
inline constexpr std::uint32_t kBrKStart        = {BR_K_START}u;
inline constexpr std::uint32_t kBrNumTiles      = {BR_NUM_TILES}u;
inline constexpr std::uint32_t kBrNumLeft       = {BR_NUM_LEFT}u;
inline constexpr std::uint32_t kBrNumSteady     = {BR_NUM_STEADY}u;
inline constexpr std::uint32_t kBrSeqlenK       = {BR_SEQLEN_K}u;
inline constexpr std::uint32_t kBrQOrigin       = {BR_Q_ORIGIN}u;
inline constexpr std::uint32_t kBrLeftMaskOff   = {BR_LEFT_MASK_OFF}u;
inline constexpr std::uint32_t kBrRightMaskOff  = {BR_RIGHT_MASK_OFF}u;
inline constexpr std::uint32_t kBrScaleLog2e    = {BR_SCALE_LOG2E}u;
inline constexpr std::uint32_t kBrSmemBase      = {BR_SMEM_BASE}u;
inline constexpr std::uint32_t kBrCsyncMask     = {BR_CSYNC_MASK}u;
inline constexpr std::uint32_t kBrFlushScratch  = {BR_FLUSH_SCRATCH}u;
inline constexpr std::uint32_t kBridgeOTdm      = {BR_O_TDM_G0}u;
inline constexpr std::uint32_t kBridgeMlOut     = {BR_ML_OUT}u;
inline constexpr std::uint32_t kBridgeMlLOffset = {BR_ML_L0_OFF}u;

// DO NOT EDIT THIS INLINE-ASM BODY BY HAND: regenerate via gen_qr_tdm_m128n128_asm.py
// (verified in CI by --check in test_fmha_fwd_codegen.py).
// clang-format off
#define CK_TILE_QR_TDM_M128N128_CSYNC_ON(...) __VA_ARGS__
#define CK_TILE_QR_TDM_M128N128_CSYNC_OFF(...) ""
#define CK_TILE_QR_TDM_M128N128_ASM_BODY(WMMA_OP, CVT_OP, CSYNC) \\
{chr(10).join(macro_lines)}
// clang-format on

// DO NOT HAND-EDIT THE INLINE-ASM BELOW: generated by gen_qr_tdm_m128n128_asm.py.
// Caller contract: LLVM inline-ASM rejects register names >= v256, so the clobber list stops at
// v255 even though the body overwrites Bank 1 (v256..v511) via s_set_vgpr_msb. Callers MUST call
// reserve_512_vgprs_cold() on a cold exit path, pin live post-ASM VGPRs (e.g. tid) in Bank 0
// (v0..v255), and enforce zero compiler high-VGPR leaks via check_qr_tdm_sched_resources.cmake.
template <bool IsFp16, bool HasClusterSync>
CK_TILE_DEVICE void run_m128n128_asm_mainloop([[maybe_unused]] std::uint32_t bridge_lds_addr,
                                              [[maybe_unused]] std::uint32_t tid)
{{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif
    // clang-format off
    if constexpr(!IsFp16 && HasClusterSync)
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N128_ASM_BODY("v_wmma_f32_16x16x32_bf16",
                                             "v_cvt_pk_bf16_f32",
                                             CK_TILE_QR_TDM_M128N128_CSYNC_ON)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else if constexpr(IsFp16 && HasClusterSync)
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N128_ASM_BODY("v_wmma_f32_16x16x32_f16",
                                             "v_cvt_pk_f16_f32",
                                             CK_TILE_QR_TDM_M128N128_CSYNC_ON)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else if constexpr(!IsFp16 && !HasClusterSync)
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N128_ASM_BODY("v_wmma_f32_16x16x32_bf16",
                                             "v_cvt_pk_bf16_f32",
                                             CK_TILE_QR_TDM_M128N128_CSYNC_OFF)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N128_ASM_BODY("v_wmma_f32_16x16x32_f16",
                                             "v_cvt_pk_f16_f32",
                                             CK_TILE_QR_TDM_M128N128_CSYNC_OFF)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    // clang-format on
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#elif defined(__HIP_DEVICE_COMPILE__)
    static_assert(IsFp16 && !IsFp16,
                  "run_m128n128_asm_mainloop requires a gfx1250 or gfx1250-strict device target");
#endif
}}

#undef CK_TILE_QR_TDM_M128N128_ASM_BODY
#undef CK_TILE_QR_TDM_M128N128_CSYNC_OFF
#undef CK_TILE_QR_TDM_M128N128_CSYNC_ON

using f32x4_t = float __attribute__((ext_vector_type(4)));

// Cold pure-C++ block placed after the hot s_endpgm path to force ELF .vgpr_count in [508, 512]
// (occ=2, Banks 0..1 required for manual s_set_vgpr_msb inside run_m128n128_asm_mainloop).
// Zero scratch spills and zero compiler high-VGPR leaks outside ASM are verified by
// check_qr_tdm_sched_resources.cmake.
CK_TILE_DEVICE void
reserve_512_vgprs_cold(float* sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    if(__builtin_expect(cold_flag == 0xFFFFFFFFu, 0))
    {{
        // Unique cold-entry marker surviving into disassembly so check_qr_tdm_sched_resources.cmake
        // stops hot post-ASM leak scanning here even if LLVM tail-merges the hot s_endpgm earlier.
        // Pin tid through the marker so LLVM does not hoist cold-block address prep before it.
        asm volatile("s_mov_b32 s82, 0x7654322e" : "+v"(tid)::"s82", "memory");
        // 125 * 4 + 3 = 503 live float VGPRs plus address/accumulator regs land ELF .vgpr_count in
        // [508, 512] across ROCm 10.1-10.3 (occ=2 without crossing the 512-VGPR spill cliff).
        constexpr int NV  = 125;
        const f32x4_t* p4 = reinterpret_cast<const f32x4_t*>(sink_ptr + tid * 4u);
        f32x4_t r[NV];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {{
            r[i] = p4[i * 128];
        }}
        const float r_extra0 = sink_ptr[tid + NV * 512u];
        const float r_extra1 = sink_ptr[tid + NV * 512u + 128u];
        const float r_extra2 = sink_ptr[tid + NV * 512u + 256u];
        f32x4_t acc          = r[0];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {{
            acc += r[i] * r[NV - 1 - i];
        }}
        sink_ptr[tid] = acc[0] + acc[1] + acc[2] + acc[3] + r_extra0 * r_extra1 + r_extra2;
    }}
#else
    (void)sink_ptr;
    (void)tid;
    (void)cold_flag;
#endif
}}

}} // namespace qr_tdm_m128n128_asm
}} // namespace detail
}} // namespace ck_tile
"""


def generate_header(
    out_path: Path,
    check: bool = False,
    quiet: bool = False,
) -> int:
    header = render_header(quiet=quiet)
    if check:
        if not out_path.exists() or out_path.read_text() != header:
            print(
                f"OUT-OF-DATE: {out_path} does not match gen_qr_tdm_m128n128_asm.py",
                file=sys.stderr,
            )
            return 1
        if not quiet:
            print(f"UP-TO-DATE: {out_path}")
        return 0
    out_path.write_text(header)
    if not quiet:
        print(f"Generated {out_path} ({len(header.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-o",
        "--output",
        default=str(
            Path(__file__).with_name(
                "block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n128_asm.hpp"
            )
        ),
    )
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    sys.exit(
        generate_header(
            Path(args.output),
            check=args.check,
            quiet=args.quiet,
        )
    )
