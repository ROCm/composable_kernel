#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Deterministic Python inline-ASM generator for gfx1250 qr_tdm_asm FMHA Forward:
  M=128, N=256, D=128, BF16/FP16, 4 waves/WG (occ=1, 1024 VGPRs, 323,584 B LDS),
  Exact Online Softmax (1x per N=256), hc4 TDM Multicast & hc1 unclustered variants.

Architecture summary:
  1. Co-Located 4-Quadrant VGPR Banks (`b = m*2 + h`, `0..3`) + Single `P[128]`:
     - Every non-WMMA op (`ds_load`, `v_pk_fma_scale`, `v_exp`, `v_pk_add`,
       `v_cvt_pk_{bf16,f16}`, `v_max3_num`, `v_pk_mul`) operates strictly inside ONE
       Bank `b` (`s_set_vgpr_msb = b * 0x55`: `0x00 / 0x55 / 0xAA / 0xFF`).
     - 2-stage intra-wave software pipeline (`10/6` Softmax split):
         * `10/6` Softmax split (`10` n-tiles in PV, `6` n-tiles in QK).
         * `W0..W7`: `2` `ds_load` + `exp` + light VALU (`cvt`/`max3`), interleaved
           in `wmma -> ds0 -> va0 -> exp0 -> ds1 -> ...` order.
         * `W8..W15`: `0` `ds_load` + heavy `v_pk_*` (`fma`/`add`/`mul`) + `exp`.
     - Bank usage: B0=240, B1=230, B2=240, B3=230 (total 940/1024, v0..15 free; asserted below).
  2. Non-Steady Edge Bloat Elimination:
     - `S_STEADY_LIM = S_NUM_TILES - 1` on aligned Dense & Causal (guarded per-wave
       `S_MY_TDM_LIM`, fast `.L_steady_exit_final`, and dedicated `.L_sub_cold_pv_nosoft`).
     - Compact branchless unsigned-range mask in `.L_shared_mask_rowmax` and hot-before-cold
       layout so Dense + Causal + Epilogue stay contiguous in L1 I-cache (no `s_prefetch_inst`,
       which was measured to regress latency).
     - Scalar `S_K_TILE_LO/HI` tracking (no vector column increment in steady loop).
  3. WSM=2 Hazard Audit Scope:
     - Runs the shared full-CFG fixpoint WSM=2 hazard audit (`_audit_wsm2_hazards` from
       `qr_tdm_asm_common.py`) unconditionally at generation time across all WSM=2
       regions (tracking mode-0 producers, concurrent-issue lower bound, wait granularity,
       and RAW/RAW_ACC/WAR/WAW hazards).
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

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
    _strip_asm_variant,
    _uniquify_asm_labels,
    format_wsm2_hazard_contract,
)

# ---------------------------------------------------------------------------
# Physical LDS layout (bytes) -- unchanged from CK-Tile padded ring
# ---------------------------------------------------------------------------
K_STRIDE_ELEMS = 136
K_STRIDE_BYTES = K_STRIDE_ELEMS * 2  # 272 B
K_HALF_BYTES = 128 * K_STRIDE_BYTES  # 34,816 B

V_STRIDE_ELEMS = 144
V_STRIDE_BYTES = V_STRIDE_ELEMS * 2  # 288 B
V_HALF_BYTES = 128 * V_STRIDE_BYTES  # 36,864 B

LDS_K = [0, K_HALF_BYTES, 2 * K_HALF_BYTES, 3 * K_HALF_BYTES]  # 0, 34816, 69632, 104448
LDS_V_BASE = 4 * K_HALF_BYTES  # 139,264
LDS_V = [
    LDS_V_BASE + i * V_HALF_BYTES for i in range(4)
]  # 139264, 176128, 212992, 249856
LDS_BRIDGE = LDS_V_BASE + 4 * V_HALF_BYTES  # 286,720
LDS_Q = LDS_BRIDGE + 2048  # 288,768 (34,816 B disjoint Q/O staging)
LDS_TOTAL = LDS_Q + K_HALF_BYTES  # 323,584 <= 327,680 (320 KiB, 5x64 KiB)

# Bridge scalar parameter offsets (bytes from LDS_BRIDGE)
BR_K_G0 = 0
BR_K_G1 = 16
BR_V_G0 = 64
BR_V_G1 = 80
BR_K_STEP_LO = 128
BR_K_STEP_HI = 132
BR_V_STEP_LO = 136
BR_V_STEP_HI = 140
BR_K_START = 144
BR_NUM_TILES = 148
BR_NUM_LEFT_MASK = 152
BR_NUM_STEADY = 156
BR_SEQLEN_K = 160
BR_Q_ORIGIN = 164
BR_LEFT_MASK_OFF = 168
BR_RIGHT_MASK_OFF = 172
BR_SCALE_LOG2E = 176
BR_SMEM_BASE = 180
BR_CSYNC_MASK = 184
# Bytes 188..191: dedicated non-TDM scratch dword for ds_or_b32 LDS write-queue flush
# (disjoint from LDS_K/V/Q so it never overlaps Pass 1 K(0) TDM load; also keeps BR_Q_G0 16B-aligned).
BR_FLUSH_SCRATCH = 188
BR_Q_G0 = 192
assert BR_CSYNC_MASK + 4 <= BR_FLUSH_SCRATCH and BR_FLUSH_SCRATCH + 4 <= BR_Q_G0
BR_Q_G1 = 208
BR_ML_OUT = 256
BR_ML_M0_OFF = 0
BR_ML_M1_OFF = 64
BR_ML_L0_OFF = 512
BR_ML_L1_OFF = 576
BR_PASS1_OFFSET = 1280
BR_P0_O_TDM = 1536
BR_DQ_META = 1600
BR_DQ_META_LSE_LO = 0
BR_DQ_META_LSE_HI = 4
BR_DQ_META_VALID_Q = 8
BR_DQ_META_SCALE_NAT = 12
BR_DQ_META_HAS_PASS1 = 16
BR_P1_O_TDM = 1664
BR_STEADY_RESTORE_K = (
    1728  # 48 B scratch inside 2 KiB LDS_BRIDGE (free in Pass 0 & Pass 1)
)
BR_STEADY_RESTORE_V = (
    1792  # 48 B scratch inside 2 KiB LDS_BRIDGE (free in Pass 0 & Pass 1)
)
assert BR_P1_O_TDM + 48 <= BR_STEADY_RESTORE_K
assert BR_STEADY_RESTORE_K + 48 <= BR_STEADY_RESTORE_V
assert BR_STEADY_RESTORE_V + 48 <= (LDS_Q - LDS_BRIDGE)

assert (
    BR_K_G0,
    BR_K_G1,
    BR_K_G1 + 16,
    BR_V_G0,
    BR_V_G1,
    BR_V_G1 + 16,
    BR_K_STEP_LO & ~15,
    BR_K_START & ~15,
    BR_SEQLEN_K & ~15,
    BR_SCALE_LOG2E & ~15,
) == _BR_LOAD_BLOCKS


# ---------------------------------------------------------------------------
# Co-Located 4-Quadrant VGPR Allocation v3.5 (Banks 0..3, physical 0..1023)
# Zero-Collision gfx1250 `%8` Parity Law:
#   - PV WMMA(dst=O, src0=VBUF, src1=P, src2=O): (0, 4, 0) on ALL 128 WMMAs!
#   - QK WMMA(dst=S, src0=KBUF, src1=Q, src2=S): (0, 0, 4) on ALL 128 WMMAs!
#   Quadrant b = m * 2 + h:
#     Bank 0 (0..255):    m=0, h=0 (v0..v15 reserved for C++!)
#     Bank 1 (256..511):  m=0, h=1
#     Bank 2 (512..767):  m=1, h=0 (cold mask regs in local 0..15)
#     Bank 3 (768..1023): m=1, h=1
# ---------------------------------------------------------------------------


def _bank_base(b: int) -> int:
    assert 0 <= b <= 3
    return b * 256


def V_V_ADDR_B(b: int, idx: int) -> int:
    """V0..V3 LDS byte address inside Bank b (local 16..19 in ALL 4 banks)."""
    assert 0 <= b <= 3 and 0 <= idx < 4
    return _bank_base(b) + 16 + idx


def V_K_ADDR_B(b: int, idx: int) -> int:
    """K0..K3 LDS byte address inside Bank b (local 20..23 in ALL 4 banks)."""
    assert 0 <= b <= 3 and 0 <= idx < 4
    return _bank_base(b) + 20 + idx


def V_MSCL_B(b: int) -> int:
    """2-aligned [-m_new*scale_log2e, same] in Bank b (local 24..25 in ALL 4 banks)."""
    return _bank_base(b) + 24


def V_RSC_B(b: int) -> int:
    """2-aligned [rescale, rescale] in Bank b (local 26..27 in ALL 4 banks)."""
    return _bank_base(b) + 26


def V_LSUM_A(b: int) -> int:
    """2-aligned partial RowSum accumulator A in Bank b (local 28..29 in ALL 4 banks)."""
    return _bank_base(b) + 28


def V_LSUM_B(b: int) -> int:
    """2-aligned partial RowSum accumulator B in Bank b (local 30..31 in ALL 4 banks)."""
    return _bank_base(b) + 30


def V_RM_B(b: int) -> int:
    """RowMax accumulator in Bank b (local 32 in ALL 4 banks)."""
    return _bank_base(b) + 32


def V_RTMP(b: int, i: int) -> int:
    """5 per-bank scratch VGPRs (local 33..35 for i=0..2, 134..135 for i=3..4 in ALL 4 banks)."""
    assert 0 <= i < 5
    if i < 3:
        return _bank_base(b) + 33 + i
    return _bank_base(b) + 134 + (i - 3)


def V_S(m: int, n: int) -> int:
    """S[m][n] (8 VGPRs, local 36..99, %8 == 4 in ALL 4 banks!) in Bank b = m*2 + (n//8)."""
    assert 0 <= m <= 1 and 0 <= n < 16
    h = n // 8
    b = m * 2 + h
    r = _bank_base(b) + 36 + (n % 8) * 8
    assert (r % 8) == 4
    return r


def V_P(m: int, pk: int) -> int:
    """Single P[m][pk] (8 VGPRs, local 100..131, %8 == 4 in ALL 4 banks!) in Bank b = m*2 + (pk//4)."""
    assert 0 <= m <= 1 and 0 <= pk < 8
    h = pk // 4
    b = m * 2 + h
    r = _bank_base(b) + 100 + (pk % 4) * 8
    assert (r % 8) == 4
    return r


def V_O(m: int, d: int) -> int:
    """O_acc[m][d] (8 VGPRs, local 136..167, %8 == 0 in ALL 4 banks!) in Bank b = m*2 + (d//4)."""
    assert 0 <= m <= 1 and 0 <= d < 8
    h = d // 4
    b = m * 2 + h
    r = _bank_base(b) + 136 + (d % 4) * 8
    assert (r % 8) == 0
    return r


def V_VBUF(buf: int, d: int) -> int:
    """V_buf[buf][d] (8 VGPRs, local 168..199, %8 == 0 in ALL 4 banks!) in Bank b = buf*2 + (d//4)."""
    assert 0 <= buf <= 1 and 0 <= d < 8
    h = d // 4
    b = buf * 2 + h
    r = _bank_base(b) + 168 + (d % 4) * 8
    assert (r % 8) == 0
    return r


def V_KBUF(buf: int, sub: int, kc: int) -> int:
    """K_buf[buf][sub][kc] (8 VGPRs, local 216..247, %8 == 0 in ALL 4 banks!) split by kc//2."""
    assert 0 <= buf <= 1 and 0 <= sub <= 1 and 0 <= kc < 4
    kh = kc // 2
    b = buf * 2 + kh
    idx = (kc & 1) * 2 + sub
    r = _bank_base(b) + 216 + idx * 8
    assert (r % 8) == 0
    return r


def V_Q(m: int, kc: int) -> int:
    """Q_reg[m][kc] (8 VGPRs, local 200..215, %8 == 0 in ALL 4 banks!) split: kc=0,1 in B(m*2), kc=2,3 in B(m*2+1)."""
    assert 0 <= m <= 1 and 0 <= kc < 4
    b = m * 2 + (kc // 2)
    r = _bank_base(b) + 200 + (kc & 1) * 8
    assert (r % 8) == 0
    return r


# Bank 0 global state (M0/L0 in 132..133 alignment slot; TMP0..5/LANE/WID in 248..255; v0..v15 untouched for C++)
V_M0 = 132
V_L0 = 133
V_TMP0 = 248
V_TMP1 = 249
V_TMP2 = 250
V_TMP3 = 251
V_TMP4 = 252
V_TMP5 = 253
V_LANE = 254
V_WAVE_ID = 255

# Bank 2 state & cold mask bounds (local 2..11, physical 514..523)
V_K_LO0 = 512 + 2
V_K_LO1 = 512 + 3
V_K_HI0 = 512 + 4
V_K_HI1 = 512 + 5
V_HALF_BIT = 512 + 6  # (lane >> 4) * 8 (0 or 8) for fast masked k_col computation
V_M1 = 512 + 7  # co-located m=1 running max in Bank 2
V_L1 = 512 + 8  # co-located m=1 running rowsum in Bank 2
V_B2_TMP0 = 512 + 9
V_B2_TMP1 = 512 + 10
V_B2_TMP2 = 512 + 11


# Sanity check no register overlaps across all 4 banks
def _verify_vgpr_layout() -> None:
    used: dict[int, str] = {}

    def claim(base: int, count: int, name: str) -> None:
        b0 = base >> 8
        for r in range(base, base + count):
            assert (r >> 8) == b0, f"{name} crosses bank boundary at {r}"
            assert not (0 <= r < 16), f"{name} touches reserved C++ reg v{r}"
            assert r not in used, f"VGPR v{r} conflict: {used[r]} vs {name}"
            used[r] = name

    for b in range(4):
        for i in range(4):
            claim(V_K_ADDR_B(b, i), 1, f"K_ADDR_B{b}[{i}]")
        for i in range(4):
            claim(V_V_ADDR_B(b, i), 1, f"V_ADDR_B{b}[{i}]")
        claim(V_MSCL_B(b), 2, f"MSCL_B{b}")
        claim(V_RSC_B(b), 2, f"RSC_B{b}")
        claim(V_LSUM_A(b), 2, f"LSUM_A_B{b}")
        claim(V_LSUM_B(b), 2, f"LSUM_B_B{b}")
        claim(V_RM_B(b), 1, f"RM_B{b}")
        for i in range(5):
            claim(V_RTMP(b, i), 1, f"RTMP_B{b}[{i}]")
    for m in range(2):
        for n in range(16):
            claim(V_S(m, n), 8, f"S[{m}][{n}]")
        for pk in range(8):
            claim(V_P(m, pk), 8, f"P[{m}][{pk}]")
        for d in range(8):
            claim(V_O(m, d), 8, f"O[{m}][{d}]")
        for kc in range(4):
            claim(V_Q(m, kc), 8, f"Q[{m}][{kc}]")
    for buf in range(2):
        for d in range(8):
            claim(V_VBUF(buf, d), 8, f"VBUF[{buf}][{d}]")
        for sub in range(2):
            for kc in range(4):
                claim(V_KBUF(buf, sub, kc), 8, f"KBUF[{buf}][{sub}][{kc}]")
    for r, nm in [
        (V_M0, "M0"),
        (V_M1, "M1"),
        (V_L0, "L0"),
        (V_L1, "L1"),
        (V_TMP0, "T0"),
        (V_TMP1, "T1"),
        (V_TMP2, "T2"),
        (V_TMP3, "T3"),
        (V_LANE, "LANE"),
        (V_WAVE_ID, "WID"),
        (V_HALF_BIT, "HBIT"),
        (V_TMP4, "T4"),
        (V_TMP5, "T5"),
        (V_K_LO0, "KLO0"),
        (V_K_LO1, "KLO1"),
        (V_K_HI0, "KHI0"),
        (V_K_HI1, "KHI1"),
        (V_B2_TMP0, "B2_TMP0"),
        (V_B2_TMP1, "B2_TMP1"),
        (V_B2_TMP2, "B2_TMP2"),
    ]:
        claim(r, 1, nm)
    per_bank = [sum(1 for r in used if (r >> 8) == b) for b in range(4)]
    assert per_bank == [240, 230, 240, 230] and len(used) == 940, (
        f"Unexpected VGPR layout counts: per_bank={per_bank}, total={len(used)}"
    )


_verify_vgpr_layout()

# ---------------------------------------------------------------------------
# Physical SGPR allocation (s36..s97 -- avoids AMDGPU reserved SP/FP s32..s35!)
# ---------------------------------------------------------------------------
S_K_G0 = 36  # s[36:39] (4-aligned)
S_K_G1 = 40  # s[40:47] (8-aligned!)
S_V_G1 = 48  # s[48:55] (8-aligned!)
S_V_G0 = 56  # s[56:59] (4-aligned)
S_MY_TDM_LIM = (
    56  # alias inside steady loop (S_V_G0 is dead in steady): W0,1=N-2; W2,3=N
)
S_K_STEP_LO = 60
S_K_STEP_HI = 61
S_V_STEP_LO = 62
S_V_STEP_HI = 63
S_K_REM = 64
S_V_REM = 65
S_TILE_IDX = 66
S_NUM_TILES = 67
S_NUM_LEFT = 68
S_STEADY_END = 69
S_IS_WAVE0 = 70
S_SMEM_BASE = 71
S_SCALE = 72  # even pair s[72:73] for v_pk_fma_f32!
S_SCALE_HI = 73
S_PERM_LO = 74  # 0x76543210
S_PERM_HI = 75  # 0xfedcba98
S_MASK_M0 = 76
S_MASK_M1 = 77
S_STEADY_T0 = 76  # alias during steady loop: tile idx at steady entry (for REM restore)
S_NOT_WAVE0 = 77  # alias during steady loop: 0 for Wave 0, 1 for Waves 1..3
S_TMP0 = 78
S_TMP1 = 79
S_TMP2 = 80
S_TMP3 = 81
S_BR_ADDR = 82
S_MASK_RET = 83
S_MY_STEP2_LO = 84  # per-wave 2*step_lo (256 rows) in steady loop (also prologue tmp)
S_MY_STEP2_HI = 85  # per-wave 2*step_hi in steady loop
S_MY_LDS_U0 = 86  # per-wave absolute LDS addr (SMEM_BASE + slot) for steady u0
S_MY_LDS_U1 = 87  # per-wave absolute LDS addr (SMEM_BASE + slot) for steady u1
# Aliases outside steady loop (100% dead inside steady loop!)
S_SUB_STAGE = 84  # dynamic 0/1 stage passed to shared cold subroutines
S_SUB_RET = 85  # return target id for shared cold subroutines
S_NEG_INF = 88  # 0xFF800000
S_ONE_F32 = 89  # 0x3F800000
S_SEQLEN_K = 90
S_NEG_SCALE = 91  # -scale_log2e
S_LOOP_END = 92
S_PHASE_TAG = 93
S_CSYNC_MASK = 94
S_STEADY_LIM = 95  # min(S_STEADY_END - 1, S_NUM_TILES - 2)
S_K_TILE_LO = 96  # scalar k_col base for h=0 (k_tile + (wave&1 ? 128 : 0))
S_K_TILE_HI = 97  # scalar k_col base for h=1 (k_tile + (wave&1 ? 0 : 128))

ALL_CLOBBERED_SGPRS = list(range(36, 98))


def emit_tdm_issue_pair_2wave(
    e: AsmEmitter,
    is_k: bool,
    slot_lo: int,
    slot_hi: int,
    lbl_prefix: str,
    w_lo: int,
    w_hi: int,
    wid_sgpr: int,
) -> None:
    """2-wave parallel TDM issue (w_lo=h0, w_hi=h1) with all 4 waves advancing in exact lockstep."""
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    rem = S_K_REM if is_k else S_V_REM
    lds_arr = LDS_K if is_k else LDS_V

    for idx, (slot, target_w) in enumerate(((slot_lo, w_lo), (slot_hi, w_hi))):
        e.raw(f"s_cmp_le_i32 s{rem}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_done")
        e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, {lds_arr[slot]}")
        e.raw(f"s_cmp_eq_u32 s{wid_sgpr}, {target_w}")
        e.raw(f"s_cbranch_scc0 {lbl_prefix}_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
        e.label(f"{lbl_prefix}_s{idx}_skip")
        e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
        e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
        e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{rem}, s{rem}, 128")
    e.label(f"{lbl_prefix}_done")


def emit_tdm_issue_pair_dyn(
    e: AsmEmitter, is_k: bool, stage_sgpr: int, lbl_prefix: str
) -> None:
    """Dynamic-stage (0/1 in stage_sgpr) Wave-0 TDM issue, 100% lockstep across all 4 waves."""
    assert stage_sgpr != S_TMP0
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    rem = S_K_REM if is_k else S_V_REM
    lds_arr = LDS_K if is_k else LDS_V

    for idx in (0, 1):
        e.raw(f"s_cmp_le_i32 s{rem}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_done")
        e.raw(f"s_mov_b32 s{S_TMP0}, {lds_arr[idx]}")
        e.raw(f"s_cmp_eq_u32 s{stage_sgpr}, 0")
        e.raw(f"s_cselect_b32 s{S_TMP0}, s{S_TMP0}, {lds_arr[2 + idx]}")
        e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, s{S_TMP0}")
        e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
        e.label(f"{lbl_prefix}_s{idx}_skip")
        e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
        e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
        e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{rem}, s{rem}, 128")
    e.label(f"{lbl_prefix}_done")


def emit_setup_4wave_steady_tdm(e: AsmEmitter, lbl: str) -> None:
    """
    Initialize per-wave branchless steady TDM state ONCE right before entering steady loop (WSM=0):
      Wave 0 -> K_h0 (LDS_K[0] in u0, LDS_K[2] in u1), descriptor in s[36:47], step = 2*K_STEP
      Wave 1 -> K_h1 (LDS_K[1] in u0, LDS_K[3] in u1), descriptor = K + 1*K_STEP, step = 2*K_STEP
      Wave 2 -> V_h0 (LDS_V[2] in u0, LDS_V[0] in u1), descriptor = V,            step = 2*V_STEP
      Wave 3 -> V_h1 (LDS_V[3] in u0, LDS_V[1] in u1), descriptor = V + 1*V_STEP, step = 2*V_STEP
    """
    e.comment(f"=== Setup 4-Wave Symmetric Steady TDM ({lbl}) ===")
    e.raw(f"s_mov_b32 s{S_STEADY_T0}, s{S_TILE_IDX}")
    e.raw(f"s_xor_b32 s{S_NOT_WAVE0}, s{S_IS_WAVE0}, 1")
    e.set_msb_bank(0)
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID & 255}")

    # Split K waves (0,1) vs V waves (2,3); share descriptor copy, 2*step, and odd-wave +1*step!
    e.raw(f"s_bitcmp1_b32 s{S_TMP0}, 1")
    e.raw(f"s_cbranch_scc0 {lbl}_k")
    for i in range(4):
        e.raw(f"s_mov_b32 s{S_K_G0 + i}, s{S_V_G0 + i}")
    for i in range(8):
        e.raw(f"s_mov_b32 s{S_K_G1 + i}, s{S_V_G1 + i}")
    e.raw(f"s_mov_b32 s{S_TMP2}, s{S_V_STEP_LO}")
    e.raw(f"s_mov_b32 s{S_TMP3}, s{S_V_STEP_HI}")
    e.raw(f"s_mov_b32 s{S_MY_LDS_U0}, {LDS_V[2]}")
    e.raw(f"s_mov_b32 s{S_MY_LDS_U1}, {LDS_V[0]}")
    e.raw(f"s_mov_b32 s{S_MY_TDM_LIM}, s{S_NUM_TILES}")
    e.raw(f"s_bitcmp1_b32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_common")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_MY_LDS_U0}, {V_HALF_BYTES}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_MY_LDS_U1}, {V_HALF_BYTES}")
    e.raw(f"s_branch {lbl}_odd")

    e.label(f"{lbl}_k")
    e.raw(f"s_mov_b32 s{S_TMP2}, s{S_K_STEP_LO}")
    e.raw(f"s_mov_b32 s{S_TMP3}, s{S_K_STEP_HI}")
    e.raw(f"s_mov_b32 s{S_MY_LDS_U0}, {LDS_K[0]}")
    e.raw(f"s_mov_b32 s{S_MY_LDS_U1}, {LDS_K[2]}")
    e.raw(f"s_sub_co_i32 s{S_MY_TDM_LIM}, s{S_NUM_TILES}, 2")
    e.raw(f"s_bitcmp1_b32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_common")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_MY_LDS_U0}, {K_HALF_BYTES}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_MY_LDS_U1}, {K_HALF_BYTES}")

    e.label(f"{lbl}_odd")
    e.raw(f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_TMP2}")
    e.raw(f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_TMP3}")
    e.raw(f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0")

    e.label(f"{lbl}_common")
    e.raw(f"s_add_co_u32 s{S_MY_STEP2_LO}, s{S_TMP2}, s{S_TMP2}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_STEP2_HI}, s{S_TMP3}, s{S_TMP3}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_SMEM_BASE}, s{S_MY_LDS_U0}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_SMEM_BASE}, s{S_MY_LDS_U1}")


def emit_restore_4wave_steady_tdm(e: AsmEmitter, lbl: str) -> None:
    """
    Restore uniform S_K_G0/G1, S_V_G0/G1, S_K_REM, S_V_REM across all 4 waves upon steady exit
    (WSM=0, executed ONCE per WG). Also waits s_wait_tensorcnt 0x0 on ALL 4 waves!
    """
    e.comment(f"=== Restore 4-Wave TDM Descriptors to Uniform Cold State ({lbl}) ===")
    e.set_msb_bank(0)
    tmp_v = V_KBUF(0, 0, 0)  # 32 dead VGPRs in Bank 0 after QK finishes
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID & 255}")
    # Anchor steady-exit scratch at LDS_BRIDGE base (free 1728..1839 B in both Pass 0 & Pass 1)
    # rather than S_BR_ADDR + 1024, which would exceed the 2 KiB bridge into LDS_Q on Pass 1.
    e.raw(f"s_add_co_u32 s{S_TMP1}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"v_mov_b32 v{V_TMP0 & 255}, s{S_TMP1}")

    # Wave 0 writes K descriptor -> LDS_BRIDGE+1728; Wave 2 writes V descriptor -> LDS_BRIDGE+1792.
    e.raw(f"s_bitcmp1_b32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_st_skip")
    e.raw(f"s_mov_b32 s{S_TMP2}, {BR_STEADY_RESTORE_K}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cselect_b32 s{S_TMP2}, s{S_TMP2}, {BR_STEADY_RESTORE_V}")
    e.raw(f"s_add_co_u32 s{S_TMP2}, s{S_TMP1}, s{S_TMP2}")
    e.raw(f"v_mov_b32 v{V_TMP1 & 255}, s{S_TMP2}")
    for i in range(12):
        e.raw(f"v_mov_b32 v{(tmp_v + i) & 255}, s{S_K_G0 + i}")
    e.ds_store_b128(V_TMP1, tmp_v + 0, 0)
    e.ds_store_b128(V_TMP1, tmp_v + 4, 16)
    e.ds_store_b128(V_TMP1, tmp_v + 8, 32)
    e.label(f"{lbl}_st_skip")

    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.set_msb_bank(0)
    e.ds_load_b128(tmp_v + 0, V_TMP0, BR_STEADY_RESTORE_K)
    e.ds_load_b128(tmp_v + 4, V_TMP0, BR_STEADY_RESTORE_K + 16)
    e.ds_load_b128(tmp_v + 8, V_TMP0, BR_STEADY_RESTORE_K + 32)
    e.ds_load_b128(tmp_v + 12, V_TMP0, BR_STEADY_RESTORE_V)
    e.ds_load_b128(tmp_v + 16, V_TMP0, BR_STEADY_RESTORE_V + 16)
    e.ds_load_b128(tmp_v + 20, V_TMP0, BR_STEADY_RESTORE_V + 32)
    e.raw("s_wait_dscnt 0x0")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{(tmp_v + i) & 255}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{(tmp_v + 12 + i) & 255}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{(tmp_v + 4 + i) & 255}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{(tmp_v + 16 + i) & 255}")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_TILE_IDX}, s{S_STEADY_T0}")
    e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_TMP0}, 8")
    e.raw(f"s_sub_co_i32 s{S_K_REM}, s{S_K_REM}, s{S_TMP0}")
    e.raw(f"s_sub_co_i32 s{S_V_REM}, s{S_V_REM}, s{S_TMP0}")


def emit_cluster_sync_signal(e: AsmEmitter, lbl: str) -> None:
    """Split cluster sync signal (compiled only when HasClusterSync).

    Emitted at tile 0 and in steady u0 (even S_TILE_IDX), so S_CSYNC_MASK=0 or 1 both sync
    every 2 N=256 tiles (pass 1u for cadence 2, or 3u for cadence 4).
    """
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_NOT_WAVE0}")
    e.raw(f"s_cbranch_scc1 {lbl}_skip")
    e.raw("s_barrier_signal -3")
    e.raw(f"{lbl}_skip:")  # preserve AsmEmitter.msb across branchless skip!
    e.raw("// @CSYNC_END")


def emit_cluster_sync_wait(e: AsmEmitter, lbl: str) -> None:
    """Split cluster sync wait matching emit_cluster_sync_signal (compiled only when HasClusterSync)."""
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_cbranch_scc1 {lbl}_skip")
    e.raw("s_barrier_wait -3")
    e.raw(f"{lbl}_skip:")  # preserve AsmEmitter.msb!
    e.raw("// @CSYNC_END")


def emit_split_barrier_finish(e: AsmEmitter) -> None:
    """Finish intra-WG split barrier (-1); periodic cluster sync is emitted in steady loop."""
    e.raw("s_barrier_wait -1")


def emit_cluster_or_wg_barrier(e: AsmEmitter) -> None:
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    emit_split_barrier_finish(e)


def emit_advance_tile(e: AsmEmitter) -> None:
    e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_u32 s{S_K_TILE_LO}, s{S_K_TILE_LO}, 256")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_K_TILE_HI}, 256")


def emit_wsm_set(e: AsmEmitter, mode: int) -> None:
    if mode == 2:
        e.raw("v_nop")
        e.raw("v_nop")
        e.raw("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2")
        e.raw("s_nop 0")
    else:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0")
        e.raw("s_nop 0")


def emit_rowmax_tile(e: AsmEmitter, m: int, n: int, first: bool) -> None:
    h = n // 8
    b = m * 2 + h
    s = V_S(m, n)
    rm = V_RM_B(b)
    t0, t1, t2 = V_RTMP(b, 0), V_RTMP(b, 1), V_RTMP(b, 2)
    e.set_msb_bank(b)
    e.v_max3_num(t0, s + 0, s + 1, s + 2)
    e.v_max3_num(t1, s + 3, s + 4, s + 5)
    if first:
        e.v_max_num(t2, s + 6, s + 7)
        e.v_max3_num(rm, t0, t1, t2)
    else:
        e.v_max3_num(rm, s + 6, s + 7, rm)
        e.v_max3_num(rm, rm, t0, t1)


def emit_softmax_update_state_cold(e: AsmEmitter, is_first_tile: bool) -> None:
    """
    Exact Softmax state update for masked / first / exit-drain tiles (runs in WSM=0,
    safe for -inf rows!). m=0 runs inside Bank 0, m=1 runs inside Bank 2 (co-located V_M1/V_L1).
    """
    e.comment(f"=== Cold Softmax State Update (first={is_first_tile}) ===")
    e.v_max_num(V_RM_B(0), V_RM_B(0), V_RM_B(1))
    e.v_max_num(V_RM_B(2), V_RM_B(2), V_RM_B(3))

    for m, b, rm, vm, vl, t0, t1 in [
        (0, 0, V_RM_B(0), V_M0, V_L0, V_TMP0, V_TMP1),
        (1, 2, V_RM_B(2), V_M1, V_L1, V_B2_TMP0, V_B2_TMP1),
    ]:
        e.set_msb_bank(b)
        rsc_lo = V_RSC_B(b)
        mscl_lo = V_MSCL_B(b)

        e.raw(f"v_permlanex16_b32 v{t0 & 255}, v{rm & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_max_num_f32 v{rm & 255}, v{rm & 255}, v{t0 & 255}")

        if is_first_tile:
            e.raw(f"v_mov_b32 v{vm & 255}, v{rm & 255}")
            e.raw(f"v_mov_b32 v{rsc_lo & 255}, 0")
            e.raw(f"v_mov_b32 v{vl & 255}, 0")
        else:
            e.raw(f"v_max_num_f32 v{t0 & 255}, v{vm & 255}, v{rm & 255}")
            e.raw(f"v_sub_f32 v{t1 & 255}, v{vm & 255}, v{t0 & 255}")
            e.raw(f"v_mul_f32_e32 v{t1 & 255}, s{S_SCALE}, v{t1 & 255}")
            e.raw(f"v_exp_f32 v{rsc_lo & 255}, v{t1 & 255}")
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{t0 & 255}")
            e.raw(f"v_cndmask_b32_e64 v{rsc_lo & 255}, v{rsc_lo & 255}, 0, vcc_lo")
            e.raw(f"v_mov_b32 v{vm & 255}, v{t0 & 255}")
            e.raw(f"v_mul_f32 v{vl & 255}, v{vl & 255}, v{rsc_lo & 255}")

        e.raw(f"v_mul_f32_e32 v{mscl_lo & 255}, s{S_NEG_SCALE}, v{vm & 255}")
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{vm & 255}")
        e.raw(f"v_cndmask_b32_e64 v{mscl_lo & 255}, v{mscl_lo & 255}, 0, vcc_lo")
        e.v_mov_v(rsc_lo + 1, rsc_lo)
        e.v_mov_v(mscl_lo + 1, mscl_lo)

    for b_src, b_dst in [(0, 1), (2, 3)]:
        e.v_mov_v(V_RSC_B(b_dst), V_RSC_B(b_src))
        e.v_mov_v(V_RSC_B(b_dst) + 1, V_RSC_B(b_src))
        e.v_mov_v(V_MSCL_B(b_dst), V_MSCL_B(b_src))
        e.v_mov_v(V_MSCL_B(b_dst) + 1, V_MSCL_B(b_src))


def emit_zero_all_lsum(e: AsmEmitter) -> None:
    for b in range(4):
        e.set_msb_bank(b)
        for r in (V_LSUM_A(b), V_LSUM_A(b) + 1, V_LSUM_B(b), V_LSUM_B(b) + 1):
            e.v_mov_imm(r, "0")


def emit_rowsum_finalize_cold(e: AsmEmitter) -> None:
    """Fold all 4 banks' LSUM_A + LSUM_B + lane^16 into V_L0 (B0) / V_L1 (B2)."""
    for b in range(4):
        e.set_msb_bank(b)
        e.v_pk_add(V_LSUM_A(b), V_LSUM_A(b), V_LSUM_B(b))
    e.v_pk_add(V_LSUM_A(0), V_LSUM_A(0), V_LSUM_A(1))
    e.v_pk_add(V_LSUM_A(2), V_LSUM_A(2), V_LSUM_A(3))
    for b, vl, t0, t1 in [(0, V_L0, V_TMP0, V_TMP1), (2, V_L1, V_B2_TMP0, V_B2_TMP1)]:
        e.set_msb_bank(b)
        e.raw(
            f"v_add_f32 v{t0 & 255}, v{V_LSUM_A(b) & 255}, v{(V_LSUM_A(b) + 1) & 255}"
        )
        e.raw(f"v_permlanex16_b32 v{t1 & 255}, v{t0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_add_f32 v{t0 & 255}, v{t0 & 255}, v{t1 & 255}")
        e.raw(f"v_add_f32 v{vl & 255}, v{vl & 255}, v{t0 & 255}")


# ---------------------------------------------------------------------------
# Compact 4-Way Bank-Shared Wave-Uniform Exact Mask + WSM=2 RowMax (~1.5 KB)
# ---------------------------------------------------------------------------


def emit_apply_mask_and_rowmax(e: AsmEmitter) -> None:
    """
    Ultra-compact (~1.5 KB) 4-way bank-shared pure-SALU wave-uniform exact window mask + WSM=2 RowMax:
      Because lane row = (lane & 15) is monotonically non-decreasing across lanes 0..15 (and
      identical for lanes 16..31), V_K_LO{m} and V_K_HI{m} are monotonic across lanes 0..15:
        min = lane 0, max = lane 15.
      Four v_readlane_b32 per m-half extract wave-uniform scalar bounds so full-valid and
      full-masked banks (and non-boundary subtiles inside partial banks) dispatch via pure SALU
      signed i32 compares with ZERO cross-bank VGPR staging and ZERO VALU mask arithmetic.
      Full-valid banks execute a 3-pass hazard-free reduction tree in WSM=2 across dead V_KBUF
      local regs (216..239), and full-masked banks zero-stall fill -inf in WSM=2.
      Only boundary subtiles compute the exact branchless unsigned range check:
      Uses unsigned range check: uint32_t(col - k_lo) < uint32_t(max(0, k_hi - k_lo + 1)),
      where prologue clamped V_K_LO{m} >= 0 and V_K_HI{m} <= seqlen_k - 1.
      Liveness invariant: S_SUB_STAGE (s84) is LIVE when S_MASK_RET == 2 and is NEVER clobbered.
    """
    e.comment("=== Ultra-Compact 4-Bank-Shared Pure-SALU Exact Mask + WSM=2 RowMax ===")
    e.raw("s_wait_alu depctr_va_vdst(0)")

    # Verify local 8-bit VGPR layout invariance across ALL 4 banks (0..3)
    for b in range(1, 4):
        m, h = b // 2, b & 1
        assert (V_RM_B(0) & 255) == (V_RM_B(b) & 255)
        for ti in range(5):
            assert (V_RTMP(0, ti) & 255) == (V_RTMP(b, ti) & 255)
        for n_loc in range(8):
            assert (V_S(0, n_loc) & 255) == (V_S(m, h * 8 + n_loc) & 255)
        assert (V_KBUF(0, 0, 0) & 255) == (V_KBUF(m, 0, h * 2) & 255)

    # Scratch SGPRs (all dead at all 3 .L_shared_mask_rowmax callers; s84 S_SUB_STAGE preserved!)
    s_b = S_TMP0  # s78: bank id (0..3)
    s_kbase = S_TMP1  # s79: k_col base for bank b
    s_klo_min = S_TMP2  # s80: min_lane(V_K_LO{m}) = lane 0
    s_klo_max = S_TMP3  # s81: max_lane(V_K_LO{m}) = lane 15
    s_khi_min = S_MASK_M0  # s76: min_lane(V_K_HI{m}) = lane 0 (signed, may be -1!)
    s_khi_max = S_MASK_M1  # s77: max_lane(V_K_HI{m}) = lane 15 (signed, may be -1!)
    s_c0 = S_SUB_RET  # s85: current tile col start
    s_c1 = S_MY_LDS_U0  # s86: current bank/tile col end (inclusive)
    assert S_SUB_STAGE not in (
        s_b,
        s_kbase,
        s_klo_min,
        s_klo_max,
        s_khi_min,
        s_khi_max,
        s_c0,
        s_c1,
    )
    emit_wsm_set(e, 2)

    for m in range(2):
        v_klo = V_K_LO0 if m == 0 else V_K_LO1
        v_khi = V_K_HI0 if m == 0 else V_K_HI1
        assert (v_klo >> 8) == 2 and (v_khi >> 8) == 2
        e.reset_msb(2 * 0x55)
        e.raw(f"v_readlane_b32 s{s_klo_min}, v{v_klo & 255}, 0")
        e.raw(f"v_readlane_b32 s{s_klo_max}, v{v_klo & 255}, 15")
        e.raw(f"v_readlane_b32 s{s_khi_min}, v{v_khi & 255}, 0")
        e.raw(f"v_readlane_b32 s{s_khi_max}, v{v_khi & 255}, 15")
        e.raw("s_wait_alu depctr_va_sdst(0)")
        for h in range(2):
            b = m * 2 + h
            k_tile_s = S_K_TILE_LO if h == 0 else S_K_TILE_HI
            kbuf_b = V_KBUF(m, 0, h * 2)
            e.raw(f"s_mov_b32 s{s_kbase}, s{k_tile_s}")
            e.raw(f"s_add_co_i32 s{s_c1}, s{s_kbase}, 127")
            e.raw(f"s_mov_b32 s{s_b}, {b}")
            # Fast Path 1: ALL 128 cols in bank valid for all lanes (k_lo_max <= c0 && c1 <= k_hi_min)
            e.raw(f"s_cmp_le_i32 s{s_klo_max}, s{s_kbase}")
            e.raw(f"s_cbranch_scc0 .L_msk_chk_neg_{b}")
            e.raw(f"s_cmp_le_i32 s{s_c1}, s{s_khi_min}")
            e.raw(f"s_cbranch_scc0 .L_msk_chk_neg_{b}")
            e.reset_msb(b * 0x55)
            e.raw("s_branch .L_msk_bank_valid")
            # Fast Path 2: ALL 128 cols in bank masked for all lanes (k_hi_max < c0 || c1 < k_lo_min)
            e.label(f".L_msk_chk_neg_{b}")
            e.msb = None
            e.raw(f"s_cmp_lt_i32 s{s_khi_max}, s{s_kbase}")
            e.raw(f"s_cbranch_scc1 .L_msk_go_neg_{b}")
            e.raw(f"s_cmp_lt_i32 s{s_c1}, s{s_klo_min}")
            e.raw(f"s_cbranch_scc0 .L_msk_go_part_{b}")
            e.label(f".L_msk_go_neg_{b}")
            e.reset_msb(b * 0x55)
            e.raw("s_branch .L_msk_bank_masked")
            # Partial bank only: stage (V_HALF_BIT, v_klo, v_khi) into dead V_KBUF[b][0..2]
            e.label(f".L_msk_go_part_{b}")
            e.msb = None
            e.v_mov_v(kbuf_b + 0, V_HALF_BIT)
            e.v_mov_v(kbuf_b + 1, v_klo)
            e.v_mov_v(kbuf_b + 2, v_khi)
            e.reset_msb(b * 0x55)
            e.raw("s_branch .L_msk_body_partial")
            e.label(f".L_msk_b{b}")
            e.msb = [b, b, b, b]

    emit_wsm_set(e, 0)
    e.raw("s_branch .L_msk_all_done")

    e.label(".L_msk_body_partial")
    # Bank-agnostic helper: caller set s_set_vgpr_msb = b * 0x55; emit ZERO msb changes!
    e.msb = [0, 0, 0, 0]
    start_idx = len(e.lines)
    kbuf_loc = V_KBUF(0, 0, 0) & 255
    r_rel = kbuf_loc + 0  # V_HALF_BIT -> V_HALF_BIT - k_lo
    r_lo = kbuf_loc + 1  # k_lo
    r_wid = kbuf_loc + 2  # k_hi -> max(0, k_hi - k_lo + 1)
    r_cur = kbuf_loc + 3
    # Fast compact WSM=0 Causal right-only mask whenever k_lo_max <= s_kbase
    # (100% of Causal, 100% of right-edge SWA, 100% of unaligned sk!).
    # Uses 4-byte VOPC/VOP2 (v_cmp_le_i32_e32 + v_cndmask_b32_e32) to save ~540 B of hot .text!
    r_lim0 = kbuf_loc + 3
    r_lim1 = kbuf_loc + 4
    emit_wsm_set(e, 0)
    e.raw(f"s_cmp_le_i32 s{s_klo_max}, s{s_kbase}")
    e.raw("s_cbranch_scc0 .L_msk_part_swa")
    e.raw(f"v_subrev_nc_u32 v{r_lim0}, s{s_kbase}, v{r_wid}")  # k_hi - s_kbase
    e.raw(f"v_sub_nc_u32 v{r_lim0}, v{r_lim0}, v{r_rel}")  # k_hi - s_kbase - half_bit
    e.raw(f"v_subrev_nc_u32 v{r_lim1}, 64, v{r_lim0}")  # lim0 - 64 (for n_loc=4..7)
    for n_loc in range(8):
        s_base = V_S(0, n_loc) & 255
        r_lim = r_lim0 if n_loc < 4 else r_lim1
        off0 = (n_loc & 3) * 16
        for k in range(8):
            e.raw(f"v_cmp_le_i32_e32 vcc_lo, {off0 + k}, v{r_lim}")
            e.raw(
                f"v_cndmask_b32_e32 v{s_base + k}, s{S_NEG_INF}, v{s_base + k}, vcc_lo"
            )
    e.raw("s_branch .L_msk_part_wsm2")
    e.raw(".L_msk_part_swa:")
    # r_wid = max(0, k_hi - k_lo + 1)
    e.raw(f"v_sub_nc_u32 v{r_wid}, v{r_wid}, v{r_lo}")
    e.raw(f"v_add_nc_u32 v{r_wid}, 1, v{r_wid}")
    e.raw(f"v_max_i32 v{r_wid}, 0, v{r_wid}")
    # r_rel = half_bit - k_lo (so tile n_loc starts at r_cur = s_c0 + r_rel)
    e.raw(f"v_sub_nc_u32 v{r_rel}, v{r_rel}, v{r_lo}")

    # Per-tile (n_loc=0..7) pure-SALU all-valid fast skip + compact 4-byte unsigned range check
    # Falls straight through into WSM=2 .L_msk_bank_valid for fast 3-pass hazard-free RowMax!
    e.raw(f"s_mov_b32 s{s_c0}, s{s_kbase}")
    for n_loc in range(8):
        s_base = V_S(0, n_loc)
        if n_loc > 0:
            e.raw(f"s_add_co_i32 s{s_c0}, s{s_c0}, 16")
        e.raw(f"s_add_co_i32 s{s_c1}, s{s_c0}, 15")
        # Tile all-valid: s_klo_max <= s_c0 && s_c1 <= s_khi_min
        e.raw(f"s_cmp_le_i32 s{s_klo_max}, s{s_c0}")
        e.raw(f"s_cbranch_scc0 .L_msk_n{n_loc}_elem")
        e.raw(f"s_cmp_le_i32 s{s_c1}, s{s_khi_min}")
        e.raw(f"s_cbranch_scc1 .L_msk_n{n_loc}_done")
        e.raw(f".L_msk_n{n_loc}_elem:")
        # Boundary/masked subtile: exact branchless unsigned range check
        e.raw(f"v_add_nc_u32 v{r_cur}, s{s_c0}, v{r_rel}")
        for i in range(8):
            if i > 0:
                e.raw(f"v_add_nc_u32_e32 v{r_cur}, 1, v{r_cur}")
            e.raw(f"v_cmp_gt_u32_e32 vcc_lo, v{r_wid}, v{r_cur}")
            e.raw(
                f"v_cndmask_b32_e32 v{(s_base + i) & 255}, s{S_NEG_INF}, v{(s_base + i) & 255}, vcc_lo"
            )
        e.raw(f".L_msk_n{n_loc}_done:")
    e.raw(".L_msk_part_wsm2:")
    emit_wsm_set(e, 2)

    # Full-valid bank: 3-pass hazard-free RowMax tree in WSM=2 across dead V_KBUF local regs 216..239
    # Also entered directly from .L_sub_rowmax_all (s_b = 4..7) and via fall-through from .L_msk_body_partial!
    e.raw(".L_msk_bank_valid:")
    # Pass 1 (24 independent VALU ops -> kbuf[0..23], distance >= 8 to Pass 2)
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max3_num_f32 v{kbuf_loc + n_loc}, v{s + 0}, v{s + 1}, v{s + 2}")
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max3_num_f32 v{kbuf_loc + 8 + n_loc}, v{s + 3}, v{s + 4}, v{s + 5}")
    for n_loc in range(8):
        s = V_S(0, n_loc) & 255
        e.raw(f"v_max_num_f32 v{kbuf_loc + 16 + n_loc}, v{s + 6}, v{s + 7}")
    # Pass 2 (8 independent VALU ops -> kbuf[0..7], every source written >= 8 insts earlier)
    for n_loc in range(8):
        e.raw(
            f"v_max3_num_f32 v{kbuf_loc + n_loc}, v{kbuf_loc + n_loc}, v{kbuf_loc + 8 + n_loc}, v{kbuf_loc + 16 + n_loc}"
        )
    # Pass 3: reduce 8 -> 1 (first 2 ops read kbuf[0..5] written >= 4 insts earlier)
    t0, t1, t2 = V_RTMP(0, 0) & 255, V_RTMP(0, 1) & 255, V_RTMP(0, 2) & 255
    e.raw(f"v_max3_num_f32 v{t0}, v{kbuf_loc + 0}, v{kbuf_loc + 1}, v{kbuf_loc + 2}")
    e.raw(f"v_max3_num_f32 v{t1}, v{kbuf_loc + 3}, v{kbuf_loc + 4}, v{kbuf_loc + 5}")
    e.raw(f"v_max_num_f32 v{t2}, v{kbuf_loc + 6}, v{kbuf_loc + 7}")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw(f"v_max3_num_f32 v{V_RM_B(0) & 255}, v{t0}, v{t1}, v{t2}")
    e.raw("s_branch .L_msk_body_ret")

    # Full-masked bank: 65 independent v_mov_b32 -inf in WSM=2
    e.raw(".L_msk_bank_masked:")
    for n_loc in range(8):
        s_base = V_S(0, n_loc)
        for i in range(8):
            e.raw(f"v_mov_b32 v{(s_base + i) & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_RM_B(0) & 255}, s{S_NEG_INF}")

    e.raw(".L_msk_body_ret:")
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[start_idx:]), (
        "Bank-agnostic .L_msk_body must not emit s_set_vgpr_msb!"
    )
    for b in range(3):
        e.raw(f"s_cmp_eq_u32 s{s_b}, {b}")
        e.raw(f"s_cbranch_scc1 .L_msk_b{b}")
    e.raw("s_branch .L_msk_b3")
    e.label(".L_sub_rowmax_all")
    # Unmasked tail RowMax: .L_sub_cold_qk already overlapped RowMax(g=0..6) inside its 128 WMMAs,
    # so only g=7 (n=14..15 for m=0,1 in Banks 1 & 3) remains! (Preserves S_SUB_STAGE & S_MASK_RET.)
    emit_rowmax_tile(e, 0, 14, first=False)
    emit_rowmax_tile(e, 0, 15, first=False)
    emit_rowmax_tile(e, 1, 14, first=False)
    emit_rowmax_tile(e, 1, 15, first=False)

    e.label(".L_msk_all_done")
    e.msb = None


# ---------------------------------------------------------------------------
# Non-Steady QK / Softmax / PV Helpers (Co-Located 4-Bank, Single P[128])
# ---------------------------------------------------------------------------


def emit_softmax_exp_pack_standalone(e: AsmEmitter) -> None:
    """Ultra-compact (~0.8 KB!) 4-way bank-shared standalone Softmax exp2 + RowSum + BF16 pack (cold t=0 only)."""
    e.comment(
        "=== Ultra-Compact 4-Bank-Shared Standalone Softmax exp2 + RowSum + Pack -> P[128] ==="
    )
    for b in range(1, 4):
        m, h = b // 2, b & 1
        assert (V_MSCL_B(0) & 255) == (V_MSCL_B(b) & 255)
        assert (V_LSUM_A(0) & 255) == (V_LSUM_A(b) & 255)
        assert (V_LSUM_B(0) & 255) == (V_LSUM_B(b) & 255)
        for pk_loc in range(4):
            assert (V_P(0, pk_loc) & 255) == (V_P(m, h * 4 + pk_loc) & 255)
            for sub in range(2):
                assert (V_S(0, 2 * pk_loc + sub) & 255) == (
                    V_S(m, 2 * (h * 4 + pk_loc) + sub) & 255
                )

    e.raw(f"s_mov_b32 s{S_TMP1}, 0")
    e.raw("s_branch .L_sub_zero_lsum")
    e.label(".L_zls_ret_0")
    for b in range(4):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_sxp_body")
        e.label(f".L_sxp_b{b}")

    e.raw(f"s_mov_b32 s{S_TMP1}, 0")
    e.raw("s_branch .L_sub_rowsum_finalize")
    e.label(".L_rsf_ret_0")
    e.raw("s_branch .L_sxp_all_done")

    e.label(".L_sxp_body")
    e.msb = [0, 0, 0, 0]
    start_idx = len(e.lines)
    mscl = V_MSCL_B(0)
    la, lb = V_LSUM_A(0), V_LSUM_B(0)
    for pk_loc in range(4):
        for sub in range(2):
            n = 2 * pk_loc + sub
            s = V_S(0, n)
            for p in range(0, 8, 2):
                e.v_pk_fma_scale(s + p, s + p, mscl)
            for i in range(8):
                e.v_exp(s + i, s + i)
            e.v_pk_add(la, la, s + 0)
            e.v_pk_add(lb, lb, s + 2)
            e.v_pk_add(la, la, s + 4)
            e.v_pk_add(lb, lb, s + 6)
            p_dst = V_P(0, pk_loc) + sub * 4
            for j in range(4):
                e.v_cvt_pk_bf16(p_dst + j, s + 2 * j, s + 2 * j + 1)
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[start_idx:]), (
        "Bank-agnostic .L_sxp_body must not emit s_set_vgpr_msb!"
    )
    for b in range(3):
        e.raw(f"s_cmp_eq_u32 s{S_TMP0}, {b}")
        e.raw(f"s_cbranch_scc1 .L_sxp_b{b}")
    e.raw("s_branch .L_sxp_b3")

    e.label(".L_sxp_all_done")


def emit_qk_phase_cold_dyn(e: AsmEmitter) -> None:
    """
    Compact bank-grouped dynamic-stage (S_SUB_STAGE = 0/1) cold QK subroutine (~2.2 KB)!
    Serves t=0 (S_SUB_RET == 0, skips O_rescale) AND left/right masked tiles (calls shared
    WSM=2 .L_sub_o_rescale_all overlapped behind K(g=0) prime ds_loads)!
    Burst-loads nxt_buf kc=0..1 and kc=2..3 so each 8-load burst & 2-WMMA pair shares 1 MSB.
    Loads active K LDS addresses into V_RTMP(b, 3..4) at entry.
    """
    e.comment("=== Shared Dynamic-Stage Cold QK Subroutine ===")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw("s_cbranch_scc0 .L_cqk_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 0))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 1))
    e.raw("s_branch .L_cqk_go")
    e.label(".L_cqk_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 2))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 3))
    e.label(".L_cqk_go")

    # Prime group 0 into kbuf=0 using V_RTMP(b, 3) (nh=0), grouped by kc//2 (only 2 MSBs!)
    for kh in range(2):
        k_addr = V_RTMP(kh, 3)
        for kc in (kh * 2, kh * 2 + 1):
            for sub in range(2):
                dst = V_KBUF(0, sub, kc)
                row_off = sub * 16 * K_STRIDE_BYTES
                e.ds_load_b128(dst, k_addr, row_off + kc * 64)
                e.ds_load_b128(dst + 4, k_addr, row_off + kc * 64 + 32)

    emit_wsm_set(e, 2)
    # Skip redundant O_rescale on t=0 (S_SUB_RET == 0, O_acc == 0); on masked/SWA tiles hide
    # WSM=2 4-bank-shared O_rescale underneath K(g=0) prime ds_loads!
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cqk_skip_orsc")
    e.raw(f"s_mov_b32 s{S_TMP1}, 2")
    e.raw("s_branch .L_sub_o_rescale_all")
    e.label(".L_orsc_ret_2")
    e.label(".L_cqk_skip_orsc")

    for g in range(8):
        cur_buf = g & 1
        nxt_buf = 1 - cur_buf
        has_nxt = (g + 1) < 8
        n0, n1 = 2 * g, 2 * g + 1
        ng = g + 1
        nh = ng // 4
        nr_base = (ng % 4) * 2

        # Build 8 compact 2-DS pairs for nxt_buf (at odd i=1,3,5,7 for kc=0..1, i=9,11,13,15 for kc=2..3)
        # Cuts ~130 s_set_vgpr_msb vs 1-DS/WMMA while staying 100% hidden under WMMA shadow!
        ds_pairs: list[list[tuple[int, int, int]]] = [[] for _ in range(16)]
        if has_nxt:
            for half in (0, 1):
                k_addr = V_RTMP(nxt_buf * 2 + half, 3 + nh)
                slot_idx = half * 8 + 1
                for kkc in (half * 2, half * 2 + 1):
                    for ksub in range(2):
                        dst = V_KBUF(nxt_buf, ksub, kkc)
                        row_off = (nr_base + ksub) * 16 * K_STRIDE_BYTES
                        ds_pairs[slot_idx] = [
                            (dst, k_addr, row_off + kkc * 64),
                            (dst + 4, k_addr, row_off + kkc * 64 + 32),
                        ]
                        slot_idx += 2

        # 4-WMMA-spaced kc-outer loop (fixes 2-WMMA acc RAW!) + interleaved 2-DS + overlapped RowMax(g-1)!
        # Uses ONLY V_RTMP(b, 0..1) so V_RTMP(b, 3..4) K LDS addresses stay intact!
        prev_g = g - 1
        for i in range(16):
            if i == 0:
                e.raw("s_wait_dscnt 0x08")
            elif i == 8:
                e.raw("s_wait_dscnt 0x08" if has_nxt else "s_wait_dscnt 0x0")
            kc = i // 4
            m = (i >> 1) & 1
            sub = i & 1
            n = n0 if sub == 0 else n1
            e.wmma(
                V_S(m, n),
                V_KBUF(cur_buf, sub, kc),
                V_Q(m, kc),
                None if kc == 0 else V_S(m, n),
            )
            for dl in ds_pairs[i]:
                e.ds_load_b128(dl[0], dl[1], dl[2])
            if g >= 1 and 4 <= i <= 11:
                rm_m = (i - 4) & 1
                step = (
                    i - 4
                ) >> 1  # 0: pn0 passA, 1: pn0 passB, 2: pn1 passA, 3: pn1 passB
                rm_h = prev_g // 4
                rm_b = rm_m * 2 + rm_h
                rm_r = V_RM_B(rm_b)
                t0, t1 = V_RTMP(rm_b, 0), V_RTMP(rm_b, 1)
                pn = 2 * prev_g + (0 if step < 2 else 1)
                s_r = V_S(rm_m, pn)
                if step == 0:
                    e.v_max3_num(t0, s_r + 0, s_r + 1, s_r + 2)
                    e.v_max3_num(t1, s_r + 3, s_r + 4, s_r + 5)
                    if prev_g in (0, 4):
                        e.v_max_num(rm_r, s_r + 6, s_r + 7)
                    else:
                        e.v_max3_num(rm_r, s_r + 6, s_r + 7, rm_r)
                elif step == 2:
                    e.v_max3_num(t0, s_r + 0, s_r + 1, s_r + 2)
                    e.v_max3_num(t1, s_r + 3, s_r + 4, s_r + 5)
                    e.v_max3_num(rm_r, s_r + 6, s_r + 7, rm_r)
                else:
                    e.v_max3_num(rm_r, rm_r, t0, t1)

    emit_wsm_set(e, 0)


def emit_pre_u0_qk_softmax0(
    e: AsmEmitter,
    pl_u0: "StrictSlotPlanner",
) -> None:
    """
    Emit the exact PV-half (slots 0..127) Softmax(0) ops from `.L_steady_u0`'s planner in
    bank-grouped WSM=2 TRANS/VALU-interleaved order (4 MSBs total, 0 s_nop, ~641 cyc vs
    ~1,050 cyc in WSM=0 serial), then hand off directly to `.L_steady_u0_qk` (slots 128..255)
    to finish QK(1) + remaining Softmax(0) + RowSum(0) + RowMax(1) + V(0) prime + 4-wave TDM!
    Hard-asserts that `pre_u0_qk` + `u0_qk` cover all 32 subtiles (640 ops) with zero overlap/gaps.
    """
    e.comment(
        "=== Bank-Grouped WSM=2 Interleaved Pre-u0-QK Softmax(0) (exact complement of .L_steady_u0_qk) ==="
    )
    pv_ops: list[tuple] = []
    qk_ops: list[tuple] = []
    for s in range(128):
        for op in pl_u0.ops[s]:
            if op[2] in ("fma", "exp", "add", "cvt"):
                pv_ops.append(op)
    for s in range(128, 256):
        for op in pl_u0.ops[s]:
            if op[2] in ("fma", "exp", "add", "cvt"):
                if op[2] == "add" and (op[3][1] & 255) < 36:
                    continue  # RowSum finalize LSUM_A + LSUM_B
                qk_ops.append(op)

    # Mathematical completeness audit: pv_ops U qk_ops == exact 640 Softmax ops, ordered fma->exp->add/cvt!
    assert len(pv_ops) + len(qk_ops) == 32 * 20, (
        f"Expected 640 softmax ops, got {len(pv_ops)}+{len(qk_ops)}"
    )
    pv_fma_regs = {op[3][0] for op in pv_ops if op[2] == "fma"}
    pv_exp_regs = {op[3][0] for op in pv_ops if op[2] == "exp"}
    for op in pv_ops:
        if op[2] == "exp":
            assert (op[3][0] & ~1) in pv_fma_regs, (
                f"pre_u0_qk exp without pre fma: {op}"
            )
        elif op[2] == "add":
            src = op[3][1]
            assert src in pv_exp_regs and (src + 1) in pv_exp_regs, (
                f"pre_u0_qk add without pre exp: {op}"
            )
        elif op[2] == "cvt":
            _, s0, s1 = op[3]
            assert s0 in pv_exp_regs and s1 in pv_exp_regs, (
                f"pre_u0_qk cvt without pre exp: {op}"
            )

    emit_wsm_set(e, 2)
    for b in range(4):
        b_ops = [op for op in pv_ops if op[0] == b]
        fmas = [op for op in b_ops if op[2] == "fma"]
        exps = [op for op in b_ops if op[2] == "exp"]
        adds_a = [op for op in b_ops if op[2] == "add" and op[3][0] == V_LSUM_A(b)]
        adds_b = [op for op in b_ops if op[2] == "add" and op[3][0] == V_LSUM_B(b)]
        cvts = [op for op in b_ops if op[2] == "cvt"]
        assert len(fmas) + len(exps) + len(adds_a) + len(adds_b) + len(cvts) == len(
            b_ops
        )

        exp_pairs = {op[3][0] & ~1 for op in exps}
        cons_regs: set[int] = set()
        for op in adds_a + adds_b:
            cons_regs.add(op[3][1])
            cons_regs.add(op[3][1] + 1)
        for op in cvts:
            cons_regs.add(op[3][1])
            cons_regs.add(op[3][2])
        cons_pairs = {r & ~1 for r in cons_regs}

        # Schedule consumer-feeding FMAs first, save exp-free FMAs as late TRANS-shadow fillers.
        fma_c = sorted(
            [op for op in fmas if op[3][0] in cons_pairs], key=lambda op: op[3][0]
        )
        fma_e = sorted(
            [op for op in fmas if op[3][0] in exp_pairs and op[3][0] not in cons_pairs],
            key=lambda op: op[3][0],
        )
        fma_n = sorted(
            [op for op in fmas if op[3][0] not in exp_pairs], key=lambda op: op[3][0]
        )
        rem_exp = sorted(
            exps, key=lambda op: (0 if (op[3][0] & ~1) in cons_pairs else 1, op[3][0])
        )
        rem_aa, rem_ab, rem_cvt = list(adds_a), list(adds_b), list(cvts)

        # Enforce conservative gfx1250 WSM=2 gaps (insts, cycles):
        #   fma -> exp: >= (8, 12), exp -> add/cvt: >= (10, 18), LSUM -> LSUM: >= (6, 10)
        sched: list[tuple[int, int, tuple]] = []
        written: dict[int, tuple[str, int, int]] = {}
        clk = 0
        next_trans = 0
        turn_b = False

        def _reg_ready(r: int, rk: str, gi: int, gc: int, idx: int, c: int) -> bool:
            w = written.get(r)
            return (
                w is not None and w[0] == rk and (idx - w[1]) >= gi and (c - w[2]) >= gc
            )

        def _lsum_ready(r: int, gi: int, gc: int, idx: int, c: int) -> bool:
            w = written.get(r)
            return w is None or ((idx - w[1]) >= gi and (c - w[2]) >= gc)

        def _place(op: tuple, is_exp: bool) -> None:
            nonlocal clk, next_trans
            idx = len(sched)
            if is_exp:
                if clk < next_trans:
                    clk = next_trans
                c = clk
                next_trans = c + 4
                clk = c + 1
            else:
                c = clk
                clk = c + 1
            sched.append((idx, c, op))
            k, a = op[2], op[3]
            if k == "fma":
                written[a[0]] = written[a[0] + 1] = ("fma", idx, c)
            elif k == "exp":
                written[a[0]] = ("exp", idx, c)
            elif k == "add":
                written[a[0]] = written[a[0] + 1] = ("add", idx, c)
            elif k == "cvt":
                written[a[0]] = ("cvt", idx, c)

        while fma_c or fma_e or fma_n or rem_exp or rem_aa or rem_ab or rem_cvt:
            idx = len(sched)
            issued = False
            # Strict V->E interleaving in WSM=2:
            # Never emit back-to-back v_exp when ANY non-EXP VALU is ready, and launch
            # the first v_exp as soon as its FMA is >= 6 insts old so all remaining FMAs/ADDs/CVTs
            # hide inside the 4-cycle TRANS shadow!
            prev_was_exp = bool(sched and sched[-1][2][2] == "exp")
            rem_non_exp = (
                len(fma_c)
                + len(fma_e)
                + len(fma_n)
                + len(rem_aa)
                + len(rem_ab)
                + len(rem_cvt)
            )
            # Adaptive VALU pacing: keep >=1 non-EXP VALU available for EVERY remaining EXP
            # (0 back-to-back EXPs!) while hiding ~1-2 VALUs inside every 4-cyc TRANS shadow!
            want_exp = (not prev_was_exp) and (
                clk >= next_trans or (len(rem_exp) > 0 and rem_non_exp <= len(rem_exp))
            )
            if rem_exp and want_exp:
                for i, op in enumerate(rem_exp):
                    if _reg_ready(op[3][0], "fma", 6, 8, idx, clk):
                        _place(rem_exp.pop(i), True)
                        issued = True
                        break
            if issued:
                continue
            picked = None
            for q in (rem_ab, rem_aa) if turn_b else (rem_aa, rem_ab):
                for i, op in enumerate(q):
                    la, sr = op[3]
                    if (
                        _reg_ready(sr, "exp", 8, 14, idx, clk)
                        and _reg_ready(sr + 1, "exp", 8, 14, idx, clk)
                        and _lsum_ready(la, 5, 8, idx, clk)
                    ):
                        picked = q.pop(i)
                        turn_b = q is rem_aa
                        break
                if picked is not None:
                    break
            if picked is None:
                for i, op in enumerate(rem_cvt):
                    _, s0, s1 = op[3]
                    if _reg_ready(s0, "exp", 8, 14, idx, clk) and _reg_ready(
                        s1, "exp", 8, 14, idx, clk
                    ):
                        picked = rem_cvt.pop(i)
                        break
            if picked is None and fma_c:
                picked = fma_c.pop(0)
            if picked is None and fma_e:
                picked = fma_e.pop(0)
            if picked is None and fma_n:
                picked = fma_n.pop(0)
            if picked is not None:
                _place(picked, False)
                continue
            if rem_exp:
                for i, op in enumerate(rem_exp):
                    if _reg_ready(op[3][0], "fma", 6, 8, idx, max(clk, next_trans)):
                        _place(rem_exp.pop(i), True)
                        issued = True
                        break
                if issued:
                    continue
            break

        tail_ops = fma_c + fma_e + fma_n + rem_exp + rem_aa + rem_ab + rem_cvt
        assert len(sched) + len(tail_ops) == len(b_ops)
        e.set_msb_bank(b)
        for r in (V_LSUM_A(b), V_LSUM_A(b) + 1, V_LSUM_B(b), V_LSUM_B(b) + 1):
            e.v_mov_imm(r, "0")
        for _, _, op in sched:
            kind, args = op[2], op[3]
            if kind == "fma":
                e.v_pk_fma_scale(args[0], args[0], args[1])
            elif kind == "exp":
                e.v_exp(args[0], args[0])
            elif kind == "add":
                e.v_pk_add(args[0], args[0], args[1])
            elif kind == "cvt":
                e.v_cvt_pk_bf16(args[0], args[1], args[2])
        if tail_ops:
            emit_wsm_set(e, 0)
            e.set_msb_bank(b)
            for op in tail_ops:
                kind, args = op[2], op[3]
                if kind == "fma":
                    e.v_pk_fma_scale(args[0], args[0], args[1])
                elif kind == "exp":
                    e.v_exp(args[0], args[0])
                elif kind == "add":
                    e.v_pk_add(args[0], args[0], args[1])
                elif kind == "cvt":
                    e.v_cvt_pk_bf16(args[0], args[1], args[2])
            emit_wsm_set(e, 2)
    emit_wsm_set(e, 0)


def emit_pv_with_softmax_cold_dyn(
    e: AsmEmitter,
    do_softmax: bool,
    lbl: str,
    do_o_rescale: bool = False,
) -> None:
    """
    SINGLE shared dynamic-stage (S_SUB_STAGE = 0/1) cold PV subroutine (~3.0-3.8 KB)!
    When do_softmax=True, pipelines Softmax(S) -> P[128] across all 128 PV WMMA slots at
    <= 2 v_exp_f32 / WMMA slot (zero EXP bottleneck, >= 4 WMMA slots on every RAW/WAR edge!).
    When do_softmax=False and do_o_rescale=True (final epilogue PV), hides the 64 WSM=2
    O_rescale v_pk_mul ops underneath the 16 VBUF(0) prime ds_load_tr16_b128 latency!
    Loads active V LDS addresses into V_RTMP(b, 3..4) at entry.
    """
    e.comment(
        f"=== Shared Dynamic-Stage Cold PV Subroutine do_softmax={do_softmax} o_rsc={do_o_rescale} ({lbl}) ==="
    )
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR_B(b, 0))
        e.v_mov_v(V_RTMP(b, 4), V_V_ADDR_B(b, 1))
    e.raw(f"s_branch {lbl}_go")
    e.label(f"{lbl}_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR_B(b, 2))
        e.v_mov_v(V_RTMP(b, 4), V_V_ADDR_B(b, 3))
    e.label(f"{lbl}_go")

    half16_off = 16 * V_STRIDE_BYTES
    if do_softmax:
        # =====================================================================
        # v7 Cold PV(N-2)+Soft: 128-slot 1-DS/slot w32 (24-in-flight) Ring in
        # pk_order = [4,0,5,1,6,2,7,3] with EXACT single-bank-per-slot symmetry:
        #   - Pre-zeros LSUM_A/B(0..3) & pre-issues g=0 FMAs (32 total) under 24
        #     prime ds_load_tr16_b128 in WSM=2!
        #   - Every slot runs strictly in ONE bank (0 mid-slot MSBs, ~256 MSBs vs 368!)
        #   - 96/128 slots: D-V-E-V-E (4 VALU); 32/128 slots (g=1): D-V-E-V-E-V (5 VALU)
        #   - ZERO b2b EXPs, ZERO WMMA->DS->EXP, ZERO >5-VALU slots, ZERO exposed EXPs!
        # =====================================================================
        pk_order = [4, 0, 5, 1, 6, 2, 7, 3]
        d_std = [0, 1, 2, 3, 4, 5, 6, 7]

        def _emit_v_prime(target_st: int, half_idx: int) -> None:
            tbuf = target_st & 1
            tpk = pk_order[target_st]
            nh = tpk // 4
            base_off = (tpk % 4) * 32 * V_STRIDE_BYTES
            b_v = tbuf * 2 + half_idx
            v_addr = V_RTMP(b_v, 3 + nh)
            e.set_msb_bank(b_v)
            for d in d_std[half_idx * 4 : half_idx * 4 + 4]:
                dst = V_VBUF(tbuf, d)
                e.ds_load_tr16_b128(dst, v_addr, base_off + d * 32)
                e.ds_load_tr16_b128(dst + 4, v_addr, base_off + half16_off + d * 32)

        # 24 prime ds_load_tr16_b128: st=0 H0 (B0), st=0 H1 (B1), st=1 H0 (B2)
        # When called from steady exit (S_SUB_RET != 0), steady QK(N-1)'s
        # continuous 1-DS ring ALREADY preloaded these exact 24 V(N-2) vectors into V_VBUF(0..1)!
        e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
        e.raw("s_cbranch_scc0 .L_cpv0_skip_prime")
        _emit_v_prime(0, 0)
        _emit_v_prime(0, 1)
        _emit_v_prime(1, 0)
        e.label(".L_cpv0_skip_prime")
        e.msb = None

        emit_wsm_set(e, 2)
        # Hide LSUM zeroing (16 v_mov) + g=0 FMAs (32 v_pk_fma_scale, 8/bank) under 24 prime DS loads!
        for b in range(4):
            e.set_msb_bank(b)
            for r in (V_LSUM_A(b), V_LSUM_A(b) + 1, V_LSUM_B(b), V_LSUM_B(b) + 1):
                e.v_mov_imm(r, "0")
            sm, sh = b // 2, b & 1
            mscl = V_MSCL_B(b)
            pk0 = 4 * sh + 0
            for sub in range(2):
                s_r = V_S(sm, 2 * pk0 + sub)
                for p in range(4):
                    e.v_pk_fma_scale(s_r + 2 * p, s_r + 2 * p, mscl)

        # Pre-compute 1-DS/slot schedule for slots 0..103 (st=6 i=8..15 & st=7 have 0 DS loads!)
        ds_slot: list[tuple[int, int, int, int] | None] = [None] * 128

        def _sched_v_1ds(slot_base: int, target_st: int, half_idx: int) -> None:
            tbuf = target_st & 1
            tpk = pk_order[target_st]
            nh = tpk // 4
            base_off = (tpk % 4) * 32 * V_STRIDE_BYTES
            b_v = tbuf * 2 + half_idx
            v_addr = V_RTMP(b_v, 3 + nh)
            for idx, d in enumerate(d_std[half_idx * 4 : half_idx * 4 + 4]):
                dst = V_VBUF(tbuf, d)
                ds_slot[slot_base + idx * 2 + 0] = (b_v, dst, v_addr, base_off + d * 32)
                ds_slot[slot_base + idx * 2 + 1] = (
                    b_v,
                    dst + 4,
                    v_addr,
                    base_off + half16_off + d * 32,
                )

        for st in range(6):
            _sched_v_1ds(st * 16 + 0, st + 1, 1)
            _sched_v_1ds(st * 16 + 8, st + 2, 0)
        _sched_v_1ds(6 * 16 + 0, 7, 1)

        # Track per-bank group index g (0..3) and pair k (0..7)
        bank_g_seen = [0, 0, 0, 0]
        md_seq = (
            [(0, d) for d in d_std[:4]]
            + [(1, d) for d in d_std[:4]]
            + [(0, d) for d in d_std[4:]]
            + [(1, d) for d in d_std[4:]]
        )
        for st in range(8):
            cur_buf = st & 1
            pk = pk_order[st]
            pat = ([3] * 8 + [0] * 8) if (st & 1) == 0 else ([1] * 8 + [2] * 8)
            for i, (m, d) in enumerate(md_seq):
                slot = st * 16 + i
                if i == 0:
                    e.raw("s_wait_dscnt 0x08" if st == 7 else "s_wait_dscnt 0x10")
                elif i == 8:
                    e.raw("s_wait_dscnt 0x0" if st == 7 else "s_wait_dscnt 0x10")
                e.wmma(V_O(m, d), V_VBUF(cur_buf, d), V_P(m, pk), V_O(m, d))
                b = pat[i]
                idx_in_b = bank_g_seen[b]
                bank_g_seen[b] = idx_in_b + 1
                g = idx_in_b // 8
                k = idx_in_b & 7
                sub, p = k // 4, k & 3
                sm, sh = b // 2, b & 1
                mscl = V_MSCL_B(b)
                la = V_LSUM_A(b) if (k & 1) == 0 else V_LSUM_B(b)
                e.set_msb_bank(b)
                dl = ds_slot[slot]
                if dl is not None:
                    assert dl[0] == b
                    e.ds_load_tr16_b128(dl[1], dl[2], dl[3])
                s_cur = V_S(sm, 2 * (4 * sh + g) + sub)
                if g == 0:
                    s_n1 = V_S(sm, 2 * (4 * sh + 1) + sub)
                    s_n2 = V_S(sm, 2 * (4 * sh + 2) + sub)
                    e.v_pk_fma_scale(s_n1 + 2 * p, s_n1 + 2 * p, mscl)
                    e.v_exp(s_cur + 2 * p, s_cur + 2 * p)
                    e.v_pk_fma_scale(s_n2 + 2 * p, s_n2 + 2 * p, mscl)
                    e.v_exp(s_cur + 2 * p + 1, s_cur + 2 * p + 1)
                else:
                    p_prev_pk = 4 * sh + (g - 1)
                    s_prev = V_S(sm, 2 * p_prev_pk + sub)
                    p_dst = V_P(sm, p_prev_pk) + sub * 4
                    e.v_pk_add(la, la, s_prev + 2 * p)
                    e.v_exp(s_cur + 2 * p, s_cur + 2 * p)
                    e.v_cvt_pk_bf16(p_dst + p, s_prev + 2 * p, s_prev + 2 * p + 1)
                    e.v_exp(s_cur + 2 * p + 1, s_cur + 2 * p + 1)
                    if g == 1:
                        s_n3 = V_S(sm, 2 * (4 * sh + 3) + sub)
                        e.v_pk_fma_scale(s_n3 + 2 * p, s_n3 + 2 * p, mscl)

        assert bank_g_seen == [32, 32, 32, 32]
        # Drain final g=3 (pk=3 for h=0, pk=7 for h=1): ZERO EXPs left!
        # Bank order (3, 0, 1, 2) guarantees >=36 VALUs (3 banks * 12) before touching Bank 2's slot-127 EXPs!
        for b in (3, 0, 1, 2):
            e.set_msb_bank(b)
            sm, sh = b // 2, b & 1
            pk3 = 4 * sh + 3
            la, lb = V_LSUM_A(b), V_LSUM_B(b)
            s0 = V_S(sm, 2 * pk3 + 0)
            s1 = V_S(sm, 2 * pk3 + 1)
            p0 = V_P(sm, pk3) + 0
            p1 = V_P(sm, pk3) + 4
            # Interleave 8 CVTs with first 4 ADDs in WSM=2 (gap >= 6 insts on LSUM_A/B!)
            e.v_pk_add(la, la, s0 + 0)
            e.v_pk_add(lb, lb, s0 + 2)
            for j in range(4):
                e.v_cvt_pk_bf16(p0 + j, s0 + 2 * j, s0 + 2 * j + 1)
            e.v_pk_add(la, la, s0 + 4)
            e.v_pk_add(lb, lb, s0 + 6)
            for j in range(4):
                e.v_cvt_pk_bf16(p1 + j, s1 + 2 * j, s1 + 2 * j + 1)
        emit_wsm_set(e, 0)
        for b in (3, 0, 1, 2):
            e.set_msb_bank(b)
            sm, sh = b // 2, b & 1
            pk3 = 4 * sh + 3
            la, lb = V_LSUM_A(b), V_LSUM_B(b)
            s1 = V_S(sm, 2 * pk3 + 1)
            e.v_pk_add(la, la, s1 + 0)
            e.v_pk_add(lb, lb, s1 + 2)
            e.v_pk_add(la, la, s1 + 4)
            e.v_pk_add(lb, lb, s1 + 6)
        emit_rowsum_finalize_cold(e)
        return

    # do_softmax is False here (do_softmax=True returned above).
    # Exact per-wave zero-half skip for Causal/SWA final tile N-1 (50% of Causal Q-tiles, WSM=0!):
    # S_SUB_RET (s85) = skip_h1, S_MASK_RET (s83) = did_swap (both preserved across .L_sub_o_rescale_all!).
    e.reset_msb(2 * 0x55)
    e.raw(f"v_readlane_b32 s{S_TMP2}, v{V_K_LO0 & 255}, 0")  # wave_klo_min
    e.raw(f"v_readlane_b32 s{S_TMP3}, v{V_K_HI1 & 255}, 15")  # wave_khi_max
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP3}, s{S_K_TILE_LO}")
    e.raw(f"s_cbranch_scc1 {lbl}_sh0_done")
    e.raw(f"s_add_co_i32 s{S_TMP0}, s{S_K_TILE_LO}, 127")
    e.raw(f"s_cmp_lt_i32 s{S_TMP0}, s{S_TMP2}")
    e.raw(f"s_cbranch_scc1 {lbl}_sh0_done")
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 0")
    e.label(f"{lbl}_sh0_done")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP3}, s{S_K_TILE_HI}")
    e.raw(f"s_cbranch_scc1 {lbl}_sh1_done")
    e.raw(f"s_add_co_i32 s{S_TMP0}, s{S_K_TILE_HI}, 127")
    e.raw(f"s_cmp_lt_i32 s{S_TMP0}, s{S_TMP2}")
    e.raw(f"s_cbranch_scc1 {lbl}_sh1_done")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.label(f"{lbl}_sh1_done")
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_no_hswap")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
    e.raw(f"s_cbranch_scc1 {lbl}_clear_swap")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 3), V_RTMP(b, 4))
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw(f"s_branch {lbl}_no_hswap")
    e.label(f"{lbl}_clear_swap")
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 0")
    e.label(f"{lbl}_no_hswap")
    e.msb = None
    # Prime pk=0 into vbuf=0 using V_RTMP(b, 3) (nh=0)
    for d in range(8):
        b_v = d // 4
        v_addr = V_RTMP(b_v, 3)
        dst = V_VBUF(0, d)
        e.ds_load_tr16_b128(dst, v_addr, d * 32)
        e.ds_load_tr16_b128(dst + 4, v_addr, half16_off + d * 32)
    # w32 24-in-flight prime: also prime pk=1 H0 (d=0..3) into vbuf=1 (Bank 2)!
    base_off_pk1 = 32 * V_STRIDE_BYTES
    v_addr_b2 = V_RTMP(2, 3)
    e.set_msb_bank(2)
    for d in range(4):
        dst = V_VBUF(1, d)
        e.ds_load_tr16_b128(dst, v_addr_b2, base_off_pk1 + d * 32)
        e.ds_load_tr16_b128(dst + 4, v_addr_b2, base_off_pk1 + half16_off + d * 32)

    emit_wsm_set(e, 2)
    if do_o_rescale:
        # Hide Bank 0 & Bank 2 O_rescale (32 v_pk_mul, 0 branches!) under 24 prime DS loads;
        # Bank 1 & Bank 3 O_rescale are hidden inside pk=0 i=0..7 WMMAs (8 WMMAs before use!).
        for b in (0, 2):
            e.set_msb_bank(b)
            m = b // 2
            rsc = V_RSC_B(b)
            for d_loc in range(4):
                base = V_O(m, d_loc)
                for p in range(0, 8, 2):
                    e.v_pk_mul(base + p, base + p, rsc)
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_pswap_done")
    for m in range(2):
        for pk_i in range(4):
            for j in range(8):
                e.v_mov_v(V_P(m, pk_i) + j, V_P(m, 4 + pk_i) + j)
    e.label(f"{lbl}_pswap_done")
    e.msb = None

    for pk in range(8):
        cur_buf = pk & 1
        nxt_buf = 1 - cur_buf
        has_nxt = (pk + 1) < 8
        npk = pk + 1
        nh = npk // 4
        base_off = (npk % 4) * 32 * V_STRIDE_BYTES

        # Build 8 compact 2-DS pairs for nxt_buf (at slots 0,2,4,6 for d=0..3 and 8,10,12,14 for d=4..7)
        # Eliminates ~280 mid-slot s_set_vgpr_msb switches while staying 100% hidden under WMMA shadow!
        ds_pairs: list[list[tuple[int, int, int]]] = [[] for _ in range(16)]
        # w32 1-DS/slot continuous ring: i=0..7 loads (pk+1).H1 into nxt_buf; i=8..15 loads (pk+2).H0 into cur_buf!
        if has_nxt:
            b_v1 = nxt_buf * 2 + 1
            v_addr1 = V_RTMP(b_v1, 3 + nh)
            for idx, d in enumerate(range(4, 8)):
                dst = V_VBUF(nxt_buf, d)
                ds_pairs[idx * 2] = [
                    (dst, v_addr1, base_off + d * 32),
                    (dst + 4, v_addr1, base_off + half16_off + d * 32),
                ]
        if pk + 2 < 8:
            n2pk = pk + 2
            n2h = n2pk // 4
            base_off2 = (n2pk % 4) * 32 * V_STRIDE_BYTES
            b_v0 = cur_buf * 2 + 0
            v_addr0 = V_RTMP(b_v0, 3 + n2h)
            for idx, d in enumerate(range(0, 4)):
                dst = V_VBUF(cur_buf, d)
                ds_pairs[8 + idx * 2] = [
                    (dst, v_addr0, base_off2 + d * 32),
                    (dst + 4, v_addr0, base_off2 + half16_off + d * 32),
                ]

        # Interleaved 1-DS/WMMA PV(N-1) hiding inv_l(0..1), epilogue LDS addrs,
        # Pass-0 split barrier (-1), and O(0..1, 0..3) *= inv_l directly under 128 WMMAs!
        if pk == 3:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
            e.raw(f"s_cbranch_scc1 {lbl}_pk3_last")
        md_seq = (
            [(0, d) for d in range(4)]
            + [(1, d) for d in range(4)]
            + [(0, d) for d in range(4, 8)]
            + [(1, d) for d in range(4, 8)]
        )
        for i, (m, d) in enumerate(md_seq):
            if i == 0:
                e.raw("s_wait_dscnt 0x08" if pk == 7 else "s_wait_dscnt 0x10")
            elif i == 8:
                e.raw("s_wait_dscnt 0x0" if pk == 7 else "s_wait_dscnt 0x10")
                if pk == 7:
                    e.raw("s_barrier_signal -1")
            e.wmma(V_O(m, d), V_VBUF(cur_buf, d), V_P(m, pk), V_O(m, d))
            for dl in ds_pairs[i]:
                e.ds_load_tr16_b128(dl[0], dl[1], dl[2])
            # Overlapped epilogue setup (all dependent VALUs >= 4 WMMAs apart in WSM=2!)
            if pk == 0:
                if do_o_rescale:
                    # Hide Bank 1 (O(0,4..7)) in i=0..3 and Bank 3 (O(1,4..7)) in i=4..7 (8 WMMAs before use!)
                    if 0 <= i <= 3:
                        e.set_msb_bank(1)
                        ob = V_O(0, 4 + i)
                        for p in range(0, 8, 2):
                            e.v_pk_mul(ob + p, ob + p, V_RSC_B(1))
                    elif 4 <= i <= 7:
                        e.set_msb_bank(3)
                        ob = V_O(1, 4 + (i - 4))
                        for p in range(0, 8, 2):
                            e.v_pk_mul(ob + p, ob + p, V_RSC_B(3))
                    elif i == 8:
                        e.set_msb(dst=0, src0=0)
                        e.raw(f"v_rcp_f32 v{V_TMP0 & 255}, v{V_L0 & 255}")
                    elif i == 10:
                        e.set_msb(dst=2, src0=2)
                        e.raw(f"v_rcp_f32 v{V_B2_TMP0 & 255}, v{V_L1 & 255}")
                    elif i == 12:
                        e.set_msb(dst=0, src1=0, src0=0)
                        e.raw(
                            f"v_fma_f32 v{V_TMP1 & 255}, -v{V_L0 & 255}, v{V_TMP0 & 255}, s{S_ONE_F32}"
                        )
                    elif i == 14:
                        e.set_msb(dst=2, src1=2, src0=2)
                        e.raw(
                            f"v_fma_f32 v{V_B2_TMP1 & 255}, -v{V_L1 & 255}, v{V_B2_TMP0 & 255}, s{S_ONE_F32}"
                        )
                else:
                    if i == 0:
                        e.set_msb(dst=0, src0=0)
                        e.raw(f"v_rcp_f32 v{V_TMP0 & 255}, v{V_L0 & 255}")
                    elif i == 4:
                        e.set_msb(dst=2, src0=2)
                        e.raw(f"v_rcp_f32 v{V_B2_TMP0 & 255}, v{V_L1 & 255}")
                    elif i == 8:
                        e.set_msb(dst=0, src1=0, src0=0)
                        e.raw(
                            f"v_fma_f32 v{V_TMP1 & 255}, -v{V_L0 & 255}, v{V_TMP0 & 255}, s{S_ONE_F32}"
                        )
                    elif i == 12:
                        e.set_msb(dst=2, src1=2, src0=2)
                        e.raw(
                            f"v_fma_f32 v{V_B2_TMP1 & 255}, -v{V_L1 & 255}, v{V_B2_TMP0 & 255}, s{S_ONE_F32}"
                        )
            elif pk == 1:
                if i == 0:
                    e.set_msb(dst=0, src2=0, src1=0, src0=0)
                    e.raw(
                        f"v_fma_f32 v{V_RSC_B(0) & 255}, v{V_TMP0 & 255}, v{V_TMP1 & 255}, v{V_TMP0 & 255}"
                    )
                    e.raw(f"v_cmp_eq_f32_e32 vcc_lo, 0, v{V_L0 & 255}")
                elif i == 2:
                    e.set_msb(dst=0, src0=0)
                    e.raw(
                        f"v_cndmask_b32_e64 v{V_RSC_B(0) & 255}, v{V_RSC_B(0) & 255}, 0, vcc_lo"
                    )
                elif i == 4:
                    e.set_msb(dst=2, src2=2, src1=2, src0=2)
                    e.raw(
                        f"v_fma_f32 v{V_RSC_B(2) & 255}, v{V_B2_TMP0 & 255}, v{V_B2_TMP1 & 255}, v{V_B2_TMP0 & 255}"
                    )
                    e.raw(f"v_cmp_eq_f32_e32 vcc_lo, 0, v{V_L1 & 255}")
                elif i == 6:
                    e.set_msb(dst=2, src0=2)
                    e.raw(
                        f"v_cndmask_b32_e64 v{V_RSC_B(2) & 255}, v{V_RSC_B(2) & 255}, 0, vcc_lo"
                    )
                elif i == 8:
                    e.v_mov_v(V_RSC_B(0) + 1, V_RSC_B(0))
                    e.v_mov_v(V_RSC_B(1), V_RSC_B(0))
                    e.v_mov_v(V_RSC_B(1) + 1, V_RSC_B(0))
                elif i == 12:
                    e.v_mov_v(V_RSC_B(2) + 1, V_RSC_B(2))
                    e.v_mov_v(V_RSC_B(3), V_RSC_B(2))
                    e.v_mov_v(V_RSC_B(3) + 1, V_RSC_B(2))
            elif pk == 2:
                if i == 0:
                    e.set_msb(dst=0, src1=0)
                    e.raw(f"v_and_b32 v{V_TMP0}, 15, v{V_LANE}")
                    e.raw(f"v_lshrrev_b32 v{V_TMP1}, 4, v{V_LANE}")
                    e.raw(f"v_lshlrev_b32 v{V_TMP2}, 5, v{V_WAVE_ID}")
                elif i == 3:
                    e.set_msb(dst=0, src1=0, src0=0)
                    e.raw(f"v_add_nc_u32 v{V_TMP2}, v{V_TMP2}, v{V_TMP0}")
                elif i == 6:
                    e.set_msb(dst=0, src1=0, src0=0)
                    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP2}, {K_STRIDE_BYTES}")
                    e.raw(f"v_lshlrev_b32 v{V_TMP0}, 2, v{V_TMP2}")
                elif i == 9:
                    e.set_msb(dst=0, src2=0, src0=0)
                    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
                    e.raw(f"s_mov_b32 s{S_TMP0}, {LDS_Q}")
                    e.raw(f"s_cmp_eq_u32 s{S_LOOP_END}, 0")
                    e.raw(f"s_cselect_b32 s{S_TMP0}, s{S_TMP0}, {LDS_V[2]}")
                    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, s{S_TMP0}")
                elif i == 12:
                    e.set_msb(dst=0, src1=0)
                    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_TMP0}, v{V_TMP3}")
                    e.raw(
                        f"s_add_co_u32 s{S_TMP1}, s{S_SMEM_BASE}, {LDS_BRIDGE + BR_ML_OUT}"
                    )
                elif i == 15:
                    e.set_msb(dst=0, src1=0, src0=0)
                    e.raw(f"v_add_nc_u32 v{V_TMP0}, s{S_TMP1}, v{V_TMP0}")
                    e.v_mov_v(V_RTMP(0, 0), V_TMP3)
                    e.raw(f"v_add_nc_u32 v{V_TMP4}, 128, v{V_TMP3}")
                    e.raw(f"v_add_nc_u32 v{V_TMP5}, {16 * K_STRIDE_BYTES}, v{V_TMP3}")
            elif pk == 3:
                if i == 2:
                    e.set_msb(dst=0, src1=0)
                    e.raw(
                        f"v_add_nc_u32 v{V_TMP1}, {16 * K_STRIDE_BYTES + 128}, v{V_TMP3}"
                    )
                    e.v_mov_v(V_RTMP(1, 0), V_TMP4)
                    e.v_mov_v(V_RTMP(2, 0), V_TMP5)
                elif i == 5:
                    e.v_mov_v(V_RTMP(3, 0), V_TMP1)
            elif pk == 7:
                if 8 <= i <= 11:
                    # O(0, 0..3) finished 8 WMMAs ago -> normalize in Bank 0!
                    ob = V_O(0, i - 8)
                    rsc = V_RSC_B(0)
                    for p in range(0, 8, 2):
                        e.v_pk_mul(ob + p, ob + p, rsc)
                elif 12 <= i <= 15:
                    # O(1, 0..3) finished 8 WMMAs ago -> normalize in Bank 2!
                    ob = V_O(1, i - 12)
                    rsc = V_RSC_B(2)
                    for p in range(0, 8, 2):
                        e.v_pk_mul(ob + p, ob + p, rsc)


def emit_cold_pv_pk3_last(
    e: AsmEmitter,
    lbl: str,
    branch_back: bool = True,
) -> None:
    e.label(f"{lbl}_pk3_last")
    e.msb = None
    md_seq = (
        [(0, d) for d in range(4)]
        + [(1, d) for d in range(4)]
        + [(0, d) for d in range(4, 8)]
        + [(1, d) for d in range(4, 8)]
    )
    for i, (m, d) in enumerate(md_seq):
        if i == 0:
            e.raw("s_wait_dscnt 0x10")
        elif i == 8:
            e.raw("s_wait_dscnt 0x0")
            e.raw("s_barrier_signal -1")
        e.wmma(V_O(m, d), V_VBUF(1, d), V_P(m, 3), V_O(m, d))
        if i == 2:
            e.set_msb(dst=0, src1=0)
            e.raw(f"v_add_nc_u32 v{V_TMP1}, {16 * K_STRIDE_BYTES + 128}, v{V_TMP3}")
            e.v_mov_v(V_RTMP(1, 0), V_TMP4)
            e.v_mov_v(V_RTMP(2, 0), V_TMP5)
        elif i == 5:
            e.v_mov_v(V_RTMP(3, 0), V_TMP1)
        elif 8 <= i <= 11:
            ob = V_O(0, i - 8)
            rsc = V_RSC_B(0)
            for p in range(0, 8, 2):
                e.v_pk_mul(ob + p, ob + p, rsc)
        elif 12 <= i <= 15:
            ob = V_O(1, i - 12)
            rsc = V_RSC_B(2)
            for p in range(0, 8, 2):
                e.v_pk_mul(ob + p, ob + p, rsc)
    if branch_back:
        e.raw("s_branch .L_epilogue_norm")


def emit_unified_masked_step(e: AsmEmitter) -> None:
    """ONE unified dynamic-stage masked/tail macro-step (~0.6 KB, calls shared cold QK & PV!)."""
    e.comment("########## Unified Dynamic-Stage Masked Pipelined Step ##########")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_SUB_STAGE}, 1")  # prev_stage

    e.raw(f"s_add_co_i32 s{S_TMP1}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_NUM_TILES}")
    e.raw("s_cbranch_scc0 .L_mk_skip_kpref")
    emit_tdm_issue_pair_dyn(e, True, S_TMP2, ".L_mk_kpref")
    e.label(".L_mk_skip_kpref")

    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_1")

    e.raw(f"s_mov_b32 s{S_MASK_RET}, 1")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 1")
    e.raw("s_cbranch_scc0 .L_shared_mask_rowmax")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_sub_rowmax_all")
    e.raw("s_branch .L_shared_mask_rowmax")
    e.label(".L_mask_ret_1")

    e.raw(f"s_mov_b32 s{S_TMP1}, 1")
    e.raw("s_branch .L_sub_soft_state_update")
    e.label(".L_ssu_ret_1")

    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1")  # prev_stage
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_pv_soft")
    e.label(".L_cpv_ret_0")

    emit_cluster_or_wg_barrier(e)

    e.raw(f"s_add_co_i32 s{S_TMP1}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_NUM_TILES}")
    e.raw("s_cbranch_scc0 .L_mk_skip_vpref")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 0")
    e.raw("s_cbranch_scc0 .L_mk_do_vpref")
    e.raw(f"s_cmp_eq_i32 s{S_TMP1}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc0 .L_mk_do_vpref")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc1 .L_mk_skip_vpref")
    e.label(".L_mk_do_vpref")
    e.raw(f"s_and_b32 s{S_TMP2}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_TMP2}, 1")  # prev_stage
    emit_tdm_issue_pair_dyn(e, False, S_TMP2, ".L_mk_vpref")
    e.label(".L_mk_skip_vpref")

    emit_advance_tile(e)


# ---------------------------------------------------------------------------
# High-IPC v3 Steady Loop Scheduler (10/6 Softmax, Co-Located 4-Quadrant Banks,
# AITER `wmma -> ds0 -> va0 -> exp0 -> ds1 -> ...` Ordering, Hard RAW/WAR Asserts)
# ---------------------------------------------------------------------------


def _emit_v3_slot_ops(
    e: AsmEmitter,
    ops: list[tuple],
) -> None:
    """
    Emit all ops scheduled into ONE WMMA slot in silicon-optimal AITER order:
      - Interleave `salu` (TDM prep / guarded issue) with `ds/va/exp` without touching MSB
      - Within the slot's single VGPR bank `b`: `ds0 -> va0 -> exp0 -> ds1 -> va1 -> exp1 -> rest`
        with ZERO mid-bank msb switch!
    Op tuple format: `(bank, cat, kind, payload)` where `cat in {"ds", "exp", "hval", "lval", "raw", "salu"}`.
    """
    if not ops:
        return
    salu_ops = [o for o in ops if o[1] == "salu"]
    vops = [o for o in ops if o[1] != "salu"]

    by_bank: dict[int, list[tuple]] = {}
    for op in vops:
        by_bank.setdefault(op[0], []).append(op)

    bank_order = sorted(
        by_bank.keys(),
        key=lambda b: (0 if any(o[1] == "ds" for o in by_bank[b]) else 1, b),
    )

    def _emit_one(op: tuple) -> None:
        b, cat, kind, p = op
        if kind == "ds_k":
            dst, addr, off = p
            e.ds_load_b128(dst, addr, off)
        elif kind == "ds_v":
            dst, addr, off = p
            e.ds_load_tr16_b128(dst, addr, off)
        elif kind == "fma":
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
        elif kind == "mul":
            base, rsc = p
            e.v_pk_mul(base, base, rsc)
        elif kind == "max3":
            dst, s0, s1, s2 = p
            e.v_max3_num(dst, s0, s1, s2)
        elif kind == "max2":
            dst, s0, s1 = p
            e.v_max_num(dst, s0, s1)
        elif kind == "mov_v":
            dst, src = p
            e.v_mov_v(dst, src)
        elif kind == "mov_i":
            dst, imm = p
            e.v_mov_imm(dst, imm)
        elif kind == "raw_b":
            b_raw, lines_raw = p
            e.set_msb_bank(b_raw)
            for ln in lines_raw:
                e.raw(ln)
        elif kind == "raw_x":
            fn_call = p
            fn_call(e)
        elif kind == "salu_lines":
            for ln in p:
                e.raw(ln)
        else:
            raise ValueError(f"Unknown op kind: {kind}")

    # Emit VGPR bank ops in AITER order; sprinkle any SALU TDM ops after the first bank's ds0/va0
    salu_done = False
    # Exact per-kind operand bank lanes (dst, src2, src1, src0) to avoid blind set_msb_bank()
    # clobbering don't-care lanes (e.g. src1 on ds_load / v_exp / v_pk_fma_scale)!
    _KIND_LANES = {
        "ds_k": (True, False, False, True),
        "ds_v": (True, False, False, True),
        "exp": (True, False, False, True),
        "mov_v": (True, False, False, True),
        "mov_i": (True, False, False, False),
        "fma": (True, True, False, True),
        "add": (True, False, True, True),
        "cvt": (True, False, True, True),
        "mul": (True, False, True, True),
        "max2": (True, False, True, True),
        "max3": (True, True, True, True),
        "raw_b": (True, True, True, True),
    }
    for b in bank_order:
        b_ops = by_bank[b]
        if b >= 0:
            use = [False, False, False, False]
            for o in b_ops:
                ml = _KIND_LANES.get(o[2], (True, True, True, True))
                for k in range(4):
                    if ml[k]:
                        use[k] = True
            e.set_msb(
                dst=b if use[0] else None,
                src2=b if use[1] else None,
                src1=b if use[2] else None,
                src0=b if use[3] else None,
            )
            ds_l = [o for o in b_ops if o[1] == "ds"]
            ex_l = [o for o in b_ops if o[1] == "exp"]
            va_l = [o for o in b_ops if o[1] in ("lval", "hval")]
            raw_l = [o for o in b_ops if o[1] == "raw"]
            di = vi = ei = 0
            if len(ex_l) == 2:
                # TRANS-optimal 2-EXP order: va0 -> exp0 -> ds0 -> [ds1] -> [salu] -> va1 -> exp1!
                # Puts 2 insts (1-DS) or 3 insts (2-DS, 0 TRANS stall!) between exp0 and exp1,
                # while guaranteeing NEVER wmma->exp or exp->exp!
                non_exp_raw = [
                    o
                    for o in raw_l
                    if not (
                        o[2] == "raw_b" and any("v_exp_f32" in ln for ln in o[3][1])
                    )
                ]
                raw_used = []
                while di < len(ds_l):
                    _emit_one(ds_l[di])
                    di += 1
                if vi < len(va_l):
                    _emit_one(va_l[vi])
                    vi += 1
                elif non_exp_raw:
                    o = non_exp_raw.pop(0)
                    _emit_one(o)
                    raw_used.append(o)
                _emit_one(ex_l[0])
                ei = 1
                if not salu_done and salu_ops:
                    for so in salu_ops:
                        _emit_one(so)
                    salu_done = True
                if vi < len(va_l):
                    _emit_one(va_l[vi])
                    vi += 1
                elif non_exp_raw:
                    o = non_exp_raw.pop(0)
                    _emit_one(o)
                    raw_used.append(o)
                _emit_one(ex_l[1])
                ei = 2
                raw_l = [o for o in raw_l if o not in raw_used]
            else:
                # Strict gfx1250 V->E->V->E order: NEVER emit WMMA->EXP or EXP->EXP!
                if di < len(ds_l):
                    _emit_one(ds_l[di])
                    di += 1
                if vi < len(va_l):
                    _emit_one(va_l[vi])
                    vi += 1
                if ei < len(ex_l):
                    _emit_one(ex_l[ei])
                    ei += 1
                if di < len(ds_l):
                    _emit_one(ds_l[di])
                    di += 1
                if not salu_done and salu_ops:
                    for so in salu_ops:
                        _emit_one(so)
                    salu_done = True
                if vi < len(va_l):
                    _emit_one(va_l[vi])
                    vi += 1
                if ei < len(ex_l):
                    _emit_one(ex_l[ei])
                    ei += 1
            while di < len(ds_l):
                _emit_one(ds_l[di])
                di += 1
            while vi < len(va_l):
                _emit_one(va_l[vi])
                vi += 1
            while ei < len(ex_l):
                _emit_one(ex_l[ei])
                ei += 1
            for o in raw_l:
                _emit_one(o)
        else:
            for o in b_ops:
                _emit_one(o)
    if not salu_done and salu_ops:
        for so in salu_ops:
            _emit_one(so)


def _schedule_4wave_tdm_symmetric(
    pl: "StrictSlotPlanner",
    slot_issue: int,
    lds_sgpr: int,
    adv_slots: tuple[int, int],
    lbl: str,
) -> None:
    """
    4-wave symmetric steady TDM with per-wave S_MY_TDM_LIM guard:
      - Every wave issues its OWN 1 TDM (W0=K_h0, W1=K_h1, W2=V_h0, W3=V_h1) at `slot_issue`.
      - On the final steady iteration (t == N-2) of aligned Dense/Causal, Waves 0,1 skip K(N)
        while Waves 2,3 still issue V(N-1) so steady exits directly into .L_steady_exit_final!
      - 4 pointer-advance SALUs (+256 rows = 2*step) spread across 2 non-DS slots.
    """
    a0, a1 = adv_slots
    assert pl.ds_cnt[slot_issue] <= 1, (
        f"4-wave TDM must be on <=1-DS slot, got ds_cnt={pl.ds_cnt[slot_issue]} at {slot_issue}"
    )
    assert a0 >= slot_issue + 8 and a1 >= a0 + 2, (
        f"TDM advance too close: {slot_issue} -> {adv_slots}"
    )
    pl.add_raw(
        slot_issue,
        (
            -2,
            "salu",
            "salu_lines",
            [
                f"s_mov_b32 s{S_K_G0 + 1}, s{lds_sgpr}",
                f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_MY_TDM_LIM}",
                f"s_cbranch_scc0 {lbl}_skip_tdm",
                f"tensor_load_to_lds s[{S_K_G0}:{S_K_G0 + 3}], s[{S_K_G1}:{S_K_G1 + 7}]",
                f"{lbl}_skip_tdm:",
            ],
        ),
    )
    pl.salu_reserve[slot_issue] += 1
    pl.add_raw(
        a0,
        (
            -2,
            "salu",
            "salu_lines",
            [
                f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_MY_STEP2_LO}",
                f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_MY_STEP2_HI}",
            ],
        ),
    )
    pl.add_raw(
        a1,
        (
            -2,
            "salu",
            "salu_lines",
            [
                f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x01000000",
                f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0",
            ],
        ),
    )


class StrictSlotPlanner:
    """
    Unified 256-slot (or 128-slot for bridge) v3.3 issue-budget single-bank-per-slot scheduler.
    Enforces:
      - Every scheduled op in Bank b lands strictly on a slot with `owner[s] == b`
      - 2-tier issue budget: Tier 0 keeps DS slots <= 3 VALU+EXP and non-DS slots <= 4 VALU+EXP
        (Tier 1 allows DS slot == 4 only when Tier 0 is full; > 4 is HARD FORBIDDEN!)
      - Strictly <= 1 `v_exp_f32` per slot whenever possible; NEVER > 2 exp, NEVER back-to-back exp!
      - >= 2 WMMA latency gap for `fma->exp`, `exp->add`, `exp->cvt`, and `lsum->lsum`
      - Strict `P` WAR (`cvt >= p_dead`) and `S` WAR (`max(add, cvt) <= s_over - 4`)
    """

    def __init__(
        self,
        owner_bank: list[int],
        prefer_qk_exp: bool = False,
    ) -> None:
        self.n = len(owner_bank)
        self.owner = list(owner_bank)
        self.prefer_qk_exp = prefer_qk_exp
        self.ops: list[list[tuple]] = [[] for _ in range(self.n)]
        self.ds_cnt = [0] * self.n
        self.exp_cnt = [0] * self.n
        self.hval_cnt = [0] * self.n
        self.fma_cnt = [0] * self.n
        self.lval_cnt = [0] * self.n
        self.raw_valu_cnt = [0] * self.n
        self.salu_reserve = [0] * self.n
        self.lsum_slots: dict[tuple[int, int], set[int]] = {}
        self.raw_exp_slots: set[int] = set()
        self.softmax_recs: list[dict] = []
        self.mul_recs: list[dict] = []

    def tot_valu(self, slot: int) -> int:
        return (
            self.exp_cnt[slot]
            + self.hval_cnt[slot]
            + self.lval_cnt[slot]
            + self.raw_valu_cnt[slot]
        )

    def eff_cap(self, slot: int) -> int:
        # Soft target cap: 3 for DS slots, 4 - salu_reserve for non-DS slots
        if self.ds_cnt[slot] > 0:
            return 3
        return max(1, 4 - self.salu_reserve[slot])

    def add_raw(
        self, slot: int, op: tuple, valu_cost: int = 0, exp_cost: int = 0
    ) -> None:
        assert 0 <= slot < self.n, f"Slot {slot} out of range"
        self.ops[slot].append(op)
        b, cat, kind, p = op
        if valu_cost > 0 or exp_cost > 0:
            self.raw_valu_cnt[slot] += valu_cost
            self.exp_cnt[slot] += exp_cost
        elif cat == "raw":
            if kind == "raw_b":
                _, lines_raw = p
                for ln in lines_raw:
                    s = ln.strip()
                    if s.startswith("v_exp_f32"):
                        self.exp_cnt[slot] += 1
                        self.raw_exp_slots.add(slot)
                    elif s.startswith("v_"):
                        self.raw_valu_cnt[slot] += 1
        elif cat in ("lval", "hval"):
            self.raw_valu_cnt[slot] += 1
        elif cat == "exp":
            self.exp_cnt[slot] += 1

    def _remove_fixed(self, slot: int, op: tuple) -> None:
        self.ops[slot].remove(op)
        b, cat, kind, _ = op
        if cat == "ds":
            self.ds_cnt[slot] -= 1
        elif cat == "exp":
            self.exp_cnt[slot] -= 1
        elif cat == "hval":
            self.hval_cnt[slot] -= 1
            if kind == "fma":
                self.fma_cnt[slot] -= 1
        elif cat == "lval":
            self.lval_cnt[slot] -= 1

    def _slot_penalty(self, s: int) -> int:
        v = self.tot_valu(s)
        e = self.exp_cnt[s]
        ne = v - e
        pen = 0
        if v > 4:
            pen += 10000 * (v - 4)
        if e > 2:
            pen += 10000 * (e - 2)
        if s in self.raw_exp_slots and e > 1:
            pen += 5000 * (e - 1)
        if s in (44, 45, 48, 60, 61, 64) and e > 1:
            pen += 2000 * (e - 1)
        if e == 2 and ne < 2:
            pen += 1000 * (2 - ne)
        elif e == 1 and ne == 0 and self.ds_cnt[s] == 0:
            pen += 500
        # Soft TRANS penalty: minimize total 2-EXP slots and steer unavoidable 2-EXP onto 2-DS slots!
        if e == 2:
            if self.ds_cnt[s] >= 2:
                pen += 10
            elif self.ds_cnt[s] == 1:
                pen += 30
            else:
                pen += 60
        if self.prefer_qk_exp and s < 128:
            # For u0: bias Softmax EXPs from PV(0..127) -> QK(128..255) to cut Pre-u0-QK
            # exposed EXPs (151 -> 134) without exceeding 4 VALU/slot or inflating 2-EXP slots!
            pen += 20 * e
        # Soft issue-balance penalty: keep 2-DS slots at <=3 VALU when 0-DS headroom exists!
        if self.ds_cnt[s] >= 2 and v >= 4:
            pen += 20
        return pen

    def add_mul_movable(
        self, slot: int, b: int, op: tuple, min_slot: int = 128
    ) -> None:
        assert slot >= min_slot, (
            f"O_rescale placed at slot {slot} < min_slot {min_slot}"
        )
        self.add_fixed(slot, op)
        self.mul_recs.append({"b": b, "lo": min_slot, "slot": slot, "op": op})

    def repair_schedule(self) -> None:
        """Deterministic constraint-preserving local search guaranteeing
        over4 == 0, exp_max <= 2, and exp->exp == 0 while maintaining all latency/WAR/lsum bounds."""
        by_bank_slots = {
            b: [s for s in range(self.n) if self.owner[s] == b] for b in range(4)
        }

        def _lsum_ok(rec: dict, cand_s: int) -> bool:
            b, lw = rec["b"], rec["lw"]
            for other in self.softmax_recs:
                if other is rec or other["b"] != b or other["lw"] != lw:
                    continue
                if abs(cand_s - other["slots"][3]) < 2:
                    return False
            return True

        def _legal_slots_sm(rec: dict, k: int) -> list[int]:
            sl = rec["slots"]
            b = rec["b"]
            if k == 0:
                lo, hi = rec["lo"], min(sl[1], sl[2]) - 2
            elif k in (1, 2):
                lo, hi = sl[0] + 2, min(sl[3], sl[4]) - 2
            elif k == 3:
                lo, hi = max(sl[1], sl[2]) + 2, rec["hard_hi"]
                return [
                    s for s in by_bank_slots[b] if lo <= s <= hi and _lsum_ok(rec, s)
                ]
            else:
                lo, hi = max(max(sl[1], sl[2]) + 2, rec["p_dead"]), rec["hard_hi"]
            return [s for s in by_bank_slots[b] if lo <= s <= hi]

        def _move_sm(rec: dict, k: int, dst: int) -> None:
            src = rec["slots"][k]
            op = rec["ops"][k]
            self._remove_fixed(src, op)
            self.add_fixed(dst, op)
            rec["slots"][k] = dst

        def _move_mul(mrec: dict, dst: int) -> None:
            src = mrec["slot"]
            op = mrec["op"]
            self._remove_fixed(src, op)
            self.add_fixed(dst, op)
            mrec["slot"] = dst

        # Phase 1: Eliminate ALL hard violations (pen >= 500) with fast 1-op + bounded 2-op shift.
        for _ in range(256):
            hard_bad = [s for s in range(self.n) if self._slot_penalty(s) >= 500]
            if not hard_bad:
                break
            improved = False
            bad_set = set(hard_bad)
            for rec in self.softmax_recs:
                for k in range(5):
                    src = rec["slots"][k]
                    src_bad = src in bad_set
                    best_gain, best_dst = 0, -1
                    for dst in _legal_slots_sm(rec, k):
                        if dst == src or (not src_bad and dst not in bad_set):
                            continue
                        before = self._slot_penalty(src) + self._slot_penalty(dst)
                        _move_sm(rec, k, dst)
                        after = self._slot_penalty(src) + self._slot_penalty(dst)
                        _move_sm(rec, k, src)
                        if before - after > best_gain:
                            best_gain, best_dst = before - after, dst
                    if best_gain > 0:
                        _move_sm(rec, k, best_dst)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            for mrec in self.mul_recs:
                src = mrec["slot"]
                src_bad = src in bad_set
                best_gain, best_dst = 0, -1
                for dst in by_bank_slots[mrec["b"]]:
                    if (
                        dst < mrec["lo"]
                        or dst == src
                        or (not src_bad and dst not in bad_set)
                    ):
                        continue
                    before = self._slot_penalty(src) + self._slot_penalty(dst)
                    _move_mul(mrec, dst)
                    after = self._slot_penalty(src) + self._slot_penalty(dst)
                    _move_mul(mrec, src)
                    if before - after > best_gain:
                        best_gain, best_dst = before - after, dst
                if best_gain > 0:
                    _move_mul(mrec, best_dst)
                    improved = True
                    break
            if improved:
                continue
            for s_bad in hard_bad:
                b = self.owner[s_bad]
                for rec in self.softmax_recs:
                    if rec["b"] != b:
                        continue
                    for k in range(5):
                        if rec["slots"][k] != s_bad:
                            continue
                        for mid in _legal_slots_sm(rec, k):
                            if mid == s_bad:
                                continue
                            for rec2 in self.softmax_recs:
                                if rec2["b"] != b:
                                    continue
                                for k2 in range(5):
                                    if rec2["slots"][k2] != mid:
                                        continue
                                    for dst2 in _legal_slots_sm(rec2, k2):
                                        if dst2 in (mid, s_bad):
                                            continue
                                        before = (
                                            self._slot_penalty(s_bad)
                                            + self._slot_penalty(mid)
                                            + self._slot_penalty(dst2)
                                        )
                                        _move_sm(rec2, k2, dst2)
                                        if mid in _legal_slots_sm(rec, k):
                                            _move_sm(rec, k, mid)
                                            after = (
                                                self._slot_penalty(s_bad)
                                                + self._slot_penalty(mid)
                                                + self._slot_penalty(dst2)
                                            )
                                            if after < before:
                                                improved = True
                                                break
                                            _move_sm(rec, k, s_bad)
                                        _move_sm(rec2, k2, mid)
                                    if improved:
                                        break
                                if improved:
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break

        # Phase 2: Fast soft TRANS optimization (1-op exp moves + 1-for-1 exp<->non-exp swaps)
        # Drops 2-EXP count & steers remaining 2-EXP onto 2-DS slots in <0.2s while preserving hard_pen == 0!
        for _ in range(512 if self.prefer_qk_exp else 128):
            improved = False
            for rec in self.softmax_recs:
                for k in range(5):
                    src = rec["slots"][k]
                    if self._slot_penalty(src) == 0:
                        continue
                    best_gain, best_dst = 0, -1
                    for dst in _legal_slots_sm(rec, k):
                        if dst == src or self.tot_valu(dst) >= 4:
                            continue
                        before = self._slot_penalty(src) + self._slot_penalty(dst)
                        _move_sm(rec, k, dst)
                        after = self._slot_penalty(src) + self._slot_penalty(dst)
                        _move_sm(rec, k, src)
                        if before - after > best_gain:
                            best_gain, best_dst = before - after, dst
                    if best_gain > 0:
                        _move_sm(rec, k, best_dst)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            for mrec in self.mul_recs:
                src = mrec["slot"]
                if self._slot_penalty(src) == 0:
                    continue
                best_gain, best_dst = 0, -1
                for dst in by_bank_slots[mrec["b"]]:
                    if dst < mrec["lo"] or dst == src or self.tot_valu(dst) >= 4:
                        continue
                    before = self._slot_penalty(src) + self._slot_penalty(dst)
                    _move_mul(mrec, dst)
                    after = self._slot_penalty(src) + self._slot_penalty(dst)
                    _move_mul(mrec, src)
                    if before - after > best_gain:
                        best_gain, best_dst = before - after, dst
                if best_gain > 0:
                    _move_mul(mrec, best_dst)
                    improved = True
                    break
            if improved:
                continue
            e2_slots = {s for s in range(self.n) if self.exp_cnt[s] >= 2}
            if self.prefer_qk_exp:
                e2_slots |= {
                    s
                    for s in range(self.n)
                    if self.exp_cnt[s] >= 1 and (self.salu_reserve[s] > 0 or s < 128)
                }
            if not e2_slots:
                break
            nonexp_at: dict[int, list[tuple]] = {}
            for rec2 in self.softmax_recs:
                for k2 in (0, 3, 4):
                    nonexp_at.setdefault(rec2["slots"][k2], []).append(("sm", rec2, k2))
            for mrec in self.mul_recs:
                nonexp_at.setdefault(mrec["slot"], []).append(("mul", mrec, 0))
            for rec in self.softmax_recs:
                for k in (1, 2):
                    src = rec["slots"][k]
                    if src not in e2_slots:
                        continue
                    p_src = self._slot_penalty(src)
                    for dst in _legal_slots_sm(rec, k):
                        if dst == src or dst not in nonexp_at:
                            continue
                        if self.exp_cnt[dst] >= 2:
                            continue
                        if (
                            not self.prefer_qk_exp
                            and self.exp_cnt[dst] == 1
                            and self.ds_cnt[dst] <= self.ds_cnt[src]
                        ):
                            continue
                        for kind2, obj2, k2 in nonexp_at[dst]:
                            if kind2 == "sm":
                                if obj2 is rec or src not in _legal_slots_sm(obj2, k2):
                                    continue
                                before = p_src + self._slot_penalty(dst)
                                _move_sm(rec, k, dst)
                                _move_sm(obj2, k2, src)
                                after = self._slot_penalty(src) + self._slot_penalty(
                                    dst
                                )
                                if after < before:
                                    improved = True
                                    break
                                _move_sm(obj2, k2, dst)
                                _move_sm(rec, k, src)
                            else:
                                if src < obj2["lo"]:
                                    continue
                                before = p_src + self._slot_penalty(dst)
                                _move_sm(rec, k, dst)
                                _move_mul(obj2, src)
                                after = self._slot_penalty(src) + self._slot_penalty(
                                    dst
                                )
                                if after < before:
                                    improved = True
                                    break
                                _move_mul(obj2, dst)
                                _move_sm(rec, k, src)
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break

        # Re-verify EVERY softmax latency / WAR / lsum invariant after repair!
        for rec in self.softmax_recs:
            w_fma, w_e0, w_e1, w_add, w_cvt = rec["slots"]
            e_done = max(w_e0, w_e1)
            assert w_fma >= rec["lo"]
            assert w_e0 >= w_fma + 2 and w_e1 >= w_fma + 2
            assert w_add >= e_done + 2 and w_cvt >= e_done + 2
            assert w_cvt >= rec["p_dead"]
            assert max(w_add, w_cvt) <= rec["s_over"] - 4
            assert max(w_add, w_cvt) <= rec["hard_hi"]
            assert _lsum_ok(rec, w_add), f"lsum gap violated at {w_add}"
        # Re-verify EVERY O_rescale WMMA->VALU spacing invariant after repair!
        for mrec in self.mul_recs:
            assert mrec["slot"] >= mrec["lo"], (
                f"O_rescale WMMA->VALU gap violated: {mrec['slot']} < {mrec['lo']}"
            )

    def add_fixed(self, slot: int, op: tuple) -> None:
        assert 0 <= slot < self.n, f"Slot {slot} out of range"
        b, cat, kind, _ = op
        if b >= 0 and cat != "raw":
            assert self.owner[slot] == b, (
                f"Bank violation at slot {slot}: owner={self.owner[slot]} vs op={b} ({kind})"
            )
        self.ops[slot].append(op)
        if cat == "ds":
            self.ds_cnt[slot] += 1
        elif cat == "exp":
            self.exp_cnt[slot] += 1
        elif cat == "hval":
            self.hval_cnt[slot] += 1
            if kind == "fma":
                self.fma_cnt[slot] += 1
        elif cat == "lval":
            self.lval_cnt[slot] += 1

    def pick_slot(
        self,
        lo: int,
        hi: int,
        b: int,
        cat: str,
        is_fma: bool = False,
        lsum_key: tuple[int, int] | None = None,
    ) -> int:
        cands = [s for s in range(lo, hi + 1) if self.owner[s] == b]
        if lsum_key is not None:
            used = self.lsum_slots.get(lsum_key, set())
            cands = [s for s in cands if all(abs(s - u) >= 2 for u in used)]
        assert cands, f"No slot for bank={b} cat={cat} in [{lo},{hi}] (lsum={lsum_key})"
        if cat == "hval":
            if is_fma:
                # Keep FMA early (s // 16 first) so downstream exp/add/cvt always have wide headroom!
                return min(
                    cands,
                    key=lambda s: (
                        self.tot_valu(s) >= 4,
                        max(0, self.tot_valu(s) - 3),
                        self.tot_valu(s) >= 3,
                        s // 16,
                        0
                        if (
                            self.exp_cnt[s] >= 2
                            and (self.tot_valu(s) - self.exp_cnt[s]) < 2
                        )
                        else 1,
                        0
                        if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s])
                        else 1,
                        self.salu_reserve[s] > 0,
                        self.tot_valu(s),
                        self.fma_cnt[s],
                        s,
                    ),
                )
            return min(
                cands,
                key=lambda s: (
                    self.tot_valu(s) >= 4,
                    0
                    if (
                        self.exp_cnt[s] >= 2
                        and (self.tot_valu(s) - self.exp_cnt[s]) < 2
                    )
                    else 1,
                    max(0, self.tot_valu(s) - 3),
                    0 if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s]) else 1,
                    self.tot_valu(s),
                    s >= 128,
                    self.salu_reserve[s] > 0,
                    self.hval_cnt[s],
                    s,
                ),
            )
        elif cat == "exp":
            allow_qk = True
            if self.prefer_qk_exp:
                qk_free = sum(
                    max(0, 4 - self.tot_valu(x))
                    for x in range(128, self.n)
                    if self.owner[x] == b
                )
                allow_qk = qk_free >= 30

            def key_exp(s: int) -> tuple:
                non_exp = self.tot_valu(s) - self.exp_cnt[s]
                # Strict gfx1250 rule: NEVER >2 EXP, NEVER >4 VALU, NEVER EXP->EXP!
                bad_b2b = self.exp_cnt[s] >= 1 and non_exp < self.exp_cnt[s] + 1
                if self.prefer_qk_exp:
                    return (
                        self.exp_cnt[s] >= 2,
                        self.tot_valu(s) >= 4,
                        max(0, self.tot_valu(s) - 3),
                        s in (44, 45, 48, 60, 61, 64) and self.exp_cnt[s] >= 1,
                        (s >= 128) if not allow_qk else (s < 128),
                        bad_b2b,
                        False,
                        self.exp_cnt[s] >= 1,
                        non_exp == 0,
                        self.tot_valu(s),
                        s,
                    )
                return (
                    self.exp_cnt[s] >= 2,
                    self.tot_valu(s) >= 4,
                    max(0, self.tot_valu(s) - 3),
                    bad_b2b,
                    False,
                    self.exp_cnt[s] >= 1,
                    self.exp_cnt[s] >= 1 and self.ds_cnt[s] < 2,
                    False,
                    s in (44, 45, 48, 60, 61, 64),
                    non_exp == 0,
                    self.tot_valu(s),
                    self.salu_reserve[s] > 0,
                    s,
                )

            return min(cands, key=key_exp)
        else:  # lval
            return min(
                cands,
                key=lambda s: (
                    self.tot_valu(s) >= 4,
                    0
                    if (
                        self.exp_cnt[s] >= 2
                        and (self.tot_valu(s) - self.exp_cnt[s]) < 2
                    )
                    else 1,
                    max(0, self.tot_valu(s) - 3),
                    0 if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s]) else 1,
                    self.tot_valu(s),
                    s >= 128,
                    self.salu_reserve[s] > 0,
                    self.lval_cnt[s],
                    s,
                ),
            )

    def schedule_softmax_subtile(
        self,
        sm: int,
        sn: int,
        lo: int,
        hi: int,
        p_dead_slot: int,
        s_overwrite_slot: int,
    ) -> int:
        h = sn // 8
        b = sm * 2 + h
        s_r = V_S(sm, sn)
        mscl = V_MSCL_B(b)
        la, lb = V_LSUM_A(b), V_LSUM_B(b)
        p_dst = V_P(sm, sn // 2) + (sn & 1) * 4

        hard_hi = min(hi, s_overwrite_slot - 4)
        b_all = [s for s in range(lo, hard_hi + 1) if self.owner[s] == b]
        last_used = lo
        for p in range(4):
            lw = p & 1
            lsum_reg = la if lw == 0 else lb
            used_lw = self.lsum_slots.get((b, lw), set())
            avail_add = [s for s in b_all if all(abs(s - u) >= 2 for u in used_lw)]
            assert avail_add, f"No avail_add for ({sm},{sn}) p={p} b={b}"
            # Prefer a max_add slot that still has < 4 VALU so add/cvt never overflow!
            # Ensure [e_hi+2 .. hard_hi] has >= 2 total free VALU slots (<4) for add + cvt!
            avail_free = [s for s in avail_add if self.tot_valu(s) < 4]
            cvt_free = [s for s in b_all if s >= p_dead_slot and self.tot_valu(s) < 4]
            # Pick highest e_hi such that add has a <4 slot >= e_hi+2 AND cvt has a <4 slot >= max(e_hi+2, p_dead_slot)
            # AND if both would land on the SAME slot s, require tot_valu(s) <= 2!
            best_ehi = None
            for cand_ehi in sorted(set(b_all), reverse=True):
                if cand_ehi < lo + 2:
                    continue
                a_ok = [s for s in avail_free if s >= cand_ehi + 2]
                c_ok = [s for s in cvt_free if s >= max(cand_ehi + 2, p_dead_slot)]
                if not a_ok or not c_ok:
                    continue
                if (
                    len(a_ok) == 1
                    and len(c_ok) == 1
                    and a_ok[0] == c_ok[0]
                    and self.tot_valu(a_ok[0]) > 2
                ):
                    continue
                best_ehi = cand_ehi
                break
            max_add = avail_free[-1] if avail_free else avail_add[-1]
            e_hi = (
                best_ehi
                if best_ehi is not None
                else (min(avail_add[-1], b_all[-1]) - 2)
            )
            b_exp = [s for s in b_all if s <= e_hi]
            assert b_exp, f"No b_exp for ({sm},{sn}) p={p} up to {e_hi}"

            # Ensure w_fma leaves >= 2 free EXP capacity in [w_fma + 2 .. e_hi] (exp_cnt < 2 and tot_valu < 4)
            def _free_exp_after(f_slot: int) -> int:
                return sum(
                    max(0, min(2 - self.exp_cnt[x], 4 - self.tot_valu(x)))
                    for x in b_exp
                    if x >= f_slot + 2
                )

            fma_hi = min(b_exp[-1] - 2, max_add - 16)
            fma_ok = [s for s in b_all if lo <= s <= fma_hi and _free_exp_after(s) >= 2]
            if not fma_ok:
                fma_hi = b_exp[-1] - 2
                fma_ok = [
                    s for s in b_all if lo <= s <= fma_hi and _free_exp_after(s) >= 2
                ]
            if fma_ok:
                fma_hi = fma_ok[-1]
            elif not [s for s in b_all if lo <= s <= fma_hi]:
                fma_hi = lo

            w_fma = self.pick_slot(lo, fma_hi, b, "hval", is_fma=True)
            op_fma = (b, "hval", "fma", (s_r + 2 * p, mscl))
            self.add_fixed(w_fma, op_fma)

            e_lo = w_fma + 2
            w_e0 = self.pick_slot(e_lo, e_hi, b, "exp")
            op_e0 = (b, "exp", "exp", (s_r + 2 * p,))
            self.add_fixed(w_e0, op_e0)
            w_e1 = self.pick_slot(e_lo, e_hi, b, "exp")
            op_e1 = (b, "exp", "exp", (s_r + 2 * p + 1,))
            self.add_fixed(w_e1, op_e1)
            e_done = max(w_e0, w_e1)

            a_lo = e_done + 2
            w_add = self.pick_slot(a_lo, hard_hi, b, "hval", lsum_key=(b, lw))
            op_add = (b, "hval", "add", (lsum_reg, s_r + 2 * p))
            self.add_fixed(w_add, op_add)
            self.lsum_slots.setdefault((b, lw), set()).add(w_add)

            c_lo = max(e_done + 2, p_dead_slot)
            w_cvt = self.pick_slot(c_lo, hard_hi, b, "lval")
            op_cvt = (b, "lval", "cvt", (p_dst + p, s_r + 2 * p, s_r + 2 * p + 1))
            self.add_fixed(w_cvt, op_cvt)

            self.softmax_recs.append(
                {
                    "b": b,
                    "lo": lo,
                    "hard_hi": hard_hi,
                    "p_dead": p_dead_slot,
                    "s_over": s_overwrite_slot,
                    "lw": lw,
                    "slots": [w_fma, w_e0, w_e1, w_add, w_cvt],
                    "ops": [op_fma, op_e0, op_e1, op_add, op_cvt],
                }
            )

            assert w_e0 >= w_fma + 2 and w_e1 >= w_fma + 2
            assert w_add >= e_done + 2 and w_cvt >= e_done + 2
            assert w_cvt >= p_dead_slot, (
                f"P WAR violation: cvt@{w_cvt} < dead@{p_dead_slot}"
            )
            assert max(w_add, w_cvt) <= s_overwrite_slot - 4, "S WAR violation"
            last_used = max(last_used, w_add, w_cvt)
        return last_used

    def schedule_rowmax_pair(
        self,
        m: int,
        n0: int,
        first_h: bool,
        w0: int | tuple[int, int, int, int],
        strict_bank: bool = True,
    ) -> None:
        """Interleave pn0 (w0, w0+2) & pn1 (w0+1, w0+3) using disjoint temps t0..t4 -> 0 tight RAW/WAW!"""
        h = n0 // 8
        b = m * 2 + h
        s0, s1 = V_S(m, n0), V_S(m, n0 + 1)
        rm = V_RM_B(b)
        t0, t1, t2, t3, t4 = [V_RTMP(b, i) for i in range(5)]
        add_fn = self.add_fixed if strict_bank else self.add_raw
        if isinstance(w0, int):
            sl0, sl1, sl2, sl3 = w0, w0 + 1, w0 + 2, w0 + 3
        else:
            sl0, sl1, sl2, sl3 = w0
            assert sl2 >= sl0 + 2 and sl3 >= sl1 + 2, f"RowMax RAW gap too tight: {w0}"
        add_fn(sl0, (b, "lval", "max3", (t0, s0 + 0, s0 + 1, s0 + 2)))
        add_fn(sl0, (b, "lval", "max3", (t1, s0 + 3, s0 + 4, s0 + 5)))
        if first_h:
            add_fn(sl0, (b, "lval", "max2", (rm, s0 + 6, s0 + 7)))
        else:
            add_fn(sl0, (b, "lval", "max3", (rm, s0 + 6, s0 + 7, rm)))
        add_fn(sl1, (b, "lval", "max3", (t3, s1 + 0, s1 + 1, s1 + 2)))
        add_fn(sl1, (b, "lval", "max3", (t4, s1 + 3, s1 + 4, s1 + 5)))
        add_fn(sl2, (b, "lval", "max3", (rm, rm, t0, t1)))
        add_fn(sl2, (b, "lval", "max3", (t2, s1 + 6, s1 + 7, t3)))
        add_fn(sl3, (b, "lval", "max3", (rm, rm, t2, t4)))


def _plan_steady_u_step(
    v_stage: int,
    k_stage: int,
    lbl: str,
    is_u0: bool,
) -> StrictSlotPlanner:
    k_refill_stage = 1 - k_stage
    v_next_stage = 1 - v_stage
    lds_sgpr = S_MY_LDS_U0 if is_u0 else S_MY_LDS_U1
    _ = k_refill_stage

    pk_order = [4, 0, 5, 1, 6, 2, 7, 3]
    g_order = [4, 0, 5, 1, 6, 2, 7, 3]
    d_std = [0, 1, 2, 3, 4, 5, 6, 7]
    pk_step = {pk: st for st, pk in enumerate(pk_order)}
    g_step = {g: st for st, g in enumerate(g_order)}

    owner = [-1] * 256
    # --- EXACT 64/64/64/64 symmetric 8-slot bank owner for continuous 256-slot 1-DS/slot ring ---
    for st in range(8):
        pat = ([3] * 8 + [0] * 8) if (st & 1) == 0 else ([1] * 8 + [2] * 8)
        for i, b in enumerate(pat):
            owner[st * 16 + i] = b
            owner[128 + st * 16 + i] = b

    assert [owner.count(b) for b in range(4)] == [64, 64, 64, 64], (
        f"Unbalanced owner: {[owner.count(b) for b in range(4)]}"
    )

    pl = StrictSlotPlanner(owner, prefer_qk_exp=is_u0)

    # --- 1. Fixed 1-DS/slot 24-in-flight FIFO ds_load schedule (100% bank-matched & WAR-safe!) ---
    half16_off = 16 * V_STRIDE_BYTES

    def _add_v_half_1ds(
        slot_base: int, target_st: int, half_idx: int, v_st: int
    ) -> None:
        tbuf = target_st & 1
        tpk = pk_order[target_st]
        nh = tpk // 4
        base_off = (tpk % 4) * 32 * V_STRIDE_BYTES
        d_list = d_std[half_idx * 4 : half_idx * 4 + 4]
        b_v = tbuf * 2 + half_idx
        v_addr = V_V_ADDR_B(b_v, v_st * 2 + nh)
        for idx, d in enumerate(d_list):
            dst = V_VBUF(tbuf, d)
            pl.add_fixed(
                slot_base + idx * 2 + 0,
                (b_v, "ds", "ds_v", (dst, v_addr, base_off + d * 32)),
            )
            pl.add_fixed(
                slot_base + idx * 2 + 1,
                (b_v, "ds", "ds_v", (dst + 4, v_addr, base_off + half16_off + d * 32)),
            )

    def _add_k_half_1ds(slot_base: int, target_st: int, half_idx: int) -> None:
        tbuf = target_st & 1
        tg = g_order[target_st]
        nh = tg // 4
        r_base = (tg % 4) * 2
        for idx in range(4):
            kkc = half_idx * 2 + (idx // 2)
            ksub = idx & 1
            dst = V_KBUF(tbuf, ksub, kkc)
            b_k = dst >> 8
            addr = V_K_ADDR_B(b_k, k_stage * 2 + nh)
            row_off = (r_base + ksub) * 16 * K_STRIDE_BYTES
            pl.add_fixed(
                slot_base + idx * 2 + 0,
                (b_k, "ds", "ds_k", (dst, addr, row_off + kkc * 64)),
            )
            pl.add_fixed(
                slot_base + idx * 2 + 1,
                (b_k, "ds", "ds_k", (dst + 4, addr, row_off + kkc * 64 + 32)),
            )

    # Continuous 256-slot 1-DS/slot 24-in-flight ring (ZERO 2-DS bursts, ZERO empty DS slots!):
    for st in range(6):
        _add_v_half_1ds(st * 16 + 0, st + 1, 1, v_stage)
        _add_v_half_1ds(st * 16 + 8, st + 2, 0, v_stage)
    _add_v_half_1ds(6 * 16 + 0, 7, 1, v_stage)
    _add_k_half_1ds(6 * 16 + 8, 0, 0)
    _add_k_half_1ds(7 * 16 + 0, 0, 1)
    _add_k_half_1ds(7 * 16 + 8, 1, 0)

    for st in range(6):
        _add_k_half_1ds(128 + st * 16 + 0, st + 1, 1)
        _add_k_half_1ds(128 + st * 16 + 8, st + 2, 0)
    _add_k_half_1ds(128 + 6 * 16 + 0, 7, 1)
    _add_v_half_1ds(128 + 6 * 16 + 8, 0, 0, v_next_stage)
    _add_v_half_1ds(128 + 7 * 16 + 0, 0, 1, v_next_stage)
    _add_v_half_1ds(128 + 7 * 16 + 8, 1, 0, v_next_stage)

    _schedule_4wave_tdm_symmetric(
        pl, slot_issue=152, lds_sgpr=lds_sgpr, adv_slots=(169, 185), lbl=lbl
    )

    pl.schedule_rowmax_pair(1, 14, False, 0, strict_bank=True)
    pl.add_raw(
        4,
        (
            3,
            "raw",
            "raw_b",
            (
                3,
                [
                    f"v_mov_b32 v{V_LSUM_A(3) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_A(3) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        5,
        (
            3,
            "raw",
            "raw_b",
            (
                3,
                [
                    f"v_mov_b32 v{V_LSUM_B(3) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_B(3) + 1) & 255}, 0",
                ],
            ),
        ),
    )

    pl.schedule_rowmax_pair(0, 6, False, 8, strict_bank=True)
    pl.add_raw(
        12,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: em.v_max_num(V_RM_B(0), V_RM_B(0), V_RM_B(1)),
        ),
        valu_cost=1,
    )
    pl.add_raw(
        12,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_mov_b32 v{V_LSUM_A(0) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_A(0) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        13,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_permlanex16_b32 v{V_TMP0 & 255}, v{V_RM_B(0) & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
                    f"v_mov_b32 v{V_LSUM_B(0) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_B(0) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        14,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_max_num_f32 v{V_RM_B(0) & 255}, v{V_RM_B(0) & 255}, v{V_TMP0 & 255}",
                    f"v_max_num_f32 v{V_TMP0 & 255}, v{V_M0 & 255}, v{V_RM_B(0) & 255}",
                    f"v_sub_f32 v{V_TMP1 & 255}, v{V_M0 & 255}, v{V_TMP0 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        15,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_mov_b32 v{V_M0 & 255}, v{V_TMP0 & 255}",
                    f"v_mul_f32_e32 v{V_MSCL_B(0) & 255}, s{S_NEG_SCALE}, v{V_TMP0 & 255}",
                    f"v_mul_f32_e32 v{V_TMP1 & 255}, s{S_SCALE}, v{V_TMP1 & 255}",
                ],
            ),
        ),
    )

    pl.add_raw(
        16,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_mov_b32 v{V_LSUM_A(1) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_A(1) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        16,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: (
                em.v_mov_v(V_MSCL_B(1), V_MSCL_B(0)),
                em.v_mov_v(V_MSCL_B(1) + 1, V_MSCL_B(0)),
            ),
        ),
        valu_cost=2,
    )
    pl.add_raw(
        17,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_mov_b32 v{V_LSUM_B(1) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_B(1) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        17,
        (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_MSCL_B(0) + 1, V_MSCL_B(0))),
        valu_cost=1,
    )

    pl.schedule_rowmax_pair(1, 6, False, 24, strict_bank=True)
    pl.add_raw(
        28,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: em.v_max_num(V_RM_B(2), V_RM_B(2), V_RM_B(3)),
        ),
        valu_cost=1,
    )
    pl.add_raw(
        28,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_mov_b32 v{V_LSUM_A(2) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_A(2) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        29,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_permlanex16_b32 v{V_B2_TMP0 & 255}, v{V_RM_B(2) & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
                    f"v_mov_b32 v{V_LSUM_B(2) & 255}, 0",
                    f"v_mov_b32 v{(V_LSUM_B(2) + 1) & 255}, 0",
                ],
            ),
        ),
    )
    pl.add_raw(
        30,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_max_num_f32 v{V_RM_B(2) & 255}, v{V_RM_B(2) & 255}, v{V_B2_TMP0 & 255}",
                    f"v_max_num_f32 v{V_B2_TMP0 & 255}, v{V_M1 & 255}, v{V_RM_B(2) & 255}",
                    f"v_sub_f32 v{V_B2_TMP1 & 255}, v{V_M1 & 255}, v{V_B2_TMP0 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        31,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_mov_b32 v{V_M1 & 255}, v{V_B2_TMP0 & 255}",
                    f"v_mul_f32_e32 v{V_MSCL_B(2) & 255}, s{S_NEG_SCALE}, v{V_B2_TMP0 & 255}",
                    f"v_mul_f32_e32 v{V_B2_TMP1 & 255}, s{S_SCALE}, v{V_B2_TMP1 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        32,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: (
                em.v_mov_v(V_MSCL_B(2) + 1, V_MSCL_B(2)),
                em.v_mov_v(V_MSCL_B(3), V_MSCL_B(2)),
                em.v_mov_v(V_MSCL_B(3) + 1, V_MSCL_B(2)),
            ),
        ),
        valu_cost=3,
    )

    pl.add_raw(
        40,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_exp_f32 v{V_RSC_B(0) & 255}, v{V_TMP1 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        44,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_mul_f32 v{V_L0 & 255}, v{V_L0 & 255}, v{V_RSC_B(0) & 255}",
                    f"v_mov_b32 v{(V_RSC_B(0) + 1) & 255}, v{V_RSC_B(0) & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        45,
        (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_RSC_B(1), V_RSC_B(0))),
        valu_cost=1,
    )
    pl.add_raw(
        48,
        (
            1,
            "raw",
            "raw_b",
            (
                1,
                [
                    f"v_mov_b32 v{(V_RSC_B(1) + 1) & 255}, v{V_RSC_B(1) & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        56,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_exp_f32 v{V_RSC_B(2) & 255}, v{V_B2_TMP1 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        60,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_mul_f32 v{V_L1 & 255}, v{V_L1 & 255}, v{V_RSC_B(2) & 255}",
                    f"v_mov_b32 v{(V_RSC_B(2) + 1) & 255}, v{V_RSC_B(2) & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        61,
        (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_RSC_B(3), V_RSC_B(2))),
        valu_cost=1,
    )
    pl.add_raw(
        64,
        (
            3,
            "raw",
            "raw_b",
            (
                3,
                [
                    f"v_mov_b32 v{(V_RSC_B(3) + 1) & 255}, v{V_RSC_B(3) & 255}",
                ],
            ),
        ),
    )

    rm_plan = [
        (0, 4, True, 128 + 1 * 16 + 4),
        (1, 4, True, 128 + 2 * 16 + 0),
        (0, 0, True, 128 + 2 * 16 + 8),
        (1, 0, True, 128 + 3 * 16 + 8),
        (0, 5, False, 128 + 3 * 16 + 4),
        (1, 5, False, 128 + 4 * 16 + 0),
        (0, 1, False, 128 + 4 * 16 + 12),
        (1, 1, False, 128 + 5 * 16 + 8),
        (0, 6, False, 128 + 5 * 16 + 4),
        (1, 6, False, 128 + 6 * 16 + 0),
        (0, 2, False, 128 + 6 * 16 + 8),
        (1, 2, False, 128 + 7 * 16 + 8),
        (0, 7, False, 128 + 7 * 16 + 4),
    ]
    for rm_m, rm_g, first_h, w0 in rm_plan:
        pl.schedule_rowmax_pair(rm_m, 2 * rm_g, first_h, w0, strict_bank=True)

    pl.add_fixed(231, (3, "hval", "add", (V_LSUM_A(3), V_LSUM_B(3))))
    pl.add_fixed(215, (1, "hval", "add", (V_LSUM_A(1), V_LSUM_B(1))))
    pl.add_fixed(235, (0, "hval", "add", (V_LSUM_A(0), V_LSUM_B(0))))
    pl.add_fixed(251, (2, "hval", "add", (V_LSUM_A(2), V_LSUM_B(2))))
    pl.add_raw(
        236,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: em.v_pk_add(V_LSUM_A(0), V_LSUM_A(0), V_LSUM_A(1)),
        ),
        valu_cost=1,
    )
    pl.add_raw(
        237,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_add_f32 v{V_TMP0 & 255}, v{V_LSUM_A(0) & 255}, v{(V_LSUM_A(0) + 1) & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        238,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_permlanex16_b32 v{V_TMP1 & 255}, v{V_TMP0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
                ],
            ),
        ),
    )
    pl.add_raw(
        239,
        (
            0,
            "raw",
            "raw_b",
            (
                0,
                [
                    f"v_add_f32 v{V_TMP0 & 255}, v{V_TMP0 & 255}, v{V_TMP1 & 255}",
                    f"v_add_f32 v{V_L0 & 255}, v{V_L0 & 255}, v{V_TMP0 & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        252,
        (
            -1,
            "raw",
            "raw_x",
            lambda em: em.v_pk_add(V_LSUM_A(2), V_LSUM_A(2), V_LSUM_A(3)),
        ),
        valu_cost=1,
    )
    pl.add_raw(
        253,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_add_f32 v{V_B2_TMP0 & 255}, v{V_LSUM_A(2) & 255}, v{(V_LSUM_A(2) + 1) & 255}",
                ],
            ),
        ),
    )
    pl.add_raw(
        254,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_permlanex16_b32 v{V_B2_TMP1 & 255}, v{V_B2_TMP0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
                ],
            ),
        ),
    )
    pl.add_raw(
        255,
        (
            2,
            "raw",
            "raw_b",
            (
                2,
                [
                    f"v_add_f32 v{V_B2_TMP0 & 255}, v{V_B2_TMP0 & 255}, v{V_B2_TMP1 & 255}",
                    f"v_add_f32 v{V_L1 & 255}, v{V_L1 & 255}, v{V_B2_TMP0 & 255}",
                ],
            ),
        ),
    )

    hi_caps = {0: 234, 2: 250, 1: 214, 3: 230}
    lo_starts = {0: 40, 1: 18, 2: 56, 3: 33}

    # --- 6. Schedule 16-tile Softmax FIRST (tightest deadlines) ---
    all_ns = [8, 9, 0, 1, 10, 11, 2, 3, 12, 13, 4, 5, 14, 15, 6, 7]
    max_soft_by_half = {0: 0, 1: 0}
    for sn in all_ns:
        p_dead = (pk_step[sn // 2] + 1) * 16 + 2
        s_over = 128 + g_step[sn // 2] * 16
        for sm in (0, 1):
            b = sm * 2 + (sn // 8)
            hi_cap = hi_caps[b]
            lo_s = lo_starts[b]
            lu = pl.schedule_softmax_subtile(
                sm, sn, lo_s, hi_cap, p_dead_slot=p_dead, s_overwrite_slot=s_over
            )
            max_soft_by_half[sn // 8] = max(max_soft_by_half[sn // 8], lu)

    assert max_soft_by_half[0] <= max(hi_caps[0], hi_caps[2]), (
        f"h=0 softmax too late: {max_soft_by_half[0]}"
    )
    assert max_soft_by_half[1] <= max(hi_caps[1], hi_caps[3]), (
        f"h=1 softmax too late: {max_soft_by_half[1]}"
    )

    # --- 7. Place QK O_rescale (16 v_pk_mul per bank in 128..255) into remaining QK headroom ---
    for b in range(4):
        rm_m, rm_h = b // 2, b & 1
        rsc = V_RSC_B(b)
        for d_loc in range(4):
            # Last PV WMMA writing O(rm_m, rm_h*4 + d_loc) is in st=7 at slot:
            #   112 + rm_h*8 + rm_m*4 + d_loc; require >= 4 WMMA slots (>= 32c > 24c RAW:WMMA->VALU).
            last_pv_slot = 7 * 16 + rm_h * 8 + rm_m * 4 + d_loc
            min_slot = max(128, last_pv_slot + 4)
            b_qk = [s for s in range(min_slot, 256) if owner[s] == b]
            base = V_O(rm_m, rm_h * 4 + d_loc)
            for p in range(0, 8, 2):
                w = min(
                    b_qk,
                    key=lambda s: (
                        pl.tot_valu(s) >= 4,
                        0
                        if (pl.exp_cnt[s] >= 2 and (pl.tot_valu(s) - pl.exp_cnt[s]) < 2)
                        else 1,
                        max(0, pl.tot_valu(s) - 3),
                        0 if pl.exp_cnt[s] > (pl.tot_valu(s) - pl.exp_cnt[s]) else 1,
                        pl.tot_valu(s) >= pl.eff_cap(s),
                        pl.salu_reserve[s] > 0,
                        pl.tot_valu(s) + (1 if pl.ds_cnt[s] > 0 else 0),
                        -s,
                    ),
                )
                pl.add_mul_movable(
                    w, b, (b, "hval", "mul", (base + p, rsc)), min_slot=min_slot
                )

    pl.repair_schedule()

    # Audit planner caps for BOTH u0 and u1 (fail closed if any slot overflows).
    over4 = [
        (s, pl.tot_valu(s), pl.exp_cnt[s], pl.ds_cnt[s])
        for s in range(256)
        if pl.tot_valu(s) > 4
    ]
    ds_eq4 = [s for s in range(256) if pl.ds_cnt[s] > 0 and pl.tot_valu(s) == 4]
    exp_gt1 = [
        (s, pl.exp_cnt[s], pl.tot_valu(s), pl.ds_cnt[s])
        for s in range(256)
        if pl.exp_cnt[s] > 1
    ]
    exp_gt2 = [
        (s, pl.exp_cnt[s], pl.tot_valu(s)) for s in range(256) if pl.exp_cnt[s] > 2
    ]
    assert not over4, (
        f"Planner ({lbl}): {len(over4)} slots exceeded 4 VALU: {over4[:10]}"
    )
    assert not exp_gt2, (
        f"Planner ({lbl}): {len(exp_gt2)} slots exceeded 2 EXP: {exp_gt2[:10]}"
    )
    print(
        f"  Planner ({lbl}): over4={len(over4)}, ds_eq4={len(ds_eq4)}/128, exp_gt1={len(exp_gt1)}"
    )
    return pl


def emit_steady_u_step(
    e: AsmEmitter,
    v_stage: int,
    k_stage: int,
    lbl: str,
    is_u0: bool,
    pl: StrictSlotPlanner | None = None,
) -> None:
    """
    Unified 256-WMMA v3.9 Continuous 1-DS/slot Ring Steady Unroll Step (PV[0..127] + QK[128..255]):
      - EXACT 1 DS/slot across ALL 256/256 slots (0 2-DS bursts, 0 empty DS slots, 0 s_wait_dscnt 0x0)!
      - EXACT 64/64/64/64 bank symmetry: even st = [3]*8+[0]*8, odd st = [1]*8+[2]*8!
      - Split WG barrier signaled at PV st=7 and waited at QK st=1 i=0 (plus optional cluster sync
        wait in u0); PV st=5/6 drains tensorcnt and synchronizes v_next_stage.
      - ALL WMMA->v_max3 RAW distances >= 8 WMMAs (0 WMMA latency stalls)!
      - Balanced PV+QK Softmax/EXP spread (over4=0, exp->exp=0)!
    """
    k_refill_stage = 1 - k_stage
    v_next_stage = 1 - v_stage
    e.comment(
        f"=== Steady v3.9 Continuous 1-DS Ring (w32) v={v_stage} k={k_stage} "
        f"k_refill={k_refill_stage} v_nxt={v_next_stage} is_u0={is_u0} ({lbl}) ==="
    )
    if pl is None:
        pl = _plan_steady_u_step(
            v_stage=v_stage,
            k_stage=k_stage,
            lbl=lbl,
            is_u0=is_u0,
        )
    pk_order = [4, 0, 5, 1, 6, 2, 7, 3]
    g_order = [4, 0, 5, 1, 6, 2, 7, 3]
    d_std = [0, 1, 2, 3, 4, 5, 6, 7]

    # --- Emit PV (slots 0..127): Continuous 1-DS/slot ring, ZERO s_wait_dscnt 0x0! ---
    for st in range(8):
        cur_buf = st & 1
        pk = pk_order[st]
        md_seq = (
            [(0, d) for d in d_std[:4]]
            + [(1, d) for d in d_std[:4]]
            + [(0, d) for d in d_std[4:]]
            + [(1, d) for d in d_std[4:]]
        )

        for i, (m, d) in enumerate(md_seq):
            if i == 0 or i == 8:
                e.raw("s_wait_dscnt 0x10")
            if st == 7 and i == 8:
                e.raw("s_barrier_signal -1")
            # Early split cluster-sync signal in u0 (92 WMMAs = ~736 cyc before QK st=1 i=0 wait!)
            if is_u0 and st == 3 and i == 4:
                emit_cluster_sync_signal(e, f"{lbl}_csig")
            if st == 5 and i == 8:
                e.raw("s_wait_tensorcnt 0x0")
                e.raw("s_barrier_signal -1")
            elif st == 6 and i == 8:
                e.raw("s_barrier_wait -1")
            e.wmma(V_O(m, d), V_VBUF(cur_buf, d), V_P(m, pk), V_O(m, d))
            _emit_v3_slot_ops(e, pl.ops[st * 16 + i])

    # --- Emit QK (slots 128..255): Continuous 1-DS/slot ring, split barrier wait at st=1 i=0, ZERO s_wait_dscnt 0x0! ---
    if is_u0:
        # Direct entry from t=0 fast-path bridge (zero instructions added to steady u0!).
        e.label(".L_steady_u0_qk")
    for st in range(8):
        cur_buf = st & 1
        g = g_order[st]
        n0, n1 = 2 * g, 2 * g + 1
        m_seq = [0, 1]
        for i in range(16):
            if i == 0 or i == 8:
                e.raw("s_wait_dscnt 0x10")
            if st == 1 and i == 0:
                e.raw("s_barrier_wait -1")
                if is_u0:
                    emit_cluster_sync_wait(e, f"{lbl}_cwait")
            kc = i // 4
            m = m_seq[(i >> 1) & 1]
            sub = i & 1
            n = n0 if sub == 0 else n1
            e.wmma(
                V_S(m, n),
                V_KBUF(cur_buf, sub, kc),
                V_Q(m, kc),
                None if kc == 0 else V_S(m, n),
            )
            _emit_v3_slot_ops(e, pl.ops[128 + st * 16 + i])


def emit_steady_exit_drain_common(e: AsmEmitter) -> None:
    """
    Unified dynamic-stage steady exit drain (Input: S_SUB_STAGE = curr_stage = S_TILE_IDX & 1):
      - Fast path (S_TILE_IDX == S_NUM_TILES - 1; 100% aligned Dense & aligned Causal):
        skips emit_restore_4wave_steady_tdm and .L_masked_loop entirely!
        Finishes S(N-1) RowMax/Mask -> SoftmaxState -> PV(N-2)+Soft(N-1) -> waits Wave 2/3 V(N-1) -> .L_sub_cold_pv_nosoft!
      - Fallback path (unaligned Sk or SWA with >=2 right-masked tiles): restores uniform 4-wave
        descriptors, finishes PV(t-1)+Soft(t), issues V(t+1), and enters right-masked loop.
    """
    e.comment("=== Unified Dynamic-Stage Steady 1-Step Exit Drain ===")
    emit_wsm_set(e, 0)
    e.reset_msb(0x00)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_cmp_eq_i32 s{S_TILE_IDX}, s{S_TMP0}")
    e.raw("s_cbranch_scc1 .L_steady_exit_final")
    emit_restore_4wave_steady_tdm(e, ".L_ex_rest")

    e.raw(f"s_mov_b32 s{S_TMP1}, 0")
    e.raw("s_branch .L_sub_ex_rm_tail")
    e.label(".L_exrm_ret_0")
    e.raw(f"s_mov_b32 s{S_TMP1}, 2")
    e.raw("s_branch .L_sub_soft_state_update")
    e.label(".L_ssu_ret_2")

    e.raw(f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1")  # nxt_stage
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_pv_soft")
    e.label(".L_cpv_ret_1")

    e.raw("s_wait_tensorcnt 0x0")
    emit_cluster_or_wg_barrier(e)
    emit_tdm_issue_pair_dyn(e, False, S_SUB_STAGE, ".L_ex_vprefA")
    emit_advance_tile(e)
    e.raw("s_branch .L_enter_right_masked")

    e.label(".L_steady_exit_final")
    e.comment(
        "=== Fast Final Steady Exit (S_TILE_IDX == N-1; aligned Dense & Causal) ==="
    )
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc0 .L_exf_mask")
    emit_rowmax_tile(e, 1, 14, first=False)
    emit_rowmax_tile(e, 1, 15, first=False)
    emit_rowmax_tile(e, 0, 6, first=False)
    emit_rowmax_tile(e, 0, 7, first=False)
    emit_rowmax_tile(e, 1, 6, first=False)
    emit_rowmax_tile(e, 1, 7, first=False)
    e.label(".L_mask_ret_2")
    e.msb = None
    emit_softmax_update_state_cold(e, is_first_tile=False)

    e.raw(f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1")  # stage(N-2) for PV(N-2)
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_cold_pv_soft")
    e.label(".L_cpv_ret_2")

    # Wait for Wave 2,3's V(N-1) TDM (issued in final steady iter, overlapped with PV(N-2)+Soft(N-1))!
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(
        f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1"
    )  # stage(N-1) for final PV(N-1)
    e.raw("s_branch .L_sub_cold_pv_nosoft")
    e.label(".L_exf_mask")
    e.msb = None
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 2")
    e.raw("s_branch .L_shared_mask_rowmax")


# ---------------------------------------------------------------------------
# Full M128xN256 occ=1 hc4 Mainloop Assembly
# ---------------------------------------------------------------------------


def build_mainloop_asm() -> str:
    e = AsmEmitter(max_vgprs=1024, scale_sreg=S_SCALE, scale_in_src0=False)
    pl_u0 = _plan_steady_u_step(
        v_stage=1,
        k_stage=1,
        lbl=".L_st_u0",
        is_u0=True,
    )
    # CK compiles qr_tdm_asm TUs with -amdgpu-expert-scheduling-mode (WSM=2 at kernel entry).
    # Drop to hardware-tracked WSM=0 before the prologue so non-steady code has zero RAW hazards.
    emit_wsm_set(e, 0)
    e.reset_msb(0x00)

    e.comment("==================================================================")
    e.comment("Prologue: Overlapped Q + K0 + V0 TDM, compute addrs, zero O, load Q_reg")
    e.comment("==================================================================")
    e.raw(f"s_mov_b32 s{S_BR_ADDR}, %[br]")
    e.raw(f"s_mov_b32 s{S_PERM_LO}, 0x76543210")
    e.raw(f"s_mov_b32 s{S_PERM_HI}, 0xfedcba98")
    e.raw(f"s_mov_b32 s{S_NEG_INF}, 0xFF800000")
    e.raw(f"s_mov_b32 s{S_ONE_F32}, 0x3F800000")

    e.raw(f"v_and_b32 v{V_LANE}, 31, %[tid]")
    e.raw(f"v_lshrrev_b32 v{V_WAVE_ID}, 5, %[tid]")
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cselect_b32 s{S_IS_WAVE0}, 1, 0")
    # Outer 2-pass Q-tile loop (tg_div=2): Pass 0 reads bridge at LDS_BRIDGE (+0);
    # when DQ_META.has_pass1 == 1, Pass 0 issues O TDM + optional LSE + cluster/WG sync
    # in-kernel, advances S_BR_ADDR to LDS_BRIDGE + BR_PASS1_OFFSET (+1280), and loops back.
    e.label(".L_qpass_loop")
    e.reset_msb(0x00)

    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_BR_ADDR}")
    br_buf = V_S(0, 0)
    for idx, off in enumerate(_BR_LOAD_BLOCKS):
        e.ds_load_b128(br_buf + idx * 4, V_TMP0, off)
    e.raw("s_wait_dscnt 0x0")

    k_g0_v = _br_vslot(br_buf, BR_K_G0)
    k_g1_v = _br_vslot(br_buf, BR_K_G1)
    v_g0_v = _br_vslot(br_buf, BR_V_G0)
    v_g1_v = _br_vslot(br_buf, BR_V_G1)
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{k_g0_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{k_g1_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{k_g1_v + 4 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{v_g0_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{v_g1_v + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{v_g1_v + 4 + i}")

    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_LO}, v{_br_vslot(br_buf, BR_K_STEP_LO)}")
    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_HI}, v{_br_vslot(br_buf, BR_K_STEP_HI)}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_LO}, v{_br_vslot(br_buf, BR_V_STEP_LO)}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_HI}, v{_br_vslot(br_buf, BR_V_STEP_HI)}")

    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{_br_vslot(br_buf, BR_K_START)}")  # k_start
    e.raw(f"v_readfirstlane_b32 s{S_SEQLEN_K}, v{_br_vslot(br_buf, BR_SEQLEN_K)}")
    e.raw(f"v_readfirstlane_b32 s{S_SMEM_BASE}, v{_br_vslot(br_buf, BR_SMEM_BASE)}")
    e.raw(f"s_sub_co_i32 s{S_K_REM}, s{S_SEQLEN_K}, s{S_TMP0}")
    e.raw(f"s_mov_b32 s{S_V_REM}, s{S_K_REM}")
    e.raw(
        f"s_lshr_b32 s{S_MY_STEP2_LO}, s{S_K_REM}, 8"
    )  # full_256_tiles (before K0/V0 advance!)
    e.raw(f"s_mov_b32 s{S_K_TILE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_TMP0}, 128")

    # Q TDM (-> disjoint LDS_Q) is already in flight (Pass 0 fired at start of C++ setup;
    # Pass 1 fired at start of Pass 0 .L_sub_cold_pv_nosoft alongside non-blocking Wave-2 O0 TDM).
    # Early 4-wave parallel K0 + V0 TDM issue (W0=K0.h0, W2=V0.h0; W1=K0.h1, W3=V0.h1), keeping
    # all 4 waves' K/V descriptors and REM in exact lockstep. On hc1 (!HasClusterSync) Pass 1,
    # K1(0).h0/h1 were already hoisted into Pass 0 .L_epi_p0_done so W0/W1 skip re-firing!
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{V_WAVE_ID}")
    e.raw(f"s_mov_b32 s{S_TMP2}, s{S_TMP1}")
    e.raw("// @NOCSYNC_BEGIN")
    e.raw(f"s_add_co_u32 s{S_TMP3}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"s_cmp_eq_u32 s{S_BR_ADDR}, s{S_TMP3}")
    e.raw(f"s_cselect_b32 s{S_TMP2}, s{S_TMP1}, 4")
    e.raw("// @NOCSYNC_END")
    for idx, (k_slot, v_slot, kw, vw) in enumerate(((0, 0, 0, 2), (1, 1, 1, 3))):
        e.raw(f"s_cmp_le_i32 s{S_K_REM}, 0")
        e.raw("s_cbranch_scc1 .L_prime_kv0_done")
        e.raw(f"s_add_co_u32 s{S_K_G0 + 1}, s{S_SMEM_BASE}, {LDS_K[k_slot]}")
        e.raw(f"s_add_co_u32 s{S_V_G0 + 1}, s{S_SMEM_BASE}, {LDS_V[v_slot]}")
        e.raw(f"s_cmp_eq_u32 s{S_TMP2}, {kw}")
        e.raw(f"s_cbranch_scc0 .L_prime_k0_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{S_K_G0}:{S_K_G0 + 3}], s[{S_K_G1}:{S_K_G1 + 7}]")
        e.label(f".L_prime_k0_s{idx}_skip")
        e.raw(f"s_cmp_eq_u32 s{S_TMP1}, {vw}")
        e.raw(f"s_cbranch_scc0 .L_prime_v0_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{S_V_G0}:{S_V_G0 + 3}], s[{S_V_G1}:{S_V_G1 + 7}]")
        e.label(f".L_prime_v0_s{idx}_skip")
        e.raw(f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_K_STEP_LO}")
        e.raw(f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_K_STEP_HI}")
        e.raw(f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{S_K_REM}, s{S_K_REM}, 128")
        e.raw(f"s_add_co_u32 s{S_V_G0 + 2}, s{S_V_G0 + 2}, s{S_V_STEP_LO}")
        e.raw(f"s_add_co_ci_u32 s{S_V_G0 + 3}, s{S_V_G0 + 3}, s{S_V_STEP_HI}")
        e.raw(f"s_sub_co_u32 s{S_V_G1 + 2}, s{S_V_G1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{S_V_G1 + 3}, s{S_V_G1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{S_V_REM}, s{S_V_REM}, 128")
    e.label(".L_prime_kv0_done")

    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{_br_vslot(br_buf, BR_NUM_TILES)}")
    e.raw(f"v_readfirstlane_b32 s{S_NUM_LEFT}, v{_br_vslot(br_buf, BR_NUM_LEFT_MASK)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{_br_vslot(br_buf, BR_NUM_STEADY)}")
    e.raw(f"s_add_co_i32 s{S_STEADY_END}, s{S_NUM_LEFT}, s{S_TMP1}")

    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{_br_vslot(br_buf, BR_Q_ORIGIN)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v{_br_vslot(br_buf, BR_LEFT_MASK_OFF)}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v{_br_vslot(br_buf, BR_RIGHT_MASK_OFF)}")

    e.raw(f"v_readfirstlane_b32 s{S_SCALE}, v{_br_vslot(br_buf, BR_SCALE_LOG2E)}")
    e.raw(f"s_mov_b32 s{S_SCALE_HI}, s{S_SCALE}")
    e.raw(f"v_readfirstlane_b32 s{S_CSYNC_MASK}, v{_br_vslot(br_buf, BR_CSYNC_MASK)}")
    e.raw(f"s_xor_b32 s{S_NEG_SCALE}, s{S_SCALE}, 0x80000000")

    # Default fallback S_STEADY_LIM = min(S_STEADY_END - 1, min(S_NUM_TILES, full_256_tiles) - 2).
    # When aligned (S_NUM_TILES <= full_256_tiles) AND at most 1 right-masked tile
    # (S_STEADY_END >= S_NUM_TILES - 1), extend steady to S_STEADY_LIM = S_NUM_TILES - 1!
    e.raw(f"s_min_i32 s{S_MY_STEP2_HI}, s{S_NUM_TILES}, s{S_MY_STEP2_LO}")
    e.raw(f"s_sub_co_i32 s{S_MY_STEP2_HI}, s{S_MY_STEP2_HI}, 2")
    e.raw(f"s_sub_co_i32 s{S_STEADY_LIM}, s{S_STEADY_END}, 1")
    e.raw(f"s_min_i32 s{S_STEADY_LIM}, s{S_STEADY_LIM}, s{S_MY_STEP2_HI}")
    e.raw(f"s_cmp_le_i32 s{S_NUM_TILES}, s{S_MY_STEP2_LO}")
    e.raw("s_cbranch_scc0 .L_slim_done")
    e.raw(f"s_sub_co_i32 s{S_MY_STEP2_HI}, s{S_NUM_TILES}, 1")
    e.raw(f"s_cmp_ge_i32 s{S_STEADY_END}, s{S_MY_STEP2_HI}")
    e.raw(f"s_cselect_b32 s{S_STEADY_LIM}, s{S_MY_STEP2_HI}, s{S_STEADY_LIM}")
    e.label(".L_slim_done")
    e.set_msb_bank(0)

    e.raw(f"v_and_b32 v{V_TMP0}, 15, v{V_LANE}")  # row = lane & 15
    e.raw(f"v_lshrrev_b32 v{V_TMP1}, 4, v{V_LANE}")  # half = lane >> 4
    e.raw(f"v_lshlrev_b32 v{V_TMP2}, 5, v{V_WAVE_ID}")  # wave * 32
    e.raw(f"v_add_nc_u32 v{V_TMP2}, v{V_TMP2}, v{V_TMP0}")  # wave*32 + row
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_TMP1}, v{V_TMP2}")  # q_row_0
    e.raw(f"v_add_nc_u32 v{V_TMP4}, 16, v{V_TMP3}")  # q_row_1

    e.set_msb_bank(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP2}, v{V_TMP3}")
    e.raw(f"v_max_i32 v{V_TMP5}, 0, v{V_TMP5}")
    e.v_mov_v(V_K_LO0, V_TMP5)
    e.set_msb_bank(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP2}, v{V_TMP4}")
    e.raw(f"v_max_i32 v{V_TMP5}, 0, v{V_TMP5}")
    e.v_mov_v(V_K_LO1, V_TMP5)
    e.set_msb_bank(0)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_SEQLEN_K}, 1")
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP3}, v{V_TMP3}")
    e.raw(f"v_min_i32 v{V_TMP5}, s{S_TMP0}, v{V_TMP5}")
    e.v_mov_v(V_K_HI0, V_TMP5)
    e.set_msb_bank(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP3}, v{V_TMP4}")
    e.raw(f"v_min_i32 v{V_TMP5}, s{S_TMP0}, v{V_TMP5}")
    e.v_mov_v(V_K_HI1, V_TMP5)
    e.set_msb_bank(0)

    # NOTE: Do NOT emit s_prefetch_inst / HW_REG_WAVE_MODE bit 24 here — rocprofv3 on gfx1250
    # proved the 24 KiB steady loop already runs at 0.0 SQC_ICACHE_MISSES without manual
    # prefetch, whereas Wave-0 s_prefetch_inst actively evicts shared WGP L1 I-cache lines.

    # Swap K_TILE_LO/HI for odd waves on BOTH Pass 0 and Pass 1 (pass-specific k_start).
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{V_WAVE_ID}")
    e.raw(f"s_bitcmp1_b32 s{S_TMP1}, 0")
    e.raw("s_cbranch_scc0 .L_ktile_even")
    e.raw(f"s_mov_b32 s{S_TMP0}, s{S_K_TILE_LO}")
    e.raw(f"s_mov_b32 s{S_K_TILE_LO}, s{S_K_TILE_HI}")
    e.raw(f"s_mov_b32 s{S_K_TILE_HI}, s{S_TMP0}")
    e.label(".L_ktile_even")

    # V_HALF_BIT, V_K_ADDR_B[0..3][0..3], V_V_ADDR_B[0..3][0..3] are read-only after Pass 0!
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"s_cmp_eq_u32 s{S_BR_ADDR}, s{S_TMP0}")
    e.raw("s_cbranch_scc0 .L_skip_kv_addrs")
    e.raw(f"v_lshlrev_b32 v{V_TMP3}, 3, v{V_TMP1}")  # half * 8
    e.v_mov_v(V_HALF_BIT, V_TMP3)
    e.set_msb_bank(0)

    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP0}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    for i in range(4):
        if LDS_K[i] == 0:
            e.raw(f"v_mov_b32 v{br_buf + i}, v{V_TMP3}")
        else:
            e.raw(f"v_add_nc_u32 v{br_buf + i}, {LDS_K[i]}, v{V_TMP3}")

    e.raw(f"v_and_b32 v{V_TMP3}, 7, v{V_LANE}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 3, v{V_TMP3}")
    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP3}, {V_STRIDE_BYTES}")
    e.raw(f"v_bfe_u32 v{V_TMP4}, v{V_LANE}, 3, 1")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP4}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    for i in range(4):
        e.raw(f"v_add_nc_u32 v{V_V_ADDR_B(0, i)}, {LDS_V[i]}, v{V_TMP3}")

    e.raw(f"s_bitcmp1_b32 s{S_TMP1}, 0")
    e.raw("s_cbranch_scc0 .L_even_wave_lds")
    for a, b in (
        (br_buf + 0, br_buf + 1),
        (br_buf + 2, br_buf + 3),
        (V_V_ADDR_B(0, 0), V_V_ADDR_B(0, 1)),
        (V_V_ADDR_B(0, 2), V_V_ADDR_B(0, 3)),
    ):
        e.raw(f"v_mov_b32 v{V_TMP3}, v{a}")
        e.raw(f"v_mov_b32 v{a}, v{b}")
        e.raw(f"v_mov_b32 v{b}, v{V_TMP3}")
    e.label(".L_even_wave_lds")
    e.set_msb_bank(0)

    for b in (0, 1, 2, 3):
        for i in range(4):
            e.v_mov_v(V_K_ADDR_B(b, i), br_buf + i)
    for b in (1, 2, 3):
        for i in range(4):
            e.v_mov_v(V_V_ADDR_B(b, i), V_V_ADDR_B(0, i))
    e.label(".L_skip_kv_addrs")
    e.msb = None

    e.set_msb_bank(0)
    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP2}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, {LDS_Q}, v{V_TMP3}")
    for b in (1, 2, 3):
        e.v_mov_v(V_RTMP(b, 0), V_TMP3)

    # Hide 4-bank-shared O_acc zeroing + state init underneath in-flight Q + K0 + V0 TDMs!
    for b in range(4):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_ozero_body")
        e.label(f".L_ozero_b{b}")
    e.raw("s_branch .L_ozero_done")
    e.label(".L_ozero_body")
    e.msb = [0, 0, 0, 0]
    oz_start = len(e.lines)
    e.raw(f"v_mov_b32 v{V_RSC_B(0) & 255}, s{S_ONE_F32}")
    e.raw(f"v_mov_b32 v{(V_RSC_B(0) + 1) & 255}, s{S_ONE_F32}")
    for d_loc in range(4):
        base = V_O(0, d_loc)
        for i in range(8):
            e.v_mov_imm(base + i, "0")
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[oz_start:]), (
        "Bank-agnostic .L_ozero_body must not emit s_set_vgpr_msb!"
    )
    for b in range(3):
        e.raw(f"s_cmp_eq_u32 s{S_TMP0}, {b}")
        e.raw(f"s_cbranch_scc1 .L_ozero_b{b}")
    e.raw("s_branch .L_ozero_b3")
    e.label(".L_ozero_done")
    e.set_msb_bank(0)
    e.raw(f"v_mov_b32 v{V_M0 & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_L0 & 255}, 0")
    e.set_msb_bank(2)
    e.raw(f"v_mov_b32 v{V_M1 & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_L1 & 255}, 0")
    e.set_msb_bank(0)
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 0")

    # Waves 0 & 1 wait ONLY for Q + K0.h0/h1 TDMs; Waves 2 & 3 leave V0.h0/h1 and Pass-0 O0
    # completely in flight behind Q_reg + QK(0)!
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{V_WAVE_ID}")
    e.raw(f"s_bitcmp1_b32 s{S_TMP1}, 1")
    e.raw("s_cbranch_scc1 .L_pro_wt_qk0_done")
    e.raw("s_wait_tensorcnt 0x0")
    e.label(".L_pro_wt_qk0_done")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    # Issue Q_reg ds_load_b128 from disjoint LDS_Q immediately before K(1) TDM descriptor setup
    # so LDS reads overlap with K(1) TDM issue, V_K_ADDR copy, and K(0, g=0) prime ds_loads!
    m1_off = 16 * K_STRIDE_BYTES
    e.set_msb_bank(0)
    for kc in range(2):
        dst = V_Q(0, kc)
        e.ds_load_b128(dst, V_TMP3, kc * 64)
        e.ds_load_b128(dst + 4, V_TMP3, kc * 64 + 32)
    e.set_msb_bank(2)
    for kc in range(2):
        dst = V_Q(1, kc)
        e.ds_load_b128(dst, V_RTMP(2, 0), m1_off + kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(2, 0), m1_off + kc * 64 + 32)
    e.set_msb_bank(1)
    for kc in range(2, 4):
        dst = V_Q(0, kc)
        e.ds_load_b128(dst, V_RTMP(1, 0), kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(1, 0), kc * 64 + 32)
    e.set_msb_bank(3)
    for kc in range(2, 4):
        dst = V_Q(1, kc)
        e.ds_load_b128(dst, V_RTMP(3, 0), m1_off + kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(3, 0), m1_off + kc * 64 + 32)
    e.set_msb_bank(0)

    # Disjoint LDS_Q means LDS_K[2..3] and LDS_V[2..3] are unused by Prologue across the whole cluster:
    # issue 2-wave K(1) (W0=h0, W1=h1) (and 2-wave V(1) on slow path) IMMEDIATELY!
    e.raw(f"s_cmp_gt_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc0 .L_skip_prime_t1")
    emit_tdm_issue_pair_2wave(e, True, 2, 3, ".L_prime_k1", 0, 1, S_TMP1)
    # Defer V(1) to bridge if entering steady loop directly at t=1 (S_NUM_LEFT <= 1 && 1 < S_STEADY_LIM)!
    e.raw(f"s_cmp_le_i32 s{S_NUM_LEFT}, 1")
    e.raw("s_cbranch_scc0 .L_do_prime_v1")
    e.raw(f"s_cmp_gt_i32 s{S_STEADY_LIM}, 1")
    e.raw("s_cbranch_scc1 .L_skip_prime_t1")
    e.label(".L_do_prime_v1")
    # Pass 1 slow path (N=2..3 or num_left > 1): Pass 0's non-blocking Wave-2 O0 TDM reads LDS_V[2].
    # Drain all 4 waves (and sync WG + cluster for hc4) before V1(1) overwrites LDS_V[2..3]!
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"s_cmp_eq_u32 s{S_BR_ADDR}, s{S_TMP0}")
    e.raw("s_cbranch_scc1 .L_prime_v1_ready")
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw("s_cbranch_scc1 .L_p1_v1_cwait")
    e.raw("s_barrier_signal -3")
    e.label(".L_p1_v1_cwait")
    e.raw("s_barrier_wait -3")
    e.raw("// @CSYNC_END")
    e.label(".L_prime_v1_ready")
    emit_tdm_issue_pair_2wave(e, False, 2, 3, ".L_prime_v1", 2, 3, S_TMP1)
    e.label(".L_skip_prime_t1")

    # Tile t = 0
    e.comment("==================================================================")
    e.comment("Tile t = 0 (Stage 0): QK(0) + Softmax(0) -> P[128]")
    e.comment("==================================================================")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_0")
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 0")
    e.raw(f"s_cmp_gt_i32 s{S_NUM_LEFT}, 0")
    e.raw("s_cbranch_scc1 .L_shared_mask_rowmax")
    e.raw(f"s_cmp_eq_i32 s{S_STEADY_END}, 0")
    e.raw("s_cbranch_scc1 .L_shared_mask_rowmax")
    emit_rowmax_tile(e, 0, 14, first=False)
    emit_rowmax_tile(e, 0, 15, first=False)
    emit_rowmax_tile(e, 1, 14, first=False)
    emit_rowmax_tile(e, 1, 15, first=False)
    e.label(".L_mask_ret_0")
    e.msb = None
    e.label(".L_t0_soft")
    emit_softmax_update_state_cold(e, is_first_tile=True)

    # Fast path (100% Dense & ~98% Causal: num_left == 0 && 1 < S_STEADY_LIM):
    # run exact bank-grouped PV-half Softmax(0) complement while K(1)+V(0) TDMs are in flight,
    # then jump directly into .L_steady_u0_qk (slots 128..255) to compute QK(1) + remaining
    # Softmax(0) + RowSum(0) + RowMax(1) + V(0) prime + 4-wave K(2)/V(1) TDM!
    e.raw(f"s_cmp_eq_i32 s{S_NUM_LEFT}, 0")
    e.raw("s_cbranch_scc0 .L_t0_cold_soft")
    e.raw(f"s_cmp_gt_i32 s{S_STEADY_LIM}, 1")
    e.raw("s_cbranch_scc0 .L_t0_cold_soft")

    # Overlap the ~640-cyc register-only Pre-u0 WSM=2 Softmax(0) block with in-flight
    # K(1), V(0), and Pass-0 O0 TDMs BEFORE draining tensorcnt(0) on all 4 waves; then
    # split the WG barrier across emit_setup_4wave_steady_tdm!
    emit_pre_u0_qk_softmax0(e, pl_u0)
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    emit_setup_4wave_steady_tdm(e, ".L_fbr_s4w")
    e.raw("s_barrier_wait -1")
    # Signal WG barrier (-1) and split cluster barrier (-3 on Wave 0 for hc4; skipped for hc1)
    # matched by .L_steady_u0_qk st=1 i=0 (slot 144), 8 WMMAs before slot 152 overwrites LDS_K[0..1]!
    emit_cluster_sync_signal(e, ".L_fbr_csig")
    e.raw("s_barrier_signal -1")
    # Issue the exact 24 prime ds_load_b128 expected by .L_steady_u0_qk (K(1, g=4) + K(1, g=0).H0).
    for kh in range(2):
        addr = V_K_ADDR_B(kh, 3)  # k_stage=1, nh=1 (g=4)
        for kc in (kh * 2, kh * 2 + 1):
            for sub in range(2):
                dst = V_KBUF(0, sub, kc)
                row_off = sub * 16 * K_STRIDE_BYTES
                e.ds_load_b128(dst, addr, row_off + kc * 64)
                e.ds_load_b128(dst + 4, addr, row_off + kc * 64 + 32)
    addr_g0 = V_K_ADDR_B(
        2, 2
    )  # k_stage=1, nh=0 (g=0.H0 -> V_KBUF(1, sub, kc=0..1) in Bank 2)
    for kc in (0, 1):
        for sub in range(2):
            dst = V_KBUF(1, sub, kc)
            row_off = sub * 16 * K_STRIDE_BYTES
            e.ds_load_b128(dst, addr_g0, row_off + kc * 64)
            e.ds_load_b128(dst + 4, addr_g0, row_off + kc * 64 + 32)
    emit_wsm_set(e, 2)
    e.raw("s_branch .L_steady_u0_qk")

    e.label(".L_steady_u0")
    emit_steady_u_step(
        e,
        v_stage=1,
        k_stage=1,
        lbl=".L_st_u0",
        is_u0=True,
        pl=pl_u0,
    )
    emit_advance_tile(e)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_steady_exit_s1")

    e.label(".L_steady_u1")
    emit_steady_u_step(
        e,
        v_stage=0,
        k_stage=0,
        lbl=".L_st_u1",
        is_u0=False,
    )
    emit_advance_tile(e)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_steady_exit_s0")
    e.raw("s_branch .L_steady_u0")

    e.label(".L_steady_exit_s0")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw("s_branch .L_steady_exit_common")

    e.label(".L_steady_exit_s1")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 1")
    e.label(".L_steady_exit_common")
    emit_steady_exit_drain_common(e)

    # Shared Out-of-Line Cold Subroutines (each emitted ONCE!)
    e.label(".L_sub_cold_qk")
    emit_qk_phase_cold_dyn(e)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cqk_ret_0")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
    e.raw("s_cbranch_scc1 .L_cqk_ret_1")
    e.raw("s_branch .L_cqk_ret_2")

    e.label(".L_sub_cold_pv_soft")
    emit_pv_with_softmax_cold_dyn(
        e,
        do_softmax=True,
        lbl=".L_cpv0",
    )
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 2")
    e.raw("s_cbranch_scc1 .L_cpv_ret_2")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cpv_ret_0")
    e.raw("s_branch .L_cpv_ret_1")

    # Dedicated final PV(N-1) with ZERO useless Softmax/v_exp and WSM=2 O_rescale overlapped
    # underneath VBUF(0) prime loads; falls straight through into .L_epilogue_norm!
    e.label(".L_sub_cold_pv_nosoft")
    # Detect Pass 0 of 2-pass early (BEFORE VBUF(0) prime loads!) and fire Pass-1 Q1 TDM
    # (-> LDS_Q, 100% disjoint from LDS_V!) ~1,100 cycles earlier while keeping DQ_META in v36..v41!
    e.set_msb_bank(0)
    e.raw(f"s_mov_b32 s{S_LOOP_END}, 0")
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"s_cmp_eq_u32 s{S_BR_ADDR}, s{S_TMP0}")
    e.raw("s_cbranch_scc0 .L_epi_p0_done")
    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_TMP0}")
    assert (
        BR_DQ_META_LSE_LO == 0
        and BR_DQ_META_LSE_HI == 4
        and BR_DQ_META_VALID_Q == 8
        and BR_DQ_META_SCALE_NAT == 12
        and BR_DQ_META_HAS_PASS1 == 16
    )
    e.ds_load_b128(36, V_TMP0, BR_DQ_META + BR_DQ_META_LSE_LO)
    e.raw(f"ds_load_b32 v40, v{V_TMP0} offset:{BR_DQ_META + BR_DQ_META_HAS_PASS1}")
    e.raw("s_wait_dscnt 0x0")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v40")  # has_pass1
    e.raw(f"s_cmp_eq_u32 s{S_TMP1}, 0")
    e.raw("s_cbranch_scc1 .L_epi_p0_done")
    e.raw(f"s_mov_b32 s{S_LOOP_END}, 1")
    e.raw(f"s_add_co_u32 s{S_TMP1}, s{S_TMP0}, {BR_PASS1_OFFSET}")
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw("s_cbranch_scc1 .L_epi_p0_not_w0")
    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_TMP1}")
    e.ds_load_b128(44, V_TMP0, BR_Q_G0)
    e.ds_load_b128(48, V_TMP0, BR_Q_G1)
    e.ds_load_b128(52, V_TMP0, BR_Q_G1 + 16)
    e.raw("// @NOCSYNC_BEGIN")
    e.ds_load_b128(56, V_TMP0, BR_K_G0)
    e.ds_load_b128(60, V_TMP0, BR_K_G1)
    e.ds_load_b128(64, V_TMP0, BR_K_G1 + 16)
    e.raw("// @NOCSYNC_END")
    e.raw("s_wait_dscnt 0x0")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{44 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{48 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{52 + i}")
    e.raw(
        f"tensor_load_to_lds s[{S_V_G0}:{S_V_G0 + 3}], s[{S_V_G1}:{S_V_G1 + 7}] th:TH_LOAD_NT"
    )
    e.raw("// @NOCSYNC_BEGIN")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{56 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{60 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{64 + i}")
    e.raw(f"tensor_load_to_lds s[{S_K_G0}:{S_K_G0 + 3}], s[{S_K_G1}:{S_K_G1 + 7}]")
    e.raw("// @NOCSYNC_END")
    e.label(".L_epi_p0_not_w0")
    e.msb = [0, 0, 0, 0]
    e.raw("// @NOCSYNC_BEGIN")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v{V_WAVE_ID}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP2}, 1")
    e.raw("s_cbranch_scc0 .L_epi_p0_k1h1_skip")
    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_TMP1}")
    e.ds_load_b128(44, V_TMP0, BR_K_G0)
    e.ds_load_b128(48, V_TMP0, BR_K_G1)
    e.ds_load_b128(52, V_TMP0, BR_K_G1 + 16)
    assert BR_K_STEP_HI == BR_K_STEP_LO + 4, (
        "hc1 pass-0 K1.h1 hoist reads BR_K_STEP_HI at v57 immediately after BR_K_STEP_LO"
    )
    e.ds_load_b128(56, V_TMP0, BR_K_STEP_LO)
    e.raw(f"ds_load_b32 v60, v{V_TMP0} offset:{BR_K_START}")
    e.raw(f"ds_load_b32 v61, v{V_TMP0} offset:{BR_SEQLEN_K}")
    e.raw("s_wait_dscnt 0x0")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v60")
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v61")
    e.raw(f"s_sub_co_i32 s{S_TMP2}, s{S_TMP3}, s{S_TMP2}")
    e.raw(f"s_cmp_le_i32 s{S_TMP2}, 128")
    e.raw("s_cbranch_scc1 .L_epi_p0_k1h1_skip")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{44 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{48 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{52 + i}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v56")
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v57")
    e.raw(f"s_add_co_u32 s{S_K_G0 + 1}, s{S_SMEM_BASE}, {LDS_K[1]}")
    e.raw(f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_TMP2}")
    e.raw(f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_TMP3}")
    e.raw(f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0")
    e.raw(f"tensor_load_to_lds s[{S_K_G0}:{S_K_G0 + 3}], s[{S_K_G1}:{S_K_G1 + 7}]")
    e.label(".L_epi_p0_k1h1_skip")
    e.raw("// @NOCSYNC_END")
    e.label(".L_epi_p0_done")
    emit_pv_with_softmax_cold_dyn(
        e,
        do_softmax=False,
        lbl=".L_cpv_ns",
        do_o_rescale=True,
    )

    e.label(".L_epilogue_norm")
    e.msb = None
    e.comment(
        "=== Streamlined WSM=2 Epilogue (inv_l, addrs, O[B0/B2]*=inv_l already done in Cold PV!) ==="
    )
    # Still in WSM=2 from .L_sub_cold_pv_nosoft!
    # 1. Normalize Bank 1 (finished >= 4 WMMAs ago!)
    e.set_msb_bank(1)
    for d_loc in range(4):
        ob = V_O(0, 4 + d_loc)
        for p in range(0, 8, 2):
            e.v_pk_mul(ob + p, ob + p, V_RSC_B(1))
    # 2. Pack Bank 0 & Bank 2 (normalized >= 4 WMMAs ago in pk=7!)
    for b in (0, 2):
        e.set_msb_bank(b)
        m = b // 2
        for d_loc in range(4):
            ob = V_O(m, d_loc)
            pt = V_P(m, d_loc)
            for j in range(4):
                e.v_cvt_pk_bf16(pt + j, ob + 2 * j, ob + 2 * j + 1)
    # 3. Normalize Bank 3 (48 VALU ops after pk=7 i=15 -> 100% WMMA RAW-safe!)
    e.set_msb_bank(3)
    for d_loc in range(4):
        ob = V_O(1, 4 + d_loc)
        for p in range(0, 8, 2):
            e.v_pk_mul(ob + p, ob + p, V_RSC_B(3))
    # 4. Complete split WG barrier (-1) and unconditionally hoist cluster signal (-3) for BOTH
    # Pass 0 (handoff sync) and Pass 1 / single-pass (exit sync, matched in C++ epilogue)!
    e.raw("s_barrier_wait -1")
    e.raw("// @CSYNC_BEGIN")
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw("s_cbranch_scc1 .L_epi_v2_csig_done")
    e.raw("s_barrier_signal -3")
    e.label(".L_epi_v2_csig_done")
    e.raw("// @CSYNC_END")
    # 5. Store already-packed Banks 0 & 2 while Bank 1 & 3 v_pk_mul finish, then pack+store Banks 1 & 3!
    for b in (0, 2):
        e.set_msb_bank(b)
        m = b // 2
        for d_loc in range(4):
            e.ds_store_b128(V_RTMP(b, 0), V_P(m, d_loc), d_loc * 32)
    for b in (1, 3):
        e.set_msb_bank(b)
        m = b // 2
        for d_loc in range(4):
            ob = V_O(m, 4 + d_loc)
            pt = V_P(m, 4 + d_loc)
            for j in range(4):
                e.v_cvt_pk_bf16(pt + j, ob + 2 * j, ob + 2 * j + 1)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for b in (1, 3):
        e.set_msb_bank(b)
        m = b // 2
        for d_loc in range(4):
            e.ds_store_b128(V_RTMP(b, 0), V_P(m, 4 + d_loc), d_loc * 32)

    e.set_msb_bank(0)
    e.ds_store_b32(V_TMP0, V_M0, BR_ML_M0_OFF)
    e.ds_store_b32(V_TMP0, V_M1, BR_ML_M1_OFF)
    e.ds_store_b32(V_TMP0, V_L0, BR_ML_L0_OFF)
    e.ds_store_b32(V_TMP0, V_L1, BR_ML_L1_OFF)
    emit_wsm_set(e, 0)

    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    # Shared O_store TDM issue:
    #   - Final pass (S_LOOP_END == 0): Wave 0 fires O_final from LDS_Q (BR_P1_O_TDM = 1664),
    #     then exits to C++ Epilogue (LSE + cluster_barrier_wait + s_wait_tensorcnt<0>).
    #   - Pass 0 (S_LOOP_END != 0): Wave 2 fires non-blocking O0 from LDS_V[2] (BR_P0_O_TDM = 1536)
    #     so Wave 0/1 never stall on O0 at Pass 1 .L_pro_wt_qk0_done; drained by 4-wave wait in
    #     .L_t0_soft / .L_epilogue_stage0 before Pass 1 V1(1) writes LDS_V[2].
    e.set_msb_bank(0)
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, {LDS_BRIDGE}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{V_WAVE_ID}")
    e.raw(f"s_mov_b32 s{S_TMP2}, 0")
    e.raw(f"s_mov_b32 s{S_TMP3}, {BR_P1_O_TDM}")
    e.raw(f"s_cmp_eq_u32 s{S_LOOP_END}, 0")
    e.raw(f"s_cselect_b32 s{S_TMP2}, s{S_TMP2}, 2")
    e.raw(f"s_cselect_b32 s{S_TMP3}, s{S_TMP3}, {BR_P0_O_TDM}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP1}, s{S_TMP2}")
    e.raw("s_cbranch_scc0 .L_p0_skip_ostore")
    e.raw(f"s_add_co_u32 s{S_TMP3}, s{S_TMP0}, s{S_TMP3}")
    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_TMP3}")
    e.ds_load_b128(44, V_TMP0, 0)
    e.ds_load_b128(48, V_TMP0, 16)
    e.ds_load_b128(52, V_TMP0, 32)
    e.raw("s_wait_dscnt 0x0")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{44 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{48 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{52 + i}")
    # Flush queued LDSI stores from all waves in the WG before TXA tensor_store_from_lds (arch.hpp lds_flush).
    # Target the dedicated non-TDM bridge scratch dword (LDS_BRIDGE + BR_FLUSH_SCRATCH) rather than
    # LDS_K[0] (S_SMEM_BASE + 0), which may have Pass 1's K(0) tensor_load_to_lds in flight on hc1.
    e.raw(f"s_add_co_u32 s{S_TMP3}, s{S_TMP0}, {BR_FLUSH_SCRATCH}")
    e.raw(f"v_mov_b32 v44, s{S_TMP3}")
    e.raw("v_mov_b32 v45, 0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw(f"s_mov_b32 s{S_TMP3}, exec_lo")
    e.raw("s_mov_b32 exec_lo, 0x3f")
    e.raw("ds_or_b32 v44, v45")
    e.raw(f"s_mov_b32 exec_lo, s{S_TMP3}")
    e.raw("s_wait_dscnt 0x0")
    e.raw(
        f"tensor_store_from_lds s[{S_V_G0}:{S_V_G0 + 3}], s[{S_V_G1}:{S_V_G1 + 7}] th:TH_STORE_NT"
    )
    e.label(".L_p0_skip_ostore")
    e.set_msb_bank(0)
    e.raw(f"s_cmp_eq_u32 s{S_LOOP_END}, 0")
    e.raw("s_cbranch_scc1 .L_asm_exit")

    # Optional Pass-0 FP32 LSE store (overlaps Wave-2 O0 TDM & cluster barrier -3).
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v36")  # pass0_lse_ptr_lo (even SGPR 80)
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v37")  # pass0_lse_ptr_hi (SGPR 81)
    e.raw(f"s_or_b32 s{S_TMP1}, s{S_TMP2}, s{S_TMP3}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP1}, 0")
    e.raw("s_cbranch_scc1 .L_p0_skip_lse")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v38")  # pass0_valid_q
    e.raw(f"v_readfirstlane_b32 s{S_SCALE}, v39")  # scale_s_nat
    e.raw(f"v_cmp_gt_u32_e32 vcc_lo, s{S_TMP1}, %[tid]")
    e.raw(f"s_and_saveexec_b32 s{S_MASK_M0}, vcc_lo")
    e.raw("s_cbranch_execz .L_p0_lse_restore")
    e.raw("v_lshlrev_b32 v44, 2, %[tid]")
    e.raw(f"v_add_nc_u32 v45, s{S_TMP0}, v44")
    e.raw(f"ds_load_b32 v46, v45 offset:{BR_ML_OUT}")
    e.raw(f"ds_load_b32 v47, v45 offset:{BR_ML_OUT + 512}")
    e.raw("s_wait_dscnt 0x0")
    e.raw("v_log_f32_e32 v48, v47")
    e.raw(f"v_mul_f32_e32 v49, s{S_SCALE}, v46")
    e.raw("v_fma_f32 v48, 0x3F317218, v48, v49")
    # Write -inf only for l == 0.0f so NaN row sums propagate as NaN rather than empty-row -inf.
    e.raw("v_cmp_neq_f32_e32 vcc_lo, 0, v47")
    e.raw(f"v_cndmask_b32_e32 v48, s{S_NEG_INF}, v48, vcc_lo")
    e.raw(f"global_store_b32 v44, v48, s[{S_TMP2}:{S_TMP3}]")
    e.label(".L_p0_lse_restore")
    e.raw(f"s_mov_b32 exec_lo, s{S_MASK_M0}")
    e.label(".L_p0_skip_lse")
    e.set_msb_bank(0)

    e.raw("// @CSYNC_BEGIN")
    e.raw("s_barrier_wait -3")
    e.raw("// @CSYNC_END")
    e.raw(f"s_add_co_u32 s{S_BR_ADDR}, s{S_SMEM_BASE}, {LDS_BRIDGE + BR_PASS1_OFFSET}")
    e.raw("s_branch .L_qpass_loop")
    emit_cold_pv_pk3_last(e, lbl=".L_cpv_ns", branch_back=True)

    # === Cold / SWA / Fallback Region (after hot Dense+Causal path for I-cache contiguity) ===
    e.label(".L_t0_cold_soft")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_0")

    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_u32 s{S_K_TILE_LO}, s{S_K_TILE_LO}, 256")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_K_TILE_HI}, 256")

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_epilogue_stage0")

    emit_cluster_or_wg_barrier(e)

    # Segment 1 & 3: Unified Single-Copy Masked Loop
    e.raw(f"s_mov_b32 s{S_PHASE_TAG}, 0")
    e.raw(f"s_mov_b32 s{S_LOOP_END}, s{S_NUM_LEFT}")
    e.label(".L_masked_loop")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LOOP_END}")
    e.raw("s_cbranch_scc0 .L_masked_loop_exit")
    emit_unified_masked_step(e)
    e.raw("s_branch .L_masked_loop")

    e.label(".L_masked_loop_exit")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 0")
    e.raw("s_cbranch_scc0 .L_epilogue_dispatch")

    # Segment 2: High-IPC v3 Steady Loop
    e.label(".L_steady_entry")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_enter_right_masked")

    # Cold Dynamic-Stage Bridge (SWA num_left > 0 only; reuses .L_sub_cold_qk to save ~3.8 KB .text!)
    # The WG barrier at the end of t = num_left - 1 already drained K(num_left) + V(num_left-1).
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_SUB_STAGE}, 1")  # nxt_stage = v_prev_stage
    emit_tdm_issue_pair_dyn(e, True, S_TMP2, ".L_br_k1")
    emit_tdm_issue_pair_dyn(e, False, S_SUB_STAGE, ".L_br_vcur")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_2")
    # Compute full 4-bank WSM=2 RowMax (steady st=0/1 reductions on (1,14..15) and (0/1,6..7) are idempotent!).
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 3")
    e.raw("s_branch .L_sub_rowmax_all")
    e.label(".L_mask_ret_3")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    # Prime VBUF(0, 0..7) (pk=4) and VBUF(1, 0..3) (pk=0.H0) from v_prev_stage (nxt_stage)
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw("s_cbranch_scc0 .L_br_addr_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 2), V_V_ADDR_B(b, 3 if b < 2 else 2))
    e.raw("s_branch .L_br_addr_done")
    e.label(".L_br_addr_s1")
    for b in range(4):
        e.set_msb_bank(b)
        e.v_mov_v(V_RTMP(b, 2), V_V_ADDR_B(b, 1 if b < 2 else 0))
    e.label(".L_br_addr_done")
    # Initialize 4-wave steady TDM AFTER S_SUB_STAGE/S_SUB_RET (s84/s85) are dead!
    e.raw(f"s_mov_b32 s{S_TMP1}, 1")
    e.raw("s_branch .L_sub_setup_4w")
    e.label(".L_br_4w_ret")
    half16_off = 16 * V_STRIDE_BYTES
    for d in range(8):
        b_v = d // 4
        e.set_msb_bank(b_v)
        dst = V_VBUF(0, d)
        e.ds_load_tr16_b128(dst, V_RTMP(b_v, 2), d * 32)
        e.ds_load_tr16_b128(dst + 4, V_RTMP(b_v, 2), half16_off + d * 32)
    e.set_msb_bank(2)
    for d in range(4):
        dst = V_VBUF(1, d)
        e.ds_load_tr16_b128(dst, V_RTMP(2, 2), d * 32)
        e.ds_load_tr16_b128(dst + 4, V_RTMP(2, 2), half16_off + d * 32)
    emit_wsm_set(e, 2)
    e.raw(f"s_bitcmp1_b32 s{S_TILE_IDX}, 0")
    e.raw("s_cbranch_scc1 .L_steady_u1")
    e.raw("s_branch .L_steady_u0")

    e.label(".L_enter_right_masked")
    e.raw(f"s_mov_b32 s{S_PHASE_TAG}, 1")
    e.raw(f"s_mov_b32 s{S_LOOP_END}, s{S_NUM_TILES}")
    e.raw("s_branch .L_masked_loop")

    e.label(".L_sub_soft_state_update")
    emit_softmax_update_state_cold(e, is_first_tile=False)
    e.raw(f"s_cmp_eq_u32 s{S_TMP1}, 1")
    e.raw("s_cbranch_scc1 .L_ssu_ret_1")
    e.raw("s_branch .L_ssu_ret_2")

    e.label(".L_sub_setup_4w")
    emit_setup_4wave_steady_tdm(e, ".L_s4w")
    e.raw("s_branch .L_br_4w_ret")

    e.label(".L_sub_zero_lsum")
    emit_zero_all_lsum(e)
    e.raw("s_branch .L_zls_ret_0")

    e.label(".L_sub_rowsum_finalize")
    emit_rowsum_finalize_cold(e)
    e.raw("s_branch .L_rsf_ret_0")

    e.label(".L_sub_ex_rm_tail")
    emit_rowmax_tile(e, 1, 14, first=False)
    emit_rowmax_tile(e, 1, 15, first=False)
    emit_rowmax_tile(e, 0, 6, first=False)
    emit_rowmax_tile(e, 0, 7, first=False)
    emit_rowmax_tile(e, 1, 6, first=False)
    emit_rowmax_tile(e, 1, 7, first=False)
    e.raw("s_branch .L_exrm_ret_0")

    # Epilogue (placed before cold mask/t0-softmax blocks to keep hot Dense+Causal path contiguous in L1 I-cache)
    e.label(".L_epilogue_dispatch")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TMP0}, 1")
    e.raw("s_branch .L_epilogue_pv_go")

    e.label(".L_epilogue_stage0")
    # V(0) was left in flight during QK(0) + Softmax(0); wait for V(0) before PV(0)!
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")

    e.label(".L_epilogue_pv_go")
    # If the final K/V tile had <= 128 valid rows (max(K_TILE_LO, K_TILE_HI) - 256 >= SEQLEN_K),
    # TDM skipped LDS_V[stage*2 + 1]. Zero that 36 KiB slot before PV so stale NaN/Inf in LDS
    # cannot poison 0.0 * NaN = NaN in the masked half of PV WMMA.
    e.raw(f"s_max_i32 s{S_TMP0}, s{S_K_TILE_LO}, s{S_K_TILE_HI}")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_TMP0}, 256")
    e.raw(f"s_cmp_ge_i32 s{S_TMP0}, s{S_SEQLEN_K}")
    e.raw("s_cbranch_scc0 .L_epi_vhi_ok")
    e.raw(f"s_mov_b32 s{S_TMP0}, {LDS_V[1]}")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cselect_b32 s{S_TMP0}, s{S_TMP0}, {LDS_V[3]}")
    e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_SMEM_BASE}, s{S_TMP0}")
    e.set_msb_bank(0)
    e.raw(f"v_lshl_add_u32 v{V_TMP0}, v{V_WAVE_ID}, 5, v{V_LANE}")
    e.raw(f"v_mul_lo_u32 v{V_TMP0}, v{V_TMP0}, {V_STRIDE_BYTES}")
    e.raw(f"v_add_nc_u32 v{V_TMP0}, s{S_TMP0}, v{V_TMP0}")
    v_zero = V_VBUF(0, 0)
    for j in range(4):
        e.raw(f"v_mov_b32 v{(v_zero + j) & 255}, 0")
    e.raw(f"s_mov_b32 s{S_TMP1}, {V_STRIDE_BYTES // 16}")
    e.label(".L_epi_vhi_zloop")
    e.ds_store_b128(V_TMP0, v_zero, 0)
    e.raw(f"v_add_nc_u32 v{V_TMP0}, 16, v{V_TMP0}")
    e.raw(f"s_sub_co_i32 s{S_TMP1}, s{S_TMP1}, 1")
    e.raw(f"s_cmp_gt_i32 s{S_TMP1}, 0")
    e.raw("s_cbranch_scc1 .L_epi_vhi_zloop")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.label(".L_epi_vhi_ok")
    e.raw(f"s_sub_co_u32 s{S_K_TILE_LO}, s{S_K_TILE_LO}, 256")
    e.raw(f"s_sub_co_u32 s{S_K_TILE_HI}, s{S_K_TILE_HI}, 256")

    e.raw("s_branch .L_sub_cold_pv_nosoft")

    e.label(".L_sub_o_rescale_all")
    for b in range(4):
        e.reset_msb(b * 0x55)
        e.raw(f"s_mov_b32 s{S_TMP0}, {b}")
        e.raw("s_branch .L_orsc_body")
        e.label(f".L_orsc_b{b}")
    e.raw("s_branch .L_orsc_ret_2")
    e.label(".L_orsc_body")
    e.msb = [0, 0, 0, 0]
    or_start = len(e.lines)
    rsc0 = V_RSC_B(0)
    for d_loc in range(4):
        base = V_O(0, d_loc)
        for p in range(0, 8, 2):
            e.v_pk_mul(base + p, base + p, rsc0)
    assert not any("s_set_vgpr_msb" in ln for ln in e.lines[or_start:]), (
        "Bank-agnostic .L_orsc_body must not emit s_set_vgpr_msb!"
    )
    for b in range(3):
        e.raw(f"s_cmp_eq_u32 s{S_TMP0}, {b}")
        e.raw(f"s_cbranch_scc1 .L_orsc_b{b}")
    e.raw("s_branch .L_orsc_b3")

    e.label(".L_shared_mask_rowmax")
    emit_apply_mask_and_rowmax(e)
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 0")
    e.raw("s_cbranch_scc1 .L_mask_ret_0")
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 1")
    e.raw("s_cbranch_scc1 .L_mask_ret_1")
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 2")
    e.raw("s_cbranch_scc1 .L_mask_ret_2")
    e.raw("s_branch .L_mask_ret_3")

    e.label(".L_sub_softmax_exp_pack")
    emit_softmax_exp_pack_standalone(e)
    e.raw("s_branch .L_sxp_ret_0")

    e.label(".L_asm_exit")
    e.reset_msb(0x00)
    # Unique exit sentinel surviving into llvm-objdump disassembly for check_qr_tdm_sched_resources.cmake
    # so post-ASM high-VGPR leak scanning never slides onto a compiler-emitted s_set_vgpr_msb 0.
    e.raw("s_mov_b32 s74, 0x7654321f")
    return "\n".join(e.lines)


def _audit_steady_stats(asm_body: str, quiet: bool = False) -> None:
    lines = asm_body.splitlines()
    u0_i = next(i for i, ln in enumerate(lines) if ln.strip() == ".L_steady_u0:")
    u1_i = next(i for i, ln in enumerate(lines) if ln.strip() == ".L_steady_u1:")
    u0 = [
        ln.strip()
        for ln in lines[u0_i:u1_i]
        if ln.strip()
        and not ln.strip().startswith("//")
        and not ln.strip().endswith(":")
    ]
    n_wmma = sum(1 for ln in u0 if ln.startswith("v_wmma_"))
    n_msb = sum(1 for ln in u0 if ln.startswith("s_set_vgpr_msb"))
    n_ds = sum(1 for ln in u0 if ln.startswith("ds_load"))
    n_exp = sum(1 for ln in u0 if ln.startswith("v_exp_f32"))
    n_fma = sum(1 for ln in u0 if ln.startswith("v_pk_fma_f32"))
    n_add = sum(1 for ln in u0 if ln.startswith("v_pk_add_f32"))
    n_cvt = sum(1 for ln in u0 if ln.startswith("v_cvt_pk_bf16"))
    n_max = sum(
        1 for ln in u0 if ln.startswith("v_max3_num") or ln.startswith("v_max_num")
    )
    n_mul = sum(1 for ln in u0 if ln.startswith("v_pk_mul_f32"))
    if not quiet:
        print(
            f"Steady u0 audit: total={len(u0)} inst ({len(u0) / n_wmma:.2f}/WMMA) | "
            f"wmma={n_wmma} msb={n_msb} ({n_msb / n_wmma:.2f}/WMMA) ds={n_ds} "
            f"exp={n_exp} fma={n_fma} add={n_add} cvt={n_cvt} max={n_max} mul={n_mul}"
        )
    # Per-slot VALU & EXP histogram
    slots, cur = [], []
    for ln in u0:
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
    wmma_to_exp = 0
    exp_to_exp = 0
    prev_v = ""
    for ln in u0:
        if ln.startswith("s_set_vgpr_msb") or ln.startswith("s_"):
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
            f"  valu/slot hist ({len(slots)} slots): { {k: vs.count(k) for k in sorted(set(vs))} }"
        )
        print(
            f"  exp/slot  hist ({len(slots)} slots): { {k: es.count(k) for k in sorted(set(es))} }"
        )
        print(f"  EXP ordering audit: wmma->exp={wmma_to_exp}, exp->exp={exp_to_exp}")
    assert max(vs) <= 4, f"Steady slot exceeded 4 VALU: max={max(vs)}"
    assert max(es) <= 2, f"Steady slot exceeded 2 EXP: max={max(es)}"
    assert wmma_to_exp == 0 and exp_to_exp == 0, (
        f"Steady EXP ordering violation: wmma->exp={wmma_to_exp}, exp->exp={exp_to_exp}"
    )


def render_header(quiet: bool = False) -> str:
    asm_body = build_mainloop_asm()
    for variant_tag, drop_tag in (("hc4", "NOCSYNC"), ("hc1", "CSYNC")):
        variant_asm = _strip_asm_variant(asm_body, drop_tag)
        variant_name = f"M128xN256[{variant_tag}]"
        _audit_steady_stats(variant_asm, quiet=quiet)
        _audit_wsm2_hazards(variant_asm, quiet=quiet, name=variant_name)
        _audit_lds_flush_safety(
            variant_asm,
            smem_base_sreg=S_SMEM_BASE,
            lds_bridge=LDS_BRIDGE,
            bridge_size=LDS_Q - LDS_BRIDGE,
            tdm_ranges=(
                ("LDS_K[0]", LDS_K[0], LDS_K[1]),
                ("LDS_K[1]", LDS_K[1], LDS_K[2]),
                ("LDS_K[2]", LDS_K[2], LDS_K[3]),
                ("LDS_K[3]", LDS_K[3], LDS_V[0]),
                ("LDS_V[0]", LDS_V[0], LDS_V[1]),
                ("LDS_V[1]", LDS_V[1], LDS_V[2]),
                ("LDS_V[2]", LDS_V[2], LDS_V[3]),
                ("LDS_V[3]", LDS_V[3], LDS_BRIDGE),
                ("LDS_Q", LDS_Q, LDS_TOTAL),
            ),
            name=variant_name,
        )
    asm_body = _uniquify_asm_labels(asm_body)
    macro_lines = _format_macro_body(asm_body)

    vgpr_clobbers = [f'"v{i}"' for i in range(16, 256)]
    sgpr_clobbers = [f'"s{i}"' for i in ALL_CLOBBERED_SGPRS]
    all_clobbers = vgpr_clobbers + sgpr_clobbers + ['"vcc"', '"scc"', '"memory"']
    clobber_rows = []
    for i in range(0, len(all_clobbers), 12):
        clobber_rows.append("            " + ", ".join(all_clobbers[i : i + 12]))
    clobber_str = ",\n".join(clobber_rows)

    return f"""// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// AUTO-GENERATED by gen_qr_tdm_m128n256_asm.py -- DO NOT HAND-EDIT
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
namespace qr_tdm_m128n256_asm {{

inline constexpr std::uint32_t kKStrideElems     = {K_STRIDE_ELEMS}u;
inline constexpr std::uint32_t kKStrideBytes     = {K_STRIDE_BYTES}u;
inline constexpr std::uint32_t kVStrideBytes     = {V_STRIDE_BYTES}u;
inline constexpr std::uint32_t kKPadInterval     = {int(256).bit_length() - 1 - 3}u;
inline constexpr std::uint32_t kKPadAmount       = {(K_STRIDE_BYTES - 256) // 4 - 1}u;
inline constexpr std::uint32_t kVPadInterval     = {int(256).bit_length() - 1 - 3}u;
inline constexpr std::uint32_t kVPadAmount       = {(V_STRIDE_BYTES - 256) // 4 - 1}u;
inline constexpr std::uint32_t kKHalfBytes       = {K_HALF_BYTES}u;
inline constexpr std::uint32_t kVHalfBytes       = {V_HALF_BYTES}u;
inline constexpr std::uint32_t kLdsK0            = {LDS_K[0]}u;
inline constexpr std::uint32_t kLdsV0            = {LDS_V[0]}u;
inline constexpr std::uint32_t kLdsV2            = {LDS_V[2]}u;
inline constexpr std::uint32_t kLdsBridge        = {LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsBridgeBytes   = {LDS_Q - LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsQ             = {LDS_Q}u;
inline constexpr std::uint32_t kLdsQBytes        = {K_HALF_BYTES}u;
inline constexpr std::uint32_t kLdsTotalBytes    = {LDS_TOTAL}u;
inline constexpr std::uint32_t kBrKG0            = {BR_K_G0}u;
inline constexpr std::uint32_t kBrKG1            = {BR_K_G1}u;
inline constexpr std::uint32_t kBrVG0            = {BR_V_G0}u;
inline constexpr std::uint32_t kBrVG1            = {BR_V_G1}u;
inline constexpr std::uint32_t kBrKStepLo        = {BR_K_STEP_LO}u;
inline constexpr std::uint32_t kBrKStepHi        = {BR_K_STEP_HI}u;
inline constexpr std::uint32_t kBrVStepLo        = {BR_V_STEP_LO}u;
inline constexpr std::uint32_t kBrVStepHi        = {BR_V_STEP_HI}u;
inline constexpr std::uint32_t kBrKStart         = {BR_K_START}u;
inline constexpr std::uint32_t kBrNumTiles       = {BR_NUM_TILES}u;
inline constexpr std::uint32_t kBrNumLeftMask    = {BR_NUM_LEFT_MASK}u;
inline constexpr std::uint32_t kBrNumSteady      = {BR_NUM_STEADY}u;
inline constexpr std::uint32_t kBrSeqlenK        = {BR_SEQLEN_K}u;
inline constexpr std::uint32_t kBrQOrigin        = {BR_Q_ORIGIN}u;
inline constexpr std::uint32_t kBrLeftMaskOff    = {BR_LEFT_MASK_OFF}u;
inline constexpr std::uint32_t kBrRightMaskOff   = {BR_RIGHT_MASK_OFF}u;
inline constexpr std::uint32_t kBrScaleLog2e     = {BR_SCALE_LOG2E}u;
inline constexpr std::uint32_t kBrSmemBase       = {BR_SMEM_BASE}u;
inline constexpr std::uint32_t kBrCsyncMask      = {BR_CSYNC_MASK}u;
inline constexpr std::uint32_t kBrFlushScratch   = {BR_FLUSH_SCRATCH}u;
inline constexpr std::uint32_t kBrQG0            = {BR_Q_G0}u;
inline constexpr std::uint32_t kBrQG1            = {BR_Q_G1}u;
inline constexpr std::uint32_t kBridgeMlOut      = {BR_ML_OUT}u;
inline constexpr std::uint32_t kBridgeMlLOffset  = {BR_ML_L0_OFF}u;
inline constexpr std::uint32_t kBridgePass1Off   = {BR_PASS1_OFFSET}u;
inline constexpr std::uint32_t kBridgeP0OTdm     = {BR_P0_O_TDM}u;
inline constexpr std::uint32_t kBridgeDqMeta     = {BR_DQ_META}u;
inline constexpr std::uint32_t kBrDqMetaLseLo    = {BR_DQ_META_LSE_LO}u;
inline constexpr std::uint32_t kBrDqMetaLseHi    = {BR_DQ_META_LSE_HI}u;
inline constexpr std::uint32_t kBrDqMetaValidQ   = {BR_DQ_META_VALID_Q}u;
inline constexpr std::uint32_t kBrDqMetaScaleNat = {BR_DQ_META_SCALE_NAT}u;
inline constexpr std::uint32_t kBrDqMetaHasPass1 = {BR_DQ_META_HAS_PASS1}u;
inline constexpr std::uint32_t kBridgeP1OTdm     = {BR_P1_O_TDM}u;

// DO NOT EDIT THIS INLINE-ASM BODY BY HAND: regenerate via gen_qr_tdm_m128n256_asm.py
// (verified in CI by --check in test_fmha_fwd_codegen.py).
// clang-format off
#define CK_TILE_QR_TDM_M128N256_CSYNC_ON(...) __VA_ARGS__
#define CK_TILE_QR_TDM_M128N256_CSYNC_OFF(...) ""
#define CK_TILE_QR_TDM_M128N256_ASM_BODY(WMMA_OP, CVT_OP, CSYNC, NOCSYNC) \\
{chr(10).join(macro_lines)}
// clang-format on

// DO NOT HAND-EDIT THE INLINE-ASM BELOW: generated by gen_qr_tdm_m128n256_asm.py.
// Caller contract: LLVM inline-ASM rejects register names >= v256, so the clobber list stops at
// v255 even though the body overwrites Banks 1..3 (v256..v1023) via s_set_vgpr_msb. Callers MUST
// call reserve_1024_vgprs_cold() on a cold exit path, pin live post-ASM VGPRs (e.g. tid) in
// Bank 0 (v0..v255), and enforce zero compiler high-VGPR leaks via
// check_qr_tdm_sched_resources.cmake.
template <bool IsFp16, bool HasClusterSync>
CK_TILE_DEVICE void run_m128n256_asm_mainloop([[maybe_unused]] std::uint32_t bridge_lds_addr,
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
            CK_TILE_QR_TDM_M128N256_ASM_BODY("v_wmma_f32_16x16x32_bf16",
                                             "v_cvt_pk_bf16_f32",
                                             CK_TILE_QR_TDM_M128N256_CSYNC_ON,
                                             CK_TILE_QR_TDM_M128N256_CSYNC_OFF)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else if constexpr(IsFp16 && HasClusterSync)
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N256_ASM_BODY("v_wmma_f32_16x16x32_f16",
                                             "v_cvt_pk_f16_f32",
                                             CK_TILE_QR_TDM_M128N256_CSYNC_ON,
                                             CK_TILE_QR_TDM_M128N256_CSYNC_OFF)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else if constexpr(!IsFp16 && !HasClusterSync)
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N256_ASM_BODY("v_wmma_f32_16x16x32_bf16",
                                             "v_cvt_pk_bf16_f32",
                                             CK_TILE_QR_TDM_M128N256_CSYNC_OFF,
                                             CK_TILE_QR_TDM_M128N256_CSYNC_ON)
            :
            : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
            :
{clobber_str}
        );
    }}
    else
    {{
        asm volatile(
            CK_TILE_QR_TDM_M128N256_ASM_BODY("v_wmma_f32_16x16x32_f16",
                                             "v_cvt_pk_f16_f32",
                                             CK_TILE_QR_TDM_M128N256_CSYNC_OFF,
                                             CK_TILE_QR_TDM_M128N256_CSYNC_ON)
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
                  "run_m128n256_asm_mainloop requires a gfx1250 or gfx1250-strict device target");
#endif
}}

#undef CK_TILE_QR_TDM_M128N256_ASM_BODY
#undef CK_TILE_QR_TDM_M128N256_CSYNC_OFF
#undef CK_TILE_QR_TDM_M128N256_CSYNC_ON

using f32x4_t   = float __attribute__((ext_vector_type(4)));
using f32x8_t   = float __attribute__((ext_vector_type(8)));
using bf16x16_t = __bf16 __attribute__((ext_vector_type(16)));

// Compact cold pure-C++ block (~2.1 KiB vs ~8.5 KiB scalar/vec4) placed after the hot
// s_endpgm path to force ELF .vgpr_count in [1009, 1024] (gfx1250 allocates VGPRs in 16-VGPR
// granules, so >= 1009 reserves the full 1024-VGPR file for manual s_set_vgpr_msb Banks 1..3
// while leaving register-allocator headroom against ROCm 10.4 spills).
// Zero scratch spills and zero compiler high-VGPR leaks outside ASM are verified by
// check_qr_tdm_sched_resources.cmake.
CK_TILE_DEVICE void
reserve_1024_vgprs_cold(float* sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    if(__builtin_expect(cold_flag == 0xFFFFFFFFu, 0))
    {{
        // Unique cold-entry marker surviving into disassembly so check_qr_tdm_sched_resources.cmake
        // stops hot post-ASM leak scanning here even if LLVM tail-merges the hot s_endpgm earlier.
        asm volatile("s_mov_b32 s74, 0x7654322e" : "+v"(tid)::"s74", "memory");
        constexpr int NV   = 125;
        const f32x8_t* p8  = reinterpret_cast<const f32x8_t*>(sink_ptr + tid * 8u);
        const bf16x16_t sa = __builtin_bit_cast(bf16x16_t, p8[0]);
        const f32x4_t* p4  = reinterpret_cast<const f32x4_t*>(sink_ptr + tid * 4u + 1024u);
        const f32x4_t ex   = p4[0];
        f32x8_t r[NV];
        f32x8_t cur = p8[1];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {{
            cur  = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, sa, 0, sa, 0, cur, false, false);
            r[i] = cur;
        }}
        __syncthreads();
        f32x8_t acc = r[NV - 1];
#pragma unroll
        for(int i = 0; i + 1 < NV; i += 2)
        {{
            const bf16x16_t a = __builtin_bit_cast(bf16x16_t, r[i]);
            const bf16x16_t b = __builtin_bit_cast(bf16x16_t, r[i + 1]);
            acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, acc, false, false);
        }}
        sink_ptr[tid] = acc[0] + acc[1] + ex[0] + ex[1] + ex[2] + ex[3];
    }}
#else
    (void)sink_ptr;
    (void)tid;
    (void)cold_flag;
#endif
}}

}} // namespace qr_tdm_m128n256_asm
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
                f"OUT-OF-DATE: {out_path} does not match gen_qr_tdm_m128n256_asm.py",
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
    _default_out = str(
        Path(__file__).with_name(
            "block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp"
        )
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default=_default_out)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    sys.exit(
        generate_header(
            Path(args.output),
            check=args.check,
            quiet=args.quiet,
        )
    )
