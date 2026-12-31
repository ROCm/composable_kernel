# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared gfx1250 inline-ASM emitter, WSM=2 hazard auditor, LDS flush auditor, and macro formatter.

Used by both ``gen_qr_tdm_m128n128_asm.py`` (2-bank 512-VGPR occ=2) and
``gen_qr_tdm_m128n256_asm.py`` (4-bank 1024-VGPR occ=1).
"""

from __future__ import annotations

import re
import textwrap
from typing import Dict, Tuple


# Common 16-byte bridge parameter blocks loaded into VGPRs by both M128xN128 and M128xN256
# inline-ASM mainloops (bytes 0..47 K TDM, 64..111 V TDM, 128..191 scalar args).
_BR_LOAD_BLOCKS = (0, 16, 32, 64, 80, 96, 128, 144, 160, 176)


def _br_vslot(
    br_base: int, byte_off: int, load_blocks: tuple[int, ...] = _BR_LOAD_BLOCKS
) -> int:
    """Map a bridge byte offset to the loaded VGPR slot in br_base + [0..39]."""
    assert (byte_off & 3) == 0
    blk = byte_off & ~15
    assert blk in load_blocks, (
        f"Bridge offset {byte_off} not covered by _BR_LOAD_BLOCKS"
    )
    return br_base + load_blocks.index(blk) * 4 + ((byte_off & 15) >> 2)


class AsmEmitter:
    """Emits gfx1250 assembly lines with automatic physical->8-bit VGPR bank tracking."""

    def __init__(
        self,
        *,
        max_vgprs: int,
        scale_sreg: int,
        scale_in_src0: bool = False,
    ) -> None:
        assert max_vgprs in (512, 1024), f"Unsupported VGPR budget: {max_vgprs}"
        assert (scale_sreg & 1) == 0, f"SGPR scale pair must be even: s{scale_sreg}"
        self.max_vgprs = max_vgprs
        self.num_banks = max_vgprs >> 8
        self.scale_sreg = scale_sreg
        self.scale_in_src0 = scale_in_src0
        self.lines: list[str] = []
        self.msb: list[int] | None = None  # [dst, src2, src1, src0]

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def comment(self, text: str) -> None:
        self.lines.append(f"// {text}")

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.msb = None

    def reset_msb(self, val: int = 0) -> None:
        self.raw(f"s_set_vgpr_msb 0x{val:02X}")
        self.msb = [(val >> 6) & 3, (val >> 4) & 3, (val >> 2) & 3, val & 3]

    def set_msb_bank(self, b: int) -> None:
        """Set all 4 operand banks to `b` (`b * 0x55`: 0x00, 0x55, 0xAA, 0xFF)."""
        assert 0 <= b < self.num_banks, f"VGPR bank out of range: {b}"
        self.set_msb(dst=b, src2=b, src1=b, src0=b)

    def set_msb(
        self,
        dst: int | None = None,
        src2: int | None = None,
        src1: int | None = None,
        src0: int | None = None,
    ) -> None:
        req = [dst, src2, src1, src0]
        if self.msb is None:
            cur = [0 if x is None else x for x in req]
            val = (cur[0] << 6) | (cur[1] << 4) | (cur[2] << 2) | cur[3]
            self.raw(f"s_set_vgpr_msb 0x{val:02X}")
            self.msb = cur
            return
        need = False
        prev_val = (
            (self.msb[0] << 6) | (self.msb[1] << 4) | (self.msb[2] << 2) | self.msb[3]
        )
        nxt = list(self.msb)
        for i, x in enumerate(req):
            if x is not None and nxt[i] != x:
                nxt[i] = x
                need = True
        if need:
            val = (nxt[0] << 6) | (nxt[1] << 4) | (nxt[2] << 2) | nxt[3]
            imm16 = (prev_val << 8) | val
            self.raw(f"s_set_vgpr_msb 0x{imm16:x}")
            self.msb = nxt

    def _bank(self, v: int) -> int:
        assert 0 <= v < self.max_vgprs, f"VGPR out of {self.max_vgprs} range: {v}"
        return v >> 8

    @staticmethod
    def _vr(v: int) -> str:
        return f"v{v & 255}"

    @staticmethod
    def _vrange(v: int, count: int) -> str:
        assert (v >> 8) == ((v + count - 1) >> 8), (
            f"VGPR range crosses bank: v[{v}:{v + count - 1}]"
        )
        lo = v & 255
        return f"v[{lo}:{lo + count - 1}]"

    def wmma(self, dst: int, a: int, b: int, c: int | None) -> None:
        # Enforce gfx1250 zero-collision %8 parity law on every accumulating WMMA.
        if c is not None:
            assert ((b >> 2) & 1) != ((dst >> 2) & 1), (
                f"WMMA %8 parity collision: dst=v{dst}, src0=v{a}, src1=v{b}, src2=v{c}"
            )
        b_dst = self._bank(dst)
        b_a = self._bank(a)
        b_b = self._bank(b)
        b_c = b_dst if c is None else self._bank(c)
        self.set_msb(dst=b_dst, src2=b_c, src1=b_b, src0=b_a)
        c_str = "0" if c is None else self._vrange(c, 8)
        self.raw(
            f"v_wmma_f32_16x16x32_bf16 {self._vrange(dst, 8)}, {self._vrange(a, 8)}, {self._vrange(b, 8)}, {c_str}"
        )

    def ds_load_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(dst=self._bank(dst), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_load_tr16_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(dst=self._bank(dst), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_tr16_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_store_b32(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src1=self._bank(data), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b32 {self._vr(addr)}, {self._vr(data)}{off}")

    def ds_store_b128(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src1=self._bank(data), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b128 {self._vr(addr)}, {self._vrange(data, 4)}{off}")

    def v_mov_imm(self, dst: int, imm: str) -> None:
        self.set_msb(dst=self._bank(dst))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {imm}")

    def v_mov_v(self, dst: int, src: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {self._vr(src)}")

    def v_max3_num(self, dst: int, s0: int, s1: int, s2: int) -> None:
        self.set_msb(
            dst=self._bank(dst),
            src2=self._bank(s2),
            src1=self._bank(s1),
            src0=self._bank(s0),
        )
        self.raw(
            f"v_max3_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}, {self._vr(s2)}"
        )

    def v_max_num(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_max_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_exp(self, dst: int, src: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_exp_f32 {self._vr(dst)}, {self._vr(src)}")

    def v_pk_fma_scale(self, dst: int, src_v: int, s2: int) -> None:
        assert (dst & 1) == 0 and (src_v & 1) == 0 and (s2 & 1) == 0
        s_pair = f"s[{self.scale_sreg}:{self.scale_sreg + 1}]"
        if self.scale_in_src0:
            self.set_msb(
                dst=self._bank(dst), src2=self._bank(s2), src1=self._bank(src_v)
            )
            self.raw(
                f"v_pk_fma_f32 {self._vrange(dst, 2)}, {s_pair}, "
                f"{self._vrange(src_v, 2)}, {self._vrange(s2, 2)} op_sel_hi:[0,1,1]"
            )
        else:
            self.set_msb(
                dst=self._bank(dst), src2=self._bank(s2), src0=self._bank(src_v)
            )
            self.raw(
                f"v_pk_fma_f32 {self._vrange(dst, 2)}, {self._vrange(src_v, 2)}, "
                f"{s_pair}, {self._vrange(s2, 2)} op_sel_hi:[1,0,1]"
            )

    def v_pk_mul(self, dst: int, s0: int, s1: int) -> None:
        assert (dst & 1) == 0 and (s0 & 1) == 0 and (s1 & 1) == 0
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(
            f"v_pk_mul_f32 {self._vrange(dst, 2)}, {self._vrange(s0, 2)}, {self._vrange(s1, 2)}"
        )

    def v_pk_add(self, dst: int, s0: int, s1: int) -> None:
        assert (dst & 1) == 0 and (s0 & 1) == 0 and (s1 & 1) == 0
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(
            f"v_pk_add_f32 {self._vrange(dst, 2)}, {self._vrange(s0, 2)}, {self._vrange(s1, 2)}"
        )

    def v_cvt_pk_bf16(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_cvt_pk_bf16_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")


def _strip_asm_variant(asm_body: str, drop_tag: str) -> str:
    """Return expanded assembly for one variant by dropping ``@<drop_tag>_BEGIN..END`` blocks."""
    assert drop_tag in ("CSYNC", "NOCSYNC"), f"Unsupported drop_tag: {drop_tag!r}"
    begin_drop = f"// @{drop_tag}_BEGIN"
    end_drop = f"// @{drop_tag}_END"
    keep_tag = "NOCSYNC" if drop_tag == "CSYNC" else "CSYNC"
    begin_keep = f"// @{keep_tag}_BEGIN"
    end_keep = f"// @{keep_tag}_END"
    out: list[str] = []
    state = "plain"
    for line in asm_body.splitlines():
        st = line.strip()
        if st == begin_drop:
            assert state == "plain", f"Nested {begin_drop} inside {state}"
            state = "drop"
            continue
        if st == end_drop:
            assert state == "drop", f"Unmatched {end_drop}"
            state = "plain"
            continue
        if st == begin_keep:
            assert state == "plain", f"Nested {begin_keep} inside {state}"
            state = "keep"
            continue
        if st == end_keep:
            assert state == "keep", f"Unmatched {end_keep}"
            state = "plain"
            continue
        if state != "drop":
            out.append(line)
    assert state == "plain", f"Unclosed variant block: {state}"
    return "\n".join(out)


def _parse_vregs_for_audit(tok: str, bank: int) -> list[int]:
    raw = tok.strip().rstrip(",")
    if not raw:
        return []
    # Strip trailing instruction modifiers (e.g. "v18 offset:9408", "v[20:21] op_sel_hi:[0,1,1]").
    base = raw.split()[0]
    # Strip leading sign / abs / neg wrappers (e.g. "-v126", "|v126|", "-|v126|", "abs(v3)", "neg(v3)").
    changed = True
    while changed:
        changed = False
        if base.startswith("-"):
            base = base[1:]
            changed = True
        if base.startswith("|") and base.endswith("|"):
            base = base[1:-1]
            changed = True
        for fn in ("abs(", "neg("):
            if base.startswith(fn) and base.endswith(")"):
                base = base[len(fn) : -1]
                changed = True
    m = re.match(r"^v\[(\d+):(\d+)\]$", base)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if hi < lo or hi >= 256:
            raise AssertionError(f"Out-of-range VGPR range in WSM=2 audit: {tok!r}")
        return [bank * 256 + r for r in range(lo, hi + 1)]
    m = re.match(r"^v(\d+)$", base)
    if m:
        r = int(m.group(1))
        if r >= 256:
            raise AssertionError(f"Out-of-range VGPR index in WSM=2 audit: {tok!r}")
        return [bank * 256 + r]
    # Fail closed on any VGPR-like operand that did not match (vcc/vcc_lo/vcc_hi are scalar condition masks).
    if re.match(r"^v(?:\d|\[)", base):
        raise AssertionError(f"Unparseable VGPR operand in WSM=2 audit: {tok!r}")
    return []


# gfx1250 WAVE_SCHED_MODE=2 minimum spacing thresholds under the concurrent-issue lower-bound
# model: age = max(wmma_cycles, other_cycles) with WMMA=8c (16x16x32 b16), TRANS=4c, VALU/DS=1c,
# SALU/TDM=0c. Because a wave may co-execute VALU/TRANS under its own WMMA, taking max() prevents
# additive over-counting of overlapping VALUs.
#
# Provenance and validated scope:
#   - Derived from gfx1250 16x16x32 b16 WMMA/TRANS/VALU/DS issue and pipeline latencies, AITER
#     gfx1250 FMHA hand-written reference schedules, and empirical silicon stress validation -- these
#     are schedule-regression audit floors, NOT architectural ISA guarantees across future targets.
#   - Hardware-validated on gfx1250 (gfx_target_version 120500, PCI device_id 0x75c1, rev_id 0x00,
#     chip_rev_id 0x11, external_rev_id 0x04) across 256-CU / 8-XCC and 96-CU / 3-XCC topologies
#     (ROCm 10.1-10.3 / clang 24). gfx1250-strict shares the same silicon microarchitecture and is
#     compile-enabled and gate-checked, though hardware runs were executed on gfx1250 (not
#     separately run on gfx1250-strict); gfx1251+ uses the C++ qr_tdm_sched pipeline.
#   - WAR:WMMA->DS floor is set to 40c (age includes the reading WMMA itself at 8c plus 4
#     intervening WMMAs = 40c, matching M128xN256's actual minimum; M128xN128 keeps >= 6
#     intervening WMMAs = 56c) so schedule edits cannot shrink spacing to 1-3 intervening WMMAs.
#   - DS-load RAW/RAW_ACC dependencies are never waived by issue distance and must be explicitly
#     retired by FIFO s_wait_dscnt.
WSM2_MIN_RULES: dict[str, int] = {
    "RAW:WMMA->VALU": 24,
    "RAW:WMMA->TRANS": 24,
    "RAW:TRANS->VALU": 8,
    "RAW:VALU->TRANS": 1,
    "RAW:VALU->VALU": 1,
    "RAW:VALU->WMMA": 8,
    "RAW:VALU->DS": 8,
    "RAW_ACC:VALU->WMMA": 16,
    "RAW_ACC:WMMA->WMMA": 16,
    "RAW_ACC:TRANS->WMMA": 16,
    "WAR:WMMA->VALU": 16,
    "WAR:WMMA->TRANS": 16,
    "WAR:WMMA->DS": 40,
    "WAR:WMMA->WMMA": 16,
    "WAR:VALU->VALU": 1,
    "WAR:VALU->TRANS": 1,
    "WAR:VALU->WMMA": 1,
    "WAR:VALU->DS": 1,
    "WAR:TRANS->VALU": 8,
    "WAR:TRANS->TRANS": 8,
    "WAR:TRANS->WMMA": 8,
    "WAR:DS->VALU": 8,
    "WAR:DS->WMMA": 8,
    "WAR:VMEM->WMMA": 16,
    "WAW:WMMA->WMMA": 16,
    "WAW:WMMA->VALU": 16,
    "WAW:WMMA->TRANS": 16,
    "WAW:TRANS->VALU": 8,
    "WAW:TRANS->WMMA": 8,
    "WAW:VALU->WMMA": 8,
    "WAW:VALU->TRANS": 1,
    "WAW:VALU->VALU": 1,
    "WAW:VALU->DS": 8,
    "WAW:DS->DS": 1,
}


def format_wsm2_hazard_contract(rules: dict[str, int] = WSM2_MIN_RULES) -> str:
    """Render the exact WSM=2 hazard contract lines directly from WSM2_MIN_RULES."""
    groups = ("RAW", "RAW_ACC", "WAR", "WAW")
    lines: list[str] = []
    for grp in groups:
        items = [
            f"{k.split(':', 1)[1]}>={v}c"
            for k, v in rules.items()
            if k.startswith(grp + ":")
        ]
        if items:
            lines.append(
                textwrap.fill(
                    ", ".join(items),
                    width=100,
                    initial_indent=f"// - {grp}: ",
                    subsequent_indent="//   ",
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
    lines.append(
        textwrap.fill(
            "any unwaited RAW/RAW_ACC from DS load fails closed regardless of issue distance "
            "(requires FIFO s_wait_dscnt)",
            width=100,
            initial_indent="// - DS_LOAD_RAW: ",
            subsequent_indent="//   ",
            break_long_words=False,
            break_on_hyphens=False,
        )
    )
    lines.append(
        textwrap.fill(
            "schedule-audit floors anchored on gfx1250 WMMA/TRANS/VALU/DS latencies, AITER "
            "gfx1250 FMHA reference spacing, and hardware validation on gfx1250 (0x75c1, "
            "rev_id 0x00 / chip_rev_id 0x11 / external_rev_id 0x04; 256-CU/8-XCC and "
            "96-CU/3-XCC, ROCm 10.1-10.3 / clang 24; gfx1250-strict shares the same silicon and "
            "is compile/gate-checked but not separately run on hardware); not an architectural "
            "ISA guarantee for gfx1251+",
            width=100,
            initial_indent="// - Scope: ",
            subsequent_indent="//   ",
            break_long_words=False,
            break_on_hyphens=False,
        )
    )
    return "\n".join(lines)


def _audit_wsm2_hazards(
    asm_body: str,
    quiet: bool = False,
    name: str = "M128xN128",
) -> dict[str, int]:
    """Full-CFG fixpoint RAW/WAR/WAW audit across all WAVE_SCHED_MODE=2 regions.

    - Splits basic blocks both at labels and immediately after every branch instruction so
      taken mid-block branches are never credited with skipped instructions.
    - Tracks producers/readers across BOTH WSM=0 and WSM=2 so mode-0 producers read after
      switching to WSM=2 are audited rather than silently skipped.
    - Propagates per-(physical_vgpr, op_kind) 2-tuple ages (wmma_cycles, other_cycles) to a
      CFG fixpoint and checks age = max(wmma_cycles, other_cycles), giving a conservative
      concurrent-issue lower bound even when VALU/TRANS co-execute under WMMA.
    - Models wait granularity:
        * s_wait_alu depctr_va_vdst(0) clears WMMA/VALU/TRANS write ages only (not DS reads).
        * s_wait_alu depctr_vm_vsrc(0) clears DS/VMEM read ages.
        * s_wait_alu scalar waits (e.g. depctr_va_sdst(0)) do NOT clear VGPR ages.
        * s_wait_dscnt N retires only DS writes/reads with at least N newer DS ops behind them
          in the per-wave FIFO (partial waits keep the newest N DS ops in flight).
        * unrecognized s_wait_alu / s_wait_dscnt forms fail closed.
        * s_barrier_wait does NOT clear ALU dependency ages.
    - Fails closed on any observed WSM=2 RAW/RAW_ACC/WAR/WAW dependency kind missing from
      WSM2_MIN_RULES.
    """
    raw_items: list[tuple[str, str]] = []
    for raw in asm_body.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("//") or ln.startswith("@"):
            continue
        if ln.endswith(":"):
            raw_items.append(("LBL", ln[:-1]))
        else:
            raw_items.append(("INS", ln))

    # Build basic blocks split at EVERY label AND immediately after EVERY branch instruction.
    blocks: dict[str, list[str]] = {}
    block_order: list[str] = []
    cur_lbl = "__entry__"
    cur: list[str] = []
    anon_id = 0

    def flush_block() -> None:
        nonlocal cur
        blocks[cur_lbl] = cur
        block_order.append(cur_lbl)
        cur = []

    for tag, val in raw_items:
        if tag == "LBL":
            if cur or cur_lbl not in blocks:
                flush_block()
            cur_lbl = val
            if cur_lbl in blocks:
                raise AssertionError(f"Duplicate label in {name} ASM: {cur_lbl}")
        else:
            cur.append(val)
            if re.match(r"^s_(?:c)?branch", val):
                flush_block()
                anon_id += 1
                cur_lbl = f"__post_br_{anon_id}__"
    flush_block()

    succs: dict[str, list[str]] = {}
    for bi, lbl in enumerate(block_order):
        ins = blocks[lbl]
        outs: list[str] = []
        uncond = False
        if ins:
            last = ins[-1]
            m = re.match(r"^s_branch\s+(\.L_\w+)", last)
            if m:
                outs.append(m.group(1))
                uncond = True
            else:
                mc = re.match(r"^s_cbranch_\w+\s+(\.L_\w+)", last)
                if mc:
                    outs.append(mc.group(1))
        if not uncond and bi + 1 < len(block_order):
            outs.append(block_order[bi + 1])
        succs[lbl] = outs

    def decode_inst(ln: str, msb: int):
        parts = ln.split(None, 1)
        op = parts[0]
        if len(parts) > 1:
            # Strip trailing modifiers (e.g. op_sel_hi:[0,1,1], offset:9408, clamp) before splitting operands on commas.
            op_str = re.sub(
                r"\s+(?:op_sel\w*|offset|neg_\w+|mul|th)\s*:\S*|\s+clamp\b",
                "",
                parts[1],
            )
            ops = [x.strip() for x in op_str.split(",")]
        else:
            ops = []
        b_s0, b_s1, b_s2, b_d = (
            (msb >> 0) & 3,
            (msb >> 2) & 3,
            (msb >> 4) & 3,
            (msb >> 6) & 3,
        )
        if op.startswith("v_wmma_"):
            return (
                "WMMA",
                8,
                0,
                _parse_vregs_for_audit(ops[0], b_d),
                _parse_vregs_for_audit(ops[1], b_s0)
                + _parse_vregs_for_audit(ops[2], b_s1),
                _parse_vregs_for_audit(ops[3], b_s2),
            )
        if op in ("v_exp_f32", "v_rcp_f32", "v_log_f32", "v_log_f32_e32"):
            return (
                "TRANS",
                0,
                4,
                _parse_vregs_for_audit(ops[0], b_d),
                _parse_vregs_for_audit(ops[1], b_s0),
                [],
            )
        if op.startswith("v_"):
            if op == "v_nop":
                return ("VALU", 0, 1, [], [], [])
            if op in ("v_readfirstlane_b32", "v_readlane_b32"):
                return ("VALU", 0, 1, [], _parse_vregs_for_audit(ops[1], b_s0), [])
            if op.startswith("v_cmp"):
                r: list[int] = []
                for idx, tok in enumerate(ops[1:]):
                    r.extend(
                        _parse_vregs_for_audit(
                            tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else 0
                        )
                    )
                return ("VALU", 0, 1, [], r, [])
            r: list[int] = []
            for idx, tok in enumerate(ops[1:]):
                r.extend(
                    _parse_vregs_for_audit(
                        tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else 0
                    )
                )
            return ("VALU", 0, 1, _parse_vregs_for_audit(ops[0], b_d), r, [])
        if op.startswith("ds_load"):
            return (
                "DS",
                0,
                1,
                _parse_vregs_for_audit(ops[0], b_d),
                _parse_vregs_for_audit(ops[1], b_s0),
                [],
            )
        if op.startswith("ds_store") or op.startswith("ds_or"):
            return (
                "DS",
                0,
                1,
                [],
                _parse_vregs_for_audit(ops[0], b_s0)
                + _parse_vregs_for_audit(ops[1], b_s1),
                [],
            )
        if op.startswith("global_store"):
            return (
                "VMEM",
                0,
                1,
                [],
                _parse_vregs_for_audit(ops[0], b_s0)
                + _parse_vregs_for_audit(ops[1], b_s1),
                [],
            )
        return None

    # Full-CFG worklist fixpoint on minimum cycle ages (capped at HORIZON=256 cycles).
    # Maps are indexed as vr -> {op_kind: (wmma_cycles, other_cycles)} for O(1) per-VGPR lookup.
    # State is keyed by (block_label, wsm, msb) so shared subroutines entered under different
    # s_set_vgpr_msb banks are audited independently in EVERY reachable bank.
    HORIZON = 256
    DS_HORIZON = 64
    AgeMap = Dict[int, Dict[str, Tuple[int, int]]]
    DsPosMap = Dict[int, int]
    in_state: dict[tuple[str, int, int], tuple[AgeMap, AgeMap, DsPosMap, DsPosMap]] = {
        ("__entry__", 0, 0): ({}, {}, {}, {})
    }
    work: list[tuple[str, int, int]] = [("__entry__", 0, 0)]
    in_work: set[tuple[str, int, int]] = {("__entry__", 0, 0)}
    mins: dict[str, int] = {}
    worst: dict[str, tuple[str, int, str]] = {}

    def clone_map(src: AgeMap) -> AgeMap:
        return {vr: dict(km) for vr, km in src.items()}

    def filter_kinds(src: AgeMap, drop_kinds: tuple[str, ...]) -> AgeMap:
        out: AgeMap = {}
        for vr, km in src.items():
            nkm = {k: v for k, v in km.items() if k not in drop_kinds}
            if nkm:
                out[vr] = nkm
        return out

    def advance_map(
        src: AgeMap, dw: int, do: int, keep_kinds: tuple[str, ...] = ()
    ) -> AgeMap:
        out: AgeMap = {}
        for vr, km in src.items():
            nkm = {}
            for k, (wc, oc) in km.items():
                nwc = wc + dw
                noc = oc + do
                if k in keep_kinds:
                    nkm[k] = (
                        nwc if nwc < HORIZON else HORIZON,
                        noc if noc < HORIZON else HORIZON,
                    )
                elif (nwc if nwc >= noc else noc) < HORIZON:
                    nkm[k] = (nwc, noc)
            if nkm:
                out[vr] = nkm
        return out

    def record_min(key: str, dist: int, blk: str, vr: int, line: str) -> None:
        if key not in mins or dist < mins[key]:
            mins[key] = dist
            worst[key] = (blk, vr, line)

    while work:
        b, wsm, msb = work.pop(0)
        in_work.discard((b, wsm, msb))
        w_in, r_in, dsw_in, dsr_in = in_state[(b, wsm, msb)]
        w_ages = clone_map(w_in)
        r_ages = clone_map(r_in)
        ds_w_pos = dict(dsw_in)
        ds_r_pos = dict(dsr_in)
        for ln in blocks[b]:
            m = re.match(
                r"^s_setreg_imm32_b32 hwreg\(HW_REG_WAVE_SCHED_MODE, 0, 2\), (\d+)", ln
            )
            if m:
                wsm = int(m.group(1))
                continue
            m = re.match(r"^s_set_vgpr_msb\s+(0x[0-9a-fA-F]+|\d+)", ln)
            if m:
                msb = int(m.group(1), 0)
                continue
            if ln.startswith("s_wait_alu"):
                handled = False
                if "depctr_va_vdst(0)" in ln:
                    w_ages = filter_kinds(w_ages, ("WMMA", "VALU", "TRANS"))
                    handled = True
                if "depctr_vm_vsrc(0)" in ln:
                    r_ages = filter_kinds(r_ages, ("DS", "VMEM"))
                    ds_r_pos.clear()
                    handled = True
                if any(
                    tok in ln
                    for tok in (
                        "depctr_va_sdst(0)",
                        "depctr_sa_sdst(0)",
                        "depctr_va_scc(0)",
                        "depctr_va_vcc(0)",
                        "depctr_va_exec(0)",
                    )
                ):
                    handled = True
                if not handled:
                    raise AssertionError(
                        f"{name} WSM=2 audit unrecognized s_wait_alu: {ln!r}"
                    )
                continue
            if ln.startswith("s_wait_dscnt"):
                m = re.match(r"^s_wait_dscnt\s+(0x[0-9a-fA-F]+|\d+)$", ln)
                if not m:
                    raise AssertionError(
                        f"{name} WSM=2 audit unparseable s_wait_dscnt: {ln!r}"
                    )
                wait_n = int(m.group(1), 0)
                for vr in [v for v, pos in ds_w_pos.items() if pos >= wait_n]:
                    del ds_w_pos[vr]
                    km = w_ages.get(vr)
                    if km and "DS" in km:
                        del km["DS"]
                        if not km:
                            del w_ages[vr]
                for vr in [v for v, pos in ds_r_pos.items() if pos >= wait_n]:
                    del ds_r_pos[vr]
                    km = r_ages.get(vr)
                    if km and "DS" in km:
                        del km["DS"]
                        if not km:
                            del r_ages[vr]
                continue
            info = decode_inst(ln, msb)
            if info is None:
                continue
            kind, wcost, ocost, w, r, r_acc = info
            if wsm == 2:
                for vr in r:
                    km = w_ages.get(vr)
                    if km:
                        for wk, (wc, oc) in km.items():
                            dist = wc if wc >= oc else oc
                            if wk == "DS":
                                raise AssertionError(
                                    f"{name} WSM=2 unwaited DS load RAW:DS->{kind} on v{vr} "
                                    f"(age={dist}c, dscnt_pos={ds_w_pos.get(vr)}) in {b}: {ln}"
                                )
                            record_min(f"RAW:{wk}->{kind}", dist, b, vr, ln)
                for vr in r_acc:
                    km = w_ages.get(vr)
                    if km:
                        for wk, (wc, oc) in km.items():
                            dist = wc if wc >= oc else oc
                            if wk == "DS":
                                raise AssertionError(
                                    f"{name} WSM=2 unwaited DS load RAW_ACC:DS->{kind} on v{vr} "
                                    f"(age={dist}c, dscnt_pos={ds_w_pos.get(vr)}) in {b}: {ln}"
                                )
                            record_min(f"RAW_ACC:{wk}->{kind}", dist, b, vr, ln)
                for vr in w:
                    rkm = r_ages.get(vr)
                    if rkm:
                        for rk, (wc, oc) in rkm.items():
                            record_min(
                                f"WAR:{rk}->{kind}", wc if wc >= oc else oc, b, vr, ln
                            )
                    wkm = w_ages.get(vr)
                    if wkm:
                        for wk, (wc, oc) in wkm.items():
                            record_min(
                                f"WAW:{wk}->{kind}", wc if wc >= oc else oc, b, vr, ln
                            )
            # Advance all ages (pruning non-DS beyond HORIZON; DS writes persist until retired by
            # FIFO s_wait_dscnt) and record current op in BOTH WSM=0 and WSM=2.
            w_ages = advance_map(w_ages, wcost, ocost, keep_kinds=("DS",))
            r_ages = advance_map(r_ages, wcost, ocost)
            if kind == "DS":
                ds_w_pos = {
                    vr: (pos + 1 if pos + 1 < DS_HORIZON else DS_HORIZON)
                    for vr, pos in ds_w_pos.items()
                    if "DS" in w_ages.get(vr, ())
                }
                ds_r_pos = {
                    vr: (pos + 1 if pos + 1 < DS_HORIZON else DS_HORIZON)
                    for vr, pos in ds_r_pos.items()
                    if "DS" in r_ages.get(vr, ())
                }
                for vr in w:
                    ds_w_pos[vr] = 0
                for vr in r:
                    ds_r_pos[vr] = 0
            for vr in w:
                w_ages.setdefault(vr, {})[kind] = (wcost, ocost)
            for vr in r + r_acc:
                r_ages.setdefault(vr, {})[kind] = (wcost, ocost)

        for s in succs[b]:
            sk = (s, wsm, msb)
            if sk not in in_state:
                in_state[sk] = (
                    clone_map(w_ages),
                    clone_map(r_ages),
                    dict(ds_w_pos),
                    dict(ds_r_pos),
                )
                work.append(sk)
                in_work.add(sk)
            else:
                sw, sr, sdsw, sdsr = in_state[sk]
                changed = False
                for src_m, dst_m in ((w_ages, sw), (r_ages, sr)):
                    for vr, km in src_m.items():
                        dkm = dst_m.get(vr)
                        if dkm is None:
                            dst_m[vr] = dict(km)
                            changed = True
                        else:
                            for k, (wc, oc) in km.items():
                                cur_v = dkm.get(k)
                                if cur_v is None:
                                    dkm[k] = (wc, oc)
                                    changed = True
                                else:
                                    nwc = wc if wc < cur_v[0] else cur_v[0]
                                    noc = oc if oc < cur_v[1] else cur_v[1]
                                    if nwc != cur_v[0] or noc != cur_v[1]:
                                        dkm[k] = (nwc, noc)
                                        changed = True
                for src_p, dst_p in ((ds_w_pos, sdsw), (ds_r_pos, sdsr)):
                    for vr, pos in src_p.items():
                        cur_p = dst_p.get(vr)
                        if cur_p is None or pos < cur_p:
                            dst_p[vr] = pos
                            changed = True
                if changed and sk not in in_work:
                    work.append(sk)
                    in_work.add(sk)

    unruled = sorted(k for k in mins if k not in WSM2_MIN_RULES)
    if unruled:
        raise AssertionError(
            f"{name} WSM=2 unruled hazard kind(s) observed: { {k: (mins[k], worst[k]) for k in unruled} }"
        )
    for key, req in WSM2_MIN_RULES.items():
        if key in mins and mins[key] < req:
            raise AssertionError(
                f"{name} WSM=2 hazard violation {key}: min={mins[key]} < {req} cycles at {worst[key]}"
            )
    if not quiet:
        key_summary = ", ".join(
            f"{k}={mins[k]}c"
            for k in (
                "RAW:WMMA->VALU",
                "RAW:TRANS->VALU",
                "RAW:VALU->WMMA",
                "RAW_ACC:VALU->WMMA",
                "RAW_ACC:WMMA->WMMA",
                "WAR:WMMA->VALU",
                "WAR:WMMA->DS",
                "WAR:WMMA->WMMA",
            )
            if k in mins
        )
        print(
            f"  {name} WSM=2 full-CFG fixpoint hazard audit ({len(blocks)} blocks): {key_summary}"
        )
    return mins


def _audit_lds_flush_safety(
    asm_body: str,
    smem_base_sreg: int,
    lds_bridge: int,
    bridge_size: int,
    tdm_ranges: tuple[tuple[str, int, int], ...],
    br_base_sreg: int | None = None,
    name: str = "M128xN128",
) -> list[int]:
    """Audit every tensor_store_from_lds for a preceding non-TDM ds_or_b32 flush + s_wait_dscnt 0.

    Symbolically tracks LDS byte offsets from the preceding workgroup barrier (s_barrier_wait -1)
    to each tensor_store_from_lds so a ds_or_b32 write-queue flush can never land on any TDM load
    or staging buffer (LDS_K / LDS_V / LDS_Q) that could overlap an in-flight tensor_load_to_lds.
    """
    lines = [
        raw.strip()
        for raw in asm_body.splitlines()
        if raw.strip()
        and not raw.strip().startswith("//")
        and not raw.strip().startswith("@")
    ]
    store_indices = [
        i for i, ln in enumerate(lines) if ln.startswith("tensor_store_from_lds")
    ]
    if not store_indices:
        raise AssertionError(f"{name} LDS flush audit found no tensor_store_from_lds")

    flush_offsets: list[int] = []
    for st_idx in store_indices:
        start_idx = st_idx - 1
        while start_idx >= 0:
            if lines[start_idx] == "s_barrier_wait -1":
                break
            start_idx -= 1
        if start_idx < 0:
            raise AssertionError(
                f"{name} LDS flush audit: tensor_store_from_lds at line {st_idx} has no preceding s_barrier_wait -1"
            )

        s_off: dict[str, int] = {f"s{smem_base_sreg}": 0}
        if br_base_sreg is not None:
            s_off[f"s{br_base_sreg}"] = lds_bridge
        v_off: dict[str, int] = {}
        v_imm: dict[str, int] = {}
        saw_flush = False
        saw_wait = False

        for ln in lines[start_idx + 1 : st_idx]:
            if ln.endswith(":"):
                if saw_flush:
                    raise AssertionError(
                        f"{name} LDS flush audit: label {ln!r} between ds_or_b32 and tensor_store_from_lds"
                    )
                continue
            m = re.match(
                r"^s_add(?:_co)?_u32\s+(s\d+),\s*(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$", ln
            )
            if m:
                dst, src, imm = m.group(1), m.group(2), int(m.group(3), 0)
                if src in s_off:
                    s_off[dst] = s_off[src] + imm
                else:
                    s_off.pop(dst, None)
                continue
            m = re.match(r"^s_mov_b32\s+(s\d+),\s*(s\d+)$", ln)
            if m:
                dst, src = m.group(1), m.group(2)
                if src in s_off:
                    s_off[dst] = s_off[src]
                else:
                    s_off.pop(dst, None)
                continue
            m = re.match(r"^v_mov_b32\s+(v\d+),\s*(s\d+|0x[0-9a-fA-F]+|\d+)$", ln)
            if m:
                dst, src = m.group(1), m.group(2)
                if src in s_off:
                    v_off[dst] = s_off[src]
                    v_imm.pop(dst, None)
                elif src.startswith("s"):
                    v_off.pop(dst, None)
                    v_imm.pop(dst, None)
                else:
                    v_imm[dst] = int(src, 0)
                    v_off.pop(dst, None)
                continue
            m = re.match(
                r"^v_add_nc_u32\s+(v\d+),\s*(0x[0-9a-fA-F]+|\d+),\s*(s\d+)$", ln
            )
            if m:
                dst, imm, src = m.group(1), int(m.group(2), 0), m.group(3)
                if src in s_off:
                    v_off[dst] = s_off[src] + imm
                else:
                    v_off.pop(dst, None)
                v_imm.pop(dst, None)
                continue
            m = re.match(
                r"^v_add_nc_u32\s+(v\d+),\s*(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$", ln
            )
            if m:
                dst, src, imm = m.group(1), m.group(2), int(m.group(3), 0)
                if src in s_off:
                    v_off[dst] = s_off[src] + imm
                else:
                    v_off.pop(dst, None)
                v_imm.pop(dst, None)
                continue
            m = re.match(
                r"^ds_or_b32\s+(v\d+),\s*(v\d+)(?:\s+offset:(0x[0-9a-fA-F]+|\d+))?$", ln
            )
            if m:
                vaddr, vzero = m.group(1), m.group(2)
                imm_off = int(m.group(3), 0) if m.group(3) else 0
                if v_imm.get(vzero) != 0:
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 zero operand {vzero} not proven 0 in {ln!r}"
                    )
                if vaddr not in v_off:
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 address {vaddr} not statically resolved in {ln!r}"
                    )
                flush_off = v_off[vaddr] + imm_off
                if (flush_off & 3) != 0:
                    raise AssertionError(
                        f"{name} LDS flush audit: unaligned flush offset {flush_off}"
                    )
                for rname, rlo, rhi in tdm_ranges:
                    if not (flush_off + 4 <= rlo or flush_off >= rhi):
                        raise AssertionError(
                            f"{name} LDS flush audit: ds_or_b32 flush address [{flush_off}, {flush_off + 4}) "
                            f"overlaps TDM region {rname} [{rlo}, {rhi})"
                        )
                if not (
                    lds_bridge <= flush_off
                    and flush_off + 4 <= lds_bridge + bridge_size
                ):
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 flush address [{flush_off}, {flush_off + 4}) "
                        f"outside non-TDM bridge [{lds_bridge}, {lds_bridge + bridge_size})"
                    )
                flush_offsets.append(flush_off)
                saw_flush = True
                saw_wait = False
                continue
            if ln.startswith("ds_store"):
                # Any LDS store emitted after ds_or_b32/s_wait_dscnt invalidates the prior flush.
                saw_flush = False
                saw_wait = False
                continue
            m = re.match(r"^s_wait_dscnt\s+(0x[0-9a-fA-F]+|\d+)$", ln)
            if m and saw_flush and int(m.group(1), 0) == 0:
                saw_wait = True
                continue
            m = re.match(r"^(?:s_|v_readfirstlane)\S+\s+(s\d+),", ln)
            if m:
                s_off.pop(m.group(1), None)
            m = re.match(r"^(?:v_|ds_load)\S+\s+(v\d+),", ln)
            if m:
                v_off.pop(m.group(1), None)
                v_imm.pop(m.group(1), None)

        if not saw_flush or not saw_wait:
            raise AssertionError(
                f"{name} LDS flush audit: tensor_store_from_lds missing ds_or_b32 + s_wait_dscnt 0x0 "
                f"(saw_flush={saw_flush}, saw_wait={saw_wait})"
            )
    return flush_offsets


def _uniquify_asm_labels(asm_body: str) -> str:
    """Append Clang inline-asm unique counter `%=` to every `.L_*` label."""
    out = re.sub(r"(\.L_[A-Za-z0-9_]+)", r"\1_%=", asm_body)
    # Verify no stray unescaped '%' tokens exist outside %[br], %[tid], and %=.
    for idx, line in enumerate(out.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        cleaned = stripped.replace("%[br]", "").replace("%[tid]", "").replace("%=", "")
        assert "%" not in cleaned, f"Unexpected '%' token at ASM line {idx}: {stripped}"
    return out


def _format_macro_body(asm_body: str, *, allow_nocsync: bool = True) -> list[str]:
    """Format parameterized macro lines and verify CSYNC/NOCSYNC/WMMA/CVT invariants."""
    blocks: list[tuple[str, list[str]]] = []  # kind: "plain", "csync", "nocsync"
    cur_kind = "plain"
    cur: list[str] = []
    for line in asm_body.splitlines():
        st = line.strip()
        if st == "// @CSYNC_BEGIN":
            assert cur_kind == "plain", f"Nested @CSYNC_BEGIN inside {cur_kind}"
            if cur:
                blocks.append(("plain", cur))
                cur = []
            cur_kind = "csync"
        elif st == "// @CSYNC_END":
            assert cur_kind == "csync", "Unmatched @CSYNC_END"
            assert cur, "Empty @CSYNC block"
            blocks.append(("csync", cur))
            cur = []
            cur_kind = "plain"
        elif st == "// @NOCSYNC_BEGIN":
            assert allow_nocsync, "Unexpected @NOCSYNC_BEGIN in CSYNC-only generator"
            assert cur_kind == "plain", f"Nested @NOCSYNC_BEGIN inside {cur_kind}"
            if cur:
                blocks.append(("plain", cur))
                cur = []
            cur_kind = "nocsync"
        elif st == "// @NOCSYNC_END":
            assert cur_kind == "nocsync", "Unmatched @NOCSYNC_END"
            assert cur, "Empty @NOCSYNC block"
            blocks.append(("nocsync", cur))
            cur = []
            cur_kind = "plain"
        elif not st or st.startswith("//"):
            continue
        else:
            cur.append(st)
    assert cur_kind == "plain", f"Unclosed @{cur_kind.upper()}_BEGIN"
    if cur:
        blocks.append(("plain", cur))

    lbl_re = re.compile(r"\.L_[A-Za-z0-9_]+_%=")
    non_csync_refs: set[str] = set()
    for kind, lines in blocks:
        for st in lines:
            if kind != "csync":
                assert (
                    "s_barrier_signal -3" not in st and "s_barrier_wait -3" not in st
                ), f"Cluster barrier -3 escaped @CSYNC block: {st}"
            if kind == "plain":
                if not st.endswith(":"):
                    non_csync_refs.update(lbl_re.findall(st))
            else:
                assert not st.startswith("s_set_vgpr_msb"), (
                    f"s_set_vgpr_msb inside @{kind.upper()} breaks MSB tracking: {st}"
                )
    for bi, (kind, lines) in enumerate(blocks):
        if kind == "plain":
            continue
        csync_defs = {st[:-1] for st in lines if st.endswith(":")}
        leaked = csync_defs & non_csync_refs
        assert not leaked, (
            f"External jump targets inside @{kind.upper()} block {bi}: {leaked}"
        )
        for bj, (other_kind, other_lines) in enumerate(blocks):
            if bj != bi and other_kind != "plain":
                other_refs = {
                    m
                    for s in other_lines
                    if not s.endswith(":")
                    for m in lbl_re.findall(s)
                }
                assert not (csync_defs & other_refs), (
                    f"Cross-@{kind.upper()} label reference between blocks {bi} and {bj}"
                )

    def _fmt_inst(st: str) -> str:
        if st.startswith("v_wmma_f32_16x16x32_bf16 "):
            return f'WMMA_OP " {st[len("v_wmma_f32_16x16x32_bf16 ") :]}\\n\\t"'
        if st.startswith("v_cvt_pk_bf16_f32 "):
            return f'CVT_OP " {st[len("v_cvt_pk_bf16_f32 ") :]}\\n\\t"'
        assert not st.startswith("v_wmma_") and not st.startswith("v_cvt_pk_"), (
            f"Unparameterized dtype op: {st}"
        )
        return f'"{st}\\n\\t"'

    out_lines: list[str] = []
    for kind, lines in blocks:
        if kind == "plain":
            for st in lines:
                out_lines.append(f"    {_fmt_inst(st)} \\")
        else:
            macro_name = "CSYNC" if kind == "csync" else "NOCSYNC"
            for i, st in enumerate(lines):
                prefix = f"    {macro_name}(" if i == 0 else "          "
                suffix = ") \\" if i == len(lines) - 1 else " \\"
                out_lines.append(f"{prefix}{_fmt_inst(st)}{suffix}")
    assert out_lines and out_lines[-1].endswith(" \\")
    out_lines[-1] = out_lines[-1][:-2]
    return out_lines
