#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Finds register hazards that a kernel built in the expert scheduling mode leaves open.

With -mllvm -amdgpu-expert-scheduling-mode the hardware does not check some register dependencies
between vector ALU (VALU) and memory (VMEM: LDS, buffer, global, scratch) instructions, and code has
to wait with s_wait_alu. A wait that is missing gives wrong results only now and then, so this
looks for them in the assembly, along all paths of every kernel:

  VALU writes a register, VMEM reads or writes it       needs va_vdst
  VALU reads a register, VMEM writes it                 needs va_vdst
  VMEM reads a register, VALU or VMEM writes it         needs vm_vsrc

One more rule is not about that mode. On gfx1250 an instruction that reads the result of a
transcendental one (v_exp, v_log, v_rcp, ...) can get the old value of the register, however far
behind it comes, and compilers without llvm/llvm-project#252731 do nothing about it:

  TRANS writes a register, any instruction reads it     needs va_vdst(0)

With --no-spills it also fails kernels that spill registers to scratch memory. They still compute
the right results, more slowly, and the tallest tiles use nearly all registers.

usage: check_expert_mode_waits.py [--min-kernels N] [--no-spills] kernel.s | directory
A directory is searched for the gfx125x assembly that -save-temps leaves, one file per target.
The exit status is 1 if there are hazards, or spills with --no-spills, or a file has fewer than N
MLA kernels in the mode.
"""

import argparse
import pathlib
import re
import sys

# v7, v7.l or v[4:7]; with 1024 registers the comment behind holds the real number
REGISTER = re.compile(
    r"(?<!\w)v(?:(\d+)(?:\.[lh])?|\[(\d+):(\d+)\])"
    r"(?:\s*/\*v(?:(\d+)(?:\.[lh])?|\[(\d+):(\d+)\])\*/)?"
)
VMEM = re.compile(r"(ds|global|flat|scratch|buffer)_")
TRANS = re.compile(r"v_(s_)?(exp|log|rcp|rsq|sqrt|sin|cos)_")
# these read their destination too: they add to it, swap it or keep the other lanes
READS_DESTINATION = re.compile(r"v_(dual_|pk_)?(fmac|mac|dot\w*c|swap|writelane)_")
VALU_KINDS = ("wmma", "trans", "alu")
FAR = 1 << 20  # a distance past any wait count
INDEXED = 32  # registers that a write with a run-time index is taken to reach


def registers(text):
    found = set()
    for m in REGISTER.finditer(text):
        one, low, high = m.group(4) or m.group(1), m.group(5), m.group(6)
        if m.group(4) is None and m.group(5) is None:
            low, high = m.group(2), m.group(3)
        elif m.group(5) is not None:
            one = None
        if one is not None and low is None:
            found.add(int(one))
        else:
            found.update(range(int(low), int(high) + 1))
    return found


def operands(text):
    parts, depth, part = [], 0, ""
    for c in text:
        depth += (c == "[") - (c == "]")
        if c == "," and depth == 0:
            parts.append(part)
            part = ""
        else:
            part += c
    return parts + [part]


def packed_reads(args):
    """What a v_pk_*_f32 reads of its register pairs: each of its two halves uses either register,
    as op_sel and op_sel_hi say."""
    modifiers = args[-1]
    reads = set()
    for i, arg in enumerate(args[1:]):
        used = set()
        for name, default in (("op_sel", 0), ("op_sel_hi", 1)):
            m = re.search(rf"\b{name}:\[([01,]+)\]", modifiers)
            bits = [int(b) for b in m.group(1).split(",")] if m else []
            used.add(bits[i] if i < len(bits) else default)
        pair = sorted(registers(arg.partition(" op_sel")[0]))
        reads |= {pair[u] for u in used} if len(pair) == 2 else set(pair)
    return reads


def decode(text):
    """(kind, written registers, read registers); kind is one of VALU, a VMEM counter or None."""
    op, _, rest = text.partition(" ")
    if op.startswith("v_"):
        writes, reads = set(), set()
        for half in rest.split("::"):
            half, name = half.strip(), op
            if half.startswith("v_"):  # the second half of a dual instruction
                name, _, half = half.partition(" ")
            args = operands(half)
            if op.startswith("v_cmpx"):
                reads |= registers(half)
                continue
            writes |= registers(args[0])
            if re.match(r"v_pk_\w+_f32$", op):
                reads |= packed_reads(args)
            else:
                reads |= registers(",".join(args[1:]))
            if READS_DESTINATION.match(name):
                reads |= registers(args[0])
            if op.startswith("v_swap"):
                writes |= registers(args[1])
            if op.startswith("v_movrel"):
                indexed = writes if op.startswith("v_movreld") else reads
                indexed |= {r + i for r in indexed for i in range(INDEXED)}
        if op.startswith("v_wmma"):
            return "wmma", writes, reads
        return ("trans" if TRANS.match(op) else "alu"), writes, reads
    # a prefetch with a wrong address only misses
    if VMEM.match(op) and "_prefetch" not in op:
        args = operands(rest)
        returns = "_load" in op or "_rtn" in op or "TH_ATOMIC_RETURN" in rest
        if op.startswith("ds_"):
            kind = "ds"
        else:
            kind = "store" if "_store" in op or not returns else "load"
        if returns:
            return kind, registers(args[0]), registers(",".join(args[1:]))
        return kind, set(), registers(rest)
    return None, set(), set()


class State:
    """Per register and kind of instruction how many came since it was last written or read by a
    VALU instruction or read by a VMEM one. Two counts, then the line. VMEM: those of the same
    counter, and all. VALU: those of the same kind, and the WMMAs. The kinds finish out of order,
    so va_vdst(n) only says that an instruction is done if n later ones cannot finish ahead of it."""

    def __init__(self, valu_writes=(), valu_reads=(), vmem_reads=(), trans_writes=()):
        self.valu_writes = dict(valu_writes)
        self.valu_reads = dict(valu_reads)
        self.vmem_reads = dict(vmem_reads)
        # the line that wrote a register, for results that no va_vdst(0) has followed
        self.trans_writes = dict(trans_writes)

    def copy(self):
        return State(
            self.valu_writes, self.valu_reads, self.vmem_reads, self.trans_writes
        )

    def merge(self, other):
        """Keeps the least of every distance over both paths; true if that changed anything."""
        changed = False
        for name in ("valu_writes", "valu_reads", "vmem_reads"):
            mine = getattr(self, name)
            for key, value in getattr(other, name).items():
                old = mine.get(key, value)
                least = tuple(map(min, old[:-1], value[:-1]))
                if key not in mine or least != old[:-1]:
                    mine[key] = least + (value if value[:-1] < old[:-1] else old)[-1:]
                    changed = True
        for r, line in other.trans_writes.items():
            if r not in self.trans_writes:
                self.trans_writes[r] = line
                changed = True
        return changed

    def wait(self, text):
        m = re.search(r"depctr_va_vdst\((\d+)\)", text)
        if m:
            for table in (self.valu_writes, self.valu_reads):
                drop(table, lambda key, value: max(value[:2]) >= int(m.group(1)))
            if int(m.group(1)) == 0:
                self.trans_writes.clear()
        m = re.search(r"depctr_vm_vsrc\((\d+)\)", text)
        if m:
            drop(self.vmem_reads, lambda key, value: value[1] >= int(m.group(1)))
        # a finished instruction has read its registers
        m = re.match(r"s_wait_(load|store|ds)cnt(_dscnt)?\s+(\w+)", text)
        if m:
            count = int(m.group(3), 0)
            limits = {m.group(1): count >> 8 if m.group(2) else count}
            if m.group(2):
                limits["ds"] = count & 0x3F
            for kind, limit in limits.items():
                drop(
                    self.vmem_reads,
                    lambda key, value: key[1] == kind and value[0] >= limit,
                )

    def step(self, line, text, report):
        if text.startswith("s_wait"):
            self.wait(text)
            return
        kind, writes, reads = decode(text)
        if kind is None:
            return
        for r in reads & self.trans_writes.keys():
            first = self.trans_writes.pop(r)
            if report is not None:
                report.add((first, line, "va_vdst(0) after TRANS"))
        for r in writes:
            self.trans_writes.pop(r, None)
            if kind == "trans":
                self.trans_writes[r] = line
        if kind in VALU_KINDS:
            self.check(
                self.vmem_reads,
                {(r, k) for r in writes for k in ("ds", "load", "store")},
                "vm_vsrc",
                line,
                report,
            )
            for table in (self.valu_writes, self.valu_reads):
                for key, value in table.items():
                    table[key] = (
                        min(value[0] + (key[1] == kind), FAR),
                        min(value[1] + (kind == "wmma"), FAR),
                        value[2],
                    )
            for r in writes:
                self.forget_valu(r)
                self.valu_writes[(r, kind)] = (0, 0, line)
            for r in reads:
                self.valu_reads[(r, kind)] = (0, 0, line)
        else:
            for table, used in (
                (self.valu_writes, writes | reads),
                (self.valu_reads, writes),
            ):
                self.check(
                    table,
                    {(r, k) for r in used for k in VALU_KINDS},
                    "va_vdst",
                    line,
                    report,
                )
            self.check(
                self.vmem_reads,
                {(r, k) for r in writes for k in ("ds", "load", "store")},
                "vm_vsrc",
                line,
                report,
            )
            for key, value in self.vmem_reads.items():
                self.vmem_reads[key] = (
                    min(value[0] + (key[1] == kind), FAR),
                    min(value[1] + 1, FAR),
                    value[2],
                )
            for r in writes:
                self.forget_valu(r)
            for r in reads:
                self.vmem_reads[(r, kind)] = (0, 0, line)
        for r in writes:
            for k in ("ds", "load", "store"):
                if kind in VALU_KINDS or r not in reads:
                    self.vmem_reads.pop((r, k), None)

    def forget_valu(self, r):
        for k in VALU_KINDS:
            self.valu_writes.pop((r, k), None)
            self.valu_reads.pop((r, k), None)

    @staticmethod
    def check(table, keys, field, line, report):
        if report is not None:
            for key in keys:
                if key in table:
                    report.add((table[key][-1], line, field))


def drop(table, done):
    for key in [k for k, v in table.items() if done(k, v)]:
        del table[key]


def find_hazards(body):
    """body: (line number, text) of a kernel. Returns {(first line, second line, field)}."""
    code, labels = [], {}
    for line, raw in body:
        m = re.match(r"(\.LBB\w+):", raw)
        if m:
            labels[m.group(1)] = len(code)
            continue
        text = re.sub(r"(?<!/)\s;.*$", "", " " + raw).strip()
        if text and text[0] not in ".;#" and not text.endswith(":"):
            code.append((line, " ".join(text.split())))
    starts = {0} | set(labels.values())
    starts |= {
        i + 1 for i, (_, t) in enumerate(code) if re.match(r"s_c?branch|s_endpgm", t)
    }
    starts = sorted(s for s in starts if s < len(code))
    ends = dict(zip(starts, starts[1:] + [len(code)]))

    def successors(start):
        last = code[ends[start] - 1][1]
        if last.startswith("s_endpgm"):
            return
        m = re.match(r"s_c?branch\w*\s+(\.LBB\w+)", last)
        if m and labels[m.group(1)] < len(code):
            yield labels[m.group(1)]
        if not last.startswith("s_branch") and ends[start] < len(code):
            yield ends[start]

    entry, work = {0: State()}, [0]
    while work:
        start = work.pop(0)
        state = entry[start].copy()
        for line, text in code[start : ends[start]]:
            state.step(line, text, None)
        for s in successors(start):
            if s not in entry:
                entry[s] = state.copy()
            elif not entry[s].merge(state):
                continue
            if s not in work:
                work.append(s)
    hazards = set()
    for start, state in entry.items():
        state = state.copy()
        for line, text in code[start : ends[start]]:
            state.step(line, text, hazards)
    return hazards


def scratch_bytes(lines):
    """The scratch memory per lane of every kernel in the file, by name."""
    sizes, name = {}, None
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[0] == ".amdhsa_kernel":
            name = fields[1]
        elif len(fields) == 2 and fields[0] == ".amdhsa_private_segment_fixed_size":
            sizes[name] = int(fields[1])
    return sizes


def check_file(path, min_kernels, no_spills):
    """Prints the hazards and spills of the MLA kernels in the file; false if there are any that
    count."""
    lines = path.read_text(encoding="utf-8").split("\n")
    functions, body = [], None
    for number, line in enumerate(lines, 1):
        m = re.match(r"(_Z\w+):", line)
        if m:
            body = []
            functions.append((m.group(1), body))
        elif line.startswith(".Lfunc_end"):
            body = None
        elif body is not None:
            body.append((number, line))

    checked, failed, spilled = 0, 0, 0
    scratch = scratch_bytes(lines)
    for name, body in functions:
        text = "\n".join(line for _, line in body)
        # the kernels switch the mode on themselves
        if (
            "MlaDecode" not in name
            or "s_endpgm" not in text
            or "SCHED_MODE" not in text
        ):
            continue
        checked += 1
        if scratch.get(name) != 0:
            spilled += 1
            print(f"{name[:80]}: {scratch.get(name)} bytes of scratch memory")
        for first, second, field in sorted(find_hazards(body), key=lambda h: h[1])[:10]:
            failed += 1
            print(f"{name[:80]}: no {field} wait between")
            print(f"  {first}: {lines[first - 1].strip()}")
            print(f"  {second}: {lines[second - 1].strip()}")
    print(
        f"{path.name}: {checked} kernels in the expert scheduling mode, {failed} hazards, "
        f"{spilled} with spills"
    )
    return failed == 0 and not (no_spills and spilled) and checked >= min_kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--min-kernels", type=int, default=1)
    parser.add_argument("--no-spills", action="store_true")
    parser.add_argument("assembly")
    args = parser.parse_args()

    path = pathlib.Path(args.assembly)
    files = sorted(path.rglob("*gfx125*.s")) if path.is_dir() else [path]
    if not files:
        print(f"no gfx125x assembly in {path}")
        return 1
    results = [check_file(f, args.min_kernels, args.no_spills) for f in files]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
