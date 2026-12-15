#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Codegen tests for the receipt-4 (PyTorch) deterministic fmha_bwd instances: receipt 4
emits them, every non-deterministic tile has a deterministic twin except the trimmed
QrQtrDor and gfx1250 dmaxq32 tiles, no deterministic call loses its dispatch target, and
no other receipt changes. Pure Python: only the codegen step runs.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
import unittest
from pathlib import Path


# --------------------------------------------------------------------------- #
# Locate the fmha example directory (holds generate.py + codegen/).
# --------------------------------------------------------------------------- #

_HERE = os.path.dirname(os.path.abspath(__file__))
_FMHA_EX = os.path.normpath(
    os.path.join(_HERE, "..", "..", "..", "example", "ck_tile", "01_fmha")
)
_GENERATE_PY = os.path.join(_FMHA_EX, "generate.py")
_CODEGEN_REL = os.path.join("codegen", "ops", "fmha_bwd.py")

# The line receipt 4 used to carry, and the receipts that must still carry it.
_FILTER_LINE = 'cond &= deterministic == "f"'
_RECEIPTS_STILL_FILTERED = {"3", "801"}
_RECEIPT_UNDER_TEST = "4"
# Every arch PyTorch builds CK SDPA for, plus gfx1250 for its trimmed dmaxq32 tile.
_TARGETS = "gfx9,gfx950,gfx11,gfx12,gfx1250"

# `deterministic` is spelled into every blob name for *both* values, as
# `_deterministic_` and `_ndeterministic_`. The two tokens are disjoint, but
# a substring search for "deterministic" matches both -- which is why this
# test never counts with a bare `grep -c deterministic`.
_DET = "_deterministic_"
_NDET = "_ndeterministic_"

# Receipt 4 builds no deterministic QrQtrDor (`_maxq<N>`, N != 0) instance, whose
# non-deterministic twin takes those calls (relaxed check), and none for dmaxq32,
# whose calls fall through to an unrelaxed deterministic tile.
_MAXQ_RE = re.compile(r"_maxq(\d+)")
_DMAXQ_RE = re.compile(r"_dmaxq(\d+)")


def _is_qrqtrdor(name):
    m = _MAXQ_RE.search(name)
    return bool(m) and int(m.group(1)) != 0


def _is_dmaxq32(name):
    m = _DMAXQ_RE.search(name)
    return bool(m) and int(m.group(1)) == 32


def _deterministic_is_excluded(name):
    return _is_qrqtrdor(name) or _is_dmaxq32(name)


def _codegen():
    """The real codegen module, imported from the example directory."""
    sys.path.insert(0, _FMHA_EX)
    try:
        from codegen.ops import fmha_bwd
    finally:
        sys.path.remove(_FMHA_EX)
    return fmha_bwd


def _run_generate_blobs(cwd, receipt, out_dir):
    """Same call as _run_generate but emitting sources, so the API can be read."""
    cmd = [
        sys.executable,
        os.path.join(cwd, "generate.py"),
        "--api",
        "bwd",
        "--receipt",
        str(receipt),
        "--targets",
        _TARGETS,
        "--output_dir",
        str(out_dir),
    ]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def _receipts_owning_filter_line(src_path):
    """Map each occurrence of the filter line to the receipt that governs it.

    Walks backwards from the line to the enclosing `if/elif receipt == N:`
    rather than matching on line numbers, which drift.
    """
    lines = Path(src_path).read_text().split("\n")
    owners = []
    for i, line in enumerate(lines):
        if line.strip() != _FILTER_LINE:
            continue
        for j in range(i, -1, -1):
            m = re.match(r"\s*(el)?if receipt == (\d+)\s*:", lines[j])
            if m:
                owners.append((i, m.group(2)))
                break
        else:
            owners.append((i, None))
    return lines, owners


def _run_generate(cwd, receipt, out_txt):
    """`generate.py --api bwd --receipt N --list_blobs`, unfiltered, on `_TARGETS`."""
    cmd = [
        sys.executable,
        os.path.join(cwd, "generate.py"),
        "--api",
        "bwd",
        "--receipt",
        str(receipt),
        "--targets",
        _TARGETS,
        "--list_blobs",
        str(out_txt),
    ]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def _blob_names(list_txt):
    """Basenames from a --list_blobs file, deduplicated and sorted."""
    return sorted(
        {
            os.path.basename(ln.strip())
            for ln in Path(list_txt).read_text().splitlines()
            if ln.strip()
        }
    )


class _RevertedTree:
    """A temp copy of the example dir with the receipt-4 filter line restored.

    Reconstructs the pre-change generator so the test can diff old against new
    without a second checkout. On an unpatched tree the re-insertion is a
    no-op, the two blob sets come out equal, and the additive-change test
    fails -- which is the behaviour we want from a regression test.
    """

    def __init__(self):
        self._tmp = None
        self.path = ""

    def __enter__(self):
        self._tmp = tempfile.mkdtemp()
        self.path = os.path.join(self._tmp, "01_fmha")
        shutil.copytree(_FMHA_EX, self.path)
        src = os.path.join(self.path, _CODEGEN_REL)
        lines, owners = _receipts_owning_filter_line(src)

        # Find the receipt-4 branch and the `if not cond:` that closes it,
        # then put the filter line back immediately above that guard.
        anchor = None
        for i, line in enumerate(lines):
            m = re.match(r"\s*(el)?if receipt == (\d+)\s*:", line)
            if m and m.group(2) == _RECEIPT_UNDER_TEST:
                anchor = i
                break
        assert anchor is not None, "no `receipt == 4` branch in fmha_bwd.py"

        guard = None
        for i in range(anchor + 1, len(lines)):
            if lines[i].strip() == "if not cond:":
                guard = i
                break
        assert guard is not None, "no `if not cond:` closing the receipt-4 branch"

        indent = lines[guard][: len(lines[guard]) - len(lines[guard].lstrip())]
        lines.insert(guard, indent + _FILTER_LINE)
        Path(src).write_text("\n".join(lines))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)


class TestFmhaBwdReceipt4Deterministic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_GENERATE_PY):
            raise unittest.SkipTest(f"generate.py not found at {_GENERATE_PY}")

    # ---- 1. source-level: only receipt 4 lost the filter ------------------ #

    def test_only_receipt4_dropped_the_deterministic_filter(self):
        src = os.path.join(_FMHA_EX, _CODEGEN_REL)
        _, owners = _receipts_owning_filter_line(src)
        receipts = {r for _, r in owners}
        self.assertNotIn(
            _RECEIPT_UNDER_TEST,
            receipts,
            msg=(
                "receipt 4 still filters out deterministic instances; PyTorch "
                "will ship only the atomicAdd dq accumulation and "
                "use_deterministic_algorithms will have nothing to dispatch to"
            ),
        )
        self.assertEqual(
            receipts,
            _RECEIPTS_STILL_FILTERED,
            msg=(
                "receipts still carrying the deterministic filter changed. "
                f"Expected {sorted(_RECEIPTS_STILL_FILTERED)}, got "
                f"{sorted(r for r in receipts if r)}. Receipts 3 (CK example) and "
                "801 are out of scope for this change and must keep it."
            ),
        )

    # ---- 2. codegen actually emits deterministic instances ---------------- #

    def test_receipt4_emits_deterministic_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bwd_blob_list.txt")
            res = _run_generate(_FMHA_EX, 4, out)
            self.assertEqual(
                res.returncode,
                0,
                msg=f"generate.py failed\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            names = _blob_names(out)
            det = [n for n in names if _DET in n]
            self.assertTrue(
                det,
                msg=(
                    "receipt 4 emitted zero deterministic bwd instances out of "
                    f"{len(names)} blobs"
                ),
            )

    # ---- 3. every untrimmed instance has a twin, both directions ---------- #

    def test_deterministic_twins_except_trimmed_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bwd_blob_list.txt")
            self.assertEqual(_run_generate(_FMHA_EX, 4, out).returncode, 0)
            names = _blob_names(out)

            det = {n for n in names if _DET in n}
            ndet = {n for n in names if _NDET in n}
            self.assertFalse(det & ndet, msg="a blob name matched both tokens")

            # The two excluded classes are expected to have no twin.
            missing = {
                n
                for n in ndet
                if n.replace(_NDET, _DET) not in det
                and not _deterministic_is_excluded(n)
            }
            orphans = {n for n in det if n.replace(_DET, _NDET) not in ndet}
            self.assertEqual(
                (len(missing), len(orphans)),
                (0, 0),
                msg=(
                    "deterministic coverage is partial, so some configuration "
                    "builds at deterministic=false and misses at "
                    f"deterministic=true.\nmissing twins: {sorted(missing)[:5]}"
                    f"\norphans: {sorted(orphans)[:5]}"
                ),
            )
            excluded = {n for n in ndet if _deterministic_is_excluded(n)}
            self.assertEqual(len(det), len(ndet) - len(excluded))

            # ...and the exclusion is real, not an artifact of the name match.
            self.assertFalse(
                {n for n in det if _deterministic_is_excluded(n)},
                msg="a QrQtrDor or dmaxq32 tile still emitted a deterministic instance",
            )
            self.assertTrue(
                any(_is_qrqtrdor(n) for n in excluded)
                and any(_is_dmaxq32(n) for n in excluded),
                msg="a trimmed tile class is missing; the filter or a target is a no-op",
            )

    # ---- 3b. no deterministic call loses its dispatch target -------------- #

    def test_trimmed_tiles_keep_a_deterministic_fallback(self):
        """Each twin-less non-deterministic tile has an unrestricted det tile with its keys."""
        fmha_bwd = _codegen()

        def key(t):
            return (
                t.mode,
                t.mask,
                t.bias,
                t.dbias,
                t.dropout,
                t.spad1d,
                t.dpad,
                t.dvpad,
            )

        for target in _TARGETS.split(","):
            pool, _, _, _ = fmha_bwd.get_bwd_blobs(
                [target], "", int(_RECEIPT_UNDER_TEST), "simplified", [-1]
            )
            buckets = [
                traits
                for by_arch in pool.dq_dk_dv_pool.values()
                for by_dtype in by_arch.values()
                for traits in by_dtype.values()
            ]
            stranded = []
            for traits in buckets:
                twins = {
                    fmha_bwd.FmhaBwdApiPool._deterministic_pair_key(t)
                    for t in traits
                    if t.deterministic == "t"
                }
                fallbacks = defaultdict(int)
                for t in traits:
                    if (
                        t.deterministic == "t"
                        and t.tile.seq_q_limit == 0
                        and not t.tile.dispatch_max_seq_k
                        and not t.tile.dispatch_min_grid
                        and t.extra_cond == ""
                    ):
                        fallbacks[key(t)] += 1
                stranded += [
                    t.dq_dk_dv_kernel.name
                    for t in traits
                    if t.deterministic == "f"
                    and fmha_bwd.FmhaBwdApiPool._deterministic_pair_key(t) not in twins
                    and not fallbacks[key(t)]
                ]
            self.assertEqual(
                len(stranded),
                0,
                msg=f"{target}: deterministic calls have no fallback, e.g. {stranded[:3]}",
            )

    # ---- 3c. deterministic decode calls stay on the decode tiles ---------- #

    def test_qrqtrdor_dispatch_accepts_deterministic_calls(self):
        """Deterministic decode calls reach the QrQtrDor tile, not the generic det tile."""
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_run_generate_blobs(_FMHA_EX, 4, tmp).returncode, 0)
            api = Path(os.path.join(tmp, "fmha_bwd_api.cpp")).read_text()

            relaxed = [ln for ln in api.splitlines() if "&& (true)" in ln]
            # Exactly the twin-less QrQtrDor tiles are relaxed (one line each in the
            # run and launcher dispatchers); never dmaxq32 or any other tile.
            fmha_bwd = _codegen()
            pool, _, _, _ = fmha_bwd.get_bwd_blobs(
                _TARGETS.split(","), "", int(_RECEIPT_UNDER_TEST), "simplified", [-1]
            )
            key = fmha_bwd.FmhaBwdApiPool._deterministic_pair_key
            expected = 0
            for by_arch in pool.dq_dk_dv_pool.values():
                for by_dtype in by_arch.values():
                    for traits in by_dtype.values():
                        twins = {key(t) for t in traits if t.deterministic == "t"}
                        expected += sum(
                            t.deterministic == "f"
                            and t.tile.max_seq_q != 0
                            and key(t) not in twins
                            for t in traits
                        )
            self.assertGreater(
                expected, 0, msg="no trimmed QrQtrDor tile; check _TARGETS"
            )
            self.assertEqual(
                len(relaxed), 2 * expected, msg="relaxed set is not the QrQtrDor set"
            )

    def test_other_receipts_keep_the_exact_deterministic_check(self):
        """Receipt 2 builds both twins; receipts 3 and 801 build no det instance at all."""
        for receipt in (2, 3, 801):
            with self.subTest(receipt=receipt), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(
                    _run_generate_blobs(_FMHA_EX, receipt, tmp).returncode, 0
                )
                api = Path(os.path.join(tmp, "fmha_bwd_api.cpp")).read_text()
                self.assertNotIn(
                    "&& (true)",
                    api,
                    msg=f"receipt {receipt} must keep the exact deterministic check",
                )

    # ---- 4. the change is purely additive --------------------------------- #

    def test_change_is_additive(self):
        with _RevertedTree() as old, tempfile.TemporaryDirectory() as tmp:
            for receipt in (4,):
                new_txt = os.path.join(tmp, f"new_{receipt}.txt")
                old_txt = os.path.join(tmp, f"old_{receipt}.txt")
                self.assertEqual(
                    _run_generate(_FMHA_EX, receipt, new_txt).returncode, 0
                )
                self.assertEqual(
                    _run_generate(old.path, receipt, old_txt).returncode, 0
                )
                new, before = set(_blob_names(new_txt)), set(_blob_names(old_txt))

                self.assertFalse(
                    before - new,
                    msg=(
                        f"receipt {receipt}: {len(before - new)} instance(s) that "
                        "used to be generated no longer are, e.g. "
                        f"{sorted(before - new)[:3]}"
                    ),
                )
                added = new - before
                self.assertTrue(added, msg="receipt 4 gained nothing")
                self.assertTrue(
                    all(_DET in n for n in added),
                    msg=(
                        "receipt 4 gained non-deterministic instances too: "
                        f"{sorted(n for n in added if _DET not in n)[:3]}"
                    ),
                )
                self.assertEqual(
                    added,
                    {n for n in new if _DET in n},
                    msg="the added set is not exactly the deterministic set",
                )


if __name__ == "__main__":
    unittest.main()
