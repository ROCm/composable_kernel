#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Worker script for running MX GEMM kernels in an isolated subprocess.

Speaks the run_one_gemm_kernel.py protocol (stdin JSON in, one JSON line per
kernel out) so mx_gemm_full_benchmark.py reuses the gemm_full_benchmark.py
Phase 3 runner. The payload also carries top-level ``dtype`` (fp4 | fp6 | fp8), ``c_dtype``
(fp16, the default, bf16 or fp8: the C type the kernels were built with) and ``arch``.

The payload's ``init`` picks the inputs. ``grid`` (default): grid-exact fp4/fp6/fp8
values with random e8m0 block scales. ``trig`` (fp4 only): example 56's default
bench data, see _trig_fp4. ``random`` (fp6 only): example 56's fp6 bench data, see
_random_fp6. In every mode --verify checks the per-32-K scale
handling against the numpy microscaled reference
(global max|out - ref| / max|ref|; for an fp8 C, also every element within one
e4m3 step of the reference).

The problem's K is taken as given. The payload's ``pad_k`` picks the K the kernel
runs: ``storage`` (default) pads K to whole A and B storage elements (storage_k:
FP6 to a multiple of 16, FP4 to an even K); ``kernel`` pads it further to the
smallest K the kernel runs (the library's run_k), so a kernel without that K tail
runs the problem too. The padding holds zero A and B values, so C, the reference
and the TFLOPS are those of the problem's own K; each result reports ``run_k``. A
kernel that rejects the problem (rc -2, e.g. K not a multiple of tile_k on a
pipeline without K tails, with ``storage``) is reported as ``skipped`` rather than
as a failure.
"""

import json
import os
import sys

gemm_pypath = os.environ.get("GEMM_PYPATH", "")
for p in gemm_pypath.split(os.pathsep):
    if p and p not in sys.path:
        sys.path.insert(0, p)

from mx_gemm_utils import (  # noqa: E402
    GpuMxGemmRunner,
    MxGemmProblem,
    dequantize_fp4_packed,
    dequantize_fp6_packed,
    k_multiple,
    pad_rows_k,
    pad_scales_k,
    storage_k,
    zero_past_k,
)
import numpy as np  # noqa: E402

# Scale bytes 124..129 are 2^-3..2^2: exercises the scales without overflowing
# the fp16 output.
SCALE_BYTES = (124, 130)
# For an fp8 C, 122..127 (2^-5..2^0) keep the outputs under e4m3's 448, where it saturates.
FP8_C_SCALE_BYTES = (122, 128)

# Midpoints between consecutive E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
_E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

# (M, N, K, dtype, c_dtype, init) -> [A_deq | None, B_deq | None, A, B, scale_a, scale_b,
# (ref, denom) | None], A and B at storage_k(K); trig and random inputs dequantize only for
# --verify. Every kernel of a problem runs these values, a padded run_k with zeros appended.
_inputs = {}
# The inputs padded to the last run_k asked for: {(key, run_k): (A, B, scale_a, scale_b)}.
_padded = {}


def _trig_fp4(rng, rows, K, use_cos, run_k=None):
    """Packed E2M1 bytes [rows, run_k//2] and E8M0 scales [rows, ceil(run_k/32)] (run_k
    None: K) as example 56's -data=trig draws them: each code is sin (A) or cos (B) of the
    element's linear index row * K + k, as float, rounded to the nearest E2M1 value (ties
    to even), and zero past K; scales are 2^-3..2^3 (bytes 124..130). The same codes, not
    the same scale bits."""
    run_k = run_k or K
    data = np.empty((rows, run_k // 2), dtype=np.uint8)
    k = np.arange(run_k, dtype=np.float64)
    f = np.cos if use_cos else np.sin
    step = max(1, (1 << 22) // K)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        x = f(np.arange(r0, r1, dtype=np.float64)[:, None] * K + k).astype(np.float32)
        a = np.abs(x)
        c = np.searchsorted(_E2M1_MIDPOINTS, a)
        c += (c % 2 == 1) & (a == _E2M1_MIDPOINTS[np.minimum(c, 6)])
        codes = c.astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 3)
        data[r0:r1] = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scales = rng.integers(124, 131, size=(rows, -(-run_k // 32)), dtype=np.uint8)
    return zero_past_k(data, "fp4", K), scales


# Per 3 bytes (4 codes), the masks that clear bit 4 of each 6-bit code: the exponent's top bit.
_FP6_EXP_TOP_CLEAR = np.array([0xEF, 0xFB, 0xBE], dtype=np.uint8)


def _random_fp6(rng, rows, K, run_k=None):
    """Packed E2M3 rows [rows, 3 run_k//4] and E8M0 scales [rows, ceil(run_k/32)] (run_k
    None: K) as example 56's bench draws its FP6 data: random codes with the exponent's top
    bit clear (magnitudes 0 to 1.875), written straight into the packed bytes in row
    blocks, zero past K, and scales 2^-3..2^3 (bytes 124..130)."""
    run_k = run_k or K
    row_bytes = 3 * run_k // 4
    data = np.empty((rows, row_bytes), dtype=np.uint8)
    mask = np.tile(_FP6_EXP_TOP_CLEAR, run_k // 4)
    step = max(1, (1 << 24) // row_bytes)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        data[r0:r1] = rng.integers(0, 256, size=(r1 - r0, row_bytes), dtype=np.uint8)
        data[r0:r1] &= mask
    scales = rng.integers(124, 131, size=(rows, -(-run_k // 32)), dtype=np.uint8)
    return zero_past_k(data, "fp6", K), scales


def _inputs_for(runner, prob, init):
    """The problem's inputs at storage_k (prob.run_k)."""
    key = (prob.M, prob.N, prob.K, runner.dtype, runner.c_dtype, init)
    if key not in _inputs:
        if init == "trig":
            if runner.dtype != "fp4":
                raise ValueError("init trig supports fp4 only")
            rng = np.random.default_rng(43)
            a, sa = _trig_fp4(rng, prob.M, prob.K, use_cos=False, run_k=prob.run_k)
            b, sb = _trig_fp4(rng, prob.N, prob.K, use_cos=True, run_k=prob.run_k)
            a_deq = b_deq = None
        elif init == "random":
            if runner.dtype != "fp6":
                raise ValueError("init random supports fp6 only")
            rng = np.random.default_rng(43)
            a, sa = _random_fp6(rng, prob.M, prob.K, run_k=prob.run_k)
            b, sb = _random_fp6(rng, prob.N, prob.K, run_k=prob.run_k)
            a_deq = b_deq = None
        else:
            a_deq, b_deq, a, b, sa, sb = runner.make_inputs(prob, seed=42)
            rng = np.random.default_rng(43)
            scales = FP8_C_SCALE_BYTES if runner.c_dtype == "fp8" else SCALE_BYTES
            sa[:] = rng.integers(*scales, size=sa.shape, dtype=np.uint8)
            sb[:] = rng.integers(*scales, size=sb.shape, dtype=np.uint8)
        _inputs[key] = [a_deq, b_deq, a, b, sa, sb, None]
    return _inputs[key]


def _run_one(
    idx,
    item,
    dtype,
    arch,
    verify,
    verify_tol,
    init="grid",
    c_dtype="fp16",
    pad_k="storage",
):
    kernel_name = item.get("kernel_name", "unknown")
    out = {"idx": idx, "kernel": kernel_name}
    try:
        p = item["problem"]
        M, N, K = int(p["M"]), int(p["N"]), int(p["K"])
        # CRITICAL: load the library ONLY inside this subprocess.
        runner = GpuMxGemmRunner(
            item["so_path"], dtype=dtype, arch=arch, c_dtype=c_dtype
        )
        if pad_k == "kernel":
            run_k = runner.run_k(M, N, K)
            if run_k == -1:
                raise ValueError(f"dispatcher_mx_run_k rc=-1 for {M}x{N}x{K}")
            if run_k < 0:
                out.update(
                    ok=False,
                    skipped=True,
                    error=f"dispatcher_mx_run_k rc={run_k}: padding K does not make "
                    "the kernel run the problem",
                )
                print(json.dumps(out), flush=True)
                return
        elif pad_k == "storage":
            run_k = storage_k(K, dtype)
        else:
            raise ValueError(f"pad_k must be storage or kernel, got {pad_k!r}")
        stored = MxGemmProblem(
            M, N, K, k_multiple=k_multiple(dtype), run_k=storage_k(K, dtype)
        )
        prob = MxGemmProblem(M, N, K, k_multiple=k_multiple(dtype), run_k=run_k)
        out["run_k"] = run_k
        cached = _inputs_for(runner, stored, init)
        a_deq, b_deq, a, b, sa, sb, ref = cached
        run_inputs = (a, b, sa, sb)
        if run_k > stored.run_k:
            key = (M, N, K, dtype, c_dtype, init, run_k)
            if key not in _padded:
                _padded.clear()
                _padded[key] = (
                    pad_rows_k(a, dtype, stored.run_k, run_k),
                    pad_rows_k(b, dtype, stored.run_k, run_k),
                    pad_scales_k(sa, stored.run_k, run_k),
                    pad_scales_k(sb, stored.run_k, run_k),
                )
            run_inputs = _padded[key]
        try:
            result = runner.run(prob, *run_inputs)
        except RuntimeError as e:
            if "rc=-2" not in str(e):
                raise
            out.update(ok=False, skipped=True, error=str(e))
            print(json.dumps(out), flush=True)
            return

        got = np.asarray(result.C, dtype=np.float32)
        ms = result.time_ms
        out.update(
            ok=True,
            ms=ms,
            tflops=prob.flops / (ms * 1e9) if ms > 0 else 0.0,
            non_zero=int(np.count_nonzero(got)),
        )
        if verify:
            if ref is None:
                if a_deq is None:
                    deq = (
                        dequantize_fp6_packed
                        if runner.dtype == "fp6"
                        else dequantize_fp4_packed
                    )
                    a_deq = cached[0] = deq(a, stored.run_k)[:, : prob.K]
                    b_deq = cached[1] = deq(b, stored.run_k)[:, : prob.K].T
                r = runner.reference(a_deq, b_deq, sa, sb, prob).astype(np.float32)
                ref = cached[6] = (r, float(np.max(np.abs(r))) or 1.0)
            max_rel = float(np.max(np.abs(got - ref[0])) / ref[1])
            verified = max_rel <= verify_tol
            if runner.c_dtype == "fp8":
                # Each element within one e4m3 step (2^(e - 3), 2^-9 below 2^-6) of the
                # reference, at the larger of the two magnitudes.
                mag = np.maximum(np.maximum(np.abs(got), np.abs(ref[0])), 2.0**-6)
                step = np.exp2(np.floor(np.log2(mag)) - 3)
                verified = verified and bool(np.all(np.abs(got - ref[0]) <= step))
            out.update(max_rel=max_rel, verified=bool(verified))
    except Exception as e:
        out.update(ok=False, error=str(e))
    print(json.dumps(out), flush=True)


def main():
    """Read JSON from stdin, run kernel(s), output results."""
    try:
        d = json.loads(sys.stdin.buffer.read())
    except Exception as e:
        print(
            json.dumps({"idx": 0, "ok": False, "error": f"JSON parse error: {e}"}),
            flush=True,
        )
        sys.exit(1)

    for i, item in enumerate(d.get("items", [d])):
        _run_one(
            i,
            item,
            d["dtype"],
            d.get("arch"),
            bool(d.get("verify", False)),
            float(d.get("verify_tol", 2e-2)),
            d.get("init", "grid"),
            d.get("c_dtype", "fp16"),
            d.get("pad_k", "storage"),
        )


if __name__ == "__main__":
    main()
