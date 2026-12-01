# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch

from ck_tile_fmha import fmha_varlen_func, fmha_varlen_infer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def served(f):
    """f(), or a skip where this build has no kernel for the call (builds limited to some
    instances, such as inference-only ones)."""
    try:
        return f()
    except NotImplementedError as e:
        pytest.skip(f"no kernel in this build: {str(e)[:80]}")


def offsets(lens):
    return torch.tensor(
        [0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device="cuda"
    )


def make_jagged(b, h, hk, d, q_lens, k_lens, dtype):
    q = torch.randn(sum(q_lens), h, d, device="cuda", dtype=dtype)
    k = torch.randn(sum(k_lens), hk, d, device="cuda", dtype=dtype)
    v = torch.randn(sum(k_lens), hk, d, device="cuda", dtype=dtype)
    return q, k, v, offsets(q_lens), offsets(k_lens)


# (batches, query lengths, key lengths): one-tile batches as jagged attention has them (the persistent
# option at d64), equal and uneven key lengths, longer queries
CASES = {
    "short_equal": (64, lambda b: [128] * b, lambda b: [53] * b),
    "short_jagged": (64, lambda b: [128] * b, lambda b: [1 + (7 * i) % 300 for i in range(b)]),
    "long_keys": (8, lambda b: [128] * b, lambda b: [1000 + 37 * i for i in range(b)]),
    "long_queries": (
        4,
        lambda b: [300 + 11 * i for i in range(b)],
        lambda b: [200 + 5 * i for i in range(b)],
    ),
}


@pytest.mark.parametrize("uniform", [None, True, False])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_varlen_infer_matches_func(dtype, d, case, uniform):
    """fmha_varlen_infer against fmha_varlen_func on the same kernels: out and the LSE, every
    uniform_seqlens hint (a layout choice only)."""
    torch.random.manual_seed(0)
    b, ql, kl = CASES[case]
    q_lens, k_lens = ql(b), kl(b)
    q, k, v, qo, ko = make_jagged(b, 2, 2, d, q_lens, k_lens, dtype)
    mq, mk = max(q_lens), max(k_lens)
    ref_out, ref_lse, _ = served(
        lambda: fmha_varlen_func(q, k, v, qo, ko, mq, mk, return_attn_probs=True)
    )
    out, lse = fmha_varlen_infer(q, k, v, qo, ko, mq, mk, return_lse=True, uniform_seqlens=uniform)
    torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=0)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=0)
    # a loose max_seqlen_k bound, as callers that only know an upper bound pass it
    out2, _ = fmha_varlen_infer(
        q, k, v, qo, ko, mq, 4 * mk, return_lse=True, uniform_seqlens=uniform
    )
    torch.testing.assert_close(out2, ref_out, atol=2e-3, rtol=0)


def test_varlen_infer_no_lse():
    torch.random.manual_seed(0)
    q, k, v, qo, ko = make_jagged(16, 2, 2, 64, [128] * 16, [53] * 16, torch.bfloat16)
    ref = fmha_varlen_func(q, k, v, qo, ko, 128, 53)
    out = served(lambda: fmha_varlen_infer(q, k, v, qo, ko, 128, 53))
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=0)


def test_varlen_infer_lse_log2_and_scale():
    torch.random.manual_seed(0)
    b = 16
    q_lens, k_lens = [128] * b, [193] * b
    q, k, v, qo, ko = make_jagged(b, 2, 2, 64, q_lens, k_lens, torch.bfloat16)
    ref_out, ref_lse, _ = served(
        lambda: fmha_varlen_func(
            q, k, v, qo, ko, 128, 193, softmax_scale=0.3, return_attn_probs=True, lse_log2=True
        )
    )
    out, lse = fmha_varlen_infer(
        q, k, v, qo, ko, 128, 193, softmax_scale=0.3, return_lse=True, lse_log2=True
    )
    torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=0)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=0)


def test_varlen_infer_gqa_and_odd_head_dim():
    """GQA heads, and a head dim off the multiple of 8 (fmha_varlen_func's padded path)."""
    torch.random.manual_seed(0)
    for h, hk, d in ((6, 2, 64), (2, 2, 59)):
        q, k, v, qo, ko = make_jagged(8, h, hk, d, [100] * 8, [77] * 8, torch.float16)
        ref = served(lambda: fmha_varlen_func(q, k, v, qo, ko, 100, 77))
        out, _ = fmha_varlen_infer(q, k, v, qo, ko, 100, 77, return_lse=True)
        torch.testing.assert_close(out, ref, atol=2e-3, rtol=0)


def test_varlen_infer_broadcast_q():
    torch.random.manual_seed(0)
    b, lq = 8, 64
    k_lens = [300 + 3 * i for i in range(b)]
    q = torch.randn(lq, 3, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(k_lens), 3, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    qo, ko = offsets([lq] * b), offsets(k_lens)
    ref_out, ref_lse, _ = served(
        lambda: fmha_varlen_func(
            q, k, v, qo, ko, lq, max(k_lens), return_attn_probs=True, broadcast_q=True
        )
    )
    out, lse = fmha_varlen_infer(
        q, k, v, qo, ko, lq, max(k_lens), return_lse=True, broadcast_q=True
    )
    torch.testing.assert_close(out, ref_out, atol=2e-3, rtol=0)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=0)


def test_varlen_infer_forward_only():
    q, k, v, qo, ko = make_jagged(4, 2, 2, 64, [16] * 4, [16] * 4, torch.float16)
    q.requires_grad_()
    with pytest.raises(NotImplementedError, match="forward only"):
        fmha_varlen_infer(q, k, v, qo, ko, 16, 16)
    with torch.no_grad():  # no gradient wanted: served
        assert served(lambda: fmha_varlen_infer(q, k, v, qo, ko, 16, 16)).shape == q.shape
