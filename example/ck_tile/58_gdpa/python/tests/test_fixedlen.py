# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_func, gdpa_infer
from reference import attn_ref, context_kept, gdpa_ref
from utils import is_gfx125, rel_l2, tolerance

pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("b, s_q, s_k", [(3, 700, 256), (2, 33, 100), (1, 1024, 512)])
def test_gdpa_batch(b, s_q, s_k, dtype):
    torch.random.manual_seed(0)
    q = torch.randn(b, s_q, 4, 128, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(b, s_k, 2, 128, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(b, s_k, 2, 128, device="cuda", dtype=dtype)
    out = gdpa_func(q, k, v, scale=0.125)
    ref = gdpa_ref(
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), [s_q] * b, [s_k] * b, 0.125
    ).view(q.shape)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(gdpa_infer(q, k, v, scale=0.125), out)
    buf = torch.empty_like(q)
    assert gdpa_infer(q, k, v, scale=0.125, out=buf) is buf and torch.equal(buf, out)


def test_gdpa_batch_mode_without_keys_or_queries():
    q = torch.randn(2, 100, 3, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 0, 3, 128, device="cuda", dtype=torch.bfloat16)
    for f in (gdpa_func, gdpa_infer):
        out = f(q, k, k)
        assert out.shape == q.shape and (out == 0).all()
        assert f(q[:, :0], q, q).shape == (2, 0, 3, 128)
    # ... the norms of no keys' O: the RMS norm of q with the Q residual
    out = gdpa_func(q, k, k, fused_rms_norm=True, fused_q_residual_add=True)
    ref = F.rms_norm(q.float().view(200, 384), [384], None, 1e-5).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("b, s_q, s_k", [(3, 300, 256), (2, 129, 1000)])
def test_gdpa_batch_attn_mask(b, s_q, s_k, shared):
    # attn_mask [b, s_q, s_k], or [s_q, s_k] for every batch: True where the pair takes part
    torch.random.manual_seed(0)
    q = torch.randn(b, s_q, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(b, s_k, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(b, s_k, 2, 128, device="cuda", dtype=torch.bfloat16)
    mask = torch.rand((s_q, s_k) if shared else (b, s_q, s_k), device="cuda") < 0.5
    out = gdpa_func(q, k, v, scale=0.125, attn_mask=mask)
    kept = [mask if shared else mask[i] for i in range(b)]
    ref = attn_ref(
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), [s_q] * b, [s_k] * b, 0.125, kept
    ).view(q.shape)
    assert out.shape == q.shape and rel_l2(out, ref) < tolerance(torch.bfloat16)
    additive = torch.zeros(mask.shape, device="cuda").masked_fill(~mask, float("-inf"))
    assert torch.equal(gdpa_func(q, k, v, scale=0.125, attn_mask=additive), out)
    with pytest.raises(ValueError):
        gdpa_func(q, k, v, attn_mask=mask[..., :-1])


@pytest.mark.parametrize("lens", [200, [300, 0, 129]])
def test_gdpa_batch_context_mask(lens):
    # context_lens: one for every batch, or a length a batch
    torch.random.manual_seed(0)
    b, s = 3, 400
    q = torch.randn(b, s, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(b, s, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(b, s, 2, 128, device="cuda", dtype=torch.bfloat16)
    each = [lens] * b if isinstance(lens, int) else lens
    given = lens if isinstance(lens, int) else torch.tensor(lens, dtype=torch.int32, device="cuda")
    out = gdpa_func(q, k, v, scale=0.125, context_lens=given)
    ref = attn_ref(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        [s] * b,
        [s] * b,
        0.125,
        [context_kept(s, s, c) for c in each],
    ).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)
