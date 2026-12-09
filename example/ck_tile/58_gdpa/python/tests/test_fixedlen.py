# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_func, gdpa_infer
from reference import gdpa_ref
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
