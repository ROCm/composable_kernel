# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch

from ck_tile_gdpa import gdpa_func, gdpa_infer, gdpa_varlen_func
from utils import is_gfx125, offsets, jagged

pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


@pytest.mark.parametrize("d", [64, 96, 112, 256])
def test_gdpa_other_head_dims_raise(d):
    q = torch.randn(10, 2, d, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(q, q, q, qo, qo, 10, 10)


def test_gdpa_q_encoding_table_needs_its_buckets():
    q = torch.randn(10, 3, 128, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    table = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        gdpa_varlen_func(q, q, q, qo, qo, 10, 10, pos_emb_params=table)


@pytest.mark.parametrize("bad", [-1, 4])
@pytest.mark.parametrize("fused", [False, True])
def test_gdpa_q_encoding_bucket_out_of_its_table(fused, bad):
    # the kernel adds the tables without checking the buckets: the call does
    q = torch.randn(10, 3, 128, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    table = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    buckets = torch.zeros(10, device="cuda", dtype=torch.int32)
    buckets[7] = bad
    norms = dict(fused_rms_norm=fused, fused_q_residual_add=fused, fused_layernorm=fused)
    with pytest.raises(IndexError):
        gdpa_varlen_func(
            q, q, q, qo, qo, 10, 10, pos_emb_params=table, pos_emb_bucket_values=buckets, **norms
        )


def test_gdpa_rejects_unknown_activation():
    q = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    lens = offsets([64], "cuda")
    with pytest.raises(RuntimeError, match="activation must be"):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="tanh")
    with pytest.raises(ValueError, match="softmax is the fmha_"):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="softmax")
    with pytest.raises(ValueError, match="softmax is the fmha_"):
        gdpa_infer(q, q, q, lens, lens, 64, 64, activation="softmax")


def test_gdpa_is_forward_only():
    q = torch.randn(10, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(20, 2, 128, device="cuda", dtype=torch.bfloat16)
    qo, ko = offsets([10], "cuda"), offsets([20], "cuda")
    with pytest.raises(NotImplementedError, match="forward only"):
        gdpa_varlen_func(q, k, k, qo, ko, 10, 20)
    with pytest.raises(NotImplementedError, match="forward only"):
        gdpa_infer(q, k, k, qo, ko, 10, 20)
    with torch.no_grad():
        assert gdpa_varlen_func(q, k, k, qo, ko, 10, 20).shape == q.shape


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_out_strided(dtype):
    """gdpa_infer(out=...) writes a caller's tensor, also a non-contiguous one (a view into a
    wider buffer): the result lands in it and nothing outside it changes."""
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 129, 260], [256, 200, 300]
    q, k, v = jagged(q_lens, k_lens, 4, 2, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    expected = gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=0.125)
    wide = torch.full((q.shape[0], 4, 2 * 128), 7.0, device="cuda", dtype=dtype)
    out = wide[..., :128]
    assert not out.is_contiguous()
    res = gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=0.125, out=out)
    assert res is out and torch.equal(out, expected)
    assert (wide[..., 128:] == 7).all()
    with pytest.raises(RuntimeError, match="out must match"):
        gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), out=out[:-1])


def test_gdpa_softmax_raises():
    q = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    lens = offsets([64], "cuda")
    for call in (
        lambda: gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="softmax"),
        lambda: gdpa_infer(q, q, q, lens, lens, 64, 64, activation="softmax"),
        lambda: gdpa_func(q[None], q[None], q[None], activation="softmax"),
    ):
        with pytest.raises(ValueError, match="softmax"):
            call()


def test_gdpa_fp8_raises():
    q = torch.randn(64, 2, 128, device="cuda").to(torch.float8_e4m3fn)
    lens = offsets([64], "cuda")
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64)
    with pytest.raises(NotImplementedError):
        gdpa_infer(q, q, q, lens, lens, 64, 64)


def test_gdpa_fused_norms_forward_only():
    # a norm argument that needs a gradient raises, as q, k and v do
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    lens = offsets([64], q.device)
    w = torch.ones(3 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = torch.zeros_like(q).requires_grad_()
    for kwargs in (dict(rms_norm_weight=w), dict(residual=r)):
        with pytest.raises(NotImplementedError):
            gdpa_varlen_func(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)
        with pytest.raises(NotImplementedError):
            gdpa_infer(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)
        with torch.no_grad():
            gdpa_infer(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)


def test_gdpa_infer_out_not_16_byte_aligned():
    # (copied to: the kernels write O in 16-byte vectors)
    torch.manual_seed(0)
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    lens = offsets([64], q.device)
    ref = gdpa_infer(q, k, v, lens, lens, 64, 64)
    buf = torch.empty(q.numel() + 3, device="cuda", dtype=torch.bfloat16)
    out = buf[3:].view(q.shape)
    assert out.data_ptr() % 16 != 0
    assert gdpa_infer(q, k, v, lens, lens, 64, 64, out=out) is out
    assert torch.equal(out, ref)


def test_gdpa_fused_norms_arguments():
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    args = (q, k, v, offsets([64], q.device), offsets([64], q.device), 64, 64)
    w = torch.ones(3 * 128, device="cuda", dtype=torch.bfloat16)
    # the norms' options and arguments come only with the norm
    for kwargs in (
        dict(fused_q_residual_add=True),
        dict(fused_layernorm=True),
        dict(rms_norm_weight=w),
        dict(residual=torch.zeros_like(q)),
        dict(fused_rms_norm=True, layernorm_weight=w),
        dict(fused_rms_norm=True, rms_norm_weight=w[:-1].contiguous()),
        dict(fused_rms_norm=True, rms_norm_weight=w.float()),
    ):
        with pytest.raises(RuntimeError):
            gdpa_varlen_func(*args, **kwargs)


def test_gdpa_norms_around_take_positional_arguments():
    # a combination of the norms no kernel fuses, its arguments by position
    torch.manual_seed(0)
    q, k, v = jagged([300, 130], [100, 64], 3, 3, torch.bfloat16)
    qo, ko = offsets([300, 130], "cuda"), offsets([100, 64], "cuda")
    ref = gdpa_varlen_func(q, k, v, qo, ko, 300, 100, scale=1 / 16, fused_rms_norm=True)
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, 100, 1 / 16, "fast_gelu", True)
    assert torch.equal(out, ref)
    # gdpa_infer's out by position is the tensor written and returned
    buf = torch.full_like(q, 7)
    res = gdpa_infer(q, k, v, qo, ko, 300, 100, 1 / 16, "fast_gelu", buf, fused_rms_norm=True)
    assert res is buf
    assert torch.equal(buf, ref)
    buf = torch.full_like(q, 7)
    assert gdpa_infer(q, k, v, qo, ko, 300, 100, 1 / 16, "fast_gelu", buf, True) is buf
    assert torch.equal(buf, ref)


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_gdpa_residual_that_is_a_view_of_q_is_the_encoded_q(table_dtype):
    # the block's residual is q, the encoded one, however q is passed for it and whichever
    # way the tables are added (the kernel takes tables of q's dtype)
    torch.manual_seed(0)
    q, k, v = jagged([300, 130], [100, 64], 3, 3, torch.bfloat16)
    qo, ko = offsets([300, 130], "cuda"), offsets([100, 64], "cuda")
    n = q.shape[0]
    pos = torch.randn((5, 128), device="cuda", dtype=torch.bfloat16).to(table_dtype)
    pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
    kwargs = dict(
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
        pos_emb_params=pos,
        pos_emb_bucket_values=pos_b,
    )
    ref = gdpa_varlen_func(q, k, v, qo, ko, 300, 100, residual=q, **kwargs)
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, 100, residual=q.view(q.shape), **kwargs)
    assert torch.equal(out, ref)
