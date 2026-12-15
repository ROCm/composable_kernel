# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_func, gdpa_infer, gdpa_varlen_func
from reference import attn_ref, context_kept, gdpa_ref, norms_ref
from utils import is_gfx125, offsets, rel_l2, tolerance, jagged

pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


def test_gdpa_fused_norms_with_an_activation_a_head():
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 129]
    q, k, v = jagged(q_lens, k_lens, 5, 5, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    acts = ("relu", "fast_gelu", "silu", "gelu", "hardswish")
    out = gdpa_varlen_func(
        q,
        k,
        v,
        qo,
        ko,
        300,
        200,
        scale=1 / 16,
        activation="hardswish",
        ensemble_activation_list=list(acts[:4]),
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
    )
    n, c = q.shape[0], 5 * 128
    qn = F.layer_norm(q.view(n, c).float(), [c]).to(q.dtype).view(q.shape)
    x = gdpa_ref(qn, k, v, q_lens, k_lens, 1 / 16, acts).view(n, c) + qn.view(n, c).float()
    ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


# The fused norms on three query heads, a workgroup's; up to 128 keys a batch staged, more
# rotating.
# with_args "q": the residual is q itself (the kernel keeps q for it instead of reading it)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("q_residual", [False, True])
@pytest.mark.parametrize("layernorm", [False, True])
@pytest.mark.parametrize("with_args", [False, True, "q"])
@pytest.mark.parametrize("keys", [100, 300])
def test_gdpa_fused_norms(dtype, q_residual, layernorm, with_args, keys):
    torch.manual_seed(0)
    q_lens, k_lens = [700, 1, 129, 300], [keys, keys - 1, 1, keys - 37]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    c = q.shape[1] * q.shape[2]
    rms_w = ln_w = ln_b = residual = None
    if with_args:
        rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        residual = (
            q.view(q.shape[0], c)
            if with_args == "q"
            else torch.randn(q.shape[0], c, device="cuda", dtype=dtype)
        )
        if layernorm:
            ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
            ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=q_residual,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    ref = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, q_residual, layernorm, rms_w, ln_w, ln_b, residual
    )
    assert rel_l2(out, ref) < tolerance(dtype)
    # gdpa_infer takes the same arguments, and writes out
    buf = torch.empty_like(q)
    res = gdpa_infer(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        out=buf,
        fused_rms_norm=True,
        fused_q_residual_add=q_residual,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    assert res is buf and torch.equal(buf, out)


# Other head counts than the kernel's three teams: fewer leave teams out, more are a cluster
# of workgroups (4 and 12: two and four workgroups, 7: the last one not full). The norms are over
# a row's nheads * d values.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("nheads", [1, 2, 4, 5, 7, 12])
@pytest.mark.parametrize(
    "keys, layernorm, with_args", [(100, True, False), (300, True, True), (300, False, "q")]
)
def test_gdpa_fused_norms_fewer_heads(dtype, nheads, keys, layernorm, with_args):
    torch.manual_seed(0)
    q_lens, k_lens = [700, 1, 129, 300], [keys, keys - 1, 1, keys - 37]
    q, k, v = jagged(q_lens, k_lens, nheads, 1, dtype)
    c = q.shape[1] * q.shape[2]
    rms_w = ln_w = ln_b = residual = None
    if with_args:
        rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        residual = (
            q.view(q.shape[0], c)
            if with_args == "q"
            else torch.randn(q.shape[0], c, device="cuda", dtype=dtype)
        )
        if layernorm:
            ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
            ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, layernorm, rms_w, ln_w, ln_b, residual)
    assert rel_l2(out, ref) < tolerance(dtype)


@pytest.mark.parametrize("layernorm, with_args", [(False, False), (True, True)])
def test_gdpa_fused_norms_past_a_cluster_of_heads(layernorm, with_args):
    # more query heads than the fused kernel's cluster of workgroups takes (48): the same
    # values, the norms as PyTorch operators around the attention's kernel
    torch.manual_seed(0)
    dtype, nheads = torch.bfloat16, 51
    q_lens, k_lens = [130, 1, 70], [100, 64, 99]
    q, k, v = jagged(q_lens, k_lens, nheads, 3, dtype)
    c = q.shape[1] * q.shape[2]
    rms_w = ln_w = ln_b = residual = None
    if with_args:
        rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
        residual = torch.randn(q.shape[0], c, device="cuda", dtype=dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, layernorm, rms_w, ln_w, ln_b, residual)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)


def test_gdpa_fused_norms_many_heads_fill_the_gpu():
    # enough batches for the clusters of workgroups to run side by side
    torch.manual_seed(0)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = cus // 2 + 3
    q_lens, k_lens = [130] * b, [96] * b
    q, k, v = jagged(q_lens, k_lens, 6, 2, torch.bfloat16)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        130,
        96,
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
    )
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_norms_batch_mode():
    torch.manual_seed(0)
    q = torch.randn(4, 200, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(4, 96, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(4, 96, 3, 128, device="cuda", dtype=torch.bfloat16)
    out = gdpa_func(q, k, v, scale=1 / 16, fused_rms_norm=True, fused_q_residual_add=True)
    ref = norms_ref(
        q.reshape(800, 3, 128),
        k.reshape(384, 3, 128),
        v.reshape(384, 3, 128),
        [200] * 4,
        [96] * 4,
        1 / 16,
        True,
        False,
        None,
        None,
        None,
        None,
    )
    assert rel_l2(out.reshape(800, 3, 128), ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_norms_eps():
    # the two eps, different and large enough to show in the result: one taken for the
    # other, or dropped, fails
    torch.manual_seed(0)
    q_lens, k_lens = [300, 129], [200, 64]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    q = q * 0.05
    args = (q, k, v, offsets(q_lens, q.device), offsets(k_lens, q.device), 300, 200)
    kwargs = dict(
        scale=1 / 16, fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True
    )
    out = gdpa_varlen_func(*args, **kwargs, rms_norm_eps=0.5, layernorm_eps=0.02)
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.5, 0.02)
    swapped = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.02, 0.5
    )
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)
    assert rel_l2(out, swapped) > 3 * tolerance(torch.bfloat16)


def test_gdpa_fused_layernorm_of_nearly_constant_rows():
    # a row of nearly one value: its variance is far below the squares it is made of; no NaN
    n = 256
    x = torch.full((1, n, 3, 128), 27.0, device="cuda", dtype=torch.bfloat16)
    x[:, :, 0, 0] = 27.125
    kv = torch.randn(1, 64, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.01
    for kwargs in (dict(), dict(residual=x)):
        out = gdpa_func(
            x,
            kv,
            kv,
            fused_rms_norm=True,
            fused_q_residual_add=True,
            fused_layernorm=True,
            **kwargs,
        )
        assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("keys", [64, 300])
def test_gdpa_fused_layernorm_matches_layer_norm_on_nearly_constant_rows(dtype, keys):
    # rows of large values that differ little: the variance is far below what
    # E[x^2] - E[x]^2 resolves in fp32, and the layer norm still has layer_norm's value
    torch.manual_seed(0)
    q_lens, k_lens = [300, 129], [keys, keys]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    base = 900.0 if dtype == torch.float16 else 27.0
    step = 0.5 if dtype == torch.float16 else 0.125
    q = (base + step * torch.randint(0, 3, q.shape, device=q.device)).to(dtype)
    args = (q, k, v, offsets(q_lens, q.device), offsets(k_lens, q.device), 300, keys)
    for residual in (None, q):
        out = gdpa_varlen_func(
            *args,
            scale=1 / 16,
            fused_rms_norm=True,
            fused_q_residual_add=True,
            fused_layernorm=True,
            residual=residual,
        )
        ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, residual)
        assert rel_l2(out, ref) < tolerance(dtype), residual is None


def test_gdpa_fused_q_residual_scale_0():
    # the Q residual on a scale next to 0 has no kernel (some would overflow): the norms run
    # around the attention's kernel
    q, k, v = jagged([300], [300], 3, 3, torch.bfloat16)
    lens = offsets([300], q.device)
    for q_residual in (True, False):
        out = gdpa_varlen_func(
            q,
            k,
            v,
            lens,
            lens,
            300,
            300,
            scale=0.0,
            fused_rms_norm=True,
            fused_q_residual_add=q_residual,
        )
        ref = norms_ref(q, k, v, [300], [300], 0.0, q_residual, False, None, None, None, None)
        assert torch.isfinite(out.float()).all()
        if q_residual:
            assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("out_scale", [0.0, 1e-20])
@pytest.mark.parametrize("keys, residual", [(100, False), (100, True), (300, False)])
def test_gdpa_fused_norms_out_scale_next_to_0(keys, residual, out_scale, dtype):
    # P next to 0: the block is the RMS norm of the layer norm (a kernel that starts O at
    # Q' over the scales would overflow: the norms run around the attention's kernel)
    torch.manual_seed(0)
    q_lens, k_lens = [300, 130], [keys, keys - 30]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(
        q,
        k,
        v,
        qo,
        ko,
        300,
        keys,
        scale=1 / 16,
        out_scale=out_scale,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
        residual=q if residual else None,
    )
    n, c = q.shape[0], 3 * 128
    x = F.layer_norm(q.view(n, c).float(), [c]).to(dtype).float()
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    if residual:
        ref = ref + q.view(n, c).float()
    assert torch.isfinite(out.float()).all()
    assert rel_l2(out, ref.view(q.shape)) < tolerance(dtype)


# attn_mask with the norms: the fused block's kernel takes it, and so does the attention's
# kernel with the norms as PyTorch operators around it (another combination of the norms)
@pytest.mark.parametrize("keys", [100, 300])
@pytest.mark.parametrize("nheads", [3, 6])
@pytest.mark.parametrize("fused", [True, False])
def test_gdpa_fused_norms_with_an_attn_mask(fused, nheads, keys):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    q_lens, k_lens = [300, 1, 129], [keys, keys - 1, keys - 37]
    q, k, v = jagged(q_lens, k_lens, nheads, nheads, dtype)
    n, c = q.shape[0], q.shape[1] * q.shape[2]
    g = torch.Generator().manual_seed(2)
    kept = [torch.rand(lq, lk, generator=g) < 0.5 for lq, lk in zip(q_lens, k_lens)]
    dense = torch.zeros(n, keys, dtype=torch.bool)
    row = 0
    for m in kept:
        dense[row : row + m.shape[0], : m.shape[1]] = m
        row += m.shape[0]
    rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
    ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype) if fused else None
    ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype) if fused else None
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, "cuda"),
        offsets(k_lens, "cuda"),
        300,
        keys,
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=fused,
        fused_layernorm=fused,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=q.view(n, c) if fused else None,
        attn_mask=dense.cuda(),
    )
    x = q
    if fused:
        x = F.layer_norm(q.view(n, c).float(), [c], ln_w.float(), ln_b.float(), 1e-5)
        x = x.to(dtype).view(q.shape)
    y = attn_ref(x, k, v, q_lens, k_lens, 1 / 16, kept).view(n, c)
    if fused:
        y = y + x.view(n, c).float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5) * rms_w.float()
    if fused:
        y = y + q.view(n, c).float()
    assert rel_l2(out, y.view(q.shape)) < tolerance(dtype)


# the context / target mask with the fused block: keys staged and rotating, a cluster
@pytest.mark.parametrize("keys", [200, 600])
@pytest.mark.parametrize("nheads", [3, 6])
def test_gdpa_fused_norms_with_a_context_mask(nheads, keys):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    q_lens, k_lens, lens = [600, 1, 129], [keys, keys - 1, keys - 37], [150, 1, 100]
    q, k, v = jagged(q_lens, k_lens, nheads, nheads, dtype)
    n, c = q.shape[0], q.shape[1] * q.shape[2]
    kept = [context_kept(lq, lk, cl) for lq, lk, cl in zip(q_lens, k_lens, lens)]
    rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
    ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
    ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, "cuda"),
        offsets(k_lens, "cuda"),
        600,
        keys,
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        context_lens=torch.tensor(lens, dtype=torch.int32, device="cuda"),
    )
    x = F.layer_norm(q.view(n, c).float(), [c], ln_w.float(), ln_b.float(), 1e-5)
    x = x.to(dtype).view(q.shape)
    y = attn_ref(x, k, v, q_lens, k_lens, 1 / 16, kept).view(n, c) + x.view(n, c).float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5) * rms_w.float()
    assert rel_l2(out, y.view(q.shape)) < tolerance(dtype)
