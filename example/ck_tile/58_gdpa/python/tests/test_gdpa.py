# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_func, gdpa_infer, gdpa_varlen_func


def is_gfx125():
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith(
        "gfx125"
    )


pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


def offsets(lengths, device):
    return torch.tensor(
        [0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device=device
    )


def gdpa_ref(q, k, v, q_lens, k_lens, scale):
    """fp32 act(scale q k^T) v per batch, P rounded to q's dtype as the kernel rounds it."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k.shape[1]
    qs, ks = 0, 0
    for lq, lk in zip(q_lens, k_lens):
        if lq and lk:
            qb = q[qs : qs + lq].float().transpose(0, 1)
            kb = k[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            vb = v[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            p = F.gelu(scale * qb @ kb.transpose(-1, -2), approximate="tanh").to(q.dtype).float()
            out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def tolerance(dtype):
    return 2e-3 if dtype == torch.float16 else 1e-2


def jagged(q_lens, k_lens, nheads, nheads_k, dtype, d=128):
    q = torch.randn(sum(q_lens), nheads, d, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype)
    return q, k, v


# GDPA has d128 kernels only (other head dims have no kernel)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "q_lens, k_lens",
    [
        ([5, 0, 70, 33], [256, 256, 256, 256]),  # short queries
        ([600, 517, 640], [256, 200, 300]),  # several query tiles per workgroup, partial key tiles
        ([1030, 2047, 129], [64, 33, 512]),  # one key tile, a partial one
        ([300, 129, 260], [1024, 2000, 0]),  # many keys, an empty key set
    ],
)
def test_gdpa_varlen(q_lens, k_lens, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    # rows of a batch with no keys are 0
    for i, lk in enumerate(k_lens):
        if lk == 0:
            start = sum(q_lens[:i])
            assert out[start : start + q_lens[i]].abs().max().item() == 0
    # gdpa_infer's group mode runs the same kernel
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale), out)


# gfx1250 has a second GDPA kernel, with K and V resident in LDS (one workgroup a WGP), which
# dispatch takes when the batches hold up to 384 keys (max_seqlen_k) and the grid fills the GPU
# twice over: enough (batch, head) pairs for it, ragged query lengths. max_seqlen_k is a hint to
# it: a batch longer than it says is staged a chunk of 384 keys at a time.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "k_len, hint",
    [
        (256, 256),  # the resident kernel's keys
        (384, 384),  # the LDS full
        (100, 100),  # a partial key tile
        (1000, 384),  # longer than the hint: three chunks
    ],
)
def test_gdpa_varlen_resident(k_len, hint, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = -(-2 * cus // nheads) + 3
    q_lens = torch.randint(1, 400, (b,)).tolist()
    q_lens[1] = 128 * 96 + 5  # past the workgroup's 96 query tiles
    k_lens = [k_len] * b
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), hint, scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), hint, scale=scale), out)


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


@pytest.mark.parametrize("d", [64, 96, 112, 256])
def test_gdpa_other_head_dims_raise(d):
    q = torch.randn(10, 2, d, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(q, q, q, qo, qo, 10, 10)


def test_gdpa_rejects_unknown_activation():
    q = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    lens = offsets([64], "cuda")
    with pytest.raises(RuntimeError, match="activation must be"):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="relu")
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


def norms_ref(
    q,
    k,
    v,
    q_lens,
    k_lens,
    scale,
    q_residual,
    layernorm,
    rms_w,
    ln_w,
    ln_b,
    residual,
    rms_eps=1e-5,
    ln_eps=1e-5,
):
    """The fused norms on the reference GDPA, each over a row's nheads * d values."""
    n, c = q.shape[0], q.shape[1] * q.shape[2]
    if layernorm:
        q = (
            F.layer_norm(
                q.view(n, c).float(),
                [c],
                None if ln_w is None else ln_w.float().view(c),
                None if ln_b is None else ln_b.float().view(c),
                ln_eps,
            )
            .to(q.dtype)
            .view(q.shape)
        )
    x = gdpa_ref(q, k, v, q_lens, k_lens, scale).view(n, c)
    if q_residual:
        x = x + q.view(n, c).float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + rms_eps)
    if rms_w is not None:
        y = y * rms_w.float().view(c)
    if residual is not None:
        y = y.to(q.dtype).float() + residual.float().view(n, c)
    return y.view(q.shape)


# The fused norms: three query heads; up to 128 keys a batch staged, more streaming.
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
    kwargs = dict(scale=1 / 16, fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True)
    out = gdpa_varlen_func(*args, **kwargs, rms_norm_eps=0.5, layernorm_eps=0.02)
    ref = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.5, 0.02
    )
    swapped = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.02, 0.5
    )
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)
    assert rel_l2(out, swapped) > 3 * tolerance(torch.bfloat16)


def test_gdpa_fused_layernorm_of_nearly_constant_rows():
    # E[x^2] - E[x]^2 of such a row rounds below 0 in fp32: no NaN comes of it
    n = 256
    x = torch.full((1, n, 3, 128), 27.0, device="cuda", dtype=torch.bfloat16)
    x[:, :, 0, 0] = 27.125
    kv = torch.randn(1, 64, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.01
    for kwargs in (dict(), dict(residual=x)):
        out = gdpa_func(
            x, kv, kv, fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True, **kwargs
        )
        assert torch.isfinite(out.float()).all()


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


def test_gdpa_fused_q_residual_scale_0():
    # the Q residual on a scale next to 0 has no kernel (some would overflow): it raises
    q, k, v = jagged([300], [300], 3, 3, torch.bfloat16)
    lens = offsets([300], q.device)
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(
            q, k, v, lens, lens, 300, 300, scale=0.0, fused_rms_norm=True, fused_q_residual_add=True
        )
    out = gdpa_varlen_func(q, k, v, lens, lens, 300, 300, scale=0.0, fused_rms_norm=True)
    assert torch.isfinite(out.float()).all()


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
    # the norms' options and arguments come with their norm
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
    # the fused norms take three query heads
    q2, k2, v2 = jagged([64], [64], 2, 2, torch.bfloat16)
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(
            q2,
            k2,
            v2,
            offsets([64], q.device),
            offsets([64], q.device),
            64,
            64,
            fused_rms_norm=True,
        )
