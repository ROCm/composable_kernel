# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Generalized dot-product attention (GDPA): out = act(scale * q k^T) v, forward only."""

from typing import Optional

import torch

from . import _C as gdpa_gpu


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


# torch.compile() support is only enabled for pytorch >= 2.4
# The reason for this is that we are using the new custom_op and register_fake
# APIs, which support inplace modification of inputs in the function itself
if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _torch_custom_op_wrapper = torch.library.custom_op
    _torch_register_fake_wrapper = torch.library.register_fake
else:

    def noop_custom_op_wrapper(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    _torch_custom_op_wrapper = noop_custom_op_wrapper
    _torch_register_fake_wrapper = noop_register_fake_wrapper


# torch.compiler.is_compiling where this torch has it (older ones have no torch.compile to see the
# ops)
_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)


if hasattr(torch._C, "_len_torch_dispatch_stack"):

    def _no_dispatch_mode():
        return torch._C._len_torch_dispatch_stack() == 0

else:  # older torch
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    def _no_dispatch_mode():
        return _get_current_dispatch_mode() is None


def _plain_eager(args):
    """Whether these arguments may skip torch's dispatch: eager mode, no dispatch mode (fake
    tensors, flop counters, ...) active, and every tensor a plain CUDA tensor (no meta tensor or
    tensor subclass such as FakeTensor or DTensor, which need the registered op and its fake)."""
    if _is_compiling() or not _no_dispatch_mode():
        return False
    for a in args:
        if isinstance(a, torch.Tensor) and (type(a) is not torch.Tensor or not a.is_cuda):
            return False
    return True


def _op_when_compiling(op, impl):
    """Call op (a custom op) unless the call is plain eager (_plain_eager), where its implementation
    runs directly and skips the op dispatcher (about 7 us a call on gfx1250 hosts)."""

    def call(*args, **kwargs):
        if _plain_eager(args) and _plain_eager(kwargs.values()):
            return impl(*args, **kwargs)
        return op(*args, **kwargs)

    return call


# The fused norms' arguments, as every function here takes them (see gdpa_varlen_func):
# (fused_rms_norm, fused_q_residual_add, fused_layernorm, rms_norm_weight, layernorm_weight,
#  layernorm_bias, residual, rms_norm_eps, layernorm_eps)
_NO_NORMS = (False, False, False, None, None, None, None, 1e-5, 1e-5)


def _gdpa_varlen_fwd(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    scale,
    activation,
    out,
    norms=_NO_NORMS,
):
    """The GDPA binding call; out: None, or the output tensor the kernel writes."""
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    return gdpa_gpu.varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
        activation,
        out,
        *norms,
    )


def _gdpa_varlen_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    activation: str,
    fused_rms_norm: bool = False,
    fused_q_residual_add: bool = False,
    fused_layernorm: bool = False,
    rms_norm_weight: Optional[torch.Tensor] = None,
    layernorm_weight: Optional[torch.Tensor] = None,
    layernorm_bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    rms_norm_eps: float = 1e-5,
    layernorm_eps: float = 1e-5,
) -> torch.Tensor:
    return _gdpa_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
        activation,
        None,
        (
            fused_rms_norm,
            fused_q_residual_add,
            fused_layernorm,
            rms_norm_weight,
            layernorm_weight,
            layernorm_bias,
            residual,
            rms_norm_eps,
            layernorm_eps,
        ),
    )


_gdpa_varlen_forward = _torch_custom_op_wrapper(
    "ck_tile_gdpa::_gdpa_varlen_forward", mutates_args=(), device_types="cuda"
)(_gdpa_varlen_forward_impl)


@_torch_register_fake_wrapper("ck_tile_gdpa::_gdpa_varlen_forward")
def _gdpa_varlen_forward_fake(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    scale,
    activation,
    fused_rms_norm=False,
    fused_q_residual_add=False,
    fused_layernorm=False,
    rms_norm_weight=None,
    layernorm_weight=None,
    layernorm_bias=None,
    residual=None,
    rms_norm_eps=1e-5,
    layernorm_eps=1e-5,
):
    return q.new_empty(q.shape)


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_gdpa_varlen_forward = _op_when_compiling(
        torch.ops.ck_tile_gdpa._gdpa_varlen_forward, _gdpa_varlen_forward_impl
    )
else:
    _wrapped_gdpa_varlen_forward = _gdpa_varlen_forward


def _needs_grad(tensors):
    """Whether a gradient would be asked of this call: grad mode on, and a tensor of its
    inputs (q, k, v and the norms' weights, bias and residual; None left out) requires one."""
    return torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in tensors
    )


def _gdpa_check(name, q, k, v, activation, norm_tensors=()):
    if activation == "softmax":
        raise ValueError(
            f"{name} takes a GDPA activation; softmax is the fmha_* functions (ck_tile_fmha)"
        )
    if _needs_grad((q, k, v, *norm_tensors)):
        raise NotImplementedError(f"{name} is forward only")


def gdpa_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    scale=1.0,
    activation="fast_gelu",
    fused_rms_norm=False,
    fused_q_residual_add=False,
    fused_layernorm=False,
    rms_norm_weight=None,
    layernorm_weight=None,
    layernorm_bias=None,
    residual=None,
    rms_norm_eps=1e-5,
    layernorm_eps=1e-5,
):
    """Generalized dot-product attention over jagged batches (group mode), forward only
    (gfx1250); the GDPA counterpart of ck_tile_fmha's
    fmha_varlen_func.

    out = act(scale * q k^T) v per batch and head, with no softmax, no normalization and
    no LSE. act is ``fast_gelu``, gelu with the tanh approximation (the hardware tanh); P
    is rounded to q's dtype before the second gemm.

    q: [total_q, nheads, d], k/v: [total_k, nheads_k, d] (nheads % nheads_k == 0),
    cu_seqlens_q/k: GPU int32 [batch + 1]. FP16/BF16, d 128 (the only head dim with
    kernels). No gradient: inputs that need one raise. Arguments no kernel of this build
    serves raise NotImplementedError.

    Fused norms (three query heads): with ``fused_rms_norm`` the kernel also normalizes each
    query row over all its heads (nheads * d values),

        q' = layer_norm(q) * layernorm_weight + layernorm_bias    (fused_layernorm)
        out = rms_norm(gdpa(q', k, v) + q') * rms_norm_weight + residual

    with the ``+ q'`` under ``fused_q_residual_add``. The weights and the bias are contiguous
    tensors of nheads * d values, residual one of out's size (added to the rounded RMS norm),
    all of q's dtype; None leaves them out.

    max_seqlen_k bounds the batches' keys. The fused norms on up to 128 keys keep to it: of a
    batch with more keys than it says, the keys past them are left out.
    """
    _gdpa_check(
        "gdpa_varlen_func",
        q,
        k,
        v,
        activation,
        (rms_norm_weight, layernorm_weight, layernorm_bias, residual),
    )
    return _wrapped_gdpa_varlen_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        float(scale),
        activation,
        fused_rms_norm,
        fused_q_residual_add,
        fused_layernorm,
        rms_norm_weight,
        layernorm_weight,
        layernorm_bias,
        residual,
        float(rms_norm_eps),
        float(layernorm_eps),
    )


# the offsets of b batches of s rows each, per (b, s, device): batch-mode GDPA runs on the
# group-mode kernels, whose equal-length batches are the batch layout
_gdpa_uniform_offsets = {}
_GDPA_UNIFORM_OFFSETS_MAX = 256


def _uniform_offsets(b, s, device):
    # cached only for eager calls with plain sizes: under tracing or a fake mode the tensor
    # would be a fake one, and a symbolic size no key
    cacheable = type(b) is int and type(s) is int and not _is_compiling() and _no_dispatch_mode()
    t = _gdpa_uniform_offsets.get((b, s, device)) if cacheable else None
    if t is None:
        if s == 0:  # (no rows a batch: arange takes no step of 0)
            t = torch.zeros(b + 1, dtype=torch.int32, device=device)
        else:
            t = torch.arange(0, (b + 1) * s, s, dtype=torch.int32, device=device)
        if cacheable:
            # (a caller whose lengths keep changing does not keep a tensor per length)
            if len(_gdpa_uniform_offsets) >= _GDPA_UNIFORM_OFFSETS_MAX:
                _gdpa_uniform_offsets.clear()
            _gdpa_uniform_offsets[(b, s, device)] = t
    return t


def gdpa_func(
    q,
    k,
    v,
    scale=1.0,
    activation="fast_gelu",
    fused_rms_norm=False,
    fused_q_residual_add=False,
    fused_layernorm=False,
    rms_norm_weight=None,
    layernorm_weight=None,
    layernorm_bias=None,
    residual=None,
    rms_norm_eps=1e-5,
    layernorm_eps=1e-5,
):
    """Generalized dot-product attention (batch mode), forward only (gfx1250); the GDPA
    counterpart of ck_tile_fmha's fmha_func.

    q: [b, s_q, nheads, d], k/v: [b, s_k, nheads_k, d]; otherwise as gdpa_varlen_func.
    """
    _gdpa_check(
        "gdpa_func",
        q,
        k,
        v,
        activation,
        (rms_norm_weight, layernorm_weight, layernorm_bias, residual),
    )
    b, s_q = q.shape[0], q.shape[1]
    s_k = k.shape[1]
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out = _wrapped_gdpa_varlen_forward(
        q.reshape(b * s_q, *q.shape[2:]),
        k.reshape(b * s_k, *k.shape[2:]),
        v.reshape(b * s_k, *v.shape[2:]),
        _uniform_offsets(b, s_q, q.device),
        _uniform_offsets(b, s_k, q.device),
        s_q,
        s_k,
        float(scale),
        activation,
        fused_rms_norm,
        fused_q_residual_add,
        fused_layernorm,
        rms_norm_weight,
        layernorm_weight,
        layernorm_bias,
        residual,
        float(rms_norm_eps),
        float(layernorm_eps),
    )
    return out.view(q.shape)


def gdpa_infer(
    q,
    k,
    v,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    scale=1.0,
    activation="fast_gelu",
    out=None,
    fused_rms_norm=False,
    fused_q_residual_add=False,
    fused_layernorm=False,
    rms_norm_weight=None,
    layernorm_weight=None,
    layernorm_bias=None,
    residual=None,
    rms_norm_eps=1e-5,
    layernorm_eps=1e-5,
):
    """GDPA for inference with the least host work per call; the GDPA counterpart of
    ck_tile_fmha's fmha_infer.

    Batch mode: q [b, s_q, nheads, d], k/v [b, s_k, nheads_k, d]. Group mode (jagged, given
    cu_seqlens_q and cu_seqlens_k, GPU int32 [batch + 1], and max_seqlen_q/k): q
    [total_q, nheads, d], k/v [total_k, nheads_k, d]. out: optional output tensor (it shares
    no memory with the inputs), q's
    shape and dtype. Otherwise as gdpa_varlen_func.
    """
    group = cu_seqlens_q is not None
    if group != (cu_seqlens_k is not None):
        raise ValueError("gdpa_infer takes both cu_seqlens_q and cu_seqlens_k, or neither")
    if group:
        if max_seqlen_q is None or max_seqlen_k is None:
            raise ValueError("gdpa_infer in group mode takes max_seqlen_q and max_seqlen_k")
        q3, k3, v3 = q, k, v
        offs_q, offs_k = cu_seqlens_q, cu_seqlens_k
        mq, mk = max_seqlen_q, max_seqlen_k
    else:
        b, s_q, s_k = q.shape[0], q.shape[1], k.shape[1]
        q3 = q.reshape(b * s_q, *q.shape[2:])
        k3 = k.reshape(b * s_k, *k.shape[2:])
        v3 = v.reshape(b * s_k, *v.shape[2:])
        offs_q = _uniform_offsets(b, s_q, q.device)
        offs_k = _uniform_offsets(b, s_k, q.device)
        mq, mk = s_q, s_k
    if out is not None and (out.shape != q.shape or out.dtype != q.dtype or out.device != q.device):
        raise RuntimeError("out must match query in dtype, device and shape")
    norms = (
        fused_rms_norm,
        fused_q_residual_add,
        fused_layernorm,
        rms_norm_weight,
        layernorm_weight,
        layernorm_bias,
        residual,
        float(rms_norm_eps),
        float(layernorm_eps),
    )
    Tensor = torch.Tensor
    if (
        type(q) is Tensor
        and type(k) is Tensor
        and type(v) is Tensor
        and q.is_cuda
        # (the kernels write O in 16-byte vectors: an out they cannot write is copied to)
        and (
            out is None
            or (_plain_eager((out,)) and out.is_contiguous() and out.data_ptr() % 16 == 0)
        )
        and not _is_compiling()
        and _no_dispatch_mode()
        and not _needs_grad(
            (q, k, v, rms_norm_weight, layernorm_weight, layernorm_bias, residual)
        )
        and activation != "softmax"
    ):
        # eager: straight to the binding, which writes out when given
        out3 = None if out is None else out.view(q3.shape)
        res = _gdpa_varlen_fwd(
            q3, k3, v3, offs_q, offs_k, mq, mk, float(scale), activation, out3, norms
        )
        return res.view(q.shape) if out is None else out
    _gdpa_check(
        "gdpa_infer",
        q,
        k,
        v,
        activation,
        (rms_norm_weight, layernorm_weight, layernorm_bias, residual),
    )
    res = _wrapped_gdpa_varlen_forward(
        q3, k3, v3, offs_q, offs_k, mq, mk, float(scale), activation, *norms
    ).view(q.shape)
    if out is None:
        return res
    out.copy_(res)
    return out
