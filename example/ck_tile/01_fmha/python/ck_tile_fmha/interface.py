# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from typing import Optional, Tuple, Union

import torch

from . import _C as fmha_gpu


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


def _apply(function, *args):
    """function.apply, or its forward directly in plain eager mode (_plain_eager) when no input
    needs a gradient: no autograd graph to record (about 4 us a call). forward then never touches
    ctx, which it uses only to save tensors for backward."""
    if not _plain_eager(args) or (
        torch.is_grad_enabled()
        and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
    ):
        return function.apply(*args)
    return function.forward(None, *args)


def _op_when_compiling(op, impl):
    """Call op (a custom op) unless the call is plain eager (_plain_eager), where its implementation
    runs directly and skips the op dispatcher (about 7 us a call on gfx1250 hosts); the autograd
    Functions around these calls record the graph either way."""

    def call(*args, **kwargs):
        if _plain_eager(args) and _plain_eager(kwargs.values()):
            return impl(*args, **kwargs)
        return op(*args, **kwargs)

    return call


def _fmha_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    return_softmax: bool,
    bias: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    qscale: str = "no_scale",
    return_lse: bool = True,
    block_size_q: int = 128,
    block_size_kv: int = 128,
    lse_log2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out, softmax_lse, S_dmask, rng_state = fmha_gpu.fwd(
        q,
        k,
        v,
        None,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        None,  # unused generator slot, kept for backwards-compat arg positioning
        bias,
        q_descale,
        k_descale,
        v_descale,
        qscale,
        return_lse,
        block_size_q,
        block_size_kv,
        lse_log2,
    )
    return out, softmax_lse, S_dmask, rng_state


_fmha_forward = _torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_forward", mutates_args=(), device_types="cuda"
)(_fmha_forward_impl)


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_forward")
def _fmha_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    return_softmax: bool,
    bias: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    qscale: str = "no_scale",
    return_lse: bool = True,
    block_size_q: int = 128,
    block_size_kv: int = 128,
    lse_log2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    batch_size, seqlen_q, num_heads, head_size = q.shape
    seqlen_k = k.shape[1]
    out_dtype = (
        torch.bfloat16 if q.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) else q.dtype
    )
    out = torch.empty_like(q, dtype=out_dtype)
    softmax_lse = torch.empty(
        (batch_size, num_heads, seqlen_q) if return_lse else (0,),
        dtype=torch.float32,
        device=q.device,
        layout=q.layout,
    )
    p = torch.empty((0,), dtype=q.dtype, device=q.device, layout=q.layout)
    if return_softmax:
        p = torch.empty(
            (batch_size, num_heads, seqlen_q, seqlen_k),
            dtype=torch.uint8,
            device=q.device,
            layout=q.layout,
        )
    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)

    return out, softmax_lse, p, rng_state


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_fmha_forward = _op_when_compiling(
        torch.ops.ck_tile_fmha._fmha_forward, _fmha_forward_impl
    )
else:
    _wrapped_fmha_forward = _fmha_forward


def fmha_fp8_func(
    q,
    k,
    v,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    *,
    qscale="pertensor",
    causal=False,
    window_size=(-1, -1),
    softmax_scale=None,
    return_lse=False,
    block_size_q=128,
    block_size_kv=128,
):
    """Fixed-length FP8 E4M3 attention; returns BF16 output, optionally FP32 LSE.

    Q: [batch, seqlen_q, nheads, dim]; K/V: [batch, seqlen_k, nheads_kv, dim].
    ``qscale`` selects the FP32 descale layout for each input:
      - no_scale: no descales; input values are used directly.
      - pertensor: one scale per tensor.
      - perhead: [batch, heads], with K/V using nheads_kv.
      - blockscale: [batch, heads, ceil(seqlen / block_size)]. The last
        dimension must be contiguous; block_size_q / block_size_kv default to 128.
        On gfx1250 V descales must be positive powers of two (E8M0); Q/K
        descales can be general FP32 values.

    Dequantized values are ``input.float() * descale``. Supports forward only,
    MHA/GQA/MQA and causal/local masks. LSE has shape [batch, nheads, seqlen_q].
    Use float8_e4m3fnuz on gfx94x and float8_e4m3fn on gfx950/gfx12. Per-head
    requires gfx1250. All FP8 modes on gfx1250 require head dimension <= 128 or 256.
    On gfx942/gfx950, no_scale/pertensor/blockscale support head dimensions <= 256;
    LSE requires gfx950, no_scale/pertensor, head dimension 128 and no/causal mask.
    Other modes, block sizes and LSE availability depend on the target's CK kernels.
    """
    if q.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        raise ValueError("FP8 attention requires float8_e4m3fn or float8_e4m3fnuz inputs")
    if any(x.requires_grad for x in (q, k, v, q_descale, k_descale, v_descale) if x is not None):
        raise ValueError("FP8 attention supports forward only")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("query, key and value must be four-dimensional")
    head_size = q.shape[-1]
    if not 0 < head_size <= 256 or k.shape[-1] != head_size or v.shape[-1] != head_size:
        raise ValueError("FP8 attention requires equal Q/K/V head dimensions in [1, 256]")
    if softmax_scale is None:
        softmax_scale = head_size ** (-0.5)
    if head_size % 8:
        q, k, v = (torch.nn.functional.pad(x, (0, 8 - head_size % 8)) for x in (q, k, v))
    out, lse, _, _ = _wrapped_fmha_forward(
        q,
        k,
        v,
        0.0,
        softmax_scale,
        causal,
        int(window_size[0]),
        int(window_size[1]),
        0.0,
        None,
        False,
        None,
        q_descale,
        k_descale,
        v_descale,
        qscale,
        return_lse,
        block_size_q,
        block_size_kv,
    )
    out = out[..., :head_size]
    return (out, lse) if return_lse else out


def _fmha_varlen_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_softmax: bool = False,
    block_table: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
    num_splits: int = 0,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    qscale: str = "no_scale",
    return_lse: bool = True,
    broadcast_q: bool = False,
    lse_log2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out, softmax_lse, S_dmask, rng_state = fmha_gpu.varlen_fwd(
        q,
        k,
        v,
        None,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        leftpad_k,
        block_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        zero_tensors,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        None,  # unused generator slot, kept for backwards-compat arg positioning
        num_splits,
        q_descale,
        k_descale,
        v_descale,
        qscale,
        return_lse,
        "softmax",
        broadcast_q,
        lse_log2,
    )
    return out, softmax_lse, S_dmask, rng_state


_fmha_varlen_forward = _torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_varlen_forward", mutates_args=(), device_types="cuda"
)(_fmha_varlen_forward_impl)


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_varlen_forward")
def _fmha_varlen_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_softmax: bool = False,
    block_table: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
    num_splits: int = 0,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    qscale: str = "no_scale",
    return_lse: bool = True,
    broadcast_q: bool = False,
    lse_log2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    total_q, num_heads, head_size = q.shape
    if broadcast_q:  # one Q block for every batch; O has a block per batch
        total_q *= cu_seqlens_q.numel() - 1

    out_dtype = (
        torch.bfloat16 if q.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) else q.dtype
    )
    out = q.new_empty((total_q, num_heads, head_size), dtype=out_dtype)
    softmax_lse = torch.empty(
        (num_heads, total_q) if return_lse else (0,),
        dtype=torch.float32,
        device=q.device,
        layout=q.layout,
    )
    p = torch.empty((0,), dtype=q.dtype, device=q.device, layout=q.layout)
    if return_softmax:
        p = torch.empty(
            (num_heads, total_q, max_seqlen_k),
            dtype=torch.uint8,
            device=q.device,
            layout=q.layout,
        )
    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    return out, softmax_lse, p, rng_state


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_fmha_varlen_forward = _op_when_compiling(
        torch.ops.ck_tile_fmha._fmha_varlen_forward, _fmha_varlen_forward_impl
    )
else:
    _wrapped_fmha_varlen_forward = _fmha_varlen_forward


def _gdpa_varlen_fwd(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, activation, out
):
    """The GDPA binding call; out: None, or the output tensor the kernel writes."""
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    return fmha_gpu.varlen_fwd(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        None,
        None,
        None,
        max_seqlen_q,
        max_seqlen_k,
        0.0,
        scale,
        False,
        False,
        -1,
        -1,
        0.0,
        False,
        None,
        0,
        None,
        None,
        None,
        "no_scale",
        False,
        activation,
    )[0]


def _fmha_varlen_gdpa_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    activation: str,
) -> torch.Tensor:
    return _gdpa_varlen_fwd(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, activation, None
    )


_fmha_varlen_gdpa_forward = _torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_varlen_gdpa_forward", mutates_args=(), device_types="cuda"
)(_fmha_varlen_gdpa_forward_impl)


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_varlen_gdpa_forward")
def _fmha_varlen_gdpa_forward_fake(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, activation
):
    return q.new_empty(q.shape)


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_fmha_varlen_gdpa_forward = _op_when_compiling(
        torch.ops.ck_tile_fmha._fmha_varlen_gdpa_forward, _fmha_varlen_gdpa_forward_impl
    )
else:
    _wrapped_fmha_varlen_gdpa_forward = _fmha_varlen_gdpa_forward


def _gdpa_check(name, q, k, v, activation):
    if activation == "softmax":
        raise ValueError(f"{name} takes a GDPA activation; softmax is the fmha_* functions")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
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
):
    """Generalized dot-product attention over jagged batches (group mode), forward only
    (gfx1250); the GDPA counterpart of fmha_varlen_func.

    out = act(scale * q k^T) v per batch and head, with no softmax, no normalization and
    no LSE. act is ``fast_gelu``, gelu with the tanh approximation (the hardware tanh); P
    is rounded to q's dtype before the second gemm.

    q: [total_q, nheads, d], k/v: [total_k, nheads_k, d] (nheads % nheads_k == 0),
    cu_seqlens_q/k: GPU int32 [batch + 1]. FP16/BF16, d 128 (the kernels are specialized to
    TCX's calls). No gradient: inputs that need one raise. Arguments no kernel of this build
    serves raise NotImplementedError.
    """
    _gdpa_check("gdpa_varlen_func", q, k, v, activation)
    return _wrapped_fmha_varlen_gdpa_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        float(scale),
        activation,
    )


# the earlier name of gdpa_varlen_func
fmha_varlen_gdpa_func = gdpa_varlen_func

# the offsets of b batches of s rows each, per (b, s, device): batch-mode GDPA runs on the
# group-mode kernels, whose equal-length batches are the batch layout
_gdpa_uniform_offsets = {}


def _uniform_offsets(b, s, device):
    # cached only for eager calls with plain sizes: under tracing or a fake mode the tensor
    # would be a fake one, and a symbolic size no key
    cacheable = type(b) is int and type(s) is int and not _is_compiling() and _no_dispatch_mode()
    t = _gdpa_uniform_offsets.get((b, s, device)) if cacheable else None
    if t is None:
        t = torch.arange(0, (b + 1) * s, s, dtype=torch.int32, device=device)
        if cacheable:
            _gdpa_uniform_offsets[(b, s, device)] = t
    return t


def gdpa_func(q, k, v, scale=1.0, activation="fast_gelu"):
    """Generalized dot-product attention (batch mode), forward only (gfx1250); the GDPA
    counterpart of fmha_func.

    q: [b, s_q, nheads, d], k/v: [b, s_k, nheads_k, d]; otherwise as gdpa_varlen_func.
    """
    _gdpa_check("gdpa_func", q, k, v, activation)
    b, s_q = q.shape[0], q.shape[1]
    s_k = k.shape[1]
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out = _wrapped_fmha_varlen_gdpa_forward(
        q.reshape(b * s_q, *q.shape[2:]),
        k.reshape(b * s_k, *k.shape[2:]),
        v.reshape(b * s_k, *v.shape[2:]),
        _uniform_offsets(b, s_q, q.device),
        _uniform_offsets(b, s_k, q.device),
        s_q,
        s_k,
        float(scale),
        activation,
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
):
    """GDPA for inference with the least host work per call; the GDPA counterpart of
    fmha_infer.

    Batch mode: q [b, s_q, nheads, d], k/v [b, s_k, nheads_k, d]. Group mode (jagged, given
    cu_seqlens_q and cu_seqlens_k, GPU int32 [batch + 1], and max_seqlen_q/k): q
    [total_q, nheads, d], k/v [total_k, nheads_k, d]. out: optional output tensor, q's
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
    Tensor = torch.Tensor
    if (
        type(q) is Tensor
        and type(k) is Tensor
        and type(v) is Tensor
        and q.is_cuda
        and (out is None or (_plain_eager((out,)) and out.is_contiguous()))
        and not _is_compiling()
        and _no_dispatch_mode()
        and not (
            (q.requires_grad or k.requires_grad or v.requires_grad) and torch.is_grad_enabled()
        )
        and activation != "softmax"
    ):
        # eager: straight to the binding, which writes out when given
        out3 = None if out is None else out.view(q3.shape)
        res = _gdpa_varlen_fwd(q3, k3, v3, offs_q, offs_k, mq, mk, float(scale), activation, out3)
        return res.view(q.shape) if out is None else out
    _gdpa_check("gdpa_infer", q, k, v, activation)
    res = _wrapped_fmha_varlen_gdpa_forward(
        q3, k3, v3, offs_q, offs_k, mq, mk, float(scale), activation
    ).view(q.shape)
    if out is None:
        return res
    out.copy_(res)
    return out


def _fmha_infer_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    alibi_slopes: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    return_lse: bool,
    lse_log2: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out, lse = fmha_gpu.infer(
        q, k, v, softmax_scale, causal, window_size_left, window_size_right,
        alibi_slopes, bias, return_lse, lse_log2,
    )  # fmt: skip
    # a custom op returns tensors only: no LSE is an empty one
    return out, lse if lse is not None else q.new_empty(0, dtype=torch.float32)


_fmha_infer = _torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_infer", mutates_args=(), device_types="cuda"
)(_fmha_infer_impl)


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_infer")
def _fmha_infer_fake(
    q, k, v, softmax_scale, causal, window_size_left, window_size_right,
    alibi_slopes, bias, return_lse, lse_log2,
):  # fmt: skip
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if not return_lse:
        return out, q.new_empty(0, dtype=torch.float32)
    rows = (q.shape[0], q.shape[2], q.shape[1]) if q.dim() == 4 else (q.shape[0], q.shape[1])
    return out, q.new_empty(rows, dtype=torch.float32)


def fmha_infer(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    bias=None,
    return_lse=False,
    lse_log2=False,
    out=None,
):
    """Attention for inference: the forward pass with the least host work per call.

    For decode and other calls whose kernel takes microseconds, where the general fmha_func
    (autograd, dropout and its RNG state, four allocations) costs more than the kernel. It
    allocates the output and, if asked, the LSE, and launches one kernel.

    q: [b, s_q, h, d] (flash-attention layout) or [b, s_q, d] (one head);
    k, v: [b, s_k, h_k, d] or [b, s_k, d], h % h_k == 0 (MQA/GQA). k and v may be the same
    tensor (shared KV). FP16/BF16, d a multiple of 8 up to 256; the last dimension contiguous.

    softmax_scale: default 1 / sqrt(d).
    causal, window_size=(left, right): bottom-right aligned masks, as in fmha_func.
    alibi_slopes: float32 [h] or [b, h]. bias: [s_q, s_k], q's dtype, shared by batches and heads.
    return_lse: also return the LSE, float32 [b, h, s_q] ([b, s_q] for [b, s, d] inputs);
    lse_log2 stores it in base 2 (log2 of the row sum of exp2(scale * log2(e) * q k^T)).
    out: optional output tensor, q's shape and dtype.

    Returns out, or (out, lse) with return_lse. Forward only: inputs that need a gradient raise.
    Arguments no kernel of this build serves on this GPU (dtype, head dim, mask or bias) raise
    NotImplementedError, a RuntimeError, so callers can fall back.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    left, right = window_size
    # _plain_eager and the gradient check, spelled out for this hot path: plain CUDA tensors (no
    # subclass such as FakeTensor or DTensor, no meta tensor), no dispatch mode, not compiling.
    Tensor = torch.Tensor
    if (
        type(q) is Tensor
        and type(k) is Tensor
        and type(v) is Tensor
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and (alibi_slopes is None and bias is None and out is None
             or _plain_eager((alibi_slopes, bias, out)))
        and not _is_compiling()
        and _no_dispatch_mode()
        and not (
            (q.requires_grad or k.requires_grad or v.requires_grad
             or (bias is not None and bias.requires_grad)
             or (alibi_slopes is not None and alibi_slopes.requires_grad))
            and torch.is_grad_enabled()
        )
    ):  # fmt: skip
        # eager: straight to the binding, which returns None for no LSE
        res, lse = fmha_gpu.infer(
            q, k, v, softmax_scale, causal, left, right, alibi_slopes, bias,
            return_lse, lse_log2, out,
        )  # fmt: skip
        return (res, lse) if return_lse else res
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, bias, alibi_slopes)
    ):
        raise NotImplementedError("fmha_infer is forward only; use fmha_func for training")
    res, lse = _fmha_infer(
        q, k, v, float(softmax_scale), causal, left, right, alibi_slopes, bias,
        return_lse, lse_log2,
    )  # fmt: skip
    if out is not None:
        if out.shape != res.shape or out.dtype != res.dtype or out.device != res.device:
            raise RuntimeError("out must match query in dtype, device and shape")
        out.copy_(res)
        res = out
    return (res, lse) if return_lse else res


def fmha_varlen_infer(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    return_lse=False,
    lse_log2=False,
    broadcast_q=False,
    uniform_seqlens=None,
):
    """Variable-length (jagged) attention for inference with the least host work per call; the
    group-mode counterpart of fmha_infer.

    For jagged batches whose kernel takes microseconds, where fmha_varlen_func's layers (the
    autograd Function, the eager checks over every argument, the custom op's argument list) cost
    about as much as the kernel: plain CUDA tensors in eager mode go straight to the binding.

    q: [total_q, nheads, d]; k, v: [total_k, nheads_k, d]. cu_seqlens_q/k: GPU int32
    [batch + 1]. max_seqlen_q/k bound the lengths of the individual sequences. No mask, bias,
    dropout or paged KV. softmax_scale: default 1 / sqrt(d). return_lse: also return the LSE,
    float32 [nheads, total_q]; lse_log2 and broadcast_q as in fmha_varlen_func.
    uniform_seqlens: whether the batches' lengths are about equal (a performance hint: the
    workgroups' layout). None takes it from max_seqlen_q/k against the mean lengths, which a
    loose bound misses: callers that know their batches say True or False.

    Returns out, or (out, lse) with return_lse. Forward only: inputs that need a gradient raise.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    Tensor = torch.Tensor
    if (
        type(q) is Tensor
        and type(k) is Tensor
        and type(v) is Tensor
        and type(cu_seqlens_q) is Tensor
        and type(cu_seqlens_k) is Tensor
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.shape[-1] % 8 == 0
        and not _is_compiling()
        and _no_dispatch_mode()
        and not (
            (q.requires_grad or k.requires_grad or v.requires_grad) and torch.is_grad_enabled()
        )
    ):
        # eager: straight to the binding (_fmha_varlen_forward_impl's call)
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        out, lse, _, _ = fmha_gpu.varlen_fwd(
            q, k, v, None, cu_seqlens_q, cu_seqlens_k, None, None, None, None,
            max_seqlen_q, max_seqlen_k, 0.0, softmax_scale, False, False, -1, -1, 0.0, False,
            None, 0, None, None, None, "no_scale", return_lse, "softmax", broadcast_q, lse_log2,
            uniform_seqlens,
        )  # fmt: skip
        return (out, lse) if return_lse else out
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise NotImplementedError(
            "fmha_varlen_infer is forward only; use fmha_varlen_func for training"
        )
    res = fmha_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale=softmax_scale, return_attn_probs=return_lse, broadcast_q=broadcast_q,
        lse_log2=lse_log2,
    )  # fmt: skip
    return (res[0], res[1]) if return_lse else res


def fmha_varlen_fp8_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    *,
    qscale="pertensor",
    causal=False,
    window_size=(-1, -1),
    softmax_scale=None,
    return_lse=False,
):
    """Variable-length FP8 E4M3 attention with BF16 output; forward only.

    Q: [total_q, nheads, dim]; K/V: [total_k, nheads_kv, dim].
    cu_seqlens_q/k are contiguous GPU int32 tensors of shape [batch + 1].
    max_seqlen_q/k bound the lengths of the individual sequences.

    qscale supports no_scale (no descales), pertensor (one FP32 scale per
    packed tensor), and perhead (FP32 [batch, heads], K/V using nheads_kv).
    Dequantization is input.float() * descale. Per-head scaling requires
    gfx1250. Other dtype, head dimension and LSE
    restrictions match fmha_fp8_func. Optional LSE has shape [nheads, total_q].
    Supports MHA/GQA/MQA and causal/local masks; paged KV is not supported.
    """
    if q.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        raise ValueError("FP8 attention requires float8_e4m3fn or float8_e4m3fnuz inputs")
    if any(x.requires_grad for x in (q, k, v, q_descale, k_descale, v_descale) if x is not None):
        raise ValueError("FP8 attention supports forward only")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("query, key and value must be three-dimensional")
    head_size = q.shape[-1]
    if not 0 < head_size <= 256 or k.shape[-1] != head_size or v.shape[-1] != head_size:
        raise ValueError("FP8 attention requires equal Q/K/V head dimensions in [1, 256]")
    if softmax_scale is None:
        softmax_scale = head_size ** (-0.5)
    if head_size % 8:
        q, k, v = (torch.nn.functional.pad(x, (0, 8 - head_size % 8)) for x in (q, k, v))
    out, lse, _, _ = _wrapped_fmha_varlen_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        0.0,
        softmax_scale,
        causal,
        int(window_size[0]),
        int(window_size[1]),
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        qscale=qscale,
        return_lse=return_lse,
    )
    out = out[..., :head_size]
    return (out, lse) if return_lse else out


@_torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_backward",
    mutates_args=("dq", "dk", "dv", "dbias"),
    device_types="cuda",
)
def _fmha_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    dbias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # dq, dk, dv are allocated by us so they should already be contiguous
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    (
        dq,
        dk,
        dv,
        softmax_d,
    ) = fmha_gpu.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        None,  # unused generator slot, kept for backwards-compat arg positioning
        rng_state,
        bias,
        dbias,
    )
    return softmax_d


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_backward")
def _fmha_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    dbias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)
    batch_size, seqlen_q, num_heads, _ = q.shape
    softmax_d = torch.empty((batch_size, num_heads, seqlen_q), device=q.device, dtype=torch.float32)

    return softmax_d


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_fmha_backward = torch.ops.ck_tile_fmha._fmha_backward
else:
    _wrapped_fmha_backward = _fmha_backward


@_torch_custom_op_wrapper(
    "ck_tile_fmha::_fmha_varlen_backward",
    mutates_args=("dq", "dk", "dv"),
    device_types="cuda",
)
def _fmha_varlen_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    # dq, dk, dv are allocated by us so they should already be contiguous
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    (
        dq,
        dk,
        dv,
        softmax_d,
    ) = fmha_gpu.varlen_bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        zero_tensors,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        None,  # unused generator slot, kept for backwards-compat arg positioning
        rng_state,
    )
    return softmax_d


@_torch_register_fake_wrapper("ck_tile_fmha::_fmha_varlen_backward")
def _fmha_varlen_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    batch_size = cu_seqlens_q.numel() - 1
    num_heads = q.shape[1]

    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)
    softmax_d = torch.empty(
        (batch_size, num_heads, max_seqlen_q), device=q.device, dtype=torch.float32
    )

    return softmax_d


if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4):
    _wrapped_fmha_varlen_backward = torch.ops.ck_tile_fmha._fmha_varlen_backward
else:
    _wrapped_fmha_varlen_backward = _fmha_varlen_backward


class FmhaQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        bias,
    ):
        is_grad = is_grad_enabled and (
            qkv.requires_grad or (bias is not None and bias.requires_grad)
        )
        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        q, k, v = qkv[:, :, 0].detach(), qkv[:, :, 1].detach(), qkv[:, :, 2].detach()
        head_size_og = q.size(3)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            bias=bias,
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state, bias)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state, bias = ctx.saved_tensors
        dbias = torch.empty_like(bias) if ctx.needs_input_grad[-1] else None
        qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
        dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
        head_size_og = dout.size(3)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dqkv[:, :, 0],
            dqkv[:, :, 1],
            dqkv[:, :, 2],
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bias=bias,
            dbias=dbias,
        )
        dqkv = dqkv[..., : dout.shape[-1]]  # We could have padded the head dimension
        return dqkv, None, None, None, None, None, None, None, None, None, dbias


class FmhaVarlenQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
    ):
        is_grad = is_grad_enabled and qkv.requires_grad
        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        q, k, v = qkv[:, 0].detach(), qkv[:, 1].detach(), qkv[:, 2].detach()
        head_size_og = q.size(2)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_varlen_forward(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            block_table=None,
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, cu_seqlens, rng_state)
            ctx.dropout_p = dropout_p
            ctx.max_seqlen = max_seqlen
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens, rng_state = ctx.saved_tensors
        qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
        dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
        head_size_og = dout.size(2)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_varlen_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dqkv[:, 0],
            dqkv[:, 1],
            dqkv[:, 2],
            cu_seqlens,
            cu_seqlens,
            ctx.max_seqlen,
            ctx.max_seqlen,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
        )
        dqkv = dqkv[..., : dout.shape[-1]]  # We could have padded the head dimension
        return dqkv, None, None, None, None, None, None, None, None, None, None, None


class FmhaKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        kv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        bias,
    ):
        is_grad = is_grad_enabled and (
            any(x.requires_grad for x in [q, kv]) or (bias is not None and bias.requires_grad)
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        k, v = kv[:, :, 0].detach(), kv[:, :, 1].detach()
        head_size_og = q.size(3)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            bias=bias,
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state, bias)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state, bias = ctx.saved_tensors
        dbias = torch.empty_like(bias) if ctx.needs_input_grad[-1] else None
        dq = torch.empty_like(q)
        kv_shape = k.shape[:-2] + (2, *k.shape[-2:])
        dkv = torch.empty(kv_shape, dtype=k.dtype, device=k.device)
        head_size_og = dout.size(3)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dkv[:, :, 0],
            dkv[:, :, 1],
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bias=bias,
            dbias=dbias,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dkv = dkv[..., : dout.shape[-1]]
        return dq, dkv, None, None, None, None, None, None, None, None, None, dbias


class FmhaVarlenKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
    ):
        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, kv])
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        k, v = kv[:, 0].detach(), kv[:, 1].detach()
        head_size_og = q.size(2)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_varlen_forward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            block_table=None,
        )
        if is_grad:
            ctx.save_for_backward(
                q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state
            )
            ctx.dropout_p = dropout_p
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state = ctx.saved_tensors
        dq = torch.empty_like(q)
        kv_shape = k.shape[:-2] + (2, *k.shape[-2:])
        dkv = torch.empty(kv_shape, dtype=k.dtype, device=k.device)
        head_size_og = dout.size(2)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_varlen_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dkv[:, 0],
            dkv[:, 1],
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dkv = dkv[..., : dout.shape[-1]]
        return dq, dkv, None, None, None, None, None, None, None, None, None, None, None, None, None


class FmhaFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        lse_log2,
        bias,
    ):
        is_grad = is_grad_enabled and (
            any(x.requires_grad for x in [q, k, v]) or (bias is not None and bias.requires_grad)
        )
        if lse_log2 and is_grad:
            raise NotImplementedError("fmha_func: lse_log2 is forward only")
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        head_size_og = q.size(3)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            bias=bias,
            lse_log2=lse_log2,
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state, bias)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state, bias = ctx.saved_tensors
        dbias = torch.empty_like(bias) if ctx.needs_input_grad[-1] else None
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        head_size_og = dout.size(3)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bias=bias,
            dbias=dbias,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dk = dk[..., : dout.shape[-1]]
        dv = dv[..., : dout.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, dbias


class FmhaVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        block_table,
        is_grad_enabled,
        broadcast_q,
        lse_log2,
    ):
        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, k, v])
        if (broadcast_q or lse_log2) and is_grad:
            raise NotImplementedError("fmha_varlen_func: broadcast_q and lse_log2 are forward only")
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        head_size_og = q.size(2)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_fmha_varlen_forward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            block_table=block_table,
            broadcast_q=broadcast_q,
            lse_log2=lse_log2,
        )
        if is_grad:
            ctx.save_for_backward(
                q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state
            )
            ctx.dropout_p = dropout_p
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic

        out = out_padded if out_padded.size(-1) == head_size_og else out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        head_size_og = dout.size(2)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _wrapped_fmha_varlen_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dk = dk[..., : dout.shape[-1]]
        dv = dv[..., : dout.shape[-1]]
        return (
            dq,
            dk,
            dv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fmha_qkvpacked_func(
    qkv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bias=None,
):
    """dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling fmha_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    fmha_kvpacked_func and fmha_func.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between [i - window_size[0], i + window_size[1]] inclusive.

    Arguments:
        qkv: (batch_size, seqlen, 3, nheads, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of (-alibi_slope * |i - j|) is added to
            the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        bias: Optional (seqlen_q, seqlen_k) tensor with the same dtype and device as q.
            Added to QK^T * softmax_scale before softmax, shared across batches and heads.
            The last dimension must be contiguous. Cannot be combined with alibi_slopes.
            Gradients with respect to bias are supported.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (batch_size, nheads, seqlen, seqlen).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaQKVPackedFunc,
        qkv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        bias,
    )


def fmha_kvpacked_func(
    q,
    kv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bias=None,
):
    """dropout_p should be set to 0.0 during evaluation
    If K, V are already stacked into 1 tensor, this function will be faster than
    calling fmha_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of K, V.
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        kv: (batch_size, seqlen, 2, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        bias: Optional (seqlen_q, seqlen_k) tensor with the same dtype and device as q.
            Added to QK^T * softmax_scale before softmax, shared across batches and heads.
            The last dimension must be contiguous. Cannot be combined with alibi_slopes.
            Gradients with respect to bias are supported.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (batch_size, nheads, seqlen_q, seqlen_k).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaKVPackedFunc,
        q,
        kv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        bias,
    )


def fmha_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bias=None,
    lse_log2=False,
):
    """dropout_p should be set to 0.0 during evaluation
    lse_log2 (forward only): the returned softmax_lse in base 2, log2 of the softmax normalizer.
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k: (batch_size, seqlen, nheads_k, headdim)
        v: (batch_size, seqlen, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        bias: Optional (seqlen_q, seqlen_k) tensor with the same dtype and device as q.
            Added to QK^T * softmax_scale before softmax, shared across batches and heads.
            The last dimension must be contiguous. Cannot be combined with alibi_slopes.
            Gradients with respect to bias are supported.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (batch_size, nheads, seqlen_q, seqlen_k).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaFunc,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        lse_log2,
        bias,
    )


def fmha_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling fmha_varlen_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    fmha_varlen_kvpacked_func and fmha_varlen_func.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between [i - window_size[0], i + window_size[1]] inclusive.

    Arguments:
        qkv: (total, 3, nheads, headdim), where total = total number of tokens in the batch.
        cu_seqlens: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into qkv.
        max_seqlen: int. Maximum sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of (-alibi_slope * |i - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (nheads, total_q, max_seqlen_k).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaVarlenQKVPackedFunc,
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
    )


def fmha_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    If K, V are already stacked into 1 tensor, this function will be faster than
    calling fmha_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of K, V.
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        kv: (total_k, 2, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (nheads, total_q, max_seqlen_k).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaVarlenKVPackedFunc,
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
    )


def fmha_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    broadcast_q=False,
    lse_log2=False,
):
    """dropout_p should be set to 0.0 during evaluation
    broadcast_q (forward only, FP16/BF16, no paged KV): q is one block of rows that every batch
        attends, max_seqlen_q is q.shape[0], and batch b's output is rows b * q.shape[0] onward
        of batch_size * q.shape[0]. cu_seqlens_q only gives batch_size (its values are not read:
        cu_seqlens_k serves). Builds without such kernels raise NotImplementedError.
    lse_log2 (forward only): the returned softmax_lse in base 2, log2 of the softmax normalizer
        (stored by the gfx1250 qr_tdm kernels; elsewhere the natural log is rescaled).
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in K, V with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        k: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        v: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: uint8 (nheads, total_q, max_seqlen_k).
            Dropout random values; values <= floor(255 * (1 - dropout_p)) are kept.
    """
    return _apply(
        FmhaVarlenFunc,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        block_table,
        torch.is_grad_enabled(),
        broadcast_q,
        lse_log2,
    )


def fmha_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # only 0.0 is supported by this CK binding
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    return_softmax_lse=False,
):
    """
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_kvcache.py::test_fmha_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
            page_block_size must be a multiple of 128.
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim). Similar to k.
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: Unsupported; must be None.
        block_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Must be 0.0; this CK binding does not expose softcapping.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.

    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (q.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)
    cache_batch_idx = maybe_contiguous(cache_batch_idx)
    block_table = maybe_contiguous(block_table)
    out, softmax_lse = fmha_gpu.fwd_kvcache(
        q,
        k_cache,
        v_cache,
        k,
        v,
        cache_seqlens,
        rotary_cos,
        rotary_sin,
        cache_batch_idx,
        cache_leftpad,
        block_table,
        alibi_slopes,
        None,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        rotary_interleaved,
        num_splits,
    )
    return (out, softmax_lse) if return_softmax_lse else out
