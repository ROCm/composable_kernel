# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Generalized dot-product attention (GDPA): out = act(scale * q k^T) v, forward only."""

import functools
import inspect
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
# (ad_to_request_offset, output_offset, broadcast_q, use_start_end_offsets, total_num_objects,
#  out_scale, window_size_left, window_size_right, mask_type)
_NO_MAPS = (None, None, False, False, -1, 1.0, -1, -1, 0)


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
    maps=(),
    encodings=(),
):
    """The GDPA binding call; out: None, or the output tensor the kernel writes. maps: the
    batches' rows (ad_to_request_offset, output_offset, broadcast_q, use_start_end_offsets,
    total_num_objects), or none of them. encodings: the Q encoding tables the kernel adds,
    (params, int32 buckets) pairs."""
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if encodings:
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
            *(maps or _NO_MAPS),
            [params for params, _ in encodings],
            [buckets for _, buckets in encodings],
        )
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
        *maps,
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


# the activations, by their id in ensemble_activation_list
GDPA_ACTIVATIONS = (
    "raw",
    "gelu",
    "gelu_approx",
    "fast_gelu",
    "leaky_relu",
    "relu",
    "fast_gelu_bf16",
    "silu",
    "fast_silu",
    "hardswish",
    "relu_square",
)


def _gdpa_activation(activation, ensemble_activation_list, nheads):
    """The activation as the binding takes it: a name, or one a query head, comma-separated.
    ensemble_activation_list (ids into GDPA_ACTIVATIONS, or names) gives the first heads
    theirs; the heads past it take `activation`."""
    if not ensemble_activation_list:
        return activation
    names = [
        GDPA_ACTIVATIONS[a] if isinstance(a, int) else a for a in ensemble_activation_list
    ][:nheads]
    return ",".join(names + [activation] * (nheads - len(names)))


# a window size from which a bound is none (a batch has fewer rows; the kernels' own)
_GDPA_WINDOW_NONE = 1 << 30


def _gdpa_window(window_size, causal):
    """(window_size_left, window_size_right, mask_type) of the binding, as FMHA's: bounds below
    0 are none, as those past any batch are; mask_type 0 none, 1 from the top-left, 2 from the
    bottom-right."""

    def bound(size):
        return -1 if size is None or int(size) >= _GDPA_WINDOW_NONE else int(size)

    if causal:
        if window_size is None:
            window_size = (None, 0)
        elif isinstance(window_size, int):
            raise ValueError("causal takes a (left, right) window_size, or none")
        else:
            window_size = (window_size[0], 0)
    if window_size is None:
        return (-1, -1, 0)
    if isinstance(window_size, int):
        return (bound(window_size), bound(window_size), 1)
    left, right = window_size
    return (bound(left), bound(right), 2)


def _gdpa_check(name, q, k, v, activation, norm_tensors=()):
    if activation == "softmax":
        raise ValueError(
            f"{name} takes a GDPA activation; softmax is the fmha_* functions (ck_tile_fmha)"
        )
    if _needs_grad((q, k, v, *norm_tensors)):
        raise NotImplementedError(f"{name} is forward only")


def _gdpa_same_tensor(a, b):
    """Whether a is b, or a view of b's very elements (eager tensors: a traced one has no
    address): the binding's test of a residual that is q (the block's residual, which takes the
    encoded q)."""
    return a is b or (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and _plain_eager((a, b))
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
    )


# The query heads the fused norms' kernel takes (a cluster of 16 workgroups of three)
GDPA_FUSED_NORM_HEADS = 48

_GDPA_NORM_ARGS = (
    "fused_rms_norm",
    "fused_q_residual_add",
    "fused_layernorm",
    "rms_norm_weight",
    "layernorm_weight",
    "layernorm_bias",
    "residual",
    "rms_norm_eps",
    "layernorm_eps",
)


def _gdpa_norms_around(fn):
    """fn, a GDPA function, for the fused-norm calls no kernel takes too: the kernels fuse the
    pre-norm block (the layer norm, the Q residual and the RMS norm, on up to
    GDPA_FUSED_NORM_HEADS query heads); any other combination of the norms, or more heads,
    runs the attention's kernel with the norms as PyTorch operators around it. The values are
    the fused kernel's to rounding."""

    signature = inspect.signature(fn)
    var_keyword = next(
        (p.name for p in signature.parameters.values() if p.kind is p.VAR_KEYWORD), None
    )

    @functools.wraps(fn)
    def call(q, k, v, *args, **kwargs):
        try:
            return fn(q, k, v, *args, **kwargs)
        except NotImplementedError:
            # (the arguments by name, however they were passed: this path alone pays for it)
            kwargs = dict(signature.bind(q, k, v, *args, **kwargs).arguments)
            kwargs.update(kwargs.pop(var_keyword, {}) if var_keyword else {})
            q, k, v = kwargs.pop("q"), kwargs.pop("k"), kwargs.pop("v")
            args = ()
            # (forward only: no gradient through the operators around a kernel that has none)
            tensors = (q, k, v) + tuple(
                kwargs.get(name)
                for name in ("rms_norm_weight", "layernorm_weight", "layernorm_bias", "residual")
            )
            if (
                not kwargs.get("fused_rms_norm")
                or k is None
                or v is None
                or _needs_grad(tensors)
            ):
                raise
        norms = {name: kwargs.pop(name) for name in _GDPA_NORM_ARGS if name in kwargs}
        out = kwargs.pop("out", None)
        # (the Q encodings are Q's, ahead of its layer norm)
        encodings = {
            name: kwargs.pop(name)
            for name in [
                table + part
                for table in GDPA_Q_ENCODINGS
                for part in ("_params", "_bucket_values")
            ]
            if name in kwargs
        }
        encoded = _gdpa_add_encodings(q, _gdpa_q_encodings(fn.__name__, q, encodings))
        # (a residual that is q: the block's x, the encoded q)
        if _gdpa_same_tensor(norms.get("residual"), q):
            norms["residual"] = encoded
        q = encoded
        c = q.shape[-2] * q.shape[-1]

        def rows(t):
            return None if t is None else t.reshape(-1, c).float()

        if norms.get("fused_layernorm"):
            lw, lb = rows(norms.get("layernorm_weight")), rows(norms.get("layernorm_bias"))
            q = (
                torch.nn.functional.layer_norm(
                    rows(q),
                    [c],
                    None if lw is None else lw.view(c),
                    None if lb is None else lb.view(c),
                    float(norms.get("layernorm_eps", 1e-5)),
                )
                .to(q.dtype)
                .view(q.shape)
            )
        x = fn(q, k, v, *args, **kwargs)
        shape, dtype = x.shape, x.dtype
        x = rows(x)
        if norms.get("fused_q_residual_add"):
            if x.shape[0] != q.numel() // c:
                raise NotImplementedError(
                    f"{fn.__name__}: the Q residual needs an output row a query row"
                )
            x = x + rows(q)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(norms.get("rms_norm_eps", 1e-5)))
        if norms.get("rms_norm_weight") is not None:
            x = x * rows(norms["rms_norm_weight"])
        if norms.get("residual") is not None:
            x = x + rows(norms["residual"])
        x = x.to(dtype).view(shape)
        if out is None:
            return x
        out.copy_(x.view(out.shape))
        return out

    return call

# The tables a query row may take an encoding from
GDPA_Q_ENCODINGS = (
    "ts_encoding",
    "ts_event_request_even",
    "ts_event_request_log",
    "ts_adjacent_event_log",
    "pos_emb",
)


def _gdpa_q_encodings(name, q, encodings):
    """The Q encoding tables given, (params, bucket_values) pairs: row i takes
    params[bucket_values[i]] of each, a [buckets, d] table for every head or a
    [buckets, nheads, d] one."""
    tables = []
    for table in GDPA_Q_ENCODINGS:
        params = encodings.pop(table + "_params", None)
        buckets = encodings.pop(table + "_bucket_values", None)
        if params is None and buckets is None:
            continue
        if params is None or buckets is None:
            raise ValueError(f"{name}: {table}_params and {table}_bucket_values go together")
        if buckets.shape != q.shape[:1] or params.shape[-1] != q.shape[-1]:
            raise ValueError(
                f"{name}: {table}_bucket_values is a bucket a query row and {table}_params "
                f"[buckets, d] or [buckets, nheads, d]"
            )
        tables.append((params, buckets))
    if encodings:
        raise TypeError(f"{name}: unexpected arguments {sorted(encodings)}")
    return tables


def _gdpa_add_encodings(q, tables):
    """q with its encodings (_gdpa_q_encodings), added in fp32 and rounded to q's dtype once: the
    PyTorch operators of the calls whose kernel does not add them."""
    add = None
    for params, buckets in tables:
        rows = params[buckets.long()].float().view(q.shape[0], -1, q.shape[-1])
        add = rows if add is None else add + rows
    return q if add is None else (q.float() + add).to(q.dtype)


def _gdpa_kernel_encodings(q, tables):
    """The tables as the kernel takes them (contiguous, of q's dtype, int32 buckets), or None
    where it does not: a table of another dtype or head count, or one a gradient is asked of.
    The kernel does not check a bucket against its table: that is checked here."""
    taken = []
    for params, buckets in tables:
        if (
            params.dtype != q.dtype
            or params.dim() not in (2, 3)
            or (params.dim() == 3 and params.shape[1] != q.shape[1])
            or buckets.dtype.is_floating_point
            or _needs_grad((params,))
        ):
            return None
        low, high = torch.aminmax(buckets)
        if low.item() < 0 or high.item() >= params.shape[0]:
            raise IndexError(
                f"a Q encoding bucket is out of its table's range: buckets in "
                f"[{low.item()}, {high.item()}], a table of {params.shape[0]} buckets"
            )
        taken.append((params.contiguous(), buckets.to(torch.int32).contiguous()))
    return taken


@_gdpa_norms_around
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
    ensemble_activation_list=None,
    ad_to_request_offset=None,
    output_offset=None,
    broadcast_q=False,
    use_start_end_offsets=False,
    total_num_objects=None,
    out_scale=1.0,
    window_size=None,
    causal=False,
    **q_encodings,
):
    """Generalized dot-product attention over jagged batches (group mode), forward only
    (gfx1250); the GDPA counterpart of ck_tile_fmha's
    fmha_varlen_func.

    out = act(scale * q k^T) v per batch and head, with no softmax, no normalization and
    no LSE. act is ``fast_gelu`` by default, gelu with the tanh approximation (the hardware
    tanh), or another of GDPA_ACTIVATIONS; ensemble_activation_list gives the first query
    heads an activation each (ids into GDPA_ACTIVATIONS, or names). P is rounded to q's
    dtype before the second gemm.

    Fused inputs: with k and v None, q is [total, nheads, 3 d], a row's q, k and v one after
    another; with v None, k is [total_k, nheads_k, 2 d], k then v.

    q: [total_q, nheads, d], k/v: [total_k, nheads_k, d] (nheads % nheads_k == 0),
    cu_seqlens_q/k: GPU int32 [batch + 1]. FP16/BF16, d 128 (the only head dim with
    kernels). No gradient: inputs that need one raise. Arguments no kernel of this build
    serves raise NotImplementedError.

    Fused norms (a kernel takes the pre-norm block, the layer norm with the Q residual and
    the RMS norm, on up to 48 query heads; any other combination runs the attention's kernel
    and the norms as PyTorch operators): with ``fused_rms_norm`` the kernel also normalizes each
    query row over all its heads (nheads * d values),

        q' = layer_norm(q) * layernorm_weight + layernorm_bias    (fused_layernorm)
        out = rms_norm(gdpa(q', k, v) + q') * rms_norm_weight + residual

    with the ``+ q'`` under ``fused_q_residual_add``. The weights and the bias are contiguous
    tensors of nheads * d values, residual one of out's size (added to the RMS norm in fp32),
    all of q's dtype; None leaves them out. The kernel's residual is q itself (the pre-norm
    block's); another tensor runs the norms as PyTorch operators.

    max_seqlen_k bounds the batches' keys. The fused norms on up to 128 keys keep to it: of a
    batch with more keys than it says, the keys past them are left out. A batch's queries past
    max_seqlen_q are left out: their rows of the output are not computed (they are 0 where
    max_seqlen_q is short of the queries a batch on average, and when the batches' rows are
    mapped; otherwise not written).

    out_scale: a scale past the activation, P = act(scale * q k^T) * out_scale (eager only).
    window_size, causal: a mask (eager only). An int w: query i of a batch takes its keys j
    with |i - j| <= w. A pair (left, right), None being no bound: the keys
    i + s - left <= j <= i + s + right, s = len_k - len_q (the windows aligned at the batch's
    last query and key, the queries max_seqlen_q leaves out counted). causal: (None, 0). A
    bound of 2**30 or more is none.

    Which rows a batch takes (int32 tensors on the device; eager only):
    ad_to_request_offset [batch]: batch b's keys are key batch ad_to_request_offset[b]'s
    (cu_seqlens_k then has the key batches), so several batches share one set of keys.
    broadcast_q: the queries are one batch, taken by a batch a batch of keys (cu_seqlens_k's
    count, with ad_to_request_offset too: batch b then takes the key batch it names); the
    output is [batch * len_q, nheads, d], batch b's rows from output_offset[b] (default
    b * len_q).
    output_offset [batch]: batch b's first row of the output.
    use_start_end_offsets: cu_seqlens_q/k hold a (start, end) pair a batch, so the batches'
    rows may overlap; the output then has total_num_objects rows, and output_offset is laid
    out as the pairs are (batch b's first row is output_offset[2 b]).

    Q encodings (GDPA_Q_ENCODINGS: ts_encoding, ts_event_request_even, ts_event_request_log,
    ts_adjacent_event_log, pos_emb), each a pair <name>_params, <name>_bucket_values: query row
    i takes <name>_params[<name>_bucket_values[i]] ahead of the attention, the table
    [buckets, d] (every head) or [buckets, nheads, d], the buckets an integer a row, each
    within its table (0 <= bucket < buckets; an IndexError otherwise). They are added in fp32 and q rounded
    once. The kernel adds them (eager calls, tables of q's dtype); otherwise PyTorch operators
    do before the kernel. With the fused norms the block runs on the encoded q: its layer norm,
    and a residual that is q.
    """
    # fused inputs: k (and v) None, q's last dim holding them one after another
    if k is None:
        if v is not None:
            raise ValueError("gdpa_varlen_func: v comes with k")
        d = q.shape[-1] // 3
        q, k, v = q[..., :d], q[..., d : 2 * d], q[..., 2 * d : 3 * d]
    elif v is None:
        d = k.shape[-1] // 2
        k, v = k[..., :d], k[..., d : 2 * d]
    # The Q encodings: the kernels add them (their run-time copy; eager calls); any other call
    # adds them here. With the fused norms the block's x is the encoded q: a residual that is q
    # is the encoded one.
    tables = _gdpa_q_encodings("gdpa_varlen_func", q, q_encodings)
    encodings = None
    if tables and q.shape[0] > 0 and q.shape[-1] == 128:
        tensors = [q, k, v, cu_seqlens_q, cu_seqlens_k]
        tensors += [t for pair in tables for t in pair]
        if _plain_eager(tensors) and not _needs_grad((q, k, v)):
            encodings = _gdpa_kernel_encodings(q, tables)
    if encodings is None and tables:
        encoded = _gdpa_add_encodings(q, tables)
        if _gdpa_same_tensor(residual, q):
            residual = encoded
        q = encoded
    activation = _gdpa_activation(activation, ensemble_activation_list, q.shape[1])
    _gdpa_check(
        "gdpa_varlen_func",
        q,
        k,
        v,
        activation,
        (rms_norm_weight, layernorm_weight, layernorm_bias, residual),
    )
    if (
        ad_to_request_offset is not None
        or output_offset is not None
        or broadcast_q
        or use_start_end_offsets
        or out_scale != 1.0
        or window_size is not None
        or causal
        or encodings
    ):
        return _gdpa_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            float(scale),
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
                float(rms_norm_eps),
                float(layernorm_eps),
            ),
            (
                ad_to_request_offset,
                output_offset,
                bool(broadcast_q),
                bool(use_start_end_offsets),
                -1 if total_num_objects is None else int(total_num_objects),
                float(out_scale),
                *_gdpa_window(window_size, causal),
            ),
            encodings or (),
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


@_gdpa_norms_around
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
    ensemble_activation_list=None,
):
    """Generalized dot-product attention (batch mode), forward only (gfx1250); the GDPA
    counterpart of ck_tile_fmha's fmha_func.

    q: [b, s_q, nheads, d], k/v: [b, s_k, nheads_k, d]; otherwise as gdpa_varlen_func.
    """
    activation = _gdpa_activation(activation, ensemble_activation_list, q.shape[2])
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


@_gdpa_norms_around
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
    ensemble_activation_list=None,
):
    """GDPA for inference with the least host work per call; the GDPA counterpart of
    ck_tile_fmha's fmha_infer.

    Batch mode: q [b, s_q, nheads, d], k/v [b, s_k, nheads_k, d]. Group mode (jagged, given
    cu_seqlens_q and cu_seqlens_k, GPU int32 [batch + 1], and max_seqlen_q/k): q
    [total_q, nheads, d], k/v [total_k, nheads_k, d]. out: optional output tensor (it shares
    no memory with the inputs), q's
    shape and dtype. Otherwise as gdpa_varlen_func.
    """
    activation = _gdpa_activation(activation, ensemble_activation_list, q.shape[-2])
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
