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
    runs directly and skips the op dispatcher (host work a call does not need)."""

    def call(*args, **kwargs):
        if _plain_eager(args) and _plain_eager(kwargs.values()):
            return impl(*args, **kwargs)
        return op(*args, **kwargs)

    return call


# The fused norms' arguments, in the form every function here takes (see gdpa_varlen_func):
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
    attn=None,
    context=None,
):
    """The GDPA binding call; out: None, or the output tensor the kernel writes. maps: the
    batches' rows (ad_to_request_offset, output_offset, broadcast_q, use_start_end_offsets,
    total_num_objects), or None. encodings: the Q encoding tables the kernel adds,
    (params, int32 buckets) pairs. attn: the attention mask's records (GdpaAttnMask). context:
    the context / target mask, (context_lens tensor or None, context_len, context_causal,
    target_self)."""
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if attn is not None or context is not None:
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
            None if attn is None else attn.records,
            None if attn is None else attn.seqstart,
            0 if attn is None else attn.ktiles,
            *(context or (None, -1, False, False)),
        )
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
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


# the activations, by id in ensemble_activation_list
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
    ensemble_activation_list (ids into GDPA_ACTIVATIONS, or names) gives the first heads'
    activations; the heads past it take `activation`."""
    if not ensemble_activation_list:
        return activation
    names = [GDPA_ACTIVATIONS[a] if isinstance(a, int) else a for a in ensemble_activation_list][
        :nheads
    ]
    return ",".join(names + [activation] * (nheads - len(names)))


# a window size from which a bound is none (a batch has fewer rows; the kernels' own)
_GDPA_WINDOW_NONE = 1 << 30


def _gdpa_window(window_size, causal):
    """(window_size_left, window_size_right, mask_type) of the binding, as FMHA's: bounds below
    0 are none, as bounds past any batch are; mask_type 0 none, 1 from the top-left, 2 from the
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


# The attention mask as the kernels take it (gdpa_fwd_args::attn_mask_ptr): a record a query
# tile (128 queries of a batch), of a word naming the key tiles (32 keys) its queries keep a
# key of and the pairs' bits, 32 a word.
_GDPA_MASK_ROWS = 128
_GDPA_MASK_KEYS = 32


class GdpaAttnMask:
    """An attention mask packed for the kernels by gdpa_attn_mask(): pass it as attn_mask to
    the GDPA functions, with the batches it was packed for, to pack it once for several
    calls. records: int32 words; seqstart: each batch's first record; ktiles: the key tiles a
    record holds."""

    __slots__ = ("records", "seqstart", "ktiles")

    def __init__(self, records, seqstart, ktiles):
        self.records, self.seqstart, self.ktiles = records, seqstart, ktiles


def _gdpa_mask_kept(name, attn_mask):
    """attn_mask as a bool tensor of the pairs kept: a bool mask is that (True: the pair takes
    part, as torch's scaled_dot_product_attention has it); a floating one is the additive form
    of a mask, 0 where kept and -inf where masked. Any other value would be a bias on the
    scores, which no kernel adds: it raises (the test reads the mask back: a host sync)."""
    if attn_mask.dtype == torch.bool:
        return attn_mask
    if not attn_mask.dtype.is_floating_point:
        raise TypeError(f"{name}: attn_mask is a bool tensor, or a floating one of 0 and -inf")
    masked = torch.isneginf(attn_mask)
    if bool(((attn_mask != 0) & ~masked).any()):
        raise NotImplementedError(
            f"{name}: a floating attn_mask is 0 where a pair is kept and -inf where it is "
            "masked; other values are a bias on the scores, which GDPA does not take"
        )
    return ~masked


def _gdpa_mask_records(
    kept, q_len, k_len, tiles, ktiles, row_start=None, offset=None, shared=False
):
    """The records of a mask (GdpaAttnMask) for batches of q_len[b] queries and k_len[b] keys
    (int64 tensors on the device), `tiles` records a batch (one set for all with shared).
    kept: [rows, keys] with batch b's query i at row row_start[b] + i (keys past its columns
    are masked), or flat, batch b's [q_len[b], k_len[b]] block row-major from offset[b].
    Everything is computed on the device, a part of the records at a time."""
    device = kept.device
    batches = q_len.numel()
    n_records = tiles if shared else batches * tiles
    words = _GDPA_MASK_ROWS * ktiles
    keys = ktiles * _GDPA_MASK_KEYS
    records = torch.empty((n_records, 1 + words), dtype=torch.int32, device=device)
    ar_rows = torch.arange(_GDPA_MASK_ROWS, device=device)
    ar_keys = torch.arange(keys, device=device)
    ar_tiles = torch.arange(ktiles, device=device)
    shifts = torch.arange(_GDPA_MASK_KEYS, dtype=torch.int32, device=device)
    flat = kept.reshape(-1) if offset is not None else None
    cols = min(kept.shape[-1], keys) if offset is None else 0
    k_all = k_len.max() if batches else k_len.new_zeros(())
    step = max(1, (1 << 25) // (_GDPA_MASK_ROWS * keys))
    for r0 in range(0, n_records, step):
        rec = torch.arange(r0, min(r0 + step, n_records), device=device)
        n = rec.numel()
        b = torch.zeros_like(rec) if shared else rec // tiles
        local = (rec % tiles)[:, None] * _GDPA_MASK_ROWS + ar_rows[None]  # [n, rows]
        k_valid = k_all.expand(n) if shared else k_len[b]
        valid = (local < q_len[b][:, None])[:, :, None] & (
            ar_keys[None, None] < k_valid[:, None, None]
        )
        if offset is not None:
            if flat.numel() == 0:
                bits = torch.zeros((n, _GDPA_MASK_ROWS, keys), dtype=torch.bool, device=device)
            else:
                index = (
                    offset[b][:, None, None]
                    + local[:, :, None] * k_len[b][:, None, None]
                    + ar_keys[None, None]
                ).clamp_(0, flat.numel() - 1)
                bits = flat[index]
        else:
            bits = torch.zeros((n, _GDPA_MASK_ROWS, keys), dtype=torch.bool, device=device)
            if kept.shape[0] > 0 and cols > 0:
                source = (row_start[b][:, None] + local).clamp_(0, kept.shape[0] - 1)
                bits[:, :, :cols] = kept[source.reshape(-1), :cols].view(n, _GDPA_MASK_ROWS, cols)
        bits = (bits & valid).view(n, _GDPA_MASK_ROWS, ktiles, _GDPA_MASK_KEYS)
        # a word a score register of the kernels': 16 queries by two keys 8 apart, a bit a
        # lane (bit r + 16 e of word 8 h + i of a 16-query group g and key tile t: query
        # 16 g + r and key 32 t + 16 h + 8 e + i)
        lanes = bits.view(n, _GDPA_MASK_ROWS // 16, 16, ktiles, 2, 2, 8).permute(
            0, 1, 3, 4, 6, 5, 2
        )
        records[r0 : r0 + n, 1:] = (
            (lanes.reshape(n, -1, 32).to(torch.int32) << shifts)
            .sum(-1, dtype=torch.int32)
            .view(n, words)
        )
        # the key tiles any query of the tile keeps a key of, and whether every pair of these tiles
        # is kept (the pairs past the batch's queries and keys aside)
        any_tile = bits.any(3).any(1)  # [n, ktiles]
        has = any_tile.any(1)
        lo = torch.where(has, any_tile.to(torch.int8).argmax(1), 0)
        hi = torch.where(has, ktiles - any_tile.flip(1).to(torch.int8).argmax(1), 0)
        all_tile = (bits | ~valid.view(bits.shape)).all(3).all(1)
        within = (ar_tiles[None] >= lo[:, None]) & (ar_tiles[None] < hi[:, None])
        all_kept = (all_tile | ~within).all(1) & has
        records[r0 : r0 + n, 0] = (lo | (hi << 15) | (all_kept.to(torch.int64) << 30)).to(
            torch.int32
        )
    if shared:
        seqstart = torch.zeros(batches, dtype=torch.int32, device=device)
    else:
        seqstart = torch.arange(0, batches * tiles, tiles, dtype=torch.int32, device=device)
    return GdpaAttnMask(records.view(-1), seqstart, ktiles)


def gdpa_attn_mask(
    attn_mask,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    attn_offset=None,
    ad_to_request_offset=None,
    broadcast_q=False,
    use_start_end_offsets=False,
):
    """attn_mask packed for the kernels (a GdpaAttnMask), for the batches these offsets give
    (in gdpa_varlen_func's form): gdpa_varlen_func does this on every call that gets a
    tensor; a caller with the same mask and batches over several calls packs it once.

    The mask is read, packed and summarized on the device (no host sync for a bool mask); the
    work and the memory are a few times the mask's own, and the records are a bit a pair of a
    batch's 128-query and 32-key tiles, every batch as many tiles as max_seqlen_q has."""
    name = "gdpa_attn_mask"
    kept = _gdpa_mask_kept(name, attn_mask)
    step = 2 if use_start_end_offsets else 1
    offsets = cu_seqlens_k if broadcast_q else cu_seqlens_q
    batches = offsets.numel() // 2 if use_start_end_offsets else offsets.numel() - 1
    device = cu_seqlens_q.device
    if kept.device != device:
        raise ValueError(f"{name}: attn_mask is on the offsets' device")
    index = torch.arange(max(batches, 0), device=device)
    q_batch = torch.zeros_like(index) if broadcast_q else index
    k_batch = index if ad_to_request_offset is None else ad_to_request_offset.long()
    q_start = cu_seqlens_q[q_batch * step].long()
    q_len = cu_seqlens_q[q_batch * step + 1].long() - q_start
    k_len = cu_seqlens_k[k_batch * step + 1].long() - cu_seqlens_k[k_batch * step].long()
    ktiles = max(-(-int(max_seqlen_k) // _GDPA_MASK_KEYS), 1)
    tiles = max(-(-int(max_seqlen_q) // _GDPA_MASK_ROWS), 1)
    if attn_offset is not None:
        # jagged, as the op's other tensors: batch b's [len_q, len_k] block, row-major, from
        # attn_offset[b] (with use_start_end_offsets a (start, end) pair a batch, its start at
        # 2 b, as output_offset is laid out)
        if attn_offset.numel() < (2 * batches - 1 if use_start_end_offsets else batches):
            raise ValueError(f"{name}: attn_offset has a block's start a batch")
        offset = attn_offset[index * step].long()
        return _gdpa_mask_records(kept, q_len, k_len, tiles, ktiles, offset=offset)
    if kept.dim() != 2:
        raise ValueError(
            f"{name}: attn_mask is [total_q, keys], a row a query row of q, or with attn_offset "
            "the batches' [len_q, len_k] blocks one after another"
        )
    # dense: row i is query row i of q; with broadcast_q every batch has the same rows
    return _gdpa_mask_records(
        kept, q_len, k_len, tiles, ktiles, row_start=q_start, shared=bool(broadcast_q)
    )


def _gdpa_context(name, context_lens, context_causal, target_self, batches=None):
    """The context / target mask as the binding takes it, or None: (a context length a batch as
    an int32 tensor or None, one for every batch or -1, context_causal, target_self)."""
    if context_lens is None:
        return None
    if isinstance(context_lens, torch.Tensor):
        if context_lens.dtype.is_floating_point or context_lens.dim() != 1:
            raise ValueError(f"{name}: context_lens is an int, or integers a batch")
        if batches is not None and context_lens.numel() != batches:
            raise ValueError(f"{name}: context_lens has a length a batch")
        return (
            context_lens.to(torch.int32).contiguous(),
            -1,
            bool(context_causal),
            bool(target_self),
        )
    if int(context_lens) < 0:
        raise ValueError(f"{name}: context_lens is not negative")
    return (None, int(context_lens), bool(context_causal), bool(target_self))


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
    pre-norm block (the layer norm, the Q residual and the RMS norm, on the query heads a
    cluster of its workgroups takes); any other combination of the norms, or more heads,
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
            # (the arguments by name, positional or keyword; only this path binds the signature)
            kwargs = dict(signature.bind(q, k, v, *args, **kwargs).arguments)
            kwargs.update(kwargs.pop(var_keyword, {}) if var_keyword else {})
            q, k, v = kwargs.pop("q"), kwargs.pop("k"), kwargs.pop("v")
            args = ()
            # (forward only: no gradient through the operators around a kernel that has none)
            tensors = (q, k, v) + tuple(
                kwargs.get(name)
                for name in ("rms_norm_weight", "layernorm_weight", "layernorm_bias", "residual")
            )
            if not kwargs.get("fused_rms_norm") or k is None or v is None or _needs_grad(tensors):
                raise
        norms = {name: kwargs.pop(name) for name in _GDPA_NORM_ARGS if name in kwargs}
        out = kwargs.pop("out", None)
        # (the Q encodings are Q's, ahead of its layer norm)
        encodings = {
            name: kwargs.pop(name)
            for name in [
                table + part for table in GDPA_Q_ENCODINGS for part in ("_params", "_bucket_values")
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
        x = x * torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + float(norms.get("rms_norm_eps", 1e-5))
        )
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
    PyTorch operators of the calls whose kernel does not add the encodings."""
    add = None
    for params, buckets in tables:
        rows = params[buckets.long()].float().view(q.shape[0], -1, q.shape[-1])
        add = rows if add is None else add + rows
    return q if add is None else (q.float() + add).to(q.dtype)


def _gdpa_kernel_encodings(q, tables):
    """The tables in the kernel's form (contiguous, of q's dtype, int32 buckets), or None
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
    attn_mask=None,
    attn_offset=None,
    context_lens=None,
    context_causal=True,
    target_self=True,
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
    all of q's dtype; None leaves a tensor out. The kernel's residual is q itself (the pre-norm
    block's); another tensor runs the norms as PyTorch operators.

    max_seqlen_k bounds the batches' keys. The fused norms on up to 128 keys keep to it: of a
    batch with more keys than it says, the keys past the bound are left out. A batch's queries past
    max_seqlen_q are left out: the output rows of such queries are not computed (and are 0 where
    max_seqlen_q is short of the queries a batch on average, and when the batches' rows are
    mapped; otherwise not written).

    out_scale: a scale past the activation, P = act(scale * q k^T) * out_scale (eager only).
    window_size, causal: a mask (eager only). An int w: query i of a batch takes its keys j
    with |i - j| <= w. A pair (left, right), None being no bound: the keys
    i + s - left <= j <= i + s + right, s = len_k - len_q (the windows aligned at the batch's
    last query and key, the queries max_seqlen_q leaves out counted). causal: (None, 0). A
    bound of 2**30 or more is none.

    attn_mask: a mask of (query, key) pairs on top of that (eager only): a pair it leaves out
    contributes nothing, whatever the activation. A bool tensor, True where the pair takes
    part (torch's scaled_dot_product_attention convention), or a floating one in the additive
    form of a mask, 0 where kept and -inf where masked (any other value would be a bias on
    the scores: NotImplementedError; this form is read back for that test, a host sync).
    Without attn_offset it is [total_q, keys]: row i is query row i of q, column j the key j
    of the row's batch (keys past the columns are masked; with broadcast_q every batch has
    the same rows). With attn_offset (integers on the device, a start a batch; with
    use_start_end_offsets a (start, end) pair a batch, as output_offset is laid out) it is
    jagged as q and k are: the batches' masks one after another, batch b's a row-major
    [len_q, len_k] block from element attn_offset[b] (len_q and len_k the batch's queries and
    keys by the offsets and maps; under broadcast_q the one Q block's rows, under
    ad_to_request_offset the keys of the key batch it names). The mask is packed for the
    kernel on the device at every call (work and memory a few times the mask's own);
    gdpa_attn_mask() packs it once for several calls, and its result is taken here as
    attn_mask. Key tiles (32 keys) in which no query of a query tile (128 queries of a batch)
    keeps a key at either end of the batch's keys are skipped, as a window's.

    context_lens: the context / target mask (eager only), with no mask tensor: a batch's
    sequence is its context followed by its targets, queries and keys counted alike (query i
    and key j of a batch are positions i and j of it), the first context_lens[b] positions of
    batch b being context (an int for every batch, or integers a batch on the device). A
    context query i keeps the context keys, with context_causal the keys up to its own (j <= i).
    A target query i keeps every context key, and with target_self its own key (j == i) too;
    no target sees another. Keys that hold the context alone (a context length of the keys'
    count or more) are all kept by the targets. It intersects with the other masks. The key
    tiles (32 keys) no query of a query tile (128 queries) keeps a key of are not
    computed: for target queries that is everything between the context and the targets' own keys
    (the fused pre-norm call on few keys computes the tiles between and masks the result).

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
    within its table (0 <= bucket < buckets; an IndexError otherwise). The rows are added in fp32
    and q rounded once. The kernel adds the rows (eager calls, tables of q's dtype); otherwise
    PyTorch operators do before the kernel. With the fused norms the block runs on the encoded q: its layer norm,
    and a residual that is q.
    """
    # fused inputs: k (and v) None, q's last dim holding q, k (and v) one after another
    if k is None:
        if v is not None:
            raise ValueError("gdpa_varlen_func: v comes with k")
        d = q.shape[-1] // 3
        q, k, v = q[..., :d], q[..., d : 2 * d], q[..., 2 * d : 3 * d]
    elif v is None:
        d = k.shape[-1] // 2
        k, v = k[..., :d], k[..., d : 2 * d]
    # The Q encodings: the kernels add the encodings (the run-time copy; eager calls); any other
    # call adds the encodings here. With the fused norms the block's x is the encoded q: a residual
    # that is q is the encoded one.
    tables = _gdpa_q_encodings("gdpa_varlen_func", q, q_encodings)
    # the attention mask, packed for the kernel (or packed already: GdpaAttnMask)
    attn = None
    if attn_mask is None:
        if attn_offset is not None:
            raise ValueError("gdpa_varlen_func: attn_offset comes with attn_mask")
    elif isinstance(attn_mask, GdpaAttnMask):
        attn = attn_mask
    else:
        if attn_offset is None and attn_mask.dim() == 2 and attn_mask.shape[0] != q.shape[0]:
            raise ValueError(
                "gdpa_varlen_func: attn_mask without attn_offset has a row a query row"
            )
        attn = gdpa_attn_mask(
            attn_mask,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            attn_offset,
            ad_to_request_offset,
            broadcast_q,
            use_start_end_offsets,
        )
    # (a length a batch: the batches the offsets give, as gdpa_attn_mask counts)
    batch_offsets = cu_seqlens_k if broadcast_q else cu_seqlens_q
    context = _gdpa_context(
        "gdpa_varlen_func",
        context_lens,
        context_causal,
        target_self,
        batch_offsets.numel() // 2 if use_start_end_offsets else batch_offsets.numel() - 1,
    )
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
        or attn is not None
        or context is not None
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
            attn,
            context,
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
    attn_mask=None,
    context_lens=None,
    context_causal=True,
    target_self=True,
):
    """Generalized dot-product attention (batch mode), forward only (gfx1250); the GDPA
    counterpart of ck_tile_fmha's fmha_func.

    q: [b, s_q, nheads, d], k/v: [b, s_k, nheads_k, d]; otherwise as gdpa_varlen_func.
    attn_mask (eager only): [b, s_q, s_k], or [s_q, s_k] for every batch, bool (True: the pair
    takes part) or floating (0 kept, -inf masked), as gdpa_varlen_func's. context_lens (an
    int, or integers a batch), context_causal, target_self: the context / target mask, as
    gdpa_varlen_func's.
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
    context = _gdpa_context("gdpa_func", context_lens, context_causal, target_self, b)
    if attn_mask is not None or context is not None:
        attn = None
        if attn_mask is not None:
            kept = _gdpa_mask_kept("gdpa_func", attn_mask)
            if kept.shape not in ((b, s_q, s_k), (s_q, s_k)) or kept.device != q.device:
                raise ValueError(
                    "gdpa_func: attn_mask is [b, s_q, s_k] or [s_q, s_k] on q's device"
                )
            shared = kept.dim() == 2
            index = torch.arange(b, device=q.device)
            attn = _gdpa_mask_records(
                kept.reshape(-1, s_k),
                torch.full_like(index, s_q),
                torch.full_like(index, s_k),
                max(-(-s_q // _GDPA_MASK_ROWS), 1),
                max(-(-s_k // _GDPA_MASK_KEYS), 1),
                row_start=index * (0 if shared else s_q),
                shared=shared,
            )
        out = _gdpa_varlen_fwd(
            q.reshape(b * s_q, *q.shape[2:]),
            k.reshape(b * s_k, *k.shape[2:]),
            v.reshape(b * s_k, *v.shape[2:]),
            _uniform_offsets(b, s_q, q.device),
            _uniform_offsets(b, s_k, q.device),
            s_q,
            s_k,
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
            (),
            (),
            attn,
            context,
        )
        return out.view(q.shape)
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
        # (the kernels write O in 16-byte vectors: an out the kernels cannot write is copied to)
        and (
            out is None
            or (_plain_eager((out,)) and out.is_contiguous() and out.data_ptr() % 16 == 0)
        )
        and not _is_compiling()
        and _no_dispatch_mode()
        and not _needs_grad((q, k, v, rms_norm_weight, layernorm_weight, layernorm_bias, residual))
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
