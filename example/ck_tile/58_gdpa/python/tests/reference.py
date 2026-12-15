# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import torch
import torch.nn.functional as F


ACTIVATIONS = {
    "raw": lambda x: x,
    "gelu": F.gelu,
    "gelu_approx": lambda x: F.gelu(x, approximate="tanh"),
    "fast_gelu": lambda x: F.gelu(x, approximate="tanh"),
    "leaky_relu": lambda x: F.leaky_relu(x, 0.01),
    "relu": F.relu,
    "fast_gelu_bf16": lambda x: 0.5 * x * (1 + torch.tanh(0.796875 * (x + 0.044715 * x**3))),
    "silu": F.silu,
    "fast_silu": F.silu,
    "hardswish": F.hardswish,
    "relu_square": lambda x: F.relu(x) ** 2,
}


# (activations: one for every head, or one a query head)
def gdpa_ref(q, k, v, q_lens, k_lens, scale, activations=("fast_gelu",)):
    """fp32 act(scale q k^T) v per batch, P rounded to q's dtype as the kernel rounds it."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k.shape[1]
    qs, ks = 0, 0
    for lq, lk in zip(q_lens, k_lens):
        if lq and lk:
            qb = q[qs : qs + lq].float().transpose(0, 1)
            kb = k[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            vb = v[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            s = scale * qb @ kb.transpose(-1, -2)
            acts = list(activations) * (q.shape[1] if len(activations) == 1 else 1)
            p = torch.stack([ACTIVATIONS[a](s[h]) for h, a in enumerate(acts)])
            p = p.to(q.dtype).float()
            out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


def masked_ref(q, k, v, q_lens, k_lens, scale, allowed):
    """gdpa_ref with a mask: allowed(i, j, lq, lk) of a batch's query and key indices."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    qs = ks = 0
    for lq, lk in zip(q_lens, k_lens):
        qb = q[qs : qs + lq].float().transpose(0, 1)
        kb, vb = (x[ks : ks + lk].float().transpose(0, 1) for x in (k, v))
        i = torch.arange(lq, device=q.device)[:, None]
        j = torch.arange(lk, device=q.device)[None]
        s = (scale * qb @ kb.transpose(-1, -2)).masked_fill(~allowed(i, j, lq, lk), 0)
        p = F.gelu(s, approximate="tanh").to(q.dtype).float()
        out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


def attn_ref(q, k, v, q_lens, k_lens, scale, kept, activation="fast_gelu"):
    """gdpa_ref with a mask of pairs: kept[b] is batch b's [lq, lk] bool tensor, True where the
    query takes the key; a pair left out contributes nothing, whatever the activation."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k.shape[1]
    qs = ks = 0
    for b, (lq, lk) in enumerate(zip(q_lens, k_lens)):
        if lq and lk:
            qb = q[qs : qs + lq].float().transpose(0, 1)
            kb = k[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            vb = v[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            p = ACTIVATIONS[activation](scale * qb @ kb.transpose(-1, -2))
            p = p.masked_fill(~kept[b].to(q.device), 0).to(q.dtype).float()
            out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


def context_kept(lq, lk, c, causal=True, target_self=True):
    """The context / target mask of a batch of lq queries and lk keys as a [lq, lk] bool
    tensor: the first c positions are the context. A context query keeps the context keys
    (causal: up to its own), a target every context key and, with target_self, its own key."""
    i = torch.arange(lq).view(-1, 1)
    j = torch.arange(lk).view(1, -1)
    context = (j < c) & ((i >= c) | (j <= i) | (not causal))
    own = (j >= c) & (i >= c) & (i == j) & bool(target_self)
    return context | own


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
        y = y + residual.float().view(n, c)
    return y.view(q.shape)
