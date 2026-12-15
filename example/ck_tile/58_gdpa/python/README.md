# ck_tile_gdpa

PyTorch bindings of CK Tile's GDPA forward kernels (`example/ck_tile/58_gdpa`), for gfx1250:

```
out = act(scale * q k^T) v      per batch and head; act = fast_gelu (tanh GELU)
```

No softmax, no normalization, no LSE, forward only; fp16/bf16, head dim 128, MHA and GQA/MQA.

## Install

```bash
# with ROCm PyTorch installed
GPU_ARCHS=gfx1250 pip install --no-build-isolation .
# or, in place
GPU_ARCHS=gfx1250 python setup.py build_ext --inplace
```

`CK_ROOT` points the build at a Composable Kernel checkout (default: the one this package is
in); `CK_TILE_GDPA_CMAKE_ARGS` passes extra CMake arguments to the kernel build (e.g.
`-DGDPA_FWD_INSTANCE_FILTER=*_bf16_*`), and `CK_TILE_GDPA_BUILD_DIR` moves its build directory.

## API

```python
from ck_tile_gdpa import gdpa_func, gdpa_varlen_func, gdpa_infer

# batch mode: q [b, s_q, h, 128], k/v [b, s_k, h_k, 128]
out = gdpa_func(q, k, v, scale=1.0, activation="fast_gelu")

# group mode (jagged): q [total_q, h, 128], k/v [total_k, h_k, 128],
# cu_seqlens_q/k GPU int32 [batch + 1]
out = gdpa_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       scale=1.0, activation="fast_gelu")

# inference with the least host work a call; either mode, out= optional
out = gdpa_infer(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                 max_seqlen_k=None, scale=1.0, activation="fast_gelu", out=None)
```

Every function also takes the fused norms (see the example's README). The kernels fuse the
pre-norm block (`fused_rms_norm`, `fused_q_residual_add` and `fused_layernorm` together) on
up to 48 query heads; any other combination of the norms, or more heads, runs the attention's
kernel with the norms as PyTorch operators around it:

```python
# q' = layer_norm(q) * layernorm_weight + layernorm_bias                  (fused_layernorm)
# out = rms_norm(gdpa(q', k, v) + q') * rms_norm_weight + residual        (+ q': fused_q_residual_add)
out = gdpa_infer(q, k, v, ..., fused_rms_norm=True, fused_q_residual_add=True,
                 fused_layernorm=False, rms_norm_weight=None, layernorm_weight=None,
                 layernorm_bias=None, residual=None, rms_norm_eps=1e-5, layernorm_eps=1e-5)
```

Each norm is over a query row's `h * 128` values; the weights and the bias have that many,
`residual` out's size. The fused kernel's residual is `q` itself (pass `q`, or a view of it
on the same memory: the kernel keeps it and does not read it again); another tensor runs the
norms as PyTorch operators.

`gdpa_varlen_func` further takes, by keyword:

- `activation` (a name of `GDPA_ACTIVATIONS` or its id) and `ensemble_activation_list` (one
  for each of the first query heads);
- `out_scale` (a scale past the activation);
- masks, see [Masks](#masks): `window_size` and `causal`, `attn_mask` with `attn_offset`,
  `context_lens` with `context_causal` and `target_self`;
- which rows a batch takes: `ad_to_request_offset` (batches sharing a key batch; batches in
  a row that map to the same key batch are taken at once on the shared keys, staged once, when
  the keys are few enough to stay resident and the call has no bit mask or context),
  `broadcast_q`, `output_offset`, `use_start_end_offsets` with `total_num_objects`;
- fused inputs: `k=None, v=None` with `q` holding Q, K and V one after another in its last
  dim, or `v=None` with `k` holding K and V;
- Q encodings (`GDPA_Q_ENCODINGS`), each a pair `<name>_params` (`[buckets, 128]` or
  `[buckets, h, 128]`) and `<name>_bucket_values` (an integer a query row): the row takes its
  bucket's row of each table ahead of the attention, added in fp32 and rounded once. The
  kernel adds the rows (eager calls; a bucket out of its table raises an IndexError); any other
  call adds the rows with PyTorch operators before the kernel. With the fused norms the block
  runs on the encoded q: its layer norm, and a `residual` that is `q`.

`max_seqlen_k` also selects the kernel: with few enough keys a batch on a large enough grid,
the one that keeps a batch's K and V in LDS (the rule is in the example's README). The
functions work under `torch.compile` (custom op `ck_tile_gdpa::_gdpa_varlen_forward`).
Unlike `ck_tile_fmha`'s varlen forward, the call is not split into groups of heads to fit K
and V in the last-level cache: every call runs one kernel over all heads.

## Masks

Three masks, alone or together; a (query, key) pair takes part when every mask given keeps
it, and a masked pair contributes nothing whatever the activation (its P is 0). Positions are
a batch's own: query `i` and key `j` count from the batch's first query and key.

**Windows**: `window_size`, an int `w` (query `i` keeps its keys `j` with `|i - j| <= w`) or
a pair `(left, right)`, `None` being no bound (the keys `i + s - left <= j <= i + s + right`,
`s` the batch's keys minus its queries: aligned at the batch's last query and key);
`causal=True` is `(None, 0)`.

**`attn_mask`**, a mask of any pairs, as `torch.nn.functional.scaled_dot_product_attention`
has it: a bool tensor, True where the pair takes part, or a floating one that is 0 where
kept and -inf where masked. Other floating values would be a bias on the scores, which GDPA
does not take: `NotImplementedError`. Its forms:

| call | `attn_mask` |
|:--|:--|
| `gdpa_varlen_func`, no `attn_offset` | `[total_q, max_seqlen_k]`: row `i` is query row `i` of `q`, column `j` key `j` of the row's batch (with `broadcast_q`, the one batch of queries: every batch takes the same rows) |
| `gdpa_varlen_func`, `attn_offset` | jagged, as `q` and `k` are: the batches' `[len_q, len_k]` masks, row-major, one after another in a flat tensor; batch `b`'s starts at element `attn_offset[b]` (integers on the device; with `use_start_end_offsets`, (start, end) pairs laid out as `output_offset`'s) |
| `gdpa_func` | `[b, s_q, s_k]`, or `[s_q, s_k]` for every batch |
| `gdpa_varlen_func` | a `GdpaAttnMask` from `gdpa_attn_mask()` |

`len_k` is the batch's keys: under `ad_to_request_offset` the keys of the key batch it maps to.
The mask is packed for the kernel on the device at every call (the floating form's check of
its values reads one flag back); `gdpa_attn_mask()` takes the same arguments and packs once,
for several calls on the same batches. The packed records (the kernel's form, documented in
the example's README) say for each tile of 128 queries which tiles of 32 keys hold a kept
pair: the others are not computed.

**`context_lens`** (an int for every batch, or an int32 tensor of a length a batch on the
device, never read back), `context_causal=True`, `target_self=True`: the context / target
rule, with no mask tensor. The first `context_lens[b]` positions of batch `b` are its
context, the positions past the context its targets, queries and keys alike.

- A context query (`i < c`) keeps the context's keys (`j < c`); with `context_causal` only
  the keys up to its own position (`j <= i`).
- A target query (`i >= c`) keeps every key of the context and, with `target_self`, the key
  at its own position (`j == i`). No target sees another.

When the keys hold the context alone (`c` no smaller than the batch's keys) every query past
the context keeps every key. A query tile takes the context's key tiles and the few at its
targets' own positions, not the tiles between (the fused pre-norm call on few keys computes
the tiles between and masks the result).

```python
# torch's bool mask, a row a query row
o = gdpa_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, attn_mask=kept)            # [total_q, max_k]
# jagged: each batch's [len_q, len_k] block from attn_offset[b]
o = gdpa_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, attn_mask=flat, attn_offset=starts)
# 0 / -inf
o = gdpa_func(q, k, v, attn_mask=torch.zeros(s_q, s_k).masked_fill(~kept, float("-inf")))
# packed once
mask = gdpa_attn_mask(kept, cu_q, cu_k, max_q, max_k)
o = gdpa_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, attn_mask=mask)
# context / target, causal context, a target sees the context and itself
o = gdpa_varlen_func(x, x, x, cu, cu, max_len, max_len, context_lens=lens)
```

Masks are eager only (`gdpa_infer` and a scripted call take none).

## Tests

```bash
python -m pytest tests          # on a gfx1250 GPU
```
