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

Every function also takes the fused norms (three query heads; see the example's README):

```python
# q' = layer_norm(q) * layernorm_weight + layernorm_bias                  (fused_layernorm)
# out = rms_norm(gdpa(q', k, v) + q') * rms_norm_weight + residual        (+ q': fused_q_residual_add)
out = gdpa_infer(q, k, v, ..., fused_rms_norm=True, fused_q_residual_add=True,
                 fused_layernorm=False, rms_norm_weight=None, layernorm_weight=None,
                 layernorm_bias=None, residual=None, rms_norm_eps=1e-5, layernorm_eps=1e-5)
```

Each norm is over a query row's `h * 128` values; the weights and the bias have that many,
`residual` out's size (passing `q` itself, or a view of it, as `residual` is the fastest:
the kernel then reads it once). A call no kernel serves (other head counts) raises
`NotImplementedError`.

`max_seqlen_k` also selects the kernel: up to 384 keys a batch on a grid that fills the GPU
twice over, the one that keeps a batch's K and V in LDS (see the example's README). The
functions work under `torch.compile` (custom op `ck_tile_gdpa::_gdpa_varlen_forward`).
Unlike `ck_tile_fmha`'s varlen forward, the call is not split into groups of heads to fit K
and V in the last-level cache: every call runs one kernel over all heads.

## Tests

```bash
python -m pytest tests          # on a gfx1250 GPU
```
