# Generalized Dot-Product Attention (GDPA) forward

GDPA is attention with an elementwise activation in place of softmax:

```
S = scale * Q K^T
P = act(S)          (elementwise, no row max, no row sum)
O = P V             (no normalization)
```

`act` is `fast_gelu` by default, GELU with the tanh approximation:
`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. It is a run-time argument
(`gdpa_fwd_args::activation_id`, a `ck_tile::AttentionActivationId`): `raw`, `gelu`,
`gelu_approx`, `fast_gelu`, `leaky_relu`, `relu`, `fast_gelu_bf16`, `silu`, `fast_silu`,
`hardswish` or `relu_square`, and `head_activation_ptr` gives each query head its own. Every
kernel takes any of them through one routine: each is `out * w f(w)`, `w = in * x`, with `f`
one hardware instruction on a polynomial (a tanh for the GELUs and SiLU, a median of three
for hardswish, a maximum for the ReLUs), and the constants `in` and `out` go on the staged K
and V or on O rather than on every score. `gelu` takes its erf as the tanh of an odd
polynomial, which follows GELU to the precision of a 16-bit P. Since `act(0) = 0` for each, a key past a batch's
length contributes nothing. There is no LSE output.

The kernels are `FmhaFwdKernel` running the GDPA pipeline
`BlockFmhaPipelineQRKSVSTdmGdpa` (`include/ck_tile/ops/fmha`), the TDM pipeline of
`01_fmha`'s `qr_tdm_pingpong` with the activation in place of the online softmax. This example
has its own code generator, API and runner, separate from `01_fmha`'s.

## Scope

- gfx1250 (gfx125x targets only; on other targets the directory builds nothing);
- fp16 and bf16, head dim 128 for Q, K and V;
- a mask as FMHA's (`gdpa_fwd_args::mask_type`, `window_size_left`, `window_size_right`; the
  runner's `-mask`: causal, sliding windows from the top-left or the bottom-right; the key
  tiles out of a query tile's windows are not computed) and a scale past the activation
  (`out_scale`); no bias, dropout or LSE;
- Q encoding tables (`q_encoding_ptr`, up to five): a query row takes Q plus its bucket's
  row of each table (`q_encoding_bucket_ptr`, a bucket a row; a table has a row a bucket, or
  a bucket and head), added in fp32 and rounded once, as the tile's Q enters the QK gemm's
  registers (the pre-norm kernel: in LDS, ahead of the tile's layer norm);
- group mode: several batches on one set of keys (`kv_batch_ptr`), one batch of queries for
  every batch of keys (`broadcast_q`), the output's batches where `seqstart_o_ptr` says,
  (start, end) offsets (`seqstart_pairs`); a batch's queries past `max_seqlen_q` are left out;
- batch mode (equal lengths) and group mode (per-batch lengths, packed rows);
- MHA, and GQA/MQA (`nhead_q` a multiple of `nhead_k`);
- layout `[rows, nhead, 128]` with rows of a head `stride` elements apart. O has to suit the
  asynchronous O store: 16-byte aligned, strides multiples of 8 elements.

## Dispatch

`gdpa_fwd()` has two plain kernels per data type and mode (and the pre-norm kernel below):

- **K/V resident** (`BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy`, occupancy 1): one workgroup
  of three teams of four waves a CU, which stages a batch's K and V in LDS once and walks the
  batch's query tiles against them. It takes
  `max_seqlen_k <= 384` (what fits in LDS) when the grid, counting one workgroup per 12288
  (128 x 96) queries of a batch and head, fills the CUs at least twice over:
  `batch * nhead_q * ceil(max_seqlen_q / 12288) >= 2 * num_cus`.
- **stream** (`BlockFmhaPipelineQRKSVSTdmGdpaStreamPolicy`): every other call. A workgroup
  takes several 128-row query tiles of a batch and head, streaming the keys through LDS for
  each.

Batches on shared keys (`kv_batch_ptr` with `key_batches` fewer than the batches), K and V
resident: a workgroup takes a run of consecutive batches, and those in a row on the same keys
at once — their queries are one batch's, since a query row's result does not depend on the
other rows — so the keys are staged once for them and the workgroup's teams share their query
tiles. The run is a few times the batches a key batch has on average. Batches in a row merge
only without a mask, an O placement, (start, end) offsets or a broadcast Q; a third copy of
the resident kernel does this, so the other calls are not affected.

Every instance is compiled twice from the same code. One copy is for the default call: the
tanh GELU for every head, no mask, `out_scale` 1, no Q encoding table, the batches' rows as
they are, and with the fused norms three query heads. Its arguments are constants, so they take no registers from the
loops. The other copy takes every argument at run time and serves all other calls.
`gdpa_fwd()` launches the copy a call is for (`FmhaFwdKernel::IsDefaultCall`); the caller sets
its arguments and does not choose.

## Fused norms (the pre-norm kernel)

With `gdpa_fwd_traits::fused_prenorm` the kernel runs the pre-norm block around the attention,
each norm over a query row's every head (`nhead_q * 128` values):

```
Q' = LayerNorm(Q) * w_ln + b_ln
O  = RMSNorm(GDPA(Q', K, V) + Q') * w_rms [+ Q]
```

The weights, the bias and the eps of each norm are `gdpa_fwd_args` (`rms_norm_weight_ptr`,
`layernorm_weight_ptr`, `layernorm_bias_ptr`, `rms_norm_eps`, `layernorm_eps`; null pointers:
1 and 0). `prenorm_residual` adds Q past the RMS norm, in fp32: the block's residual,
`x + RMSNorm(GDPA(LayerNorm(x), K, V) + LayerNorm(x))`.

It is the resident workgroup with a head a team: every team runs the same query tiles on its
head, and between two tiles the teams exchange their heads' row sums through LDS. With fewer
heads than teams, a team without one runs the workgroup's first head once more and its sums
are left out of the norms.

More than three query heads (up to 48) take a workgroup per three heads, launched as a
cluster: past its teams' exchange each workgroup writes its rows' sums to
`gdpa_fwd_args::norm_scratch_ptr`, the cluster meets at its barrier, and every workgroup reads
the others'. The caller provides that scratch, `gdpa_fwd_norm_scratch_floats()` floats whose
contents do not matter (the runner and the Python module allocate it).

There are two instances per data type and mode
(`BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy<kQKept>`): `prenorm` stages up to 128 keys a
batch in LDS (`max_seqlen_k <= 128`); `prenorm_qkept` keeps a tile's Q in LDS until its O
takes it, for the block's residual (`prenorm_residual`: Q and O of one layout; Q is not read
from memory a second time) and for keys that stream.

Another combination of the norms has no kernel; `ck_tile_gdpa` then runs the attention's
kernel and the norms as PyTorch operators around it. The run-time arguments (the activation,
the mask, `out_scale`, the head count) are every instance's.

With Q encoding tables the block's `Q` is the encoded one: the layer norm and
`prenorm_residual` take Q plus its tables' rows.

Runner: `-prenorm=1`, `-norm_weights=1`, `-prenorm_residual=1`, `-norm_eps=`.

`max_seqlen_k` bounds the batches' keys, and is a dispatch hint as well: a caller that knows
its batches' key lengths are short passes them so the resident kernel can be chosen. The
pre-norm kernel on up to 128 keys keeps to the bound: keys past it are left out.

## Build

```bash
# in a build directory configured with GPU_TARGETS including gfx1250
ninja tile_example_gdpa_fwd        # the example (and the instances, tile_gdpa_fwd_instances)
```

`-DGDPA_FWD_INSTANCE_FILTER=<fnmatch pattern>` restricts the generated instances
(e.g. `*_bf16_group_*`; `|` between alternatives).

`script/smoke_test_fwd.sh`, run from the CK root or the build directory, checks the example
against its CPU reference over the stream kernel, the K/V-resident kernel and every fused-norm
combination; CI runs it on gfx1250 under `RUN_CK_TILE_GDPA_TESTS`.

## Usage

```
tile_example_gdpa_fwd [-option=value ...]
  -v       1        0: no validation, 1: CPU validation
  -mode    1        0: batch, 1: group
  -b       2        batch size
  -h       3        heads of q
  -h_k     -1       heads of k/v, -1 means h (GQA/MQA when different)
  -s       1024     queries of every batch, or (group mode) -s=s0,s1,... one a batch
  -s_k     -1       keys of every batch, -1 means s, or (group mode) -s_k=s0,s1,... one a batch
  -d       128      head dim of q, k and v
  -scale   1        scale of S = scale * Q K^T
  -act     fast_gelu
  -q_enc   0        Q encoding tables added to Q in the kernel (0 to 5)
  -kv_share 0       group mode, n > 0: every n batches in a row on one batch of keys
  -prec    bf16     fp16 / bf16
  -init    nf       uf: uniform floats, ui: uniform integers, nf: normal floats
  -seed    11939
  -warmup  5
  -repeat  20
  -kname   0        1: print the selected kernel
```

For example, 768 batches of 5252 queries and 256 keys (resident kernel):

```bash
./bin/tile_example_gdpa_fwd -prec=bf16 -mode=1 -b=768 -h=3 -s=5252 -s_k=256 -kname=1
```

The result line follows `tile_example_fmha_fwd`'s: the problem, the kernel's name (`-kname=1`),
the time, TFlops, GB/s and, with `-v=1`, `valid:y` when the relative L2 error of O against the
CPU reference (`P` rounded to the input type before `P V`, as the kernels do) is within 2e-3
(fp16) or 1e-2 (bf16). The exit code is non-zero on
`valid:n` and when no kernel takes the arguments (`not supported yet`).
