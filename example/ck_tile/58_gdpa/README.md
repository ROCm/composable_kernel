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
kernel takes any activation through one routine: each is `out * w f(w)`, `w = in * x`, with `f`
one hardware instruction on a polynomial (a tanh for the GELUs and SiLU, a median of three
for hardswish, a maximum for the ReLUs), and the constants `in` and `out` go on the staged K
and V or on O rather than on every score. `gelu` takes its erf as the tanh of an odd
polynomial, which follows GELU to the precision of a 16-bit P. Since `act(0) = 0` for each,
a key past a batch's length contributes nothing. There is no LSE output.

The kernels are `FmhaFwdKernel` running the GDPA pipeline
`BlockFmhaPipelineQRKSVSTdmGdpa` (`include/ck_tile/ops/fmha`), the TDM pipeline of
`01_fmha`'s `qr_tdm_pingpong` with the activation in place of the online softmax. This example
has its own code generator, API and runner, separate from `01_fmha`'s.

## Scope

- gfx1250 (gfx125x targets only; on other targets the directory builds nothing);
- fp16 and bf16, head dim 128 for Q, K and V;
- masks (see [Masks](#masks)): windows as FMHA's (causal, sliding windows), a context /
  target rule, and a bit mask of any (query, key) pairs; all three combine, a masked pair
  contributes nothing whatever the activation, and the key tiles a query tile keeps no key
  of are not computed;
- a scale past the activation (`out_scale`); no bias (an additive mask of other values than
  0 and -inf is one: not supported), dropout or LSE;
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
  batch's query tiles against the staged K and V. It takes
  `max_seqlen_k <= 384` (what fits in LDS) when the grid, counting one workgroup per 12288
  (128 x 96) queries of a batch and head, fills the CUs at least twice over:
  `batch * nhead_q * ceil(max_seqlen_q / 12288) >= 2 * num_cus`, on batches of 1536 queries or
  more (`max_seqlen_q >= 1536`), and on batches of up to 384 queries where sixteen batches or
  more take one key batch on average, rounded up (`batch > 15 * key_batches`, see below). The
  bounds are the `GFX125_GDPA_RESIDENT*` constants of `codegen/ops/gdpa_fwd.py`.
- **rotating** (`BlockFmhaPipelineQRKSVSTdmGdpaRotatingPolicy`): every other call. A workgroup
  takes several 128-row query tiles of a batch and head, rotating the keys through LDS for
  each.

Batches on shared keys (`kv_batch_ptr` with `key_batches` fewer than the batches), K and V resident:
a workgroup takes a run of consecutive batches, and the batches in a row on the same keys at once —
the queries of such batches form one batch, since a query row's result does not depend on the other
rows — so the keys are staged once and the workgroup's teams share the query tiles. The run is a few
times the batches a key batch has on average. Batches in a row merge only without a mask, an O
placement, (start, end) offsets or a broadcast Q; a third copy of the resident kernel does this, so
the other calls are not affected.

Every instance is compiled several times from the same code. One copy is for the default
call: the tanh GELU for every head, no mask of any kind, `out_scale` 1, no Q encoding table,
the batches' rows unmapped, and with the fused norms three query heads. Its arguments are
constants and take no registers from the loops. A second copy takes every argument at
run time and serves the other calls, masked calls included (see [Masks](#masks)): what a call
does not need on every trip is kept in LDS and read where it is needed, not held in
registers over the loops. `gdpa_fwd()` launches the copy a call is for (`FmhaFwdKernel::IsDefaultCall`); the
caller sets its arguments and does not choose.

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
head, and between two tiles the teams exchange the heads' row sums through LDS. With fewer
heads than teams, a team without one transfers and computes nothing: it only keeps the other
teams' barriers, and the norms are over the heads there are.

More than three query heads (up to 48) take a workgroup per three heads, launched as a
cluster: past its teams' exchange each workgroup writes its rows' sums to
`gdpa_fwd_args::norm_scratch_ptr`, the cluster meets at its barrier, and every workgroup reads
the others'. The caller provides that scratch, `gdpa_fwd_norm_scratch_floats()` floats whose
contents do not matter (the runner and the Python module allocate it).

There are two instances per data type and mode
(`BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy<kQKept>`): `prenorm` stages up to 128 keys a
batch in LDS (`65 <= max_seqlen_k <= 128` and `max_seqlen_q >= 1024`, the
`GFX125_GDPA_PRENORM_STAGED*` constants); `prenorm_qkept` keeps a tile's Q in LDS until its O
takes it, for the block's residual (`prenorm_residual`: Q and O of one layout; Q is not read
from memory a second time) and for the other calls, whose keys rotate.

Another combination of the norms has no kernel; `ck_tile_gdpa` then runs the attention's
kernel and the norms as PyTorch operators around it. The run-time arguments (the activation,
the mask, `out_scale`, the head count) are every instance's.

With Q encoding tables the block's `Q` is the encoded one: the layer norm and
`prenorm_residual` take Q plus its tables' rows.

Runner: `-prenorm=1`, `-norm_weights=1`, `-prenorm_residual=1`, `-norm_eps=`.

`max_seqlen_k` bounds the batches' keys, and is a dispatch hint as well: a caller that knows
its batches' key lengths are short passes the bound so the resident kernel can be chosen. The
pre-norm kernel on up to 128 keys keeps to the bound: keys past it are left out.

## Masks

Three masks, any one or all at once; a pair of a query and a key takes part when every
mask given keeps it. A masked pair contributes nothing: its P is 0 (not a score of -inf: the
activations are not a softmax). Positions are a batch's own: query `i` and key `j` count from
the batch's first query and key.

**Windows** (`mask_type`, `window_size_left`, `window_size_right`, FMHA's names): query `i`
keeps the keys `j` with `i + shift - left <= j <= i + shift + right`, a bound below 0 being
none; `shift` is 0 (`mask_type` 1, from the top-left) or the batch's keys minus its queries
(`mask_type` 2, from the bottom-right). Causal is `left` -1, `right` 0.

**Context / target** (`context_len_ptr`, a device array of a length a batch, or `context_len`
for every batch; `context_causal`, `target_self`): the first `c` positions of a batch are
its context, the positions past the context its targets, queries and keys alike.

- A context query (`i < c`) keeps the context's keys (`j < c`); with `context_causal` only
  the keys up to its own position (`j <= i`).
- A target query (`i >= c`) keeps every key of the context and, with `target_self`, the key
  at its own position (`j == i`). No target sees another.

When the keys hold the context alone (`c` no smaller than the batch's keys: cross attention)
every query past the context keeps every key.

**Pairs** (`attn_mask_ptr`, `attn_mask_seqstart_ptr`, `attn_mask_ktiles`): a bit a (query,
key) pair, packed for the kernels. It is a record a query tile (128 queries of a batch,
counted from the batch's first), the batch's records one after another:

- word 0 names the key tiles (32 keys) in which any query of the tile keeps a key, `[lo, hi)`
  (`lo` in bits 0..14, `hi` in bits 15..29), and says in bit 30 whether every pair of the named
  key tiles is kept;
- then the pairs' bits, 16 words a group of 16 queries and key tile, as the kernels' score
  registers hold a tile's scores (a register has, over a wave's lanes, 16 queries by two keys
  8 apart): bit `r + 16 e` of word `1 + (g * attn_mask_ktiles + t) * 16 + 8 h + i` is the
  pair of the tile's query `16 g + r` and the batch's key `32 t + 16 h + 8 e + i`
  (`r < 16`; `h, e < 2`; `i < 8`).

`attn_mask_seqstart_ptr` gives each batch's first record (batches may share records; batch
mode without it: the batches' records one after another). A record holds `attn_mask_ktiles`
key tiles, the longest batch's at least. `gdpa_fwd_attn_mask_pack()` builds the records on
the host from a predicate. Word 0 is the caller's summary of the tile: a mask whose word 0
names every key tile and sets no bit 30 is as valid, and then every key tile is loaded and
every pair tested.

**Key tiles skipped.** A query tile (128 queries) takes only the key tiles (32 keys) in which
one of its queries keeps a key; the others are not computed, in every kernel, and a kernel whose key
tiles rotate issues no transfer for the skipped tiles. The windows give a range of key tiles, the
bit mask's word 0 another, and the tile takes the intersection. A context gives the tiles of the
context's keys (under `context_causal`, for a tile within the context, the keys up to its last row)
and, for target rows with `target_self`, the few tiles at the targets' own positions as a second
range: the tiles between the context and the targets' own are not visited (the pre-norm kernel with
its key tiles staged takes one range, the tiles between included, and masks the tiles between).
Within a tile taken, a key tile whose every pair is kept is not tested (the bit mask: bit 30).

A window, a context and a bit mask are arguments of the kernels' run-time copy. For each
query tile it takes, once, the run of key tiles no mask touches a pair of; a trip on such a key tile
does what a call without a mask does, and any other trip masks its scores. With a bit
mask or a context, batches on shared keys (`kv_batch_ptr`) are taken a workgroup a batch,
not as runs of batches (`key_batches`).

Runner: `-mask` takes a window (`t`, `b`, `t:l,r`, `b:l,r`, `xt:w`, `xb:w`), the context /
target rule (`c:<len>[,causal][,self]`; group mode varies the batches' lengths a little) or
both (`t:20,5+c:300,self`); `-attn_mask=<density>[,random|block|holes][,loose]` adds a bit
mask of that share of pairs kept (random pairs; a run of key tiles kept whole a query tile;
whole key tiles kept at random; `loose`: records that name every key tile).
`-context_bits=1` gives the context / target rule as the bit mask of its pairs instead.

```bash
# causal
./bin/tile_example_gdpa_fwd -mode=1 -b=8 -s=1000 -s_k=1000 -mask=t
# 700 context positions, causal within the context; every target sees the context and itself
./bin/tile_example_gdpa_fwd -mode=1 -b=8 -s=1000 -s_k=1000 -mask=c:700,causal,self
# half of the pairs, at random; with a window
./bin/tile_example_gdpa_fwd -mode=1 -b=8 -s=1000 -s_k=1000 -attn_mask=0.5
./bin/tile_example_gdpa_fwd -mode=1 -b=8 -s=1000 -s_k=1000 -attn_mask=0.5,block -mask=t:300,20
```

## Build

```bash
# in a build directory configured with GPU_TARGETS including gfx1250
ninja tile_example_gdpa_fwd        # the example (and the instances, tile_gdpa_fwd_instances)
```

`-DGDPA_FWD_INSTANCE_FILTER=<fnmatch pattern>` restricts the generated instances
(e.g. `*_bf16_group_*`; `|` between alternatives).

`script/smoke_test_fwd.sh`, run from the CK root or the build directory, checks the example
against its CPU reference over the rotating kernel, the K/V-resident kernel and every fused-norm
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
  -act     fast_gelu  P = act(S): fast_gelu, raw, gelu, gelu_approx, leaky_relu, relu,
                    fast_gelu_bf16, silu, fast_silu, hardswish, relu_square
  -act_heads        an activation a query head: -act_heads=relu,silu,...
  -out_scale 1      P = act(S) * out_scale
  -mask    0        0: none; t / b: causal; t:l,r / b:l,r: windows; xt:w / xb:w: xformer style;
                    c:len[,causal][,self]: context / target; "<window>+c:...": both
  -prenorm 0        1: the pre-norm block in the kernel (see Fused norms)
  -norm_weights 0   1: the norms take weights (the layer norm a bias too)
  -prenorm_residual 0  1: O = Q + RMSNorm(...), the pre-norm block's residual
  -norm_eps 1e-5    eps of the norms
  -q_enc   0        Q encoding tables added to Q in the kernel (0 to 5)
  -kv_share 0       group mode, batches on shared keys: n > 0, every n batches in a row take
                    one batch of keys; n < 0, batch b takes key batch b modulo ceil(b / |n|)
  -attn_mask        a bit mask of (query, key) pairs: <density>[,random|block|holes][,loose]
  -context_bits 0   1: the context / target mask (-mask=c:...) given as the bit mask of its pairs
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
