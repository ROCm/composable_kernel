# Generalized Dot-Product Attention (GDPA) forward

GDPA is attention with an elementwise activation in place of softmax:

```
S = scale * Q K^T
P = act(S)          (elementwise, no row max, no row sum)
O = P V             (no normalization)
```

`act` is `fast_gelu`, GELU with the tanh approximation:
`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Since `act(0) = 0`, a key past a batch's
length contributes nothing. There is no LSE output.

The kernels are `FmhaFwdKernel` running the GDPA pipeline
`BlockFmhaPipelineQRKSVSTdmGdpaQLoop` (`include/ck_tile/ops/fmha`), the TDM pipeline of
`01_fmha`'s `qr_tdm_pingpong` with the activation in place of the online softmax. This example
has its own code generator, API and runner, separate from `01_fmha`'s.

## Scope

- gfx1250 (gfx125x targets only; on other targets the directory builds nothing);
- fp16 and bf16, head dim 128 for Q, K and V;
- `fast_gelu` only; no mask, bias, dropout or LSE;
- batch mode (equal lengths) and group mode (per-batch lengths, packed rows);
- MHA, and GQA/MQA (`nhead_q` a multiple of `nhead_k`);
- layout `[rows, nhead, 128]` with rows of a head `stride` elements apart. O has to suit the
  asynchronous O store: 16-byte aligned, strides multiples of 8 elements.

## Dispatch

`gdpa_fwd()` has two plain kernels per data type and mode (and the mega kernel below):

- **K/V resident** (`BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy`, occupancy 1): one workgroup
  of three teams of four waves a CU, which stages a batch's K and V in LDS once and walks the
  batch's query tiles against them. It takes
  `max_seqlen_k <= 384` (what fits in LDS) when the grid, counting one workgroup per 12288
  (128 x 96) queries of a batch and head, fills the CUs at least twice over:
  `batch * nhead_q * ceil(max_seqlen_q / 12288) >= 2 * num_cus`.
- **q-loop** (`BlockFmhaPipelineQRKSVSTdmGdpaQLoopPolicy`): every other call. A workgroup
  takes several 128-row query tiles of a batch and head, streaming the keys through LDS for
  each.

## Fused norms (the mega kernel)

With `gdpa_fwd_traits::fused_rms_norm` the kernel also normalizes its output, each query row
over all its heads (`nhead_q * 128` values):

```
Q' = LayerNorm(Q) * w_ln + b_ln                        (fused_layernorm; else Q' = Q)
O  = RMSNorm(GDPA(Q', K, V) + Q') * w_rms + residual   (the + Q' with fused_q_residual_add)
```

The weights, the bias, the residual (a tensor of O's layout, added to the rounded RMS norm)
and the eps of each norm are `gdpa_fwd_args` (`rms_norm_weight_ptr`, `layernorm_weight_ptr`,
`layernorm_bias_ptr`, `norm_residual_ptr`, `rms_norm_eps`, `layernorm_eps`; null pointers: 1,
0 and no residual). The Q residual and the layer norm come with the RMS norm only.

It is the resident workgroup with a head a team
(`BlockFmhaPipelineQRKSVSTdmGdpaMegaPolicy`), so it takes `nhead_q == 3` only: every team
runs the same query tiles on its head, and between two tiles the teams exchange their heads'
row sums through LDS. Per data type and mode there is an instance for each combination of
the Q residual, the layer norm, the norms' arguments (weights, bias or residual given: their
code costs registers, so the plain instances leave it out) and how the keys reach a team: up
to 128 keys a batch (`max_seqlen_k <= 128`) stay staged in LDS, more stream through it.

A residual that is Q itself (`norm_residual_ptr == q_ptr`, Q and O of one layout: the
pre-norm block `x + RMSNorm(GDPA(LayerNorm(x), K, V) + LayerNorm(x))`) has instances of its
own (`_resq`): a team keeps a tile's Q in LDS until its O takes it, so the residual is not
read from memory a second time. They serve any number of keys, and the calls with weights and
no residual whose keys stream (their layer norm runs in registers).

Runner: `-rms_norm=1`, `-q_residual=1`, `-layernorm=1`, `-norm_weights=1`,
`-norm_residual=1` (a tensor of its own) or `2` (Q), `-norm_eps=`.

`max_seqlen_k` bounds the batches' keys, and is a dispatch hint as well: a caller that knows
its batches' key lengths are short passes them so the resident kernel can be chosen. The
fused norms on up to 128 keys keep to the bound: keys past it are left out.

## Build

```bash
# in a build directory configured with GPU_TARGETS including gfx1250
ninja tile_example_gdpa_fwd        # the example (and the instances, tile_gdpa_fwd_instances)
```

`-DGDPA_FWD_INSTANCE_FILTER=<fnmatch pattern>` restricts the generated instances
(e.g. `*_bf16_group_*`; `|` between alternatives).

`script/smoke_test_fwd.sh`, run from the CK root or the build directory, checks the example
against its CPU reference over the q-loop, the K/V-resident kernel and every fused-norm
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
