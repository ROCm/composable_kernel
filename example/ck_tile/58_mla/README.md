# MLA decode

Multi-head latent attention with absorbed weights, as DeepSeek-V2/V3 and Kimi K2 decode with it. Q is
projected to the 512 latent and 64 rope dims of the KV cache, which has one head for all query
heads, and the first 512 dims of a cache row are the V:

```
O[q][h] = softmax(sm_scale * Q[q][h] . KV[:, 0:576]) * KV[:, 0:512]
```

gfx1250 only. Q and the KV are both bf16 or both fp8 (e4m3), O is bf16, the LSE fp32.

## Build and run

```bash
mkdir build && cd build
../script/cmake-ck-dev.sh .. gfx1250 -G Ninja
ninja tile_example_mla_decode ck_tile_mla_tests
./bin/tile_example_mla_decode -b=8 -h=64 -s_k=8192
```

`-?` lists the options. `-s_k` takes a list to give every sequence its own length, `-v=1` (the
default) compares with the CPU reference. `script/dump_aiter_mla_decode.py` writes the inputs and
outputs of an aiter call to a directory, which `-data_dir` runs and compares.

## Interface

`mla_decode.hpp`. `mla_decode_args` takes the tensors that aiter's `mla_decode_fwd` gets, in the same
layout: `qo_indptr`, `kv_indptr`, `kv_indices` and `kv_last_page_lens` describe a paged KV cache.

* `data_type` is that of Q and the KV. In fp8 `q_scale` and `kv_scale` are what their elements have to be
  multiplied by, one number for each tensor.
* `sm_scale` is `mscale^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)` of the model's own heads. It
  does not follow from the 576 dims.
* `max_seqlen_k` lets the library choose how to cut the KV. Without it a batch of several sequences is
  taken for uneven.
* `workspace_ptr` needs at least `mla_decode_get_workspace_size` bytes, set to zero once ahead of the
  first launch. Launches of any shapes can then share it, one after the other, if it has the size of the
  one that needs most. Take the maximum over all shapes: a larger batch is cut into fewer splits and can
  need less than a smaller one, or nothing. The library cannot check the size.
* `mla_decode_unsupported_reason` tells whether a call can run: up to 128 heads, and up to 64 query
  tokens per sequence. Pages can have any size; those of a multiple of 16 tokens are faster.

## Compiler options

The kernels are built with `-mllvm -amdgpu-expert-scheduling-mode`. Otherwise every LDS read waits for the
WMMAs before it. In that mode the hardware does not check some register dependencies, and clang 23 leaves
out some of the waits this needs, which gives wrong results now and then. The kernels issue those waits
themselves (`wait_valu`, `wait_vmem_sources`), and the test `test_ck_tile_mla_expert_mode_waits` looks for
gaps in the assembly: run it after every change to a kernel and with every new compiler.

Compilers with llvm/llvm-project#250834 (clang 24) flush the LDS ahead of every transfer on their own. The
kernels do that themselves, and the flush of the compiler goes through LDS address 0, which transfers of
other waves write. `CMakeLists.txt` switches it off from clang 24 on, and whoever builds the kernels from the
headers has to do the same: `-Xclang -target-feature -Xclang -needs-lds-flush-for-async-lds-access`.

The kernels also need `-fgpu-flush-denormals-to-zero`. Without it `exp2` takes a second instruction, which
reads the result of the first ahead of the wait that the kernels issue, and the results can be wrong.

## How a call is cut

`mla_decode_get_plan` chooses, and `-tile` and `-num_splits` override it:

* **Rows per tile** (16, 32, 64 or 128): a row is a head of a query token. A tile reads the KV once for all
  its rows, so tall tiles suit long KV and launches that fill the device; low ones start faster and leave
  more CUs to the splits. The plan estimates both, by data type (`mla_decode_tile_costs`).
* **KV splits per sequence**: workgroups work on ranges of a sequence's KV and combine their partial
  results in the same launch (`MlaDecodeKernel`).
* **Balanced** (`-num_splits=-1`): for sequences of different lengths, each gets as many workgroups as
  its length is worth. The lengths are read on the device (`MlaDecodeBalancedKernel`).
