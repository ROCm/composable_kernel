#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run one of aiter's gfx1250 bf16 MLA decode kernels and dump the call for
tile_example_mla_decode -data_dir=<out>.

  flydsl: aiter.mla.mla_decode_fwd, page size 1, returns the LSE
  gluon:  aiter.ops.triton.attention.mla.mla_decode_fwd, page size 64, no LSE

The tensors are built on the CPU, so a torch without gfx1250 kernels works.
"""

import argparse
import os

os.environ.setdefault("AITER_MLA_DECODE_PS1_FLYDSL", "1")
import torch

HDIM_V, HDIM_ROPE = 512, 64
HDIM = HDIM_V + HDIM_ROPE


def i32(x):
    return torch.as_tensor(x).to(torch.int32)


def make_call(seqlens_q, seqlens_k, nhead, page_size, seed):
    g = torch.Generator().manual_seed(seed)
    pages = [-(-n // page_size) for n in seqlens_k]
    total = sum(pages)
    return {
        "q": torch.randn(sum(seqlens_q), nhead, HDIM, generator=g).to(torch.bfloat16),
        "kv": torch.randn(total, page_size, 1, HDIM, generator=g).to(torch.bfloat16),
        "qo_indptr": i32([0] + seqlens_q).cumsum(0).to(torch.int32),
        "kv_indptr": i32([0] + pages).cumsum(0).to(torch.int32),
        "kv_indices": i32(torch.randperm(total, generator=g)),
        "kv_last_page_lens": i32(
            [n - (p - 1) * page_size for n, p in zip(seqlens_k, pages)]
        ),
    }


def run_flydsl(c, seqlen_q, scale, causal):
    import aiter
    from aiter.mla import mla_decode_fwd

    d = {k: v.cuda() for k, v in c.items()}
    batch, nhead, dt = len(c["qo_indptr"]) - 1, c["q"].shape[1], torch.bfloat16
    info = aiter.get_mla_metadata_info_v1(
        batch, seqlen_q, nhead, dt, dt, is_sparse=False, fast_mode=True,
        num_kv_splits=16, intra_batch_mode=False,
    )  # fmt: skip
    meta, w_ptr, w_info, r_ptr, r_final, r_part = [
        torch.empty(s, dtype=t, device="cuda") for s, t in info
    ]
    aiter.get_mla_metadata_v1(
        d["qo_indptr"], d["kv_indptr"], d["kv_last_page_lens"], nhead, 1, causal,
        meta, w_info, w_ptr, r_ptr, r_final, r_part,
        page_size=1, kv_granularity=16, max_seqlen_qo=seqlen_q, uni_seqlen_qo=seqlen_q,
        fast_mode=True, max_split_per_batch=16, intra_batch_mode=False,
        is_cp_round_robin=False, dtype_q_nope=dt, dtype_kv_nope=dt,
    )  # fmt: skip
    o = torch.empty(c["q"].shape[0], nhead, HDIM_V, dtype=dt, device="cuda")
    _, lse = mla_decode_fwd(
        d["q"], d["kv"], o, d["qo_indptr"], d["kv_indptr"], d["kv_indices"],
        d["kv_last_page_lens"], seqlen_q, page_size=1, nhead_kv=1, sm_scale=scale,
        work_meta_data=meta, work_indptr=w_ptr, work_info_set=w_info, reduce_indptr=r_ptr,
        reduce_final_map=r_final, reduce_partial_map=r_part, causal=causal, return_lse=True,
    )  # fmt: skip
    return o, lse


def run_gluon(c, seqlens_k, scale):
    import aiter.ops.triton.attention.mla as m

    assert m.gluon_mla_decode_fwd_kernel is not None, "Gluon kernel did not import"
    batch, page = len(seqlens_k), c["kv"].shape[1]
    table = torch.zeros(batch, -(-max(seqlens_k) // page), dtype=torch.int32)
    for b in range(batch):
        ids = c["kv_indices"][c["kv_indptr"][b] : c["kv_indptr"][b + 1]]
        table[b, : len(ids)] = ids
    o = torch.empty(
        c["q"].shape[0], c["q"].shape[1], HDIM_V, dtype=torch.bfloat16, device="cuda"
    )
    m.mla_decode_fwd(
        c["q"].cuda(), c["kv"].cuda(), o, c["qo_indptr"].cuda(), i32(seqlens_k).cuda(),
        max(seqlens_k), table.cuda(), scale, HDIM_V, HDIM_ROPE, True, None, None,
    )  # fmt: skip
    return o, None


def write(path, t):
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    t.numpy().tofile(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("flydsl", "gluon"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nhead", type=int, default=64)
    ap.add_argument("--seqlen-q", type=int, default=1)
    ap.add_argument("--seqlens-k", type=int, nargs="+", default=[2048])
    ap.add_argument("--non-causal", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.backend == "gluon" and (a.seqlen_q != 1 or a.non_causal):
        ap.error("the Gluon kernel is driven with one causal query token only")

    page_size = 1 if a.backend == "flydsl" else 64
    scale = 192**-0.5
    c = make_call(
        [a.seqlen_q] * len(a.seqlens_k), a.seqlens_k, a.nhead, page_size, a.seed
    )
    if a.backend == "flydsl":
        o, lse = run_flydsl(c, a.seqlen_q, scale, not a.non_causal)
    else:
        o, lse = run_gluon(c, a.seqlens_k, scale)
    torch.cuda.synchronize()

    os.makedirs(a.out, exist_ok=True)
    for name, t in c.items():
        write(os.path.join(a.out, name + ".bin"), t)
    write(os.path.join(a.out, "o.bin"), o)
    if lse is not None:
        write(os.path.join(a.out, "lse.bin"), lse)
    meta = {
        "batch": len(a.seqlens_k),
        "total_q": c["q"].shape[0],
        "nhead": a.nhead,
        "page_size": page_size,
        "num_pages": c["kv"].shape[0],
        "num_kv_indices": len(c["kv_indices"]),
        "sm_scale": scale,
        "causal": int(not a.non_causal),
        "has_lse": int(lse is not None),
    }
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.writelines(f"{k} {v!r}\n" for k, v in meta.items())


if __name__ == "__main__":
    main()
