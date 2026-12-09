# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_infer, gdpa_varlen_func
from reference import ACTIVATIONS, gdpa_ref, masked_ref
from utils import is_gfx125, offsets, rel_l2, tolerance, jagged

pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


# GDPA has d128 kernels only (other head dims have no kernel)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "q_lens, k_lens",
    [
        ([5, 0, 70, 33], [256, 256, 256, 256]),  # short queries
        ([600, 517, 640], [256, 200, 300]),  # several query tiles per workgroup, partial key tiles
        ([1030, 2047, 129], [64, 33, 512]),  # one key tile, a partial one
        ([300, 129, 260], [1024, 2000, 0]),  # many keys, an empty key set
    ],
)
def test_gdpa_varlen(q_lens, k_lens, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    # rows of a batch with no keys are 0
    for i, lk in enumerate(k_lens):
        if lk == 0:
            start = sum(q_lens[:i])
            assert out[start : start + q_lens[i]].abs().max().item() == 0
    # gdpa_infer's group mode runs the same kernel
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale), out)


# gfx1250 has a second GDPA kernel, with K and V resident in LDS (one workgroup a WGP), which
# dispatch takes when the batches hold up to 384 keys (max_seqlen_k) and the grid fills the GPU
# twice over: enough (batch, head) pairs for it, ragged query lengths. max_seqlen_k is a hint to
# it: a batch longer than it says is staged a chunk of 384 keys at a time.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "k_len, hint",
    [
        (256, 256),  # the resident kernel's keys
        (384, 384),  # the LDS full
        (100, 100),  # a partial key tile
        (1000, 384),  # longer than the hint: three chunks
    ],
)
def test_gdpa_varlen_resident(k_len, hint, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = -(-2 * cus // nheads) + 3
    q_lens = torch.randint(1, 400, (b,)).tolist()
    q_lens[1] = 128 * 96 + 5  # past the workgroup's 96 query tiles
    k_lens = [k_len] * b
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), hint, scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), hint, scale=scale), out)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", [a for a in ACTIVATIONS if a != "fast_gelu"])
def test_gdpa_activations(activation, dtype):
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [200, 64, 129]
    q, k, v = jagged(q_lens, k_lens, 4, 2, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, 200, scale=1 / 16, activation=activation)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, (activation,))
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(
        gdpa_infer(q, k, v, qo, ko, 300, 200, scale=1 / 16, activation=activation), out
    )


def test_gdpa_ensemble_activation_list():
    # the first heads take the list's activations (ids or names), the others `activation`
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 129]
    q, k, v = jagged(q_lens, k_lens, 4, 4, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 200, scale=1 / 16, ensemble_activation_list=[5, "silu", 1]
    )
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, ("relu", "silu", "gelu", "fast_gelu"))
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("keys", [100, 300])
def test_gdpa_plain_call_and_listed_default_agree(fused, keys):
    # a list of the default activation takes the kernel of the calls with run-time arguments:
    # the same values as the plain call's kernel, to the activation's rounding
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [keys, 64, keys - 1]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    norms = dict(fused_rms_norm=fused, fused_q_residual_add=fused, fused_layernorm=fused)
    plain = gdpa_varlen_func(q, k, v, qo, ko, 300, keys, scale=1 / 16, **norms)
    listed = gdpa_varlen_func(
        q, k, v, qo, ko, 300, keys, scale=1 / 16, ensemble_activation_list=["fast_gelu"] * 3, **norms
    )
    assert rel_l2(listed, plain) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("per_head", [False, True])
def test_gdpa_q_encoding_tables(per_head):
    # each table adds its row of a query's bucket to the query, ahead of the attention
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [200, 64, 129]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    n = q.shape[0]
    shape = (7, 3, 128) if per_head else (7, 128)
    ts = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    pos = torch.randn((5,) + shape[1:], device="cuda", dtype=torch.bfloat16)
    ts_b = torch.randint(0, 7, (n,), device="cuda", dtype=torch.int32)
    pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 200, scale=1 / 16,
        ts_encoding_params=ts, ts_encoding_bucket_values=ts_b,
        pos_emb_params=pos, pos_emb_bucket_values=pos_b,
    )
    add = ts[ts_b.long()].float().view(n, -1, 128) + pos[pos_b.long()].float().view(n, -1, 128)
    q_enc = (q.float() + add).to(q.dtype)
    # (the kernel adds them: the values of the same kernel on the encoded q, the one of the
    # calls with run-time arguments)
    listed = dict(ensemble_activation_list=["fast_gelu"] * 3)
    assert torch.equal(
        out, gdpa_varlen_func(q_enc, k, v, qo, ko, 300, 200, scale=1 / 16, **listed)
    )
    assert rel_l2(out, gdpa_ref(q_enc, k, v, q_lens, k_lens, 1 / 16)) < tolerance(q.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "options",
    [
        dict(causal=True),
        dict(activation="relu", out_scale=0.5),
        dict(window_size=(40, 3), activation="silu"),
    ],
)
def test_gdpa_q_encoding_tables_with_run_time_arguments(options, dtype):
    # the tables with a mask, another activation and a scale past it; int64 buckets and every
    # table (one a head every other)
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [200, 64, 129]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    n = q.shape[0]
    names = ("ts_encoding", "ts_event_request_even", "ts_event_request_log",
             "ts_adjacent_event_log", "pos_emb")
    tables, add = {}, 0
    for i, name in enumerate(names):
        shape = (4 + i, 3, 128) if i % 2 else (4 + i, 128)
        params = 0.25 * torch.randn(shape, device="cuda", dtype=dtype)
        buckets = torch.randint(0, 4 + i, (n,), device="cuda")
        tables[name + "_params"], tables[name + "_bucket_values"] = params, buckets
        add = add + params[buckets].float().view(n, -1, 128)
    q_enc = (q.float() + add).to(q.dtype)
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, 200, scale=1 / 16, **options, **tables)
    assert torch.equal(out, gdpa_varlen_func(q_enc, k, v, qo, ko, 300, 200, scale=1 / 16, **options))


@pytest.mark.parametrize("heads", [3, 6])
@pytest.mark.parametrize("keys", [100, 300])
@pytest.mark.parametrize("residual", [False, True])
def test_gdpa_q_encoding_tables_under_the_fused_norms(residual, keys, heads):
    # the fused norms' kernel adds the tables ahead of the layer norm: the block runs on the
    # encoded q, its residual too (six heads: a cluster of two workgroups)
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [keys, 64]
    q, k, v = jagged(q_lens, k_lens, heads, heads, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    n = q.shape[0]
    pos = 0.25 * torch.randn((5, 128), device="cuda", dtype=torch.bfloat16)
    ts = 0.25 * torch.randn((7, heads, 128), device="cuda", dtype=torch.bfloat16)
    pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
    ts_b = torch.randint(0, 7, (n,), device="cuda", dtype=torch.int32)
    add = pos[pos_b.long()].float().view(n, 1, 128) + ts[ts_b.long()].float()
    q_enc = (q.float() + add).to(q.dtype)
    norms = dict(fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True)
    # (the reference: the same kernel, the one of the calls with run-time arguments)
    listed = dict(ensemble_activation_list=["fast_gelu"] * heads)
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, keys, scale=1 / 16, residual=q if residual else None,
        pos_emb_params=pos, pos_emb_bucket_values=pos_b,
        ts_encoding_params=ts, ts_encoding_bucket_values=ts_b, **norms,
    )
    ref = gdpa_varlen_func(
        q_enc, k, v, qo, ko, 300, keys, scale=1 / 16,
        residual=q_enc if residual else None, **norms, **listed,
    )
    assert torch.equal(out, ref)


def test_gdpa_q_encoding_tables_with_the_norms_around_the_kernel():
    # a combination of the norms no kernel fuses: PyTorch adds the tables ahead of the layer norm
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [100, 64]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    n = q.shape[0]
    pos = torch.randn((5, 128), device="cuda", dtype=torch.bfloat16)
    pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
    q_enc = (q.float() + pos[pos_b.long()].float().view(n, 1, 128)).to(q.dtype)
    norms = dict(fused_rms_norm=True, fused_layernorm=True)
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 100, scale=1 / 16,
        pos_emb_params=pos, pos_emb_bucket_values=pos_b, **norms,
    )
    assert torch.equal(out, gdpa_varlen_func(q_enc, k, v, qo, ko, 300, 100, scale=1 / 16, **norms))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", ["fast_gelu", "relu", "silu"])
def test_gdpa_out_scale(activation, dtype):
    # a scale past the activation; also where the keys stay resident and under the fused norms
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 100]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    args = (q, k, v, qo, ko, 300, 200)
    out = gdpa_varlen_func(*args, scale=1 / 16, activation=activation, out_scale=0.25)
    ref = 0.25 * gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, (activation,))
    assert rel_l2(out, ref) < tolerance(dtype)
    out = gdpa_varlen_func(
        *args, scale=1 / 16, activation=activation, out_scale=0.25,
        fused_rms_norm=True, fused_q_residual_add=True,
    )
    n, c = q.shape[0], 3 * 128
    x = ref.view(n, c) + q.view(n, c).float()
    norm = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, norm) < tolerance(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window", [0, 5, 200])
@pytest.mark.parametrize("k_len", [100, 700])
def test_gdpa_window_size(k_len, window, dtype):
    # query i takes the keys j with |i - j| <= window; the K/V-resident kernel too (many
    # batches of up to 384 keys)
    torch.random.manual_seed(0)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = -(-2 * cus // 3) + 3 if k_len <= 384 else 3
    q_lens, k_lens = [300] * (b - 1) + [129], [k_len] * b
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, k_len, scale=1 / 16, window_size=window)
    ref = torch.zeros(q.shape, dtype=torch.float32, device="cuda")
    qs = ks = 0
    for lq, lk in zip(q_lens, k_lens):
        qb = q[qs : qs + lq].float().transpose(0, 1)
        kb, vb = (x[ks : ks + lk].float().transpose(0, 1) for x in (k, v))
        s = qb @ kb.transpose(-1, -2) / 16
        i, j = torch.arange(lq, device="cuda")[:, None], torch.arange(lk, device="cuda")[None]
        p = F.gelu(s.masked_fill((i - j).abs() > window, 0), approximate="tanh")
        ref[qs : qs + lq] = (p.to(dtype).float() @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    assert rel_l2(out, ref) < tolerance(dtype)


@pytest.mark.parametrize(
    "window, causal",
    [((None, 0), False), (None, True), ((40, None), False), ((30, 10), True), ((5, 70), False)],
)
@pytest.mark.parametrize("fused", [False, True])
def test_gdpa_causal_and_windows(window, causal, fused):
    # (left, right) windows aligned at a batch's last query and key, causal among them; under
    # the fused norms too
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 129, 40], [300, 200, 100]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 300, scale=1 / 16, window_size=window, causal=causal,
        fused_rms_norm=fused, fused_q_residual_add=fused,
    )
    left, right = window if window is not None else (None, 0)
    right = 0 if causal else right

    def allowed(i, j, lq, lk):
        d = j - (i + lk - lq)
        ok = torch.ones_like(d, dtype=torch.bool)
        if left is not None:
            ok &= d >= -left
        if right is not None:
            ok &= d <= right
        return ok

    ref = masked_ref(q, k, v, q_lens, k_lens, 1 / 16, allowed)
    if fused:
        n, c = q.shape[0], 3 * 128
        x = ref.view(n, c) + q.view(n, c).float()
        ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_qkv_and_kv():
    # k (and v) None: q's (k's) last dim holds them one after another
    torch.random.manual_seed(0)
    lens = [200, 130]
    q, k, v = jagged(lens, lens, 2, 2, torch.bfloat16)
    o = offsets(lens, "cuda")
    ref = gdpa_varlen_func(q, k, v, o, o, 200, 200, scale=1 / 16)
    qkv = torch.cat([q, k, v], dim=-1)
    assert torch.equal(gdpa_varlen_func(qkv, None, None, o, o, 200, 200, scale=1 / 16), ref)
    kv = torch.cat([k, v], dim=-1)
    assert torch.equal(gdpa_varlen_func(q, kv, None, o, o, 200, 200, scale=1 / 16), ref)


def test_gdpa_batches_share_keys():
    # ad_to_request_offset: several query batches on one batch of keys
    torch.random.manual_seed(0)
    q_lens, kb_lens, to_kb = [200, 1, 130, 64], [100, 257], [1, 0, 0, 1]
    q, k, v = jagged(q_lens, kb_lens, 4, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(kb_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 200, 257, scale=1 / 16,
        ad_to_request_offset=torch.tensor(to_kb, dtype=torch.int32, device="cuda"),
    )
    kos = [0] + torch.tensor(kb_lens).cumsum(0).tolist()
    k2 = torch.cat([k[kos[b] : kos[b + 1]] for b in to_kb])
    v2 = torch.cat([v[kos[b] : kos[b + 1]] for b in to_kb])
    ref = gdpa_ref(q, k2, v2, q_lens, [kb_lens[b] for b in to_kb], 1 / 16)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("max_seqlen_q", [48, 30])
def test_gdpa_batches_in_a_row_on_the_same_keys(max_seqlen_q):
    # many batches, a few in a row on each batch of keys (a grid the kernel with K and V
    # resident takes): those batches' queries are taken at once, with the result of each
    # batch on its keys alone; a batch longer than max_seqlen_q keeps its cut
    torch.random.manual_seed(0)
    runs = [5, 1, 16, 3, 9, 2, 20, 7] * 12
    to_kb = [kb for kb, n in enumerate(runs) for _ in range(n)]
    q_lens = [(7 * b) % 48 + (b % 3 == 0) for b in range(len(to_kb))]
    kb_lens = [40 + (5 * kb) % 60 for kb in range(len(runs))]
    q, k, v = jagged(q_lens, kb_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(kb_lens, "cuda")
    ints = lambda x: torch.tensor(x, dtype=torch.int32, device="cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, max_seqlen_q, 100, scale=1 / 16, ad_to_request_offset=ints(to_kb)
    )
    kos = [0] + torch.tensor(kb_lens).cumsum(0).tolist()
    k2 = torch.cat([k[kos[b] : kos[b + 1]] for b in to_kb])
    v2 = torch.cat([v[kos[b] : kos[b + 1]] for b in to_kb])
    ref = gdpa_ref(q, k2, v2, q_lens, [kb_lens[b] for b in to_kb], 1 / 16)
    qos = [0] + torch.tensor(q_lens).cumsum(0).tolist()
    kept = torch.cat(
        [torch.arange(qos[b], qos[b] + min(q_lens[b], max_seqlen_q)) for b in range(len(q_lens))]
    ).cuda()
    assert rel_l2(out[kept], ref[kept]) < tolerance(torch.bfloat16)
    # (the same batches one at a time: the keys of each given as its own batch)
    one = gdpa_varlen_func(
        q, k2, v2, qo, offsets([kb_lens[b] for b in to_kb], "cuda"), max_seqlen_q, 100,
        scale=1 / 16,
    )
    assert rel_l2(out[kept], one[kept]) < tolerance(torch.bfloat16)


def test_gdpa_broadcast_q_and_output_offset():
    # one batch of queries against every batch of keys; the output's batches where
    # output_offset says
    torch.random.manual_seed(0)
    lq, k_lens = 150, [100, 257, 64]
    q, k, v = jagged([lq], k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets([lq], "cuda"), offsets(k_lens, "cuda")
    ref = gdpa_ref(q.repeat(3, 1, 1), k, v, [lq] * 3, k_lens, 1 / 16)
    out = gdpa_varlen_func(q, k, v, qo, ko, lq, 257, scale=1 / 16, broadcast_q=True)
    assert out.shape == (3 * lq, 2, 128) and rel_l2(out, ref) < tolerance(torch.bfloat16)
    order = [2, 0, 1]
    out = gdpa_varlen_func(
        q, k, v, qo, ko, lq, 257, scale=1 / 16, broadcast_q=True,
        output_offset=torch.tensor([o * lq for o in order], dtype=torch.int32, device="cuda"),
    )
    moved = torch.cat([ref[order.index(i) * lq : (order.index(i) + 1) * lq] for i in range(3)])
    assert rel_l2(out, moved) < tolerance(torch.bfloat16)


def test_gdpa_start_end_offsets():
    # (start, end) pairs: batches of keys that overlap
    torch.random.manual_seed(0)
    q_lens = [200, 130]
    q, k, v = jagged(q_lens, [300], 2, 2, torch.bfloat16)
    q_pairs = torch.tensor([0, 200, 200, 330], dtype=torch.int32, device="cuda")
    k_pairs = torch.tensor([0, 200, 100, 300], dtype=torch.int32, device="cuda")
    out = gdpa_varlen_func(
        q, k, v, q_pairs, k_pairs, 200, 200, scale=1 / 16,
        use_start_end_offsets=True, total_num_objects=330,
    )
    k2, v2 = torch.cat([k[0:200], k[100:300]]), torch.cat([v[0:200], v[100:300]])
    ref = gdpa_ref(q, k2, v2, q_lens, [200, 200], 1 / 16)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("norms", [False, True])
def test_gdpa_q_encoding_tables_with_batch_maps(norms):
    # the tables' buckets are the query rows' as q has them, whichever rows a batch takes:
    # batches sharing keys, one batch of queries for every batch of keys, (start, end) pairs
    torch.random.manual_seed(0)
    fused = dict(fused_rms_norm=norms, fused_q_residual_add=norms, fused_layernorm=norms)

    def tables_of(q):
        n = q.shape[0]
        pos = 0.25 * torch.randn((5, 128), device="cuda", dtype=q.dtype)
        ts = 0.25 * torch.randn((7, q.shape[1], 128), device="cuda", dtype=q.dtype)
        pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
        ts_b = torch.randint(0, 7, (n,), device="cuda", dtype=torch.int32)
        add = pos[pos_b.long()].float().view(n, 1, 128) + ts[ts_b.long()].float()
        kwargs = dict(
            pos_emb_params=pos, pos_emb_bucket_values=pos_b,
            ts_encoding_params=ts, ts_encoding_bucket_values=ts_b,
        )
        return kwargs, (q.float() + add).to(q.dtype)

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    q_lens, kb_lens = [200, 1, 130, 64], [100, 257]
    q, k, v = jagged(q_lens, kb_lens, 3, 3, torch.bfloat16)
    tables, q_enc = tables_of(q)
    args = (k, v, offsets(q_lens, "cuda"), offsets(kb_lens, "cuda"), 200, 257)
    maps = dict(scale=1 / 16, ad_to_request_offset=ints([1, 0, 0, 1]), **fused)
    assert torch.equal(
        gdpa_varlen_func(q, *args, **maps, **tables), gdpa_varlen_func(q_enc, *args, **maps)
    )

    lq, k_lens = 150, [100, 257, 64]
    q, k, v = jagged([lq], k_lens, 3, 3, torch.bfloat16)
    tables, q_enc = tables_of(q)
    args = (k, v, offsets([lq], "cuda"), offsets(k_lens, "cuda"), lq, 257)
    maps = dict(
        scale=1 / 16, broadcast_q=True, output_offset=ints([2 * lq, 0, lq]), **fused
    )
    assert torch.equal(
        gdpa_varlen_func(q, *args, **maps, **tables), gdpa_varlen_func(q_enc, *args, **maps)
    )

    q, k, v = jagged([200, 130], [300], 3, 3, torch.bfloat16)
    tables, q_enc = tables_of(q)
    args = (k, v, ints([0, 200, 200, 330]), ints([0, 200, 100, 300]), 200, 200)
    maps = dict(scale=1 / 16, use_start_end_offsets=True, total_num_objects=330, **fused)
    assert torch.equal(
        gdpa_varlen_func(q, *args, **maps, **tables), gdpa_varlen_func(q_enc, *args, **maps)
    )


def test_gdpa_queries_past_max_seqlen_q_are_left_out():
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 100], [64, 64]
    q, k, v = jagged(q_lens, k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = torch.full_like(q, 7)
    gdpa_infer(q, k, v, qo, ko, 200, 64, scale=1 / 16, out=out)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16)
    assert rel_l2(out[:200], ref[:200]) < tolerance(torch.bfloat16)
    assert rel_l2(out[300:], ref[300:]) < tolerance(torch.bfloat16)
    assert (out[200:300] == 7).all()


def test_gdpa_bottom_right_window_under_max_seqlen_q():
    # the windows are aligned at a batch's last query and key, whichever of its queries
    # max_seqlen_q leaves out: the queries kept take the keys they take in the whole batch
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 100], [300, 300]
    q, k, v = jagged(q_lens, k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    ref = masked_ref(
        q, k, v, q_lens, k_lens, 1 / 16, lambda i, j, lq, lk: j - (i + lk - lq) <= 0
    )
    whole = gdpa_varlen_func(q, k, v, qo, ko, 300, 300, scale=1 / 16, causal=True)
    assert rel_l2(whole, ref) < tolerance(torch.bfloat16)
    cut = gdpa_varlen_func(q, k, v, qo, ko, 200, 300, scale=1 / 16, causal=True)
    assert rel_l2(cut[:200], ref[:200]) < tolerance(torch.bfloat16)
    assert rel_l2(cut[300:], ref[300:]) < tolerance(torch.bfloat16)


def test_gdpa_broadcast_q_with_shared_keys():
    # broadcast_q: a batch a batch of keys (cu_seqlens_k's), each on the key batch
    # ad_to_request_offset gives it
    torch.random.manual_seed(0)
    lq, kb_lens, to_kb = 150, [100, 257], [1, 0]
    q, k, v = jagged([lq], kb_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets([lq], "cuda"), offsets(kb_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, lq, 257, scale=1 / 16, broadcast_q=True,
        ad_to_request_offset=torch.tensor(to_kb, dtype=torch.int32, device="cuda"),
    )
    kos = [0] + torch.tensor(kb_lens).cumsum(0).tolist()
    k2 = torch.cat([k[kos[b] : kos[b + 1]] for b in to_kb])
    v2 = torch.cat([v[kos[b] : kos[b + 1]] for b in to_kb])
    ref = gdpa_ref(q.repeat(2, 1, 1), k2, v2, [lq] * 2, [kb_lens[b] for b in to_kb], 1 / 16)
    assert out.shape == (2 * lq, 2, 128)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_start_end_offsets_with_output_offset():
    # (start, end) pairs: output_offset is laid out as the offsets are, a pair a batch, of
    # which a batch's first row of the output is read
    torch.random.manual_seed(0)
    q_lens = [200, 130]
    q, k, v = jagged(q_lens, [300], 2, 2, torch.bfloat16)

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    out = gdpa_varlen_func(
        q, k, v, ints([0, 200, 200, 330]), ints([0, 200, 100, 300]), 200, 200, scale=1 / 16,
        use_start_end_offsets=True, total_num_objects=500,
        output_offset=ints([130, 330, 0, 130]),
    )
    k2, v2 = torch.cat([k[0:200], k[100:300]]), torch.cat([v[0:200], v[100:300]])
    ref = gdpa_ref(q, k2, v2, q_lens, [200, 200], 1 / 16)
    assert out.shape == (500, 2, 128)
    assert rel_l2(out[130:330], ref[:200]) < tolerance(torch.bfloat16)
    assert rel_l2(out[:130], ref[200:]) < tolerance(torch.bfloat16)
    # (the rows no batch writes)
    assert (out[330:] == 0).all()


@pytest.mark.parametrize("huge", [2**30, 2**31 - 1, 2**40])
@pytest.mark.parametrize("k_len", [300, 900])
def test_gdpa_huge_window_is_no_bound(k_len, huge):
    # a bound past any batch is none
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 129], [k_len, k_len - 100]
    q, k, v = jagged(q_lens, k_lens, 2, 2, torch.bfloat16)
    args = (q, k, v, offsets(q_lens, "cuda"), offsets(k_lens, "cuda"), 300, k_len)
    for window, same in (((64, huge), (64, None)), ((huge, 5), (None, 5)), (huge, None)):
        out = gdpa_varlen_func(*args, scale=1 / 16, window_size=window)
        assert torch.equal(out, gdpa_varlen_func(*args, scale=1 / 16, window_size=same))


def test_gdpa_rows_left_out_are_zero():
    # a batch's queries past max_seqlen_q: their rows of a new output are 0
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 100], [64, 64]
    q, k, v = jagged(q_lens, k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16)
    for _ in range(3):
        # (the allocator hands the next output this block)
        used = torch.full_like(q, 7)
        del used
        out = gdpa_varlen_func(q, k, v, qo, ko, 100, 64, scale=1 / 16)
        assert rel_l2(out[:100], ref[:100]) < tolerance(torch.bfloat16)
        assert rel_l2(out[300:], ref[300:]) < tolerance(torch.bfloat16)
        assert (out[100:300] == 0).all()


def test_gdpa_max_seqlen_q_of_0_with_queries_raises():
    q, k, v = jagged([64], [64], 2, 2, torch.bfloat16)
    lens = offsets([64], "cuda")
    with pytest.raises(RuntimeError):
        gdpa_varlen_func(q, k, v, lens, lens, 0, 64)
    with pytest.raises(RuntimeError):
        gdpa_infer(q, k, v, lens, lens, 0, 64)
