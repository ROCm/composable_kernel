# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import torch


def is_gfx125():
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith(
        "gfx125"
    )


def offsets(lengths, device):
    return torch.tensor(
        [0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device=device
    )


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def tolerance(dtype):
    return 2e-3 if dtype == torch.float16 else 1e-2


def jagged(q_lens, k_lens, nheads, nheads_k, dtype, d=128):
    q = torch.randn(sum(q_lens), nheads, d, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype)
    return q, k, v
