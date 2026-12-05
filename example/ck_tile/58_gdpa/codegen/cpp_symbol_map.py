# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

DTYPE_MAP = {"fp16": "GdpaFwdFp16", "bf16": "GdpaFwdBf16"}

ACTIVATION_MAP = {"fast_gelu": "ck_tile::BlockAttentionActivationEnum::FAST_GELU"}

BOOL_MAP = {True: "true", False: "false"}
