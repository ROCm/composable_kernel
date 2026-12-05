// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <ostream>
#include <vector>

enum class mode_enum
{
    batch = 0,
    group
};

inline std::ostream& operator<<(std::ostream& stream, mode_enum mode)
{
    return stream << (mode == mode_enum::batch ? "batch" : "group");
}

// the offsets of the batches' rows: seqstarts[b + 1] - seqstarts[b] = seqlens[b]
inline std::vector<int32_t> to_seqstarts(const std::vector<int32_t>& seqlens)
{
    std::vector<int32_t> seqstarts = {0};
    for(int32_t seqlen : seqlens)
        seqstarts.push_back(seqstarts.back() + seqlen);
    return seqstarts;
}

// The batches' lengths from a -s / -s_k list: one value for every batch, or (group mode) one a
// batch; nullopt when the list fits neither. Batch mode takes one length, at least 1.
inline std::optional<std::vector<int32_t>>
expand_seqlens(const std::vector<int>& values, int batch, mode_enum mode)
{
    if(values.size() == 1 && (mode == mode_enum::group || values[0] > 0) && values[0] >= 0)
        return std::vector<int32_t>(batch, values[0]);
    if(mode == mode_enum::group && static_cast<int>(values.size()) == batch)
    {
        for(int v : values)
            if(v < 0)
                return std::nullopt;
        return std::vector<int32_t>(values.begin(), values.end());
    }
    return std::nullopt;
}
