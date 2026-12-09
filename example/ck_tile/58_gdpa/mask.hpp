// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <string>

#include "ck_tile/core.hpp"

// GDPA's mask, as 01_fmha's mask.hpp gives FMHA's: a window of keys a query, aligned at the
// batch's first query and key (top-left) or at its last (bottom-right).
// keep this in sync with ck_tile::GenericAttentionMaskEnum
enum class mask_enum
{
    no_mask = 0,
    mask_top_left,
    mask_bottom_right,
};

struct mask_info
{
    mask_enum type         = mask_enum::no_mask;
    ck_tile::index_t left  = -1; // FA style SWA left/right, below 0: no bound
    ck_tile::index_t right = -1;

    void serialize(std::ostream& os) const
    {
        if(type == mask_enum::no_mask)
            os << "n";
        else if(type == mask_enum::mask_top_left)
            os << "t(" << left << ":" << right << ")";
        else
            os << "b(" << left << ":" << right << ")";
    }

    // "0": no mask; "1" / "t", "2" / "b": causal from the top-left / the bottom-right;
    // "t:l,r", "b:l,r": query i takes its keys from l to its left to r to its right (below 0: no
    // bound); "xt:window_size", "xb:window_size": xformer style (a window_size of 0 or less:
    // causal)
    static mask_info decode(const std::string& str)
    {
        mask_info tmp;
        const auto colon = str.find(':');
        if(colon != std::string::npos)
        {
            const std::string t = str.substr(0, colon);
            const std::string v = str.substr(colon + 1);
            if(t == "xt" || t == "xb")
            {
                const ck_tile::index_t window_size = std::stoi(v);
                tmp.left                           = -1;
                tmp.right                          = 0;
                if(window_size > 0)
                {
                    tmp.left  = window_size / 2;
                    tmp.right = window_size - 1 - tmp.left;
                }
                tmp.type = t == "xt" ? mask_enum::mask_top_left : mask_enum::mask_bottom_right;
            }
            else if(t == "t" || t == "b")
            {
                const auto comma = v.find(',');
                if(comma == std::string::npos)
                    throw std::invalid_argument("invalid mask value: " + str);
                tmp.left  = std::atoi(v.substr(0, comma).c_str());
                tmp.right = std::atoi(v.substr(comma + 1).c_str());
                tmp.type  = t == "t" ? mask_enum::mask_top_left : mask_enum::mask_bottom_right;
            }
            else
                throw std::invalid_argument("invalid mask value: " + str);
        }
        else if(str == "0")
            tmp.type = mask_enum::no_mask;
        else if(str == "1" || str == "t" || str == "2" || str == "b")
        {
            tmp.type  = (str == "1" || str == "t") ? mask_enum::mask_top_left
                                                   : mask_enum::mask_bottom_right;
            tmp.left  = -1;
            tmp.right = 0;
        }
        else
            throw std::invalid_argument("invalid mask value: " + str);
        return tmp;
    }

    friend std::ostream& operator<<(std::ostream& os, const mask_info& mi)
    {
        mi.serialize(os);
        return os;
    }
};
