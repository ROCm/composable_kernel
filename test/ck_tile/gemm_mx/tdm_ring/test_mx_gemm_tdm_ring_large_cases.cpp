// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_ring with operands past 2^31 bytes (the wide A and B address paths, E's 32-bit element
// offsets) and E past 2^31 elements (the wide E path), checked bit for bit on sampled rows (the
// first and last tile of rows and random ones) or, for B, on its first and last N tiles. Needs a
// gfx1250 device with about 5 GB free.

#include <algorithm>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "test_mx_gemm_tdm_ring_util.hpp"

namespace {

using namespace mx_tdm_scheduled_test;
using namespace mx_tdm_ring_test;
using ck_tile::bf16_t;
using ck_tile::long_index_t;

std::vector<index_t> sample_rows(index_t M, index_t tile_m)
{
    std::mt19937 rng(0xB10C);
    std::set<index_t> rows;
    for(index_t r = 0; r < std::min(M, tile_m); ++r)
    {
        rows.insert(r);
        rows.insert(M - 1 - r);
    }
    for(int i = 0; i < 64; ++i)
        rows.insert(static_cast<index_t>(rng() % M));
    return {rows.begin(), rows.end()};
}

template <typename Kernel>
void check_sampled(index_t M, index_t N, index_t K)
{
    using Pipeline = typename Kernel::GemmPipeline;
    using O        = typename Pipeline::ODataType;
    SCOPED_TRACE(Kernel::GetName() + " M" + std::to_string(M) + " N" + std::to_string(N) + " K" +
                 std::to_string(K));
    std::mt19937 rng(0x5BA6);
    const auto steps = ring_steps(K, rng);
    const Inputs in  = make_inputs_at<typename Pipeline::ADataType, typename Pipeline::BDataType>(
        M, N, K, steps, rng, kSparseScaleShift);
    const auto got               = run_device<Kernel>(in, M, N, K);
    const auto rows              = sample_rows(M, Pipeline::kTileM);
    const auto want              = run_reference<Kernel>(in, M, N, K, &rows);
    const long_index_t row_bytes = static_cast<long_index_t>(N) * sched::out_bytes<O>();
    std::vector<uint8_t> got_rows(want.size());
    for(std::size_t i = 0; i < rows.size(); ++i)
        std::memcpy(got_rows.data() + i * row_bytes, got.data() + rows[i] * row_bytes, row_bytes);
    EXPECT_EQ(first_mismatch<O>(got_rows, want, N), "");
}

// A past 2^31 bytes: 65536 x 45056 FP6 (2.06 GiB), 22 periods of K, on a 2x2 cluster.
TEST(MxGemmTdmRingLargeCases, WideA)
{
    check_sampled<Ring<bf16_t, 2, 2, 4, MxTdmRingGemmTraits<true>>>(65536, 256 * 2, 22 * 2048);
}

// B past 2^31 bytes: 11008 x 262144 FP6 (2.02 GiB), its last N tile a copy of its first and every
// B scale the same, so E's last N tile (B rows past 2^31 bytes) equals its first, which is checked
// against the reference of those 256 columns.
TEST(MxGemmTdmRingLargeCases, WideB)
{
    using Kernel        = Ring<bf16_t, 1, 1, 4, MxTdmRingGemmTraits<false, true>>;
    using Pipeline      = typename Kernel::GemmPipeline;
    using B             = typename Pipeline::BDataType;
    using O             = typename Pipeline::ODataType;
    constexpr index_t M = 256, N = 11008, K = 128 * 2048, tile_n = Pipeline::kTileN;
    std::mt19937 rng(0x5BA6);
    const auto steps = ring_steps(K, rng);
    Inputs in        = make_inputs_at<typename Pipeline::ADataType, B>(M, N, K, steps, rng);
    const long_index_t row_bytes = sched::row_bytes<B>(K);
    const uint8_t scale          = static_cast<uint8_t>(127 + kSparseScaleShift);
    std::memcpy(in.b.data() + (N - tile_n) * row_bytes, in.b.data(), tile_n * row_bytes);
    std::fill(in.b_scale.begin(), in.b_scale.end(), scale);
    const Inputs first{in.a,
                       std::vector<uint8_t>(in.b.begin(), in.b.begin() + tile_n * row_bytes),
                       in.a_scale,
                       std::vector<uint8_t>(in.b_scale.size() / N * tile_n, scale)};
    const auto got      = run_device<Kernel>(in, M, N, K);
    const auto want     = run_reference<Kernel>(first, M, tile_n, K);
    const index_t bytes = sched::out_bytes<O>();
    for(const index_t n0 : {index_t{0}, N - tile_n})
    {
        std::vector<uint8_t> tile(want.size());
        for(index_t m = 0; m < M; ++m)
            std::memcpy(tile.data() + static_cast<long_index_t>(m) * tile_n * bytes,
                        got.data() + (static_cast<long_index_t>(m) * N + n0) * bytes,
                        tile_n * bytes);
        EXPECT_EQ(first_mismatch<O>(tile, want, tile_n), "") << "N tile at column " << n0;
    }
}

// E past 2^31 bytes, under 2^31 elements: 32768 x 33280 bf16 (2.03 GiB), with a K tail, on a 2x2
// cluster, on an epilogue that does not rebase E.
TEST(MxGemmTdmRingLargeCases, EPast2e31BytesKTail)
{
    check_sampled<Ring<bf16_t, 2, 2, 4, MxTdmRingGemmTraits<false, false, true>>>(
        32768, 33280, 2048 + 48);
}

// E past 2^31 elements: 46592 x 46592 bf16 (4.04 GiB), with a K tail, on a 2x2 cluster, on an
// epilogue that rebases E.
TEST(MxGemmTdmRingLargeCases, WideEKTail)
{
    check_sampled<KernelOf<RingPipeline<bf16_t, 2, 2, 4, MxTdmRingGemmTraits<false, false, true>>,
                           /*RebaseE=*/true>>(46592, 46592, 2048 + 48);
}

} // namespace
