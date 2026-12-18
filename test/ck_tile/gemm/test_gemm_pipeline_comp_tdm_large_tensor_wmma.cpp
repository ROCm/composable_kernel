// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// BF16 RCR: inputs and the output crossing the signed 32-bit element offset limit.
#include "test_gemm_pipeline_comp_tdm_v3_util.hpp"

#include <numeric>

namespace {

using T                   = ck_tile::bf16_t;
constexpr long long Limit = 1LL << 31;
constexpr int K           = 4096;
constexpr int Small       = 256;
constexpr int Boundary    = Limit / K;
constexpr int Large       = Boundary + 256;
// Large x ECross and EOnly x EOnly put E past 2^31 elements; EOnly keeps A and B below it.
constexpr int ECross = 4352;
constexpr int EOnly  = 46592;
// A and B both past 2^31 elements with a small E.
constexpr int LongK     = 1 << 20;
constexpr int LongLarge = Limit / LongK + 256;

using Config = V3Bf16Config<128, 128, 64, 2, 2, RowMajor, ColumnMajor>;
using Setup  = V3KernelOf<Config>;

template <bool WideA, bool WideB>
using Problem =
    ck_tile::UniversalGemmPipelineProblem<T,
                                          T,
                                          float,
                                          Setup::TileShape,
                                          ck_tile::TdmGemmTraits<Setup::Traits, WideA, WideB>,
                                          ck_tile::GemmPipelineScheduler::Intrawave>;

template <template <class, class...> class Pipeline>
struct Instance
{
    template <typename P, typename Epilogue = ck_tile::TdmEpilogue<Setup::EpilogueProblem>>
    using Kernel  = ck_tile::GemmKernel<Setup::Partitioner, Pipeline<P>, Epilogue>;
    using RebaseE = ck_tile::TdmEpilogueRebaseE<Setup::EpilogueProblem>;

    using Narrow  = Kernel<Setup::Problem>;
    using WideA   = Kernel<Problem<true, false>>;
    using WideB   = Kernel<Problem<false, true>>;
    using Both    = Kernel<Problem<true, true>>;
    using NarrowE = Kernel<Setup::Problem, RebaseE>;
    using WideAE  = Kernel<Problem<true, false>, RebaseE>;
    using WideBE  = Kernel<Problem<false, true>, RebaseE>;
    using BothE   = Kernel<Problem<true, true>, RebaseE>;
};

using V1 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV1>;
using V2 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV2>;
using V3 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV3>;
using PC = Instance<ck_tile::GemmPipelineAgBgCrCompTDMProducerConsumer>;
using RA = Instance<ck_tile::GemmPipelineAgBgCrCompTDMRunAhead>;

template <typename Kernel>
bool Supported(int m, int n, int split = 1, int lda = K, int ldb = K, int k = K)
{
    const ck_tile::GemmHostArgs args(nullptr, nullptr, nullptr, split, m, n, k, lda, ldb, n);
    return Kernel::IsSupportedArgument(Kernel::MakeKernelArgs(args));
}

// The vectors (A rows or B columns) of an operand that hold data: all of them when the operand
// is small, else both ends, both sides of its 2^31 element boundary, and `extra`.
std::vector<int> Populated(int count, int k, std::vector<long long> extra)
{
    std::vector<int> vectors;
    if(size_t(count) * k <= (size_t(1) << 26))
    {
        vectors.resize(count);
        std::iota(vectors.begin(), vectors.end(), 0);
        return vectors;
    }
    const long long b = Limit / k;
    extra.insert(extra.end(), {0, 1, b - 1, b, b + 1, count - 1LL});
    for(long long v : extra)
        if(0 <= v && v < count)
            vectors.push_back(static_cast<int>(v));
    std::sort(vectors.begin(), vectors.end());
    vectors.erase(std::unique(vectors.begin(), vectors.end()), vectors.end());
    return vectors;
}

void Upload(
    void* dst, int count, int k, const std::vector<int>& vectors, const std::vector<T>& data)
{
    T* base = static_cast<T*>(dst);
    if(static_cast<int>(vectors.size()) == count)
    {
        HIP_CHECK_ERROR(
            hipMemcpy(base, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
        return;
    }
    for(size_t i = 0; i < vectors.size(); ++i)
        HIP_CHECK_ERROR(hipMemcpy(base + size_t(vectors[i]) * k,
                                  data.data() + i * k,
                                  k * sizeof(T),
                                  hipMemcpyHostToDevice));
}

template <typename Kernel>
void RunLarge(int m, int n, int k = K, int split = 1)
{
    ASSERT_TRUE(Supported<Kernel>(m, n, split, k, k, k));
    std::vector<long long> e_rows, e_cols;
    if(size_t(m) * n > size_t(Limit))
    {
        const long long r = Limit / n, c = Limit % n;
        e_rows = {r - 1, r, r + 1};
        e_cols = {c - 1, c, c + 1};
    }
    const auto rows = Populated(m, k, e_rows);
    const auto cols = Populated(n, k, e_cols);

    ck_tile::DeviceMem a(size_t(m) * k * sizeof(T));
    ck_tile::DeviceMem b(size_t(n) * k * sizeof(T));
    ck_tile::DeviceMem e(size_t(m) * n * sizeof(T));
    a.SetZero();
    b.SetZero();
    e.SetZero();

    std::mt19937 rng(17);
    std::uniform_int_distribution<int> value(-5, 5);
    std::vector<T> a_data(rows.size() * k);
    for(auto& x : a_data)
        x = ck_tile::type_convert<T>(static_cast<float>(value(rng)));
    // Each B column has 32 entries of +-1, so every dot product (even a split-K partial sum)
    // is an integer of magnitude at most 160, exact in BF16.
    const int stride = k / 32;
    std::vector<T> b_data(cols.size() * k, ck_tile::type_convert<T>(0.0f));
    for(size_t j = 0; j < cols.size(); ++j)
        for(int kk = cols[j] % stride; kk < k; kk += stride)
            b_data[j * k + kk] = ck_tile::type_convert<T>((rng() & 1) ? 1.0f : -1.0f);
    Upload(a.GetDeviceBuffer(), m, k, rows, a_data);
    Upload(b.GetDeviceBuffer(), n, k, cols, b_data);

    const ck_tile::GemmHostArgs args(
        a.GetDeviceBuffer(), b.GetDeviceBuffer(), e.GetDeviceBuffer(), split, m, n, k, k, k, n);
    auto kargs = Kernel::MakeKernelArgs(args);
    ASSERT_TRUE(Kernel::IsSupportedArgument(kargs));
    ck_tile::launch_kernel(
        ck_tile::stream_config{nullptr, false},
        ck_tile::make_kernel<1>(
            Kernel{}, Kernel::GridSize(m, n, split), Kernel::BlockSize(), 0, kargs));

    // Read back the checked rows x cols of E: whole rows if few, else whole columns if few,
    // else all of E.
    const T* e_dev = static_cast<const T*>(e.GetDeviceBuffer());
    std::vector<T> got(rows.size() * cols.size());
    std::vector<T> line;
    if(rows.size() <= 16)
    {
        line.resize(n);
        for(size_t i = 0; i < rows.size(); ++i)
        {
            HIP_CHECK_ERROR(hipMemcpy(
                line.data(), e_dev + size_t(rows[i]) * n, n * sizeof(T), hipMemcpyDeviceToHost));
            for(size_t j = 0; j < cols.size(); ++j)
                got[i * cols.size() + j] = line[cols[j]];
        }
    }
    else if(cols.size() <= 16)
    {
        line.resize(m);
        for(size_t j = 0; j < cols.size(); ++j)
        {
            HIP_CHECK_ERROR(hipMemcpy2D(line.data(),
                                        sizeof(T),
                                        e_dev + cols[j],
                                        size_t(n) * sizeof(T),
                                        sizeof(T),
                                        m,
                                        hipMemcpyDeviceToHost));
            for(size_t i = 0; i < rows.size(); ++i)
                got[i * cols.size() + j] = line[rows[i]];
        }
    }
    else
    {
        line.resize(size_t(m) * n);
        e.FromDevice(line.data());
        for(size_t i = 0; i < rows.size(); ++i)
            for(size_t j = 0; j < cols.size(); ++j)
                got[i * cols.size() + j] = line[size_t(rows[i]) * n + cols[j]];
    }

    for(size_t i = 0; i < rows.size(); ++i)
        for(size_t j = 0; j < cols.size(); ++j)
        {
            float sum = 0;
            for(int kk = cols[j] % stride; kk < k; kk += stride)
                sum += ck_tile::type_convert<float>(a_data[i * k + kk]) *
                       ck_tile::type_convert<float>(b_data[j * k + kk]);
            ASSERT_EQ(ck_tile::bit_cast<uint16_t>(got[i * cols.size() + j]), bf16_rne(sum))
                << "E[" << rows[i] << ", " << cols[j] << "]";
        }
}

template <class I>
class DenseTdmLarge : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using Pipelines = ::testing::Types<V1, V2, V3, PC, RA>;
TYPED_TEST_SUITE(DenseTdmLarge, Pipelines);

TYPED_TEST(DenseTdmLarge, HostChecksEachInputIndependently)
{
    ASSERT_TRUE(Supported<typename TypeParam::Narrow>(Small, Small));
    EXPECT_FALSE(Supported<typename TypeParam::Narrow>(Large, Small));
    EXPECT_FALSE(Supported<typename TypeParam::Narrow>(Small, Large));
    EXPECT_TRUE(Supported<typename TypeParam::WideA>(Large, Small));
    EXPECT_FALSE(Supported<typename TypeParam::WideB>(Large, Small));
    EXPECT_TRUE(Supported<typename TypeParam::WideB>(Small, Large));
    EXPECT_FALSE(Supported<typename TypeParam::WideA>(Small, Large));
    // Neither input flag rebases the output.
    EXPECT_FALSE(Supported<typename TypeParam::Both>(Large, Large));
}

TYPED_TEST(DenseTdmLarge, HostChecksOutputIndependently)
{
    EXPECT_FALSE(Supported<typename TypeParam::Narrow>(EOnly, EOnly));
    EXPECT_TRUE(Supported<typename TypeParam::NarrowE>(EOnly, EOnly));
    EXPECT_FALSE(Supported<typename TypeParam::NarrowE>(Large, ECross));
    EXPECT_FALSE(Supported<typename TypeParam::WideA>(Large, ECross));
    EXPECT_TRUE(Supported<typename TypeParam::WideAE>(Large, ECross));
    EXPECT_TRUE(Supported<typename TypeParam::WideBE>(ECross, Large));
    EXPECT_TRUE(Supported<typename TypeParam::BothE>(Large, Large));
}

TYPED_TEST(DenseTdmLarge, HostChecksTileSpanIncludingStride)
{
    using Both            = typename TypeParam::Both;
    constexpr int limit_a = Limit / sizeof(T) / Config::TileM;
    constexpr int limit_b = Limit / sizeof(T) / Config::TileN;
    EXPECT_TRUE(Supported<Both>(Small, Small, 1, limit_a - 1, limit_b - 1));
    for(int extra : {0, 1})
    {
        EXPECT_FALSE(Supported<Both>(Small, Small, 1, limit_a + extra, K));
        EXPECT_FALSE(Supported<Both>(Small, Small, 1, K, limit_b + extra));
    }
}

TYPED_TEST(DenseTdmLarge, LargeA) { RunLarge<typename TypeParam::WideA>(Large, Small); }
TYPED_TEST(DenseTdmLarge, LargeB) { RunLarge<typename TypeParam::WideB>(Small, Large); }
TYPED_TEST(DenseTdmLarge, LargeE) { RunLarge<typename TypeParam::NarrowE>(EOnly, EOnly); }
TYPED_TEST(DenseTdmLarge, LargeAAndE) { RunLarge<typename TypeParam::WideAE>(Large, ECross); }
TYPED_TEST(DenseTdmLarge, LargeBAndE) { RunLarge<typename TypeParam::WideBE>(ECross, Large); }
TYPED_TEST(DenseTdmLarge, LargeAAndB)
{
    RunLarge<typename TypeParam::Both>(LongLarge, LongLarge, LongK);
}

using DenseTdmLargeV3 = DenseTdmLarge<V3>;
TEST_F(DenseTdmLargeV3, PartialLastTile) { RunLarge<V3::Both>(Large - 1, Small); }
TEST_F(DenseTdmLargeV3, SplitK)
{
    // The CShuffle epilogue accumulates the two K splits; TdmEpilogue overwrites C.
    RunLarge<V3::Kernel<Problem<true, false>, Setup::Epilogue>>(Large, Small, K, 2);
}

} // namespace
