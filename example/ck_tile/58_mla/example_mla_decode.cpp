// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode_runner.hpp"

#include <string>
#include <tuple>
#include <vector>

auto create_args(int argc, char* argv[])
{
    ck_tile::ArgParser arg_parser;
    arg_parser.insert("v", "1", "0: no validation, 1: validate against the CPU reference")
        .insert("prec", "bf16", "data type of Q and the KV: bf16 or fp8")
        .insert("b", "1", "batch size")
        .insert("h", "64", "number of query heads")
        .insert("s", "1", "query tokens per sequence")
        .insert("s_k", "2048", "KV tokens per sequence; a list gives every sequence its own")
        .insert("page_size", "64", "tokens per KV page")
        .insert("scale_s", "0", "softmax scale, 0 for 1/sqrt(192)")
        .insert("causal", "1", "query i of n sees the first s_k - n + i + 1 tokens")
        .insert("lse", "1", "0: no LSE output, 1: store the LSE")
        .insert(
            "num_splits",
            "0",
            "KV splits per sequence, 0 lets the library choose, -1 cuts sequences by their length")
        .insert("tile", "0", "rows per tile: 16, 32, 64 or 128, 0 lets the library choose")
        .insert("warmup", "5", "number of launches before the timed ones")
        .insert("repeat", "20", "number of timed launches")
        .insert("seed", "11939", "random seed")
        .insert("data_dir",
                "",
                "read the inputs from a directory written by script/dump_aiter_mla_decode.py and "
                "compare with the outputs in it");

    bool result = arg_parser.parse(argc, argv);
    return std::make_tuple(result, arg_parser);
}

mla_decode_problem make_problem(const ck_tile::ArgParser& arg_parser)
{
    const std::string data_dir = arg_parser.get_str("data_dir");
    if(!data_dir.empty())
        return load_mla_decode_problem(data_dir);

    const int batch    = arg_parser.get_int("b");
    const auto s_k     = arg_parser.get_int_vec("s_k");
    float scale        = arg_parser.get_float("scale_s");
    const int seqlen_q = arg_parser.get_int("s");
    std::vector<int32_t> seqlens_k(batch);
    for(int b = 0; b < batch; ++b)
        seqlens_k[b] = s_k[std::min<std::size_t>(b, s_k.size() - 1)];
    if(!(scale > 0.f))
        scale = 1.f / std::sqrt(192.f);
    auto p = make_mla_decode_problem(std::vector<int32_t>(batch, seqlen_q),
                                     seqlens_k,
                                     arg_parser.get_int("h"),
                                     arg_parser.get_int("page_size"),
                                     scale,
                                     arg_parser.get_bool("causal"),
                                     arg_parser.get_uint32("seed"));
    if(arg_parser.get_str("prec") == "fp8")
        make_mla_decode_fp8(p, 0.0625f, 0.03125f);
    return p;
}

int main(int argc, char* argv[])
{
    auto [result, arg_parser] = create_args(argc, argv);
    if(!result)
        return -1;

    const auto problem = make_problem(arg_parser);
    const bool is_fp8  = problem.data_type == mla_data_type::fp8;
    std::cout << "[mla_decode|" << (is_fp8 ? "fp8" : "bf16") << "] b:" << problem.batch()
              << ", h:" << problem.nhead << ", total_q:" << problem.total_q()
              << ", max_s_k:" << problem.max_seqlen_k() << ", page_size:" << problem.page_size
              << ", causal:" << problem.causal << std::endl;

    auto o_host   = problem.make_o();
    auto lse_host = problem.make_lse();
    const ck_tile::stream_config config{nullptr,
                                        true,
                                        /* log_level = */ 0,
                                        arg_parser.get_int("warmup"),
                                        arg_parser.get_int("repeat"),
                                        true};
    const bool has_lse = arg_parser.get_bool("lse");
    const auto run     = run_mla_decode(
        problem,
        mla_decode_plan{arg_parser.get_int("tile"), arg_parser.get_int("num_splits")},
        has_lse,
        config,
        o_host,
        lse_host);
    bool pass = run.time_ms >= 0;
    if(!pass)
        std::cout << "not supported yet: " << run.reason << std::endl;
    else
    {
        // KV read once per sequence; two flops per QK and PV multiply-add
        const double tokens = problem.total_seqlen_k();
        const double gb     = tokens * kMlaHdimQK * (is_fp8 ? 1 : 2) * 1e-9;
        const double gflop =
            tokens * problem.nhead * problem.max_seqlen_q() * (kMlaHdimQK + kMlaHdimV) * 2 * 1e-9;
        const double sec = run.time_ms * 1e-3;
        std::cout << (run.plan.balanced ? "shares:" : "splits:") << run.plan.num_splits
                  << ", tile:" << run.plan.rows_per_tile << ", " << run.time_ms * 1e3 << " us, "
                  << gflop / sec * 1e-3 << " TFlops, " << gb / sec * 1e-3 << " TB/s KV"
                  << std::endl;
    }

    if(arg_parser.get_int("v") == 0)
        return pass ? 0 : -2;

    auto o_ref   = problem.make_o();
    auto lse_ref = problem.make_lse();
    problem.run_reference(o_ref, lse_ref);

    if(pass)
        pass = check_mla_decode(o_host, lse_host, has_lse, o_ref, lse_ref, problem.data_type);

    const std::string data_dir = arg_parser.get_str("data_dir");
    if(!data_dir.empty())
    {
        const bool dumped_lse = read_mla_decode_meta(data_dir).at("has_lse") > 0;
        auto o_ext            = problem.make_o();
        auto lse_ext          = problem.make_lse();
        read_mla_decode_file(data_dir + "/o.bin", o_ext.data(), o_ext.get_element_space_size());
        if(dumped_lse)
            read_mla_decode_file(
                data_dir + "/lse.bin", lse_ext.data(), lse_ext.get_element_space_size());
        std::cout << "dumped call:" << std::endl;
        pass &= check_mla_decode(o_ext, lse_ext, dumped_lse, o_ref, lse_ref);
    }

    std::cout << "valid:" << (pass ? "y" : "n") << std::endl;
    return pass ? 0 : -2;
}
