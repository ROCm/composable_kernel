// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host.hpp"
#include "fmha_fwd.hpp"
#include "fmha_fwd_runner.hpp"

#include <string>

auto create_args(int argc, char* argv[])
{
    ck_tile::ArgParser arg_parser;
    arg_parser.insert("v", "1", "0:no validation, 2:cpu validation, 2:gpu validation(experimental)")
        .insert("mode", "0", "kernel mode. 0:batch, 1:group")
        .insert("b", "2", "batch size")
        .insert("h", "8", "num of head, for q")
        .insert("h_k",
                "-1",
                "num of head, for k/v, -1 means equal to h\n"
                "if not equal to h, then this is GQA/MQA case")
        .insert("s",
                "3328",
                "seqlen_q. if group-mode, means the average value of seqlen_q\n"
                "total_seqlen_q = seqlen_q * batch, and seqlen_q per batch may vary\n"
                "also with \"-s=s0,s1,s2...\" comma-separated ints to set seqlen per batch "
                "(group mode)")
        .insert("s_k",
                "-1",
                "seqlen_k (including new key/value), -1 means equal to s\n"
                "also with \"-s_k=s0,s1,s2...\" comma-separated ints to set seqlen per batch "
                "(group mode)")
        .insert("s_knew",
                "0",
                "seqlen_k for new key/value, 0 means not to use this at all; "
                "-1 to choose s_knew in [1, s] randomly.")
        .insert("s_qpad",
                "-1",
                "seqlen_q stride between 2 batches (group-mode optional).\n"
                "Provide positive strides per-batch to simulate physical padding on Q.")
        .insert("s_kpad",
                "-1",
                "seqlen_k stride between 2 batches, currently used in group-mode only\n"
                "for kv-cache case, each batch [1,s,h,d]/[1,h,s,d] can have a stride\n"
                "along seqlen, instead of packed, same as xformer kv_padding,\n"
                "must be greater than or equal to s_k")
        .insert("d", "128", "head dim for q, k")
        .insert("d_v", "-1", "head dim for v, -1 means equal to d")
        .insert("scale_s", "0", "scale factor of S. 0 means equal to 1/sqrt(hdim)")
        .insert("qscale",
                "n",
                "quant scale:\n"
                "  n or 0, no scale\n"
                "  pt or 1, per-tensor scale\n"
                "  bs or 2, block scale\n"
                "  kvbs or 3, Q per-tensor, K/V per-page block scale\n"
                "  mx or 4, microscaling (mxfp8, mxfp8bf16 and mxfp4;\n"
                "           fp8 and fp8bf16 run as mxfp8 and mxfp8bf16)\n"
                "  ph or 5, per-head scale\n"
                "  dynq or 6, bf16 Q quantized per row in the kernel, K/V per-tensor\n"
                "           (fp8bf16 split-kv)")
        .insert("logits_soft_cap", "0", "attention logits soft capping value.")
        .insert("iperm",
                "1",
                "permute input\n"
                "if true, will be b*h*s*d, else b*s*h*d")
        .insert("operm", "1", "permute output")
        .insert("bias",
                "n",
                "n or 0, no bias\n"
                "e(lementwise) or 1, elementwise bias with 1*1*s*s. e:1, 1*h*s*s. e:2, b*h*s*s\n"
                "a(libi) or 2, alibi with 1*h. a:1, b*h")
        .insert("prec", "fp16", "data type: fp32/fp16/bf16/fp8/fp8bf16/mxfp8/mxfp8bf16/mxfp4")
        .insert("mask",
                "0",
                "0: no mask, 1: top-left(same as 't'), 2:bottom-right(same as 'b')\n"
                "'t', top-left causal mask, 'b', bottom-r causal mask\n"
                "'t:l,r', top-left sliding window attn(swa) with FA style left right size\n"
                "'b:l,r', bottom-r sliding window attn(swa) with FA style left right size\n"
                "'xt:window_size', xformer style masking from top-left, window_size negative is "
                "causal, positive is swa\n"
                "'xb:window_size', xformer style masking from bottom-r, window_size negative is "
                "causal, positive is swa\n"
                "'g:y,x', generic attention mask coordinate with y/x size (only debug purpose for "
                "now)")
        .insert("vlayout", "r", "r for row-major(seqlen*hdim), c for col-major(hdim*seqlen)")
        .insert("lse", "0", "0 not store lse, 1 store lse")
        .insert("max_logits",
                "0",
                "0 not store max logits, 1 store the per-row max logits (needs lse=1)")
        .insert("kname", "0", "if set to 1 will print kernel name")
        .insert("init",
                "uf",
                "init method:\n  ui or 0 - uniform random int\n  ni - normalized random int"
                "\n  uf or 1 - uniform random float\n  nf - normalized random float"
                "\n  tf or 2 - trig float"
                "\n  tf or 3 - uniform random float, min max is the max of the type\n")
        .insert("seed",
                "11939",
                "random seed used for initializing input tensors. 0 for "
                "non-deterministic seed")
        .insert("p_drop", "0", "0~1 probability of dropout")
        .insert("drop_seed", "1", "seed for dropout random number generator")
        .insert("drop_offset", "0", "offset for dropout random number generator")
        .insert(
            "drop_prefs",
            "0",
            "whether dropout seed and offset values are present on GPU; 0 - host, 1 - device/GPU")
        .insert("timer", "gpu", "gpu:gpu timer, cpu:cpu timer")
        .insert(
            "rotary_dim", "0", "RoPE rotary dimension. rotary_dim <= 0 means not apply RoPE at all")
        .insert("rotary_interleaved", "1", "whether to apply interleaved RoPE")
        .insert("num_splits",
                "1",
                "# of splits for key/value. 0 to determine actual number by heuristic")
        .insert("page_block_size", "0", "paged-kvcache block size. 0 means not use paged-kvcahe")
        .insert("cache_batch_idx", "0", "whether to use index map to the kvcache")
        .insert("warmup", "5", "number of iterations before benchmark the kernel")
        .insert("repeat", "20", "number of iterations to benchmark the kernel")
        .insert("kv_shared",
                "0",
                "1: K and V are one tensor (hdim_q == hdim_v), passed as the same buffer")
        .insert("json", "0", "0: No Json, 1: Dump Results in Json format")
        .insert("jsonfile", "fmha_fwd.json", "json file name to dump results")
        .insert("q_eff_lens",
                "",
                "Batch-mode only: per-batch effective seqlen for Q (exclude PAD).\n"
                "Comma-separated list of length 'b'. If empty, no override.")
        .insert("kv_eff_lens",
                "",
                "Batch-mode only: per-batch effective seqlen for KV (exclude PAD).\n"
                "Comma-separated list of length 'b'. If empty, no override.")
        .insert("init_sink", "0", "value to init the output tensor sink value for validation")
        .insert(
            "block_scale_q", "0", "block scales (-qscale=bs): query rows per q descale; 0 is 128")
        .insert("block_scale_kv",
                "0",
                "block scales (-qscale=bs): keys per k/v descale; 0 is the instances' alignment")
        .insert("pack_gqa",
                "1",
                "1: enable Pack-GQA (fold GQA Q heads into seqlen for non-causal; on gfx125 "
                "not for up to 16 query rows whose heads leave the grid short of workgroups: "
                "fmha_fwd_pack_gqa_leaves_grid_short)")
        .insert("kv_layout",
                "linear",
                "paged K/V layout:\n"
                "  linear, b*h*s*d or b*s*h*d pages\n"
                "  vectorized (or vec5d), VECTORIZED_LAYOUT pages, sglang's 5D shuffle\n"
                "  (page_block_size=64), through the split-kv api, s_k one length per sequence\n"
                "  (the last one repeats)")
        .insert(
            "dump_vec5d",
            "",
            "file prefix: with kv_layout=vectorized, write the paged and vectorized K/V, the block "
            "table and a meta json, then exit")
        .insert(
            "bt_width", "0", "kv_layout=vectorized: block table row width, 0 = longest s_k's pages")
        .insert("bt_fill",
                "poison",
                "kv_layout=vectorized: block table entries past a sequence\n"
                "  poison, a page of NaN\n"
                "  fault, a page id outside the pool")
        .insert("tail_fill",
                "nan",
                "kv_layout=vectorized: slots past s_k in a last page, zero|finite|nan")
        .insert(
            "vectorized_warm_sk",
            "",
            "kv_layout=vectorized: first run once with these lengths, same splits and workspace")
        .insert(
            "vectorized_host_sk", "-1", "kv_layout=vectorized: args.seqlen_k, -1 = the longest s_k")
        .insert("vectorized_diff",
                "0",
                "kv_layout=vectorized, v=1: rerun on linear K/V, O and LSE must agree up to the "
                "rounding of P")
        .insert("rerun",
                "0",
                "v=1: rerun this many times on NaN outputs and split-kv workspace, each run "
                "bitwise equal to the validated one")
        .insert("graph",
                "0",
                "capture this many calls into a HIP graph and print the time of a replayed "
                "call; with v=1 a replay must be bitwise equal to the validated run")
        .insert("q_fill",
                "init",
                "qscale=dynq: the bf16 Q rows,\n"
                "  init|spike|range|zero|tiny|round|overshoot|ftz|const (see dynq_fill_q_row)")
        .insert("q_zero_heads", "", "qscale=dynq: Q heads filled with 0, comma-separated")
        .insert("k_descale", "0", "qscale=pt|dynq: the K descale, 0 = the runner's")
        .insert("dynq_diff",
                "0",
                "qscale=dynq, v=1: rerun per-tensor on the host-quantized Q, O and LSE must be "
                "bitwise equal (q_fill=spike)");

    bool result = arg_parser.parse(argc, argv);
    return std::make_tuple(result, arg_parser);
}

template <typename DataTypeConfig>
auto run(const ck_tile::ArgParser& arg_parser)
{
    int do_validation                = arg_parser.get_int("v");
    mode_enum mode                   = static_cast<mode_enum>(arg_parser.get_uint32("mode"));
    ck_tile::index_t batch           = arg_parser.get_int("b");
    ck_tile::index_t nhead           = arg_parser.get_int("h");
    ck_tile::index_t nhead_k         = arg_parser.get_int("h_k");
    auto seqlen_qs                   = arg_parser.get_int_vec("s");
    auto seqlen_ks                   = arg_parser.get_int_vec("s_k");
    ck_tile::index_t hdim_q          = arg_parser.get_int("d");
    ck_tile::index_t hdim_v          = arg_parser.get_int("d_v");
    ck_tile::index_t seqlen_knew     = arg_parser.get_int("s_knew");
    auto seqlen_kpads                = arg_parser.get_int_vec("s_kpad");
    auto seqlen_qpads                = arg_parser.get_int_vec("s_qpad");
    auto q_eff_lens_per_batch        = arg_parser.get_int_vec("q_eff_lens");
    auto kv_eff_lens_per_batch       = arg_parser.get_int_vec("kv_eff_lens");
    ck_tile::index_t rotary_dim      = arg_parser.get_int("rotary_dim");
    bool i_perm                      = arg_parser.get_bool("iperm");
    bool o_perm                      = arg_parser.get_bool("operm");
    float scale_s                    = arg_parser.get_float("scale_s");
    float logits_soft_cap            = arg_parser.get_float("logits_soft_cap");
    bool is_v_rowmajor               = arg_parser.get_str("vlayout") == "r";
    bool lse                         = arg_parser.get_bool("lse");
    bool store_max_logits            = arg_parser.get_bool("max_logits");
    ck_tile::index_t page_block_size = arg_parser.get_int("page_block_size");
    bool use_cache_batch_idx         = arg_parser.get_bool("cache_batch_idx");
    std::string bias_str             = arg_parser.get_str("bias");
    std::string qscale_str           = arg_parser.get_str("qscale");
    float p_drop                     = arg_parser.get_float("p_drop");
    uint64_t drop_seed               = arg_parser.get_uint64("drop_seed");
    uint64_t drop_offset             = arg_parser.get_uint64("drop_offset");
    bool drop_prefs                  = arg_parser.get_bool("drop_prefs");
    std::string mask_str             = arg_parser.get_str("mask");
    bool is_rotary_interleaved       = arg_parser.get_bool("rotary_interleaved");
    ck_tile::index_t num_splits      = arg_parser.get_int("num_splits");
    std::string init_method          = arg_parser.get_str("init");
    uint32_t seed                    = arg_parser.get_uint32("seed");
    int init_sink_value              = arg_parser.get_int("init_sink");
    ck_tile::index_t block_scale_q   = arg_parser.get_int("block_scale_q");
    ck_tile::index_t block_scale_kv  = arg_parser.get_int("block_scale_kv");
    int pack_gqa                     = arg_parser.get_int("pack_gqa");
    fmha_fwd_kv_options kv;
    kv.layout = arg_parser.get_str("kv_layout");
    if(kv.layout == "vec5d") // sglang's name for the layout
        kv.layout = "vectorized";
    kv.dump_vec5d    = arg_parser.get_str("dump_vec5d");
    kv.bt_width      = arg_parser.get_int("bt_width");
    kv.bt_fill       = arg_parser.get_str("bt_fill");
    kv.tail_fill     = arg_parser.get_str("tail_fill");
    kv.warm_seqlen_k = arg_parser.get_int_vec("vectorized_warm_sk");
    kv.host_seqlen_k = arg_parser.get_int("vectorized_host_sk");
    kv.diff_linear   = arg_parser.get_bool("vectorized_diff");
    fmha_fwd_splitkv_options splitkv;
    splitkv.rerun       = arg_parser.get_int("rerun");
    splitkv.graph_calls = arg_parser.get_int("graph");
    fmha_fwd_dynq_options dynq;
    dynq.q_fill     = arg_parser.get_str("q_fill");
    dynq.zero_heads = arg_parser.get_int_vec("q_zero_heads");
    dynq.k_descale  = arg_parser.get_float("k_descale");
    dynq.diff_pt    = arg_parser.get_bool("dynq_diff");

    ck_tile::stream_config stream_config{nullptr,
                                         true,
                                         /* log_level = */ (arg_parser.get_bool("kname") ? 1 : 0),
                                         arg_parser.get_int("warmup"),
                                         arg_parser.get_int("repeat"),
                                         arg_parser.get_str("timer") == std::string("gpu")};

    auto json = arg_parser.get_int("json") == 1
                    ? std::optional<std::string>{arg_parser.get_str("jsonfile")}
                    : std::nullopt;

    return fmha_fwd_run<DataTypeConfig>(mode,
                                        batch,
                                        nhead,
                                        nhead_k,
                                        seqlen_qs,
                                        seqlen_ks,
                                        hdim_q,
                                        hdim_v,
                                        seqlen_knew,
                                        seqlen_qpads,
                                        seqlen_kpads,
                                        q_eff_lens_per_batch,
                                        kv_eff_lens_per_batch,
                                        rotary_dim,
                                        i_perm,
                                        o_perm,
                                        scale_s,
                                        logits_soft_cap,
                                        is_v_rowmajor,
                                        lse,
                                        page_block_size,
                                        use_cache_batch_idx,
                                        bias_str,
                                        p_drop,
                                        drop_seed,
                                        drop_offset,
                                        drop_prefs,
                                        mask_str,
                                        qscale_str,
                                        is_rotary_interleaved,
                                        num_splits,
                                        init_method,
                                        seed,
                                        do_validation,
                                        init_sink_value,
                                        pack_gqa,
                                        stream_config,
                                        json,
                                        nullptr,
                                        store_max_logits,
                                        kv,
                                        splitkv,
                                        dynq,
                                        arg_parser.get_bool("kv_shared"),
                                        block_scale_q,
                                        block_scale_kv);
}

int main(int argc, char* argv[])
{
    try
    {
        auto [result, arg_parser] = create_args(argc, argv);
        if(!result)
            return -1;

        const std::string data_type = arg_parser.get_str("prec");
        // MX scales on FP8 inputs run the MX path with the same output type.
        const bool mx_scale =
            quant_scale_info::decode(arg_parser.get_str("qscale")).type == quant_scale_enum::mx;
        if(data_type == "fp32")
        {
            return run<FmhaFwdFp32>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "fp16")
        {
            return run<FmhaFwdFp16>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "bf16")
        {
            return run<FmhaFwdBf16>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "fp8" && !mx_scale)
        {
            return run<FmhaFwdFp8>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "fp8bf16" && !mx_scale)
        {
            return run<FmhaFwdFp8Bf16>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "mxfp8" || data_type == "fp8")
        {
            return run<FmhaFwdMxFp8>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "mxfp8bf16" || data_type == "fp8bf16")
        {
            return run<FmhaFwdMxFp8Bf16>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        else if(data_type == "mxfp4")
        {
            return run<FmhaFwdMxFp4>(arg_parser) == fwd_result::success ? 0 : -2;
        }
        std::cerr << "Unsupported precision: " << data_type << std::endl;
        return -1;
    }
    catch(const std::invalid_argument& e)
    {
        std::cerr << "Invalid argument: " << e.what() << std::endl;
        return -1;
    }
    catch(const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -2;
    }
}
