// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gdpa_fwd_runner.hpp"

#include <iostream>
#include <string>

int main(int argc, char* argv[])
{
    ck_tile::ArgParser arg_parser;
    arg_parser.insert("v", "1", "0: no validation, 1: CPU validation")
        .insert("mode", "1", "kernel mode. 0: batch, 1: group")
        .insert("b", "2", "batch size")
        .insert("h", "3", "num of heads, for q")
        .insert("h_k",
                "-1",
                "num of heads, for k/v, -1 means equal to h\n"
                "if not equal to h, then this is GQA/MQA case")
        .insert(
            "s", "1024", "seqlen_q of every batch, or (group mode) \"-s=s0,s1,s2...\" one a batch")
        .insert("s_k",
                "-1",
                "seqlen_k of every batch, -1 means equal to s, or (group mode) "
                "\"-s_k=s0,s1,s2...\" one a batch")
        .insert("d", "128", "head dim of q, k and v")
        .insert("scale", "1", "scale factor of S = scale * Q K^T")
        .insert("act",
                "fast_gelu",
                "activation, P = act(S): fast_gelu, raw, gelu, gelu_approx, leaky_relu, relu, "
                "fast_gelu_bf16, silu, fast_silu, hardswish, relu_square")
        .insert("act_heads", "", "an activation a query head: \"-act_heads=relu,silu,...\"")
        .insert("out_scale", "1", "P = act(S) * out_scale")
        .insert("mask",
                "0",
                "0: no mask, 1: top-left(same as 't'), 2:bottom-right(same as 'b')\n"
                "'t', top-left causal mask, 'b', bottom-r causal mask\n"
                "'t:l,r', top-left sliding window attn(swa) with FA style left & right size\n"
                "'b:l,r', bottom-r sliding window attn(swa) with FA style left & right size\n"
                "'xt:window_size', xformer style masking from top-left, window_size negative is "
                "causal, positive is swa\n"
                "'xb:window_size', xformer style masking from bottom-r, window_size negative is "
                "causal, positive is swa\n"
                "'c:len[,causal][,self]', the context / target mask: the first len positions of "
                "a batch are its context, which every query takes (a context query with causal "
                "up to its own key); a target query takes its own key too with self")
        .insert("prenorm",
                "0",
                "1: the pre-norm block in the kernel, O = RMSNorm(GDPA(LN(Q), K, V) + LN(Q)), "
                "each norm over a query row's every head")
        .insert("norm_weights", "0", "1: the norms take weights (the layer norm a bias too)")
        .insert("prenorm_residual", "0", "1: O = Q + RMSNorm(...), the pre-norm block's residual")
        .insert("norm_eps", "1e-5", "eps of the norms")
        .insert("q_enc",
                "0",
                "Q encoding tables added to Q in the kernel (0 to 5): random rows and buckets, "
                "every other table with a row a head")
        .insert("kv_share",
                "0",
                "group mode, batches on shared keys: n > 0, every n batches in a row take one "
                "batch of keys; n < 0, batch b takes key batch b modulo ceil(b / |n|)")
        .insert("attn_mask",
                "",
                "a bit mask of (query, key) pairs: '<density>[,random|block|holes][,loose]'.\n"
                "density: the share of pairs kept. random: every pair on its own; block: a run "
                "of a query tile's key tiles kept whole; holes: each key tile of a query tile "
                "whole or not at all.\n"
                "loose: the mask names every key tile (nothing skipped, every pair tested)")
        .insert("context_bits",
                "0",
                "1: the context / target mask (-mask=c:...) given as the bit mask of its pairs")
        .insert("prec", "bf16", "data type: fp16/bf16")
        .insert("init", "nf", "init method. uf: uniform floats, ui: uniform integers, nf: normal")
        .insert("seed", "11939", "random seed of the inputs")
        .insert("warmup", "5", "number of iterations before benchmark the kernel")
        .insert("repeat", "20", "number of iterations to benchmark the kernel")
        .insert("kname", "0", "if set to 1 will print kernel name");

    if(!arg_parser.parse(argc, argv))
        return -1;

    gdpa_fwd_problem problem;
    problem.mode       = arg_parser.get_int("mode") == 0 ? mode_enum::batch : mode_enum::group;
    problem.batch      = arg_parser.get_int("b");
    problem.nhead_q    = arg_parser.get_int("h");
    problem.nhead_k    = arg_parser.get_int("h_k");
    problem.seqlen_q   = arg_parser.get_int_vec("s");
    problem.seqlen_k   = arg_parser.get_int_vec("s_k");
    problem.hdim       = arg_parser.get_int("d");
    problem.scale      = arg_parser.get_float("scale");
    problem.activation = arg_parser.get_str("act");
    {
        // (a comma-separated list of names)
        std::string names = arg_parser.get_str("act_heads");
        for(std::size_t at = 0; !names.empty() && at <= names.size();)
        {
            const std::size_t comma = std::min(names.find(',', at), names.size());
            problem.head_activations.push_back(names.substr(at, comma - at));
            at = comma + 1;
        }
    }
    problem.out_scale        = arg_parser.get_float("out_scale");
    problem.mask             = mask_info::decode(arg_parser.get_str("mask"));
    problem.prenorm          = arg_parser.get_bool("prenorm");
    problem.norm_weights     = arg_parser.get_bool("norm_weights");
    problem.prenorm_residual = arg_parser.get_bool("prenorm_residual");
    problem.norm_eps         = arg_parser.get_float("norm_eps");
    problem.q_encodings      = arg_parser.get_int("q_enc");
    problem.kv_share         = arg_parser.get_int("kv_share");
    problem.context_as_bits  = arg_parser.get_bool("context_bits");
    {
        // "<density>[,<shape>][,loose]"
        std::string spec = arg_parser.get_str("attn_mask");
        if(!spec.empty())
        {
            const auto take = [&]() {
                const auto comma       = spec.find(',');
                const std::string head = spec.substr(0, comma);
                spec = comma == std::string::npos ? std::string{} : spec.substr(comma + 1);
                return head;
            };
            problem.attn_mask_density = std::stof(take());
            while(!spec.empty())
            {
                const std::string word = take();
                if(word == "loose")
                    problem.attn_mask_loose = true;
                else
                    problem.attn_mask_shape = word;
            }
        }
    }

    gdpa_fwd_run_config config;
    config.verify      = arg_parser.get_int("v");
    config.init        = arg_parser.get_str("init");
    config.seed        = arg_parser.get_uint32("seed");
    config.warmup      = arg_parser.get_int("warmup");
    config.repeat      = arg_parser.get_int("repeat");
    config.print_kname = arg_parser.get_bool("kname");

    const std::string prec = arg_parser.get_str("prec");
    gdpa_fwd_result result;
    if(prec == "fp16")
        result = run_gdpa_fwd<GdpaFwdFp16>(problem, config);
    else if(prec == "bf16")
        result = run_gdpa_fwd<GdpaFwdBf16>(problem, config);
    else
    {
        std::cerr << "data type " << prec << " not supported yet" << std::endl;
        return -1;
    }
    return result == gdpa_fwd_result::success ? 0 : -1;
}
