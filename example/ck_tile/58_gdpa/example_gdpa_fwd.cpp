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
        .insert("act", "fast_gelu", "activation, P = act(S): fast_gelu")
        .insert("rms_norm", "0", "1: O = RMSNorm(O) over a query row's every head (mega kernel)")
        .insert("q_residual", "0", "1: O + Q before the RMS norm (with -rms_norm=1)")
        .insert("layernorm", "0", "1: Q = LayerNorm(Q) over a row's heads (with -rms_norm=1)")
        .insert("norm_weights", "0", "1: the norms take weights (the layer norm a bias too)")
        .insert("norm_residual", "0", "a residual added past the RMS norm, 1: a tensor, 2: Q")
        .insert("norm_eps", "1e-5", "eps of the norms")
        .insert("prec", "bf16", "data type: fp16/bf16")
        .insert("init", "nf", "init method. uf: uniform floats, ui: uniform integers, nf: normal")
        .insert("seed", "11939", "random seed of the inputs")
        .insert("warmup", "5", "number of iterations before benchmark the kernel")
        .insert("repeat", "20", "number of iterations to benchmark the kernel")
        .insert("kname", "0", "if set to 1 will print kernel name");

    if(!arg_parser.parse(argc, argv))
        return -1;

    gdpa_fwd_problem problem;
    problem.mode          = arg_parser.get_int("mode") == 0 ? mode_enum::batch : mode_enum::group;
    problem.batch         = arg_parser.get_int("b");
    problem.nhead_q       = arg_parser.get_int("h");
    problem.nhead_k       = arg_parser.get_int("h_k");
    problem.seqlen_q      = arg_parser.get_int_vec("s");
    problem.seqlen_k      = arg_parser.get_int_vec("s_k");
    problem.hdim          = arg_parser.get_int("d");
    problem.scale         = arg_parser.get_float("scale");
    problem.activation    = arg_parser.get_str("act");
    problem.rms_norm      = arg_parser.get_bool("rms_norm");
    problem.q_residual    = arg_parser.get_bool("q_residual");
    problem.layernorm     = arg_parser.get_bool("layernorm");
    problem.norm_weights  = arg_parser.get_bool("norm_weights");
    problem.norm_residual = arg_parser.get_int("norm_residual");
    problem.norm_eps      = arg_parser.get_float("norm_eps");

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
