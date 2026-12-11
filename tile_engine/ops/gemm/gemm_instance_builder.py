# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import json
from pathlib import Path
import importlib.util
import itertools
import logging


def _import_validation_utils():
    """Import validation utilities from commons directory."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)

    # Load the module dynamically
    spec = importlib.util.spec_from_file_location(
        "validation_utils",
        os.path.join(parent_dir, "gemm", "gemm_validation_utils.py"),
    )
    validation_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation_utils)

    return validation_utils


# Import validation functions
_validation_utils = _import_validation_utils()
is_tile_config_valid = _validation_utils.is_tile_config_valid
is_trait_combination_valid = _validation_utils.is_trait_combination_valid
get_abc_layouts = _validation_utils.get_abc_layouts
get_abcd_layouts = _validation_utils.get_abcd_layouts
get_dtype_string = _validation_utils.get_dtype_string
GEMM_PACKED_B_PIPELINES = _validation_utils.GEMM_PACKED_B_PIPELINES
TDM_EPILOGUES = _validation_utils.TDM_EPILOGUES
TDM_STAGED_EPILOGUE = _validation_utils.TDM_STAGED_EPILOGUE

# gfx1250 pipelines. Only the ops listed here may emit them; every other op
# raises instead of silently generating an unsupported kernel.
TDM_PIPELINES = ("comp_tdm", "comp_tdm_v2", "comp_tdm_pc", "comp_tdm_v3", "comp_tdm_ra")
ASYNC_PIPELINES = ("comp_async",)
GFX1250_PIPELINES = TDM_PIPELINES + ASYNC_PIPELINES
GFX1250_PIPELINE_OPS = ("gemm_universal", "batched_gemm")
# Pipelines whose CShuffle epilogue problem receives DoubleSmemBuffer.
DOUBLE_SMEM_EPILOGUE_PIPELINES = ("comp_async",) + TDM_PIPELINES
# Pipelines whose LDS A/B staging is double-buffered in the emitted instance.
DOUBLE_SMEM_BUFFER_PIPELINES = (
    "compv4",
    "preshufflev2",
    "comp_async",
    "comp_async_eight_waves",
    "weight_preshuffle",
    "preshuffle_tdm",
) + TDM_PIPELINES


def _check_tdm_epilogue(pipeline, epilogue, kernel_name_prefix):
    """Raise unless a TDM pipeline gets an epilogue it accepts on this op (one of its
    own: tdm or tdmstaged, or cshuffle for comp_tdm_v3; cshuffle also for the split-K
    capable pipelines, see tdm_epilogue_allowed) and a TDM epilogue gets a TDM
    pipeline that writes through it."""
    if pipeline in TDM_PIPELINES and not _validation_utils.tdm_epilogue_allowed(
        pipeline, epilogue, kernel_name_prefix
    ):
        accepted = _validation_utils.tdm_pipeline_epilogues(pipeline)
        raise ValueError(
            f"{pipeline} pipeline requires the {' or '.join(accepted)} epilogue, "
            f"got '{epilogue}'"
        )
    tdm_epilogue_pipelines = tuple(
        p
        for p in TDM_PIPELINES
        if epilogue in _validation_utils.tdm_pipeline_epilogues(p)
    )
    if epilogue in TDM_EPILOGUES and pipeline not in tdm_epilogue_pipelines:
        raise ValueError(
            f"{epilogue} epilogue requires a TDM pipeline {tdm_epilogue_pipelines}, "
            f"got '{pipeline}'"
        )


# Per ringed pipeline: the alias emitted in place of the pipeline type for a
# non-default ring, the policy template it binds the ring to, and the policy's
# name for the ring parameter.
RING_PIPELINE_TYPES = {
    "comp_tdm_pc": (
        "CompTDMPCRingPipeline",
        "ck_tile::GemmPipelineAgBgCrCompTDMProducerConsumerPolicy",
        "PublishLag",
    ),
    "comp_tdm_ra": (
        "CompTDMRARingPipeline",
        "ck_tile::GemmPipelineAgBgCrCompTDMRunAheadPolicy",
        "RunAhead",
    ),
}


def lookup_pipeline(pipeline_map, pipeline, what="pipeline"):
    """Strict map lookup: raise instead of emitting 'None' into generated code."""
    try:
        return pipeline_map[pipeline]
    except KeyError:
        raise ValueError(
            f"unknown {what} '{pipeline}'; supported: {sorted(pipeline_map)}"
        ) from None


# Non-default output (C) types per input datatype. fp8/bf8 kernels write fp16 by
# default; bf16 C is opt-in and adds a _c<dtype> suffix to the kernel name.
C_DATATYPE_OVERRIDES = {"fp8": ("bf16",), "bf8": ("bf16",)}


class GemmKernelBuilder:
    # Ops that generate (arch, dtype) pairs the shared warp-tile table does not
    # cover (gfx1250, fp32, gfx1201 non-fp16) set this to True so their warp
    # tiles are also checked against op_warp_tile_allowed().
    USE_OP_WARP_TILE_ROWS = False

    def __init__(
        self,
        kernel_name_prefix,
        working_path,
        gpu_target,
        datatype,
        layout,
        config_json=None,
        max_instances=None,
        seed=None,
        tier=None,
        manifest_path=None,
        c_datatype=None,
    ):
        self.kernel_name_prefix = kernel_name_prefix
        self.working_path = Path(working_path)
        self.gpu_target = gpu_target
        self.datatype = datatype
        self.layout = layout
        self.config_json = config_json
        self.max_instances = max_instances
        self.seed = seed
        self.tier = tier
        self.manifest_path = manifest_path
        # Output (C) type override. None, or the default C type of this datatype,
        # keeps the default kernels and names unchanged.
        default_c = self._default_c_datatype()
        if c_datatype is not None and c_datatype != default_c:
            if datatype not in C_DATATYPE_OVERRIDES or (
                c_datatype not in C_DATATYPE_OVERRIDES[datatype]
            ):
                raise ValueError(
                    f"c_datatype '{c_datatype}' is not supported for datatype "
                    f"'{datatype}'; supported overrides: {C_DATATYPE_OVERRIDES}"
                )
            self.c_datatype = c_datatype
        else:
            self.c_datatype = None

        # Create working directory if it doesn't exist
        self.working_path.mkdir(parents=True, exist_ok=True)

        # Load configuration
        if config_json and os.path.exists(config_json):
            with open(config_json, "r") as f:
                self.config = json.load(f)
            self.group_size_k = self.config.get("group_size_k", 128)

    def _default_c_datatype(self):
        if self.datatype in ["fp4", "fp8", "bf8"]:
            return "fp16"
        return self.datatype

    def _c_datatype(self):
        """Output (C) datatype: the override if one was given, else the default."""
        return self.c_datatype or self._default_c_datatype()

    def _c_name_suffix(self):
        """Kernel-name suffix for a non-default C type; empty for the default."""
        return f"_c{self.c_datatype}" if self.c_datatype else ""

    def _apply_sampling(self, kernel_list):
        """Apply RFC Sobol+LHS+maximin sampling. Returns sampled subset."""
        if self.max_instances is None or len(kernel_list) <= self.max_instances:
            return kernel_list

        import sys

        sampling_parent = os.path.join(os.path.dirname(__file__), "..", "..")
        if sampling_parent not in sys.path:
            sys.path.insert(0, sampling_parent)

        from sampling.sampler import sample_feasible_set
        from sampling.seed import make_seed
        from sampling.feasible_set import GEMM_AXES

        effective_seed = make_seed(
            self.seed, self.gpu_target, self.datatype, self.layout
        )

        flat_items = []
        for k in kernel_list:
            flat = dict(k["tile_config"])
            pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent = (
                self._normalize_trait_combo(k["trait_combo"])
            )
            flat.update(
                {
                    "pipeline": pipeline,
                    "epilogue": epilogue,
                    "scheduler": scheduler,
                    "pad_m": pad_m,
                    "pad_n": pad_n,
                    "pad_k": pad_k,
                }
            )
            if self._uses_persistent_trait():
                flat["persistent"] = persistent
            flat_items.append(flat)

        selected, method, selected_indices = sample_feasible_set(
            flat_items,
            self.max_instances,
            effective_seed,
            GEMM_AXES,
        )

        kernel_list = [kernel_list[i] for i in selected_indices]

        if self.manifest_path:
            from sampling.manifest import write_manifest

            write_manifest(
                selected,
                self.manifest_path,
                self.kernel_name_prefix,
                self.datatype,
                self.layout,
                self.gpu_target,
                effective_seed,
                self.tier or "daily",
                method,
            )

        print(
            f"Sampled {len(kernel_list)} from feasible set "
            f"(budget={self.max_instances}, seed={effective_seed}, method={method})"
        )
        return kernel_list

    def _get_sampled_kernel_list(self):
        """Enumerate all valid (tile_config, trait_combo) pairs and apply sampling.

        Returns a list of dicts with keys: name, tile_config, trait_combo.
        Both _list_kernels and _generate_all_individual should use this
        to guarantee identical enumeration and sampling."""
        tile_configs = self._get_tile_configs()
        trait_combos = self._generate_trait_combinations()

        kernel_list = []
        for tile_config in tile_configs:
            for trait_combo in trait_combos:
                kernel_name = self._format_kernel_name(trait_combo, tile_config)
                (
                    pipeline,
                    epilogue,
                    scheduler,
                    pad_m,
                    pad_n,
                    pad_k,
                    persistent,
                ) = trait_combo

                # Skip if this tile config is not valid for this specific pipeline
                if not self._validate_tile_config(
                    tile_config["tile_m"],
                    tile_config["tile_n"],
                    tile_config["tile_k"],
                    tile_config["warp_m"],
                    tile_config["warp_n"],
                    tile_config["warp_k"],
                    tile_config["warp_tile_m"],
                    tile_config["warp_tile_n"],
                    tile_config["warp_tile_k"],
                    pipeline,
                ):
                    continue

                # Create kernel name with proper boolean capitalization
                kernel_name = f"{self.kernel_name_prefix}_{self.datatype}_{self.layout}_{pipeline}_{epilogue}_{scheduler}_{str(pad_m).capitalize()}_{str(pad_n).capitalize()}_{str(pad_k).capitalize()}_{str(persistent).capitalize()}"

                # Create tile configuration string
                tile_str = f"{tile_config['tile_m']}x{tile_config['tile_n']}x{tile_config['tile_k']}_"
                tile_str += f"{tile_config['warp_m']}x{tile_config['warp_n']}x{tile_config['warp_k']}_"
                tile_str += f"{tile_config['warp_tile_m']}x{tile_config['warp_tile_n']}x{tile_config['warp_tile_k']}"

                kernel_name += f"_{tile_str}" + self._c_name_suffix()

                kernel_list.append(
                    {
                        "name": kernel_name,
                        "tile_config": tile_config,
                        "trait_combo": trait_combo,
                    }
                )

        return self._apply_sampling(kernel_list)

    def _check_pipeline_allowed_for_op(
        self, pipeline, epilogue, pad_m=False, pad_n=False, pad_k=False
    ):
        """Reject gfx1250 pipelines/epilogues on ops that cannot host them."""
        prefix = self.kernel_name_prefix
        if pipeline in GFX1250_PIPELINES and prefix not in GFX1250_PIPELINE_OPS:
            raise ValueError(f"{prefix} does not support the {pipeline} pipeline")
        op_reason = _validation_utils.gfx1250_pipeline_op_reject_reason(
            pipeline, prefix
        )
        if op_reason:
            raise ValueError(op_reason)
        _check_tdm_epilogue(pipeline, epilogue, prefix)
        pad_reason = _validation_utils.tdm_pad_reject_reason(
            pipeline, epilogue, pad_m, pad_n, pad_k
        )
        if pad_reason:
            raise ValueError(f"{pipeline}/{epilogue}: {pad_reason}")
        staged_layout_reason = _validation_utils.tdm_staged_layout_reject_reason(
            epilogue, self.layout
        )
        if staged_layout_reason:
            raise ValueError(f"layout {self.layout}: {staged_layout_reason}")
        if (
            _validation_utils._base_gfx_arch(self.gpu_target)
            == _validation_utils.GFX1250_ONLY_PIPELINE_ARCH
        ):
            layout_reason = _validation_utils.gfx1250_comp_async_layout_reject_reason(
                pipeline, self.layout
            )
            if layout_reason:
                raise ValueError(f"layout {self.layout}: {layout_reason}")
            async_pad_reason = _validation_utils.gfx1250_comp_async_pad_reject_reason(
                pipeline, pad_m, pad_n, pad_k
            )
            if async_pad_reason:
                raise ValueError(f"{pipeline}/{epilogue}: {async_pad_reason}")

    def _tdm_k_batch_guard(self, pipeline, epilogue):
        """Host-side split-K guard for TDM pipelines on a TDM epilogue (empty
        for all others).

        The TDM epilogues cannot accumulate, so k_batch > 1 is impossible; the
        kernel rejects it too, this just fails earlier and louder. Only the split-K
        capable pipelines (GEMM_TDM_CSHUFFLE_PIPELINES) can split K on the
        cshuffle epilogue, and the kernel's IsSupportedArgument checks it.
        """
        if pipeline not in TDM_PIPELINES or (
            epilogue == "cshuffle"
            and pipeline in _validation_utils.GEMM_TDM_CSHUFFLE_PIPELINES
        ):
            return ""
        return """

        if(args.k_batch != 1) {
            throw std::runtime_error("TDM pipeline requires k_batch==1");
        }"""

    def _uses_persistent_trait(self):
        return self.kernel_name_prefix != "batched_gemm"

    def _check_instance_valid(self, tile_config, trait_combo):
        """Run the --list_kernels trait/tile validators on one --gen_single instance."""
        pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent = (
            self._normalize_trait_combo(trait_combo)
        )
        if not is_trait_combination_valid(
            pipeline,
            epilogue,
            scheduler,
            persistent,
            self.kernel_name_prefix,
            self.layout,
            pad_m,
            pad_n,
            pad_k,
            gpu_target=self.gpu_target,
        ):
            raise ValueError(
                f"unsupported trait combination {pipeline}-{epilogue}-{scheduler}"
                f" (pad {pad_m}/{pad_n}/{pad_k}, persistent {persistent})"
            )
        keys = ("tile", "warp", "warp_tile")
        dims = [tile_config[f"{k}_{d}"] for k in keys for d in "mnk"]
        if not self._validate_tile_config(*dims, pipeline):
            raise ValueError(
                f"tile config {tile_config} is not valid for {pipeline} on {self.gpu_target}"
            )

    def gfx1250_instance_reject_reason(self, tile_config, pipeline):
        """Why a gfx1250-only pipeline (comp_async / comp_tdm*, ring variants
        included) cannot be emitted with this tile on this target, else "".

        Runs on every generation path, not only --gen_single: --gen_all_individual
        pairs every tile with every trait and never validates, so without it the
        builder would emit, e.g., comp_tdm_ra for gfx950 or with warp_k=2.
        """
        ring_reason = _validation_utils.pipeline_ring_reject_reason(pipeline)
        if ring_reason:
            return ring_reason
        pipeline = _validation_utils.split_pipeline_ring(pipeline)[0]
        if not _validation_utils._uses_gfx1250_gemm_pipeline(
            pipeline, self.kernel_name_prefix
        ):
            return ""
        return _validation_utils.gfx1250_gemm_pipeline_reject_reason(
            pipeline,
            self.kernel_name_prefix,
            self.gpu_target,
            tile_config["tile_m"],
            tile_config["tile_n"],
            tile_config["tile_k"],
            tile_config["warp_m"],
            tile_config["warp_n"],
            tile_config["warp_k"],
            tile_config["warp_tile_m"],
            tile_config["warp_tile_n"],
            tile_config["warp_tile_k"],
            self.datatype,
            self.datatype,
            self._c_datatype(),
            self.layout,
        )

    def _normalize_trait_combo(self, trait_combo):
        if len(trait_combo) == 7:
            return trait_combo
        if len(trait_combo) == 6:
            return (*trait_combo, False)
        raise ValueError(f"Unexpected trait combination: {trait_combo}")

    def _format_tile_config_string(self, tile_config):
        tile_str = (
            f"{tile_config['tile_m']}x{tile_config['tile_n']}x{tile_config['tile_k']}_"
        )
        tile_str += (
            f"{tile_config['warp_m']}x{tile_config['warp_n']}x{tile_config['warp_k']}_"
        )
        tile_str += f"{tile_config['warp_tile_m']}x{tile_config['warp_tile_n']}x{tile_config['warp_tile_k']}"
        return tile_str

    def _format_trait_combo_string(self, trait_combo):
        pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent = (
            self._normalize_trait_combo(trait_combo)
        )

        trait_parts = [
            pipeline,
            epilogue,
            scheduler,
            str(pad_m),
            str(pad_n),
            str(pad_k),
        ]
        if self._uses_persistent_trait():
            trait_parts.append(str(persistent))

        return "_".join(trait_parts)

    def _format_kernel_name(self, trait_combo, tile_config=None):
        pipeline, epilogue, scheduler, pad_m, pad_n, pad_k, persistent = (
            self._normalize_trait_combo(trait_combo)
        )

        kernel_name = (
            f"{self.kernel_name_prefix}_{self.datatype}_{self.layout}_{pipeline}_"
            f"{epilogue}_{scheduler}_{str(pad_m).capitalize()}_{str(pad_n).capitalize()}_"
            f"{str(pad_k).capitalize()}"
        )
        if self._uses_persistent_trait():
            kernel_name += f"_{str(persistent).capitalize()}"

        if tile_config is not None:
            kernel_name += f"_{self._format_tile_config_string(tile_config)}"

        return kernel_name + self._c_name_suffix()

    def _list_kernels(self):
        """Write kernel list to file for CMake to read (with comprehensive validation)"""
        kernel_list = self._get_sampled_kernel_list()

        # Write kernel count
        with open(
            self.working_path / f"{self.kernel_name_prefix}_kernel_count.txt", "w"
        ) as f:
            f.write(str(len(kernel_list)))

        # Write kernel list
        with open(
            self.working_path / f"{self.kernel_name_prefix}_kernel_list.txt", "w"
        ) as f:
            for kernel in kernel_list:
                # Format: kernel_name|tile_config|trait_combo
                tile_config = kernel["tile_config"]
                trait_combo = kernel["trait_combo"]

                tile_str = self._format_tile_config_string(tile_config)
                trait_str = self._format_trait_combo_string(trait_combo)

                f.write(f"{kernel['name']}|{tile_str}|{trait_str}\n")

        print(f"Listed {len(kernel_list)} kernel configurations")

    def _get_tile_configs(self):
        """Get tile configurations for the current datatype and layout"""

        tile_config = self.config["tile_config"]

        # Generate values in the config if default range is given
        if tile_config.get("tile_m").get("values") is None:
            tile_config.get("tile_m")["values"] = self._generate_values(
                tile_config.get("tile_m").get("min"),
                tile_config.get("tile_m").get("max"),
                tile_config.get("tile_m").get("step"),
            )
        if tile_config.get("tile_n").get("values") is None:
            tile_config.get("tile_n")["values"] = self._generate_values(
                tile_config.get("tile_n").get("min"),
                tile_config.get("tile_n").get("max"),
                tile_config.get("tile_n").get("step"),
            )
        if tile_config.get("tile_k").get("values") is None:
            tile_config.get("tile_k")["values"] = self._generate_values(
                tile_config.get("tile_k").get("min"),
                tile_config.get("tile_k").get("max"),
                tile_config.get("tile_k").get("step"),
            )

        # Get all possible values for each parameter
        tile_m_values = tile_config.get("tile_m").get("values")
        tile_n_values = tile_config.get("tile_n").get("values")
        tile_k_values = tile_config.get("tile_k").get("values")
        warp_m_values = tile_config.get("warp_m").get("values")
        warp_n_values = tile_config.get("warp_n").get("values")
        warp_k_values = tile_config.get("warp_k").get("values")
        warp_tile_m_values = tile_config.get("warp_tile_m").get("values")
        warp_tile_n_values = tile_config.get("warp_tile_n").get("values")
        warp_tile_k_values = tile_config.get("warp_tile_k").get("values")

        # Generate all combinations
        pipelines = self.config["trait_config"].get("pipeline", {}).get("values", [])
        if not pipelines:
            if self.kernel_name_prefix == "gemm_preshuffle":
                pipelines = ["preshufflev2"]
            elif self.kernel_name_prefix == "mx_gemm":
                pipelines = ["comp_async"]
            elif self.kernel_name_prefix in [
                "grouped_gemm_rowcolquant",
                "grouped_gemm_tensorquant",
                "gemm_rowcolquant",
                "gemm_tensor_quant",
                "gemm_aquant",
                "gemm_bquant",
            ]:
                pipelines = ["compv3"]
            elif self.kernel_name_prefix in [
                "gemm_universal",
                "gemm_multi_d",
                "gemm_multi_abd",
                "grouped_gemm",
                "batched_contraction",
                "batched_gemm",
            ]:
                pipelines = ["compv4"]
            elif self.kernel_name_prefix == "gemm_abquant":
                pipelines = ["compv3"]

        configs = []
        for tile_m in tile_m_values:
            for tile_n in tile_n_values:
                for tile_k in tile_k_values:
                    for warp_m in warp_m_values:
                        for warp_n in warp_n_values:
                            for warp_k in warp_k_values:
                                for warp_tile_m in warp_tile_m_values:
                                    for warp_tile_n in warp_tile_n_values:
                                        for warp_tile_k in warp_tile_k_values:
                                            # Accept tile if valid for any pipeline
                                            if any(
                                                self._validate_tile_config(
                                                    tile_m,
                                                    tile_n,
                                                    tile_k,
                                                    warp_m,
                                                    warp_n,
                                                    warp_k,
                                                    warp_tile_m,
                                                    warp_tile_n,
                                                    warp_tile_k,
                                                    pipeline,
                                                )
                                                for pipeline in pipelines
                                            ):
                                                configs.append(
                                                    {
                                                        "tile_m": tile_m,
                                                        "tile_n": tile_n,
                                                        "tile_k": tile_k,
                                                        "warp_m": warp_m,
                                                        "warp_n": warp_n,
                                                        "warp_k": warp_k,
                                                        "warp_tile_m": warp_tile_m,
                                                        "warp_tile_n": warp_tile_n,
                                                        "warp_tile_k": warp_tile_k,
                                                    }
                                                )
        return configs

    def _generate_values(self, min_val, max_val, step):
        """Generate a list of values from min to max with the given step"""
        values = []
        val = min_val
        while val <= max_val:
            values.append(val)
            val += step
        return values

    def _validate_tile_config(
        self,
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_k,
        warp_tile_m,
        warp_tile_n,
        warp_tile_k,
        pipeline,
    ):
        """Validate that tile configuration is reasonable"""
        # The newly bridged gfx1250 pipelines use the native non-permuteN form.
        if (
            self.kernel_name_prefix == "gemm_preshuffle"
            and pipeline != "preshufflev2"
            and self.config.get("permute_n", False)
        ):
            return False

        if self.USE_OP_WARP_TILE_ROWS and not _validation_utils.op_warp_tile_allowed(
            self.gpu_target, self.datatype, (warp_tile_m, warp_tile_n, warp_tile_k)
        ):
            return False

        # Validate preshuffle specific constraints
        if (
            self.config.get("permute_n") is not None
            and self.config.get("permute_n") is True
        ):
            valid = (tile_n / warp_tile_n / warp_n) % 2 == 0
            if not valid:
                return False

        # Determine data types for validation
        a_datatype = self.datatype
        b_datatype = self.datatype
        c_datatype = self._c_datatype()

        layout = self.layout

        # Use the comprehensive validation function
        return is_tile_config_valid(
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_k,
            warp_tile_m,
            warp_tile_n,
            warp_tile_k,
            a_datatype,
            b_datatype,
            c_datatype,
            pipeline,
            layout,
            self.gpu_target,
            self.kernel_name_prefix,
            self.config.get("group_size_k", 128),
        )

    def _generate_trait_combinations(self):
        """Generate all combinations of traits"""

        trait_config = self.config["trait_config"]

        pipelines = trait_config.get("pipeline").get("values")
        epilogues = trait_config.get("epilogue").get("values")
        schedulers = trait_config.get("scheduler").get("values")
        pad_m_values = trait_config.get("pad_m").get("values")
        pad_n_values = trait_config.get("pad_n").get("values")
        pad_k_values = trait_config.get("pad_k").get("values")
        if self.kernel_name_prefix == "gemm_aquant":
            persistent_values = trait_config.get("a_preshuffle_quant", {}).get(
                "values", [False]
            )
        elif self.kernel_name_prefix == "gemm_bquant":
            persistent_values = trait_config.get("b_preshuffle_quant", {}).get(
                "values", [False]
            )
        elif self.kernel_name_prefix in ["gemm_rowcolquant", "batched_gemm"]:
            persistent_values = [
                False
            ]  # Force disable persistent where it is unsupported or not part of the trait key
        else:
            persistent_values = trait_config.get("persistent").get("values")

        all_combinations = list(
            itertools.product(
                pipelines,
                epilogues,
                schedulers,
                pad_m_values,
                pad_n_values,
                pad_k_values,
                persistent_values,
            )
        )

        # Filter out unsupported trait combinations
        combinations = []
        for combo in all_combinations:
            pipeline, epilogue, scheduler, pad_m, pad_n, pad_k = combo[:6]
            persistent_or_preshuffle_quant = combo[6] if len(combo) > 6 else False
            if is_trait_combination_valid(
                pipeline,
                epilogue,
                scheduler,
                persistent_or_preshuffle_quant,
                self.kernel_name_prefix,
                self.layout,
                pad_m=pad_m,
                pad_n=pad_n,
                pad_k=pad_k,
                gpu_target=self.gpu_target,
            ):
                combinations.append(combo)
            else:
                logging.debug(
                    f"Skipping unsupported trait combination: {pipeline}-{epilogue}-{scheduler}"
                )
        return combinations

    def _generate_kernel_instance(self, tile_config, trait_combo, validate=False):
        """Generate a single kernel instance; validate=True (--gen_single) rejects
        tile/trait combos that --list_kernels would not emit."""

        k_block_per_cu = self.config.get("k_block_per_cu", 1)

        (
            pipeline,
            epilogue,
            scheduler,
            pad_m,
            pad_n,
            pad_k,
            persistent_or_preshuffle_quant,
        ) = self._normalize_trait_combo(trait_combo)

        kernel_name = self._format_kernel_name(trait_combo, tile_config)
        # A comp_tdm_pc / comp_tdm_ra ring variant names the kernel; everything
        # below sees the base pipeline, and the ring reaches the C++ only through
        # the alias emitted by _ring_pipeline_alias.
        ring_reason = _validation_utils.pipeline_ring_reject_reason(pipeline)
        if ring_reason:
            raise ValueError(f"{pipeline}: {ring_reason}")
        pipeline, num_slots, ring_param = _validation_utils.split_pipeline_ring(
            pipeline
        )
        base_trait_combo = (pipeline, *self._normalize_trait_combo(trait_combo)[1:])

        if self.kernel_name_prefix in [
            "gemm_universal",
            "gemm_multi_d",
            "gemm_multi_abd",
            "grouped_gemm",
            "batched_contraction",
            "batched_gemm",
        ]:
            # Map pipeline names to the correct pipeline implementation
            pipeline_impl_map = {
                "mem": "ck_tile::GemmPipelineAgBgCrMem",
                "compv3": "ck_tile::GemmPipelineAgBgCrCompV3",
                "compv4": "ck_tile::GemmPipelineAgBgCrCompV4",
                "comp_async": "ck_tile::GemmPipelineAgBgCrCompAsync",
                "comp_tdm": "ck_tile::GemmPipelineAgBgCrCompTDMV1",
                "comp_tdm_v2": "ck_tile::GemmPipelineAgBgCrCompTDMV2",
                "comp_tdm_pc": "ck_tile::GemmPipelineAgBgCrCompTDMProducerConsumer",
                "comp_tdm_v3": "ck_tile::GemmPipelineAgBgCrCompTDMV3",
                "comp_tdm_ra": "ck_tile::GemmPipelineAgBgCrCompTDMRunAhead",
            }
            # Map pipeline names to base pipeline for hot loop detection
            base_pipeline_map = {
                "mem": "ck_tile::BaseGemmPipelineAgBgCrMem",
                "compv3": "ck_tile::BaseGemmPipelineAgBgCrCompV3",
                "compv4": "ck_tile::BaseGemmPipelineAgBgCrCompV4",
                "comp_async": "ck_tile::BaseGemmPipelineAgBgCrCompAsync",
                "comp_tdm": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_tdm_v2": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_tdm_pc": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_tdm_v3": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_tdm_ra": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
            }
            self._check_pipeline_allowed_for_op(pipeline, epilogue, pad_m, pad_n, pad_k)
            gfx1250_reason = self.gfx1250_instance_reject_reason(tile_config, pipeline)
            if gfx1250_reason:
                raise ValueError(gfx1250_reason)
            if validate:
                self._check_instance_valid(tile_config, trait_combo)
        elif self.kernel_name_prefix == "gemm_preshuffle":
            # Map pipeline names to the correct pipeline implementation
            pipeline_impl_map = {
                "preshufflev2": "ck_tile::WeightPreshufflePipelineAGmemBGmemCRegV2",
                "preshuffle_tdm": "ck_tile::WeightPreshufflePipelineAGmemBGmemCRegTDM",
                "comp_tdm": "ck_tile::GemmPipelineAgBgCrCompTDMV1",
                "comp_tdm_v2": "ck_tile::GemmPipelineAgBgCrCompTDMV2",
                "comp_async": "ck_tile::GemmPipelineAgBgCrCompAsync",
            }
            # Map pipeline names to base pipeline for hot loop detection
            base_pipeline_map = {
                "preshufflev2": "ck_tile::BaseWeightPreshufflePipelineAGmemBGmemCRegV2",
                "preshuffle_tdm": "ck_tile::BaseWeightPreshufflePipelineAGmemBGmemCRegTDM",
                "comp_tdm": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_tdm_v2": "ck_tile::BaseGemmPipelineAgBgCrCompTDM",
                "comp_async": "ck_tile::BaseGemmPipelineAgBgCrCompAsync",
            }
        elif self.kernel_name_prefix == "mx_gemm":
            pipeline_impl_map = {
                "comp_async": "ck_tile::GemmPipelineAgBgCrCompAsync",
                "comp_async_eight_waves": "ck_tile::GemmPipelineAgBgCrCompAsyncEightWaves",
                "weight_preshuffle": "ck_tile::MXGemmPreshufflePipelineAGmemBGmemCRegV1",
                "comp_tdm": "ck_tile::GemmPipelineAgBgCrCompTDMV1",
                "comp_tdm_v2": "ck_tile::GemmPipelineAgBgCrCompTDMV2",
            }
            base_pipeline_map = {}
        elif self.kernel_name_prefix == "gemm_aquant":
            pipeline_impl_map = {
                "mem": "ck_tile::AQuantGemmPipelineAgBgCrMem",
                "compv3": "ck_tile::AQuantGemmPipelineAgBgCrCompV3",
            }
            base_pipeline_map = {
                "mem": "ck_tile::BaseGemmPipelineAgBgCrMem",
                "compv3": "ck_tile::BaseGemmPipelineAgBgCrCompV3",
            }
        elif self.kernel_name_prefix == "gemm_bquant":
            pipeline_impl_map = {
                "compv3": "ck_tile::BQuantGemmPipelineAgBgCrCompV3",
            }
            base_pipeline_map = {
                "compv3": "ck_tile::BaseGemmPipelineAgBgCrCompV3",
            }

        scheduler_type_map = {
            "intrawave": "ck_tile::GemmPipelineScheduler::Intrawave",
            "interwave": "ck_tile::GemmPipelineScheduler::Interwave",
            "default": "ck_tile::GemmPipelineScheduler::Default",
        }

        instance_code = self.populate_kernel_header(kernel_name)
        if pipeline in TDM_PIPELINES:
            # TdmEpilogue is only reachable through the ops/epilogue.hpp
            # umbrella, which the generated headers do not include.
            instance_code += '#include "ck_tile/ops/epilogue/tdm_epilogue.hpp"\n'
        instance_code += self.populate_kernel_dtype_layout()
        if num_slots:
            instance_code += self._ring_pipeline_alias(
                pipeline,
                lookup_pipeline(pipeline_impl_map, pipeline),
                num_slots,
                ring_param,
            )
            pipeline_impl_map = {
                **pipeline_impl_map,
                pipeline: RING_PIPELINE_TYPES[pipeline][0],
            }
        instance_code += self.populate_strut_begin(kernel_name)
        instance_code += self.populate_tile_config(tile_config)
        instance_code += self.populate_trait_config(base_trait_combo)
        instance_code += self.populate_problem_check(pipeline)
        instance_code += self.populate_initialization(base_pipeline_map, pipeline)
        instance_code += self.populate_launch(
            scheduler_type_map,
            scheduler,
            pipeline_impl_map,
            pipeline,
            epilogue,
            k_block_per_cu,
            persistent_or_preshuffle_quant,
        )

        # Write into a file
        simplified_name = kernel_name
        if simplified_name.startswith(f"{self.kernel_name_prefix}_"):
            simplified_name = simplified_name[len(self.kernel_name_prefix) + 1 :]

        header_file = (
            self.working_path
            / f"{self.kernel_name_prefix}_single_{simplified_name}.hpp"
        )
        with open(header_file, "w") as f:
            f.write(instance_code)

        print(f"Generated {header_file}")

        return kernel_name, instance_code

    @staticmethod
    def _ring_pipeline_alias(pipeline, pipeline_impl, num_slots, ring_param):
        """Alias template binding a non-default comp_tdm_pc / comp_tdm_ra ring, so
        every emitter can keep spelling the pipeline as ``<impl><Problem>``."""
        alias, policy, ring_param_name = RING_PIPELINE_TYPES[pipeline]
        return f"""
// {pipeline} ring: NumSlots = {num_slots}, {ring_param_name} = {ring_param}
template <typename Problem>
using {alias} = {pipeline_impl}<
    Problem,
    {policy}<{num_slots}, {ring_param}>>;
"""

    def populate_kernel_header(self, kernel_name):
        instance_code = f"""// Generated kernel instance for {kernel_name}
#pragma once

#include <cstdint>
#include <utility>
#include <tuple>
#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_kernel.hpp"
#include "ck_tile/ops/common/tensor_layout.hpp"
#include "ck_tile/ops/epilogue/default_2d_epilogue.hpp"
#include "ck_tile/ops/epilogue/cshuffle_epilogue.hpp"
"""
        if self.kernel_name_prefix == "gemm_preshuffle":
            instance_code += """#include "ck_tile/ops/epilogue/permuten_epilogue.hpp"
#include "ck_tile/ops/epilogue/tdm_epilogue.hpp"
#include "ck_tile/ops/gemm/pipeline/wp_pipeline_agmem_bgmem_creg_tdm.hpp"
"""
        elif self.kernel_name_prefix == "grouped_gemm":
            instance_code += """#include <vector>
#include <hip/hip_runtime.h>
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
"""
        elif self.kernel_name_prefix == "mx_gemm":
            instance_code += """#include "ck_tile/ops/epilogue/tdm_epilogue.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_async_eight_waves.hpp"
#include "ck_tile/ops/gemm/pipeline/wp_mx_pipeline_agmem_bgmem_creg_v1.hpp"
"""
        elif self.kernel_name_prefix in ["gemm_aquant", "gemm_bquant", "gemm_abquant"]:
            instance_code += """#include "ck_tile/ops/gemm_quant.hpp"
#include "ck_tile/ops/gemm_quant/kernel/gemm_quant_kernel.hpp"
"""
        return instance_code

    def populate_kernel_dtype_layout(self):
        # Determine accumulator type based on datatype
        acc_type = "float"

        # Determine output type
        c_type = self._c_datatype()

        # Assign layouts based on self.layout
        if self.kernel_name_prefix == "gemm_multi_d":
            a_layout, b_layout, c_layout, ds_layout = get_abcd_layouts(self.layout)
        elif self.kernel_name_prefix in [
            "gemm_universal",
            "gemm_preshuffle",
            "grouped_gemm",
            "mx_gemm",
            "batched_gemm",
            "gemm_aquant",
            "gemm_bquant",
            "gemm_abquant",
        ]:
            a_layout, b_layout, c_layout = get_abc_layouts(self.layout)

        instance_code = f"""
using ADataType = {get_dtype_string(self.datatype)};
using BDataType = {get_dtype_string(self.datatype)};
using AccDataType = {acc_type};
using CDataType = {get_dtype_string(c_type)};"""

        if self.kernel_name_prefix == "gemm_aquant":
            # AQ scale factors are always fp32: the CK AQuant kernel expects float scales
            # regardless of the A/B element type. Changing this requires a matching kernel update.
            instance_code += """
using AQDataType = float;"""

        if self.kernel_name_prefix == "mx_gemm":
            instance_code += """
using ScaleType = ck_tile::e8m0_t;
using MxGemmHostArgs = ck_tile::MxGemmHostArgs<1, 1, 0>;"""

        if self.kernel_name_prefix == "gemm_bquant":
            instance_code += """
using BQDataType = float;"""

        if self.kernel_name_prefix == "gemm_multi_d":
            instance_code += f"""
using D0DataType = {get_dtype_string(self.datatype)};
using D1DataType = {get_dtype_string(self.datatype)};
using DsDataType = ck_tile::tuple<D0DataType, D1DataType>;"""

        instance_code += f"""
using ALayout = {a_layout};
using BLayout = {b_layout};
using CLayout = {c_layout};
"""
        if self.kernel_name_prefix == "gemm_aquant":
            instance_code += """using AQLayout = ck_tile::tensor_layout::gemm::RowMajor;
"""
        elif self.kernel_name_prefix == "gemm_bquant":
            # BQ scale tensor has shape [K/group_size_k, N], so its leading dimension
            # matches B's K dimension. Setting BQLayout = BLayout is only valid when B
            # is column-major (layout[1]=='c'); BPreshuffleQuant with row-major B is
            # blocked in is_trait_combination_valid to enforce this.
            instance_code += """using BQLayout = BLayout;
"""

        if self.kernel_name_prefix == "gemm_multi_d":
            instance_code += f"""
using D0Layout = {ds_layout[0]};
using D1Layout = {ds_layout[1]};
using DsLayout = ck_tile::tuple<D0Layout, D1Layout>;

using ElementWiseFn = ck_tile::element_wise::{self.elementwise_function};"""

        return instance_code

    def populate_strut_begin(self, kernel_name):
        instance_code = f"""
// Kernel name for display
constexpr const char* KERNEL_NAME = "{kernel_name}";

// Wrapper for simplified launch interface
struct SelectedKernel {{
    """
        return instance_code

    def populate_tile_config(self, tile_config):
        instance_code = f"""// Tile configuration
    static constexpr ck_tile::index_t BlockSize = 256;
    static constexpr ck_tile::index_t TileM = {tile_config["tile_m"]};
    static constexpr ck_tile::index_t TileN = {tile_config["tile_n"]};
    static constexpr ck_tile::index_t TileK = {tile_config["tile_k"]};
    static constexpr ck_tile::index_t WarpPerBlock_M = {tile_config["warp_m"]};
    static constexpr ck_tile::index_t WarpPerBlock_N = {tile_config["warp_n"]};
    static constexpr ck_tile::index_t WarpPerBlock_K = {tile_config["warp_k"]};
    static constexpr ck_tile::index_t WarpTileM = {tile_config["warp_tile_m"]};
    static constexpr ck_tile::index_t WarpTileN = {tile_config["warp_tile_n"]};
    static constexpr ck_tile::index_t WarpTileK = {tile_config["warp_tile_k"]};"""
        return instance_code

    def populate_problem_check(self, pipeline):
        """SelectedKernel members that check an M x N x K problem; none here. An op whose kernels
        decide which problems they run on the host overrides this."""
        return ""

    def populate_trait_config(self, trait_combo):
        (
            pipeline,
            epilogue,
            scheduler,
            pad_m,
            pad_n,
            pad_k,
            persistent,
        ) = self._normalize_trait_combo(trait_combo)

        is_gfx1250 = self.gpu_target.split(":")[0] == "gfx1250"
        transpose_c_expr = (
            "std::is_same_v<CLayout, ck_tile::tensor_layout::gemm::RowMajor> "
            "&& WarpTileM == WarpTileN"
        )
        # MX GEMM has always emitted the symmetric-warp-tile transposed C
        # descriptor on gfx1250. The non-MX pipelines (comp_tdm / comp_tdm_v2 /
        # comp_tdm_pc) do not: on gfx1250 every warp tile is 16x16xK and
        # gemm_universal C is always RowMajor, so TransposeC is a no-op there --
        # verified by compiling all 496 emitted comp_tdm_pc configs both ways
        # (identical ISA, identical VGPR count, both correct on hardware).
        # Keeping comp_tdm_pc on "false" keeps it directly comparable to
        # comp_tdm_v2.
        transpose_c = (
            transpose_c_expr
            if is_gfx1250 and self.kernel_name_prefix == "mx_gemm"
            else "false"
        )
        double_smem_buffer = (
            "true" if pipeline in DOUBLE_SMEM_BUFFER_PIPELINES else "false"
        )

        requires_gfx125 = (
            _validation_utils.split_pipeline_ring(pipeline)[0]
            in _validation_utils.GEMM_TDM_PIPELINES
        )
        instance_code = f"""

    // True for a pipeline that only runs on gfx125. Declared at struct scope for the
    // dispatcher's kernel selection (TileKernelInstance), which cannot see the GemmPipeline
    // declared in launch(); launch() static_asserts it against ck_tile::pipeline_requires_gfx125_v.
    static constexpr bool kRequiresGfx125 = {"true" if requires_gfx125 else "false"};

    // Traits configurations
    static constexpr bool kPadM = {"true" if pad_m in [True, "true"] else "false"};
    static constexpr bool kPadN = {"true" if pad_n in [True, "true"] else "false"};
    static constexpr bool kPadK = {"true" if pad_k in [True, "true"] else "false"};
    static constexpr bool TransposeC = {transpose_c};
    static constexpr bool DoubleSmemBuffer = {double_smem_buffer};"""

        if self.kernel_name_prefix == "gemm_aquant":
            instance_code += f"""
    static constexpr bool APreshuffleQuant = {"true" if persistent in [True, "true"] else "false"};
    static constexpr bool BPreshuffleQuant = false;
    static constexpr bool PreshuffleB = false;
    static constexpr ck_tile::index_t GroupSizeK = {self.config.get("group_size_k", 128)};"""

        elif self.kernel_name_prefix == "gemm_bquant":
            instance_code += f"""
    static constexpr bool APreshuffleQuant = false;
    static constexpr bool BPreshuffleQuant = {"true" if persistent in [True, "true"] else "false"};
    static constexpr bool PreshuffleB = false;
    static constexpr ck_tile::index_t GroupSizeK = {self.config.get("group_size_k", 128)};"""

        if self.kernel_name_prefix in [
            "gemm_universal",
            "gemm_preshuffle",
            "grouped_gemm",
            "mx_gemm",
            "batched_gemm",
        ]:
            instance_code += f"""
    static constexpr bool UsePersistentKernel = {"true" if persistent in [True, "true"] else "false"};
    static constexpr bool UseStructuredSparsity = false;
    static constexpr ck_tile::index_t NumWaveGroups = 1;"""

            if self.kernel_name_prefix == "gemm_preshuffle":
                instance_code += f"""
    static constexpr bool Preshuffle = {"true" if pipeline in GEMM_PACKED_B_PIPELINES else "false"};
    static constexpr bool PermuteN = Preshuffle && {"true" if self.config.get("permute_n") else "false"};"""
            elif self.kernel_name_prefix == "mx_gemm":
                instance_code += f"""
    static constexpr bool Preshuffle = {"true" if pipeline == "weight_preshuffle" else "false"};
    // Host B reshuffling uses the native MX configuration interface.
    static constexpr ck_tile::index_t N_Warp_Tile = WarpTileN;
    static constexpr ck_tile::index_t K_Warp_Tile = WarpTileK;
    static constexpr ck_tile::index_t BContiguousItemsPerAccess =
        std::is_same_v<BDataType, ck_tile::pk_fp4_t> ? 32 : 16;
    // gfx12 shuffle_b: the MX weight-preshuffle interleaved per-lane K layout.
    static constexpr bool BPreshuffleLaneInterleavedK = true;"""
            else:
                instance_code += """
    static constexpr bool Preshuffle = false;"""

        return instance_code

    def populate_initialization(self, base_pipeline_map, pipeline):
        # Tile Shape
        if self.kernel_name_prefix in [
            "gemm_multi_d",
            "batched_gemm",
            "gemm_aquant",
            "gemm_bquant",
            "gemm_abquant",
        ]:
            instance_code = """

    // Tile shape
    using TileShape = ck_tile::TileGemmShape<
        ck_tile::sequence<TileM, TileN, TileK>,
        ck_tile::sequence<WarpPerBlock_M, WarpPerBlock_N, WarpPerBlock_K>,
        ck_tile::sequence<WarpTileM, WarpTileN, WarpTileK>>;"""

        elif self.kernel_name_prefix in [
            "gemm_universal",
            "gemm_preshuffle",
            "grouped_gemm",
            "mx_gemm",
            "batched_gemm",
        ]:
            instance_code = """

    // Tile shape
    using TileShape = ck_tile::TileGemmShape<
        ck_tile::sequence<TileM, TileN, TileK>,
        ck_tile::sequence<WarpPerBlock_M, WarpPerBlock_N, WarpPerBlock_K>,
        ck_tile::sequence<WarpTileM, WarpTileN, WarpTileK>,
        false, false>;"""

        # Tile partitioner. comp_tdm_v3 walks the output tiles in plain row-major
        # order (tile id -> (id / NBlocks, id % NBlocks)), the raster of the
        # rocKE kernel it ports; GemmTile2DPartitioner gives the same order but
        # does not build with GemmKernel outside cluster launch.
        if pipeline == _validation_utils.GEMM_TDM_V3_PIPELINE:
            instance_code += """

    // Tile partitioner (plain row-major raster)
    using TilePartitioner = ck_tile::GemmTile1DPartitioner<TileShape>;"""
        else:
            instance_code += """

    // Tile partitioner
    using TilePartitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<TileShape, 8, 4>;"""

        # Traits
        if self.kernel_name_prefix == "gemm_aquant":
            instance_code += """

    // Quantization group size
    using QuantGroupSize = ck_tile::QuantGroupShape<ck_tile::sequence<1, 1, GroupSizeK>>;

    // Traits
    using Traits = ck_tile::TileGemmQuantTraits<
        kPadM, kPadN, kPadK,
        APreshuffleQuant,
        BPreshuffleQuant,
        PreshuffleB,
        ALayout, BLayout, CLayout,
        ck_tile::QuantType::AQuantGrouped,
        AQLayout>;"""

        elif self.kernel_name_prefix == "gemm_bquant":
            instance_code += """

    // Quantization group size
    using QuantGroupSize = ck_tile::QuantGroupShape<ck_tile::sequence<1, 1, GroupSizeK>>;

    // Traits
    using Traits = ck_tile::TileGemmQuantTraits<
        kPadM, kPadN, kPadK,
        APreshuffleQuant,
        BPreshuffleQuant,
        PreshuffleB,
        ALayout, BLayout, CLayout,
        ck_tile::QuantType::BQuantGrouped,
        BQLayout>;"""

        elif self.kernel_name_prefix == "gemm_multi_d":
            instance_code += """

    // Traits
    using Traits = ck_tile::TileGemmTraits<kPadM, kPadN, kPadK, ALayout, BLayout, CLayout>;"""
        elif self.kernel_name_prefix == "gemm_preshuffle":
            instance_code += """

    // Traits
    using Traits = ck_tile::TileGemmTraits<kPadM, kPadN, kPadK, ALayout, BLayout, CLayout, NumWaveGroups>;"""

        # Pipeline problem
        if self.kernel_name_prefix in ["gemm_aquant", "gemm_bquant"]:
            instance_code += """

    // Pipeline problem (base, for hot loop detection)
    using GemmPipelineProblem = ck_tile::GemmPipelineProblemBase<
        ADataType,
        BDataType,
        AccDataType,
        TileShape,
        Traits,
        BDataType>;"""

        elif self.kernel_name_prefix in ["gemm_preshuffle", "gemm_multi_d"]:
            instance_code += """

    // Pipeline problem
    using GemmPipelineProblem = ck_tile::GemmPipelineProblem<
        ADataType,
        BDataType,
        AccDataType,
        TileShape,
        Traits>;"""

        # Base pipeline for hot loop detection
        if self.kernel_name_prefix == "gemm_preshuffle":
            instance_code += f"""

    // Base pipeline for hot loop detection
    using BaseGemmPipeline = {base_pipeline_map.get(pipeline, "ck_tile::BaseWeightPreshufflePipelineAGmemBGmemCRegV2")}<GemmPipelineProblem>;"""

        elif self.kernel_name_prefix in ["gemm_multi_d", "gemm_aquant", "gemm_bquant"]:
            instance_code += f"""

    // Base pipeline for hot loop detection
    using BaseGemmPipeline = {lookup_pipeline(base_pipeline_map, pipeline)}<GemmPipelineProblem>;"""

        return instance_code

    def populate_launch(
        self,
        scheduler_type_map,
        scheduler,
        pipeline_impl_map,
        pipeline,
        epilogue,
        k_block_per_cu,
        persistent_or_preshuffle_quant,
    ):
        if self.kernel_name_prefix == "gemm_aquant":
            return self._populate_launch_aquant(
                scheduler_type_map,
                scheduler,
                pipeline_impl_map,
                pipeline,
                epilogue,
                k_block_per_cu,
            )

        if self.kernel_name_prefix == "gemm_bquant":
            return self._populate_launch_bquant(
                scheduler_type_map,
                scheduler,
                pipeline_impl_map,
                pipeline,
                epilogue,
                k_block_per_cu,
            )

        # Function Signature
        if self.kernel_name_prefix == "gemm_multi_d":
            instance_code = """

    // Launch function
    static float launch(const ck_tile::GemmMultiDHostArgs<DsDataType::size()>&  args, const ck_tile::stream_config& stream) {"""
        elif self.kernel_name_prefix in ["gemm_universal", "gemm_preshuffle"]:
            instance_code = """

    // Launch function
    static float launch(const ck_tile::GemmHostArgs& args, const ck_tile::stream_config& stream) {"""
        elif self.kernel_name_prefix == "batched_gemm":
            instance_code = """

    // Launch function
    static float launch(const ck_tile::BatchedGemmHostArgs& args, const ck_tile::stream_config& stream) {"""
        elif self.kernel_name_prefix == "grouped_gemm":
            instance_code = """

    // Launch function
    static float launch(const std::vector<ck_tile::GroupedGemmHostArgs<>>& gemm_descs,
                        const ck_tile::stream_config& stream,
                        void* kargs_ptr) {"""
        elif self.kernel_name_prefix == "mx_gemm":
            instance_code = """

    // Launch function
    static float launch(const MxGemmHostArgs& args, const ck_tile::stream_config& stream) {"""

        if self.kernel_name_prefix == "gemm_preshuffle" and pipeline in (
            "comp_tdm",
            "comp_tdm_v2",
        ):
            instance_code += """
        if (args.k_batch != 1 || args.N % TileN != 0 || args.K % TileK != 0) {
            throw std::runtime_error("Compute TDM requires complete N/K tiles and k_batch=1");
        }
"""

        # Scheduler initialization
        if self.kernel_name_prefix in [
            "gemm_preshuffle",
            "gemm_multi_d",
            "batched_gemm",
        ]:
            instance_code += f"""

        constexpr auto scheduler = {scheduler_type_map.get(scheduler)};"""

        # Problem Initialization
        if self.kernel_name_prefix == "gemm_preshuffle":
            instance_code += """

        using UniversalGemmProblem = ck_tile::UniversalGemmPipelineProblem<
                ADataType,
                BDataType,
                AccDataType,
                TileShape,
                ck_tile::TileGemmUniversalTraits<kPadM, kPadN, kPadK, DoubleSmemBuffer,
                                                ALayout, BLayout, CLayout, TransposeC,
                                                UseStructuredSparsity, UsePersistentKernel,
                                            NumWaveGroups, Preshuffle>,
                scheduler>;"""
        elif self.kernel_name_prefix == "batched_gemm":
            instance_code += """

        using GemmUniversalTraits = ck_tile::TileGemmUniversalTraits<
                kPadM,
                kPadN,
                kPadK,
                DoubleSmemBuffer,
                ALayout,
                BLayout,
                CLayout,
                TransposeC>;

        using UniversalGemmProblem = ck_tile::UniversalGemmPipelineProblem<
                ADataType,
                BDataType,
                AccDataType,
                TileShape,
                GemmUniversalTraits,
                scheduler>;"""
        elif self.kernel_name_prefix == "gemm_multi_d":
            instance_code += """

        using UniversalGemmProblem = ck_tile::UniversalGemmPipelineProblem<
                ADataType,
                BDataType,
                AccDataType,
                TileShape,
                ck_tile::TileGemmUniversalTraits<kPadM, kPadN, kPadK, DoubleSmemBuffer,
                                                ALayout, BLayout, CLayout, TransposeC>,
                scheduler>;"""

        # GemmPipeline
        if self.kernel_name_prefix in [
            "gemm_preshuffle",
            "gemm_multi_d",
            "batched_gemm",
        ]:
            instance_code += f"""

        using GemmPipeline = {lookup_pipeline(pipeline_impl_map, pipeline)}<UniversalGemmProblem>;
        static_assert(kRequiresGfx125 == ck_tile::pipeline_requires_gfx125_v<GemmPipeline>,
                      "kRequiresGfx125 must match the pipeline's gfx125 requirement");"""

        # Scheduler initialization
        if self.kernel_name_prefix in ["gemm_universal", "grouped_gemm", "mx_gemm"]:
            instance_code += f"""
        constexpr auto scheduler = {scheduler_type_map.get(scheduler)};"""

        # UniversalGemmProblem
        if self.kernel_name_prefix in ["gemm_universal", "grouped_gemm", "mx_gemm"]:
            problem_type = (
                "MxGemmPipelineProblem"
                if self.kernel_name_prefix == "mx_gemm"
                else "UniversalGemmPipelineProblem"
            )
            instance_code += f"""

        using UniversalGemmProblem = ck_tile::{problem_type}<
            ADataType,
            BDataType,
            AccDataType,
            TileShape,
            ck_tile::TileGemmUniversalTraits<kPadM, kPadN, kPadK, DoubleSmemBuffer,
                                            ALayout, BLayout, CLayout, TransposeC,
                                            UseStructuredSparsity, UsePersistentKernel,
                                            NumWaveGroups, Preshuffle>,
            scheduler>;"""

        # GemmPipeline
        if self.kernel_name_prefix in ["gemm_universal", "grouped_gemm", "mx_gemm"]:
            instance_code += f"""

        using GemmPipeline = {lookup_pipeline(pipeline_impl_map, pipeline)}<UniversalGemmProblem>;
        static_assert(kRequiresGfx125 == ck_tile::pipeline_requires_gfx125_v<GemmPipeline>,
                      "kRequiresGfx125 must match the pipeline's gfx125 requirement");"""

        # Epilogue
        instance_code += self.populate_epilogue(epilogue, pipeline)

        # Kernel type
        if self.kernel_name_prefix == "gemm_multi_d":
            instance_code += """

        // Kernel type
        using GemmKernelMultiD = ck_tile::GemmKernelMultiD<TilePartitioner, GemmPipeline, GemmEpilogue>;

        // Kernel arguments
        auto kargs = GemmKernelMultiD::MakeKernelArgs(args);

        if (!GemmKernelMultiD::IsSupportedArgument(kargs)) {
            throw std::runtime_error("Wrong! Arguments not supported! Skipping gemm!");
        }

        // Get grid and block sizes
        const dim3 grids = GemmKernelMultiD::GridSize(args.M, args.N, args.k_batch);
        const dim3 blocks = GemmKernelMultiD::BlockSize();

        if(stream.log_level_ > 0) {
            std::cout << "Launching kernel with args: " << GemmKernelMultiD::GetName() << '\\n'
                        << "grid: {" << grids.x << ", " << grids.y << ", " << grids.z << "}"
                        << ", blocks: {" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}"
                        << std::endl;
        }"""

            instance_code += f"""
        // Launch kernel
        constexpr int kBlockPerCu = {k_block_per_cu};
        float ave_time = ck_tile::launch_kernel(
            stream,
            ck_tile::make_kernel<kBlockPerCu>(GemmKernelMultiD{{}}, grids, blocks, 0, kargs));

        return ave_time;
    }}
}};
"""

        elif self.kernel_name_prefix in ["gemm_universal", "gemm_preshuffle"]:
            persistent_check = (
                "static_assert(GemmKernel::UniversalGemmKernel::PersistentKernel == UsePersistentKernel, "
                '"Pipeline and launch disagree on persistent mode");'
                if self.kernel_name_prefix == "gemm_preshuffle"
                else ""
            )
            instance_code += f"""

        // Kernel type
        using GemmKernel = ck_tile::GemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;

        {persistent_check}

        // Kernel arguments
        auto kargs = GemmKernel::MakeKernelArgs(args);{self._tdm_k_batch_guard(pipeline, epilogue)}

        if (!GemmKernel::IsSupportedArgument(kargs)) {{
            throw std::runtime_error("Wrong! Arguments not supported! Skipping gemm!");
        }}

        // Get grid and block sizes
        const dim3 grids = {"GemmKernel::MaxOccupancyGridSize(stream)" if persistent_or_preshuffle_quant in [True, "true"] else "GemmKernel::GridSize(args.M, args.N, args.k_batch)"};
        const dim3 blocks = GemmKernel::BlockSize();

        if(stream.log_level_ > 0) {{
            std::cout << "Launching kernel with args: " << GemmKernel::GetName() << '\\n'
                        << "grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                        << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                        << std::endl;
        }}"""

            instance_code += f"""
        // Launch kernel
        constexpr int kBlockPerCu = {k_block_per_cu};
        float ave_time = ck_tile::launch_kernel(
            stream,
            ck_tile::make_kernel<kBlockPerCu>(GemmKernel{{}}, grids, blocks, 0, kargs));

        return ave_time;
    }}
}};
"""

        elif self.kernel_name_prefix == "batched_gemm":
            instance_code += f"""

        // Kernel type
        using GemmKernel = ck_tile::BatchedGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;

        // Kernel arguments
        auto kargs = GemmKernel::MakeKernelArgs(args);{self._tdm_k_batch_guard(pipeline, epilogue)}

        if (!GemmKernel::IsSupportedArgument(kargs)) {{
            throw std::runtime_error("Wrong! Arguments not supported! Skipping gemm!");
        }}

        // Get grid and block sizes
        const dim3 grids = GemmKernel::GridSize(args.M, args.N, args.k_batch, args.batch_count);
        const dim3 blocks = GemmKernel::BlockSize();

        if(stream.log_level_ > 0) {{
            std::cout << "Launching kernel with args: " << GemmKernel::GetName() << '\\n'
                        << "shape: " << TileShape::GetName() << '\\n'
                        << "pipeline: " << GemmPipeline::GetName() << '\\n'
                        << "grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                        << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                        << std::endl;
        }}"""

            instance_code += f"""
        // Launch kernel
        constexpr int kBlockPerCu = {k_block_per_cu};
        float ave_time = ck_tile::launch_kernel(
            stream,
            ck_tile::make_kernel<kBlockPerCu>(GemmKernel{{}}, grids, blocks, 0, kargs));

        return ave_time;
    }}
}};
"""

        elif self.kernel_name_prefix == "grouped_gemm":
            instance_code += f"""

        // Kernel type
        using Kernel = ck_tile::GroupedGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;

        // Kernel arguments
        auto kargs = Kernel::MakeKargs(gemm_descs);
        if(!Kernel::IsSupportedArgument(kargs)) {{
            throw std::runtime_error("Wrong! Arguments not supported! Skipping grouped gemm!");
        }}

        // Get grid and block sizes
        const dim3 grids = {"Kernel::MaxOccupancyGridSize(stream)" if persistent_or_preshuffle_quant in [True, "true"] else "dim3(kargs.empty() ? 0 : kargs.back().block_end, 1, 1)"};
        const dim3 blocks = Kernel::BlockSize();

        HIP_CHECK_ERROR(hipMemcpyWithStream(kargs_ptr,
                                            kargs.data(),
                                            kargs.size() * sizeof(ck_tile::GemmTransKernelArg<>),
                                            hipMemcpyHostToDevice,
                                            stream.stream_id_));

        if(stream.log_level_ > 0) {{
            std::cout << "Launching kernel: " << Kernel::GetName() << " with args:"
                      << " grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                      << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                      << std::endl;
        }}

        // Launch kernel
        constexpr int kBlockPerCu = {k_block_per_cu};
        float ave_time = ck_tile::launch_kernel(
            stream,
            ck_tile::make_kernel<kBlockPerCu>(Kernel{{}}, grids, blocks, 0,
                ck_tile::cast_pointer_to_constant_address_space(kargs_ptr),
                kargs.size()));

        return ave_time;
    }}
}};
"""
        elif self.kernel_name_prefix == "mx_gemm":
            instance_code += f"""

        // Kernel type
        using Kernel = ck_tile::MxGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;

        // Kernel arguments
        auto kargs = Kernel::MakeKernelArgs(args);

        if(!Kernel::IsSupportedArgument(kargs)) {{
            throw std::runtime_error("Wrong! Arguments not supported! Skipping mx gemm!");
        }}

        // Get grid and block sizes
        const dim3 grids = Kernel::GridSize(args.M, args.N, args.k_batch);
        const dim3 blocks = Kernel::BlockSize();

        if(stream.log_level_ > 0) {{
            std::cout << "Launching kernel: " << KERNEL_NAME
                      << " grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                      << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                      << std::endl;
        }}

        // Launch kernel
        constexpr int kBlockPerCu = {k_block_per_cu};
        float ave_time = ck_tile::launch_kernel(
            stream,
            ck_tile::make_kernel<kBlockPerCu>(Kernel{{}}, grids, blocks, 0, kargs));

        return ave_time;
    }}
}};
"""
        return instance_code

    def _populate_launch_aquant(
        self,
        scheduler_type_map,
        scheduler,
        pipeline_impl_map,
        pipeline,
        epilogue,
        k_block_per_cu,
    ):
        """Generate the complete launch function for AQuant kernels."""
        instance_code = """

    // Launch function
    static float launch(const ck_tile::QuantGemmHostArgs& args, const ck_tile::stream_config& stream) {

        // Hot loop detection
        const ck_tile::index_t K_split = ck_tile::integer_least_multiple(args.K, TileShape::kK);
        const ck_tile::index_t num_loop = TilePartitioner::GetLoopNum(K_split);
        const bool has_hot_loop = BaseGemmPipeline::BlockHasHotloop(num_loop);
        const ck_tile::TailNumber tail_num = BaseGemmPipeline::GetBlockLoopTailNum(num_loop);"""

        instance_code += f"""

        const auto Run = [&](const auto has_hot_loop_, const auto tail_number_) {{
            constexpr bool has_hot_loop_v = has_hot_loop_.value;
            constexpr auto tail_number_v = tail_number_.value;

            // Full pipeline problem with hot loop and tail number
            using PipelineProblem = ck_tile::GemmAQuantPipelineProblem<
                ADataType,
                AQDataType,
                BDataType,
                AccDataType,
                TileShape,
                Traits,
                QuantGroupSize,
                TransposeC,
                BDataType,
                {scheduler_type_map.get(scheduler)},
                has_hot_loop_v,
                tail_number_v>;

            using GemmPipeline = {pipeline_impl_map.get(pipeline)}<PipelineProblem>;"""

        instance_code += """

            // Epilogue"""
        if epilogue == "cshuffle":
            instance_code += self.populate_cshuffle_gemm_aquant()
        else:
            instance_code += self.populate_default_gemm_aquant()

        instance_code += f"""

            // Kernel type
            using Kernel = ck_tile::QuantGemmKernel<
                TilePartitioner, GemmPipeline, GemmEpilogue,
                ck_tile::QuantType::AQuantGrouped>;

            // Kernel arguments
            auto kargs = Kernel::MakeKernelArgs(args);

            if (!Kernel::IsSupportedArgument(kargs)) {{
                throw std::runtime_error("Unsupported kernel arguments; skipping GEMM launch.");
            }}

            // Get grid and block sizes
            const dim3 grids = Kernel::GridSize(args.M, args.N, args.k_batch);
            const dim3 blocks = Kernel::BlockSize();

            if(stream.log_level_ > 0) {{
                std::cout << "Launching kernel: " << Kernel::GetName() << '\\n'
                          << "grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                          << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                          << std::endl;
            }}

            // Launch kernel
            constexpr int kBlockPerCu = {k_block_per_cu};
            float ave_time = ck_tile::launch_kernel(
                stream,
                ck_tile::make_kernel<kBlockPerCu>(Kernel{{}}, grids, blocks, 0, kargs));

            return ave_time;
        }};
        return BaseGemmPipeline::TailHandler(Run, has_hot_loop, tail_num);
    }}
}};
"""
        return instance_code

    def _populate_launch_bquant(
        self,
        scheduler_type_map,
        scheduler,
        pipeline_impl_map,
        pipeline,
        epilogue,
        k_block_per_cu,
    ):
        """Generate the complete launch function for BQuant kernels."""
        instance_code = """

    // Launch function
    static float launch(const ck_tile::QuantGemmHostArgs& args, const ck_tile::stream_config& stream) {

        // Hot loop detection
        const ck_tile::index_t K_split = ck_tile::integer_least_multiple(args.K, TileShape::kK);
        const ck_tile::index_t num_loop = TilePartitioner::GetLoopNum(K_split);
        const bool has_hot_loop = BaseGemmPipeline::BlockHasHotloop(num_loop);
        const ck_tile::TailNumber tail_num = BaseGemmPipeline::GetBlockLoopTailNum(num_loop);"""

        instance_code += f"""

        const auto Run = [&](const auto has_hot_loop_, const auto tail_number_) {{
            constexpr bool has_hot_loop_v = has_hot_loop_.value;
            constexpr auto tail_number_v = tail_number_.value;

            // Full pipeline problem with hot loop and tail number
            using PipelineProblem = ck_tile::GemmBQuantPipelineProblem<
                ADataType,
                BDataType,
                BQDataType,
                AccDataType,
                TileShape,
                Traits,
                QuantGroupSize,
                ADataType,
                {scheduler_type_map.get(scheduler)},
                has_hot_loop_v,
                tail_number_v>;

            using GemmPipeline = {pipeline_impl_map.get(pipeline)}<PipelineProblem>;"""

        instance_code += """

            // Epilogue"""
        if epilogue == "cshuffle":
            instance_code += self.populate_cshuffle_gemm_bquant()
        else:
            instance_code += self.populate_default_gemm_bquant()

        instance_code += f"""

            // Kernel type
            using Kernel = ck_tile::QuantGemmKernel<
                TilePartitioner, GemmPipeline, GemmEpilogue,
                ck_tile::QuantType::BQuantGrouped>;

            // Kernel arguments
            auto kargs = Kernel::MakeKernelArgs(args);

            if (!Kernel::IsSupportedArgument(kargs)) {{
                throw std::runtime_error("Unsupported kernel arguments; skipping GEMM launch.");
            }}

            // Get grid and block sizes
            const dim3 grids = Kernel::GridSize(args.M, args.N, args.k_batch);
            const dim3 blocks = Kernel::BlockSize();

            if(stream.log_level_ > 0) {{
                std::cout << "Launching kernel: " << Kernel::GetName() << '\\n'
                          << "grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                          << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                          << std::endl;
            }}

            // Launch kernel
            constexpr int kBlockPerCu = {k_block_per_cu};
            float ave_time = ck_tile::launch_kernel(
                stream,
                ck_tile::make_kernel<kBlockPerCu>(Kernel{{}}, grids, blocks, 0, kargs));

            return ave_time;
        }};
        return BaseGemmPipeline::TailHandler(Run, has_hot_loop, tail_num);
    }}
}};
"""
        return instance_code

    def populate_epilogue(self, epilogue, pipeline=None):
        instance_code = """

        // Epilogue
        """

        _check_tdm_epilogue(pipeline, epilogue, self.kernel_name_prefix)
        double_smem = pipeline in DOUBLE_SMEM_EPILOGUE_PIPELINES

        staged = epilogue == TDM_STAGED_EPILOGUE
        if epilogue in TDM_EPILOGUES and self.kernel_name_prefix in [
            "gemm_universal",
            "gemm_preshuffle",
        ]:
            instance_code += self.populate_tdm_gemm_universal(staged)
        elif epilogue in TDM_EPILOGUES and self.kernel_name_prefix == "batched_gemm":
            instance_code += self.populate_tdm_batched_gemm(staged)
        elif epilogue == "tdm" and self.kernel_name_prefix == "mx_gemm":
            instance_code += self.populate_cshuffle_mx_gemm(tdm=True)
        elif epilogue in TDM_EPILOGUES:
            raise ValueError(
                f"{self.kernel_name_prefix} does not support the {epilogue} epilogue"
            )
        elif epilogue == "cshuffle":
            if self.kernel_name_prefix in ["gemm_universal", "grouped_gemm"]:
                instance_code += self.populate_cshuffle_gemm_universal(double_smem)
            elif self.kernel_name_prefix == "batched_gemm":
                instance_code += self.populate_cshuffle_batched_gemm(double_smem)
            elif self.kernel_name_prefix == "gemm_multi_d":
                instance_code += self.populate_cshuffle_gemm_multi_d()
            elif self.kernel_name_prefix == "gemm_preshuffle":
                instance_code += self.populate_cshuffle_gemm_preshuffle()
            elif self.kernel_name_prefix == "mx_gemm":
                instance_code += self.populate_cshuffle_mx_gemm(pipeline=pipeline)
        else:  # default epilogue
            if self.kernel_name_prefix in [
                "gemm_universal",
                "grouped_gemm",
                "batched_gemm",
            ]:
                instance_code += self.populate_default_gemm_universal()
            elif self.kernel_name_prefix == "gemm_multi_d":
                instance_code += self.populate_default_gemm_multi_d()
            elif self.kernel_name_prefix == "gemm_preshuffle":
                instance_code += self.populate_default_gemm_preshuffle()
            elif self.kernel_name_prefix == "mx_gemm":
                raise ValueError("MX GEMM currently supports only cshuffle epilogue")
            elif self.kernel_name_prefix == "gemm_aquant":
                instance_code += self.populate_default_gemm_aquant()

        return instance_code

    def _double_smem_epilogue_tail(self, legacy_tail, open_tail, double_smem):
        """Close a CShuffleEpilogueProblem argument list.

        Legacy pipelines keep their exact argument list (legacy_tail). The
        gfx1250 async/TDM pipelines continue it (open_tail) with the default
        FixedVectorSize/VectorSizeC/BlockedXDLN_PerWarp values followed by
        DoubleSmemBuffer, matching the dispatcher codegen.
        """
        if not double_smem:
            return legacy_tail
        return (
            open_tail
            + """
            false,                       // FixedVectorSize_
            1,                           // VectorSizeC_
            1,                           // BlockedXDLN_PerWarp_
            DoubleSmemBuffer>;           // DoubleSmemBuffer_"""
        )

    def _populate_tdm_epilogue(
        self, m_per_block, n_per_block, transpose_c, num_wave_groups, staged=False
    ):
        # tdmstaged: one M iteration per slab, as many slab buffers as fit in the
        # pipeline's LDS (TdmEpilogueStagedForPipeline).
        epilogue_type = (
            "ck_tile::TdmEpilogueStagedForPipeline<EpilogueProblem, 1, GemmPipeline>"
            if staged
            else "ck_tile::TdmEpilogue<EpilogueProblem>"
        )
        return f"""
        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            {m_per_block},  // kM_
            {n_per_block},  // kN_
            WarpPerBlock_M,              // MWave_
            WarpPerBlock_N,              // NWave_
            WarpTileM,                   // MPerXdl_
            WarpTileN,                   // NPerXdl_
            WarpTileK,                   // KPerXdl_
            {transpose_c},  // isCTransposed_
            {num_wave_groups},  // kNumWaveGroups_
            false,                       // FixedVectorSize_
            1,                           // VectorSizeC_
            1,                           // BlockedXDLN_PerWarp_
            DoubleSmemBuffer>;           // DoubleSmemBuffer_

        using GemmEpilogue = {epilogue_type};"""

    def populate_tdm_gemm_universal(self, staged=False):
        return self._populate_tdm_epilogue(
            "TileM", "TileN", "TransposeC", "NumWaveGroups", staged
        )

    def populate_tdm_batched_gemm(self, staged=False):
        return self._populate_tdm_epilogue(
            "TilePartitioner::MPerBlock",
            "TilePartitioner::NPerBlock",
            "UniversalGemmProblem::TransposeC",
            "1",
            staged,
        )

    def populate_cshuffle_gemm_universal(self, double_smem=False):
        epilogue_tail = self._double_smem_epilogue_tail(
            "NumWaveGroups>;              // kNumWaveGroups_",
            "NumWaveGroups,               // kNumWaveGroups_",
            double_smem,
        )
        instance_code = f"""
        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TileM,  // kM_
            TileN,  // kN_
            WarpPerBlock_M,              // MWave_
            WarpPerBlock_N,              // NWave_
            WarpTileM,                   // MPerXdl_
            WarpTileN,                   // NPerXdl_
            WarpTileK,                   // KPerXdl_
            TransposeC,                  // isCTransposed_
            {epilogue_tail}

        using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_batched_gemm(self, double_smem=False):
        epilogue_tail = self._double_smem_epilogue_tail(
            "UniversalGemmProblem::TransposeC>;",
            "UniversalGemmProblem::TransposeC,\n            1,                           // kNumWaveGroups_",
            double_smem,
        )
        instance_code = f"""
        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TilePartitioner::MPerBlock,
            TilePartitioner::NPerBlock,
            WarpPerBlock_M,
            WarpPerBlock_N,
            WarpTileM,
            WarpTileN,
            WarpTileK,
            {epilogue_tail}

        using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_gemm_multi_d(self):
        instance_code = """
        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
            ADataType,
            BDataType,
            DsDataType,
            AccDataType,
            CDataType,
            DsLayout,
            CLayout,
            ElementWiseFn,
            TileM,  // kM_
            TileN,  // kN_
            WarpPerBlock_M,              // MWave_
            WarpPerBlock_N,              // NWave_
            WarpTileM,                   // MPerXdl_
            WarpTileN,                   // NPerXdl_
            WarpTileK,                   // KPerXdl_
            TransposeC>;                  // isCTransposed_

        using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_gemm_preshuffle(self):
        # Match the native preshuffle example's output permutation. The old
        # trailing PermuteN argument now occupies BlockedXDLN_PerWarp, where
        # false becomes zero and causes a compile-time division by zero.
        permute_n = self.config.get("permute_n", False)
        epilogue = "PermuteNEpilogue" if permute_n else "CShuffleEpilogue"
        tail = "TransposeC" if permute_n else "TransposeC, NumWaveGroups"
        instance_code = f"""
        using EpilogueProblem = ck_tile::{epilogue}Problem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TileM,  // kM_
            TileN,  // kN_
            WarpPerBlock_M,              // MWave_
            WarpPerBlock_N,              // NWave_
            WarpTileM,                   // MPerXdl_
            WarpTileN,                   // NPerXdl_
            WarpTileK,                   // KPerXdl_
            {tail}>;

        using GemmEpilogue = ck_tile::{epilogue}<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_mx_gemm(self, tdm=False, pipeline=None):
        wave32_async = not tdm and self.gpu_target.split(":")[0] == "gfx1250"
        extra = (
            (
                ", AccDataType, CDataType, "
                + ("true" if pipeline == "comp_async_eight_waves" else "false")
            )
            if wave32_async
            else ""
        )
        instance_code = f"""
        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TilePartitioner::MPerBlock,
            TilePartitioner::NPerBlock,
            WarpPerBlock_M,
            WarpPerBlock_N,
            WarpTileM,
            WarpTileN,
            WarpTileK,
            TransposeC,
            1,         // NumWaveGroups
            {"true" if wave32_async else "false"},     // FixedVectorSize_
            1,         // VectorSizeC_
            Preshuffle ? 2 : 1, // BlockedXDLNPerWarp
            {"true" if tdm else "false"},     // DoubleSmemBuffer_
            ADataType, // AComputeDataType
            BDataType, // BComputeDataType
            !Preshuffle{extra}>; // TilesPacked_

        using GemmEpilogue = ck_tile::{"TdmEpilogue" if tdm else "CShuffleEpilogue"}<EpilogueProblem>;"""
        return instance_code

    def populate_default_gemm_universal(self):
        instance_code = """
        using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TileM,  // kM_
            TileN,  // kN_
            kPadM,
            kPadN,
            WarpTileM,  // kMPerXdl_
            WarpTileN,  // kNPerXdl_
            WarpTileK,  // kKPerXdl_
            TransposeC>;  // isCTransposed_

        using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_default_gemm_multi_d(self):
        instance_code = """
        using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<
            ADataType,
            BDataType,
            DsDataType,
            AccDataType,
            CDataType,
            DsLayout,
            CLayout,
            ElementWiseFn,
            TileM,  // kM_
            TileN,  // kN_
            kPadM,
            kPadN,
            WarpTileM,  // kMPerXdl_
            WarpTileN,  // kNPerXdl_
            WarpTileK,  // kKPerXdl_
            TransposeC>;  // isCTransposed_

        using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_default_gemm_preshuffle(self):
        # Permuted B requires the matching N store order for either epilogue.
        if self.config.get("permute_n", False):
            return self.populate_cshuffle_gemm_preshuffle()
        instance_code = """
        using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<
            ADataType,
            BDataType,
            ck_tile::tuple<>,  // DsDataType
            AccDataType,
            CDataType,
            ck_tile::tuple<>,  // DsLayout
            CLayout,
            ck_tile::element_wise::PassThrough,
            TileM,  // kM_
            TileN,  // kN_
            kPadM,
            kPadN,
            WarpTileM,  // kMPerXdl_
            WarpTileN,  // kNPerXdl_
            WarpTileK,  // kKPerXdl_
            TransposeC>;  // isCTransposed_

        using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;"""
        return instance_code

    def _populate_launch_aquant(
        self,
        scheduler_type_map,
        scheduler,
        pipeline_impl_map,
        pipeline,
        epilogue,
        k_block_per_cu,
    ):
        instance_code = """

    // Launch function
    static float launch(const ck_tile::QuantGemmHostArgs& args, const ck_tile::stream_config& stream) {

        // Hot loop detection
        const ck_tile::index_t K_split = ck_tile::integer_least_multiple(args.K, TileShape::kK);
        const ck_tile::index_t num_loop = TilePartitioner::GetLoopNum(K_split);
        const bool has_hot_loop = BaseGemmPipeline::BlockHasHotloop(num_loop);
        const ck_tile::TailNumber tail_num = BaseGemmPipeline::GetBlockLoopTailNum(num_loop);"""

        instance_code += f"""

        const auto Run = [&](const auto has_hot_loop_, const auto tail_number_) {{
            constexpr bool has_hot_loop_v = has_hot_loop_.value;
            constexpr auto tail_number_v = tail_number_.value;

            // Full pipeline problem with hot loop and tail number
            using PipelineProblem = ck_tile::GemmAQuantPipelineProblem<
                ADataType,
                AQDataType,
                BDataType,
                AccDataType,
                TileShape,
                Traits,
                QuantGroupSize,
                TransposeC,
                BDataType,
                {scheduler_type_map.get(scheduler)},
                has_hot_loop_v,
                tail_number_v>;

            using GemmPipeline = {pipeline_impl_map.get(pipeline)}<PipelineProblem>;"""

        instance_code += """

            // Epilogue"""
        if epilogue == "cshuffle":
            instance_code += self.populate_cshuffle_gemm_aquant()
        else:
            instance_code += self.populate_default_gemm_aquant()

        instance_code += f"""

            // Kernel type
            using Kernel = ck_tile::QuantGemmKernel<
                TilePartitioner, GemmPipeline, GemmEpilogue,
                ck_tile::QuantType::AQuantGrouped>;

            // Kernel arguments
            auto kargs = Kernel::MakeKernelArgs(args);

            if (!Kernel::IsSupportedArgument(kargs)) {{
                throw std::runtime_error("Unsupported kernel arguments; skipping GEMM launch.");
            }}

            // Get grid and block sizes
            const dim3 grids = Kernel::GridSize(args.M, args.N, args.k_batch);
            const dim3 blocks = Kernel::BlockSize();

            if(stream.log_level_ > 0) {{
                std::cout << "Launching kernel: " << Kernel::GetName() << '\\n'
                          << "grid: {{" << grids.x << ", " << grids.y << ", " << grids.z << "}}"
                          << ", blocks: {{" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}}"
                          << std::endl;
            }}

            // Launch kernel
            constexpr int kBlockPerCu = {k_block_per_cu};
            float ave_time = ck_tile::launch_kernel(
                stream,
                ck_tile::make_kernel<kBlockPerCu>(Kernel{{}}, grids, blocks, 0, kargs));

            return ave_time;
        }};
        return BaseGemmPipeline::TailHandler(Run, has_hot_loop, tail_num);
    }}
}};
"""
        return instance_code

    def populate_default_gemm_aquant(self):
        instance_code = """
            using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<
                ADataType,
                BDataType,
                ck_tile::tuple<>,  // DsDataType
                AccDataType,
                CDataType,
                ck_tile::tuple<>,  // DsLayout
                CLayout,
                ck_tile::element_wise::PassThrough,
                TileM,  // kM_
                TileN,  // kN_
                kPadM,
                kPadN,
                WarpTileM,  // kMPerXdl_
                WarpTileN,  // kNPerXdl_
                WarpTileK,  // kKPerXdl_
                TransposeC>;  // isCTransposed_

            using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_gemm_aquant(self):
        instance_code = """
            using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
                ADataType,
                BDataType,
                ck_tile::tuple<>,  // DsDataType
                AccDataType,
                CDataType,
                ck_tile::tuple<>,  // DsLayout
                CLayout,
                ck_tile::element_wise::PassThrough,
                TileM,  // kM_
                TileN,  // kN_
                WarpPerBlock_M,  // MWave_
                WarpPerBlock_N,  // NWave_
                WarpTileM,  // kMPerXdl_
                WarpTileN,  // kNPerXdl_
                WarpTileK,  // kKPerXdl_
                TransposeC>;  // isCTransposed_

            using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_default_gemm_bquant(self):
        instance_code = """
            using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<
                ADataType,
                BDataType,
                ck_tile::tuple<>,  // DsDataType
                AccDataType,
                CDataType,
                ck_tile::tuple<>,  // DsLayout
                CLayout,
                ck_tile::element_wise::PassThrough,
                TileM,  // kM_
                TileN,  // kN_
                kPadM,
                kPadN,
                WarpTileM,  // kMPerXdl_
                WarpTileN,  // kNPerXdl_
                WarpTileK,  // kKPerXdl_
                TransposeC>;  // isCTransposed_

            using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;"""
        return instance_code

    def populate_cshuffle_gemm_bquant(self):
        instance_code = """
            using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<
                ADataType,
                BDataType,
                ck_tile::tuple<>,  // DsDataType
                AccDataType,
                CDataType,
                ck_tile::tuple<>,  // DsLayout
                CLayout,
                ck_tile::element_wise::PassThrough,
                TileM,  // kM_
                TileN,  // kN_
                WarpPerBlock_M,  // MWave_
                WarpPerBlock_N,  // NWave_
                WarpTileM,  // kMPerXdl_
                WarpTileN,  // kNPerXdl_
                WarpTileK,  // kKPerXdl_
                TransposeC>;  // isCTransposed_

            using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;"""
        return instance_code

    def _generate_cmake_individual_targets(self, kernel_list):
        """Generate CMake include file that creates individual targets"""
        cmake_code = f"""# Generated CMake file for individual {self.kernel_name_prefix} targets
        # Datatype: {self.datatype}, Layout: {self.layout}
        """

        for kernel_name, trait_combo, tile_config in kernel_list:
            # Format tile config for CMake function
            tile_str = self._format_tile_config_string(tile_config)
            trait_str = self._format_trait_combo_string(trait_combo)

            cmake_code += f'create_individual_{self.kernel_name_prefix}_target("{self.datatype}" "{self.layout}" "{trait_str}" "{tile_str}")\n'

        # Write CMake include file
        with open(
            self.working_path / f"{self.kernel_name_prefix}_individual_targets.cmake",
            "w",
        ) as f:
            f.write(cmake_code)
