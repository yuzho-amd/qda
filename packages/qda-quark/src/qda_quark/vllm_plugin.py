"""vLLM 0.27.1 native Quark INT4 loader, registered in every engine worker.

The checkpoint remains Quark. Only integer layout is adapted in GPU memory; no
observer, scale fitting, rounding or other quantization runs during serving.
Dense uses vLLM's Triton GEMM; MoE reuses its WNA16 execution/TP/EP machinery.
"""

from __future__ import annotations

import torch

from .export import unpack_awq


def pack_last(codes: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    return ((codes.reshape(*codes.shape[:-1], -1, 8) & 15) << shifts).sum(-1, dtype=torch.int32)


def is_w4a16(config: dict) -> bool:
    w = config.get("weight")
    return (
        isinstance(w, dict)
        and w.get("dtype") in ("int4", "uint4")
        and w.get("qscheme") == "per_group"
        and not w.get("is_dynamic")
        and not any(config.get(k) for k in ("input_tensors", "output_tensors", "bias"))
    )


def validate_weight(w: dict) -> tuple[int, bool]:
    group = w.get("group_size")
    sym = w.get("symmetric")
    if group not in (32, 64, 128) or w.get("ch_axis") not in (1, -1):
        raise ValueError("Quark W4A16 requires ch_axis=1, group_size in 32,64,128")
    if (w["dtype"], sym) not in (("int4", True), ("uint4", False)):
        raise ValueError("Quark W4A16 requires signed symmetric int4 or asymmetric uint4")
    return group, sym


def register() -> None:
    """Add the missing W4A16 branches, leaving existing Quark schemes intact."""
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

    if getattr(QuarkConfig, "_qda_native_w4a16", False):
        return
    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import triton_w4a16_gemm
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.quark.schemes.quark_scheme import QuarkScheme
    from vllm.model_executor.layers.quantization.quark.utils import should_ignore_layer
    from vllm.model_executor.parameter import GroupQuantScaleParameter, PackedvLLMParameter

    class QuarkW4A16(QuarkScheme):
        def __init__(self, w):
            self.group, self.symmetric = validate_weight(w)
            self.kernel = self  # expose the execution scheme to the KL kernel audit

        @classmethod
        def get_min_capability(cls):
            return 0

        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            weight_loader,
            **kwargs,
        ):
            k, n = input_size_per_partition, sum(output_partition_sizes)
            if k % self.group or any(size % 8 for size in output_partition_sizes):
                raise ValueError("Quark INT4 TP partitions must align with groups and 8 output channels")
            layer.register_parameter(
                "weight",
                PackedvLLMParameter(
                    data=torch.empty(k, n // 8, dtype=torch.int32),
                    input_dim=0,
                    output_dim=1,
                    packed_dim=1,
                    packed_factor=8,
                    weight_loader=weight_loader,
                ),
            )
            layer.register_parameter(
                "weight_scale",
                GroupQuantScaleParameter(
                    data=torch.empty(k // self.group, n, dtype=params_dtype),
                    input_dim=0,
                    output_dim=1,
                    weight_loader=weight_loader,
                ),
            )
            layer.register_parameter(
                "weight_zero_point",
                PackedvLLMParameter(
                    data=torch.empty(k // self.group, n // 8, dtype=torch.int32),
                    input_dim=0,
                    output_dim=1,
                    packed_dim=1,
                    packed_factor=8,
                    weight_loader=weight_loader,
                ),
            )

        def process_weights_after_loading(self, layer):
            q = unpack_awq(layer.weight.data)
            if self.symmetric:
                if layer.weight_zero_point.count_nonzero().item():
                    raise ValueError("signed Quark INT4 requires zero point 0")
                q = q ^ 8  # two's-complement -> offset binary, an exact integer relabeling
            layer.weight = torch.nn.Parameter(pack_last(q).contiguous(), requires_grad=False)
            layer.weight_zero_point = torch.nn.Parameter(
                pack_last(unpack_awq(layer.weight_zero_point.data)).contiguous(), requires_grad=False
            )
            layer.weight_scale = torch.nn.Parameter(layer.weight_scale.data.contiguous(), requires_grad=False)

        def apply_weights(self, layer, x, bias=None):
            y = triton_w4a16_gemm(
                x.reshape(-1, x.shape[-1]).contiguous(),
                layer.weight,
                layer.weight_scale,
                None if self.symmetric else layer.weight_zero_point,
                self.group,
            )
            if bias is not None:
                y.add_(bias)
            return y.reshape(*x.shape[:-1], y.shape[-1])

    scheme_original = QuarkConfig._get_scheme_from_config
    method_original = QuarkConfig.get_quant_method

    def mapper(self, hf_to_vllm_mapper):
        # Only module-name fields are name maps. algo_config is a list of dicts,
        # and global_quant_config/export contain metadata, not module names.
        self.quant_config = dict(self.quant_config)
        for key in ("layer_quant_config", "kv_cache_quant_config"):
            self.quant_config[key] = hf_to_vllm_mapper.apply_dict(self.quant_config.get(key, {}))
        self.quant_config["exclude"] = hf_to_vllm_mapper.apply_list(self.quant_config.get("exclude", []))
        self.kv_cache_group = hf_to_vllm_mapper.apply_list(self.kv_cache_group)

    def scheme(self, config, dynamic_mxfp4_quant=False):
        if is_w4a16(config):
            if self.pack_method != "reorder":
                raise ValueError("Quark W4A16 requires export.pack_method=reorder")
            return QuarkW4A16(config["weight"])
        return scheme_original(self, config, dynamic_mxfp4_quant)

    def method(self, layer, prefix):
        if isinstance(layer, RoutedExperts) and not should_ignore_layer(
            prefix,
            ignore=self.quant_config.get("exclude", []),
            fused_mapping=self.packed_modules_mapping,
            check_children=True,
        ):
            # Quark writes per-expert overrides. Resolve all three projections;
            # every expert in the bank must share the serving format.
            bank = prefix.removesuffix(".routed_experts")
            configs = [
                self._find_matched_config(f"{bank}.{e}.{proj}_proj", layer)
                for e in range(layer.moe_config.num_experts)
                for proj in ("gate", "up", "down")
            ]
            if configs and is_w4a16(configs[0]):
                if self.pack_method != "reorder" or any(c != configs[0] for c in configs):
                    raise ValueError("Quark W4A16 MoE requires reorder packing and one bank format")
                return make_moe_method(configs[0]["weight"], layer.moe_config)
        return method_original(self, layer, prefix)

    QuarkConfig._get_scheme_from_config = scheme
    QuarkConfig.get_quant_method = method
    QuarkConfig.apply_vllm_mapper = mapper
    QuarkConfig._qda_native_w4a16 = True


def make_moe_method(weight: dict, moe):
    # This class is vLLM serving infrastructure, not a quantization algorithm.
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (
        CompressedTensorsWNA16MoEMethod,
    )

    group, symmetric = validate_weight(weight)
    if not symmetric:
        raise ValueError("ROCm W4A16 MoE supports symmetric experts only")

    class QuarkW4A16MoEMethod(CompressedTensorsWNA16MoEMethod):
        def create_weights(self, layer, *args, **kwargs):
            original_loader = kwargs["weight_loader"]
            kwargs.setdefault("intermediate_size_full", self.moe.intermediate_size)
            super().create_weights(layer, *args, **kwargs)

            def loader(param, loaded_weight, weight_name, *a, **kw):
                # Relabel on the parameter's device (the GPU): a 35B MoE has ~30k expert tensors, and these small
                # integer ops on the CPU stall the load for tens of minutes once builds and engines share the host.
                if param.device.type != "cpu":
                    loaded_weight = loaded_weight.to(param.device, non_blocking=True)
                if "zero_point" in weight_name:
                    if loaded_weight.count_nonzero().item():
                        raise ValueError("signed Quark INT4 expert requires zero point 0")
                    return True if kw.get("return_success") else None
                if weight_name.endswith("_weight"):
                    loaded_weight = pack_last((unpack_awq(loaded_weight) ^ 8).t().contiguous())
                    weight_name += "_packed"
                elif "weight_scale" in weight_name:
                    loaded_weight = loaded_weight.t().contiguous()
                if self.is_transposed:
                    loaded_weight = loaded_weight.t().contiguous()
                return original_loader(param, loaded_weight, weight_name, *a, **kw)

            for stem in ("w13", "w2"):
                layer.register_parameter(stem + "_weight", layer._parameters.pop(stem + "_weight_packed"))
                layer.register_parameter(
                    stem + "_weight_zero_point", torch.nn.Parameter(torch.empty(0), requires_grad=False)
                )
                # These tensors are runtime workspaces, never required in a Quark checkpoint.
                for suffix in ("weight_shape", "weight_g_idx", "g_idx_sort_indices"):
                    del layer._parameters[stem + "_" + suffix]
            for param in layer.parameters(recurse=False):
                param.weight_loader = loader

        def process_weights_after_loading(self, layer):
            for stem in ("w13", "w2"):
                layer.register_parameter(stem + "_weight_packed", layer._parameters.pop(stem + "_weight"))
                del layer._parameters[stem + "_weight_zero_point"]
                layer.register_parameter(
                    stem + "_weight_g_idx",
                    torch.nn.Parameter(
                        torch.empty(0, device=layer.w13_weight_packed.device, dtype=torch.int32),
                        requires_grad=False,
                    ),
                )
            super().process_weights_after_loading(layer)

    return QuarkW4A16MoEMethod(
        QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group", group_size=group),
        None,
        moe,
    )
