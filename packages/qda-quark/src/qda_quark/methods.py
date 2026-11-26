"""AMD Quark's methods for W4A16 (int4 weight-only, per group), as :class:`~qda_quark.interface.MethodSpec` rows.

The table is the one source of the composition rules (``interface.check_order``), of the per-method checks
(:func:`method_problems`) and of the agent's method cards. Sources: ``quark/torch/quantization/config/config.py``
(config classes), ``algo_configs.py`` (per-model defaults), ``algorithm/api.py`` (dispatch, run in list order before
calibration) and the code review in ``1124_quark_as_qda_build/notes/quark_vs_llmc_modelopt.md`` (bugs B1-B5).
"""

from __future__ import annotations

import re
from typing import Any

from .interface import MethodSpec, Role

#: Quark W4A16 methods. `status != "ok"` rows are listed so the agent knows why they are not offered.
METHODS: dict[str, MethodSpec] = {
    m.name: m
    for m in (
        MethodSpec(
            "rtn",
            Role.SOLVER,
            doc="Round to nearest on Quark's min/max grid (`PerGroupMinMaxObserver`, `ScaledFakeQuantize`, ties to "
            "even): what Quark does at the end when no step wrote the codes. `steps: []` is the same. No "
            "calibration data, no settings; Quark has no error-minimising observer for per-group weights.",
        ),
        MethodSpec(
            "rotation",
            Role.TRANSFORM,
            doc="QuaRot R1: fold the residual norms' gains into their readers and rotate the residual stream by one "
            "Hadamard matrix, folded offline into every reader and writer (no runtime operator). Float64 products, "
            "written back in the model dtype. See methods/rot-hadamard-r1.md.",
            settings={
                "rotation_size": "the hidden width (default); a power-of-two divisor makes the rotation "
                "block-diagonal, 1 is the norm fold alone. Smaller blocks give the same group statistics",
            },
        ),
        MethodSpec(
            "autosmoothquant",
            Role.SMOOTHING,
            doc="Per-channel scale search (s = max|x|^a, ten exponents 0..0.9, scored by the inspected module's "
            "output error under min/max round-to-nearest of the scaled weights), folded into the producer; no clip "
            "and no rounding of its own: a solver or round-to-nearest follows. Before a rotation its norm scales "
            "cancel. See methods/cond-autosmoothquant.md.",
            settings={
                "compute_scale_loss": "MSE | MAE | RMSE (RMSE ranks as MSE). Quark's default is MSE for the dense "
                "preset and MAE for the routed-expert preset",
                "scaling_layers": "which producer -> consumers are smoothed. Quark's preset: the MLP only (dense: "
                "norm -> gate/up, up -> down; routed experts: up -> down). capability.md lists the other exact "
                "folds; `qda plan` refuses the rest. An attention group must be the first entry",
                "n_grid": "10, a constant of Quark's source; not a recipe setting",
            },
        ),
        MethodSpec(
            "awq",
            Role.SMOOTHING,
            quantizes=True,
            doc="AWQ: per-channel scale search (s = mean|x|^a, twenty exponents 0..0.95, no weight term), then a "
            "clip search on every quantized Linear except attention q/k (ten thresholds down to 0.55 of a group's "
            "absmax, on 512 tokens spread over the calibration set), then round-to-nearest. It writes the codes, "
            "so it is the last step. Each block is searched on float inputs. See methods/cond-awq.md.",
            settings={
                "scaling_layers": "which producer -> consumers are scaled (same rule as autosmoothquant); `[]` "
                "runs the clip search and rounding without any scaling",
                "n_grid": "scale search 20, clip search 20 with max shrink 0.5 on 512 tokens: constants of Quark's "
                "source; not recipe settings",
            },
        ),
        MethodSpec(
            "imatrix",
            Role.OBSERVER,
            alone=True,
            companions=("imatrix_apply",),
            doc="Collects E[x^2] of every module's input (float64) into a file; `imatrix_apply` then fits each "
            "group's scale by the importance-weighted search and Quark rounds to nearest. Runs as `imatrix, "
            "imatrix_apply` and nothing else: Quark refuses `imatrix_apply` beside any other algorithm. See "
            "methods/grid-weighted-scale.md.",
            settings={
                "min_rows": "16: a block whose calibration batch has fewer tokens is skipped (inert at usual "
                "sequence lengths; a value above seqlen leaves no statistics)",
                "output_path": "where the statistics go; default beside the checkpoint, one file per build",
            },
        ),
        MethodSpec(
            "imatrix_apply",
            Role.OBSERVER,
            status="companion",
            doc="`PerGroupWeightedObserver`: llama.cpp's importance-weighted scale search per group, kept only "
            "where it is not worse than min/max; only as the companion of `imatrix`.",
            settings={
                "imatrix_path": "the collector's output_path (set for you)",
                "require_all": "false: a module without statistics keeps min/max; true: the build fails",
            },
        ),
        MethodSpec(
            "gptq",
            Role.SOLVER,
            doc="GPTQ: column-wise rounding with error feedback through the inverse calibration Hessian. Group "
            "scales are fixed before the solve: min/max, or with importance_weighting the diag(H)-weighted search. "
            "Modules are solved pattern by pattern on inputs that include the earlier quantization; later blocks "
            "see the quantized earlier blocks. A module no token reached is rounded to nearest. See "
            "methods/grid-gptq.md.",
            settings={
                "damp_percent": "0.01: lambda = damp_percent * mean(diag H) added before the factorisation; more "
                "protects under-sampled modules and costs well-sampled ones",
                "desc_act": "true: solve columns in descending diag(H); groups and layout do not change",
                "importance_weighting": "null/false: min/max group scales; true: llama.cpp's weighted scale search "
                "with diag(H) as the weights, kept per group where it is not worse (see "
                "methods/grid-weighted-scale.md)",
                "block_size": "128: lazy-update block; speed only, the codes do not depend on it",
                "inside_layer_modules": "the Linears of a block the solver covers, as patterns: their order is the "
                "solve order and each pattern costs one replay of the block; `[\"proj*\"]`-style catch-alls "
                "solve everything on the same inputs",
            },
        ),
        MethodSpec(
            "gptaq",
            Role.SOLVER,
            doc="GPTAQ: GPTQ plus a correction for the error the earlier quantized layers already made (inputs of "
            "the quantized model against the float model, token for token; routing replayed on experts). alpha "
            "scales the correction: 0 is exactly GPTQ, 1 the exact correction on the calibration tokens. Min/max "
            "group scales only. Two forwards per sample per module pattern. See methods/grid-gptaq.md.",
            settings={
                "alpha": "0.25: strength of the input-error correction (finite, >= 0); large values fit the "
                "calibration tokens",
                "damp_percent": "0.01, as gptq",
                "desc_act": "true, as gptq",
                "block_size": "128; unlike gptq the result depends on it slightly",
                "inside_layer_modules": "as gptq",
            },
        ),
        MethodSpec(
            "qronos",
            Role.SOLVER,
            status="deferred",
            doc="Qronos: corrects both the weight error and the error in its inputs from earlier layers; falls "
            "back to RTN for an expert without tokens. static_groups must stay true.",
            settings={"alpha": "1e-3 (relative to the largest eigenvalue)", "beta": "1e4"},
        ),
        MethodSpec(
            "smooth",
            Role.SMOOTHING,
            status="unsupported",
            doc="SmoothQuant moves activation outliers into the weights; W4A16 has no activation quantization.",
        ),
        MethodSpec("local_hessian", Role.OBSERVER, status="deferred", doc="FP4 (MXFP4/NVFP4) only in Quark."),
        MethodSpec(
            "svdquant",
            Role.SOLVER,
            status="deferred",
            doc="adds a low-rank branch at inference; no W4A16 kernel serves it.",
        ),
        MethodSpec("osscar", Role.SOLVER, status="unsupported", doc="a pruning method."),
        MethodSpec("twobitscalar", Role.SOLVER, status="unsupported", doc="2-bit only."),
        MethodSpec(
            "autoround",
            Role.TUNING,
            needs_grad=True,
            status="excluded",
            doc="signed-gradient rounding/clipping tuning (Quark's blockwise_tuning_algo path).",
        ),
        MethodSpec(
            "blockwise_tuning",
            Role.TUNING,
            needs_grad=True,
            status="excluded",
            doc="block-wise output reconstruction by gradient descent against the bf16 block.",
        ),
        MethodSpec(
            "blockwise_joint_tuning",
            Role.TUNING,
            needs_grad=True,
            status="excluded",
            doc="joint block-wise tuning of weights and quantization parameters.",
        ),
    )
}

#: Settings a recipe may not change, with the reason (a format vLLM can't serve, a rotation this architecture
#: cannot absorb, or training).
PINNED: dict[str, dict[str, tuple[Any, str]]] = {
    "gptq": {
        "static_groups": (
            True,
            "the native checkpoint stores contiguous groups; no kernel serves dynamic ones",
        )
    },
    "gptaq": {
        "static_groups": (
            True,
            "the native checkpoint stores contiguous groups; no kernel serves dynamic ones",
        )
    },
    "qronos": {
        "static_groups": (
            True,
            "the native checkpoint stores contiguous groups; no kernel serves dynamic ones",
        )
    },
    "rotation": {
        "r1": (True, "R1 is the rotation"),
        "r2": (False, "R2 does not commute with Qwen3.5's sigmoid-gated attention and fails on GDN layers"),
        "r3": (False, "R3 patches RoPE on every layer and crashes on GDN layers; it is also a runtime op"),
        "r4": (False, "R4 is an online Hadamard: an extra operator at inference"),
        "online_r1_rotation": (False, "online R1 is an extra operator at inference"),
        "random_r1": (False, "seeded random signs are deferred in this search; they give the same group statistics"),
        "random_r2": (False, "R2 is not supported for this gated architecture"),
        "trainable": (False, "training/tuning is outside this search"),
    },
}


def method_problems(name: str, cfg: dict[str, Any]) -> list[str]:
    """Reasons a method's resolved Quark config (a dict) is refused."""
    errors = []
    for key, (value, why) in PINNED.get(name, {}).items():
        if key in cfg and cfg[key] != value:
            errors.append(f"{name}.{key} must be {value}: {why}")
    import math

    if name == "rotation" and cfg.get("train_smooth") not in (None, False):
        errors.append("rotation.train_smooth must be disabled: tuning is excluded")

    for key in ("desc_act", "static_groups", "require_all"):
        if key in cfg and type(cfg[key]) is not bool:
            errors.append(f"{name}.{key} must be boolean")
    if name == "imatrix" and (type(cfg.get("min_rows")) is not int or cfg["min_rows"] <= 0):
        errors.append("imatrix.min_rows must be a positive integer")
    if name in ("gptq", "gptaq"):
        damp = cfg.get("damp_percent", 0.01)
        if not isinstance(damp, (float, int)) or not math.isfinite(damp) or damp <= 0:
            errors.append(f"{name}.damp_percent must be finite and positive")
        block = cfg.get("block_size", 128)
        if type(block) is not int or block <= 0:
            errors.append(f"{name}.block_size must be a positive integer")
    if name == "gptaq":
        alpha = cfg.get("alpha", 0.25)
        if not isinstance(alpha, (float, int)) or not math.isfinite(alpha) or alpha < 0:
            errors.append("gptaq.alpha must be finite and nonnegative")
    if name == "autosmoothquant" and cfg.get("compute_scale_loss", "MSE") not in ("MSE", "MAE", "RMSE"):
        errors.append("autosmoothquant.compute_scale_loss must be MSE, MAE or RMSE")
    return errors


# ------------------------------------------------------------------------------------------------ scaling maps

GDN_IN = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b"]
ATT_IN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]


def _moe_readers(rel: dict[str, bool]) -> list[str]:
    """Everything that reads post_attention_layernorm in a Qwen3.5-MoE block."""
    experts = sorted(n for n in rel if re.fullmatch(r"mlp\.experts\.\d+\.(gate|up)_proj", n))
    return experts + ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.gate", "mlp.shared_expert_gate"]


def scaling_problems(
    algo: str, mtype: str, groups: list[dict], rel: dict[str, bool], unquantized_readers_ok: bool = True
) -> list[str]:
    """Why ``scaling_layers`` of ``awq`` / ``autosmoothquant`` would change the float model or crash mid-run.

    Quark folds any entry whose shapes fit. On this architecture a fold is exact only from a norm into *every*
    module that reads it, from ``v_proj`` into ``o_proj`` (the output gate is elementwise), and from ``up_proj``
    into ``down_proj``; everything else has a nonlinearity, a gate product, a convolution or a per-head norm in
    between. ``rel``: layer-relative module name -> whether a module of that name is quantized.
    ``unquantized_readers_ok``: the installed Quark scales a bf16 reader of a group without searching over it
    (the local patch); without it every layer of a group must be quantized.
    """
    errors: list[str] = []
    # awq with `scaling_layers: []` is allowed: with torch >= 2.5 Quark skips its pair auto-detection
    # (algorithm/api.py:164), so AWQ then runs its clip search and rounding without any scaling.
    for i, g in enumerate(groups):
        prev, layers = g.get("prev_op", ""), list(g.get("layers") or [])
        where = f"steps {algo}: scaling_layers[{i}] ({prev} -> {layers[:3]}{'...' if len(layers) > 3 else ''})"
        want: list[str] | None = None
        if prev == "post_attention_layernorm":
            want = ["mlp.gate_proj", "mlp.up_proj"] if mtype == "qwen3_5" else _moe_readers(rel)
        elif prev == "input_layernorm":
            want = ATT_IN if any(n.startswith("self_attn.") for n in layers) else GDN_IN
            if want is ATT_IN and algo == "autosmoothquant" and i != 0:
                errors.append(f"{where}: the self_attn group must be the first entry for autosmoothquant "
                              "(Quark passes the block kwargs / RoPE only to the first resolved group)")
        elif prev == "self_attn.v_proj":
            want = ["self_attn.o_proj"]
        elif prev in ("mlp.up_proj", "mlp.shared_expert.up_proj") or re.fullmatch(r"mlp\.experts\.\d+\.up_proj", prev):
            want = [prev[: -len("up_proj")] + "down_proj"]
        elif prev == "up_proj":  # Quark's MoE leaf form: every hooked *down_proj with its own up_proj
            want = layers if all(n == "down_proj" or n.endswith(".down_proj") for n in layers) else ["down_proj"]
        else:
            errors.append(f"{where}: `{prev}` is not followed by a per-channel-linear path on this architecture "
                          "(SiLU / sigmoid gate / conv / shared-per-head norm in between); the fold would change the model")
            continue
        if len(layers) > 1 and not g.get("module2inspect"):
            errors.append(f"{where}: a group of several layers needs `module2inspect` (the module that holds them "
                          "all: `self_attn`, `linear_attn` or `mlp`); Quark asserts on it after the model is loaded")
        if sorted(layers) != sorted(want):
            missing = sorted(set(want) - set(layers)); extra = sorted(set(layers) - set(want))
            errors.append(f"{where}: `layers` must be exactly the readers of `{prev}`"
                          + (f"; missing {missing[:4]}{'...' if len(missing) > 4 else ''}" if missing else "")
                          + (f"; not a reader: {extra[:4]}" if extra else "")
                          + " (a reader left out keeps its weights while its input is rescaled)")
            continue
        if not unquantized_readers_ok and prev != "up_proj":
            floats = [n for n in layers if not rel.get(n, False)]
            if floats:
                errors.append(f"{where}: {floats[:4]} are kept bf16; Quark's scale search needs every layer of a group "
                              "quantized (AttributeError: no _weight_quantizer, raised after the model is loaded)")
    return errors


# ------------------------------------------------------------------------------------------------ rotation preset


def rotation_layers(model_type: str) -> dict[str, list[dict[str, Any]]]:
    """R1 ``scaling_layers`` for Qwen3.5 dense / MoE (Quark ships none: ``ROTATION_MAP`` covers only llama).

    Every reader of the residual stream is listed as a ``next_module`` (attention and GDN input projections, the
    router and the shared-expert gate, every expert's gate/up, ``lm_head``) and every writer as a ``prev_module``
    (embeddings, the vision merger's ``linear_fc2`` whose output is scattered into the embeddings of an image or
    video prompt, ``o_proj`` / GDN ``out_proj``, the MLP / experts' ``down_proj``), so the rotation cancels exactly.
    A module missing on a layer (``self_attn`` on a GDN layer) is skipped by Quark on that layer.
    """
    L = "model.language_model.layers"
    attn_in = [f"{L}.layer_id.linear_attn.in_proj_{p}" for p in ("qkv", "z", "a", "b")] + [
        f"{L}.layer_id.self_attn.{p}_proj" for p in "qkv"
    ]
    attn_out = [f"{L}.layer_id.linear_attn.out_proj", f"{L}.layer_id.self_attn.o_proj"]
    if model_type == "qwen3_5_moe":
        mlp_in = [
            f"{L}.layer_id.mlp.gate",
            f"{L}.layer_id.mlp.experts.*.gate_proj",
            f"{L}.layer_id.mlp.experts.*.up_proj",
            f"{L}.layer_id.mlp.shared_expert.gate_proj",
            f"{L}.layer_id.mlp.shared_expert.up_proj",
            f"{L}.layer_id.mlp.shared_expert_gate",
        ]
        mlp_out = lambda lid: [f"{L}.{lid}.mlp.experts.*.down_proj", f"{L}.{lid}.mlp.shared_expert.down_proj"]  # noqa: E731
    elif model_type == "qwen3_5":
        mlp_in = [f"{L}.layer_id.mlp.gate_proj", f"{L}.layer_id.mlp.up_proj"]
        mlp_out = lambda lid: [f"{L}.{lid}.mlp.down_proj"]  # noqa: E731
    else:
        raise ValueError(f"no rotation preset for model type {model_type!r}")
    post = {
        "prev_modules": attn_out,
        "norm_module": f"{L}.layer_id.post_attention_layernorm",
        "next_modules": mlp_in,
    }
    return {
        "first_layer": [
            {
                "prev_modules": ["model.language_model.embed_tokens", "model.visual.merger.linear_fc2"],
                "norm_module": f"{L}.layer_id.input_layernorm",
                "next_modules": attn_in,
            },
            post,
        ],
        "middle_layers": [
            {
                "prev_modules": mlp_out("pre_layer_id"),
                "norm_module": f"{L}.layer_id.input_layernorm",
                "next_modules": attn_in,
            },
            post,
        ],
        "last_layer": [
            {
                "prev_modules": mlp_out("layer_id"),
                "norm_module": "model.language_model.norm",
                "next_modules": ["lm_head"],
            },
        ],
    }


def rotation_default(model_type: str, hidden: int) -> dict[str, Any]:
    return {
        "name": "rotation",
        "backbone": "model.language_model",
        "model_decoder_layers": "model.language_model.layers",
        "rotation_size": hidden,
        "r1": True,
        "r2": False,
        "r3": False,
        "r4": False,
        "online_r1_rotation": False,
        "random_r1": False,
        "scaling_layers": rotation_layers(model_type),
    }
