"""Build a W4A16 recipe with AMD Quark into a checkpoint vLLM (ROCm) serves, and record it as ``qda build`` does.

Flow (Quark's public API only; ``quantize_quark.py``'s standard flow):

1. ``quark.torch.utils.llm.get_model`` loads the bf16 original on the job's card; ``preprocess_for_quantization``
   splits fused experts into per-expert ``nn.Linear``.
2. Calibration samples come from qda's own sources (``qda_quant.engine.calib.load_samples``: file, mix, slice,
   selfgen, hf; the model's chat template; the contamination filter), one ``[1, seqlen]`` tensor each, unpadded.
3. ``LLMTemplate.get(model_type).get_config(...)`` with the plan's exact per-module exclude and layer config,
   ``ModelQuantizer.quantize_model`` (the steps run in order, then calibration), ``freeze``,
   ``export_safetensors(custom_mode="quark", weight_format="real_quantized")``.
4. ``qda_quark.export.validate_native`` checks the native Quark export, without rewriting weights or scales.
5. The original's tokenizer, chat template and generation files are copied byte for byte, the original's
   ``config.json`` gets the new ``quantization_config``, and ``resolved.yaml`` / ``build.json`` are written.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from .export import EXPERT, quantized_modules, unpack_awq, validate_native
from .interface import Refused
from .recipe import ZEROING_SOLVERS, Plan, Recipe, plan, quark_config

#: vLLM arguments every build records: the checkpoints keep the vision tower bf16 and are scored on text.
SERVE_ARGS = {"language_model_only": True}
#: The kernels vLLM 0.27.1 binds on ROCm gfx950 for native Quark W4A16 through qda_quark.vllm_plugin.
KERNELS = {"dense": ["QuarkW4A16"], "moe": ["TritonWNA16Experts"]}
AUX = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def log(msg: str) -> None:
    print(f"[qda-quark] {msg}", flush=True)


def versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for p in ("amd-quark", "torch", "transformers", "vllm", "qda-quark", "qda-quant", "compressed-tensors"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def generate_calibration(recipe: Recipe) -> dict[str, Any] | None:
    """Generate what the calibration source still needs (``selfgen``: the original model's own answers and thinking
    traces, alone or as a ``mix`` part) with vLLM in a child process, as ``qda build`` does as its first stage. Runs
    before the bf16 model is loaded so the generation has the card to itself. None when nothing was pending."""
    from qda_quant.calib.sources import parse_source

    src = parse_source(recipe.calib or {})
    if (pending := src.pending(recipe.model)) is None:
        return None
    log(f"generate: {pending}")
    t = time.time()
    return {**src.generate(recipe.model), "seconds": round(time.time() - t, 1)}


def calibration(recipe: Recipe, tokenizer: Any) -> tuple[list[Any], dict[str, Any]]:
    """The recipe's calibration samples through qda's sources, and their record."""
    from qda_quant.calib.sources import parse_source
    from qda_quant.engine.calib import load_samples

    src = parse_source(recipe.calib or {})
    samples = load_samples(src, recipe.model, tokenizer, log=log)
    h = hashlib.sha256()
    for s in samples:
        h.update(s.ids.to("cpu").numpy().tobytes())
    rec: dict[str, Any] = {
        "source": recipe.calib,
        "samples": len(samples),
        "tokens": int(sum(int(s.ids.numel()) for s in samples)),
        "sha256": h.hexdigest(),
    }
    if (c := src.contamination_record()) is not None:
        rec["contamination"] = c
    lengths = {int(s.ids.numel()) for s in samples}
    if not lengths or min(lengths) == 0:
        raise Refused("calibration produced no nonempty samples")
    if len(lengths) != 1:
        raise Refused(
            "Quark block replay requires equal-length calibration samples; use chunks:false or prepack fixed-length rows"
        )
    return samples, rec


def dead_experts(out: Path, p: Plan) -> list[str]:
    """Experts a zeroing solver (gptq, gptaq) covered whose every code equals its zero point: weight 0 (Quark bug
    B1: no calibration token reached the expert, so every column counted as dead)."""
    if not any(s["name"] in ZEROING_SOLVERS for s in p.steps):
        return []
    from safetensors import safe_open

    from .export import _shards

    wm = _shards(out)
    dead = []
    handles: dict[str, Any] = {}
    for m in (m for m in quantized_modules(out) if EXPERT.match(m)):
        shard = wm[m + ".weight"]
        if shard not in handles:  # open each shard once (a 35B-A3B MoE has 30k expert Linears in one file)
            handles[shard] = safe_open(str(out / shard), "pt")
        f = handles[shard]
        q = unpack_awq(f.get_tensor(m + ".weight"))
        z = unpack_awq(f.get_tensor(m + ".weight_zero_point"))
        g = q.shape[0] // z.shape[0]
        if bool((q == z.repeat_interleave(g, 0)).all()):
            dead.append(m)
    return dead


def _copy_aux(model: Path, out: Path) -> list[str]:
    copied = []
    for name in AUX:
        if (model / name).is_file():
            shutil.copyfile(model / name, out / name)
            copied.append(name)
    # An original without generation_config.json gets none: the export writes one from the model config
    # (`_from_model_config`), and the judge admits a baseline only with the original's file or its absence.
    if not (model / "generation_config.json").is_file():
        (out / "generation_config.json").unlink(missing_ok=True)
    return copied


def _restore_config(model: Path, out: Path) -> None:
    """The original's ``config.json`` with the new ``quantization_config`` only (Quark's export rewrites the config
    through transformers, which moves fields; the hand-in compares the architecture with the original's)."""
    exported = json.loads((out / "config.json").read_text())
    cfg = json.loads((model / "config.json").read_text())
    cfg["quantization_config"] = exported["quantization_config"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


#: The steps Quark solves with the routed experts packed (``QUARK_FUSED_MOE_ALGO=1``): the GPTQ family; Quark
#: refuses the switch with any other algorithm (smoothing, AWQ, imatrix) and without one (round-to-nearest).
PACKED_STEPS = frozenset({"gptq", "gptaq"})
#: Transforms the installed Quark (quark/0003) runs on the packed model ahead of a ``PACKED_STEPS`` solver: R1
#: rotates the packed expert tensors and the router through equivalent 2D views.
PACKED_TRANSFORMS = frozenset({"rotation"})


def wants_packed_experts(recipe: Recipe) -> bool:
    """Whether a build of ``recipe`` solves the routed experts packed: the model has routed experts, every step is
    in ``PACKED_STEPS`` or ``PACKED_TRANSFORMS``, and at least one is a ``PACKED_STEPS`` solver.

    Packed, one batched GPTQ/GPTAQ solve covers every expert of a bank, and their Hessian forwards are batched
    (Quark QUARK-1288): the per-expert math is the same, the floating-point order is not, so the codes are not
    bit-identical to a per-expert build of the same recipe."""
    names = [next(iter(s)) for s in recipe.steps]
    cfg = json.loads((Path(recipe.model) / "config.json").read_text())
    experts = (cfg.get("text_config") or cfg).get("num_experts") or 0
    return bool(experts and set(names) & PACKED_STEPS and set(names) <= PACKED_STEPS | PACKED_TRANSFORMS)


def packed_experts(recipe: Recipe) -> bool:
    """Set Quark's expert switch (``QUARK_FUSED_MOE_ALGO``) for ``recipe`` and return it.

    Quark reads the environment variable once, into ``quark.torch.utils.constants``, and its modules copy that bool
    at import (``from ... import QUARK_FUSED_MOE_ALGO``); every use reads the module global at call time. So the
    variable is set for a Quark imported later, and an already imported Quark (``qda plan`` imports it; a test
    process builds several recipes) has the bool set in every module that holds it."""
    import sys

    want = wants_packed_experts(recipe)
    os.environ["QUARK_FUSED_MOE_ALGO"] = "1" if want else "0"
    for name, module in list(sys.modules.items()):
        if (name == "quark" or name.startswith("quark.")) and isinstance(
            getattr(module, "QUARK_FUSED_MOE_ALGO", None), bool
        ):
            module.QUARK_FUSED_MOE_ALGO = want
    return want


def _per_expert_config(out: Path, p: Any) -> None:
    """Packed experts (QUARK_FUSED_MOE_ALGO=1): Quark solves the routed experts packed and exports them per expert, but
    its exported ``quantization_config`` names them by one block pattern (``*.mlp.experts``), which the serving
    plugin and the judge resolve per expert (``...experts.N.gate_proj``) and so read as the global (asymmetric)
    scheme; and it lists no router (``mlp.gate``) in ``exclude`` although the router is stored bf16. Write the
    config an unfused build writes: every expert Linear by exact name with the bank's scheme, every bf16 Linear of
    the plan named in ``exclude``. Weights are not touched."""
    import fnmatch

    from .recipe import EXPERT

    path = out / "config.json"
    cfg = json.loads(path.read_text())
    qc = cfg["quantization_config"]
    layers = dict(qc.get("layer_quant_config") or {})
    if "*.mlp.experts" in layers:  # absent when the experts take the default format
        bank = layers.pop("*.mlp.experts")
        for name in sorted(m for m in p.layer_config() if EXPERT.match(m)):
            layers[name] = bank
        qc["layer_quant_config"] = layers
    from safetensors import safe_open

    exported = set()
    for shard in out.glob("*.safetensors"):
        with safe_open(str(shard), "pt") as f:
            exported.update(k.removesuffix(".weight") for k in f.keys() if k.endswith(".weight"))
    exclude = list(qc.get("exclude") or [])
    # only modules the checkpoint holds (an unfused export names no module the export dropped, e.g. the MTP head)
    missing = sorted(
        m
        for m, f in p.formats.items()
        if f is None and m in exported and not any(fnmatch.fnmatchcase(m, x) for x in exclude)
    )
    qc["exclude"] = exclude + missing
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def build(recipe: Recipe, *, overwrite: bool = False, no_mixed_precision: bool = False) -> dict[str, Any]:
    """Build ``recipe`` into ``recipe.out``; returns the ``build.json`` record."""
    t0 = time.time()
    if not recipe.out:
        raise Refused("out: name the checkpoint directory the build writes")
    model, out = Path(recipe.model), Path(recipe.out)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise Refused(f"{out} exists and is not empty; give another `out`")
        shutil.rmtree(out)
    packed = packed_experts(recipe)  # before anything imports Quark: it reads the switch once, at import
    p = plan(recipe, no_mixed_precision=no_mixed_precision)
    log(f"plan: {json.dumps(p.summary())}")
    log(f"routed experts solved {'packed (QUARK_FUSED_MOE_ALGO=1)' if packed else 'per expert'}")
    for w in p.warnings:
        log(f"warning: {w}")
    seconds: dict[str, float] = {"plan": round(time.time() - t0, 1)}

    import torch
    from quark.torch import ModelQuantizer, QuantFlow, export_safetensors
    from quark.torch.utils.llm import get_model, get_tokenizer, preprocess_for_quantization

    generated = generate_calibration(recipe) if p.steps else None
    if generated is not None:
        seconds["generate"] = generated["seconds"]

    random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)  # rotation's random Hadamard (random_r1) draws from torch's generator
    t = time.time()
    # One card, the bf16 model whole. Without a card (the judge's build-receipt trial run of a toy model) the same
    # Quark flow runs on the CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log("no GPU is visible: building on the CPU")
    net, _ = get_model(str(model), "bfloat16", device, None, False, "eager", trust_remote_code=False)
    tok = get_tokenizer(str(model), model_type=p.model_type, trust_remote_code=False)
    seconds["load"] = round(time.time() - t, 1)

    data: list[Any] | None = None
    calib_rec: dict[str, Any] | None = None
    if p.steps:
        t = time.time()
        samples, calib_rec = calibration(recipe, tok)
        if generated is not None:
            calib_rec["generated"] = generated
        device = next(net.parameters()).device
        data = [s.ids.reshape(1, -1).to(device) for s in samples]
        seconds["calib_data"] = round(time.time() - t, 1)

    t = time.time()
    preprocess_for_quantization(net)
    qcfg = quark_config(p)
    qcfg.quant_flow = QuantFlow.standard
    quantizer = ModelQuantizer(qcfg)
    net = quantizer.quantize_model(net, data)
    net = quantizer.freeze(net)
    seconds["quantize"] = round(time.time() - t, 1)

    t = time.time()
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        export_safetensors(
            model=net, output_dir=str(out), custom_mode="quark", weight_format="real_quantized"
        )
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    seconds["export"] = round(time.time() - t, 1)

    t = time.time()
    if dead := dead_experts(out, p):
        raise RuntimeError(
            f"{len(dead)} routed expert Linears were zeroed by the solver (e.g. {dead[0]}): no calibration token "
            "reached them or the source expert is zero. Verify the patched Quark wheel and calibration coverage "
            "before accepting this checkpoint"
        )
    if packed:
        _per_expert_config(out, p)
    schemes = {m: (f.group, f.symmetric) for m, f in p.quantized.items()}
    qc = validate_native(out, schemes)
    seconds["validate_export"] = round(time.time() - t, 1)
    log(f"native Quark export validated on {len(schemes)} modules")

    copied = _copy_aux(model, out)
    _restore_config(model, out)
    for hidden in out.glob(".*"):
        shutil.rmtree(hidden) if hidden.is_dir() else hidden.unlink()
    seconds["total"] = round(time.time() - t0, 1)
    record = write_records(p, qcfg, qc, out, calib_rec, seconds, copied)
    # Provenance: the digest of every file this build wrote, in build.json and on the job's log (which the judge
    # owns), so a scored or handed-in copy can be matched to the `qda build` that made it, byte for byte.
    outputs = output_digests(out)
    record["outputs_sha256"] = outputs
    (out / "build.json").write_text(json.dumps(record, indent=1) + "\n")
    log("outputs " + json.dumps({"out": str(out.resolve()), "sha256": outputs}, sort_keys=True))
    log(f"built {out} in {seconds['total']} s (stored bpw {record['bpw']:.4f}; planned {p.bpw:.4f})")
    return record


def output_digests(out: Path) -> dict[str, str]:
    """sha256 of every regular file of a build's output except ``build.json`` (which records them)."""
    digests = {}
    for f in sorted(out.rglob("*")):
        if not f.is_file() or (f.name == "build.json" and f.parent == out):
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(16 << 20), b""):
                h.update(chunk)
        digests[f.relative_to(out).as_posix()] = h.hexdigest()
    return digests


def write_records(
    p: Plan, qcfg: Any, qc: dict, out: Path, calib_rec: dict | None, seconds: dict, copied: list
) -> dict:
    recipe = p.recipe
    resolved = {
        **recipe.model_dump(mode="json", exclude={"provenance"}),
        "model": str(Path(recipe.model).resolve()),
        "out": str(out.resolve()),
        "steps": [
            {d["name"]: {k: v for k, v in d.items() if k != "name"}}
            for d in p.steps
            if d["name"] != "imatrix_apply"
        ],
        "provenance": {"builder": "qda-quark", "plan": p.summary(), "versions": versions()},
    }
    (out / "resolved.yaml").write_text(yaml.safe_dump(_jsonable(resolved), sort_keys=False, width=120))
    vllm = (versions().get("vllm") or "").split("+")[0] or None
    has_moe = any(EXPERT.match(m) for m in p.quantized)
    from qda_agent.judge.checks.budget import bpw as stored_bpw

    actual_bpw = stored_bpw(out, Path(recipe.model))
    if actual_bpw > p.bpw + 1e-4:
        # `qda plan` prices a recipe at the scale width Quark documents for `ScaleType.float` (the model's dtype).
        # A wheel without the fix stores the solvers' and the weighted observer's scales float32: the checkpoint
        # would cost more than the agent was told, and its codes would be fitted to scales vLLM does not use.
        raise RuntimeError(
            f"the checkpoint stores {actual_bpw:.4f} bpw, the plan priced {p.bpw:.4f}: the installed Quark stores "
            "wider group scales than the model dtype; build and install the patched wheel (build_quark_wheel.sh)"
        )
    record = {
        "builder": "qda-quark",
        "backend": "amd-quark",
        "source": str(Path(recipe.model).resolve()),
        "model_type": p.model_type,
        "format": p.default.name,
        "bpw": round(actual_bpw, 6),
        "planned_bpw": round(p.bpw, 6),
        "plan": p.summary(),
        "steps": [d["name"] for d in p.steps],
        "no_mixed_precision": p.no_mixed_precision,
        "calibration": calib_rec,
        "quantization_config": quantization_config_record(qc),
        "packed_experts": os.environ.get("QUARK_FUSED_MOE_ALGO") == "1",  # build.packed_experts set it
        "aux_copied": copied,
        "timings": seconds,
        "load_to_saved_s": seconds.get("total"),
        "versions": versions(),
        "serve": {
            "vllm": vllm,
            "env": {},
            "args": dict(SERVE_ARGS),
            "kernels": {k: v for k, v in KERNELS.items() if k == "dense" or has_moe},
        },
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename,
    }
    (out / "build.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


#: A config larger than this is summarised in build.json: the judge reads at most 1 MiB of a candidate's
#: build.json (``qda_agent.judge.intake``), and a MoE export names every expert in ``layer_quant_config``.
QC_INLINE_MAX = 256 << 10


def quantization_config_record(qc: dict) -> dict:
    """``qc`` itself, or for a config too large to inline (about 18 MB for Qwen3.6-35B-A3B, whose symmetric
    experts are each a ``layer_quant_config`` entry) its summary: every other field, the distinct layer configs
    with their counts, and the sha256 of the full config, which ``config.json`` keeps."""
    text = json.dumps(qc, sort_keys=True, default=str)
    if len(text) <= QC_INLINE_MAX:
        return qc
    from collections import Counter

    layers = qc.get("layer_quant_config") or {}
    distinct = Counter(json.dumps(v, sort_keys=True, default=str) for v in layers.values())
    return {
        "stored_in": "config.json",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "bytes": len(text),
        **{k: v for k, v in qc.items() if k != "layer_quant_config"},
        "layer_quant_config": {
            "entries": len(layers),
            "distinct": [{"count": n, "config": json.loads(c)} for c, n in distinct.most_common()],
        },
    }


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))
