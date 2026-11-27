"""A Quark W4A16 recipe and its plan: which module gets which format, which Quark methods run, on what data.

```yaml
model: /mnt/dcgpuval/models/Qwen/Qwen3.5-9B   # local bf16 original
out: ckpt/c1                                   # the checkpoint directory the build writes
format: w4a16                                  # every quantized Linear: qda's format names (w4a16 = asym g128)
formats:                                       # glob -> format or bf16; first match wins
  "*.mlp.experts.*": w4a16-sym-g128           # routed experts: symmetric only on ROCm vLLM 0.27.1
  "*.layers.0.*": bf16
ignore: [...]                                  # Linears kept bf16 (default: qda's coverage, see DEFAULT_IGNORE)
steps:                                         # Quark methods, run in this order before calibration
  - rotation: {}
  - gptq: {damp_percent: 0.01, desc_act: true}
calib: {file: {path: calib.jsonl, samples: 128, seqlen: 2048}}   # any qda calib source
```

Format names are qda's (``qda_quant.format``): ``w4a16`` (asymmetric, group 128, the paper's), ``w4a16-sym-g128``,
``w4a16-asym-g64``, ``w4a16-sym-g32``, ... They map onto Quark's ``uint4_wo_G`` (asymmetric) and ``int4_wo_G``
(symmetric) schemes. The build preserves native Quark export for the ROCm vLLM plugin.

:func:`plan` resolves every Linear of the checkpoint from the safetensors headers alone (no weights, no GPU) and
refuses, with every reason at once, what would not build, would silently build wrong, or would not serve:

* a format outside W4A16, a group the Triton W4A16 kernel does not take, a dimension the group or the packing
  does not divide;
* a unit vLLM serves as one tensor (q/k/v, GDN in_proj_qkv/z and in_proj_a/b, gate/up, one layer's expert bank)
  whose members differ, and asymmetric routed experts (vLLM 0.27.1's ROCm MoE kernel is symmetric only);
* methods that do not compose (``interface.check_order``) or settings that select a known Quark bug
  (``methods.PINNED``, ``methods.method_problems``);
* a ``formats`` or ``ignore`` pattern, or a method's module pattern, that matches nothing.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .interface import Refused, check_order
from .methods import METHODS, method_problems, rotation_default, scaling_problems

#: Groups the Triton W4A16 Linear kernel takes (vLLM 0.27.1 ``triton_w4a16.py``) and Quark has schemes for.
GROUPS = (32, 64, 128)
BF16 = "bf16"

#: Linears kept bf16 by default: qda's own default coverage (``qda_quant.arch.KEEP_ROLES``: the GDN per-head
#: gates and the shared expert) plus what is never a quantized decoder Linear (head, vision, MTP, routers).
DEFAULT_IGNORE = (
    "lm_head",
    "*visual*",
    "mtp.*",
    "*.mlp.gate",
    "*.mlp.shared_expert_gate",
    "*.linear_attn.in_proj_a",
    "*.linear_attn.in_proj_b",
    "*.mlp.shared_expert.*",
)
#: Never quantized whatever the recipe says: Conv1d (no Linear kernel), routers (vLLM builds them unquantized).
ALWAYS_IGNORED = ("*.linear_attn.conv1d", "*.mlp.gate", "*.mlp.shared_expert_gate")

#: Units vLLM serves as one tensor: their members must share a format. (regex, unit suffix)
UNITS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(.*\.self_attn)\.[qkv]_proj$"), "qkv_proj"),
    (re.compile(r"^(.*\.linear_attn)\.in_proj_(?:qkv|z)$"), "in_proj_qkvz"),
    (re.compile(r"^(.*\.linear_attn)\.in_proj_[ab]$"), "in_proj_ba"),
    (re.compile(r"^(.*\.(?:shared_expert|mlp))\.(?:gate|up)_proj$"), "gate_up_proj"),
    (re.compile(r"^(.*\.mlp\.experts)\.\d+\.(?:gate|up|down)_proj$"), "expert bank"),
)
EXPERT = re.compile(r"^.*\.mlp\.experts\.\d+\.(?:gate|up|down)_proj$")
#: The shared expert: the judge counts it with the routed experts for the one-symmetry rule
#: (`qda_agent.judge.checks.formats._SHARED_EXPERT`).
SHARED_EXPERT = re.compile(r"\.shared_experts?\.")
#: Solvers whose dead-column rule zeroes an expert that saw no calibration token (Quark bug B1).
ZEROING_SOLVERS = ("gptq", "gptaq")


@dataclass(frozen=True)
class W4:
    """One W4A16 format: group size and symmetry."""

    group: int
    symmetric: bool

    @property
    def name(self) -> str:
        return f"w4a16-{'sym' if self.symmetric else 'asym'}-g{self.group}"

    @property
    def quark_scheme(self) -> str:
        return f"{'int4' if self.symmetric else 'uint4'}_wo_{self.group}"

    def bits(self, scale_bits: int = 16) -> float:
        """Stored bits per weight: 4-bit codes, and per group one scale in the model's dtype (``scale_bits``:
        Quark's ``ScaleType.float``, 16 for a bf16 original) and one packed 4-bit zero point (also for signed
        int4, where it stores 0)."""
        return 4 + (scale_bits + 4) / self.group


def parse_format(name: str) -> W4 | None:
    """qda's format name -> :class:`W4`; ``bf16`` -> None. Refuses anything that is not W4A16."""
    return _parse(name)[0]


def _parse(name: str) -> tuple[W4 | None, bool]:
    """(format, its symmetry was defaulted by the spelling): ``w4a16`` names no symmetry, ``w4a16-asym`` does."""
    s = name.strip().lower()
    if s in (BF16, "native"):
        return None, False
    m = re.fullmatch(r"w4a16(?:-(sym|asym))?(?:-g(32|64|128))?", s)
    if m is None:
        raise Refused(f"format {name!r}: W4A16 only (w4a16[-sym|-asym][-g32|-g64|-g128]) or bf16")
    return W4(int(m[2] or 128), m[1] == "sym"), m[1] is None


class Recipe(BaseModel):
    """One build: model, formats, Quark methods, calibration data, output. See the module docstring."""

    model_config = ConfigDict(extra="forbid")

    model: str
    out: str | None = None
    format: str = "w4a16"
    formats: dict[str, str] = Field(default_factory=dict)
    ignore: list[str] | None = None
    steps: list[dict[str, dict[str, Any] | None]] = Field(default_factory=list)
    calib: dict[str, Any] | None = None
    seed: int = 0
    batch_size: Literal[1] = 1
    meta: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] | None = None  # written into resolved.yaml by a build; ignored when read

    @field_validator("steps")
    @classmethod
    def _steps(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for i, step in enumerate(v):
            if not isinstance(step, dict) or len(step) != 1:
                raise ValueError(f"steps.{i}: one {{name: settings}} per step, got {step!r}")
        return v

    def step_names(self) -> list[str]:
        return [next(iter(s)).lower() for s in self.steps]


# ------------------------------------------------------------------------------------------------ the model's Linears


@dataclass(frozen=True)
class Module:
    name: str
    out_features: int
    in_features: int

    @property
    def numel(self) -> int:
        return self.out_features * self.in_features


def headers(model_dir: Path) -> dict[str, list[int]]:
    """Every tensor's shape from the safetensors headers (no weight is read)."""
    shapes: dict[str, list[int]] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with f.open("rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        shapes.update({k: v["shape"] for k, v in header.items() if k != "__metadata__"})
    return shapes


def linear_modules(model_dir: str | Path) -> list[Module]:
    """The Linear modules Quark sees after ``preprocess_for_quantization`` (fused experts split per expert)."""
    out: list[Module] = []
    for k, shape in sorted(headers(Path(model_dir)).items()):
        if k.endswith(".experts.gate_up_proj") and len(shape) == 3:
            e, two_i, h = shape
            base = k[: -len(".gate_up_proj")]
            for j in range(e):
                out += [
                    Module(f"{base}.{j}.gate_proj", two_i // 2, h),
                    Module(f"{base}.{j}.up_proj", two_i // 2, h),
                ]
        elif k.endswith(".experts.down_proj") and len(shape) == 3:
            e, h, i = shape
            base = k[: -len(".down_proj")]
            out += [Module(f"{base}.{j}.down_proj", h, i) for j in range(e)]
        elif k.endswith(".weight") and len(shape) == 2 and "embed" not in k and "norm" not in k:
            out.append(Module(k[: -len(".weight")], shape[0], shape[1]))
    return out


def config_of(model_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(model_dir) / "config.json").read_text())


def model_type(model_dir: str | Path) -> str:
    return config_of(model_dir).get("model_type") or ""


def scale_bits(model_dir: str | Path) -> int:
    """Bits of one stored group scale: the width of the original's weight dtype (Quark stores ``ScaleType.float``
    scales in the model dtype; every in-scope method does with the patched wheel, see quark-bugs.md)."""
    cfg = config_of(model_dir)
    text = cfg.get("text_config") or cfg
    dtype = str(text.get("dtype") or text.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype") or "")
    return 32 if dtype in ("float32", "float64") else 16


def hidden_size(model_dir: str | Path) -> int:
    cfg = config_of(model_dir)
    return int((cfg.get("text_config") or cfg)["hidden_size"])


def is_decoder(name: str) -> bool:
    """A Linear the budget counts (the judge's rule): decoder layers of the language model, routers aside."""
    return (
        ".layers." in name
        and not name.startswith("mtp.")
        and "visual" not in name
        and not fnmatch.fnmatchcase(name, "*.mlp.gate")
    )


def _match(name: str, pattern: str) -> bool:
    return name == pattern or fnmatch.fnmatchcase(name, pattern)


# ------------------------------------------------------------------------------------------------ the plan


@dataclass
class Plan:
    recipe: Recipe
    model_type: str
    formats: dict[str, W4 | None]  # every Linear -> its format (None: bf16)
    ignore: list[str]  # Quark exclude patterns (globs)
    steps: list[dict[str, Any]]  # the resolved Quark algorithm configs, in order (each with "name")
    bpw: float
    counts: dict[str, int] = field(default_factory=dict)
    weights: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: Planned under `--no-mixed-precision` (the default allocation only; see `plan`).
    no_mixed_precision: bool = False

    @property
    def quantized(self) -> dict[str, W4]:
        return {m: f for m, f in self.formats.items() if f is not None}

    @property
    def output_bytes(self) -> int:
        """Conservative disk reservation, including float auxiliary weights and native scales."""
        source = Path(self.recipe.model)
        original = sum(f.stat().st_size for f in source.iterdir() if f.is_file())
        quantized = self.quantized
        width = scale_bits(source)
        saved = sum(
            int(m.numel * (16 - quantized[m.name].bits(width)) / 8)
            for m in linear_modules(source)
            if m.name in quantized
        )
        # Per-expert expansion adds tensor headers and the resolved config/recipe.
        return max(1, original - saved) + (1 << 20) + 8192 * len(self.formats)

    @property
    def default(self) -> W4:
        return parse_format(self.recipe.format)  # type: ignore[return-value]

    def layer_config(self) -> dict[str, str]:
        """Quark's ``layer_config``: every quantized module whose format is not the default, by exact name (Quark
        looks exact names up first, so its resolution is this plan's by construction)."""
        return {m: f.quark_scheme for m, f in self.quantized.items() if f != self.default}

    def exclude(self) -> list[str]:
        """Quark's ``exclude``: every Linear this plan keeps bf16, by exact name, plus the non-decoder globs."""
        return sorted({m for m, f in self.formats.items() if f is None} | {"lm_head", "*visual*", "mtp.*"})

    def summary(self) -> dict[str, Any]:
        total = sum(self.weights.values()) or 1
        return {
            "model_type": self.model_type,
            "format": self.default.name,
            "bpw": round(self.bpw, 4),
            "decoder_modules": self.counts,
            "decoder_weight_share": {k: round(v / total, 4) for k, v in self.weights.items()},
            "ignore": self.ignore,
            "steps": [s["name"] for s in self.steps],
            "warnings": self.warnings,
            **({"no_mixed_precision": True} if self.no_mixed_precision else {}),
        }


def resolve(name: str, ignore: list[str], formats: dict[str, str], default: str) -> str:
    """Quark's rule: an ignored module stays bf16; else the first matching ``formats`` pattern; else the default."""
    if any(_match(name, p) for p in ignore):
        return BF16
    for pattern, f in formats.items():
        if _match(name, pattern):
            return f
    return default


def _names_source(node: Any, key: str) -> bool:
    """Whether a calibration source tree names the source ``key`` anywhere (a mix's parts included)."""
    if isinstance(node, dict):
        return key in node or any(_names_source(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_names_source(v, key) for v in node)
    return False


def plan(recipe: Recipe, modules: list[Module] | None = None, *, no_mixed_precision: bool = False) -> Plan:
    """Resolve and check a recipe on the CPU. Raises :class:`Refused` with every reason.

    ``no_mixed_precision`` (``qda-quark --no-mixed-precision``, a run without a bpw budget): the recipe must keep
    exactly the default allocation -- every Linear the default coverage quantizes stored W4A16, and only the
    default's float Linears (``DEFAULT_IGNORE``, ``ALWAYS_IGNORED``: GDN in_proj_a/b, the shared expert, routers,
    gates, head, vision, MTP) kept bf16. A ``formats: {...: bf16}`` exception or an ``ignore`` that differs from the
    default is refused here, before a GPU is used, as the judge's format floor would refuse the checkpoint.
    """
    mdir = Path(recipe.model)
    if not (mdir / "config.json").is_file():
        raise Refused(f"model {recipe.model}: not a local model directory (no config.json)")
    if config_of(mdir).get("quantization_config"):
        raise Refused(
            "model must be the original float checkpoint; tuning/requantizing quantized models is outside this search"
        )
    mtype = model_type(mdir)
    if mtype not in ("qwen3_5", "qwen3_5_moe"):
        raise Refused(f"model type {mtype!r}: this backend has presets for qwen3_5 and qwen3_5_moe only")
    modules = modules if modules is not None else linear_modules(mdir)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        default = parse_format(recipe.format)
        if default is None:
            raise Refused(
                "format: the default format must be a W4A16 format (keep modules bf16 with `formats`/`ignore`)"
            )
    except Refused as e:
        raise Refused(str(e)) from None
    for pattern, name in recipe.formats.items():
        try:
            parse_format(name)
        except Refused as e:
            errors.append(f"formats {pattern!r}: {e}")
    if errors:
        raise Refused("; ".join(errors))

    base_ignore = list(recipe.ignore) if recipe.ignore is not None else list(DEFAULT_IGNORE)
    bf16_patterns = [p for p, f in recipe.formats.items() if parse_format(f) is None]
    ignore = list(dict.fromkeys([*bf16_patterns, *base_ignore, *ALWAYS_IGNORED]))
    named = {p: f for p, f in recipe.formats.items() if parse_format(f) is not None}
    resolved = {m.name: resolve(m.name, ignore, named, recipe.format) for m in modules}
    formats: dict[str, W4 | None] = {}
    for n, spelled in resolved.items():
        f, defaulted = _parse(spelled)
        # qda's rule (`qda_quant.format.Format.symmetric_defaulted`): a spelling that names no symmetry stores
        # routed expert banks (and a quantized shared expert, which the judge counts with them) symmetric --
        # which is also all vLLM 0.27.1's ROCm MoE kernel serves
        if f is not None and defaulted and (EXPERT.match(n) or SHARED_EXPERT.search(n)):
            f = W4(f.group, True)
        formats[n] = f

    for pattern, name in recipe.formats.items():
        hit = [m.name for m in modules if _match(m.name, pattern)]
        if not hit:
            errors.append(f"formats {pattern!r}: matches no Linear module of {mdir.name}")
        elif parse_format(name) is not None and all(formats[n] is None for n in hit):
            errors.append(
                f"formats {pattern!r}: every module it matches is in `ignore`; drop them from `ignore` first"
            )
    if recipe.ignore is not None:
        for p in recipe.ignore:
            if not any(_match(m.name, p) for m in modules):
                warnings.append(f"ignore {p!r} matches no Linear module")
    if no_mixed_precision:
        default_ignore = list(dict.fromkeys([*DEFAULT_IGNORE, *ALWAYS_IGNORED]))
        default_float = {m.name for m in modules if any(_match(m.name, g) for g in default_ignore)}
        kept = {n for n, f in formats.items() if f is None}
        extra = sorted(n for n in kept - default_float if is_decoder(n))
        missing = sorted(n for n in default_float - kept if is_decoder(n))
        if extra:
            errors.append(
                f"no mixed precision (this run has no bpw budget): {len(extra)} decoder Linears would stay bf16 "
                f"beyond the default float set, e.g. {extra[:3]}; drop the `formats: ...: bf16` entries and keep "
                "`ignore` at its default"
            )
        if missing:
            errors.append(
                f"no mixed precision: {len(missing)} Linears the default keeps bf16 would be quantized, e.g. "
                f"{missing[:3]}; keep `ignore` at its default (shared expert, GDN in_proj_a/b stay bf16)"
            )

    # what the ROCm kernels take: N % 8 (packing), K % group
    for m in modules:
        f = formats[m.name]
        if f is None:
            continue
        if m.in_features % f.group:
            errors.append(f"{m.name}: in_features {m.in_features} is not a multiple of group {f.group}")
        if m.out_features % 8:
            errors.append(f"{m.name}: out_features {m.out_features} is not a multiple of 8 (int4 packing)")
    asym_experts = sorted(
        {m for m, f in formats.items() if f is not None and not f.symmetric and EXPERT.match(m)}
    )
    if asym_experts:
        errors.append(
            f"{len(asym_experts)} routed expert Linears are asymmetric (e.g. {asym_experts[0]}): vLLM 0.27.1 on ROCm "
            'serves W4A16 experts symmetric only (Triton WNA16 MoE); add `formats: {"*.mlp.experts.*": '
            "w4a16-sym-g128}` (or another -sym group), or keep them bf16"
        )

    # The judge's row rule (`qda_agent.judge.checks.formats._row_problem`): one group for the whole checkpoint, one
    # symmetry for the dense modules and one for the experts (routed + shared). Refused here, not at hand-in.
    quantized = {m: f for m, f in formats.items() if f is not None}
    if len(groups := sorted({f.group for f in quantized.values()})) > 1:
        shown = ", ".join(
            f"{next(m for m, f in sorted(quantized.items()) if f.group == g)} at g{g}" for g in groups
        )
        errors.append(
            f"quantized modules use {len(groups)} groups ({shown}); one checkpoint takes one group (the judge's rule)"
        )
    for kind, members in (
        ("expert", {m: f for m, f in quantized.items() if EXPERT.match(m) or SHARED_EXPERT.search(m)}),
        ("dense", {m: f for m, f in quantized.items() if not (EXPERT.match(m) or SHARED_EXPERT.search(m))}),
    ):
        syms = {f.symmetric: m for m, f in sorted(members.items(), reverse=True)}
        if len(syms) > 1:
            errors.append(
                f"{kind} modules mix symmetries ({syms[True]} sym, {syms[False]} asym); one checkpoint takes one "
                f"symmetry per kind (the judge's rule)"
            )

    units: dict[str, set[str]] = {}
    for name, f in formats.items():
        for rx, suffix in UNITS:
            if mm := rx.match(name):
                units.setdefault(f"{mm.group(1)}.{suffix}", set()).add(f.name if f else BF16)
                break
    split = {u: sorted(s) for u, s in units.items() if len(s) > 1}
    if split:
        shown = dict(list(split.items())[:4])
        errors.append(
            f"{len(split)} unit(s) vLLM serves as one tensor mix formats, e.g. {shown}; give every member of a "
            "q/k/v, in_proj_qkv/z, in_proj_a/b, gate/up or a layer's expert bank the same format"
        )

    steps = resolve_steps(recipe, mtype, hidden_size(mdir), modules, formats, errors, warnings)
    if steps and recipe.calib is None:
        errors.append("calib: the steps calibrate on data; name a calib source (calib: {file: {path: ...}})")
    if recipe.calib is not None and _names_source(recipe.calib, "vlm"):
        errors.append(
            "calib: `vlm` (image-text rows) is not supported by this backend: Quark's calibration forward takes "
            "token ids only, so the images would be dropped; use text sources"
        )
    if not any(f is not None for f in formats.values()):
        errors.append("nothing is quantized")

    counts: dict[str, int] = {}
    weights: dict[str, int] = {}
    bits = 0.0
    width = scale_bits(mdir)
    for m in modules:
        if not is_decoder(m.name):
            continue
        f = formats[m.name]
        k = f.name if f else BF16
        counts[k] = counts.get(k, 0) + 1
        weights[k] = weights.get(k, 0) + m.numel
        bits += (f.bits(width) if f else 16.0) * m.numel
    total = sum(weights.values())
    if errors:
        raise Refused("; ".join(errors))
    return Plan(
        recipe,
        mtype,
        formats,
        ignore,
        steps,
        bits / total if total else 0.0,
        counts,
        weights,
        warnings,
        no_mixed_precision,
    )


# ------------------------------------------------------------------------------------------------ the steps


def quark_default(name: str, mtype: str) -> dict[str, Any]:
    """Quark's own per-model default config of ``name`` as a dict ({} when it has none)."""
    import dataclasses

    from quark.torch import LLMTemplate
    from quark.torch.quantization.config.algo_configs import get_algo_config

    cfg = (
        LLMTemplate.get(mtype).algo_config.get(name)
        if hasattr(LLMTemplate.get(mtype), "algo_config")
        else None
    )
    if cfg is None:
        try:
            cfg = get_algo_config(name, mtype)
        except Exception:  # noqa: BLE001 -- no default for this model type
            cfg = None
    return {} if cfg is None else {**dataclasses.asdict(cfg), "name": name}


def step_config(name: str, settings: dict[str, Any] | None, mtype: str, hidden: int) -> dict[str, Any]:
    """The step's full Quark config as a dict: the package default (rotation) or Quark's per-model default, with
    the step's keys on top. ``preset: FILE.json`` replaces the default with a whole config."""
    settings = dict(settings or {})
    preset = settings.pop("preset", None)
    if preset is not None:
        base = {**json.loads(Path(preset).read_text()), "name": name}
    elif name == "rotation":
        base = rotation_default(mtype, hidden)
    elif name in ("imatrix", "imatrix_apply"):
        import dataclasses

        from quark.torch.quantization.config.config import _load_quant_algo_config_from_dict

        base = dataclasses.asdict(_load_quant_algo_config_from_dict({"name": name}))
        base["model_decoder_layers"] = (
            "model.language_model.layers" if mtype.startswith("qwen3_5") else "model.layers"
        )
    else:
        base = quark_default(name, mtype)
        if not base:
            raise Refused(f"steps {name}: Quark has no default for {mtype}; give `preset: FILE.json`")
    import dataclasses

    from quark.torch.quantization.config.config import _load_quant_algo_config_from_dict

    try:
        base = dataclasses.asdict(_load_quant_algo_config_from_dict(base))
    except (TypeError, ValueError, NotImplementedError) as exc:
        raise Refused(f"steps {name}: {exc}") from exc
    unknown = sorted(set(settings) - set(base))
    if unknown:
        raise Refused(
            f"steps {name}: unknown keys {unknown}; known: {sorted(k for k in base if k != 'name')}"
        )
    resolved = {**base, **settings, "name": name}
    try:
        _load_quant_algo_config_from_dict(resolved)
    except (TypeError, ValueError, NotImplementedError) as exc:
        raise Refused(f"steps {name}: {exc}") from exc
    return resolved


def _rel(modules: list[Module], decoder_path: str) -> dict[str, list[str]]:
    """Layer-relative module name -> the full names it stands for (``self_attn.q_proj``, ``mlp.experts.7.up_proj``)."""
    rx = re.compile(re.escape(decoder_path) + r"\.\d+\.(.+)$")
    out: dict[str, list[str]] = {}
    for m in modules:
        if mm := rx.match(m.name):
            out.setdefault(mm.group(1), []).append(m.name)
    return out


def _covers(rel: str, pattern: str) -> bool:
    # Quark fnmatches the pattern (and "*" + pattern for leaf names) against each block's module names
    return rel == pattern or fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(rel, "*" + pattern)


def resolve_steps(
    recipe: Recipe,
    mtype: str,
    hidden: int,
    modules: list[Module],
    formats: dict[str, W4 | None],
    errors: list[str],
    warnings: list[str],
) -> list[dict[str, Any]]:
    names = recipe.step_names()
    if names == ["imatrix"]:
        names = ["imatrix", "imatrix_apply"]  # the collector's companion, implied
    order_errors = check_order(names, METHODS)
    errors.extend(order_errors)
    if order_errors:
        return []
    names = [n for n in names if n != "rtn"]
    if any(e for e in errors if "unknown method" in e or "backpropagation" in e):
        return []
    settings = {next(iter(s)).lower(): next(iter(s.values())) for s in recipe.steps}
    if settings.get("rtn"):
        errors.append("rtn has no recipe settings; its observer and rounding are Quark defaults")
    out: list[dict[str, Any]] = []
    for name in names:
        try:
            d = step_config(name, settings.get(name), mtype, hidden)
        except Refused as e:
            errors.append(str(e))
            continue
        errors.extend(method_problems(name, d))
        if name == "rotation":
            size = int(d.get("rotation_size") or hidden)
            if size <= 0 or hidden % size or size & (size - 1) and size != hidden:
                errors.append(f"steps rotation: rotation_size {size} must divide the hidden size {hidden}")
        decoder_path = d.get("model_decoder_layers")
        if decoder_path and "inside_layer_modules" in d:
            rel = _rel(modules, decoder_path)
            kept, dropped = [], []
            for p in d.get("inside_layer_modules") or []:
                hit = [full for r, fulls in rel.items() if _covers(r, p) for full in fulls]
                if not hit:
                    dropped.append(p)
                elif all(formats.get(n) is None for n in hit):
                    dropped.append(p)  # only bf16 modules: nothing for the solver to quantize there
                else:
                    kept.append(p)
            if (
                dropped
                and name in settings
                and settings[name]
                and "inside_layer_modules" in (settings[name] or {})
            ):
                errors.append(f"steps {name}: inside_layer_modules {dropped} match no quantized module")
            elif dropped:
                warnings.append(f"steps {name}: left out {dropped} (no quantized module there)")
            if not kept:
                errors.append(f"steps {name}: its modules cover no quantized Linear")
            d["inside_layer_modules"] = kept
        if name in ("awq", "autosmoothquant") and decoder_path:
            rel = _rel(modules, decoder_path)
            groups = [g for g in d.get("scaling_layers") or [] if isinstance(g, dict)]
            for grp in groups:
                for p in grp.get("layers") or []:
                    if not any(_covers(r, p) for r in rel):
                        errors.append(
                            f"steps {name}: scaling layer {p!r} matches nothing under {decoder_path}.N"
                        )
            # Quark folds whatever fits; only some folds leave the float model unchanged on this architecture
            quantized = {r: any(formats.get(n) is not None for n in fulls) for r, fulls in rel.items()}
            errors.extend(scaling_problems(name, mtype, groups, quantized))
        out.append(d)
    if names == ["imatrix", "imatrix_apply"] and len(out) == 2:
        # A collector and consumer must share one path, and parallel builds cannot share imatrix.safetensors.
        collector_settings = settings.get("imatrix") or {}
        consumer_settings = settings.get("imatrix_apply") or {}
        path = collector_settings.get(
            "output_path",
            str(
                Path(recipe.out or "checkpoint").with_name(
                    Path(recipe.out or "checkpoint").name + ".imatrix.safetensors"
                )
            ),
        )
        if consumer_settings.get("imatrix_path", path) != path:
            errors.append("imatrix_apply.imatrix_path must equal imatrix.output_path")
        out[0]["output_path"] = path
        out[1]["imatrix_path"] = path
    return out


def quark_config(p: Plan):
    """The Quark ``QConfig`` of a plan (imports Quark)."""
    from quark.torch import LLMTemplate
    from quark.torch.quantization.config.config import _load_quant_algo_config_from_dict

    template = LLMTemplate.get(p.model_type)
    algo_configs = {d["name"]: _load_quant_algo_config_from_dict(dict(d)) for d in p.steps if len(d) > 1}
    layer_config = p.layer_config()
    if os.environ.get("QUARK_FUSED_MOE_ALGO", "0") == "1":  # set by build.packed_experts
        # Packed experts (build.packed_experts): Quark accepts a scheme only for the whole expert block, so the
        # per-expert entries collapse to one block pattern; every expert of a bank has one format (`plan`).
        expert = {m: v for m, v in layer_config.items() if EXPERT.match(m)}
        if expert:
            schemes = set(expert.values())
            if len(schemes) != 1:
                raise Refused(f"QUARK_FUSED_MOE_ALGO=1 needs one format for every routed expert, got {sorted(schemes)}")
            layer_config = {m: v for m, v in layer_config.items() if m not in expert} | {"*.mlp.experts": schemes.pop()}
    return template.get_config(
        scheme=p.default.quark_scheme,
        algorithm=[d["name"] for d in p.steps] or None,
        layer_config=layer_config or None,
        exclude_layers=p.exclude(),
        algo_configs=algo_configs or None,
    )
