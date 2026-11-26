"""qda-agent plugins (entry points): the ``quark`` toolset and its components.

* ``quark`` -- ``qda build`` / ``qda plan`` run by ``qda-quark`` (AMD Quark); the TASK.md section says what a recipe
  holds, which formats and methods exist and which rules ``qda plan`` enforces.
* ``quark_bpw`` -- ``bpw DIR`` with the judge's rule (a recipe is priced by ``qda plan``, not ``bpw --plan``).
* ``quark_wiki`` -- the ``quant-methods`` skill rewritten for Quark: one card per method (from
  :data:`qda_quark.methods.METHODS`), the stacking rules and the known Quark bugs the plan steers around.
* toolset ``quark`` -- the ``qda`` toolset with these in place of qda-quant's build, bpw and wiki, without
  qda-quant-only tools (``fisher``, ``probe``, ``source``).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import ClassVar, Literal

from qda_agent.components import SKILL_DIRS, Baselines, Component, Qda, Run
from qda_agent.toolsets import Toolset

from .methods import METHODS, PINNED

NOTES = Path(__file__).parent / "wiki"


class QuarkBuild(Qda):
    """`qda build` and `qda plan` of a Quark W4A16 recipe (`qda-quark`): the same verbs, AMD Quark behind them."""

    name: Literal["quark"] = "quark"  # type: ignore[assignment]

    section_text: ClassVar[str] = (
        "- `qda build RECIPE.yaml [--set key=value ...]` builds a checkpoint with AMD Quark as a GPU job (one card;\n"
        "  the bf16 model is loaded whole) and exports native Quark W4A16 (quant_method: quark). A recipe names `model`,\n"
        "  `out`, `format` (qda's names: `w4a16` = int4 asymmetric group 128; `w4a16-sym-g128`, `w4a16-asym-g64`,\n"
        "  `w4a16-sym-g32`, ...), `formats` (`{glob: format | bf16}`, first match wins; a `bf16` entry is a mixed-\n"
        "  precision exception, allowed only when Budget and formats below gives a bpw budget), `ignore` (Linears\n"
        "  kept bf16; default: GDN in_proj_a/b, the shared expert, routers, head, vision, MTP; changing it is also\n"
        "  an exception), `steps` (Quark methods in\n"
        "  order, `[{rotation: {}}, {gptq: {damp_percent: 0.01}}]`; none = round to nearest) and `calib`\n"
        "  (`calib: {file: {path: data.jsonl, samples: 128, seqlen: 2048}}`; also `mix`, `slice`, `selfgen`, `hf`),\n"
        "  and may set `seed`. Build only from the original float model. All transforms, scale fitting and rounding\n"
        "  must use Quark; QDA quantization algorithms and quantized-model tuning are outside this search. Methods: `rotation` (QuaRot R1, offline), `autosmoothquant`, `awq` (quantizes\n"
        "  itself: nothing after it), `imatrix`, one solver `gptq` or `gptaq` (or Quark RTN); a step's settings are\n"
        "  Quark's config fields over Quark's per-model default, or `preset: FILE.json`. Routed experts are stored\n"
        "  symmetric (`w4a16` resolves them to `w4a16-sym-g128`; vLLM on ROCm serves symmetric experts only).\n"
        "  `--set` overrides a dotted key (`--set out=ckpt/b --set steps.0.gptq.damp_percent=0.05`). Every build\n"
        "  writes `resolved.yaml` and `build.json` into its output dir. `qda plan RECIPE.yaml` resolves every\n"
        "  module's format, prices the bpw and refuses, without a GPU, what would not build or serve and settings\n"
        "  that hit known Quark bugs; `qda methods` lists the methods and their settings;\n"
    )
    subcommands: ClassVar[dict[str, tuple[str, ...]]] = {"qda": ("build", "plan", "methods")}


class QuarkBpw(Component):
    """`bpw DIR` with the judge's rule; a Quark recipe is priced by `qda plan` (no `--plan` here)."""

    name: Literal["quark_bpw"] = "quark_bpw"
    commands: ClassVar[tuple[str, ...]] = ("bpw",)

    section_text: ClassVar[str] = (
        "- `bpw DIR` prices a checkpoint you made with the judge's own rule (bits per quantized weight: its\n"
        "  decoder Linears' packed codes, scales and zero points, bf16 modules at 16 bits, over the original's\n"
        "  decoder-Linear weight count) and compares it with the budget, if the run has one; `qda plan RECIPE.yaml`\n"
        "  prices a recipe\n"
        "  before it is built;\n"
    )


# ------------------------------------------------------------------------------------------------ the skill
# The pages under `wiki/` are authored; two things are generated at install so they cannot drift: the index tables
# of SKILL.md (from the cards and phenomena pages, by the rules of qda-agent's own skill index) and the settings
# section of capability.md (from the installed Quark's config classes, its per-model defaults and `methods.py`).

PHENOMENA_HEADING = "## Phenomenon -> how to see it on your model -> mechanisms"
CARDS_HEADING = "## Cards"
SUMMARY_CHARS, CELL_CHARS = 88, 120
#: Card name prefix -> its kind in the index, in index order.
GROUPS = (
    ("rot", "rotation"),
    ("cond", "conditioner (scale smoothing), MoE"),
    ("grid", "grid, quantizer, solver"),
    ("alloc", "which modules stay bf16"),
)
#: The steps whose settings capability.md lists, in recipe order.
STEPS = ("rotation", "autosmoothquant", "awq", "imatrix", "imatrix_apply", "rtn", "gptq", "gptaq")


def _field(text: str, name: str) -> str:
    import re

    m = re.search(rf"^{re.escape(name)}:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def _first_clause(s: str, limit: int) -> str:
    import re

    s = re.split(r"(?<=[a-z)])[;.](?:\s|$)", s)[0].strip().rstrip(".;,")
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + "..."


def index_tables(root: Path = NOTES) -> dict[str, list[str]]:
    """SKILL.md's two tables, rendered from the pages under ``root`` (``methods/`` and ``phenomena/``)."""
    cards: dict[str, tuple[str, bool]] = {}
    for page in sorted((root / "methods").glob("*.md")):
        text = page.read_text()
        cards[page.stem] = (
            _first_clause(_field(text, "Addresses").split("Measured as:")[0], SUMMARY_CHARS),
            _field(text, "Inference overhead").lower().startswith("none"),
        )
    phenomena = []
    for page in sorted((root / "phenomena").glob("*.md")):
        text = page.read_text()
        named = [c.strip() for c in _field(text, "Cards").split(",") if c.strip()]
        links = " ".join(f"[{c}](references/methods/{c}.md)" for c in named)
        phenomena.append(
            f"| [{page.stem}](references/phenomena/{page.stem}.md): "
            f"{_first_clause(_field(text, 'Observable'), CELL_CHARS)} | "
            f"{_first_clause(_field(text, 'How to see it on your own model'), CELL_CHARS)} | {links} |"
        )
    kind = dict(GROUPS)
    order = {prefix: n for n, (prefix, _) in enumerate(GROUPS)}
    rows = [
        f"| [{card}](references/methods/{card}.md) | {kind.get(card.split('-')[0], 'other')} | {addresses} | "
        f"{'' if free else '*'} |"
        for card, (addresses, free) in sorted(
            cards.items(), key=lambda item: (order.get(item[0].split("-")[0], len(order)), item[0])
        )
    ]
    return {
        PHENOMENA_HEADING: ["| phenomenon | how to see it on your own model | cards |", "|---|---|---|", *phenomena],
        CARDS_HEADING: ["| card | kind | addresses | |", "|---|---|---|---|", *rows],
    }


def skill_index(root: Path = NOTES) -> str:
    """SKILL.md: the authored text with its tables and counts filled from the pages."""
    tables = index_tables(root)
    counts = (
        f"{len(list((root / 'methods').glob('*.md')))} mechanism cards, "
        f"{len(list((root / 'phenomena').glob('*.md')))} phenomena"
    )
    text = (root / "SKILL.md").read_text()
    for mark, value in (
        ("{{COUNTS}}", counts),
        ("{{PHENOMENA_HEADING}}", PHENOMENA_HEADING),
        ("{{PHENOMENA_TABLE}}", "\n".join(tables[PHENOMENA_HEADING])),
        ("{{CARDS_HEADING}}", CARDS_HEADING),
        ("{{CARDS_TABLE}}", "\n".join(tables[CARDS_HEADING])),
    ):
        text = text.replace(mark, value)
    return text


def _shown(value: object) -> str:
    """A default as the settings table shows it: short values whole, architecture maps by their size."""
    import json

    if isinstance(value, dict):
        return f"(map: {', '.join(f'{k}: {len(v)} entries' for k, v in value.items())})"
    text = json.dumps(value, default=str)
    if isinstance(value, list) and len(text) > 96:
        return f"(list of {len(value)}; see below)"
    return f"`{text}`"


def step_settings() -> str:
    """capability.md's generated part: for each step, every field of the installed Quark's config class with
    Quark's default for each supported model type, what it does (``methods.py``) and whether a recipe may change it.
    A field Quark gains in a later version appears here without an edit of this package."""
    import json

    from .recipe import step_config

    models = (("qwen3_5", 4096), ("qwen3_5_moe", 2048))
    lines = [
        "",
        "## Step settings (generated from the installed Quark)",
        "",
        "Every field of each step's Quark config class, with Quark's default for a dense (`qwen3_5`) and a",
        "routed-expert (`qwen3_5_moe`) model. A recipe step gives only the fields it changes:",
        "`- gptq: {damp_percent: 0.02}`. `qda plan` refuses a field Quark does not have and a value marked fixed.",
        "",
    ]
    for name in STEPS:
        spec = METHODS[name]
        lines += [f"### `{name}`", "", spec.doc, ""]
        if name == "rtn":
            lines += ["No settings: `steps: []` (or `- rtn: {}`); the grid and rounding are the format's.", ""]
            continue
        defaults = {m: step_config(name, None, m, hidden) for m, hidden in models}
        pinned = PINNED.get(name, {})
        lines += ["| field | default `qwen3_5` | default `qwen3_5_moe` | what it changes | recipe |", "|---|---|---|---|---|"]
        long: list[tuple[str, str, object]] = []
        for key in defaults["qwen3_5"]:
            if key == "name":
                continue
            values = [defaults[m][key] for m, _ in models]
            for (m, _), v in zip(models, values, strict=True):
                if isinstance(v, list) and len(json.dumps(v, default=str)) > 96:
                    long.append((key, m, v))
            if key in pinned:
                may = f"fixed at `{json.dumps(pinned[key][0])}`: {pinned[key][1]}"
            elif key in spec.settings:
                may = "may set"
            else:
                may = "architecture path; leave"
            what = spec.settings.get(key, FIELD_NOTES.get((name, key), FIELD_NOTES.get(("*", key), "")))
            lines.append(f"| `{key}` | {_shown(values[0])} | {_shown(values[1])} | {what} | {may} |")
        lines.append("")
        for key, m, v in long:
            lines += [f"`{name}.{key}` for `{m}`:", "", "```json", json.dumps(v), "```", ""]
    return "\n".join(lines)


#: What a field is, for the fields `methods.py` does not offer as settings (architecture paths and fixed switches).
FIELD_NOTES: dict[tuple[str, str], str] = {
    ("*", "model_decoder_layers"): "where the decoder blocks are in the model",
    ("*", "inside_layer_modules"): "the Linears of a block the solver covers, and the order it solves them in",
    ("rotation", "backbone"): "the module that holds embeddings, blocks and final norm",
    ("rotation", "scaling_layers"): "every reader and writer of the residual stream (this backend's preset)",
    ("rotation", "v_proj"): "R2 only", ("rotation", "o_proj"): "R2 only",
    ("rotation", "self_attn"): "R2/R3 only", ("rotation", "mlp"): "R4 only",
    ("rotation", "online_config"): "online rotation only",
    ("rotation", "smooth_positions"): "trainable smoothing only",
    ("rotation", "train_smooth"): "trainable smoothing only",
}


def write_skill(dst: Path) -> None:
    """The Quark ``quant-methods`` skill: SKILL.md (index rendered from the pages), the mechanism cards and
    phenomena pages, and the reference pages, with capability.md's settings read from the installed Quark."""
    dst.mkdir(parents=True, exist_ok=True)
    refs = dst / "references"
    for sub in ("methods", "phenomena"):
        shutil.copytree(NOTES / sub, refs / sub, dirs_exist_ok=True)
    for f in NOTES.glob("*.md"):
        if f.name != "SKILL.md":
            shutil.copyfile(f, refs / f.name)
    (dst / "SKILL.md").write_text(skill_index())
    with (refs / "capability.md").open("a") as f:
        f.write(step_settings())


class QuarkBaselines(Baselines):
    """Native Quark baseline gate and AMD/local provenance shown in TASK.md."""

    name: Literal["quark_baselines"] = "quark_baselines"

    def section(self, run: Run) -> str:
        return super().section(run) + (
            "- baseline policy: prefer an amd-published native Quark checkpoint of the original, pinned to a Hub\n"
            "  commit and admitted on ROCm. A local Quark GPTQ fallback is recorded explicitly in build.json;\n"
            "  AMD torchao/llm-compressor/GGUF releases do not qualify. See references/selection.md.\n"
        )

    def install(self, run: Run) -> None:
        import json

        for baseline in run.baselines:
            cfg = json.loads((baseline / "config.json").read_text())
            if cfg.get("quantization_config", {}).get("quant_method") != "quark":
                raise ValueError(f"{baseline}: Quark toolset requires a native Quark baseline")
        super().install(run)


class QuarkWiki(Component):
    """The `quant-methods` skill for AMD Quark W4A16, read-only in the workdir."""

    name: Literal["quark_wiki"] = "quark_wiki"

    def section(self, run: Run) -> str:
        how = "read-only" if run.walled else "your own copy"
        return (
            f"- `.claude/skills/quant-methods/` ({how}; also at `.agents/skills/quant-methods/`): AMD Quark's\n"
            "  W4A16 methods as mechanism cards (what each addresses, how to measure it, the Quark step and every\n"
            "  setting with its default), the phenomena they address, the calibration guide, the stacking rules\n"
            "  `qda plan` enforces and the baseline rule; start at its `SKILL.md`. The pages describe methods, not\n"
            "  results;\n"
        )

    def install(self, run: Run) -> None:
        for d in SKILL_DIRS:
            top, _, rest = d.partition("/")
            dst = run.ro(top) / rest / "quant-methods"
            if dst.exists():
                shutil.rmtree(dst)
            write_skill(dst)

    def protected(self, run: Run) -> list[str]:  # noqa: ARG002
        return [d.partition("/")[0] for d in SKILL_DIRS]


class Quark(Toolset):
    """The `qda` toolset with AMD Quark builds (`qda-quark`) and without the qda-quant-only parts.

    `fisher`, `probe` and `source` read or copy qda-quant (its step registry, its graph, its source), so a Quark
    search leaves them out; `qda` is the Quark build component, run by `qda-quark` unless `qda` names another
    program.
    """

    name: Literal["quark"] = "quark"  # type: ignore[assignment]
    preset: ClassVar[tuple[str, ...]] = (
        *("quark", "quark_bpw", "kl", "gencheck", "qsched", "handin", "quark_wiki"),
        *("data", "serve", "quark_baselines", "views"),
    )

    def qda_cmd(self) -> list[str]:
        """`qda-quark` beside the job interpreter, unless `qda` names the program."""
        if self.qda is not None:
            return list(self.qda)
        if self.python is not None:
            return [str(self.python), "-m", "qda_quark.cli"]
        return ["qda-quark"]


def register() -> None:
    """The ``qda.plugins`` hook: add the toolset and its components to qda-agent's registries."""
    from qda_agent.components import COMPONENTS
    from qda_agent.toolsets import TOOLSETS

    TOOLSETS.register("quark", "qda_quark.agent_plugin:Quark")
    for key, cls in (
        ("quark", "QuarkBuild"),
        ("quark_bpw", "QuarkBpw"),
        ("quark_wiki", "QuarkWiki"),
        ("quark_baselines", "QuarkBaselines"),
    ):
        COMPONENTS.register(key, f"qda_quark.agent_plugin:{cls}")
