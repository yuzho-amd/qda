"""The Quark `quant-methods` skill: complete for the installed Quark, consistent with `methods.py`, and free of
results (the same leak lint as qda-agent's own skill, on the pages that describe mechanisms)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from qda_quark import agent_plugin
from qda_quark.methods import METHODS, PINNED

WIKI = agent_plugin.NOTES
CARDS = sorted((WIKI / "methods").glob("*.md"))
PHENOMENA = sorted((WIKI / "phenomena").glob("*.md"))
PAGES = sorted(WIKI.rglob("*.md"))
CARD_FIELDS = ("Addresses", "Mechanism", "Effect", "Preconditions", "Inference overhead", "Pitfalls")
#: Cards that are not one Quark step: how to compare builds.
NOT_A_STEP = {"meas-small-difference"}


@pytest.fixture(scope="module")
def skill(tmp_path_factory) -> Path:
    dst = tmp_path_factory.mktemp("skill") / "quant-methods"
    agent_plugin.write_skill(dst)
    return dst


def test_skill_is_installed_whole(skill):
    assert (skill / "SKILL.md").read_text().startswith("---\nname: quant-methods\n")
    refs = skill / "references"
    for name in ("capability", "stacking", "calibration", "recipes", "selection", "quark-bugs"):
        assert (refs / f"{name}.md").is_file(), name
    assert sorted(p.name for p in (refs / "methods").glob("*.md")) == [p.name for p in CARDS]
    assert sorted(p.name for p in (refs / "phenomena").glob("*.md")) == [p.name for p in PHENOMENA]
    text = (skill / "SKILL.md").read_text()
    assert "{{" not in text
    assert f"{len(CARDS)} mechanism cards, {len(PHENOMENA)} phenomena" in text


def test_every_link_of_the_installed_skill_resolves(skill):
    link = re.compile(r"\]\(([^)#]+\.md)\)")
    for page in sorted(skill.rglob("*.md")):
        for target in link.findall(page.read_text()):
            if target.startswith("http"):
                continue
            assert (page.parent / target).is_file(), f"{page.relative_to(skill)} links {target}"


def test_index_lists_every_card_and_phenomenon(skill):
    text = (skill / "SKILL.md").read_text()
    for page in CARDS:
        assert f"(references/methods/{page.stem}.md)" in text, page.stem
    for page in PHENOMENA:
        assert f"(references/phenomena/{page.stem}.md)" in text, page.stem
    assert text.count("\n") <= 150 and len(text.encode()) <= 16_000  # an agent loads the whole index


@pytest.mark.parametrize("page", CARDS, ids=lambda p: p.stem)
def test_card_has_every_part_and_names_its_quark_step(page):
    text = page.read_text()
    assert text.startswith(f"# {page.stem}\n")
    for name in CARD_FIELDS:
        assert re.search(rf"^{re.escape(name)}: \S", text, re.M), f"{page.stem} has no `{name}:`"
    if page.stem not in NOT_A_STEP:
        m = re.search(r"^Quark step: (.+)$", text, re.M)
        assert m, f"{page.stem} names no Quark step"
        # every step and setting it names in backticks is one `methods.py` knows
        for step, field in re.findall(r"`([a-z_]+)\.([a-z_0-9]+)`", m.group(1)):
            assert step in METHODS, (page.stem, step)
            known = set(METHODS[step].settings) | set(PINNED.get(step, {}))
            assert field in known, f"{page.stem}: `{step}.{field}` is not a setting methods.py describes"


@pytest.mark.parametrize("page", PHENOMENA, ids=lambda p: p.stem)
def test_phenomenon_links_existing_cards(page):
    text = page.read_text()
    assert re.search(r"^Observable: \S", text, re.M) and re.search(r"^How to see it on your own model: \S", text, re.M)
    named = [c.strip() for c in re.search(r"^Cards: (.+)$", text, re.M).group(1).split(",")]
    have = {p.stem for p in CARDS}
    assert named and all(c in have for c in named), (page.stem, named)


def test_every_offered_method_is_described_and_every_setting_is_quarks(skill):
    """capability.md lists each step that `qda plan` accepts with every field of the installed Quark's config
    class; a setting `methods.py` describes that Quark does not have fails here."""
    from qda_quark.recipe import step_config

    capability = (skill / "references" / "capability.md").read_text()
    for name, spec in METHODS.items():
        if spec.status in ("ok", "companion"):
            assert f"### `{name}`" in capability, name
            if name == "rtn":
                continue
            fields = set(step_config(name, None, "qwen3_5", 4096)) - {"name"}
            section = capability.split(f"### `{name}`")[1].split("\n### ")[0]
            for field in fields:
                assert f"| `{field}` |" in section, f"{name}.{field} is missing from capability.md"
            fixed_in_source = {k for k in spec.settings if k not in fields}
            for k in fixed_in_source:  # a constant of Quark's source: described, and said not to be a setting
                assert "source" in spec.settings[k] or "not a recipe" in spec.settings[k], (name, k)
        else:
            assert f"`{name}`" in capability, f"{name} ({spec.status}) is not explained in capability.md"
    for step, pins in PINNED.items():
        if METHODS[step].status == "ok":
            for key in pins:
                assert f"| `{key}` |" in capability.split(f"### `{step}`")[1], (step, key)


# ------------------------------------------------------------------------------------------------- leak lint
# The rules of qda-agent's skill lint (tests/test_wiki.py there): a mechanism page carries no result of a model, no
# score, no benchmark name, no run name. The reference pages of this backend (capability, recipes, selection,
# quark-bugs, stacking) name the architectures the backend has presets for and file paths of Quark's source, so
# the model-name and path rules apply to the mechanism pages only; no page states a KL or a score.

B, E = r"(?<![\w-])", r"(?![\w-])"
RESULT_RULES = {
    "benchmark": re.compile(
        B + r"(?:aime\w*|hmmt\w*|gpqa(?:[-_ ]?diamond)?\w*|supergpqa|lcb\w*|livecodebench\w*|ifbench\w*|"
        r"ifeval\w*|mmlu(?:[-_ ]?pro)?\w*|math-?500|(?-i:MATH)|gsm8k|humaneval\w*|mbpp\w*|bbh|hellaswag|"
        r"winogrande|truthfulqa|mt-?bench|alpacaeval|scicode|olympiad\w*|amc\d*|aider|swe-?bench\w*|"
        r"codeforces|c-?eval|cmmlu|wikitext\w*|arc-?[ce])" + E,
        re.I,
    ),
    "eval-word": re.compile(r"\bleaderboard\b|\bscorecard\b|\baccurac\w+\b|\bpass@\w+|\bmain[- ]table\b", re.I),
    "result-number": re.compile(r"\d\s*%|\d\s*per\s?cent\b|\b\d+(?:\.\d+)?\s*(?:pp|percentage[- ]points?)\b|\bnats?\b", re.I),
    "kl-result": re.compile(
        r"\bKL\b[^.;]{0,40}?(?<![\w.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)|\bperplexit\w+\b|\bppl\b", re.I
    ),
    "outcome": re.compile(
        r"\b(?:ends?|lands?|finishes?)\s+(?:above|below)\s+(?:its|their)\b|\bbeats?\b|"
        r"\b(?:better|worse)\s+than\s+(?:its|their)\b",
        re.I,
    ),
    "voice": re.compile(r"\b(?:our|we|us)\b", re.I),
    "run-name": re.compile(r"\bround\s+[a-z]?\d+\b|\b(?:tier|holder)\s*\d\b|\bthis round\b|\bour runs?\b", re.I),
}
MECHANISM_RULES = RESULT_RULES | {
    "model-name": re.compile(
        B + r"(?:qwen\w*|llama(?!\.cpp)\w*|gemma\w*|deepseek\w*|mistral\w*|mixtral\w*|phi-?\d\w*|"
        r"gpt-?[0-9o]\w*|claude\w*|kimi\w*|glm-?\d\w*)" + E + r"|\b\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?\b",
        re.I,
    ),
    "abs-path": re.compile(r"(?<![\w.)\]}>:/~-])/[\w.-]+/|~/"),
}
URL = re.compile(r"https?://\S+")


def lint(text: str, rules: dict[str, re.Pattern[str]]) -> list[tuple[str, str]]:
    hits = []
    for line in text.splitlines():
        body = URL.sub(" ", line)
        if line.startswith("Source:"):
            body = re.sub(r'"[^"]*"', " ", body)  # a paper's title may name a model
        hits += [(rule, m.group(0)) for rule, pat in rules.items() if (m := pat.search(body))]
    return hits


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(WIKI)))
def test_page_states_no_result(page):
    mechanism = page.parent.name in ("methods", "phenomena") or page.name == "calibration.md"
    assert lint(page.read_text(), MECHANISM_RULES if mechanism else RESULT_RULES) == []


def test_the_lint_fires():
    assert lint("KL drops to 0.031 after it", RESULT_RULES) and lint("It cuts the error by 12%.", RESULT_RULES)
    assert lint("Measured on Qwen3-8B.", MECHANISM_RULES) and not lint("Measured on Qwen3-8B.", RESULT_RULES)
    assert lint("Group 64, damp 0.003 and 2,048 tokens; a larger share is not better.", MECHANISM_RULES) == []
