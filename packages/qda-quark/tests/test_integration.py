"""Quark toolset dispatch and the knowledge actually installed for the agent."""

from datetime import UTC, datetime

import yaml
from qda_quark.agent_plugin import write_skill
from qda_quark.cli import trusted_build


def test_trusted_build_calls_quark_and_resolves_original_recipe_paths(tmp_path, monkeypatch):
    import qda_quark.build as implementation

    seen = []
    monkeypatch.setattr(implementation, "build", lambda recipe: seen.append(recipe))
    copied = tmp_path / "copied.yaml"
    copied.write_text(
        yaml.safe_dump({"model": "original", "out": "user-output", "calib": {"file": {"path": "data.jsonl"}}})
    )
    base = tmp_path / "recipe-home"
    trusted_build(str(copied), ["seed=7"], str(base), str(tmp_path / "private-output"))
    recipe = seen[0]
    assert recipe.model == str(base / "original")
    assert recipe.calib["file"]["path"] == str(base / "data.jsonl")
    assert recipe.out == str(tmp_path / "private-output") and recipe.seed == 7


def test_installed_skill_and_task_use_native_quark(tmp_path):
    from qda_agent.prompt import task_statement

    write_skill(tmp_path)
    refs = tmp_path / "references"
    assert (refs / "methods" / "grid-gptq.md").is_file() and (refs / "phenomena").is_dir()
    assert "### `imatrix_apply`" in (refs / "capability.md").read_text()
    for name in ("capability", "stacking", "selection", "recipes", "quark-bugs"):
        assert (refs / f"{name}.md").is_file()
    capability = (refs / "capability.md").read_text()
    assert "importance_weighting" in capability and "generated from the installed Quark" in capability
    now = datetime.now(UTC)
    task = task_statement(
        model="original",
        fmt="w4a16",
        n_cards=1,
        start=now,
        deadline=now,
        baselines=["baseline"],
        metric="kl",
        final_rules="best",
        eval_max_tokens=128,
        budget_bpw=4.5,
        format_menu=["w4a16", "bf16"],
        require_build_receipt=True,
        max_kl=1.0,
        gen_max_tokens=128,
        quant_backend="quark",
        tools=[],
    )
    assert "native Quark" in task and "QDA quantization algorithms\nare excluded" in task
    assert "llm-compressor's uniform default" not in task
    # the engine facts are text (not a rendered tuple), and no QDA-only plugin/source route is offered
    assert "\nEngine facts: native Quark" in task and "('Engine facts" not in task
    assert "go through plugins" not in task and "change in `src/`" not in task
    assert "judge's own copies of qda-quark and AMD Quark" in task
