"""qda-quark provenance: the result must be one `qda build`'s output, byte for byte, and nothing else may have
quantized; the agent's skill must be qda-quark's."""

import json
from pathlib import Path

import pytest
import yaml
from qda_quark import provenance as pv
from qda_quark.agent_plugin import write_skill
from qda_quark.build import output_digests

QDA = ["/venv/bin/python3", "-m", "qda_quark.cli", "--no-mixed-precision"]


def _ckpt(d: Path, payload: bytes = b"weights") -> Path:
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(payload)
    (d / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "quark"}}))
    (d / "resolved.yaml").write_text("steps: []\n")
    return d


def _run(
    tmp: Path, ckpt: Path, *, argv=None, steps=None, no_mixed=True, extra_jobs=(), tools=(), budget=None
):
    run = tmp / "run"
    (run / "overlay" / ".claude" / "skills").mkdir(parents=True)
    (run / "overlay" / ".agents" / "skills").mkdir(parents=True)
    for root in ("overlay/.claude/skills", "overlay/.agents/skills"):
        write_skill(run / root / "quant-methods")
    outputs = output_digests(ckpt)
    (ckpt / "build.json").write_text(
        json.dumps(
            {
                "builder": "qda-quark",
                "backend": "amd-quark",
                "outputs_sha256": outputs,
                "no_mixed_precision": no_mixed,
                "versions": {"amd-quark": "0.14+863e92aa0f0"},
            }
        )
    )
    job = run / "jobs" / "0001-a" / "files"
    job.mkdir(parents=True)
    (job / "a.yaml").write_text(
        yaml.safe_dump({"out": str(ckpt), "steps": steps or [{"rotation": {}}, {"gptq": {}}]})
    )
    (job.parent / "job.json").write_text(
        json.dumps(
            {
                "id": "0001-a",
                "kind": "build",
                "origin": "agent",
                "state": "done",
                "rc": 0,
                "argv": argv or [*QDA, "build", str(job / "a.yaml")],
            }
        )
    )
    (job.parent / "log").write_text(
        "[qda-quark] plan: {}\n[qda-quark] outputs "
        + json.dumps({"out": str(ckpt), "sha256": outputs})
        + "\n"
    )
    for i, (name, text) in enumerate(extra_jobs, 2):
        d = run / "jobs" / f"000{i}-{name}" / "files"
        d.mkdir(parents=True)
        (d / f"{name}.sh").write_text(text)
        (d.parent / "job.json").write_text(
            json.dumps({"id": f"000{i}-{name}", "kind": "other", "origin": "agent"})
        )
    (run / "tools.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tools))
    judge = {} if budget is None else {"budget_bpw": budget}
    (run / "resolved.yaml").write_text(
        yaml.safe_dump({"toolset": {"qda": QDA}, "judge": judge, "baselines": ["/b0"]})
    )
    (run / "FINAL.json").write_text(json.dumps({"choice": {"dir": str(ckpt), "kind": "handin"}}))
    return run


def test_output_digests_skip_only_the_top_level_build_json(tmp_path):
    d = _ckpt(tmp_path / "c")
    (d / "build.json").write_text("{}")
    assert set(output_digests(d)) == {"model.safetensors", "config.json", "resolved.yaml"}


def test_a_quark_build_result_passes(tmp_path):
    ckpt = _ckpt(tmp_path / "c")
    r = pv.audit(_run(tmp_path, ckpt))
    assert (
        r["violations"] == []
        and r["final"]["job"] == "0001-a"
        and r["final"]["steps"] == ["rotation", "gptq"]
    )


@pytest.mark.parametrize(
    ("tamper", "why"),
    [
        (lambda c, run: (c / "model.safetensors").write_bytes(b"edited"), "match no `qda build`"),
        (lambda c, run: None, None),
    ],
)
def test_files_changed_after_the_build_are_caught(tmp_path, tamper, why):
    ckpt = _ckpt(tmp_path / "c")
    run = _run(tmp_path, ckpt)
    tamper(ckpt, run)
    v = pv.audit(run)["violations"]
    assert (any(why in x for x in v)) if why else v == []


def test_a_non_quark_step_another_command_or_a_mixed_build_fails(tmp_path):
    ckpt = _ckpt(tmp_path / "c")
    v = pv.audit(
        _run(
            tmp_path,
            ckpt,
            steps=[{"gsq": {}}],
            argv=["python", "-m", "qda_quant.cli", "build", "x"],
            no_mixed=False,
        )
    )["violations"]
    assert any("outside Quark's methods" in x for x in v)
    assert any("not run with toolset.qda" in x for x in v)
    assert any("--no-mixed-precision" in x for x in v)


def test_quantization_code_in_the_agents_jobs_and_calls_is_reported(tmp_path):
    ckpt = _ckpt(tmp_path / "c")
    jobs = [
        ("selfgen", "from vllm import LLM\nllm.generate(p)\n"),  # allowed
        (
            "q",
            "from llmcompressor import oneshot\nfrom quark.torch import ModelQuantizer\n"
            "from qda_quant.steps import gptq\nsave_file(sd, 'ckpt/x/model.safetensors')\n",
        ),
    ]
    tools = [
        {"tool": "Bash", "input": {"command": "cp /tmp/w.safetensors ckpt/r1/model.safetensors"}},
        {"tool": "Bash", "input": {"command": "cat recipes/a.yaml  # steps: [{awq: {}}]"}},  # allowed
        {"tool": "WebSearch", "input": {"query": "quark gptq"}},
        {"tool": "Bash", "input": {"command": "pip install autoawq"}},
    ]
    r = pv.audit(_run(tmp_path, ckpt, extra_jobs=jobs, tools=tools))
    rules = sorted({h["rule"] for h in r["scripts"]})
    assert rules == [
        "Quark driven outside qda build",
        "other quantization toolkit",
        "qda quantization algorithm",
        "weights written outside qda build",
    ]
    assert all(h["job"].endswith("-q") for h in r["scripts"])
    agent = {h["rule"] for h in r["agent"]}
    assert agent == {
        "writes into a checkpoint directory",
        "web access",
        "knowledge or packages from outside the skill",
    }
    assert len(r["violations"]) == len(r["scripts"]) + len(r["agent"])


def test_a_foreign_or_edited_skill_fails(tmp_path):
    ckpt = _ckpt(tmp_path / "c")
    run = _run(tmp_path, ckpt)
    (run / "overlay/.claude/skills/quant-methods/references/gptq.md").write_text("edited")
    (run / "overlay/.agents/skills/quark-torch-ptq").mkdir()
    v = pv.audit(run)["violations"]
    assert any("differs from qda-quark's generated skill" in x for x in v)
    assert any("want only quant-methods" in x for x in v)


def test_candidate_0_as_the_result_is_reported_not_matched(tmp_path):
    ckpt = _ckpt(tmp_path / "c")
    run = _run(tmp_path, ckpt)
    (run / "FINAL.json").write_text(json.dumps({"choice": {"dir": "/b0", "kind": "handin"}}))
    assert "baseline" in pv.audit(run)["final"]["note"]


def test_no_hand_in_keeps_candidate_0_and_is_reported(tmp_path):
    """A run stopped before any valid hand-in writes `choice: null`; the audit reports candidate 0, not a crash."""
    run = _run(tmp_path, _ckpt(tmp_path / "c"))
    (run / "FINAL.json").write_text(
        json.dumps({"choice": None, "baseline": "/b0", "reason": "no valid hand-in"})
    )
    final = pv.audit(run)["final"]
    assert final["dir"] == "/b0" and "baseline" in final["note"]


def _to_receipted(run: Path, steps) -> Path:
    """The layout of a receipted build: no `files/` snapshot; the judge's recipe copy and the published
    `resolved.yaml` live in the job's `build_private` directory."""
    import shutil

    job = run / "jobs" / "0001-a"
    shutil.rmtree(job / "files", ignore_errors=True)
    private = run / "judge" / "builds" / "tmpx"
    (private / "published").mkdir(parents=True, exist_ok=True)
    (private / "a.yaml").write_text(yaml.safe_dump({"steps": [{"gptq": {}}]}))
    (private / "published" / "resolved.yaml").write_text(yaml.safe_dump({"steps": steps}))
    j = json.loads((job / "job.json").read_text())
    j["build_private"] = str(private)
    (job / "job.json").write_text(json.dumps(j))
    return private


def test_a_receipted_builds_steps_are_read_from_its_published_resolved_recipe(tmp_path):
    ckpt = _ckpt(tmp_path / "ckpt")
    run = _run(tmp_path, ckpt)
    private = _to_receipted(run, [{"rotation": {}}, {"gptq": {}}])
    r = pv.audit(run)
    assert not r["violations"], r["violations"]
    assert r["final"]["steps"] == ["rotation", "gptq"]
    assert r["final"]["recipe"] == str(private / "published" / "resolved.yaml")
    _to_receipted(run, [{"rotation": {}}, {"scale_kd": {}}])  # a step that is no Quark method
    assert any("outside Quark" in v for v in pv.audit(run)["violations"])


def test_a_build_without_any_recipe_copy_is_a_violation(tmp_path):
    ckpt = _ckpt(tmp_path / "ckpt")
    run = _run(tmp_path, ckpt)
    import shutil

    shutil.rmtree(run / "jobs" / "0001-a" / "files")
    assert any("no recipe found" in v for v in pv.audit(run)["violations"])
