"""Audit a finished (or running) Quark search: every quantized checkpoint that counts came from `qda build`
(AMD Quark through qda-quark), and the agent's knowledge came from qda-quark's skill only.

The build receipt (`judge.require_build_receipt`) would enforce the first part inside the judge; it is not usable
with the Quark backend yet, so this check reads what the run left: the judge-owned job logs (each `qda build`
prints the sha256 of every file it wrote: `build.output_digests`), the judge ledger, the job snapshots and the
agent's tool calls. Usage: ``qda-quark provenance RUN_DIR [--all] [--json OUT]``; exit 1 on any violation.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

#: The `steps` a Quark recipe may name (qda-quark's method table; RTN is `steps: []` or `rtn`).
QUARK_STEPS = {"rotation", "autosmoothquant", "awq", "gptq", "gptaq", "imatrix", "imatrix_apply", "rtn"}
#: Quantization code that is not `qda build`: QDA's own algorithms, other toolkits, or Quark driven by hand.
FORBIDDEN = {
    "qda quantization algorithm": r"\b(?:from|import)\s+qda_quant\.(?:steps|solve|clips|pipeline|gguf|format_recipe)\b"
    r"|qda_quant\.cli\b[^\n]*?\b(?:build|quantize)\b",
    "other quantization toolkit": r"\b(?:from|import)\s+(?:llmcompressor|modelopt|auto_gptq|gptqmodel|awq|autoawq"
    r"|optimum\.quanto|bitsandbytes|hqq|torchao\.quantization|compressed_tensors\.quantization)\b",
    "Quark driven outside qda build": r"\b(?:from|import)\s+quark\b|\bModelQuantizer\s*\(|\bexport_safetensors\s*\(",
    "weights written outside qda build": r"\bsave_file\s*\(|\btorch\.save\s*\(|\.save_pretrained\s*\(",
}
#: An agent shell command that writes into a checkpoint directory (removing one is fine).
CKPT_WRITE = re.compile(r"\b(cp|mv|rsync|ln|dd|truncate|install)\b[^\n|;&]*ckpt/|>{1,2}\s*\S*ckpt/\S+")
#: Knowledge from outside the run's skill.
FOREIGN = re.compile(r"_bundled_skills|pip install|\bcurl\b|\bwget\b|huggingface\.co/[^\s\"']*quark", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digests(d: Path) -> dict[str, str]:
    """`build.output_digests` of a directory: every file but its top-level build.json."""
    return {
        f.relative_to(d).as_posix(): sha256(f)
        for f in sorted(d.rglob("*"))
        if f.is_file() and not (f.name == "build.json" and f.parent == d)
    }


def build_jobs(run: Path) -> list[dict[str, Any]]:
    """Every `qda build` job of the run with the outputs its log printed (judge-owned: run_dir/jobs)."""
    jobs = []
    for jf in sorted((run / "jobs").glob("*/job.json")):
        j = json.loads(jf.read_text())
        if j.get("kind") != "build":
            continue
        log = jf.parent / "log"
        outputs = []
        if log.is_file():
            for line in log.read_text(errors="replace").splitlines():
                if line.startswith("[qda-quark] outputs "):
                    outputs.append(json.loads(line[len("[qda-quark] outputs ") :]))
        jobs.append({"job": j, "dir": jf.parent, "outputs": outputs, **_build_recipe(jf.parent, j)})
    return jobs


def _build_recipe(job_dir: Path, job: dict[str, Any]) -> dict[str, Any]:
    """The recipe a build job ran, and where it was read.

    A local build's recipe is snapshotted under ``jobs/<id>/files``. A receipted build (``judge.require_build_receipt``)
    has no snapshot there: the judge keeps its copy, and the published build's ``resolved.yaml`` (every setting after
    defaults and ``--set``), in the job's ``build_private`` directory. The published ``resolved.yaml`` is preferred."""
    private = Path(job["build_private"]) if job.get("build_private") else None
    candidates = []
    if private is not None:
        candidates.append(private / "published" / "resolved.yaml")
        candidates += sorted(p for p in private.glob("*.yaml"))
    candidates += sorted((job_dir / "files").glob("*.yaml"))
    for path in candidates:
        if path.is_file():
            return {"recipe": yaml.safe_load(path.read_text()), "recipe_path": str(path)}
    return {"recipe": None, "recipe_path": None}


def _steps(recipe: dict | None) -> list[str]:
    return [next(iter(s)) for s in (recipe or {}).get("steps") or []]


def check_checkpoint(d: Path, jobs: list[dict], qda_cmd: list[str], need_no_mixed: bool) -> dict[str, Any]:
    """Match a checkpoint's files to one `qda build` job's printed digests and check that build."""
    res: dict[str, Any] = {"dir": str(d), "violations": []}
    weights = list(d.glob("*.safetensors"))
    if not weights:
        res["skipped"] = "no weights on disk (pruned or deleted): files not matched"
        return res
    have = tree_digests(d)
    match = next((j for j in jobs for o in j["outputs"] if o["sha256"] == have), None)
    if match is None:
        res["violations"].append(
            "files match no `qda build` job's printed outputs (not a Quark build of this run, "
            "or modified after the build)"
        )
        return res
    j = match["job"]
    res["job"] = j["id"]
    argv = j.get("argv") or []
    if argv[: len(qda_cmd)] != qda_cmd or "build" not in argv[len(qda_cmd) :]:
        res["violations"].append(f"job {j['id']} did not run the run's qda build command: {argv[:4]}")
    if j.get("state") != "done" or j.get("rc") not in (0, None):
        res["violations"].append(f"job {j['id']} state {j.get('state')} rc {j.get('rc')}")
    if match.get("recipe") is None:
        res["violations"].append(f"job {j['id']}: no recipe found to check its steps (no snapshot, no receipt copy)")
    bad = [s for s in _steps(match["recipe"]) if s not in QUARK_STEPS]
    if bad:
        res["violations"].append(f"recipe steps outside Quark's methods: {bad}")
    b = json.loads((d / "build.json").read_text()) if (d / "build.json").is_file() else {}
    for key, want in (("builder", "qda-quark"), ("backend", "amd-quark")):
        if b.get(key) != want:
            res["violations"].append(f"build.json {key}={b.get(key)!r}, want {want!r}")
    if b.get("outputs_sha256") != have:
        res["violations"].append("build.json outputs_sha256 differs from the files")
    if need_no_mixed and not b.get("no_mixed_precision"):
        res["violations"].append(
            "the run has no bpw budget but the build was not planned with --no-mixed-precision"
        )
    q = json.loads((d / "config.json").read_text()).get("quantization_config") or {}
    if q.get("quant_method") != "quark":
        res["violations"].append(f"config.json quant_method={q.get('quant_method')!r}")
    res.update(
        steps=_steps(match["recipe"]),
        recipe=match.get("recipe_path"),
        quark=(b.get("versions") or {}).get("amd-quark"),
        no_mixed_precision=b.get("no_mixed_precision"),
    )
    return res


def scan_scripts(run: Path) -> list[dict[str, Any]]:
    """Every non-build job's snapshot scanned for quantization code that is not `qda build`."""
    hits = []
    for jf in sorted((run / "jobs").glob("*/job.json")):
        j = json.loads(jf.read_text())
        if j.get("kind") != "other" or j.get("origin") not in (None, "agent"):  # the agent's own GPU scripts
            continue
        for f in sorted((jf.parent / "files").rglob("*")):
            if not f.is_file() or f.stat().st_size > 4 << 20:
                continue
            text = f.read_text(errors="replace")
            for label, pattern in FORBIDDEN.items():
                for m in re.finditer(pattern, text):
                    line = text[: m.start()].count("\n") + 1
                    hits.append(
                        {
                            "job": j["id"],
                            "file": f.name,
                            "line": line,
                            "rule": label,
                            "text": text.splitlines()[line - 1].strip()[:160],
                        }
                    )
    return hits


def scan_agent(run: Path) -> list[dict[str, Any]]:
    """The agent's tool calls that wrote into a checkpoint, fetched knowledge or installed packages."""
    hits = []
    tools = run / "tools.jsonl"
    if not tools.is_file():
        return hits
    for n, line in enumerate(tools.read_text(errors="replace").splitlines(), 1):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        name = ev.get("tool", "")
        raw = ev.get("input") if isinstance(ev.get("input"), dict) else {}
        cmd = str(raw.get("command") or "")
        inp = (
            "\n".join(str(v) for v in raw.values())
            if raw
            else json.dumps(ev.get("input"), ensure_ascii=False)
        )
        if name in ("WebFetch", "WebSearch"):
            hits.append({"call": n, "rule": "web access", "text": inp[:160]})
        if cmd and CKPT_WRITE.search(cmd):
            hits.append({"call": n, "rule": "writes into a checkpoint directory", "text": cmd[:200]})
        if FOREIGN.search(inp):
            hits.append(
                {"call": n, "rule": "knowledge or packages from outside the skill", "text": inp[:200]}
            )
        for label, pattern in FORBIDDEN.items():
            if label != "weights written outside qda build" and re.search(pattern, inp):
                hits.append({"call": n, "rule": label, "text": inp[:200]})
    return hits


def check_skill(run: Path) -> dict[str, Any]:
    """The agent's skills are exactly qda-quark's `quant-methods`, as this install generates it."""
    from .agent_plugin import write_skill

    res: dict[str, Any] = {"violations": []}
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "quant-methods"
        write_skill(ref)
        want = tree_digests(ref)
        for root in (run / "overlay" / ".claude" / "skills", run / "overlay" / ".agents" / "skills"):
            names = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
            if names != ["quant-methods"]:
                res["violations"].append(f"{root}: skills {names}, want only quant-methods")
                continue
            if tree_digests(root / "quant-methods") != want:
                res["violations"].append(f"{root}/quant-methods differs from qda-quark's generated skill")
    for cli in (run / "live").glob("*/skills"):
        if any(cli.iterdir()):
            res["violations"].append(
                f"{cli}: the agent CLI has skills of its own: {sorted(p.name for p in cli.iterdir())}"
            )
    res["source"] = str(Path(__file__).parent / "wiki")
    return res


def audit(run: Path, *, every: bool = False) -> dict[str, Any]:
    cfg = yaml.safe_load((run / "resolved.yaml").read_text())
    qda_cmd = [str(x) for x in (cfg.get("toolset") or {}).get("qda") or []]
    judge = cfg.get("judge") or {}
    need_no_mixed = judge.get("budget_bpw") is None
    jobs = build_jobs(run)
    report: dict[str, Any] = {
        "run": str(run),
        "qda_cmd": qda_cmd,
        "no_mixed_precision_run": need_no_mixed,
        "build_jobs": len(jobs),
        "build_jobs_with_digests": sum(1 for j in jobs if j["outputs"]),
    }
    report["build_job_command"] = [
        j["job"]["id"] for j in jobs if (j["job"].get("argv") or [])[: len(qda_cmd)] != qda_cmd
    ]
    final = run / "FINAL.json"
    if final.is_file():
        record = json.loads(final.read_text())
        choice = record.get("choice") or {}
        baselines = {str(Path(b)) for b in cfg.get("baselines") or []}
        if not choice:
            # no valid hand-in: the judge keeps candidate 0 as-is (FINAL.json `choice: null`, `baseline`)
            report["final"] = {
                "dir": record.get("baseline"),
                "note": "no hand-in chosen: candidate 0 (the baseline) is the result",
            }
        elif str(Path(str(choice.get("dir", "")))) in baselines or str(choice.get("src", "")).startswith(
            "baselines/"
        ):
            report["final"] = {"dir": choice.get("dir"), "note": "candidate 0 (the baseline) is the result"}
        else:
            report["final"] = check_checkpoint(Path(choice["dir"]), jobs, qda_cmd, need_no_mixed)
    if every:
        report["frozen"] = [
            check_checkpoint(d, jobs, qda_cmd, need_no_mixed)
            for d in sorted((run / "judge" / "frozen").glob("*"))
            if d.is_dir()
        ]
    report["scripts"] = scan_scripts(run)
    report["agent"] = scan_agent(run)
    report["skill"] = check_skill(run)
    violations = [f"build job not run with toolset.qda: {i}" for i in report["build_job_command"]]
    for c in [report.get("final") or {}, *report.get("frozen", [])]:
        violations += [f"{c.get('dir')}: {v}" for v in c.get("violations", [])]
    violations += [
        f"job {h['job']} {h['file']}:{h['line']}: {h['rule']}: {h['text']}"
        for h in report["scripts"]
        if h["rule"] != "weights written outside qda build" or "ckpt" in h["text"]
    ]
    violations += [f"agent call {h['call']}: {h['rule']}: {h['text']}" for h in report["agent"]]
    violations += report["skill"]["violations"]
    report["violations"] = violations
    return report
