"""``qda-quark``: the ``qda`` program of a Quark search (same verbs as qda-quant's ``qda``).

    qda-quark plan  RECIPE.yaml [--set KEY=VALUE ...]   # resolve and check on the CPU, print the plan
    qda-quark build RECIPE.yaml [--set KEY=VALUE ...]   # build the checkpoint into `out`
    qda-quark methods                                   # the method table (what the agent's wiki shows)

``--set`` takes a dotted key and a YAML value: ``--set out=ckpt/c2 --set steps.0.gptq.damp_percent=0.05``.
Exit status: 0 done, 2 the recipe is refused (the message says why), 1 the build failed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml


def set_key(d: Any, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for i, k in enumerate(keys):
        key: Any = int(k) if isinstance(cur, list) else k
        if i == len(keys) - 1:
            if isinstance(cur, list) and key == len(cur):
                cur.append(value)
            else:
                cur[key] = value
            return
        if isinstance(cur, dict) and (key not in cur or cur[key] is None):
            cur[key] = [] if keys[i + 1].isdigit() else {}
        cur = cur[key]


def resolve_paths(raw: dict[str, Any], base: Path) -> dict[str, Any]:
    """Resolve local inputs against the recipe, including nested calibration sources."""

    def walk(value: Any) -> Any:
        if isinstance(value, list):
            return [walk(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in {
                "model",
                "out",
                "path",
                "preset",
                "output_path",
                "imatrix_path",
                "prompts",
                "contamination_index",
                "pool",
                "heldout",
            } and isinstance(item, str):
                path = Path(os.path.expandvars(item)).expanduser()
                result[key] = str(path if path.is_absolute() else base / path)
            else:
                result[key] = walk(item)
        return result

    return walk(raw)


def load(path: str, sets: list[str], *, base: str | None = None) -> dict[str, Any]:
    d = yaml.safe_load(Path(path).read_text()) or {}
    for s in sets:
        if "=" not in s:
            raise SystemExit(f"--set {s!r}: expected KEY=VALUE")
        k, v = s.split("=", 1)
        set_key(d, k, yaml.safe_load(v))
    return resolve_paths(d, Path(base) if base else _recipe_base(Path(path)))


def _recipe_base(path: Path) -> Path:
    """Where a recipe's relative paths resolve: beside the recipe, except for the copy `qda build` snapshots into
    a search's read-only `run_dir/jobs/<id>/files/`: there the job's working directory (the agent's workspace,
    where the recipe was written) is the base, as for the judge's trusted builds (`trusted_build`'s `base`)."""
    here = path.resolve().parent
    if here.name == "files" and here.parent.parent.name == "jobs":
        return Path.cwd()
    return here


def trusted_build(
    path: str, sets: list[str], base: str, out: str, *, no_mixed_precision: bool = False
) -> None:
    """The judge supplies an isolated output and pins the original model path; ``no_mixed_precision`` repeats the
    run's ``qda-quark --no-mixed-precision`` (``judge.build_receipt.quark_flags``)."""
    from .build import build
    from .recipe import Recipe

    raw = load(path, sets, base=base)
    raw["out"] = out
    build(Recipe.model_validate(raw), **({"no_mixed_precision": True} if no_mixed_precision else {}))


def methods_table() -> str:
    from .methods import METHODS

    lines = []
    for m in METHODS.values():
        if m.status == "companion":
            continue
        flag = "" if m.status == "ok" else f" [{m.status}]"
        lines.append(f"{m.name} ({m.role.value}){flag}: {m.doc}")
        lines += [f"    {k}: {v}" for k, v in m.settings.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qda-quark", description="Plan or build a Quark W4A16 recipe.")
    ap.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="refuse recipes that keep Linears bf16 beyond the default float set or quantize one of them "
        "(a search without a bpw budget, whose judge requires every default-quantized Linear stored W4A16)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("plan", "resolve and check a recipe (CPU only)"), ("build", "build a recipe")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("recipe")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        if name == "build":
            p.add_argument("--overwrite", action="store_true", help="replace a non-empty `out`")
    sub.add_parser("methods", help="list Quark's methods for W4A16")
    pv = sub.add_parser(
        "provenance",
        help="audit a search run: the result is a `qda build` (AMD Quark) output, no other quantization code ran, "
        "and the agent's skill is qda-quark's",
    )
    pv.add_argument("run_dir", type=Path)
    pv.add_argument(
        "--all", action="store_true", help="also match every frozen copy still on disk (hashes them)"
    )
    pv.add_argument("--json", type=Path, help="write the full report here")
    b = sub.add_parser("baselines", help="inspect AMD native Quark Hub baselines (metadata only)")
    b.add_argument("model", type=Path)
    b.add_argument("--original-repo")
    b.add_argument("--group", type=int, default=128)
    args = ap.parse_args(argv)
    if args.cmd == "baselines":
        from .baselines import discover

        print(json.dumps(discover(args.model, original=args.original_repo, group=args.group), indent=2))
        return 0
    if args.cmd == "provenance":
        from .provenance import audit

        report = audit(args.run_dir, every=args.all)
        if args.json:
            args.json.write_text(json.dumps(report, indent=1, default=str))
        final = report.get("final") or {}
        print(
            f"build jobs {report['build_jobs']} ({report['build_jobs_with_digests']} printed output digests); "
            f"final: {final.get('note') or final.get('job') or final.get('skipped') or final.get('dir')}; "
            f"script hits {len(report['scripts'])}; agent hits {len(report['agent'])}"
        )
        for v in report["violations"]:
            print(f"VIOLATION {v}")
        print(
            "PROVENANCE_OK"
            if not report["violations"]
            else f"PROVENANCE_FAILED ({len(report['violations'])})"
        )
        return 0 if not report["violations"] else 1
    if args.cmd == "methods":
        print(methods_table())
        return 0

    from .interface import Refused
    from .recipe import Recipe, plan

    try:
        raw = load(args.recipe, args.set)
        recipe = Recipe.model_validate(raw)
        from .build import packed_experts

        packed_experts(recipe)  # before `plan`, which imports Quark
        p = plan(recipe, no_mixed_precision=args.no_mixed_precision)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 -- pydantic's message names the key
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if args.cmd == "plan":
        print(json.dumps(p.summary(), indent=1))
        return 0

    from .build import build

    try:
        build(recipe, overwrite=args.overwrite, no_mixed_precision=args.no_mixed_precision)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
