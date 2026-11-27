"""Select AMD-published, native Quark baselines; retain explicit local fallback provenance."""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path

from .interface import Refused


def candidate_problem(
    repo: str, card: dict, cfg: dict, original: str, original_cfg: dict, group: int
) -> str | None:
    if repo.split("/")[0].lower() != "amd":
        return "publisher must be amd"
    base = card.get("base_model", [])
    base = [base] if isinstance(base, str) else base
    if original not in base:
        return f"base_model must identify {original}"
    q = cfg.get("quantization_config") or {}
    if q.get("quant_method") != "quark":
        return "requires native quant_method=quark (AMD also publishes other toolchains)"
    from qda_agent.judge.checks.formats import _quantization_config_problem

    if why := _quantization_config_problem(cfg):
        return why
    t, orig = cfg.get("text_config", cfg), original_cfg.get("text_config", original_cfg)
    for key in (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "num_experts",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        if t.get(key) != orig.get(key):
            return f"original architecture differs: {key}"
    configs = [q["global_quant_config"], *q.get("layer_quant_config", {}).values()]
    if any(c.get("weight") and c["weight"].get("group_size") != group for c in configs):
        return f"baseline must use group {group}"
    if orig.get("num_experts", 0):
        # Resolve one full bank; a global asymmetric export cannot be served by ROCm WNA16 MoE.
        for layer in range(orig["num_hidden_layers"]):
            for expert in range(orig["num_experts"]):
                for proj in ("gate", "up", "down"):
                    name = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj"
                    if any(fnmatch.fnmatchcase(name, p) for p in q.get("exclude", [])):
                        continue
                    c = next(
                        (
                            v
                            for p, v in q.get("layer_quant_config", {}).items()
                            if fnmatch.fnmatchcase(name, p)
                        ),
                        q["global_quant_config"],
                    )
                    if c.get("weight") and not c["weight"].get("symmetric"):
                        return "ROCm native W4A16 MoE requires symmetric experts"
    return None


def discover(model: Path, *, original: str | None = None, group: int = 128) -> dict:
    """Read Hub metadata/configs only. Pinned revisions make subsequent downloads reproducible."""
    from huggingface_hub import HfApi, hf_hub_download

    cfg = json.loads((model / "config.json").read_text())
    original = original or cfg.get("_name_or_path")
    if not original or str(original).startswith("/") or "/" not in original:
        # These are the only two model families this backend currently supports.
        original = "Qwen/" + model.name
    report = {"original": original, "accepted": [], "rejected": []}
    if os.environ.get("HF_HUB_OFFLINE", "0").upper() in ("1", "TRUE", "YES"):
        report["fallback_reason"] = "Hub offline; AMD availability was not checked"
        return report
    api = HfApi()
    for row in api.list_models(author="amd", search=original.split("/")[-1]):
        info = api.model_info(row.id)
        files = {f.rfilename for f in info.siblings}
        if "config.json" not in files or not any(f.endswith(".safetensors") for f in files):
            report["rejected"].append({"repo": row.id, "reason": "not a safetensors model"})
            continue
        config_path = hf_hub_download(row.id, "config.json", revision=info.sha)
        candidate = json.loads(Path(config_path).read_text())
        card = info.card_data.to_dict() if info.card_data else {}
        why = candidate_problem(row.id, card, candidate, original, cfg, group)
        entry = {"repo": row.id, "revision": info.sha}
        if why:
            report["rejected"].append({**entry, "reason": why})
        else:
            report["accepted"].append(entry)
    report["accepted"].sort(key=lambda r: r["repo"])
    if not report["accepted"]:
        report["fallback_reason"] = "No compatible AMD native Quark baseline found"
    return report


def serving_patterns(model: Path) -> list[str]:
    """The top-level files of a published checkpoint that serving needs: weights, their index, its config, and
    every non-weight file the original model ships at its top level (by name)."""
    own = sorted(
        f.name
        for f in model.iterdir()
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json"
    )
    return ["*.safetensors", "*.safetensors.index.json", "config.json", *[n for n in own if n != "config.json"]]


def install_candidate0(
    model: Path, out: Path, *, original: str | None, group: int, budget: float | None
) -> dict:
    """Prefer a compatible AMD checkpoint, validate its downloaded files, otherwise report local fallback.

    A network error is raised: it is not evidence that AMD publishes no matching model.
    The caller records the complete selection report beside the local GPTQ recipe.
    """
    import shutil

    from huggingface_hub import snapshot_download
    from qda_agent.judge.checks import anchor_problem, files_problem, format_problem
    from qda_agent.judge.checks.budget import bpw

    report = discover(model, original=original, group=group)
    for row in report["accepted"]:
        stage = out.with_name(out.name + ".amd-download")
        if stage.exists():
            raise Refused(f"{stage} exists; inspect the previous download before retrying")
        snapshot_download(
            row["repo"],
            revision=row["revision"],
            local_dir=stage,
            # the serving files at the top level only: the weights, their index and config, and the files the
            # original itself ships (tokenizer, chat template, generation and processor configs). A release also
            # carries evaluation results (e.g. a top-level `ppl_wikitext2.json`) and scripts, which are not part of
            # the checkpoint: fetched, they would fail the file check before the checks that matter
            allow_patterns=serving_patterns(model),
            ignore_patterns=["*/*"],
        )
        shutil.rmtree(stage / ".cache", ignore_errors=True)
        why = (
            files_problem(stage, anchor=model)
            or anchor_problem(stage, model)
            or format_problem(stage, anchor=model)
        )
        cost = bpw(stage, model) if why is None else None
        if why is None and budget is not None and cost > budget:
            why = f"published checkpoint bpw {cost:.5f} exceeds budget {budget}"
        if why:
            report["rejected"].append({**row, "reason": why})
            shutil.rmtree(stage)  # only this function's staging directory
            continue
        report["selected"] = {**row, "bpw": cost, "origin": "amd-huggingface"}
        (stage / "build.json").write_text(
            json.dumps(
                {
                    "builder": "amd-hub",
                    "backend": "amd-quark",
                    "baseline_source": report["selected"],
                    "load_to_saved_s": 0,
                },
                indent=2,
            )
            + "\n"
        )
        stage.rename(out)
        return report
    report.setdefault(
        "fallback_reason", "AMD candidates failed tokenizer/architecture/format/budget admission"
    )
    return report
