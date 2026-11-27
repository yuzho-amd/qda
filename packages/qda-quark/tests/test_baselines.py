"""AMD provenance and admission, with no Hub downloads in unit tests."""

import copy
import json
from pathlib import Path

import pytest
from qda_quark import baselines


def configs():
    original = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_experts": 4,
            "vocab_size": 1024,
        },
    }
    candidate = copy.deepcopy(original)
    candidate["quantization_config"] = {
        "quant_method": "quark",
        "export": {"pack_method": "reorder"},
        "global_quant_config": {
            "weight": {
                "dtype": "int4",
                "symmetric": True,
                "qscheme": "per_group",
                "group_size": 128,
                "ch_axis": -1,
            }
        },
        "layer_quant_config": {},
        "exclude": ["lm_head"],
    }
    return original, candidate


@pytest.mark.parametrize(
    "change,reason",
    [
        ("publisher", "publisher"),
        ("base", "base_model"),
        ("toolchain", "native"),
        ("architecture", "architecture"),
        ("group", "group"),
        ("unsigned", "symmetric"),
    ],
)
def test_baseline_rejects_incompatible_published_models(change, reason):
    original, candidate = configs()
    repo, card = "amd/M", {"base_model": "Qwen/M"}
    if change == "publisher":
        repo = "other/M"
    if change == "base":
        card["base_model"] = "Qwen/other"
    if change == "toolchain":
        candidate["quantization_config"]["quant_method"] = "compressed-tensors"
    if change == "architecture":
        candidate["text_config"]["hidden_size"] = 512
    w = candidate["quantization_config"]["global_quant_config"]["weight"]
    if change == "group":
        w["group_size"] = 64
    if change == "unsigned":
        w.update(dtype="uint4", symmetric=False)
    assert reason in baselines.candidate_problem(repo, card, candidate, "Qwen/M", original, 128)


def test_native_signed_amd_candidate_and_offline_provenance(tmp_path, monkeypatch):
    original, candidate = configs()
    assert (
        baselines.candidate_problem("amd/M", {"base_model": ["Qwen/M"]}, candidate, "Qwen/M", original, 128)
        is None
    )
    (tmp_path / "config.json").write_text(json.dumps(original))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    report = baselines.discover(tmp_path, original="Qwen/M")
    assert not report["accepted"] and "not checked" in report["fallback_reason"]


@pytest.mark.parametrize("budget,accepted", [(4.4, True), (4.0, False)])
def test_download_pins_revision_and_records_actual_admission(tmp_path, monkeypatch, budget, accepted):
    import huggingface_hub
    from qda_agent.judge import checks
    from qda_agent.judge.checks import budget as pricing

    row = {"repo": "amd/M", "revision": "a" * 40}
    monkeypatch.setattr(baselines, "discover", lambda *a, **k: {"accepted": [row], "rejected": []})

    def download(repo, *, revision, local_dir, allow_patterns, ignore_patterns):
        assert repo == row["repo"] and revision == row["revision"]
        assert ignore_patterns == ["*/*"]  # top-level serving files only
        Path(local_dir).mkdir()
        (Path(local_dir) / "config.json").write_text("{}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    for name in ("files_problem", "anchor_problem", "format_problem"):
        monkeypatch.setattr(checks, name, lambda *a, **k: None)
    monkeypatch.setattr(pricing, "bpw", lambda *a: 4.3)
    out = tmp_path / "baseline"
    result = baselines.install_candidate0(tmp_path, out, original="Qwen/M", group=128, budget=budget)
    assert out.exists() == accepted
    if accepted:
        record = json.loads((out / "build.json").read_text())
        assert record["baseline_source"] == result["selected"]
        assert record["baseline_source"]["revision"] == row["revision"]
    else:
        assert "exceeds budget" in result["rejected"][0]["reason"]
        assert "fallback_reason" in result


def test_download_takes_the_serving_files_not_the_releases_evaluation_files(tmp_path):
    """A release's top-level evaluation json (`ppl_wikitext2.json`) is not fetched: only the weights, their index, the
    config and the files the original ships by name, so the file check judges the checkpoint, not its reports."""
    import fnmatch

    model = tmp_path / "orig"
    model.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "generation_config.json", "model-00001-of-00002.safetensors", "model.safetensors.index.json"):
        (model / name).write_text("x")
    patterns = baselines.serving_patterns(model)
    take = lambda f: any(fnmatch.fnmatch(f, p) for p in patterns)  # noqa: E731
    for f in ("model.safetensors", "model-00001-of-00004.safetensors", "model.safetensors.index.json", "config.json",
              "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        assert take(f), f
    for f in ("ppl_wikitext2.json", "results_gsm8k.json", "README.md", "quantize.py"):
        assert not take(f), f
