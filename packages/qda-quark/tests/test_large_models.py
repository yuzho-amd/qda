"""What a full Qwen3.6-35B-A3B native Quark build needs of the harness (found by the first full-size run).

Its export is one shard with ~93k tensors and its config names ~31k layers one by one: a shard opened per key, a
regular expression compiled per (module, layer) and the whole config inlined into build.json each cost hours or
made every candidate unscorable. These tests pin the cheap forms and their equivalence with the plain rules.
"""

from __future__ import annotations

import fnmatch
import json
import random
import time
from pathlib import Path

import pytest
import torch
from qda_agent.judge.checks import formats
from qda_quark import build as building
from qda_quark import cli, export
from safetensors.torch import save_file


def _native(tmp_path: Path, modules: int = 6, shards: int = 2) -> tuple[Path, dict[str, tuple[int, bool]]]:
    """A directory with the native Quark tensor layout (I32 packed weight, scale, zero point) over two shards."""
    schemes, index = {}, {}
    for s in range(shards):
        tensors = {}
        for i in range(modules):
            m = f"model.layers.{s}.m{i}"
            sym = i % 2 == 0
            schemes[m] = (128, sym)
            tensors[m + ".weight"] = torch.zeros(256, 2, dtype=torch.int32)
            tensors[m + ".weight_scale"] = torch.ones(2, 16)
            tensors[m + ".weight_zero_point"] = torch.zeros(2, 2, dtype=torch.int32)
        name = f"model-{s}.safetensors"
        save_file(tensors, str(tmp_path / name))
        index.update(dict.fromkeys(tensors, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    qc = {"quant_method": "quark", "export": {"pack_method": "reorder"}}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": qc}))
    return tmp_path, schemes


def test_validate_native_opens_each_shard_once(tmp_path, monkeypatch):
    src, schemes = _native(tmp_path)
    opened: list[str] = []
    real = export.safe_open

    def counting(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(export, "safe_open", counting)
    assert export.validate_native(src, schemes)["quant_method"] == "quark"
    assert sorted(opened) == ["model-0.safetensors", "model-1.safetensors"]


@pytest.mark.parametrize(
    "damage,message",
    [
        ("scale_shape", "weight_scale"),
        ("zero_dtype", "I32 zero points"),
        ("signed_zero", "zero point 0"),
        ("coverage", "coverage differs"),
    ],
)
def test_validate_native_still_refuses_a_damaged_export(tmp_path, damage, message):
    from safetensors.torch import load_file

    src, schemes = _native(tmp_path, shards=1)
    tensors = load_file(str(src / "model-0.safetensors"))
    m = "model.layers.0.m0"  # symmetric
    if damage == "scale_shape":
        tensors[m + ".weight_scale"] = torch.ones(1, 16)
    if damage == "zero_dtype":
        tensors[m + ".weight_zero_point"] = torch.zeros(2, 2, dtype=torch.int64)
    if damage == "signed_zero":
        tensors[m + ".weight_zero_point"] = torch.ones(2, 2, dtype=torch.int32)
    if damage == "coverage":
        schemes = {**schemes, "model.layers.0.absent": (128, True)}
    save_file(tensors, str(src / "model-0.safetensors"))
    with pytest.raises(export.ExportError, match=message):
        export.validate_native(src, schemes)


def _plain_claim(name: str, declared: list) -> formats.Stored:
    """The rule `_claimed_format` implements, written the slow, obvious way."""
    fallback = None
    for targets, fmt in declared:
        for target in targets:
            if target == "Linear":
                fallback = fmt if fallback is None else fallback
            elif formats._claimed(target, name):
                return fmt
    return formats.BF16 if fallback is None else fallback


def test_claimed_format_keeps_the_first_claim_rule():
    rng = random.Random(0)
    a = formats.Stored(4, 128, True, "int", "group", None)
    b = formats.Stored(4, 128, False, "int", "group", None)
    names = [f"model.layers.{i}.mlp.experts.{j}.{p}_proj" for i in range(3) for j in range(4) for p in ("up", "down")]
    names += [f"model.layers.{i}.self_attn.{p}_proj" for i in range(3) for p in "qkvo"] + ["lm_head", "a+b.c", "a.b[c]"]
    for _ in range(200):
        declared = []
        for _ in range(rng.randint(0, 8)):
            kind = rng.choice(["literal", "re-literal", "glob", "re", "bad", "Linear", "plain-odd"])
            name = rng.choice(names)
            target = {
                "literal": name,
                "re-literal": "re:" + fnmatch.translate(name),
                "glob": "re:" + fnmatch.translate(rng.choice(["*.experts.*", "*.layers.1.*", "*q_proj", "lm_*"])),
                "re": "re:" + rng.choice([r".*\.experts\.[01]\..*", r"model\.layers\.2\..*", r".*up_proj$"]),
                "bad": "re:(unclosed",
                "Linear": "Linear",
                "plain-odd": rng.choice(["a+b.c", "a.b[c]"]),
            }[kind]
            declared.append(([target], rng.choice([a, b, formats.BF16])))
        for name in names:
            assert formats._claimed_format(name, declared) == _plain_claim(name, declared), (name, declared)


def test_claimed_format_of_a_config_naming_every_expert_is_fast():
    """A Quark MoE config lists each expert by name: 30k exact targets resolve in seconds, not hours."""
    sym = formats.Stored(4, 128, True, "int", "group", None)
    asym = formats.Stored(4, 128, False, "int", "group", None)
    names = [f"model.language_model.layers.{i}.mlp.experts.{j}.down_proj" for i in range(40) for j in range(256)]
    declared = [(["re:" + fnmatch.translate(n)], sym) for n in names] + [(["Linear"], asym)]
    start = time.time()
    got = [formats._claimed_format(n, declared) for n in names] + [formats._claimed_format("lm_head", declared)]
    assert time.time() - start < 30
    assert set(got[:-1]) == {sym} and got[-1] == asym


def test_build_json_summarises_a_config_too_large_for_the_judge():
    small = {"quant_method": "quark", "layer_quant_config": {"a": {"weight": {"dtype": "int4"}}}}
    assert building.quantization_config_record(small) is small
    layer = {"weight": {"dtype": "int4", "symmetric": True, "group_size": 128, "observer_cls": "PerGroupMinMaxObserver"}}
    large = {
        "quant_method": "quark",
        "global_quant_config": {"weight": {"dtype": "uint4"}},
        "layer_quant_config": {f"model.layers.{i}.mlp.experts.{j}.up_proj": layer for i in range(40) for j in range(256)},
    }
    record = building.quantization_config_record(large)
    assert len(json.dumps(record)) < building.QC_INLINE_MAX < len(json.dumps(large))
    assert record["stored_in"] == "config.json" and record["global_quant_config"] == large["global_quant_config"]
    assert record["layer_quant_config"] == {"entries": 10240, "distinct": [{"count": 10240, "config": layer}]}
    assert len(record["sha256"]) == 64


def test_a_job_snapshot_of_a_recipe_resolves_against_the_jobs_working_directory(tmp_path, monkeypatch):
    """`qda build` runs the copy in run_dir/jobs/<id>/files/ (read-only in the sandbox) from the agent's workspace."""
    work = tmp_path / "work"
    snapshot = tmp_path / "run" / "jobs" / "0007-r1" / "files"
    work.mkdir()
    snapshot.mkdir(parents=True)
    text = "model: /models/m\nout: ckpt/r1\ncalib: {file: {path: data/calib.jsonl}}\n"
    (snapshot / "r1.yaml").write_text(text)
    (work / "r1.yaml").write_text(text)
    monkeypatch.chdir(work)
    from_job = cli.load(str(snapshot / "r1.yaml"), [])
    assert from_job["out"] == str(work / "ckpt/r1")
    assert from_job["calib"]["file"]["path"] == str(work / "data/calib.jsonl")
    assert from_job == cli.load(str(work / "r1.yaml"), [])
    # any other recipe still resolves beside itself, whatever the working directory
    elsewhere = tmp_path / "recipes"
    elsewhere.mkdir()
    (elsewhere / "r1.yaml").write_text(text)
    assert cli.load(str(elsewhere / "r1.yaml"), [])["out"] == str(elsewhere / "ckpt/r1")
