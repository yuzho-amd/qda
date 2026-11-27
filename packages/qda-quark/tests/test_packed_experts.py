"""Routed experts solved packed (Quark's QUARK_FUSED_MOE_ALGO, batched by QUARK-1288) for GPTQ-family recipes, and
the checkpoint config every packed build writes: the one a per-expert build writes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _recipe(model: Path, steps, out: Path | None = None):
    from qda_quark.recipe import Recipe

    return Recipe.model_validate(
        {"model": str(model), "format": "w4a16", "steps": steps, **({"out": str(out)} if out else {})}
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from qda_quark.fixtures import tiny_model

    root = tmp_path_factory.mktemp("tiny")
    return tiny_model(root / "dense"), tiny_model(root / "moe", moe=True)


def test_gptq_family_recipes_of_a_routed_expert_model_are_packed_with_or_without_rotation(tiny):
    from qda_quark.build import wants_packed_experts

    dense, moe = tiny
    g, a = {"gptq": {"damp_percent": 0.01}}, {"gptaq": {"alpha": 0.25}}
    assert wants_packed_experts(_recipe(moe, [g]))
    assert wants_packed_experts(_recipe(moe, [a]))
    assert not wants_packed_experts(
        _recipe(moe, [])
    )  # round-to-nearest: Quark refuses the switch without a solver
    assert wants_packed_experts(_recipe(moe, [{"rotation": {}}, g]))  # quark/0003: R1 through 2D views
    assert wants_packed_experts(_recipe(moe, [{"rotation": {}}, a]))
    assert not wants_packed_experts(_recipe(moe, [{"rotation": {}}]))  # no solver: round to nearest
    assert not wants_packed_experts(_recipe(moe, [{"autosmoothquant": {}}, g]))
    assert not wants_packed_experts(_recipe(moe, [{"awq": {}}]))
    assert not wants_packed_experts(_recipe(dense, [g]))  # no routed experts


def test_an_imported_quark_is_switched_in_place(tiny, monkeypatch):
    """Quark's modules copy the switch at import; each build sets it in every loaded Quark module and the env."""
    from qda_quark.build import packed_experts

    _, moe = tiny
    consts, user = SimpleNamespace(QUARK_FUSED_MOE_ALGO=False), SimpleNamespace(QUARK_FUSED_MOE_ALGO=False)
    monkeypatch.setitem(sys.modules, "quark.torch.utils.constants", consts)
    monkeypatch.setitem(sys.modules, "quark.torch.quantization.api", user)
    monkeypatch.setenv("QUARK_FUSED_MOE_ALGO", "0")
    assert packed_experts(_recipe(moe, [{"gptq": {}}])) is True
    assert consts.QUARK_FUSED_MOE_ALGO is True and user.QUARK_FUSED_MOE_ALGO is True
    assert os.environ["QUARK_FUSED_MOE_ALGO"] == "1"
    assert packed_experts(_recipe(moe, [{"autosmoothquant": {}}, {"gptq": {}}])) is False
    assert consts.QUARK_FUSED_MOE_ALGO is False and user.QUARK_FUSED_MOE_ALGO is False
    assert os.environ["QUARK_FUSED_MOE_ALGO"] == "0"


def test_the_packed_export_config_is_rewritten_per_expert(tmp_path):
    """Quark's packed export names the experts `*.mlp.experts` and leaves the router out of `exclude`; the plugin and
    the judge resolve experts by exact name. Weights are not touched; modules the export dropped are not added."""
    import torch
    from qda_quark.build import _per_expert_config
    from safetensors.torch import save_file

    e = "model.language_model.layers.0.mlp.experts"
    sym, asym = {"weight": {"symmetric": True}}, {"weight": {"symmetric": False}}
    qc = {"global_quant_config": asym, "layer_quant_config": {"*.mlp.experts": sym}, "exclude": ["lm_head"]}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": qc}))
    save_file(
        {"model.language_model.layers.0.mlp.gate.weight": torch.zeros(2, 2)},
        str(tmp_path / "model.safetensors"),
    )
    fmt = SimpleNamespace(symmetric=True)
    p = SimpleNamespace(
        layer_config=lambda: {f"{e}.0.gate_proj": "s", f"{e}.0.up_proj": "s", f"{e}.1.down_proj": "s"},
        formats={
            "model.language_model.layers.0.mlp.gate": None,
            "mtp.layers.0.mlp.gate": None,
            "lm_head": None,
            f"{e}.0.gate_proj": fmt,
        },
    )
    before = (tmp_path / "model.safetensors").read_bytes()
    _per_expert_config(tmp_path, p)
    out = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    assert out["layer_quant_config"] == {
        f"{e}.0.gate_proj": sym,
        f"{e}.0.up_proj": sym,
        f"{e}.1.down_proj": sym,
    }
    assert out["exclude"] == ["lm_head", "model.language_model.layers.0.mlp.gate"]  # not the dropped MTP head
    assert (tmp_path / "model.safetensors").read_bytes() == before


@pytest.mark.gpu
def test_a_packed_build_writes_the_per_expert_config_and_serves(tiny, tmp_path):
    """GPTQ on the toy MoE, packed and per expert (fresh processes): same bpw, same config apart from the recorded
    algorithm settings (the serving load of a packed build: run-1126 quark-update/auto_tiny.sh)."""
    _, moe = tiny
    calib = tmp_path / "calib.jsonl"
    calib.write_text(
        "".join(
            json.dumps({"text": " ".join(f"w{(i * 7 + j) % 120 + 3}" for j in range(96))}) + "\n"
            for i in range(8)
        )
    )
    outs = {}
    for name, steps in (
        ("packed", [{"gptq": {"damp_percent": 0.01}}]),
        ("per_expert", [{"gptq": {"damp_percent": 0.01}}]),
    ):
        out = tmp_path / name
        recipe = {
            "model": str(moe),
            "out": str(out),
            "format": "w4a16",
            "steps": steps,
            "calib": {"file": {"path": str(calib), "samples": 4, "seqlen": 64}},
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(recipe))
        env = {**os.environ}
        code = (
            "import json,sys; from qda_quark import build as b; from qda_quark.recipe import Recipe; "
            f"r = Recipe.model_validate(json.load(open({str(tmp_path / (name + '.json'))!r}))); "
        )
        if name == "per_expert":  # force the per-expert path for the same recipe, as before this change
            code += "b.wants_packed_experts = lambda r: False; "
        code += "b.build(r, no_mixed_precision=True)"
        subprocess.run([sys.executable, "-c", code], check=True, env=env)
        outs[name] = out
    a, b = (json.loads((outs[n] / "build.json").read_text()) for n in ("packed", "per_expert"))
    assert a["packed_experts"] and not b["packed_experts"] and a["bpw"] == b["bpw"] == a["planned_bpw"]
    ca, cb = (
        json.loads((outs[n] / "config.json").read_text())["quantization_config"]
        for n in ("packed", "per_expert")
    )
    assert ca["layer_quant_config"] == cb["layer_quant_config"] and set(ca["exclude"]) == set(cb["exclude"])
    assert [
        k for k in ca if k not in ("algo_config", "exclude") and ca[k] != cb.get(k)
    ] == []  # exclude: a set
