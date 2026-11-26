"""`qda plan` admits only the `scaling_layers` of awq / autosmoothquant that leave the float model unchanged.

Quark folds any entry whose shapes fit: a norm fold that leaves a reader out, or a fold across a nonlinearity,
builds without a warning and changes the model.
"""

from __future__ import annotations

import pytest
from qda_quark.fixtures import tiny_model
from qda_quark.interface import Refused
from qda_quark.recipe import Recipe, plan

ATT = {
    "prev_op": "input_layernorm",
    "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "inp": "self_attn.q_proj",
    "module2inspect": "self_attn",
}
VO = {"prev_op": "self_attn.v_proj", "layers": ["self_attn.o_proj"], "inp": "self_attn.o_proj"}
GDN = {
    "prev_op": "input_layernorm",
    "layers": [f"linear_attn.in_proj_{p}" for p in ("qkv", "z", "a", "b")],
    "inp": "linear_attn.in_proj_qkv",
    "module2inspect": "linear_attn",
}
MLP1 = {
    "prev_op": "post_attention_layernorm",
    "layers": ["mlp.gate_proj", "mlp.up_proj"],
    "inp": "mlp.gate_proj",
    "module2inspect": "mlp",
}
MLP2 = {"prev_op": "mlp.up_proj", "layers": ["mlp.down_proj"], "inp": "mlp.down_proj"}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    return tiny_model(root / "dense"), tiny_model(root / "moe", moe=True)


def _plan(model, step, groups):
    raw = {"model": str(model), "format": "w4a16", "steps": [{step: {"scaling_layers": groups}}], "calib": {"file": {"path": "x"}}}
    return plan(Recipe.model_validate(raw))


@pytest.mark.parametrize("step", ["awq", "autosmoothquant"])
def test_quarks_presets_and_the_exact_extra_pairs_plan(models, step):
    dense, moe = models
    for model in models:
        raw = {"model": str(model), "format": "w4a16", "steps": [{step: {}}], "calib": {"file": {"path": "x"}}}
        assert plan(Recipe.model_validate(raw)).steps
    assert _plan(dense, step, [ATT, VO, GDN, MLP1, MLP2]).steps
    assert _plan(moe, step, [{"prev_op": "up_proj", "layers": ["down_proj"], "inp": "down_proj"}]).steps


@pytest.mark.parametrize(
    "groups,why",
    [
        ([{**GDN, "layers": GDN["layers"][:2]}], "must be exactly the readers"),  # in_proj_a/b read the same norm
        ([{"prev_op": "mlp.gate_proj", "layers": ["mlp.down_proj"]}], "would change the model"),  # through SiLU
        ([{"prev_op": "linear_attn.in_proj_z", "layers": ["linear_attn.out_proj"]}], "would change the model"),
        ([{"prev_op": "linear_attn.in_proj_qkv", "layers": ["linear_attn.out_proj"]}], "would change the model"),
        ([{**MLP1, "layers": ["mlp.gate_proj"]}], "must be exactly the readers"),
    ],
)
def test_a_fold_that_changes_the_model_is_refused(models, groups, why):
    with pytest.raises(Refused, match=why):
        _plan(models[0], "awq", groups)


def test_a_moe_norm_fold_needs_the_router_and_the_shared_expert(models):
    moe = models[1]
    experts = [f"mlp.experts.{e}.{p}_proj" for e in range(4) for p in ("gate", "up")]
    with pytest.raises(Refused, match="mlp.gate"):
        _plan(moe, "awq", [{"prev_op": "post_attention_layernorm", "layers": experts}])
    readers = [*experts, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.gate", "mlp.shared_expert_gate"]
    assert _plan(moe, "awq", [{"prev_op": "post_attention_layernorm", "layers": readers, "inp": "mlp", "module2inspect": "mlp"}]).steps


def test_autosmoothquant_takes_the_attention_group_first(models):
    with pytest.raises(Refused, match="first entry"):
        _plan(models[0], "autosmoothquant", [MLP1, MLP2, ATT])


def test_a_group_of_several_layers_names_the_module_to_inspect(models):
    with pytest.raises(Refused, match="module2inspect"):
        _plan(models[0], "awq", [{k: v for k, v in GDN.items() if k != "module2inspect"}])
