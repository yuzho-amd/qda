"""CPU tests of qda-quark: the repack, the composition rules, the plan's refusals."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
from qda_quark.export import AWQ_ORDER, dequantize_quark, validate_native
from qda_quark.interface import Refused, check_order
from qda_quark.methods import METHODS
from qda_quark.recipe import W4, Module, Recipe, plan


def pack_awq(codes: torch.Tensor) -> torch.Tensor:
    """Reference packer in AWQ nibble order (what Quark's `reorder` writes)."""
    r, c = codes.shape
    codes = codes.to(torch.int64).reshape(r, c // 8, 8)[..., list(AWQ_ORDER)]
    out = torch.zeros(r, c // 8, dtype=torch.int64)
    for i in range(8):
        out |= (codes[..., i] & 0xF) << (4 * i)
    out = torch.where(out >= 2**31, out - 2**32, out)
    return out.to(torch.int32)


@pytest.mark.parametrize("symmetric", [False, True])
def test_native_quark_dequantization(symmetric):
    torch.manual_seed(0)
    q = torch.randint(0, 16, (256, 64), dtype=torch.int32)
    z = torch.zeros(2, 64, dtype=torch.int32) if symmetric else torch.randint(0, 16, (2, 64))
    scale = torch.rand(2, 64)
    got = dequantize_quark(pack_awq(q), scale, pack_awq(z), symmetric=symmetric)
    signed = torch.where(q >= 8, q - 16, q) if symmetric else q
    expected = ((signed - z.repeat_interleave(128, 0)) * scale.repeat_interleave(128, 0)).t()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("names", "ok"),
    [
        ([], True),
        (["gptq"], True),
        (["rotation", "gptq"], True),
        (["rotation", "autosmoothquant", "gptq"], True),
        (["autosmoothquant", "rotation", "gptq"], True),
        (["rotation", "rtn"], True),
        (["qronos"], False),
        (["awq"], True),
        (["imatrix", "imatrix_apply"], True),
        (["gptq", "rotation"], False),
        (["gptq", "qronos"], False),
        (["awq", "gptq"], False),
        (["imatrix", "imatrix_apply", "gptq"], False),
        (["autoround"], False),
        (["smooth"], False),
        (["nope"], False),
    ],
)
def test_check_order(names: list[str], ok: bool) -> None:
    assert (check_order(names, METHODS) == []) is ok


def _model(tmp: Path, moe: bool) -> Path:
    """A fake qwen3_5(_moe) checkpoint: config.json and a safetensors header with shapes only."""
    shapes: dict[str, list[int]] = {}
    for layer in range(4):
        p = f"model.language_model.layers.{layer}"
        if layer == 3:
            for n, (o, i) in {
                "q_proj": (1024, 256),
                "k_proj": (128, 256),
                "v_proj": (128, 256),
                "o_proj": (256, 512),
            }.items():
                shapes[f"{p}.self_attn.{n}.weight"] = [o, i]
        else:
            for n, (o, i) in {
                "in_proj_qkv": (768, 256),
                "in_proj_z": (256, 256),
                "in_proj_a": (16, 256),
                "in_proj_b": (16, 256),
                "out_proj": (256, 256),
            }.items():
                shapes[f"{p}.linear_attn.{n}.weight"] = [o, i]
        if moe:
            shapes[f"{p}.mlp.experts.gate_up_proj"] = [4, 256, 256]
            shapes[f"{p}.mlp.experts.down_proj"] = [4, 256, 128]
            shapes[f"{p}.mlp.gate.weight"] = [4, 256]
            for n, (o, i) in {
                "gate_proj": (128, 256),
                "up_proj": (128, 256),
                "down_proj": (256, 128),
            }.items():
                shapes[f"{p}.mlp.shared_expert.{n}.weight"] = [o, i]
        else:
            for n, (o, i) in {
                "gate_proj": (512, 256),
                "up_proj": (512, 256),
                "down_proj": (256, 512),
            }.items():
                shapes[f"{p}.mlp.{n}.weight"] = [o, i]
    header = json.dumps(
        {k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in shapes.items()}
    ).encode()
    (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    mt = "qwen3_5_moe" if moe else "qwen3_5"
    (tmp / "config.json").write_text(json.dumps({"model_type": mt, "text_config": {"hidden_size": 256}}))
    return tmp


def test_plan_dense(tmp_path: Path) -> None:
    p = plan(Recipe(model=str(_model(tmp_path, moe=False)), format="w4a16"))
    assert p.formats["model.language_model.layers.0.linear_attn.in_proj_a"] is None
    assert p.formats["model.language_model.layers.0.mlp.down_proj"] == W4(128, False)
    assert 4.2 < p.bpw < 4.6


def test_plan_moe_experts_default_symmetric(tmp_path: Path) -> None:
    p = plan(Recipe(model=str(_model(tmp_path, moe=True)), format="w4a16"))
    assert p.formats["model.language_model.layers.0.mlp.experts.2.up_proj"] == W4(128, True)
    assert p.formats["model.language_model.layers.3.self_attn.q_proj"] == W4(128, False)
    assert p.formats["model.language_model.layers.0.mlp.shared_expert.up_proj"] is None
    lc = p.layer_config()
    assert lc["model.language_model.layers.0.mlp.experts.2.up_proj"] == "int4_wo_128"
    assert "model.language_model.layers.0.mlp.shared_expert.up_proj" in p.exclude()


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ({"formats": {"*.mlp.experts.*": "w4a16-asym-g128"}}, "symmetric only"),
        ({"formats": {"*.self_attn.q_proj": "w4a16-g64"}}, "mix formats"),
        ({"format": "w8a16"}, "W4A16 only"),
        ({"formats": {"*.nothing.*": "bf16"}}, "matches no Linear"),
        ({"steps": [{"gptq": {}}]}, "calib"),
        ({"steps": [{"autoround": {}}], "calib": {"file": {"path": "x"}}}, "backpropagation"),
        # the judge's row rule: one group per checkpoint, one symmetry for dense and one for experts
        ({"formats": {"*.mlp.experts.*": "w4a16-sym-g64"}}, "one checkpoint takes one group"),
        ({"formats": {"*.self_attn.*": "w4a16-sym-g128"}}, "dense modules mix symmetries"),
        # image rows: Quark's calibration forward here takes token ids only
        ({"steps": [{"gptq": {}}], "calib": {"vlm": {}}}, "vlm"),
        ({"steps": [{"gptq": {}}], "calib": {"mix": {"parts": [{"vlm": {}, "weight": 1}, {"file": {"path": "x"}, "weight": 1}]}}}, "vlm"),
    ],
)
def test_plan_refuses(tmp_path: Path, raw: dict, why: str) -> None:
    with pytest.raises(Refused, match=why):
        plan(Recipe(model=str(_model(tmp_path, moe=True)), **raw))


def test_plan_pins_static_groups(tmp_path: Path) -> None:
    pytest.importorskip("quark")
    with pytest.raises(Refused, match="static_groups"):
        plan(
            Recipe(
                model=str(_model(tmp_path, moe=False)),
                steps=[{"gptq": {"static_groups": False}}],
                calib={"file": {"path": "x"}},
            )
        )


def test_plan_refuses_rotation_r2(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="r2"):
        plan(
            Recipe(
                model=str(_model(tmp_path, moe=False)),
                steps=[{"rotation": {"r2": True}}],
                calib={"file": {"path": "x"}},
            )
        )


def test_module_numel() -> None:
    assert Module("a", 8, 16).numel == 128


def test_native_judge_reads_mixed_dense_and_expert_formats(tmp_path):
    from qda_agent.judge.checks.budget import stored_bits
    from qda_agent.judge.checks.formats import stored_formats
    from qda_agent.judge.checks.tensors import _quantized, module_tensors
    from safetensors.torch import save_file

    dense = "model.language_model.layers.0.self_attn.o_proj"
    expert = "model.language_model.layers.0.mlp.experts.0.down_proj"

    def scheme(sym):
        return {
            "weight": {
                "dtype": "int4" if sym else "uint4",
                "symmetric": sym,
                "qscheme": "per_group",
                "group_size": 128,
                "ch_axis": -1,
            }
        }

    cfg = {
        "quantization_config": {
            "quant_method": "quark",
            "export": {"pack_method": "reorder"},
            "global_quant_config": scheme(False),
            "layer_quant_config": {"*.experts.*": scheme(True)},
            "exclude": ["*embed_tokens"],
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    tensors = {}
    for m in (dense, expert):
        tensors[m + ".weight"] = torch.ones(256, 8, dtype=torch.int32)
        tensors[m + ".weight_scale"] = torch.ones(2, 64)
        tensors[m + ".weight_zero_point"] = torch.zeros(2, 8, dtype=torch.int32)
    tensors["model.language_model.embed_tokens.weight"] = torch.zeros(256, 256, dtype=torch.bfloat16)
    save_file(tensors, tmp_path / "model.safetensors")
    assert set(module_tensors(tmp_path)) == {dense, expert}
    assert set(_quantized(tmp_path)) == {dense, expert}
    fmts = stored_formats(tmp_path)
    assert fmts[dense].symmetric is False and fmts[expert].symmetric is True
    assert fmts["model.language_model.embed_tokens"].family == "bf16"
    assert stored_bits(tmp_path) == 2 * (256 * 8 * 32 + 2 * 64 * 32 + 2 * 8 * 32)
    validate_native(tmp_path, {dense: (128, False), expert: (128, True)})


def test_explicit_rtn_needs_no_calibration(tmp_path):
    assert plan(Recipe(model=str(_model(tmp_path, False)), steps=[{"rtn": {}}])).steps == []


def test_all_fields_come_from_quark_and_imatrix_paths_are_paired(tmp_path):
    pytest.importorskip("quark")
    model = str(_model(tmp_path, False))
    p = plan(
        Recipe(
            model=model,
            out=str(tmp_path / "out"),
            steps=[{"imatrix": {"min_rows": 8}}],
            calib={"file": {"path": "x"}},
        )
    )
    assert p.steps[0]["min_rows"] == 8
    assert p.steps[0]["output_path"] == p.steps[1]["imatrix_path"]
    p = plan(
        Recipe(model=model, steps=[{"gptq": {"importance_weighting": True}}], calib={"file": {"path": "x"}})
    )
    assert p.steps[0]["importance_weighting"] is True


@pytest.mark.parametrize(
    "cfg", [{"block_size": 0}, {"damp_percent": -1}, {"damp_percent": float("nan")}, {"clip": "mse"}]
)
def test_invalid_solver_arguments_fail_before_loading(tmp_path, cfg):
    pytest.importorskip("quark")
    with pytest.raises(Refused):
        plan(Recipe(model=str(_model(tmp_path, False)), steps=[{"gptq": cfg}], calib={"file": {"path": "x"}}))


def test_plan_quantized_shared_expert_follows_the_experts_symmetry(tmp_path: Path) -> None:
    """The judge counts the shared expert with the routed experts for the one-symmetry rule."""
    p = plan(
        Recipe(
            model=str(_model(tmp_path, moe=True)),
            format="w4a16",
            ignore=["*.mlp.gate", "*.linear_attn.in_proj_[ab]"],
        )
    )
    assert p.formats["model.language_model.layers.0.mlp.shared_expert.up_proj"] == W4(128, True)
    assert p.formats["model.language_model.layers.3.self_attn.q_proj"] == W4(128, False)


def test_build_generates_pending_selfgen_calibration_first(monkeypatch) -> None:
    """A selfgen (or mix-with-selfgen) source is generated before the model loads, as `qda build` does; a source
    with nothing pending generates nothing."""
    import qda_quant.calib.sources as sources
    from qda_quark import build as quark_build

    calls = []

    class Source:
        def __init__(self, pending):
            self._pending = pending

        def pending(self, model):
            return self._pending

        def generate(self, model):
            calls.append(model)
            return {"path": "cache.jsonl", "sha256": "x"}

    recipe = Recipe(model="/m", calib={"selfgen": {"prompts": "p.jsonl"}})
    monkeypatch.setattr(sources, "parse_source", lambda raw: Source("selfgen: 1 answer per prompt"))
    assert quark_build.generate_calibration(recipe)["sha256"] == "x" and calls == ["/m"]
    monkeypatch.setattr(sources, "parse_source", lambda raw: Source(None))
    assert quark_build.generate_calibration(recipe) is None and calls == ["/m"]


@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_selfgen_paths_follow_recipe_base_from_another_workdir(tmp_path, monkeypatch, trusted, mixed):
    import yaml
    from qda_quant.calib.selfgen import read_prompts
    from qda_quant.calib.sources import parse_source
    from qda_quark import build as quark_build
    from qda_quark.cli import load, trusted_build

    base = tmp_path / "recipe"
    base.mkdir()
    (base / "prompts.jsonl").write_text('{"id":"p", "prompt":"the recipe prompt"}\n')
    elsewhere = tmp_path / "runner"
    elsewhere.mkdir()
    (elsewhere / "prompts.jsonl").write_text('{"id":"p", "prompt":"wrong cwd prompt"}\n')
    monkeypatch.chdir(elsewhere)
    source = {"selfgen": {"prompts": "prompts.jsonl", "contamination_index": "index.json"}}
    calib = {"mix": {"parts": [{**source, "weight": 1}]}} if mixed else source
    raw = {"model": "model", "calib": calib}
    path = (elsewhere if trusted else base) / "build.yaml"
    path.write_text(yaml.safe_dump(raw))
    if trusted:
        built = []
        monkeypatch.setattr(quark_build, "build", built.append)
        trusted_build(str(path), [], str(base), str(elsewhere / "out"))
        recipe = built[0]
    else:
        recipe = Recipe.model_validate(load(str(path), []))
    src = parse_source(recipe.calib)
    if mixed:
        src = src.source_parts()[0][0]
    assert read_prompts(src.prompts) == ["the recipe prompt"]
    assert src.contamination_index == str(base / "index.json")


# ------------------------------------------------------------------------------------------------ no mixed precision


@pytest.mark.parametrize("moe", [False, True])
def test_no_mixed_precision_accepts_the_default_allocation(tmp_path: Path, moe: bool) -> None:
    """The default recipe (and one that only picks a symmetry or a method) plans under --no-mixed-precision,
    and keeps exactly the default float set: GDN in_proj_a/b and, on the MoE, the shared expert."""
    model = str(_model(tmp_path, moe=moe))
    p = plan(Recipe(model=model, format="w4a16"), no_mixed_precision=True)
    assert p.no_mixed_precision and p.summary()["no_mixed_precision"] is True
    assert p.formats["model.language_model.layers.0.linear_attn.in_proj_a"] is None
    if moe:
        assert p.formats["model.language_model.layers.0.mlp.shared_expert.up_proj"] is None
    sym = plan(Recipe(model=model, format="w4a16-sym-g128"), no_mixed_precision=True)
    assert {n for n, f in sym.formats.items() if f is None} == {n for n, f in p.formats.items() if f is None}


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        (
            {"formats": {"*.layers.3.self_attn.o_proj": "bf16"}},
            "would stay bf16 beyond the default float set",
        ),
        (
            {"ignore": ["*.linear_attn.in_proj_[ab]", "*.mlp.shared_expert.*", "*.layers.0.*"]},
            "beyond the default",
        ),
        (
            {"ignore": ["*.mlp.gate", "*.linear_attn.in_proj_[ab]"]},
            "the default keeps bf16 would be quantized",
        ),
    ],
)
def test_no_mixed_precision_refuses_bf16_exceptions_and_a_changed_ignore(
    tmp_path: Path, raw: dict, why: str
) -> None:
    model = str(_model(tmp_path, moe=True))
    plan(Recipe(model=model, format="w4a16", **raw))  # allowed when the run has a bpw budget
    with pytest.raises(Refused, match=why):
        plan(Recipe(model=model, format="w4a16", **raw), no_mixed_precision=True)


def test_the_cli_flag_reaches_plan(tmp_path: Path, capsys) -> None:
    from qda_quark.cli import main

    (tmp_path / "m").mkdir()
    recipe = tmp_path / "r.yaml"
    recipe.write_text(
        f"model: {_model(tmp_path / 'm', moe=False)}\nformat: w4a16\nformats: {{'*.layers.0.mlp.down_proj': bf16}}\n"
    )
    assert main(["plan", str(recipe)]) == 0
    assert main(["--no-mixed-precision", "plan", str(recipe)]) == 2
    assert "no mixed precision" in capsys.readouterr().err


def test_trusted_build_repeats_the_no_mixed_precision_option(tmp_path, monkeypatch):
    """The judge's trusted Quark build (build receipts) plans under the run's --no-mixed-precision."""
    import qda_quark.build as B
    from qda_quark.cli import trusted_build

    seen = {}
    monkeypatch.setattr(B, "build", lambda recipe, **kw: seen.update(kw))
    model = _model(tmp_path, moe=False)
    (tmp_path / "r.yaml").write_text(f"model: {model}\nformat: w4a16\nout: x\n")
    trusted_build(str(tmp_path / "r.yaml"), [], str(tmp_path), str(tmp_path / "out"), no_mixed_precision=True)
    assert seen == {"no_mixed_precision": True}
    seen.clear()
    trusted_build(str(tmp_path / "r.yaml"), [], str(tmp_path), str(tmp_path / "out"))
    assert seen == {}  # off: the call is the one it always was


TINY = Path("/mnt/nvme1/yuzho/qda_quark_work/audit-native")


@pytest.mark.skipif(not (TINY / "dense" / "config.json").is_file(), reason="needs a local Qwen3.5 checkpoint")
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_the_receipt_smokes_tiny_model_is_one_qda_quark_plans_under_no_mixed_precision(tmp_path, kind):
    """`judge.startup.tiny_quark_model` shrinks the run's original into a model qda-quark builds."""
    from qda_agent.judge.startup import tiny_quark_model

    tiny = tiny_quark_model(tmp_path / "tiny", TINY / kind)
    assert (tiny / "tokenizer.json").is_file() and (tiny / "chat_template.jinja").is_file()
    p = plan(Recipe(model=str(tiny), format="w4a16"), no_mixed_precision=True)
    assert p.model_type == ("qwen3_5_moe" if kind == "moe" else "qwen3_5") and p.quantized
