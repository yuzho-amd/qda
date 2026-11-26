"""The toy Qwen3.5 models the tests build (`qda_quark.fixtures`): every W4A16 group plans on them, and a Quark build
of one runs on the CPU in seconds (the receipt trial run itself is tested in qda-agent's test_build_receipt)."""

from __future__ import annotations


def test_fixture_plans_at_every_group(tmp_path):
    from qda_quark.fixtures import tiny_model
    from qda_quark.recipe import Recipe, plan

    dense, moe = tiny_model(tmp_path / "dense"), tiny_model(tmp_path / "moe", moe=True)
    for fmt in ("w4a16", "w4a16-sym-g32", "w4a16-asym-g64", "w4a16-asym-g128"):
        assert plan(Recipe.model_validate({"model": str(dense), "format": fmt})).quantized
    p = plan(Recipe.model_validate({"model": str(moe), "format": "w4a16"}))
    assert any(".experts." in m and f.symmetric for m, f in p.quantized.items())
