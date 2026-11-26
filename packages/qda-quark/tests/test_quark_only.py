"""All quantization is AMD Quark's: what a `qda-quark` build executes of qda-quant and of other toolchains.

qda-quark shares qda's calibration data loading and the judge's bpw count, so those packages are imported. This
test runs builds under a profiler and fails if any *function* of qda-quant's quantizer (its grids, solvers, steps,
build engine, packers, architecture graph) or of llm-compressor / ModelOpt / AutoRound / compressed-tensors'
quantization lifecycle runs. Importing a module (its body, its class bodies) is not running its quantizer.
"""

from __future__ import annotations

import collections
import inspect
import json
import sys
import threading

import pytest

#: qda-quant's own quantization: none of it may execute in a Quark build.
FORBIDDEN = (
    "/qda_quant/solve/",
    "/qda_quant/steps/",
    "/qda_quant/arch/",
    "/qda_quant/output/pack.py",
    "/qda_quant/output/export.py",
    "/qda_quant/output/exporters.py",
    "/qda_quant/engine/build.py",
    "/qda_quant/engine/execute.py",
    "/qda_quant/engine/planning.py",
    "/qda_quant/engine/stats.py",
    "/qda_quant/engine/token_weights.py",
    "/qda_quant/engine/residency.py",
    "/qda_quant/engine/stores.py",
    "/qda_quant/engine/ranks.py",
    "/qda_quant/engine/layer_cache.py",
    "/qda_quant/intake/fisher.py",
    "/llmcompressor/",
    "/modelopt/",
    "/auto_round/",
    "/compressed_tensors/quantization/lifecycle/",
    "/compressed_tensors/compressors/",
    "/compressed_tensors/transform/",
)
#: What a Quark build may use of qda: calibration rows and their rendering, and the judge's bit count.
EXPECTED = ("/qda_quant/calib/", "/qda_quant/engine/calib.py", "/qda_agent/judge/checks/budget.py")


def _traced_build(raw: dict) -> collections.Counter:
    from qda_quark.build import build
    from qda_quark.recipe import Recipe

    calls: collections.Counter = collections.Counter()

    def profile(frame, event, arg):
        code = frame.f_code
        # module and class bodies (an import) are not optimized code objects; functions are
        if event == "call" and code.co_flags & inspect.CO_OPTIMIZED:
            calls[(code.co_filename, code.co_name)] += 1

    recipe = Recipe.model_validate(raw)
    threading.setprofile(profile)
    sys.setprofile(profile)
    try:
        build(recipe)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    return calls


def _check(calls: collections.Counter, *, calibrated: bool) -> None:
    ran = sorted({(f, n) for f, n in calls if any(p in f for p in FORBIDDEN)})
    assert not ran, f"a Quark build ran quantizer code outside Quark: {ran[:10]}"
    assert any("/quark/torch/quantization/" in f for f, _ in calls), "the build did not go through Quark"
    assert any("/quark/torch/export/" in f for f, _ in calls)
    used = {p for p in EXPECTED if any(p in f for f, _ in calls)}
    assert "/qda_agent/judge/checks/budget.py" in used
    if calibrated:
        assert "/qda_quant/engine/calib.py" in used


def test_rtn_build_runs_no_quantizer_but_quarks(tmp_path):
    from qda_quark.fixtures import tiny_model

    model = tiny_model(tmp_path / "model")
    calls = _traced_build({"model": str(model), "out": str(tmp_path / "out"), "format": "w4a16"})
    _check(calls, calibrated=False)
    record = json.loads((tmp_path / "out" / "build.json").read_text())
    assert record["backend"] == "amd-quark" and record["quantization_config"]["quant_method"] == "quark"


@pytest.mark.gpu
@pytest.mark.parametrize(
    "steps",
    [
        [{"gptaq": {}}],
        [{"imatrix": {"min_rows": 1}}],
        [{"rotation": {}}, {"awq": {}}],
        [{"autosmoothquant": {}}, {"rotation": {}}, {"gptq": {"importance_weighting": True}}],
    ],
    ids=["gptaq", "imatrix", "rotation-awq", "asq-rotation-gptq-weighted"],
)
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_calibrated_builds_run_no_quantizer_but_quarks(tmp_path, steps, moe):
    import random

    from qda_quark.fixtures import tiny_model

    model = tiny_model(tmp_path / "model", moe=moe)
    rng = random.Random(0)
    rows = [{"text": " ".join(f"w{rng.randrange(3, 126)}" for _ in range(80))} for _ in range(24)]
    (tmp_path / "calib.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = {
        "model": str(model),
        "out": str(tmp_path / "out"),
        "format": "w4a16",
        "steps": steps,
        "calib": {"file": {"path": str(tmp_path / "calib.jsonl"), "samples": 12, "seqlen": 64}},
    }
    _check(_traced_build(raw), calibrated=True)
