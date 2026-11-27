# selection

How the baseline (candidate 0) of a Quark search is chosen, and how candidates are compared with it.
Choosing an algorithm family is covered separately in [method-selection](method-selection.md).

## Baseline: an AMD-published Quark checkpoint if one qualifies

`prepare --builder quark` looks on the Hugging Face Hub for a checkpoint that satisfies all of:

- published by **amd** (the repository owner, not a name match);
- its model card names the exact original as `base_model`;
- its `config.json` declares `quant_method: quark` with static per-group int4 weights (`int4` symmetric or `uint4`
  asymmetric, `qscheme: per_group`, weight-only) at the search's group size;
- the decoder architecture equals the original's;
- on a routed-expert model, every expert is symmetric (vLLM 0.27.1 on ROCm serves W4A16 experts symmetric only).

AMD also publishes torchao, llm-compressor, ONNX, NPU and GGUF builds of the same models. They are other toolchains
and are never a baseline of this search; neither is a checkpoint of another publisher.

A release that passes is downloaded at its pinned commit (serving files at the top level only) and must then pass
the admission every hand-in passes: tokenizer, chat template and generation files equal to the original's byte for
byte, the original's architecture settings, unquantized tensors in the original's dtype, a format of the run's
menu, bits per weight within the budget, and a real load in vLLM on ROCm. A release that fails any of these is
recorded with the reason and is not used.

## Otherwise: a local Quark GPTQ build

When no release qualifies, `prepare` builds candidate 0 from the original with Quark GPTQ (Quark's per-model
defaults, the run's format, the default calibration file) and records why in `build.json`
(`baseline_source: {origin: local-quark-gptq, reason: ...}`). With the Hub offline the reason says that availability
was not checked; a network error in online mode stops `prepare` instead of being read as "no release".

## What the baseline is for

It is the reference a result is compared with, measured the same way (same scorer, reference text, window, engine),
and the checkpoint whose format the judge compares hand-ins with. It is not a starting point to refine: every build
starts from the original float model, and a build whose `model` is a quantized checkpoint is refused. Handing the
baseline in as-is is not a result.

## Comparing candidates

- Compare KL only between readings made the same way; a difference of a few percent between two builds is within
  the repeat noise of calibration sampling (see [meas-small-difference](methods/meas-small-difference.md)).
- KL reads text the original model wrote. Before choosing a result, also run `gencheck` on it and on the baseline:
  loops and answers cut at the token limit do not show in KL.
- `qda plan` prices a recipe exactly; `bpw DIR` prices a checkpoint.

## Releases found (checked 2026-11-25; `qda-quark baselines MODEL` repeats the metadata check)

- Qwen3.5-9B: no AMD Quark W4A16 release (torchao, ONNX and NPU builds only): local Quark GPTQ.
- Qwen3.6-35B-A3B: `amd/Qwen3.6-35B-A3B-Quark-INT4-G128` (commit `51f813c7d92a8f504d6e3ada7520a7e08db50e13`) passes
  the metadata rule and fails admission: its tokenizer, chat template and generation files differ from the
  original's and its unquantized tensors are stored float16. `amd/Qwen3.6-35B-A3B-Quark-UINT4-G128`
  (`29e65c4c7338b2b2904033c51fcff6ed1cf079a3`) has asymmetric experts. Neither qualifies: local Quark GPTQ.
