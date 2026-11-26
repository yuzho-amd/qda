---
name: quant-methods
description: Mechanism cards for W4A16 post-training quantization with AMD Quark on ROCm (rotation, scale smoothing, grids and solvers, calibration sets, which modules stay bf16), with the Quark step, settings and limits of each. Use when a quantized build needs a method or a setting, or a measured state of weights or activations needs a mechanism that addresses it.
---

# quant-methods (AMD Quark, W4A16, ROCm)

{{COUNTS}}. Every transform, scale fit, clip and rounding of a build is AMD Quark's: `qda build` runs
`qda-quark`, which calls Quark's own algorithms on the original float model and exports native Quark W4A16
(`quant_method: quark`), served by vLLM on ROCm through the qda-quark plugin. The harness supplies calibration
text, scheduling and measurement only. The two tables below are generated from the pages they index; read a page
under `references/` when its row applies.

Every card has the same parts: `Addresses:` a phenomenon and how to measure it on any model (`Measured as:`),
`Mechanism:` what Quark does, `Effect:` how it moves that measured quantity, `Quark step:` the recipe step and the
settings that change the result, `Preconditions:`, `Inference overhead:`, `Pitfalls:`. A card says nothing about
how a build of any model came out; whether a method moves the quantity on your model, and what that is worth, is
your measurement. This is a catalogue of what can be tried, in no order.

{{PHENOMENA_HEADING}}

{{PHENOMENA_TABLE}}

{{CARDS_HEADING}}

`*` = costs something at inference (no card of this toolset does: everything is folded into the weights offline).

{{CARDS_TABLE}}

## Other pages

- [capability](references/capability.md) -- which Quark step implements each card, every setting of every step
  with Quark's default for this model, what `qda plan` fixes and why, and what Quark has that this search leaves out.
- [stacking](references/stacking.md) -- which steps combine, in which order, and what each order means.
- [calibration](references/calibration.md) -- the properties of a calibration set and how Quark consumes it.
- [recipes](references/recipes.md) -- recipe forms that run, with the calibration sources.
- [selection](references/selection.md) -- how the baseline is chosen (AMD's published Quark checkpoint first) and
  how candidates are compared.
- [quark-bugs](references/quark-bugs.md) -- defects found in Quark and fixed in the installed wheel, and the limits
  that remain.

Not in this toolset: qda-quant's own steps and observers (`clip: mse/hmse/imse`, `gsq`, `permute`, `guided`,
`scale_kd`, `soup`), anything that tunes an already quantized model (distillation, AutoRound, block-wise tuning),
and Quark's `qronos`, `svdquant` and `local_hessian`, which this search defers. A recipe that names one is refused
by `qda plan` with the reason.
