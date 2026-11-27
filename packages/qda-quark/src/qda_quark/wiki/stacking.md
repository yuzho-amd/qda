# stacking

A recipe's `steps:` are Quark algorithms run on the whole model in the order listed, before Quark's final weight
calibration, freeze and export. `qda plan` checks the list; these are its rules and what each order means.

## Kinds

| step | kind | writes the codes | needs calibration data |
|---|---|---|---|
| `rotation` | transform (changes the basis of the float model) | no | no (but `qda plan` asks for a `calib` source whenever a recipe has steps) |
| `autosmoothquant` | smoothing (moves scale between a producer and its consumers) | no | yes |
| `awq` | smoothing, clip search and rounding | yes | yes |
| `imatrix` + `imatrix_apply` | weighted group scales, then round-to-nearest | yes (round-to-nearest at the end) | yes |
| `gptq`, `gptaq` | solver | yes | yes |
| none (`steps: []`) or `rtn` | round-to-nearest | yes | no |

## Rules

- At most one `rotation`, one smoothing step (`autosmoothquant` or `awq`, not both) and one solver.
- `rotation` and `autosmoothquant` may come in either order, both before the solver. The orders are not two views
  of one thing:
  - `rotation -> autosmoothquant`: every scale is searched and folded on the rotated weights, and all of them act.
  - `autosmoothquant -> rotation`: a scale folded into a norm is folded back into that norm's readers by the
    rotation and cancels exactly; only a scale between two Linears (up to down projection) survives, and it was
    searched before its consumer's output side was rotated. On the routed-expert preset, which has only that pair,
    nothing cancels.
- `awq` is the last step: it rounds the weights itself, so a solver after it would requantize them. `rotation -> awq`
  is the only stack with `awq`.
- `imatrix` runs as `imatrix, imatrix_apply` and nothing else (a lone `imatrix` implies its companion). Quark
  refuses `imatrix_apply` together with any other algorithm, so there is no weighted round-to-nearest on a rotated
  or smoothed model; `gptq` with `importance_weighting: true` is the weighted fit that stacks.
- A solver takes the model as the steps before it left it: its Hessians are those of the transformed model.
- Without a solver, `awq` or the imatrix pair, Quark rounds to nearest at the end
  (`rotation`, `autosmoothquant` or both followed by nothing is round-to-nearest of the transformed weights).
- Steps that tune a quantized model (AutoRound, block-wise tuning, distillation) and the deferred Quark algorithms
  (`qronos`, `svdquant`, `local_hessian`) are refused, with the reason.

## Families that plan

```
[]                                             round-to-nearest
[gptq] | [gptaq]                               solver on the original weights
[rotation, gptq] | [rotation, gptaq]
[autosmoothquant, gptq] | [autosmoothquant, gptaq]
[rotation, autosmoothquant, gptq|gptaq]
[autosmoothquant, rotation, gptq|gptaq]
[rotation] | [autosmoothquant] | [rotation, autosmoothquant] | [autosmoothquant, rotation]     then round-to-nearest
[awq] | [rotation, awq]
[imatrix, imatrix_apply]
```

One format decision holds for the whole recipe (`format`, `formats`, `ignore`); it is independent of the steps.
