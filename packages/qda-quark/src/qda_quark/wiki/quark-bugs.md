# quark-bugs

Defects found in AMD Quark (the installed wheel: commit 580b305062f plus the fixes below) while it was put behind `qda build`, each fixed in Quark's own
source and covered by a regression test there; and the limits that remain. The installed wheel is built from the
patched source (`build_quark_wheel.sh`); a build whose checkpoint does not match what `qda plan` priced fails,
naming the wheel. None of the fixes adds an algorithm of another library.

## Fixed in the installed wheel

| defect | effect before | fix |
|---|---|---|
| GPTQ / GPTAQ zeroed every weight of a module that received no calibration token (a routed expert) | an all-zero expert in the checkpoint | the weights are kept and rounded to nearest (identity Hessian); a partly unexcited module keeps the dead-column rule |
| GPTQ's captured-graph cache did not distinguish quantization specs | a symmetric expert and an asymmetric projection of one shape reused one graph | the spec is part of the cache key |
| dynamic-group scales and zero points referenced one mutable buffer | every group got the last group's scale (`static_groups: false`) | each group keeps its own copy; GPTAQ's dynamic groups now see the in-block error feedback. Recipes keep `static_groups: true` |
| the weighted scale search kept its result on a tie, and a group with all-zero importance ties at zero error | the asymmetric refit returned the smallest scale and flushed the group to zero | such a group keeps min/max |
| solvers and the weighted observer stored float32 group scales although Quark documents `scale_type: float` as the model's dtype | 16 more bits per group than round-to-nearest or AWQ builds, and codes fitted to scales the runtime rounds again | scales are rounded to the model dtype before the solve or the comparison with min/max, and stored in it |
| a scale folded into a norm written x*(1+w): the gain was formed in the 16-bit dtype, and a small gain could round to exactly zero | float error growing with the scale range; a channel removed; the clip search of AWQ reading inputs the model no longer produced | the norm stores the nearest representable nonzero gain, the consumers take the scale that stored gain implies, and the cached inputs follow it |
| AWQ's attention scale search replayed a block on its own outputs | wrong loss for attention groups | the block's own inputs are kept for the float target and the candidates |
| AWQ's clip search read tokens at a fixed stride of the concatenated set | with equal-length samples the same in-sequence positions of every sample, a quarter of them first tokens at common sizes and nothing but first tokens from 512 samples on | 512 tokens spread evenly over the whole set |
| value -> output projection scales under grouped-query attention: the search scored per-channel scales, the fold applied scales tied across the query heads of a value head | an unscored scale folded; AWQ's clip inputs divided by the wrong scale | the search scores, and the cache follows, the tied scales |
| a scaling group containing a bf16 Linear (a router, a gate) stopped the build | a norm could not be folded into all of its readers | a float reader takes the scale without being searched |
| AutoSmoothQuant's RMSE was mean(abs(error)^0.5) | not the stated loss | sqrt(mean(error^2)); ranks as MSE |
| `rotation` with the default `rotation_size` read a config field composite configs do not have; `random_r1` was refused with any `rotation_size` | the documented default crashed on this architecture | sizes are read from the text config |
| GPTQ `importance_weighting` on packed routed experts (`QUARK_FUSED_MOE_ALGO=1`) kept min/max group scales for every expert (a warning in the build log only); only the dense modules were weighted | a packed GPTQ "importance weighted" build weighted no expert | each expert's group scales are searched with its own diag(H), as on per-expert Linears (same scales and codes) |
| `rotation` was refused with packed routed experts (`QUARK_FUSED_MOE_ALGO=1` allowed only the GPTQ family; the rotation accepted only `nn.Linear`, while packed experts are 3D `QuantBatchedExpertLinear` banks and the router is the model's own module) | every rotation + solver build solved the experts one at a time: 2.5-6 h on a 35B MoE instead of under an hour | `rotation` runs ahead of `gptq`/`gptaq` on the packed model; the banks and the router are rotated through equivalent 2D views and written back (the rotated weights equal the per-expert rotation's) |

## Limits that remain (not bugs of a recipe `qda plan` admits)

- GPTQ's `importance_weighting` skips fused expert weights with three dimensions in this version
  (`weighted_scales_skip_reason`), retaining min/max with a warning. A packed MoE off/on comparison does not
  measure weighted scales on routed experts; verify a per-expert path or an installed fix before interpreting it.
- The second QuaRot rotation (R2) cannot be absorbed: an elementwise output gate sits between the value and the
  output projection of full attention, and linear-attention blocks have no such pair. Only R1 is offered.
- The compiled fake-quantize kernel can reuse a graph specialised for another axis when one process quantizes with
  two group sizes and two channel axes. A build has one group size, so it cannot occur in a recipe; do not call the
  kernel from your own scripts with varying group sizes in one process.
- No minimum-token rule in any calibrated step: a module with very few tokens is fitted to them
  ([grid-gptq](methods/grid-gptq.md), [cond-moe-expert-statistics](methods/cond-moe-expert-statistics.md)).
- If a module's damped Hessian does not factor, GPTQ rounds that module to nearest after five retries, with a
  warning in the build log only; GPTAQ stops the build.
- AWQ and AutoSmoothQuant score their scales with round-to-nearest in the model dtype; AWQ never propagates
  quantization error to later blocks.
- Quark replays one sample's position information for all samples: calibration samples must have equal length.
- Quark's `imatrix` default path is one file name; the backend gives every build its own file beside the checkpoint.
- Rotation covers the text decoder and the vision merger; a multi-token-prediction head is not exported.
- vLLM 0.27.1 has no native Quark W4A16 loader of its own: the qda-quark plugin registers dense and routed-expert
  loading. The checkpoint format and every stored value stay Quark's.
