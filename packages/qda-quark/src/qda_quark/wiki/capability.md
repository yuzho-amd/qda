# capability

Which Quark algorithm implements each card, what a recipe can set, what `qda plan` fixes, and what Quark has that
this search leaves out. Source: AMD Quark at commit 580b305062f plus the fixes in [quark-bugs](quark-bugs.md),
as installed (`quark/torch/algorithm/`, `quark/torch/quantization/`). For observable triggers, comparisons and
trade-offs for each offered method, read [method-selection](method-selection.md). The settings section at the end of this page is
generated from the installed Quark's config classes, so it lists every field Quark has, with Quark's own default
for this model type. How steps stack: [stacking](stacking.md).

| card | implemented by |
|---|---|
| [rot-hadamard-r1](methods/rot-hadamard-r1.md) | `rotation` (`algorithm/rotation/`: R1 only) |
| [cond-autosmoothquant](methods/cond-autosmoothquant.md) | `autosmoothquant` (`algorithm/awq/auto_smooth.py`, `scale.py`) |
| [cond-awq](methods/cond-awq.md) | `awq` (`algorithm/awq/awq.py`, `scale.py`) |
| [cond-moe-expert-statistics](methods/cond-moe-expert-statistics.md) | how every calibrated step sees routed experts (`utils/llm/module_replacement/`) |
| [grid-rtn](methods/grid-rtn.md) | no step: `PerGroupMinMaxObserver` + `ScaledFakeQuantize` |
| [grid-scheme](methods/grid-scheme.md) | `format`, `formats`: Quark schemes `uint4_wo_<group>`, `int4_wo_<group>` |
| [grid-gptq](methods/grid-gptq.md) | `gptq` (`algorithm/gptq/gptq.py`, `common.py`) |
| [grid-gptaq](methods/grid-gptaq.md) | `gptaq` (`algorithm/gptaq/gptaq.py`) |
| [grid-weighted-scale](methods/grid-weighted-scale.md) | `gptq` with `importance_weighting: true`; `imatrix` + `imatrix_apply` (`observer/imatrix_observer.py`, `algorithm/imatrix/`) |
| [grid-served-scale](methods/grid-served-scale.md) | built into the solvers and the weighted observer of the installed wheel |
| [alloc-bf16-exceptions](methods/alloc-bf16-exceptions.md) | `formats: {GLOB: bf16}`, `ignore` -> Quark `exclude` |
| [meas-small-difference](methods/meas-small-difference.md) | not a method: how to compare two builds whose difference is small |

## What changes a result, per step

Only these change the numbers of a build. Everything else in the generated tables below is an architecture path.

| step | settings that change the result | fixed in Quark's source (not settings) |
|---|---|---|
| `rotation` | `rotation_size` | the matrix (plain Hadamard / sqrt(width)), float64 products written back in the model dtype |
| `autosmoothquant` | `compute_scale_loss`; `scaling_layers` (which pairs) | statistic max abs x; ten exponents 0 to 0.9; candidates scored with min/max round-to-nearest |
| `awq` | `scaling_layers` (which pairs; `[]` = clip search and rounding only) | statistic mean abs x; twenty exponents 0 to 0.95; clip thresholds 1.00 to 0.55 of the group's absmax in ten steps on 512 tokens; no weight term in the scale; float inputs for every block |
| `imatrix`, `imatrix_apply` | the calibration set; `require_all` | search grids of the weighted observer; `min_rows` is inert at usual sequence lengths |
| `gptq` | `damp_percent`, `desc_act`, `importance_weighting`, `inside_layer_modules` (order and grouping) | float32 Hessian with every token weighted alike; group scales min/max unless `importance_weighting`; five damping retries, then round-to-nearest for that module |
| `gptaq` | `alpha`, `damp_percent`, `desc_act`, `block_size`, `inside_layer_modules` | as `gptq`; min/max group scales only |
| any calibrated step | the calibration source: `samples`, `seqlen`, `seed`, the texts ([calibration](calibration.md)) | one sample per forward; no cap on tokens |
| every recipe | `format`, `formats`, `ignore` ([grid-scheme](methods/grid-scheme.md), [alloc-bf16-exceptions](methods/alloc-bf16-exceptions.md)) | symmetric scale absmax/7.5; half-to-even rounding; scales stored in the model dtype |

The recipe's top-level `seed` seeds the random generators; with the fixed settings below no in-scope step draws a
random number, so two builds of one recipe on one machine are the same checkpoint.

## `scaling_layers` of `autosmoothquant` and `awq`

Each entry is `{prev_op, layers, inp, module2inspect?}`: the producer the inverse scale is folded into, the Linears
whose input columns take the scale, the Linear whose input is the statistic, and the module whose output is the
loss (required when `layers` has more than one entry). Names are relative to a decoder block. Quark's presets smooth the MLP only
(dense: norm -> gate/up and up -> down; routed experts: up -> down of every expert). Quark itself accepts any entry
whose shapes fit, including ones that change the float model, so `qda plan` admits exactly the folds that are
identities on this architecture:

| entry | note |
|---|---|
| `post_attention_layernorm` -> `mlp.gate_proj`, `mlp.up_proj` (dense) | Quark's preset |
| `mlp.up_proj` -> `mlp.down_proj` (dense); `up_proj` -> `down_proj` (every expert) | Quark's preset |
| `input_layernorm` -> `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj` | all three; for `autosmoothquant` it must be the first entry, with `module2inspect: self_attn` |
| `self_attn.v_proj` -> `self_attn.o_proj` | exact through the elementwise output gate; scales are tied across the query heads that share a value head |
| `input_layernorm` -> `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` | all four readers, with `module2inspect: linear_attn`; the bf16 gates are scaled, not searched |
| `post_attention_layernorm` -> every expert's gate/up, the shared expert's gate/up, `mlp.gate`, `mlp.shared_expert_gate` (routed experts) | all readers of the norm, the router included, with `inp: mlp` and `module2inspect: mlp` |

Refused, because the fold changes the model: a norm into only some of its readers; `gate_proj` -> `down_proj`
(through the activation); anything into `linear_attn.out_proj` (a convolution, an activation and a per-head norm
lie between).

## Fixed by `qda plan`, and why

- `rotation`: `r1: true`; `r2`, `r3`, `r4`, `online_r1_rotation`, `trainable`, `train_smooth` off. R2 does not
  commute with the elementwise output gate of full attention and has no pair on linear-attention blocks; R3, R4
  and online R1 add an operator at inference; the trained variants are tuning. `random_r1: false`: seeded random
  signs are deferred in this search. A smaller `rotation_size` mixes only within its blocks; it is a separate
  transform to measure, not a guaranteed equivalent of full-width rotation.
- `gptq`, `gptaq`: `static_groups: true`. The native checkpoint stores contiguous groups; nothing serves dynamic ones.
- Formats: W4A16 only, groups 32/64/128, routed experts symmetric, one group per checkpoint, one symmetry for the
  dense modules and one for the experts, whole serving units ([grid-scheme](methods/grid-scheme.md)).
- The model is the original float checkpoint; a quantized checkpoint as `model` is refused.
- Calibration samples have equal length and batch size one ([calibration](calibration.md)).

## What Quark has that this search does not use

| Quark feature | status here |
|---|---|
| `qronos`, `svdquant`, `local_hessian` | deferred by the method sheet of this search |
| `autoround`, `blockwise_tuning`, `blockwise_joint_tuning`, distillation | excluded: they tune the quantized model |
| `smooth` (SmoothQuant), `osscar`, `twobitscalar` | not for weight-only 4-bit: activation quantization, pruning, 2-bit |
| weight observers other than min/max (MSE, percentile and histogram observers are per-tensor or per-channel; `PerBlock2DMinMaxObserver` and the MX observers are other layouts) | Quark has no error-minimising per-group observer for this format; the weighted search is the alternative |
| `LearnedAffineObserver`, LSQ, TQT (`QATSpec`, `qad_trainer`) | excluded: they train the quantization parameters |
| `layer_importance_depth_pruning` | excluded: removes layers, not a quantization |
| `quark.torch.extensions.brevitas` (GPFQ, GPFA2Q, its own GPTQ, bias correction) | not used: a separate Brevitas backend, not the `ModelQuantizer` flow this search builds with |
| `imatrix_apply` with a prepared importance file (for example all ones: an unweighted least-squares scale for round-to-nearest) | not offered: `imatrix_apply` runs only as the companion of `imatrix` here |
| `importance_weighting` in GPTAQ | Quark's GPTAQ has no such field |
| `scale_type`, `round_method`, `zero_point_type` of the weight spec | `scale_type: float` is kept (the model dtype); `round_method` has no effect on this path; a float zero point is not servable |
| `static_groups: false`, group sizes other than 32/64/128, per-channel | not servable by the native W4A16 kernels |
| file-to-file quantization, `custom_mode: awq` export | not used: the standard `quantize_model -> freeze -> export_safetensors` flow writes the native checkpoint |
