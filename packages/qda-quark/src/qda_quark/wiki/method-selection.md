# method-selection

Choose a recipe family from an observed failure mode and the time, memory and format constraints. The mechanism
cards describe implementations; this page explains which experiments distinguish them. A local objective is a
diagnostic, not a guarantee about the model's output. These recommendations do not expand the methods or formats
admitted by `qda plan`.

## Route an observation to a useful experiment

| Observation or constraint | Family to consider | Comparison that answers the question |
|---|---|---|
| No representative calibration data, or a data-free format reference is needed | `rtn` | same format and default float exclusions as the calibrated candidate |
| A few weights dominate group ranges and input-channel importance varies | standalone `imatrix`; GPTQ weighted scales if already using GPTQ | RTN vs standalone imatrix; separately GPTQ with weighted scales off vs on |
| Input correlations make independent rounding damage the layer output | `gptq` | RTN vs GPTQ with the same format and calibration distribution |
| A few residual channels dominate many readers' groups | `rotation` before the chosen solver | that solver with vs without R1; also examine float transformation drift |
| A few input channels of an MLP or another foldable pair dominate weighted output error | `autosmoothquant` before the chosen solver | that solver with vs without smoothing, keeping the rest fixed |
| Salient input channels and weight outliers both matter; a calibrated alternative without Hessian inversion is useful | `awq` | AWQ vs RTN/GPTQ; `awq.scaling_layers: []` vs the chosen scaling map isolates scaling from clip-and-round |
| The quantized stream drifts from the float stream with depth | `gptaq` | min/max GPTQ vs GPTAQ on the same inputs, format and preprocessing |
| Experts have sparse or uneven calibration coverage, or a Hessian solve is unstable | calibration coverage and GPTQ damping first; standalone imatrix as a distinct non-inverting alternative | record per-expert tokens, zero-coverage modules and factorization warnings; recheck model outputs on disjoint text |
| Group ranges remain coarse and the format menu allows a different scheme | smaller groups or asymmetric dense groups | same method and calibration, with the change in stored bits reported |
| Damage is concentrated in a serving unit and mixed precision is allowed | `formats: {GLOB: bf16}` | repair that whole unit, price it, then evaluate the rebuilt combination |
| Stored and served grids differ | serving-scale correctness | fix the build/runtime mismatch before ranking algorithms |
| Candidate differences are small or generation behaviour is uncertain | paired measurement and `gencheck` | fixed text/engine for KL; paired prompts and seeds for sampled generations |

There is no universal numeric trigger for outliers, correlation or drift. Inspect representative modules and
compare diagnostic changes with the same model's other layers and calibration batches. A pilot can establish
whether the phenomenon is relevant; a pilot on one layer does not rank whole-model builds. When statistics are
not available, a budgeted exploratory comparison is legitimate: lack of a measurement is not evidence that a
family cannot help.

## RTN: data-free reference

**Try when:** calibration is unavailable, a quick format/loader reference is needed, or a calibrated algorithm
has suspect statistics. Use `steps: []` or `steps: [{rtn: {}}]` at the candidate's exact format.

**Effect and advantages:** group min/max sets the grid and nearest rounding chooses codes. There is no input
statistic, inverse Hessian or solver feedback, so it isolates the format's own rounding behaviour and avoids
calibration overfitting. It removes calibration/solver work, although model loading and export still cost time.

**Limitations and next choice:** min/max spends resolution on outliers and ignores channel importance and
correlation. If weighted group error is concentrated, test imatrix; if off-diagonal input correlations matter,
test GPTQ. RTN on one scheme does not diagnose a different scheme.

Code: `quantization/observer/observer.py`, `PerGroupMinMaxObserver` and
`UniformScalingObserver.calculate_int_quant_params`; `quantization/tensor_quantize.py`, `ScaledFakeQuantize`.
Details: [grid-rtn](methods/grid-rtn.md).

## Standalone Imatrix: weighted scales without Hessian inversion

**Try when:** RTN group ranges are dominated by a few entries, input-channel mean squares vary, or a calibrated
alternative without inverse-Hessian feedback is useful because GPTQ is memory-constrained or unstable. It is also
a distinct family worth considering in a broad method comparison, even if GPTQ-IW has already been tested.

**Effect and advantages:** a float-stream pass records one mean-square input vector per module. The observer
searches each group's scale, and an integer zero point for asymmetric groups, using the diagonal weighted
rounding error. It compares the candidate through the deployed quantizer with min/max, retaining the search only
where that measured group error is no larger. An all-zero-importance group keeps min/max. Statistics storage is
linear in input width rather than quadratic; no Cholesky inversion or cross-column compensation is used.

**Limitations:** the objective ignores correlations between channels, quantized upstream drift and model-level
behaviour. A channel with zero measured importance can be sacrificed within an otherwise observed group. Sparse
expert coverage and domain-biased calibration still matter; avoiding inversion does not make sparse statistics
reliable. Collector and scale-search work can be substantial, and on MoE this backend uses the per-expert path,
so lower statistic memory does not guarantee a shorter full build than packed GPTQ.

**Experiment:** use `steps: [{imatrix: {}}]`, which implies `imatrix_apply`, or name both explicitly. No rotation,
smoothing, AWQ or solver can appear in that list. Compare with same-format RTN and GPTQ using the same calibration
source, sample count, sequence length and seed for the calibrated builds. Record missing-statistic modules;
`imatrix_apply.require_all` detects missing entries, not whether each expert has enough tokens. `imatrix.min_rows`
filters a decoder batch, not a rarely routed expert's individual token count. Stop expanding the branch when
weighted group error barely changes or model-level readings do not improve beyond measured repeat variation.

**Keep the two forms separate:** standalone imatrix rounds on a float-stream weighted grid. GPTQ-IW chooses
weighted scales on the partially quantized stream and then changes unrounded columns through inverse-Hessian
feedback. A GPTQ-IW reading neither measures nor eliminates the standalone imatrix family.

Code: `algorithm/imatrix/collector.py`, `ImatrixCollector.accumulate`, `mean_square` and `ImatrixProcessor.apply`;
`algorithm/imatrix/apply.py`, `_validate_order` and `attach_imatrix`;
`quantization/observer/imatrix_observer.py`, `PerGroupWeightedObserver._keep_better` and `_deployed_error`.
Details: [grid-weighted-scale](methods/grid-weighted-scale.md).

## GPTQ and its weighted-scale option

**Try when:** representative calibration is available and correlated input channels make independent rounding
costly. Compare the layer-output quadratic error under the full input second moment with its diagonal-only
version to see whether scale fitting alone misses a material effect. GPTQ is a useful calibrated solver reference,
not proof that another family is dominated.

**Effect and advantages:** the inverse-Hessian update redistributes each rounded column's error into columns
not yet rounded. Calibration propagates through already quantized blocks and earlier module patterns, so the
solver sees the stream the partial build actually produces. The checkpoint uses the ordinary native grid.

**Limitations:** statistic storage is quadratic in input width and the factorization is costly. Under-sampled
experts or nearly unexcited directions make feedback unreliable; zero-diagonal channels in observed modules can
be zeroed. Inspect routed coverage and factorization warnings. GPTQ can retry with stronger damping and fall back
to identity feedback, which is effectively nearest rounding on its chosen scales, without a structural failure.

**Useful knobs:**

- Increase `damp_percent` when factorization retries or poor holdout behaviour suggest unstable low-curvature
  directions; stronger damping weakens feedback. Do not increase it blindly for a well-sampled model.
- Compare `desc_act` on/off when input importance is strongly uneven: it changes solve order, while
  `static_groups: true` retains the original contiguous groups. Keep module-pattern order fixed when isolating it.
- Consider `importance_weighting: true` when outliers or channel importance make min/max scales costly. Compare
  off/on with exactly the same preprocessing and calibration. The weighted fit ranks the weights before the
  solver changes them; its group-error safeguard does not guarantee the final solve or model output improves.
- Treat `block_size` primarily as an execution/workspace knob for GPTQ, not a new quantization mechanism.
  Floating-point update order can still change outputs; do not claim byte equivalence without checking it.
- `inside_layer_modules` sets which Linears of a block are solved and in which order: each pattern is solved on
  inputs that already contain the quantization of the patterns before it, and costs one replay of the block.
  Consider regrouping (for example solving q/k/v together, or the expert gate/up before down) when you want later
  modules to see, or not to see, earlier modules' rounding, or when replays dominate build time; merged patterns
  are solved on the same inputs. Keep the default order when isolating any other knob, and keep every quantized
  Linear covered: a module left out is rounded to nearest.

**IW coverage on routed experts:** the installed Quark (`580b305062f` with the fixes in quark-bugs) applies the
weighted fit to packed experts too: each expert's group scales are searched with its own diag(H), as on a
per-expert Linear. Earlier Quark builds kept min/max for packed experts (`weighted_scales_skip_reason`, a log
warning only), so a packed off/on comparison made with such a build measured the dense modules alone.

Code: `algorithm/gptq/gptq.py`, `GPTQ.quantize`, `weighted_scales_skip_reason` and
`_compute_hinv_cholesky_factor`; `algorithm/common.py`, `BaseHessianProcessor.apply`.
Details: [grid-gptq](methods/grid-gptq.md), [grid-weighted-scale](methods/grid-weighted-scale.md).

## Rotation R1: change the residual basis before quantization

**Try when:** the same few residual coordinates dominate multiple readers' weight groups, or a candidate needs
a basis-change comparison beyond scale fitting. Measure reader group absmax/rms and residual-channel magnitudes.
Start with the admitted full hidden width and compare the chosen solver with and without rotation.

**Effect and advantages:** consistent Hadamard mixing can distribute concentrated coordinates across channels;
RMSNorm gains and rotations are folded into readers and writers. The ideal float function is preserved by a
complete compatible map, and no online operator or extra checkpoint branch is needed.

**Limitations:** stored-dtype rounding introduces a transformation floor; router top-k choices near ties can
change before weight quantization. Mixing need not lower every group's range or the model's output distance.
Verify all readers/writers, including vision paths if used. In this backend, rotation followed by `gptq` or
`gptaq` keeps a MoE build packed (the packed banks and the router are rotated through equivalent 2D views); with
`autosmoothquant`, `awq`, `imatrix` or round-to-nearest after it the experts are solved one at a time, so budget
from a comparable build.

**Experiment and stop rule:** inspect transformation-only drift and routing changes as well as the final
solver build. A smaller power-of-two `rotation_size` that divides the hidden width is a block-diagonal transform:
it mixes less broadly and may reduce matrix work, but must be measured separately. Size one isolates norm folding.
Do not enable pinned R2/R3/R4, random or online variants. Stop expanding rotation when its transformation floor or
build cost outweighs the solver's measured gain. If smoothing is added, compare it after rotation first; scales
folded into a norm before rotation are absorbed back into its readers and cancel.

Code: `algorithm/rotation/rotation.py`, `RotationProcessor.r1`, `fuse_normalization` and `fuse_r1`;
`algorithm/rotation/rotation_utils.py`, `rotate_with_size`.
Details: [rot-hadamard-r1](methods/rot-hadamard-r1.md), [stacking](stacking.md).

## AutoSmoothQuant: protect salient input channels while keeping a solver

**Try when:** a few input channels of a valid foldable pair, particularly MLP intermediate channels, dominate
activation-weighted output error. Residual outlier mixing and MLP intermediate scaling address different places;
a rotation result alone does not eliminate the smoothing family.

**Effect and advantages:** the implementation searches ten exponents of per-channel maximum activation. It
multiplies consumer columns and folds the inverse into their producer, leaving float weights for the next solver.
Important channels can receive finer effective resolution without a runtime scaling operator. It composes with
GPTQ or GPTAQ and can target a valid map beyond the model preset.

**Limitations:** maximum statistics can be set by one token; calibration packing and domain mix matter. The
search uses nearest-rounded scaled weights, rather than the later solver's final error. On W4A16 its input
quantizer is absent, so this is a weight-resolution search, not activation quantization. A rare expert's scale
can fit a few tokens. Extra searches and per-expert expansion can dominate build time.

**Experiment:** compare a solver with vs without `autosmoothquant: {}` at identical calibration. For rotation
builds, compare `rotation -> solver` with `rotation -> autosmoothquant -> solver`; reverse order is a separate
experiment because norm-folded scales cancel. Check that the scaling map hits the diagnosed modules and preserves
all readers of a norm. Try MAE rather than MSE if a few output residuals dominate the search; RMSE has the same
candidate ranking as MSE.

**Which `scaling_layers` to try:** Quark's preset smooths only the MLP (routed experts: up -> down). The other folds
`qda plan` admits (capability.md lists them) address other places: `input_layernorm -> q/k/v` (with
`module2inspect: self_attn`) and `input_layernorm -> in_proj_qkv/z/a/b` (with `module2inspect: linear_attn`) for
salient residual channels entering the mixers; `v_proj -> o_proj` for value-channel outliers, with no inspected
module needed; `post_attention_layernorm` -> every reader (experts, shared expert, router, with
`module2inspect: mlp`) for the MoE input. Add one group at a time so each can be attributed. A group with
`module2inspect` on an attention or linear-attention block feeds every calibration sample through that block at
once: with many long samples it runs out of memory or its fused kernels fail to launch, so give such a recipe far
fewer or shorter samples than the solver after it would use (calibration samples are shared by every step). Stop a branch whose selected scales are near identity or whose final model-level gain
does not justify the extra build work. A default-preset result says nothing about untested legal maps.

Code: `algorithm/awq/auto_smooth.py`, `_search_best_scale` and `_compute_best_scale`;
`algorithm/awq/scale.py`, `scale_ln_fcs` and `scale_fc_fc`.
Details: [cond-autosmoothquant](methods/cond-autosmoothquant.md), [capability](capability.md).

## AWQ: scale, clip and round without inverse-Hessian feedback

**Try when:** salient input channels and a few range-setting weights are both evident, or a calibrated family
without Hessian inversion is useful. It differs from standalone imatrix: scaling changes channels jointly across
producer/consumer pairs, and clipping is ranked on token-weighted group output contributions.

**Effect and advantages:** activation means drive a twenty-exponent scale search; a later per-row/group clip
search trades a few large entries for a finer grid. It avoids quadratic Hessian statistics and stores native
codes without online operators. Means are less directly controlled by a single maximum than AutoSmoothQuant's
statistics, although a large enough outlier can still dominate a mean.

**Limitations:** scaling, clipping and nearest rounding are separate stages; the scale search does not see the
later clip. Blocks are searched on float-stream inputs, so upstream quantization drift is not compensated.
Clipping samples at most 512 tokens with no per-expert reliability threshold. Full-attention query/key names are
exempt, but a fused linear-attention input projection is not automatically exempt. Token-feature caches and
repeated forward searches cost memory/time; absence of inversion does not guarantee a faster full build.

**Experiment:** compare `awq: {}` with RTN/GPTQ at the same format/calibration. To isolate scaling, compare
`awq.scaling_layers: []` (clip-and-round) with a valid scaling map. AWQ already rounds, so no GPTQ/GPTAQ or
AutoSmoothQuant follows it; `rotation -> awq` is the admitted rotated variant. Inspect clip ratios, expert
coverage and model-level readings before expanding it. A rotated AWQ result does not measure unrotated AWQ.

Code: `algorithm/awq/awq.py`, `_compute_best_scale`, `_compute_best_clip`, `_get_input_feat` and `_apply_quant`.
Details: [cond-awq](methods/cond-awq.md).

## GPTAQ: compensate quantized upstream drift

**Try when:** float and partially quantized inputs diverge with depth, and ordinary GPTQ's local reconstruction
does not explain the remaining model-output error. Check paired layer inputs, not just weight error.

**Effect and advantages:** the solver gathers both the quantized-input second moment and the float/quantized
input cross residual. Its extra update asks later columns to help reproduce the float layer output from the
quantized stream. It adds no operator to inference and is a distinct target from GPTQ's weight-error objective.

**Limitations:** two paired forwards per sample and module pattern, an extra quadratic statistic and retained
float weights/inputs raise build memory and time. The correction can fit calibration drift that does not
generalize. Router replay pairs the float pass to the quantized routing; it does not independently correct a
changed router top-k decision. This implementation has no IW scale search. Factorization errors can fail GPTAQ
after retries; it requests no identity fallback, unlike ordinary GPTQ.

**Experiment:** compare with min/max GPTQ using the same format, calibration, preprocessing, damping and module
order. If the current recipe is GPTQ-IW, keep it as a separate reference rather than attributing two changed
mechanisms to the asymmetric objective alone. Start from the admitted default `alpha` and, if promising, compare
zero and a stronger value. Zero removes the asymmetric correction in the algorithm, but implementation and
floating-point paths need not be byte-identical to GPTQ. Neither the discrete quantization nor the code guarantees
that `alpha: 1` minimizes calibration loss or model-output distance. Hold `block_size` fixed for objective
comparisons, because it can change the correction. `damp_percent`, `desc_act` and `inside_layer_modules` act as
for GPTQ. Defer this branch if upstream drift is small or its full build cannot finish inside the remaining budget.

Code: `algorithm/gptaq/gptaq.py`, `add_batch_quantized`, `add_batch_nonquantized`, `quantize` and
`GptaqProcessor._collect_statistics`.
Details: [grid-gptaq](methods/grid-gptaq.md).

## Calibration choices

Every calibrated step reads the same samples, so the calibration set is a lever for every family; change it
separately from the method so either change can be attributed. Details: [calibration](calibration.md), and the
sources and their fields in [recipes](recipes.md).

- **Source and domain:** try text in the served format (the model's chat template, with its thinking segments when
  the model thinks) when the default chat/multilingual file under-represents what is served; `selfgen` makes the
  original model write it from your own prompts as the build's first stage. Keep part of the general text in a
  mix when general and multilingual behaviour also matter, and read the result on text the source model did not
  write as well.
- **Token budget:** raise `samples` or `seqlen` when a module's statistic is under-determined (routed experts with
  few tokens, small eigenvalues of H, a large calibration repeat noise). Build time and memory grow with the token
  count, and per-expert coverage depends on the domain mix more than on the total.
- **Sample length:** raise `seqlen` when long traces are cut before their conclusion or when sample-initial
  positions dominate statistics; every part of a mix needs the same `seqlen`.
- **Order and redraws:** `seed` reorders or redraws samples; two builds that differ only in it measure the
  calibration repeat noise, which a small difference between two recipes must exceed to count.

## Format, precision and measurement choices

- **Group size and symmetry:** consider smaller groups when range-setting entries remain localized and the
  format menu/budget allows more metadata. Consider asymmetric dense groups when their ranges are skewed.
  Routed experts remain symmetric. In this native format both symmetries store a scale and packed zero point,
  so symmetry alone does not add metadata; smaller groups do. Price the actual recipe, and measure runtime when
  groups change. A format-menu restriction is a reason to defer, not evidence of poor quality.
- **BF16 exceptions:** consider a whole serving unit only when mixed precision is allowed and an intervention
  suggests useful model-level repair per added bit. Local layer error alone does not rank repair value. Rebuild
  the combination from the float model; a diagnostic splice is not a deliverable. BF16 uses ordinary source
  operators but increases storage/bandwidth and can change throughput. With `--no-mixed-precision`, retain the
  default float exclusions and spend effort on data/methods instead.
- **MoE statistics:** inspect routed-token coverage for all calibrated methods. Token count below input width
  is a warning about rank, not a universal failure threshold: repeated or correlated tokens may still provide
  little information above that count. Improve relevant domain coverage before indiscriminately increasing
  sample length or damping. Packed status (`build.json`: `packed_experts`) is an execution choice: the same
  arithmetic per expert in another floating-point order.
- **Serving scales:** this is a correctness condition, not a selectable algorithm. Ensure codes were chosen
  against the dtype/grid actually served. A post-export scale cast is not a replacement for rounding scales
  before the solve. Compare reconstructed weights to the runtime conversion before interpreting method gains.
- **Small differences:** compare KL on fixed text, reference and engine. For sampled generation use paired
  prompts/seeds and report finishing/loop behaviour separately. Check repeat variation before spending many
  builds on small knob changes; confirm the chosen recipe on disjoint text and long generations.

Details: [grid-scheme](methods/grid-scheme.md), [alloc-bf16-exceptions](methods/alloc-bf16-exceptions.md),
[cond-moe-expert-statistics](methods/cond-moe-expert-statistics.md),
[grid-served-scale](methods/grid-served-scale.md), [meas-small-difference](methods/meas-small-difference.md).

## Algorithms that require a different scope

The following mechanisms explain the unavailable entries in capability; they are not extra candidates in this
toolset. A policy exclusion is distinct from an algorithm having no useful application.

| Algorithm | When the mechanism is relevant outside this scope | Effect, advantage and limitation | Why it is not chosen here |
|---|---|---|---|
| `qronos` | quantized upstream drift motivates a different asymmetric solver | uses quantized-input H and float/quantized cross moment G in sequential reconstruction; no extra inference branch, but paired forwards, quadratic matrices and numerical stabilization cost work | explicitly deferred by the method sheet; not an admitted alternative to GPTAQ |
| `svdquant` | a material weight component can be carried in a low-rank high-precision branch | SVD splits that component from a quantized residual; rank offers an extra fidelity/storage trade-off, but factorization and an added inference branch change export/runtime requirements | deferred; native W4A16 does not serve the correction branch |
| `local_hessian` | static FP4 block scale error depends on correlations within a block | ranks FP4-representable scales on a block quadratic form; keeps within-block correlations without a full-layer inverse, but still needs calibration and ignores cross-block terms | reviewed implementation supports MXFP4/NVFP4, not the admitted integer W4A16 formats |
| `smooth` | activation quantization needs a weight/activation range balance | uses activation and weight maxima with a chosen exponent and folds scales; no reconstruction exponent search, so it can move error into weights | this weight-only toolset has no activation quantizer and does not offer this step |
| `autoround` | tuning is permitted and calibrated rounding/clip decisions need optimization | signed-gradient block reconstruction learns rounding offsets and optionally clip parameters; no full-Hessian inversion, but iterative training, overfitting and wrapper/export checks are needed | quantized-model tuning is excluded |
| `blockwise_tuning`, `blockwise_joint_tuning` | training a block to reproduce float outputs is permitted | gradient reconstruction can adjust selected weights, and joint tuning also adjusts quantization parameters; higher optimization cost and calibration dependence | tuning is excluded |
| `osscar` | structured channel pruning is the objective | chooses retained channels using reconstruction statistics; can reduce architecture work, but removes capacity and changes the model | pruning is outside this format/architecture-preserving search |
| `twobitscalar` | a four-level scalar grid is the intended representation | per-group four-level scale search and optional activation scaling target a 2-bit representation; clipping/capacity and storage/runtime support must be evaluated | a different bit width and representation from native W4A16 |

Code: `algorithm/qronos/qronos.py`; `algorithm/svdquant/svdquant.py`, `_svd_decompose` and
`ErrorCorrectedModule.forward`; `algorithm/local_hessian/local_hessian.py`, `_block_quadratic_form` and scale
searches; `algorithm/awq/smooth.py`; `experimental/torch/autoround/autoround.py`, `optimize_wrappers_signed_sgd`;
`algorithm/blockwise_tuning/` and `algorithm/blockwise_joint_tuning/`; `algorithm/osscar/osscar.py`;
`experimental/torch/twobitscalar/twobitscalar.py`.

## Spend a search budget on distinguishable questions

For a broad method search, consider independent recipe families before many nearby parameter values. A sensible
candidate set can include a data-free reference, standalone weighted RTN, a Hessian solver, an AWQ alternative
and conditionally a basis change, smoothing or asymmetric solver. This is not a mandatory sequence or exhaustive
build list. Choose from observed failures, prior comparable costs and the time left for export and validation.
Lower matrix-statistic cost does not imply lower whole-build cost, especially when expert packing changes.

Keep the family, hypothesis, compared recipe, expected diagnostic change, observed model-level result and next
decision in notes. For a promising family not built, record a concrete reason such as incompatible composition,
missing calibration, a format restriction, insufficient remaining time, or an ineffective pilot. Distinguish
"not measured" from "measured without useful change". If a conditioner is ineffective only in one order/map,
record that order/map rather than declaring the entire algorithm ineffective. Reserve enough time to validate
the selected family, and use the measurement rules in [selection](selection.md).
