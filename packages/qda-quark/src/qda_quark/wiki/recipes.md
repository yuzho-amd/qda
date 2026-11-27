# recipes

`qda plan RECIPE.yaml` resolves and prices a recipe on the CPU; `qda build RECIPE.yaml` runs it as a GPU job. The
model is the original float checkpoint; the output is a native Quark W4A16 checkpoint. Write absolute paths for `out` and
every calibration file: where a relative path resolves depends on how the build runs. In a search with build receipts
(TASK.md: "Build-receipt policy: enabled") `out` resolves against your working directory, while the calibration and
`selfgen` paths resolve beside the recipe file; in a search without receipts both resolve against your working
directory; run directly (`qda-quark build FILE`), both resolve beside the recipe file. With receipts the checkpoint stays
in the judge's custody: `out` is where `kl`, `gencheck`, `bpw` and `handin` find it, and it looks empty from your shell.

## A solver recipe

```yaml
model: /models/ORIGINAL
out: /work/ckpt/r1-gptq
format: w4a16                      # asymmetric group 128; routed experts are stored symmetric
steps:
  - rotation: {}
  - gptq: {damp_percent: 0.01, desc_act: true, importance_weighting: true}
calib:
  file: {path: data/calib.jsonl, samples: 256, seqlen: 2048, seed: 1}
seed: 0
```

Variants, one change each:

- no rotation: drop the first step;
- the other solver: `- gptaq: {alpha: 0.25, damp_percent: 0.01}` (no `importance_weighting` there);
- smoothing before the solver: add `- autosmoothquant: {compute_scale_loss: MSE}` after `rotation` (after, so that
  its norm scales are not cancelled; see [stacking](stacking.md));
- AWQ instead of a solver: `steps: [{rotation: {}}, {awq: {}}]` or `steps: [{awq: {}}]`;
- round-to-nearest: `steps: []` and no `calib`;
- weighted round-to-nearest: `steps: [{imatrix: {}}]` (its companion is implied; nothing else in the list).

## Keeping modules bf16

```yaml
format: w4a16
formats:
  "*.layers.31.mlp.down_proj": bf16          # one module
  "*.self_attn.q_proj": bf16                 # a unit moves together: q, k and v
  "*.self_attn.k_proj": bf16
  "*.self_attn.v_proj": bf16
```

This is mixed precision and needs a run with a bits-per-weight budget. A run without one (TASK.md: "No
bits-per-weight budget"; `qda-quark --no-mixed-precision`) refuses a bf16 entry in `formats` and any `ignore` other
than the default in `qda plan`, and the judge refuses such a checkpoint. With a budget, `qda plan` prints the resulting bits per weight, exactly what `bpw DIR` will report for the build, and refuses a
split unit. Scales are stored in the model dtype for every method, so a solver build costs what a round-to-nearest
build costs. See [alloc-bf16-exceptions](methods/alloc-bf16-exceptions.md).

## A wider scaling map

```yaml
steps:
  - rotation: {}
  - autosmoothquant:
      compute_scale_loss: MSE
      scaling_layers:
        - {prev_op: input_layernorm, layers: [self_attn.q_proj, self_attn.k_proj, self_attn.v_proj],
           inp: self_attn.q_proj, module2inspect: self_attn}
        - {prev_op: self_attn.v_proj, layers: [self_attn.o_proj], inp: self_attn.o_proj}
        - {prev_op: input_layernorm,
           layers: [linear_attn.in_proj_qkv, linear_attn.in_proj_z, linear_attn.in_proj_a, linear_attn.in_proj_b],
           inp: linear_attn.in_proj_qkv, module2inspect: linear_attn}
        - {prev_op: post_attention_layernorm, layers: [mlp.gate_proj, mlp.up_proj], inp: mlp.gate_proj,
           module2inspect: mlp}
        - {prev_op: mlp.up_proj, layers: [mlp.down_proj], inp: mlp.down_proj}
  - gptq: {importance_weighting: true}
```

This is the dense form; [capability](capability.md) lists every entry `qda plan` admits and the routed-expert ones.
An entry names a module missing on some blocks (full attention on a linear-attention block); Quark skips it there.

## Calibration sources

Calibration data are the harness's sources; Quark consumes the token samples ([calibration](calibration.md)).

```yaml
calib:
  mix:
    samples: 256
    parts:
      - {file: {path: data/chat.jsonl, seqlen: 2048}, weight: 1}
      - {file: {path: data/multilingual.jsonl, seqlen: 2048}, weight: 1}
      - selfgen:
          prompts: prompts.jsonl                       # one {"id": ..., "prompt": ...} per line
          chat_template_kwargs: {enable_thinking: true}
          render: text                                 # the rendered prompt and the model's own generation
          max_tokens: 4096                             # thinking plus answer
          seqlen: 2048
        weight: 6
```

- `file` rows are `messages` (rendered through the model's own chat template by the build) or `text` already in
  that template. Short rows are packed into samples of exactly `seqlen` tokens; long rows are truncated at `seqlen`.
  `seed: 0` keeps the file's order, another value shuffles the samples.
- `selfgen` generates with the original float model as the first stage of the build and caches the answers per
  model and settings. If the model ships no sampling settings, give `sampling: {temperature: ..., top_p: ...}`.
- Every part of a `mix` needs the same `seqlen`: samples must have equal length. Keep `chunks: false`.
- A row cut at `seqlen` loses its end. To calibrate on whole long traces, raise `seqlen` for every part.

Every source takes `samples`, `seqlen` and `seed` (and `chunks`, kept false). The sources a recipe can name:

| source | fields | use |
|---|---|---|
| `file` | `path` | a JSONL of `messages` or rendered `text` rows |
| `mix` | `parts`: file parts `{path, weight}` (mixed as rows; with `rows`, `heldout`, `ngram`, `out`) or source parts `{<source>: settings, weight}` (mixed as samples, as in the example above; with `mix_seed`) | one mix holds file parts or source parts, not both |
| `selfgen` | `prompts`, `n`, `max_tokens`, `gen_seed`, `render` (`text` / `messages`), `chat_template_kwargs`, `sampling`, `gpu_memory_utilization` | the original model's own answers, generated as the build's first stage and cached per model and settings |
| `slice` | `pool` (a directory of `<name>.jsonl`), `names` (one name or `{name: weight}`), `mix_seed` | named slices of a calibration pool, recorded with their file digests |
| `hf` | `dataset`, `revision`, `subset`, `split`, `column`, `rows` | rows of a Hugging Face dataset read from its files in `HF_HOME`; a build without network needs them downloaded already |
| `corpus` | one corpus key with its settings (e.g. `{file: {path: prompts.jsonl}}`) | the calibration rows a corpus plugin reserves |

`vlm` (image-text rows) is refused by `qda plan` on this backend: Quark's calibration forward here takes token ids
only, so image rows would be calibrated without their images. Every row of every source is filtered against the
run's reference prompts (`build.json`: `calibration.contamination`).

## What a build writes

`resolved.yaml` (every setting after defaults), `build.json` (steps, calibration sample count and hash, stored and
planned bits per weight, timings, versions) and the checkpoint. `qda methods` prints the method table.
