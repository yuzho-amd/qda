# calibration

Scope: every calibrated step (the solvers, the weighted scale search, the smoothing searches) turns a set of texts into per-module statistics -- a Hessian H = Σ x xᵀ, per-channel activation magnitudes, a layer-output loss. The build represents the served activations only as well as those statistics do. Each section is one property of the calibration set; none has a neutral default. The data sources are the harness's (`calib:` of the recipe); what consumes the samples is Quark.

## how Quark consumes the samples
Addresses: what a sample is to the algorithms decides which properties of the set matter. Measured as: the number of samples and tokens in `build.json` (`calibration`), beside each module's token count.
Mechanism: a build gives Quark `samples` token sequences of exactly `seqlen` tokens, one per forward, unpadded. A row longer than `seqlen` is truncated; shorter rows are concatenated until a sample is full (`chunks: false`, the default). Quark caches the first block's inputs for every sample in the model dtype and then works block by block: a block's statistics come from the outputs of the blocks before it -- the quantized ones for the solvers, the float ones for `awq` and `autosmoothquant`. The position information and masks a block needs are recorded from the first sample and replayed for all of them.
Effect: every token of every sample enters every statistic with equal weight; there is no cap and no subsampling, except the clip search of `awq`, which reads 512 tokens spread over the set.
Pitfalls: samples of unequal length would be replayed with the first sample's positions, so the build refuses them; `chunks: true` produces a shorter last piece and is refused for the same reason. Second: memory and time grow with samples times seqlen; a solver build replays every block once per module pattern.

## domain and source
Addresses: a domain that served traffic never exercises still takes a share of H, and a served domain absent from the set leaves its directions unexcited. Measured as: per module, the distance between the calibration H and the H of served-style text (relative Frobenius norm, overlap of the leading eigenvectors), and each domain's share of H.
Mechanism: choose the mix of sources -- general chat, multilingual text, reasoning traces (a long thinking segment followed by a conclusion), text the source model generated itself -- and fix a per-domain quota. `mix` combines sources by weight; `selfgen` has the original model answer a prompt file (with its thinking, when the template enables it) as the first stage of the build and caches the answers.
Effect: the expected H is each domain's second moment weighted by its token share. As the mix approaches the served mix, the expected calibration H moves toward the served-style H; a finite sample keeps its estimation error.
Pitfalls: a public reasoning trace can contain, in full or in part, the statement of a problem that is also used to measure builds. Second: a set the source model generated puts the source's output distribution into H; read a build-to-source distance on text the source did not generate. Third: change the calibration and the method separately, or neither change is attributable.

## rendering: chat template and thinking segments
Addresses: the served model sees its inputs in a chat template, and a long-thinking model spends most generated positions inside a thinking segment. Plain text, or chat text without that segment, gives a different token and position distribution. Measured as: the fraction of calibration positions inside template markup and inside thinking segments, beside the same fractions in served generations.
Mechanism: `messages` rows are rendered by the build through the model's own chat template; `text` rows must already be in it. A `selfgen` source with `render: text` stores the rendered prompt followed by the model's own generation, thinking segment included.
Effect: the fractions of template and thinking positions equal those of the reproduced rendering, so the token and position distribution behind each module's H moves toward the served one; content and context can still differ.
Pitfalls: a thinking segment is long, so it moves the stream toward late positions and toward the thinking style; record it as a separate calibration change. Second: a template applied twice (by the data and by the build) doubles the markers; a hand-written approximation of the template is a different rendering from the model's own. Third: `seqlen` truncates: a trace longer than `seqlen` loses its end, including the conclusion and the end-of-turn token, unless `seqlen` is raised for every part of the mix.

## token budget
Addresses: H is a sum over tokens, so its small eigen-directions are estimated from few effective samples and move when the set is redrawn. Measured as: per module, the distance between the H of two disjoint random subsets of the same texts; the same difference between two builds of one recipe on two subsets (or two `seed` values of the source) is that recipe's calibration repeat noise.
Mechanism: set the token count (`samples` times `seqlen`); the token count, not the text count, sets how well H's small directions are estimated. A module needs at least as many tokens as its input has independent directions before a solver's fit generalises.
Effect: under representative sampling, the subset-to-subset distance of the sample-normalised H shrinks as the token count grows, and the build's dependence on the drawn texts falls. Build time and the memory of the cached block inputs grow with it.
Pitfalls: on a routed-expert model the budget that matters is per expert, a small and uneven fraction of the total (cond-moe-expert-statistics).
Cards: grid-gptq, cond-moe-expert-statistics

## packing and position coverage
Addresses: every sample starts at position zero, so the first positions (the attention sink, the template's opening marker) recur once per sample and carry a share of Σ‖x_t‖² far above their share of tokens. Measured as: the histogram of positions that contribute to H, and the share of Σ‖x_t‖² held by the first positions of each sample.
Mechanism: the length of a sample (`seqlen`) sets how many sample-initial positions there are per token, and whether short rows are packed back to back or one long row fills a sample sets where texts begin inside a sample.
Effect: longer samples lower the share of sample-initial positions; every position up to `seqlen` contributes.
Pitfalls: a statistic that is a maximum over tokens (the scale statistic of `autosmoothquant`) is set by a single extreme token, usually a sample-initial one, whatever its share. Second: packing moves the first tokens of each text, so it changes the heavy-token structure; read the energy curve of hessian-dominated-by-few-tokens on both streams.
Cards: cond-autosmoothquant, cond-awq

## damping
Addresses: directions the texts barely excite have near-zero eigenvalues in H, and the solver's update multiplies by H⁻¹ along them. Measured as: per module, the smallest eigenvalues of the sample-normalised H relative to mean(diag H), beside the module's token count.
Mechanism: `damp_percent` adds λ·mean(diag H) to the diagonal before the factorisation; λ decides how much the solver trusts the weakly excited directions.
Effect: every eigenvalue of the damped H is at least λ·mean(diag H), so the update along weakly excited directions is bounded. As λ grows, the update shrinks toward round-to-nearest on the same grid.
Pitfalls: one λ serves every module of the model: a value that protects an under-sampled module costs the well-sampled ones. Second: λ is in the recipe, not in the checkpoint's config; read `resolved.yaml`.
Cards: grid-gptq, grid-gptaq
