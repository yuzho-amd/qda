<p align="center">
  <img src="docs/assets/logo.png" alt="QDA" width="190">
</p>

<h3 align="center">
LLM quantization recipes, designed by an agent
</h3>

<p align="center">
| <a href="https://mit-han-lab.github.io/qda-blog"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2611.23388"><b>Paper</b></a> | <a href="docs/index.md"><b>Docs</b></a> | <a href="https://huggingface.co/qda-lab"><b>Models</b></a> |
</p>

**QDA** is a system for LLM quantization in which a coding agent designs the recipe for each model and precision.
Quantizing an LLM to 4 or 3 bits makes it much cheaper to serve. The best way to do it, the *recipe* (which methods,
in which order, with which settings), differs from model to model, and finding it by hand is slow, expert work. In
QDA, the agent proposes recipes, QDA builds each one and scores it in minutes, and the best one ships as a checkpoint
that stock **vLLM** or **llama.cpp** loads with no extra code.

In the [paper](https://arxiv.org/abs/2611.23388), QDA's recipes beat the strongest public recipe on four reasoning
models by 0.9 to 2.2 accuracy points on average. On GLM-5.3-Flash at NVFP4, they keep 98.3% of the FP8 model's
accuracy, against 96.9% for the best vendor checkpoint. Builds are fast too: on 2 H100s, QDA's GPTQ runs 2.95x to
10.69x faster than llm-compressor 0.15 ([measurements](docs/reproduce.md#build-speed-against-llm-compressor)).

<p align="center">
  <img src="docs/assets/teaser.png" alt="Accuracy over the best public recipe, GLM-5.3-Flash at NVFP4, and GPTQ build speed" width="860">
</p>

## AMD ROCm + Quark quick start

Follow QDA's recipe search workflow for **Qwen3.6-35B-A3B** on **8 AMD GPUs**, using **W4A16 with mixed precision disabled** and serving native Quark checkpoints with vLLM.

### 1. Set up the environment

Use the current QDA checkout, the tested ROCm image below, and the latest Quark wheel compatible with the image. Have your reproduction agent adapt the container setup and validation scripts to your host.

On the host, set the workspace path. It should contain `qda/`, `wheels/amd_quark-*.whl` and `models/Qwen3.6-35B-A3B/`:

```bash
export QDA_WORKSPACE=/absolute/path/to/workspace
docker pull vllm/vllm-openai-rocm:v0.27.1  # vLLM version used in the paper
```

Have the agent start the container with `$QDA_WORKSPACE` mounted at `/workspace`, `/dev/kfd` and `/dev/dri` exposed, `--init` enabled, and sufficient shared memory. Configure a non-root user, user namespaces and unprivileged bubblewrap supporting `--bind-fd` / `--ro-bind-fd`; see [isolation settings](docs/search-config.md#isolation) and the [bwrap implementation](packages/qda-agent/src/qda_agent/isolation/bwrap.py). Install and sign in to the [search agent](docs/search.md#the-agent).

Inside the container:

```bash
python3 -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
python -m pip install --no-deps /workspace/wheels/amd_quark-*.whl
python -m pip install \
  -e /workspace/qda/packages/qda-quant -e /workspace/qda/packages/qda-kl \
  -e /workspace/qda/packages/qda-agent -e /workspace/qda/packages/qda-quark
python -m pip install \
  hmz fla-core flash-linear-attention gguf \
  pydantic pyyaml numpy safetensors accelerate datasets pyarrow \
  pytest pytest-asyncio
export QUARK_FUSED_MOE_ALGO=1
export MODEL=/workspace/models/Qwen3.6-35B-A3B
export RUN=/workspace/work/q36-repro  # use a fresh directory for each run
```

Before preparing the baseline, have the agent patch vLLM in this environment to load native Quark W4A16 checkpoints. References:

- [Loader reference](packages/qda-quark/src/qda_quark/vllm_plugin.py): port the `QuarkConfig` mapping, dense `QuarkW4A16` scheme and MoE WNA16 weight loading with `TritonWNA16Experts` into vLLM. Use this file as an implementation reference. Relabel the routed experts on the parameter's device (the GPU), as its MoE loader does: on the CPU, the ~30k expert tensors stall each load for tens of minutes once builds and KL engines share the host.
- [Quark export format](packages/qda-quark/src/qda_quark/export.py): handle `pack_method=reorder`, INT4 packing order, signs, scales and zero points correctly; preserve checkpoint files and quantized values.
- [Numerical tests](packages/qda-quark/tests/test_native_kernel.py) and [tiny fixtures](packages/qda-quark/src/qda_quark/fixtures.py): adapt the numerical comparisons to validate the patch, then smoke-test TP1 loading and generation on tiny dense and MoE models.

Disable vLLM general plugins before validation so the smoke tests exercise the patched native loader. Run `prepare` only after they pass:

```bash
export VLLM_PLUGINS=
```

Keep `VLLM_PLUGINS` empty and use the same patched vLLM and venv for preparation, search and evaluation. In a new shell, reactivate the venv and restore the exports above. Sandbox jobs do not inherit shell variables, so the job settings below also set this value explicitly.

### 2. Run the search

The search budget is **64 GPU·h = 8 GPUs × 8 hours**, matching the paper. Preparation and final evaluation are outside this budget.

```bash
unset HF_HUB_OFFLINE  # prepare searches the Hub for AMD releases
qda-agent prepare --model "$MODEL" --out "$RUN" \
  --builder quark --no-mixed-precision --cards 0,1,2,3,4,5,6,7 \
  --budget-gpu-hours 64

GUARDS=(--set isolation.level=sandbox --set 'sandbox={name: bwrap}' \
        --set judge.require_build_receipt=true \
        --set 'toolset.env.VLLM_PLUGINS=""' --set 'judge.job_env.VLLM_PLUGINS=""')
qda-agent gate "$RUN/search.yaml" "${GUARDS[@]}"
mv "$RUN/run" "$RUN/gate-run"  # after gate succeeds; search needs an empty run_dir
qda-agent search "$RUN" "${GUARDS[@]}"  # run in tmux or another persistent terminal
```

`prepare` selects an eligible AMD Quark release as candidate 0 (the baseline), or builds a local Quark GPTQ baseline. Check `search.yaml`: no `judge.budget_bpw`, `judge.format_menu: [w4a16]`, and `--no-mixed-precision` as the last item of `toolset.qda`. Before the gate, load candidate 0 with the patched vLLM on four cards at once (TP1 each) and check that every `Loading weights took` stays under a minute: the tiny fixtures cannot show a slow MoE loader. The gate's `TASK.md` should confirm that build receipts are enabled. Apply the same overrides to gate and search so the judge executes agent builds through the configured Quark backend.

Use the generated `TASK.md`, `quant-methods` skill and repository [Quark method guide](packages/qda-quark/src/qda_quark/wiki/method-selection.md) for method choices. Keep code and dependencies fixed, reserve all 8 GPUs exclusively, and monitor with `qda-agent status "$RUN/run"`. Set `judge.max_run_bytes` / `judge.min_free_bytes` for your available disk space. To stop early, send SIGTERM to the search main process so it can finalize `FINAL.json`.

### 3. Evaluate the result

After the search, compare the baseline and selected checkpoints on held-out KL (it uses prompts separate from the search-time KL set):

```bash
qda eval "$RUN/run"
```

Read the candidate 0 / winner KL comparison; `FINAL.json` records the selected checkpoint path. Keep the checkpoint, recipe, calibration data and environment records. If the run falls back to candidate 0, report that outcome; evaluation scores only candidate 0 in this case.

**Optional: full benchmarks.** Install the extra evaluation dependencies and compare the checkpoints using the repository's `full` preset:

```bash
python -m pip install 'lm-eval[ifeval,math]' absl-py emoji syllapy
qda eval "$RUN/run" --suite full
```

See [benchmark settings](docs/verify.md#4-benchmarks).

## Install

For the AMD ROCm + Quark reproduction workflow, see [AMD ROCm + Quark quick start](#amd-rocm--quark-quick-start) above.

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/) (see the [driver and disk requirements](docs/install.md#requirements)):

```bash
git clone https://github.com/humanfia/qda.git && cd qda
uv venv -p 3.12 --managed-python --seed && . .venv/bin/activate
uv pip install -c constraints.txt "./packages/qda-quant[hf,gguf]" "./packages/qda-kl[vllm]" ./packages/qda-agent
vllm download-kernels   # only on L40S, RTX 4090, RTX PRO 6000, B200 or GB300, or without the CUDA compiler (nvcc)
qda doctor
```

`qda doctor` checks your setup. Anything it marks `MISS` comes with the command or setting that fixes it.

## Quantize

Try it on a small model first. This quantizes Qwen3-0.6B to W4A16 on one GPU (a 1.7 GB download, then about 46 s on an
H100):

```bash
qda build configs/quickstart.yaml
```

At the end it prints a `vllm serve` command; copy it to serve the model under the name `Qwen3-0.6B-W4A16`. The
[quickstart](docs/quickstart.md) also shows how to measure how much quality it lost.

## Search

<p align="center">
  <img src="docs/assets/loop.png" alt="The agent proposes a recipe; QDA builds it, ranks it by KL and checks long generations" width="860">
</p>

The agent proposes a recipe. QDA builds it and measures how far the quantized model's outputs drift from the
original's (the KL divergence), on prompts the agent never sees, so the agent cannot tune to the test. Promising
recipes are also checked on long generations, to catch failures such as repetition loops. The best recipe that fits
your size budget ([bits per weight](docs/search.md#budget)) wins.

**Warning:** the search agent runs without asking for approval, and every job it starts runs under your user
account. Read [agent search](docs/search.md) before running it on a shared machine.

First install and sign in to an [agent](docs/search.md#the-agent) (Claude Code by default; Codex and DeepSeek also
work). Then search a recipe for Qwen3-8B at W4A16 on 4 GPUs: `prepare` sets up the run, `search` runs the agent until
the GPU-hour budget is spent, and `eval` scores the winner on held-out prompts:

```bash
qda-agent prepare --model Qwen/Qwen3-8B --out work/q8b --format w4a16 --cards 0,1,2,3 --budget-gpu-hours 6
qda-agent search work/q8b
qda eval work/q8b/run
```

## Models

We publish 30 quantized checkpoints of 10 models in five formats (W4A16, W3A16, W4A8, W4A4, GGUF): see
[published models](docs/published.md). Each model card gives its scores, its size and the command that serves it.
The recipe that built it, with its inputs, is in the
[recipe-inputs](https://huggingface.co/datasets/qda-lab/qda-recipe-inputs) dataset, so you can rebuild it.

## Supported engines and GPUs

vLLM 0.33 serves every published checkpoint except the GGUF files, which llama.cpp serves. SGLang 0.5.23 serves the
W4A16 checkpoints of the 5 dense (non-MoE) models, plus
[Qwen3.6-35B-A3B for SGLang](https://huggingface.co/qda-lab/QDA-Qwen3.6-35B-A3B-W4A16-SGLang); on B200, add
`--quantization awq_marlin`. Which GPU runs which format: [formats](docs/formats.md#does-my-gpu-run-it).

## Acknowledgements

QDA builds on the quantization methods of [GPTQ](https://github.com/IST-DASLab/gptq),
[GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ), [AWQ](https://github.com/mit-han-lab/llm-awq),
[AutoRound](https://github.com/intel/auto-round), [GSQ](https://github.com/IST-DASLab/GSQ) and
[QuaRot](https://github.com/spcl/QuaRot), and writes checkpoints in the formats of
[compressed-tensors](https://github.com/vllm-project/compressed-tensors),
[llm-compressor](https://github.com/vllm-project/llm-compressor),
[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) and
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s GGUF, so that [vLLM](https://github.com/vllm-project/vllm) and
[SGLang](https://github.com/sgl-project/sglang) can serve them. Third-party code included in QDA is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{li2026qda,
  title   = {QDA: Closed-Loop LLM Quantization Design with Agents},
  author  = {Li, Xingyang and Zhao, Tianlang and Han, Song and Zhu, Ligeng},
  journal = {arXiv preprint arXiv:2611.23388},
  year    = {2026}
}
```

## License

Apache-2.0 ([LICENSE](LICENSE)).
