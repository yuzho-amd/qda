"""A tiny random Qwen3.5 the Quark backend can build in seconds on a CPU (the judge's build-receipt trial run).

The harness's own trial model (``qda_agent.judge.startup.tiny_model``) is a Qwen3, which this backend has no
preset for; this one has the real architecture's parts at toy size: one Gated-DeltaNet layer and one full-attention
layer with the output gate, centered RMSNorm, a vision tower, an MTP head. Every quantized Linear reads a multiple
of 128 inputs and writes a multiple of 8 outputs, so each W4A16 group size plans.
"""

from __future__ import annotations

from pathlib import Path


def tiny_model(directory: Path, *, moe: bool = False, seed: int = 0) -> Path:
    """Save a random tiny Qwen3.5 (dense, or MoE with four experts) with a word-level tokenizer; returns it."""
    import torch
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers

    text = {
        "vocab_size": 128,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "layer_types": ["linear_attention", "full_attention"],
        "max_position_embeddings": 256,
        "mtp_num_hidden_layers": 1,
        "bos_token_id": None,
        "eos_token_id": 2,
        "pad_token_id": None,
    }
    if moe:
        text |= {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
        }
    vision = {
        "depth": 1,
        "hidden_size": 32,
        "num_heads": 4,
        "intermediate_size": 64,
        "out_hidden_size": 128,
        "deepstack_visual_indexes": [],
    }
    cls = transformers.Qwen3_5MoeConfig if moe else transformers.Qwen3_5Config
    config = cls(text_config=text, vision_config=vision)
    rope = dict(config.text_config.rope_parameters or {})
    if "partial_rotary_factor" in rope:  # the toy head_dim is too small for the default mrope sections
        rope["partial_rotary_factor"] = 1.0
        config.text_config.rope_parameters = rope
    if hasattr(config.text_config, "partial_rotary_factor"):
        config.text_config.partial_rotary_factor = 1.0
    torch.manual_seed(seed)
    net = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    net.save_pretrained(directory)
    vocab = {f"w{i}": i for i in range(126)} | {"[PAD]": 126, "[UNK]": 127}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # Quark's tokenizer loader pads with the end-of-sequence token and refuses a tokenizer that has none
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="w2"
    )
    fast.chat_template = "{% for m in messages %}w1 {{ m['content'] }} w2 {% endfor %}"
    fast.save_pretrained(directory)
    return directory
