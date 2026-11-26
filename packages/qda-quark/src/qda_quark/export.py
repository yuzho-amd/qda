"""Read and validate native Quark W4A16 exports. No quantization or checkpoint conversion.

Quark reorder layout: weight I32[K,N/8], scales F32/BF16/F16[K/G,N], zero I32[K/G,N/8].
Signed int4 uses two's-complement nibbles; uint4 uses explicit zero points.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

#: AutoAWQ's (and Quark's ``reorder``) nibble order: packed position i holds column AWQ_ORDER[i] of its 8.
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_REVERSE = (0, 4, 1, 5, 2, 6, 3, 7)
#: Routed experts: the one group a ROCm vLLM 0.27.1 serves only symmetric (Triton WNA16 MoE asserts symmetric).
EXPERT = re.compile(r".*\.mlp\.experts\.\d+\.(gate|up|down)_proj$")


class ExportError(ValueError):
    """The native Quark checkpoint is inconsistent with its plan."""


# ------------------------------------------------------------------------------------------------ nibble packing


def unpack_awq(packed: torch.Tensor) -> torch.Tensor:
    """``[r, c/8]`` int32 in AWQ nibble order -> ``[r, c]`` int32 nibbles 0..15."""
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nib = (packed.unsqueeze(-1) >> shifts) & 0xF
    return nib[..., list(AWQ_REVERSE)].reshape(packed.shape[0], -1)


def dequantize_quark(
    qweight: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, *, symmetric: bool
) -> torch.Tensor:
    """``[out, in]`` float weight of a module as Quark stores it."""
    q, z = unpack_awq(qweight).float(), unpack_awq(zero).float()
    if symmetric:
        q = torch.where(q >= 8, q - 16, q)
        z = torch.where(z >= 8, z - 16, z)
    g = q.shape[0] // scale.shape[0]
    return ((q - z.repeat_interleave(g, 0)) * scale.float().repeat_interleave(g, 0)).t()


def _shards(src: Path) -> dict[str, str]:
    index = src / "model.safetensors.index.json"
    if index.is_file():
        return dict(json.loads(index.read_text())["weight_map"])
    out: dict[str, str] = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            out.update({k: f.name for k in h.keys()})
    return out


def quantized_modules(src: Path) -> list[str]:
    """Modules Quark stored quantized (they have a ``weight_scale``)."""
    return sorted({k[: -len(".weight_scale")] for k in _shards(src) if k.endswith(".weight_scale")})


def validate_native(src: Path, schemes: dict[str, tuple[int, bool]]) -> dict[str, Any]:
    """Validate all quantized tensor headers, coverage and Quark format metadata."""
    cfg = json.loads((src / "config.json").read_text())["quantization_config"]
    if cfg.get("quant_method") != "quark" or cfg.get("export", {}).get("pack_method") != "reorder":
        raise ExportError("expected native Quark quant_method=quark, export.pack_method=reorder")
    stored = set(quantized_modules(src))
    if stored != set(schemes):
        raise ExportError(
            f"quantized coverage differs: missing={sorted(set(schemes) - stored)[:8]}, extra={sorted(stored - set(schemes))[:8]}"
        )
    wm = _shards(src)
    # Each shard is opened once: re-opening a shard per key re-parses its whole header (a 35B MoE export's single
    # shard has ~93k keys: 0.25 s per open, ~4 h for its ~62k scale/zero-point keys). The checks are unchanged.
    from contextlib import ExitStack

    with ExitStack() as stack:
        handles = {shard: stack.enter_context(safe_open(str(src / shard), "pt")) for shard in sorted(set(wm.values()))}
        for shard in sorted(handles):
            f = handles[shard]
            for name in f.keys():
                if not name.endswith(".weight") or name[:-7] not in schemes:
                    continue
                m = name[:-7]
                g, sym = schemes[m]
                w = f.get_slice(name)
                k, n8 = w.get_shape()
                if w.get_dtype() != "I32" or k % g:
                    raise ExportError(f"{m}: invalid packed weight")
                for suffix, shape in (
                    ("weight_scale", [k // g, n8 * 8]),
                    ("weight_zero_point", [k // g, n8]),
                ):
                    key = m + "." + suffix
                    t = handles[wm[key]].get_slice(key)
                    if t.get_shape() != shape:
                        raise ExportError(f"{key}: {t.get_shape()} != {shape}")
                    if suffix == "weight_scale" and t.get_dtype() not in ("F32", "BF16", "F16"):
                        raise ExportError(f"{key}: expected floating Quark scales, got {t.get_dtype()}")
                    if suffix == "weight_zero_point" and t.get_dtype() != "I32":
                        raise ExportError(f"{key}: expected I32 zero points")
                    if (
                        sym
                        and suffix == "weight_zero_point"
                        and handles[wm[key]].get_tensor(key).count_nonzero().item()
                    ):
                        raise ExportError(f"{key}: signed int4 requires zero point 0")
    return cfg
