import pytest
import torch
from qda_quark.export import dequantize_quark
from qda_quark.vllm_plugin import register

QuarkConfig = pytest.importorskip("vllm.model_executor.layers.quantization.quark.quark").QuarkConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm kernel validation")


def pack_awq(q):
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    v = q.reshape(q.shape[0], -1, 8)[..., order]
    return (v << (torch.arange(8, device=q.device) * 4)).sum(-1, dtype=torch.int32)


@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("rows", [1, 33, 128])
def test_native_gemm_matches_dequantized_bf16(sym, group, rows, monkeypatch):
    import vllm.model_executor.parameter as vp

    monkeypatch.setattr(vp, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vp, "get_tensor_model_parallel_world_size", lambda: 1)
    register()
    torch.manual_seed(2026)
    qconfig = QuarkConfig({}, pack_method="reorder")
    scheme = qconfig._get_scheme_from_config(
        {
            "weight": {
                "dtype": "int4" if sym else "uint4",
                "symmetric": sym,
                "qscheme": "per_group",
                "ch_axis": -1,
                "group_size": group,
            }
        }
    )
    k, n = 256, 64
    with torch.device("cuda"):
        layer = torch.nn.Module()
        scheme.create_weights(layer, k, [n], torch.bfloat16, lambda *a: None)
        q = torch.randint(0, 16, (k, n), dtype=torch.int32)
        z = (
            torch.zeros(k // group, n, dtype=torch.int32)
            if sym
            else torch.randint(0, 16, (k // group, n), dtype=torch.int32)
        )
        scale = (torch.rand(k // group, n) * 0.02 + 0.001).bfloat16()
        layer.weight.data.copy_(pack_awq(q))
        layer.weight_zero_point.data.copy_(pack_awq(z))
        layer.weight_scale.data.copy_(scale)
        w = dequantize_quark(
            layer.weight, layer.weight_scale, layer.weight_zero_point, symmetric=sym
        ).bfloat16()
        scheme.process_weights_after_loading(layer)
        x = torch.randn(rows, k, dtype=torch.bfloat16)
        actual = scheme.apply_weights(layer, x)
        expected = x @ w.T
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)
